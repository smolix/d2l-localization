<!--en:7def598f-->
# Décomposition en valeurs singulières et approximation de faible rang

<!--en:215fd002-->
Dans la :numref:`sec_mdl-eigendecompositions`, nous avons vu comment la
décomposition spectrale décrit une matrice carrée à partir des directions
qu'elle se contente d'étirer, transformant les puissances d'une matrice en
simples puissances de scalaires. En apprentissage profond, toutefois, la
plupart des matrices ne sont pas de ce type. Une matrice de poids envoie des
entrées d'une certaine largeur vers des sorties d'une autre largeur, et une
matrice de données comporte une ligne par exemple et une colonne par
caractéristique. Ni l'une ni l'autre n'est appliquée de manière répétée à sa
propre sortie, et aucune des deux n'a de raison d'être carrée. Même lorsqu'une
matrice *est* carrée, ses valeurs propres peuvent nous faire défaut. Le
cisaillement
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ est
*défectif*, ne possédant qu'une seule direction de vecteur propre là où le plan en exige
deux, et dans la :numref:`sec_mdl-spectra-in-practice` nous avons rencontré une
matrice dont la puissance sixième étire un vecteur d'un facteur dix bien que
ses deux valeurs propres soient strictement inférieures à 1. Il nous faut une
factorisation qui existe pour *toute* matrice, mesure directement l'étirement
et indique combien peu de nombres suffisent à bien approcher une grande
matrice.

<!--en:20b036c5-->
Une photographie concrète permet d'apprécier aisément cette dernière exigence.
Une image de chat en niveaux de gris de $400\times500$ pixels n'est autre
qu'une matrice de 200 000 nombres. Comme toute matrice, elle peut s'écrire
comme une somme de termes de rang un, chacun formé du produit dyadique d'une
unique colonne par une unique ligne. Fait remarquable, vingt termes judicieusement
choisis (soit 18 020 nombres, ou 9 % des données initiales) suffisent à
reproduire la photographie avec une erreur relative de seulement 8 %
(:numref:`fig_mdl-la-eckart-young`). Quels sont ces vingt termes, et vingt
autres pourraient-ils faire mieux ? La même question se pose partout en
apprentissage profond : elle détermine le nombre de paramètres nécessaires à un
adaptateur de réglage fin pour un grand modèle, ainsi que les directions d'un
jeu de données qui méritent véritablement d'être conservées.

<!--en:ed208837-->
L'idée clé consiste à renoncer à imposer une même base aux entrées et aux
sorties. Si nous autorisons une base orthonormée pour l'espace d'entrée et une
base orthonormée distincte pour l'espace de sortie, alors *toute* matrice se
ramène à une liste d'étirements indépendants positifs ou nuls
$\sigma_1\ge\sigma_2\ge\cdots\ge0$. Sur cette seule liste se lisent le rang de
la matrice, sa meilleure approximation de faible rang, l'analyse en composantes
principales, les solutions au sens des moindres carrés et la sensibilité d'un
système linéaire aux erreurs de mesure. Rappelons que la
:numref:`sec_linear-algebra` avait introduit deux manières de mesurer la taille
d'une matrice : la norme de Frobenius $\|\mathbf{A}\|_F$ (racine carrée de la
somme des carrés des coefficients) et la norme spectrale $\|\mathbf{A}\|_2$
(plus grand facteur par lequel $\mathbf{A}$ peut étirer un vecteur unitaire).
Dans cette section, toutes deux deviennent des fonctions élémentaires des
valeurs singulières $\sigma_i$.

<!--en:e200037c-->
Deux résultats majeurs charpentent la suite : l'existence de la décomposition
en valeurs singulières pour toute matrice, et le théorème d'Eckart-Young, qui
garantit que tronquer cette décomposition fournit la meilleure approximation
pour chaque rang. La pseudo-inverse et le nombre de conditionnement s'en
déduisent alors en quelques lignes. La dernière sous-section relie ces outils à
l'apprentissage profond contemporain et peut être omise en première lecture.
 Toutes les expériences numériques ci-dessous utilisent NumPy ; dans toute la
section, $\mathbf{T}$ désigne la matrice de cisaillement et $\mathbf{A}$ une
matrice quelconque sauf mention contraire.

<!--en:606d4afb-->
## La décomposition en valeurs singulières

<!--en:77b308ce-->
### La factorisation et sa géométrie

<!--en:cbeef8ae-->
Dans la :numref:`sec_linear-algebra`, nous avions vu que la matrice symétrique
$\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ envoie le cercle
unité sur une ellipse dont les demi-axes sont portés par ses vecteurs propres
$(1,1)$ et $(-1,1)$, avec pour demi-longueurs 3 et 1. Fait remarquable, une
matrice *non symétrique* envoie elle aussi le cercle unité sur une ellipse (ou
l'aplatit sur un segment de droite si elle est singulière), comme nous allons
bientôt le démontrer. La différence tient à ce que les directions d'entrée
orthogonales qui s'envoient sur les axes de cette ellipse ne coïncident plus
avec ces axes eux-mêmes. Il existe désormais deux repères orthonormés, l'un
dans l'espace d'entrée et l'autre dans l'espace de sortie, et la décomposition
en valeurs singulières les explicite tous les deux.

<!--en:58ba3010-->
**Théorème (décomposition en valeurs singulières).** *Toute matrice réelle
$\mathbf{A}$ de taille $m\times n$ peut s'écrire sous la forme*

<!--en:065d86f6-->
*où $\mathbf{U}\in\mathbb{R}^{m\times m}$ et
$\mathbf{V}\in\mathbb{R}^{n\times n}$ sont orthogonales
($\mathbf{U}^\top\mathbf{U}=\mathbf{I}$, $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$)
et où $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$ est nulle en dehors des
coefficients positifs ou nuls
$\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_{\min(m,n)}\ge0$ situés sur sa diagonale
principale.* Les colonnes $\mathbf{v}_i$ de $\mathbf{V}$ sont les *vecteurs
singuliers à droite*, les colonnes $\mathbf{u}_i$ de $\mathbf{U}$ sont les
*vecteurs singuliers à gauche* et les coefficients diagonaux $\sigma_i$ sont
les *valeurs singulières*.

<!--en:5901abc9-->
Géométriquement, *toute* matrice, quelle que soit sa forme, se résume à une
transformation orthogonale, suivie d'un étirement diagonal, suivi d'une seconde
transformation orthogonale. Écrire
$\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$ et lire la colonne $i$
rend cette action explicite direction par direction :

<!--en:c94a78ec-->
Chaque direction d'entrée $\mathbf{v}_i$ est envoyée sur la direction de sortie
correspondante $\mathbf{u}_i$, étirée d'un facteur $\sigma_i$ ; lorsque $n>m$,
les directions d'entrée excédentaires $\mathbf{v}_{m+1},\ldots,\mathbf{v}_n$
sont écrasées sur zéro. En lisant l':eqref:`eq_mdl-svd` de droite à gauche,
l'application de $\mathbf{A}$ à un vecteur $\mathbf{x}$ se décompose en trois
étapes :

<!--en:63fa7c68-->
1. $\mathbf{V}^\top$ fait tourner l'entrée de sorte que chaque vecteur
   singulier à droite $\mathbf{v}_i$ s'aligne sur l'axe de coordonnées
   $\mathbf{e}_i$ ;

<!--en:5db33b8b-->
2. $\boldsymbol{\Sigma}$ étire l'axe $i$ du facteur $\sigma_i$ et, lorsque
   $m\ne n$, ajoute des coordonnées nulles ou supprime les coordonnées en
   surnombre pour s'adapter à la dimension de sortie ;

<!--en:82aeabb5-->
3. $\mathbf{U}$ fait tourner les axes ainsi étirés pour amener l'axe $i$ dans
   la direction de $\mathbf{u}_i$.

<!--en:5d3fac5f-->
Ici, « rotation » est un raccourci commode pour désigner une transformation
orthogonale, qui peut également comporter une symétrie.

<!--en:ab918194-->
La :numref:`fig_mdl-la-svd-action` illustre ces trois étapes pour le
cisaillement $\mathbf{T}$. Ses valeurs singulières valent $\sigma_1=1.618$ et
$\sigma_2=0.618$ ; le premier vecteur singulier à droite $\mathbf{v}_1$ pointe
à $58.3^\circ$ au-dessus de l'axe des $x$, tandis que sa direction image
$\mathbf{u}_1$ pointe à $31.7^\circ$. Comme les repères d'entrée et de sortie
diffèrent, $\mathbf{U}\ne\mathbf{V}$. Nous établirons ces valeurs exactes à la
:numref:`subsec_mdl-svd-via-ata`.

<!--en:a0bb0486-->
![Action du cisaillement $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ sur le cercle unité, lue de gauche à droite : $\mathbf{V}^\top$ effectue une rotation de $-58.3^\circ$, $\boldsymbol{\Sigma}$ étire d'un facteur $\varphi=1.618$ selon $x$ et d'un facteur $1/\varphi=0.618$ selon $y$, puis $\mathbf{U}$ effectue une rotation de $31.7^\circ$. Le repère d'entrée $\{\mathbf{v}_i\}$ et le repère de sortie $\{\mathbf{u}_i\}$ sont distincts.](../img/mdl-la-svd-action.svg)

<!--en:23e082e8-->
En dimension $n$, les trois mêmes étapes déforment la sphère unité en un
ellipsoïde dont les demi-axes sont les vecteurs $\sigma_i\mathbf{u}_i$. Si
seulement $r<n$ directions d'entrée possèdent des valeurs singulières
strictement positives, les $n-r$ directions restantes sont écrasées sur zéro,
et l'image est un ellipsoïde aplati de dimension $r$ contenu dans le
sous-espace engendré par $\mathbf{u}_1,\ldots,\mathbf{u}_r$.

<!--en:7671f562-->
**Formes compacte et réduite.** Soit $r$ le nombre de valeurs singulières
strictement positives (à la :numref:`subsec_mdl-svd-subspaces`, nous
vérifierons que $r$ est précisément le rang de $\mathbf{A}$). Chaque ligne et
chaque colonne de $\boldsymbol{\Sigma}$ au-delà des $r$ premières est nulle, de
sorte que les vecteurs singuliers correspondants ne contribuent aucunement au
produit. Supprimer ces coefficients nuls fournit la *SVD compacte*,
$\mathbf{A}=\mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top$, où
$\mathbf{U}_r\in\mathbb{R}^{m\times r}$ et
$\mathbf{V}_r\in\mathbb{R}^{n\times r}$ rassemblent les $r$ premiers vecteurs
singuliers et $\boldsymbol{\Sigma}_r=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$.
Entre la forme complète et la forme compacte s'intercale la *SVD réduite*
(ou *mince*), forme réduite renvoyée par défaut sur demande par les
bibliothèques numériques, qui conserve $\min(m,n)$ colonnes dans $\mathbf{U}$
et $\mathbf{V}$ tout en faisant encore figurer d'éventuelles valeurs
singulières nulles lorsque $r<\min(m,n)$. Pour une matrice $3\times2$ de rang
2, les facteurs complets sont de formes $3\times3$, $3\times2$ et $2\times2$,
tandis que les facteurs réduits sont de formes $3\times2$, $2\times2$ et
$2\times2$ (coïncidant ici avec la SVD compacte car la matrice est de plein
rang colonne). Les formes complète et réduite diffèrent dès que la matrice
n'est pas carrée, et les formes réduite et compacte dès qu'elle est de rang
déficient. La :numref:`fig_mdl-la-svd-forms` représente une matrice $6\times4$
de rang 3, pour laquelle les trois formes sont distinctes.

<!--en:3e459e71-->
![Formes des facteurs de la SVD d'une matrice $m\times n$ de rang $r$, tracées à l'échelle pour $m=6$, $n=4$ et $r=3$ : (a) complète, (b) réduite, (c) compacte et (d) somme dyadique de $r$ termes de rang un. Les carrés pleins sur la diagonale de $\boldsymbol{\Sigma}$ représentent les valeurs singulières strictement positives, et le carré en tirets une valeur singulière nulle. Les parties en tirets de $\mathbf{U}$ et $\mathbf{V}^\top$ ne multiplient que des zéros de $\boldsymbol{\Sigma}$, si bien que chaque forme plus concise en supprime une partie sans modifier le produit.](../img/mdl-la-svd-forms.svg)

<!--en:d0680536-->
**La somme dyadique.** Développer le produit de la SVD compacte colonne par
ligne exprime $\mathbf{A}$ comme une somme pondérée de matrices de rang un,
souvent appelées *dyades* :

<!--en:2ecf1d3f-->
Chaque terme $\mathbf{u}_i\mathbf{v}_i^\top$ est le produit dyadique d'une
direction de sortie par une direction d'entrée, pondéré par sa valeur
singulière, et les termes sont d'emblée ordonnés du plus lourd au plus léger.
Pour le cisaillement,
$\mathbf{T}=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top+\varphi^{-1}\,\mathbf{u}_2\mathbf{v}_2^\top$,
ce qui décompose la matrice en une première composante de poids $1.618$ et une
seconde de poids $0.618$. Ne retenir que les composantes les plus lourdes est
le principe même de l'approximation de faible rang étudiée à la
:numref:`subsec_mdl-eckart-young`.

<!--en:6c4b9b93-->
### Existence

<!--en:4670fa6f-->
D'où proviennent les $\sigma_i$, $\mathbf{v}_i$ et $\mathbf{u}_i$, et pourquoi
les directions de sortie devraient-elles former une famille orthonormée ? Le
théorème spectral de la :numref:`subsec_mdl-spectral-theorem` garantit que
toute matrice symétrique possède une base orthonormée de vecteurs propres
associés à des valeurs propres réelles. Nous pouvons l'appliquer à la *matrice
de Gram* $\mathbf{A}^\top\mathbf{A}$, matrice de taille $n\times n$ formée des
produits scalaires entre les colonnes de $\mathbf{A}$. Cette matrice est
symétrique, et elle est semi-définie positive (:numref:`subsec_mdl-psd`) car
$\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2\ge0$
pour tout vecteur $\mathbf{x}$.

<!--en:7a0e69fe-->
**Démonstration de l':eqref:`eq_mdl-svd` (existence).** D'après le théorème
spectral, $\mathbf{A}^\top\mathbf{A}$ admet une base orthonormée de vecteurs
propres $\mathbf{v}_1,\ldots,\mathbf{v}_n$ associés aux valeurs propres
$\lambda_1\ge\cdots\ge\lambda_n$. Chaque valeur propre est positive ou nulle
car
$\lambda_i=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\|\mathbf{A}\mathbf{v}_i\|^2$.
Posons

<!--en:41a4e115-->
Ainsi, les valeurs singulières sont les racines carrées des valeurs propres de
la matrice de Gram, et $r$ dénombre celles qui sont strictement positives. Pour
chaque $i\le r$, définissons $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$.
La vérification essentielle consiste à constater que ces vecteurs images sont
automatiquement orthonormés, ce qui découle du fait que $\mathbf{v}_j$ est
vecteur propre de $\mathbf{A}^\top\mathbf{A}$ et que les $\mathbf{v}_i$ sont
orthonormés :

<!--en:0ec35a98-->
L'orthonormalité du repère d'entrée se transmet donc directement au repère de
sortie par l'intermédiaire de $\mathbf{A}^\top\mathbf{A}$. Vérifions ensuite
les dimensions. Comme les $r$ vecteurs orthonormés
$\mathbf{u}_1,\ldots,\mathbf{u}_r$ appartiennent à $\mathbb{R}^m$, nous avons
$r\le m$, et comme il y a $n$ valeurs propres au total, $r\le n$ ; par suite
$r\le\min(m,n)$, et $\lambda_i=0$ pour tout $i>r$. Complétons
$\mathbf{u}_1,\ldots,\mathbf{u}_r$ en une base orthonormée
$\mathbf{u}_1,\ldots,\mathbf{u}_m$ de $\mathbb{R}^m$ (par exemple au moyen du
procédé de Gram-Schmidt). Pour $r<i\le n$,
$\|\mathbf{A}\mathbf{v}_i\|^2=\lambda_i=0$, donc
$\mathbf{A}\mathbf{v}_i=\mathbf{0}$. En comparant $\mathbf{A}\mathbf{V}$ et
$\mathbf{U}\boldsymbol{\Sigma}$ colonne par colonne, la colonne $i$ de
$\mathbf{U}\boldsymbol{\Sigma}$ vaut $\sigma_i\mathbf{u}_i$ pour
$i\le\min(m,n)$ (ce qui s'annule dès que $i>r$) et $\mathbf{0}$ pour $i>m$ (où
$\boldsymbol{\Sigma}$ n'a plus de coefficient diagonal). Dans tous les cas, la
colonne $i$ de $\mathbf{A}\mathbf{V}$ coïncide avec la colonne $i$ de
$\mathbf{U}\boldsymbol{\Sigma}$. Ainsi
$\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$, et une multiplication à
droite par $\mathbf{V}^\top=\mathbf{V}^{-1}$ donne
$\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. $\blacksquare$

<!--en:9d92fdeb-->
Cette démonstration fournit également une recette : diagonaliser la matrice
symétrique $\mathbf{A}^\top\mathbf{A}$, prendre les racines carrées des valeurs
propres pour obtenir les valeurs singulières, puis envoyer les vecteurs propres
à travers $\mathbf{A}$ pour former les vecteurs singuliers à gauche.

<!--en:44f04639-->
Déroulons ce calcul à la main sur le cisaillement afin d'en suivre chaque
étape. Pour
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, la
matrice de Gram vaut
$\mathbf{T}^\top\mathbf{T}=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$.
Elle est de trace 3 et de déterminant 1, de sorte que son polynôme
caractéristique est $\lambda^2-3\lambda+1$, dont les racines sont
$(3\pm\sqrt5)/2$. En introduisant le nombre d'or $\varphi=(1+\sqrt5)/2$, qui
vérifie $\varphi^2=\varphi+1$, ces valeurs propres s'écrivent élégamment
$\varphi^2$ et $\varphi^{-2}$. Les valeurs singulières valent donc
$\sigma_1=\varphi\approx1.618$ et $\sigma_2=1/\varphi\approx0.618$, et leur
produit est bien $1=|\det\mathbf{T}|$.

<!--en:d8f7618b-->
Déterminons maintenant les vecteurs singuliers. Pour le premier vecteur
singulier à droite $(x,y)$, la première ligne de
$(\mathbf{T}^\top\mathbf{T}-\varphi^2\mathbf{I})(x,y)=\mathbf{0}$ s'écrit
$(1-\varphi^2)x+y=0$ ; l'identité $\varphi^2-1=\varphi$ donne $y=\varphi x$,
d'où $\mathbf{v}_1\propto(1,\varphi)$. Appliquer $\mathbf{T}$ fournit
$\mathbf{T}(1,\varphi)=(1+\varphi,\varphi)=\varphi\,(\varphi,1)$, de sorte que
$\mathbf{u}_1\propto(\varphi,1)$. Ces deux vecteurs ont pour norme
$\sqrt{1+\varphi^2}=\sqrt{\varphi+2}$, ce qui donne
$\mathbf{v}_1\approx(0.526,0.851)$ à l'angle $\arctan\varphi=58.3^\circ$ et
$\mathbf{u}_1\approx(0.851,0.526)$ à $31.7^\circ$. Le second couple s'en déduit
par orthogonalité, $\mathbf{v}_2=(-\varphi,1)/\sqrt{\varphi+2}$ et
$\mathbf{u}_2=(-1,\varphi)/\sqrt{\varphi+2}$, et l'on vérifie bien que
$\mathbf{T}\mathbf{v}_2=(1-\varphi,1)/\sqrt{\varphi+2}=\varphi^{-1}\mathbf{u}_2$
puisque $(1-\varphi)\varphi=-1$. Comme $\mathbf{V}$ et $\mathbf{U}$ sont toutes
deux des rotations
$\mathbf{R}_\theta=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{smallmatrix}\right)$,
le cisaillement se factorise en

<!--en:47393a35-->
Géométriquement, le cisaillement fait tourner le plan de $-58.3^\circ$, l'étire
d'un facteur $1.618$ le long de l'axe des $x$ et le contracte d'un facteur
$0.618$ le long de l'axe des $y$, puis ne le fait revenir que de $31.7^\circ$.
La somme des deux angles vaut $90^\circ$ parce que $\mathbf{u}_1$ s'obtient
simplement à partir de $\mathbf{v}_1$ en échangeant ses deux coordonnées,
traduisant la symétrie $\mathbf{T}^\top=\mathbf{J}\mathbf{T}\mathbf{J}$ pour la
matrice de permutation
$\mathbf{J}=\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$.

<!--en:36678fdf-->
La routine `np.linalg.svd` de NumPy s'accorde-t-elle avec notre calcul à la
main ? Comme les vecteurs singuliers ne sont déterminés qu'au signe près
(:numref:`subsec_mdl-svd-uniqueness`), la cellule ci-dessous stocke le
cisaillement dans `A` et commence par fixer les signes afin que $\mathbf{u}_1$
se trouve dans le premier quadrant et que $\mathbf{U}$ soit une rotation
directe.

<!--en:1e2c6b65-->
L'accord est parfait : la bibliothèque renvoie $\varphi$ et $1/\varphi$ ainsi
que les deux rotations de l':eqref:`eq_mdl-shear-svd`.

<!--en:88c7593a-->
La même construction s'applique telle quelle à une matrice rectangulaire.
Considérons la matrice $3\times2$ de lignes $(3,1)$, $(1,3)$ et $(0,2)$. Sa
matrice de Gram vaut
$\left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$, de valeurs
propres $12\pm\sqrt{40}$. La cellule suivante exécute directement les trois
étapes de la démonstration (vecteurs propres de $\mathbf{A}^\top\mathbf{A}$,
racines carrées et $\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$) et compare
le résultat à `np.linalg.svd`.

<!--en:7c62d6a9-->
Les deux approches livrent $\sigma_1=\sqrt{12+\sqrt{40}}\approx4.281$ et
$\sigma_2=\sqrt{12-\sqrt{40}}\approx2.382$. Comme annoncé par la démonstration,
les vecteurs images $\mathbf{u}_i$ ressortent orthonormés, et $\mathbf{U}$
comme $\mathbf{V}$ coïncident au signe près avec la sortie de la bibliothèque.

<!--en:a244dc02-->
### Unicité et étirement maximal

<!--en:a52a07e5-->
La SVD d'une matrice est-elle unique ? Les *valeurs* singulières sont toujours
uniques, car ce sont les racines carrées des valeurs propres de
$\mathbf{A}^\top\mathbf{A}$, entièrement déterminées par $\mathbf{A}$. Les
*vecteurs* singuliers présentent en revanche trois degrés de liberté :

<!--en:ceb306e0-->
* Pour une valeur singulière simple (non répétée) $\sigma_i>0$, la seule
  latitude est un changement de signe conjoint
  $(\mathbf{u}_i,\mathbf{v}_i)\to(-\mathbf{u}_i,-\mathbf{v}_i)$. Les deux
  vecteurs doivent changer de signe ensemble, sans quoi la relation
  $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ serait violée.

<!--en:9390dce3-->
* Pour une valeur singulière multiple $\sigma>0$ associée à l'ensemble
  d'indices $\mathcal{I}$, les colonnes $\mathbf{V}_{\mathcal I}$ peuvent être
  multipliées à droite par n'importe quelle matrice orthogonale $\mathbf{Q}$ de
  taille compatible, devenant $\mathbf{V}_{\mathcal I}\mathbf{Q}$, à condition
  de faire subir à $\mathbf{U}_{\mathcal I}$ la *même* transformation
  $\mathbf{Q}$ afin de préserver
  $\mathbf{U}_{\mathcal I}=\mathbf{A}\mathbf{V}_{\mathcal I}/\sigma$.

<!--en:e4ef4b12-->
* Pour $\sigma=0$, les vecteurs du noyau
  $\mathbf{v}_{r+1},\ldots,\mathbf{v}_n$ et ceux du noyau à gauche
  $\mathbf{u}_{r+1},\ldots,\mathbf{u}_m$ peuvent subir des transformations
  orthogonales totalement indépendantes, puisqu'ils ne figurent pas dans la
  somme dyadique de l':eqref:`eq_mdl-svd-dyadic`.

<!--en:c52651fe-->
Cette liberté explique pourquoi deux bibliothèques numériques, voire la même
bibliothèque sur deux machines différentes, peuvent renvoyer des signes opposés
pour les vecteurs singuliers, et pourquoi nos cellules de code fixent une
convention de signe avant d'afficher ces vecteurs.

<!--en:96cb4a17-->
Au-delà de la factorisation de $\mathbf{A}$, la plus grande valeur singulière
possède une interprétation géométrique directe : c'est le plus grand facteur
par lequel $\mathbf{A}$ puisse étirer un vecteur unitaire,

<!--en:544416cb-->
Cela résulte immédiatement de la proposition de Rayleigh établie à la
:numref:`subsec_mdl-rayleigh`, selon laquelle, sur les vecteurs unitaires $\mathbf{x}$, la forme
quadratique $\mathbf{x}^\top\mathbf{S}\mathbf{x}$ d'une matrice symétrique
$\mathbf{S}$ atteint son maximum en son vecteur propre dominant, avec pour
valeur maximale sa plus grande valeur propre. En posant
$\mathbf{S}=\mathbf{A}^\top\mathbf{A}$, nous voyons que
$\|\mathbf{A}\mathbf{x}\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$
est maximisée en $\mathbf{x}=\mathbf{v}_1$ et y vaut $\lambda_1=\sigma_1^2$.
Ainsi, $\sigma_1$ coïncide exactement avec la norme spectrale
$\|\mathbf{A}\|_2$ introduite à la :numref:`sec_linear-algebra` : pour le
cisaillement, aucun vecteur unitaire n'est étiré d'un facteur supérieur à
$\varphi=1.618$, et $\mathbf{v}_1$ réalise cet étirement. Les valeurs
singulières suivantes résolvent le même problème de maximisation une fois
écartés les vecteurs singuliers à droite précédents, selon un procédé appelé
*déflation* :
$\sigma_k=\max\{\|\mathbf{A}\mathbf{x}\| : \|\mathbf{x}\|=1,\ \mathbf{x}\perp\mathbf{v}_1,\ldots,\mathbf{v}_{k-1}\}$.
De fait, l'exercice :exref:`ex_mdl-svd-low-rank-norms-singular-values`a
renverse cette logique et construit toute la SVD à partir du seul étirement
maximal, sans faire appel au théorème spectral.

<!--en:f6f86406-->
### Valeurs singulières et valeurs propres

<!--en:4d90fcfb-->
Quel lien unit valeurs singulières et valeurs propres ? En reportant
l':eqref:`eq_mdl-svd` dans les deux matrices de Gram et en utilisant
$\mathbf{U}^\top\mathbf{U}=\mathbf{I}$ ainsi que
$\mathbf{V}^\top\mathbf{V}=\mathbf{I}$, on obtient

<!--en:d41030c0-->
Ces deux expressions sont des décompositions spectrales symétriques : les
vecteurs singuliers à droite sont les vecteurs propres de
$\mathbf{A}^\top\mathbf{A}$, les vecteurs singuliers à gauche sont les vecteurs
propres de $\mathbf{A}\mathbf{A}^\top$ et les carrés $\sigma_i^2$ sont les
valeurs propres non nulles communes aux deux matrices de Gram. Lorsque
$\mathbf{A}$ est symétrique semi-définie positive, sa SVD et sa décomposition
spectrale coïncident, avec $\mathbf{U}=\mathbf{V}$.

<!--en:e2f37a27-->
Pour toute autre matrice, en revanche, les deux décompositions diffèrent, et
c'est une erreur courante de croire que les valeurs singulières égalent les
modules des valeurs propres. Reprenons la matrice fil rouge du chapitre,
$\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$, dont
les valeurs propres sont $2\pm i$, toutes deux de module $\sqrt5\approx2.236$
(:numref:`sec_mdl-eigendecompositions`). Sa matrice de Gram
$\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$
est de trace 15 et de déterminant 25, ce qui donne
$\sigma_{1,2}^2=(15\pm5\sqrt5)/2$ et donc
$\sigma_{1,2}=(5\pm\sqrt5)/2\approx3.618,\,1.382$, bien loin de $2.236$. Une
identité limpide relie néanmoins ces deux listes pour toute matrice carrée :

<!--en:ed9397d1-->
La première égalité tient au fait que toute matrice orthogonale a pour
déterminant $\pm1$, et la seconde au fait que le déterminant est le produit de
toutes les valeurs propres. Pour une matrice $2\times2$ possédant une paire de
valeurs propres conjuguées de module commun $|\lambda|$, cela impose
$|\lambda|=\sqrt{\sigma_1\sigma_2}$ ; ici, on a bien
$\sqrt{3.618\cdot1.382}=\sqrt5$. Cette identité redonne également
l'interprétation volumique du déterminant vue à la
:numref:`sec_mdl-linear-maps` : les transformations orthogonales préservent les
aires, de sorte que l'étirement diagonal $\boldsymbol{\Sigma}$ concentre toute
la variation d'aire, et notre matrice fil rouge envoie le carré unité sur un
parallélogramme d'aire $3.618\cdot1.382=5$.

<!--en:94ab5a4e-->
**Calculer la SVD en pratique.** Bien que notre démonstration d'existence
construise la SVD à partir de $\mathbf{A}^\top\mathbf{A}$, les bibliothèques
numériques ne forment jamais ce produit. Assembler $\mathbf{A}^\top\mathbf{A}$
élève au carré le nombre de conditionnement
(:numref:`subsec_mdl-condition-number`), ce qui peut effacer les petites
valeurs singulières en arithmétique à virgule flottante. Les bibliothèques
appliquent directement des transformations orthogonales à $\mathbf{A}$ pour la
réduire sous forme bidiagonale (bidiagonalisation de Golub-Kahan), puis
diagonalisent cette matrice bidiagonale :cite:`Golub.Van-Loan.1996`.

<!--en:a148c0ea-->
### Les quatre sous-espaces fondamentaux

<!--en:739aeb42-->
Quelles entrées $\mathbf{A}$ écrase-t-elle sur zéro, et quelles sorties
peut-elle atteindre ? Dans la :numref:`sec_mdl-linear-maps`, nous avions appelé
ces ensembles le noyau et l'espace des colonnes, et défini le rang comme le
nombre de colonnes linéairement indépendantes. Comme $\mathbf{U}$ et
$\mathbf{V}$ sont inversibles, multiplier par elles ne modifie aucune
dimension, si bien que
$\operatorname{rank}\mathbf{A}=\operatorname{rank}\boldsymbol{\Sigma}$, qui
n'est autre que le nombre de coefficients diagonaux non nuls :

<!--en:37dfcf75-->
Autrement dit, le rang compte les directions qui survivent sans s'écraser.
Associé à un seuil de tolérance aux arrondis (voir ci-dessous), le décompte des
valeurs singulières est la méthode numérique la plus fiable pour déterminer le
rang. Elle est plus coûteuse que l'élimination de Gauss, mais nettement plus
stable : une perturbation $\mathbf{E}$, telle qu'une erreur d'arrondi en
virgule flottante, ne décale aucune valeur singulière de plus de
$\|\mathbf{E}\|_2$ (inégalité de Weyl à la :numref:`subsec_mdl-eckart-young`).
On peut donc se fier à un écart franc entre grandes et minuscules valeurs
singulières.

<!--en:8c328207-->
Mieux encore, scinder les vecteurs singuliers à l'indice $r$ livre
immédiatement des bases orthonormées explicites des quatre sous-espaces
fondamentaux de $\mathbf{A}$ à partir de la somme dyadique de
l':eqref:`eq_mdl-svd-dyadic` :

<!--en:b076611e-->
* L'**espace des colonnes** (image) de $\mathbf{A}$ est
  $\operatorname{span}\{\mathbf{u}_1,\ldots,\mathbf{u}_r\}$, car toute sortie
  $\mathbf{A}\mathbf{x}=\sum_{i\le r}\sigma_i(\mathbf{v}_i^\top\mathbf{x})\mathbf{u}_i$
  est combinaison linéaire de ces vecteurs, et chacun d'eux est atteint via
  $\mathbf{u}_i=\mathbf{A}(\mathbf{v}_i/\sigma_i)$.

<!--en:0e5550ad-->
* Le **noyau** de $\mathbf{A}$ est
  $\operatorname{span}\{\mathbf{v}_{r+1},\ldots,\mathbf{v}_n\}$, car d'après la
  même formule $\mathbf{A}\mathbf{x}=\mathbf{0}$ équivaut à
  $\mathbf{v}_i^\top\mathbf{x}=0$ pour tout $i\le r$ (les $\mathbf{u}_i$ étant
  linéairement indépendants et les $\sigma_i$ strictement positifs), ce qui
  signifie que $\mathbf{x}$ est orthogonal à $\mathbf{v}_1,\ldots,\mathbf{v}_r$.

<!--en:fa36ab35-->
* L'**espace des lignes** (espace des colonnes de $\mathbf{A}^\top$) est
  $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_r\}$ et le **noyau à
  gauche** (noyau de $\mathbf{A}^\top$) est
  $\operatorname{span}\{\mathbf{u}_{r+1},\ldots,\mathbf{u}_m\}$, en appliquant
  les deux mêmes arguments à
  $\mathbf{A}^\top=\mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$, ce qui
  échange simplement les rôles des $\mathbf{u}_i$ et des $\mathbf{v}_i$.

<!--en:d299833e-->
Il en résulte un portrait remarquablement net de toute application linéaire.
L'espace d'entrée se décompose en somme directe orthogonale de deux
sous-espaces : l'espace des lignes, de dimension $r$, et le noyau, de dimension
$(n-r)$. De même, l'espace de sortie se scinde entre l'espace des colonnes, de
dimension $r$, et le noyau à gauche, de dimension $(m-r)$. Sur l'espace des
lignes, $\mathbf{A}$ envoie chaque $\mathbf{v}_i$ sur $\sigma_i\mathbf{u}_i$,
réalisant une bijection sur l'espace des colonnes ; tout vecteur du noyau est
envoyé sur zéro.

<!--en:cfd22fc9-->
Pour l'observer dans le cas non trivial le plus simple, reprenons la matrice
singulière
$\mathbf{B}=\left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ de la
:numref:`sec_mdl-linear-maps`. Sa matrice de Gram
$\left(\begin{smallmatrix}20&10\\10&5\end{smallmatrix}\right)$ a pour valeurs
propres 25 et 0, de sorte que $\sigma_1=5$, $\sigma_2=0$ et $r=1$. Les quatre
sous-espaces sont les droites engendrées par

<!--en:32931c56-->
Ici, l'espace des colonnes est la droite $y=2x$ dirigée par $\mathbf{u}_1$, et
le noyau à gauche est la droite perpendiculaire dirigée par $\mathbf{u}_2$.
Dans le plan d'entrée, le noyau est la droite dirigée par $(1,-2)$,
perpendiculaire à la ligne $(2,1)$ qui engendre l'espace des lignes. La
:numref:`fig_mdl-la-svd-subspaces` illustre cette géométrie générale ; comme
nous le verrons à la :numref:`subsec_mdl-pseudoinverse`, la pseudo-inverse se
contente de parcourir en sens inverse cette bijection entre l'espace des lignes
et l'espace des colonnes.

<!--en:5f330662-->
![Les quatre sous-espaces fondamentaux. $\mathbf{A}$ applique bijectivement l'espace des lignes $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_r\}$ sur l'espace des colonnes $\operatorname{span}\{\mathbf{u}_1,\dots,\mathbf{u}_r\}$ selon $\mathbf{v}_i\mapsto\sigma_i\mathbf{u}_i$, et envoie le noyau sur zéro. La pseudo-inverse $\mathbf{A}^{+}$ (en tirets) parcourt l'application à rebours, $\sigma_i\mathbf{u}_i\mapsto\mathbf{v}_i$, et envoie le noyau à gauche sur zéro.](../img/mdl-la-svd-subspaces.svg)

<!--en:4cc5fccf-->
**Rang numérique.** En arithmétique à virgule flottante, on ne peut s'attendre
à ce qu'une matrice mathématiquement de rang déficient présente des valeurs
singulières littéralement égales à zéro ; les erreurs d'arrondi laissent en
général de minuscules valeurs résiduelles de l'ordre de
$\epsilon_{\text{mach}}\sigma_1$. En pratique, le rang est donc déterminé au
moyen d'un seuil. La fonction `np.linalg.matrix_rank` de NumPy compte les
valeurs singulières strictement supérieures à
$\sigma_1\max(m,n)\,\epsilon_{\text{mach}}$, tolérance qui s'adapte
naturellement à la fois à la plus grande valeur singulière et aux dimensions de
la matrice. Voyons à quoi ressemblent concrètement les valeurs singulières
« nulles » d'une matrice $4\times4$ de rang 2.

<!--en:f4dd954c-->
Deux valeurs singulières sont d'ordre unité, tandis que les deux autres ne sont
que du bruit d'arrondi : $10^{-15}$ ou moins, bien en deçà du seuil de
tolérance. Il arrive que les arrondis laissent l'une d'elles exactement à zéro,
mais rarement les deux à la fois. Compter les zéros exacts fausserait donc le
diagnostic, tandis que le seuillage restitue le véritable rang 2.

<!--en:0074b762-->
## Approximation de faible rang

<!--en:a314113a-->
### Meilleure approximation de faible rang

<!--en:d86b51f8-->
Revenons à présent à la photographie de chat évoquée au début de la section :
lesquels des termes de rang un devons-nous conserver si nous n'en gardons que
vingt ? La somme dyadique de l':eqref:`eq_mdl-svd-dyadic` range déjà les
composantes de $\mathbf{A}$ de la plus lourde à la plus légère, si bien que le
candidat naturel consiste à retenir les $k$ premiers termes. On obtient ainsi
la *SVD tronquée*,

<!--en:aa89522a-->
La matrice $\mathbf{A}_k$ est de rang au plus $k$, et son stockage ne requiert
que $k$ valeurs singulières, $k$ colonnes de longueur $m$ et $k$ colonnes de
longueur $n$, soit un total de $k(m+n+1)$ nombres au lieu de $mn$. Pour notre
photographie $400\times500$ avec $k=20$, cela représente 18 020 nombres sur
200 000. Deux questions surgissent aussitôt : quelle est l'ampleur de l'erreur
d'approximation, et une matrice de rang $k$ plus astucieuse pourrait-elle faire
encore mieux ?

<!--en:93f91be8-->
**Les normes matricielles exprimées par les valeurs singulières.** Pour mesurer
une erreur d'approximation, il nous faut une norme matricielle. La norme de
Frobenius introduite à la :numref:`sec_linear-algebra`,
$\|\mathbf{A}\|_F^2=\sum_{ij}a_{ij}^2$, additionne les carrés des normes
euclidiennes des colonnes de $\mathbf{A}$, qui sont les coefficients diagonaux
de $\mathbf{A}^\top\mathbf{A}$ ; ainsi
$\|\mathbf{A}\|_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$. En y
reportant la SVD et en utilisant l'invariance cyclique de la trace
(:numref:`sec_mdl-linear-maps`) pour faire passer $\mathbf{V}$ de l'autre côté,
nous obtenons

<!--en:66067072-->
La norme de Frobenius est donc la racine carrée de la somme des carrés des
valeurs singulières, ce qui montre immédiatement qu'une multiplication à gauche
ou à droite par une matrice orthogonale la laisse inchangée. Pour le
cisaillement, $1+1+0+1=3=\varphi^2+\varphi^{-2}$. Parallèlement, la norme
spectrale n'est autre que la plus grande valeur singulière,
$\|\mathbf{A}\|_2=\sigma_1$, d'après l':eqref:`eq_mdl-sigma1-variational`.

<!--en:c18b13f4-->
Les deux normes étant désormais exprimées à l'aide des valeurs singulières,
nous pouvons énoncer le théorème d'approximation central de l'algèbre linéaire.

<!--en:93d32511-->
**Théorème (Eckart-Young-Mirsky).** *Posons $\sigma_i=0$ pour $i>r$. Pour tout
$k\ge0$, la plus petite erreur en norme spectrale atteignable par une matrice
de rang au plus $k$ vaut*

<!--en:2208ecb1-->
*et le plus petit carré d'erreur de Frobenius vaut
$\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i>k}\sigma_i^2$.
Ces deux minimums sont atteints par la SVD tronquée $\mathbf{B}=\mathbf{A}_k$.*

<!--en:d4bf4831-->
En bref, aucune matrice de rang $k$ ne peut surpasser la SVD tronquée pour
l'une ou l'autre norme : l'erreur de la meilleure approximation de rang $k$ est
égale à la première valeur singulière omise (en norme spectrale), ou à
l'énergie cumulée de toutes les valeurs singulières omises (en norme de
Frobenius). Eckart et Young ont démontré le cas de la norme de Frobenius
:cite:`Eckart.Young.1936`, et Mirsky l'a ensuite étendu à toute norme
invariante par multiplication orthogonale des deux côtés :cite:`Mirsky.1960`.
Nous démontrons d'abord la borne en norme spectrale ; la borne de Frobenius en
découle ensuite proprement grâce à un ingrédient supplémentaire, l'inégalité de
Weyl, qui tombe directement du même raisonnement.

<!--en:fcfbd92f-->
Avant de rédiger la démonstration générale, visualisons le cas $n=3$ et $k=1$.
Toute matrice $\mathbf{B}$ de rang un écrase un plan entier d'entrées sur zéro,
tandis que les deux premiers vecteurs singuliers à droite de $\mathbf{A}$
engendrent un second plan. Dans $\mathbb{R}^3$, deux plans passant par
l'origine se coupent nécessairement suivant au moins une droite. Le long de
cette droite, $\mathbf{B}$ renvoie zéro alors que $\mathbf{A}$ étire chaque
vecteur d'au moins $\sigma_2$, de sorte que $\mathbf{A}-\mathbf{B}$ doit étirer
au moins un vecteur unitaire d'un facteur supérieur ou égal à $\sigma_2$
(:numref:`fig_mdl-la-svd-dimension-count`). La démonstration ci-dessous ne fait
que transposer ce décompte de dimensions en dimension $n$.

<!--en:c04b9e2f-->
![Décompte de dimensions au cœur du théorème d'Eckart-Young pour $n=3$, $k=1$ : le plan $\ker\mathbf{B}$ et le plan engendré par les deux premiers vecteurs singuliers à droite se coupent nécessairement suivant une droite. Sur cette droite, $\mathbf{B}$ s'annule tandis que $\mathbf{A}$ étire encore d'au moins $\sigma_2$.](../img/mdl-la-svd-dimension-count.svg)

<!--en:900e34e7-->
**Démonstration (norme spectrale).** *Premièrement, la troncature atteint
$\sigma_{k+1}$.* Le résidu
$\mathbf{A}-\mathbf{A}_k=\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ est
déjà écrit sous forme de SVD compacte, de plus grande valeur singulière
$\sigma_{k+1}$, de sorte que $\|\mathbf{A}-\mathbf{A}_k\|_2=\sigma_{k+1}$
d'après l':eqref:`eq_mdl-sigma1-variational`. De même,
l':eqref:`eq_mdl-frobenius-singular` donne
$\|\mathbf{A}-\mathbf{A}_k\|_F^2=\sum_{i>k}\sigma_i^2$.

<!--en:7357527d-->
*Deuxièmement, aucune matrice de rang au plus $k$ ne peut faire mieux.* Si
$k\ge r$, l'erreur est nulle et il n'y a rien à démontrer ; supposons donc
$k<r$ et considérons une matrice vérifiant $\operatorname{rank}\mathbf{B}\le k$.
D'après le théorème du rang (:numref:`sec_mdl-linear-maps`), le noyau
$\mathcal{K}=\ker\mathbf{B}$ est de dimension au moins $n-k$. D'autre part, le
sous-espace $\mathcal{V}=\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_{k+1}\}$
engendré par les $k+1$ premiers vecteurs singuliers à droite est de dimension
$k+1$. Comme la somme de ces deux dimensions dépasse $n$, ces deux sous-espaces
possèdent nécessairement un vecteur non nul en commun :

<!--en:adafd794-->
où l'égalité est la formule de Grassmann pour deux sous-espaces et l'inégalité
traduit $\dim(\mathcal{K}+\mathcal{V})\le n$. (Pour vérifier cette formule de
dimension, il suffit de compléter séparément une base de
$\mathcal{K}\cap\mathcal{V}$ en une base de $\mathcal{K}$ et en une base de
$\mathcal{V}$ ; la réunion des vecteurs obtenus est libre, engendre
$\mathcal{K}+\mathcal{V}$ et compte
$\dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}\cap\mathcal{V})$ vecteurs.)
Choisissons un vecteur unitaire $\mathbf{x}\in\mathcal{K}\cap\mathcal{V}$ et
décomposons-le sous la forme $\mathbf{x}=\sum_{i\le k+1}c_i\mathbf{v}_i$ avec
$\sum_i c_i^2=1$. Alors $\mathbf{B}\mathbf{x}=\mathbf{0}$ et, en utilisant
$\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ ainsi que l'orthonormalité des
$\mathbf{u}_i$,

<!--en:45c3494d-->
Par conséquent,
$\|\mathbf{A}-\mathbf{B}\|_2\ge\|(\mathbf{A}-\mathbf{B})\mathbf{x}\|=\|\mathbf{A}\mathbf{x}\|\ge\sigma_{k+1}$.
$\blacksquare$

<!--en:f49f1112-->
L'argument géométrique mérite d'être résumé en une phrase : toute matrice
concurrente $\mathbf{B}$ de rang $k$ annule nécessairement au moins une
direction appartenant au sous-espace engendré par les $k+1$ premiers vecteurs
singuliers à droite, or $\mathbf{A}$ étire chaque direction de ce sous-espace
d'au moins $\sigma_{k+1}$. Pour le cisaillement $\mathbf{T}$ avec $k=1$, la
troncature
$\mathbf{T}_1=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}\varphi&\varphi^2\\1&\varphi\end{smallmatrix}\right)\approx\left(\begin{smallmatrix}0.724&1.171\\0.447&0.724\end{smallmatrix}\right)$
commet une erreur de $1/\varphi=0.618$ pour chacune des deux normes (le résidu
étant de rang un, ses normes spectrale et de Frobenius coïncident), et aucune
matrice de rang un ne peut s'en approcher davantage.

<!--en:6c64e862-->
Pour achever la démonstration du théorème en norme de Frobenius, nous tirons
d'abord une inégalité générale de perturbation de la borne spectrale que nous
venons d'établir.

<!--en:0f64085d-->
**Lemme (inégalité de Weyl pour les valeurs singulières).** *Pour tout couple
de matrices $\mathbf{X},\mathbf{Y}$ de même forme et tous indices $i,j\ge1$
vérifiant $i+j-1\le\min(m,n)$,*

<!--en:f2c571f5-->
**Démonstration.** Soient $\mathbf{X}_{i-1}$ et $\mathbf{Y}_{j-1}$ les SVD
tronquées de l':eqref:`eq_mdl-truncated-svd` (avec $\mathbf{X}_0=\mathbf{0}$).
Leur somme $\mathbf{X}_{i-1}+\mathbf{Y}_{j-1}$ est de rang au plus $i+j-2$ ;
appliquer la minoration en norme spectrale à $\mathbf{X}+\mathbf{Y}$ pour
$k=i+j-2$ donne donc
$\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\|\mathbf{X}+\mathbf{Y}-\mathbf{X}_{i-1}-\mathbf{Y}_{j-1}\|_2$.
Par l'inégalité triangulaire et la partie directe d'Eckart-Young, le membre de
droite est majoré par
$\|\mathbf{X}-\mathbf{X}_{i-1}\|_2+\|\mathbf{Y}-\mathbf{Y}_{j-1}\|_2=\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y})$.
$\blacksquare$

<!--en:b4337401-->
En clair, ajouter $\mathbf{Y}$ à $\mathbf{X}$ ne peut élever la $(i+j-1)$-ième
valeur singulière au-dessus de la $i$-ième valeur singulière de $\mathbf{X}$
que d'au plus $\sigma_j(\mathbf{Y})$. Poser $j=1$ et appliquer l'inégalité dans
les deux sens montre que perturber une matrice par $\mathbf{Y}$ ne déplace
aucune valeur singulière de plus de $\|\mathbf{Y}\|_2$ :cite:`Horn.Johnson.2012` ;
l'exercice :exref:`ex_mdl-svd-low-rank-weyl-perturbation` en détaille la
démonstration.

<!--en:d75344c7-->
**Démonstration (norme de Frobenius).** Appliquons le lemme de Weyl à
$\mathbf{X}=\mathbf{A}-\mathbf{B}$, $\mathbf{Y}=\mathbf{B}$ et $j=k+1$. Comme
$\operatorname{rank}\mathbf{B}\le k$, nous avons $\sigma_{k+1}(\mathbf{B})=0$,
d'où $\sigma_{k+i}(\mathbf{A})\le\sigma_i(\mathbf{A}-\mathbf{B})$ pour tout
$i\ge1$. En élevant au carré, en sommant sur $i$, puis en appliquant
l':eqref:`eq_mdl-frobenius-singular`,

<!--en:5abcff95-->
borne qui est atteinte par la troncature $\mathbf{A}_k$. $\blacksquare$

<!--en:1cadbd57-->
**Unicité du minimiseur.** Une nuance importante sépare les deux normes. En
norme spectrale, la meilleure approximation de rang $k$ n'est jamais unique dès
que $k\ge1$ et $\sigma_{k+1}>0$ : pour $\mathbf{A}=\operatorname{diag}(3,2,1)$
et $k=1$, toute matrice $\mathbf{B}=\operatorname{diag}(3+t,0,0)$ avec
$|t|\le1$ vérifie $\|\mathbf{A}-\mathbf{B}\|_2=\max(|t|,2,1)=2=\sigma_2$. En
norme de Frobenius, au contraire, $\mathbf{A}_k$ est l'*unique* minimiseur dès
que $\sigma_k>\sigma_{k+1}$ ou $\sigma_{k+1}=0$ (auquel cas
$\mathbf{A}_k=\mathbf{A}$) :cite:`Golub.Van-Loan.1996`. Cette unicité est l'une
des raisons pour lesquelles l'analyse en composantes principales, que nous
abordons ensuite, est formulée en norme de Frobenius.

<!--en:c4480424-->
Mettons maintenant ce théorème à l'épreuve sur notre photographie de chat
$400\times500$. Le théorème d'Eckart-Young fixe l'erreur spectrale de chaque
troncature à $\sigma_{k+1}$, mais ne dit ni à quelle vitesse décroissent les
valeurs singulières d'une image réelle, ni à quel point une approximation
concurrente naturelle de rang $k$ fait moins bien. La cellule ci-dessous charge
`img/cat1.jpg`, la convertit en niveaux de gris au moyen des coefficients
usuels de luminance pour le rouge, le vert et le bleu, et construit les
troncatures avec `np.einsum` (qui multiplie ses arguments et somme sur tout
indice omis après la flèche ; comme la ligne $i$ de `Vt` vaut
$\mathbf{v}_i^\top$, `'i,mi,in->mn'` calcule la somme dyadique).

<!--en:ae5b5bb0-->
L'erreur spectrale coïncide avec $\sigma_{k+1}$ à chaque rang, comme garanti,
et le rang 20 ne stocke que 9 % des nombres pour une erreur relative de 8 %.
Sur la :numref:`fig_mdl-la-eckart-young`, le chat n'est qu'une tache claire au
rang 1, devient une silhouette reconnaissable à quatre pattes au rang 5, et
apparaît sans ambiguïté comme un chat allongé sur le dos dès le rang 20. Le
panneau gauche révèle pourquoi si peu de termes suffisent : sur la première
centaine d'indices, les valeurs singulières décroissent approximativement selon
une loi de puissance, $\sigma_i\propto i^{-1.1}$.

<!--en:af0703e5-->
![Théorème d'Eckart-Young appliqué à une photographie $400\times500$. À gauche : les valeurs singulières décroissent approximativement en loi de puissance (axes log-log ; la bande grisée signale les vingt valeurs conservées dans le panneau de rang 20). À droite : les troncatures $\mathbf{A}_k$ accompagnées de leur erreur relative de Frobenius et de la fraction $k(m+n+1)/mn$ des nombres initiaux qu'elles stockent.](../img/mdl-la-eckart-young.svg)

<!--en:b59687a6-->
**Le rapport d'énergie.** La formule d'erreur de Frobenius fournit une règle
pratique pour choisir $k$. La fraction de l'« énergie » quadratique totale
$\sum_i\sigma_i^2$ conservée par la troncature de rang $k$ vaut

<!--en:89a75956-->
ce qui signifie que l'erreur relative de Frobenius est la racine carrée du
complément à un du rapport d'énergie. Conserver 95 % de l'énergie correspond
ainsi à une erreur relative de $\sqrt{0.05}\approx22\%$, tandis qu'en conserver
99 % ramène l'erreur à 10 %. Il faut toutefois interpréter ce rapport avec
discernement. Sur la photographie, $\sigma_1^2$ représente à lui seul 89 % de
l'énergie parce qu'une image uniforme est de rang un (toutes ses lignes étant
identiques) et que la luminosité moyenne de la photo est élevée, si bien que la
première dyade capte essentiellement cette moyenne. Le rang 4 retient déjà 95 %
de l'énergie (pour 21 % d'erreur relative), alors qu'une fois retranchée la
valeur moyenne des pixels, atteindre 95 % requiert le rang 8 au lieu de 4
(comme nous le vérifierons à la :numref:`subsec_mdl-spectrum-control`). Il
convient donc toujours de vérifier si $\sigma_1$ est dominée par une moyenne non
nulle, ou de soustraire la moyenne au préalable, exactement comme le fait
l'analyse en composantes principales.

<!--en:36b18338-->
Pour mesurer le gain procuré par Eckart-Young face à un schéma naïf de rang 20,
les dernières lignes de la cellule sélectionnent les 20 colonnes effectives de
la photographie de plus grande norme et projettent chaque colonne sur le
sous-espace qu'elles engendrent (principe des décompositions CUR, qui
approchent une matrice à l'aide de sous-ensembles de ses propres lignes et
colonnes). Son erreur relative atteint 0,31 (soit près de quatre fois pire que
le 0,08 de la SVD tronquée).

<!--en:d2716bb4-->
**La troncature comme débruitage.** La compression n'est pas la seule raison de
tronquer une SVD ; le débruitage en est une autre. Supposons qu'une matrice
observée de taille $m\times n$ ($m\le n$) soit la somme d'un signal de faible
rang et d'un bruit aléatoire, $\mathbf{A}=\mathbf{B}+\mathbf{N}$, où les
coefficients de $\mathbf{N}$ sont indépendants, centrés et d'écart-type
$\sigma_{\text{noise}}$. D'après la loi de Marchenko-Pastur de la
:numref:`subsec_mdl-sample-covariance-mp` appliquée à
$\mathbf{N}\mathbf{N}^\top/n$, les valeurs singulières d'une grande matrice de
bruit se concentrent dans l'intervalle
$[(\sqrt n-\sqrt m)\sigma_{\text{noise}},(\sqrt n+\sqrt m)\sigma_{\text{noise}}]$.
Les composantes du signal dont les valeurs singulières émergent nettement
au-dessus du bord supérieur se détachent clairement du spectre de bruit, tandis
que les plus faibles s'y noient. Pour des matrices carrées à niveau de bruit
connu, Gavish et Donoho ont démontré que le seuil dur asymptotiquement optimal
vaut $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}\approx2.309\sqrt
n\,\sigma_{\text{noise}}$, légèrement au-dessus du bord supérieur du bruit
$2\sqrt n\,\sigma_{\text{noise}}$ :cite:`Gavish.Donoho.2014`. L'exercice
:exref:`ex_mdl-svd-low-rank-optimal-hard-threshold` établit la constante
$4/\sqrt3$.

<!--en:d5af3c15-->
### Analyse en composantes principales

<!--en:713127de-->
Supposons que nous disposions d'un jeu de données dont les exemples forment les
lignes d'une matrice $\mathbf{X}\in\mathbb{R}^{n\times d}$, avec $n$ points de
données et $d$ caractéristiques. Bien souvent, l'essentiel de la variabilité
des données se concentre le long de quelques directions seulement. Deux
questions naturelles se posent : quelle direction unitaire capte la plus grande
variance des données, et quel sous-espace affine de dimension $k$ approche le
nuage de points avec la plus petite erreur quadratique ? Étonnamment, ces deux
questions admettent exactement la même réponse : la SVD tronquée des données
centrées.

<!--en:b9629589-->
**Centrage.** Fixons d'abord un sous-espace vectoriel quelconque de dimension
$k$, de projecteur orthogonal $\mathbf{P}$, et cherchons quel décalage
$\mathbf{c}$ minimise l'erreur quadratique totale de reconstruction
$\sum_i\|(\mathbf{I}-\mathbf{P})(\mathbf{x}_i-\mathbf{c})\|^2$. Cet objectif
est une fonction quadratique convexe de $\mathbf{c}$, dont le gradient
$-2(\mathbf{I}-\mathbf{P})\sum_i(\mathbf{x}_i-\mathbf{c})$ s'annule en la
moyenne empirique $\mathbf{c}=\bar{\mathbf{x}}$, quel que soit $\mathbf{P}$. Le
meilleur sous-espace affine passe donc toujours par la moyenne, de sorte que
nous commençons par *centrer* les données :
$\tilde{\mathbf{X}}=\mathbf{X}-\mathbf{1}\bar{\mathbf{x}}^\top$. Sa matrice de
covariance empirique est la matrice symétrique semi-définie positive
$\mathbf{C}=\tfrac1n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$. (Adopter le
facteur sans biais $\tfrac1{n-1}$ multiplie toutes les valeurs propres par une
même constante et ne modifie ni les directions principales ni la part de
variance qu'elles expliquent.)

<!--en:8c725c8f-->
**Proposition (ACP via Rayleigh).** *Parmi tous les vecteurs unitaires
$\mathbf{w}$, la variance projetée
$\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$
est maximisée par le vecteur propre dominant de $\mathbf{C}$, qui coïncide avec
le premier vecteur singulier à droite $\mathbf{v}_1$ de $\tilde{\mathbf{X}}$,
pour une variance maximale égale à $\sigma_1^2/n$.*

<!--en:bb618499-->
**Démonstration.** Projeter un point centré sur $\mathbf{w}$ fournit la
coordonnée scalaire $\tilde{\mathbf{x}}^\top\mathbf{w}$, dont la variance
empirique vaut
$\tfrac1n\sum_i(\tilde{\mathbf{x}}_i^\top\mathbf{w})^2=\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$.
D'après la proposition de Rayleigh de la :numref:`subsec_mdl-rayleigh`, cette
forme quadratique atteint son maximum au vecteur propre dominant de
$\mathbf{C}$, où elle vaut $\lambda_1(\mathbf{C})$. Or, d'après
l':eqref:`eq_mdl-svd-gram`,
$\mathbf{C}=\tfrac1n\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$,
de sorte que les vecteurs propres de $\mathbf{C}$ sont les vecteurs singuliers
à droite $\mathbf{v}_i$ de $\tilde{\mathbf{X}}$ et ses valeurs propres valent
$\sigma_i^2/n$. $\blacksquare$

<!--en:f94c8024-->
Parmi les vecteurs unitaires orthogonaux à $\mathbf{v}_1$, la variance est
maximisée par $\mathbf{v}_2$, et une récurrence immédiate livre les $k$
premières *directions principales* $\mathbf{v}_1,\ldots,\mathbf{v}_k$, la
composante $i$ expliquant une variance $\sigma_i^2/n$. Examinons à présent
l'erreur de reconstruction. Projeter chaque point centré sur
$\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_k\}$ revient à multiplier
$\tilde{\mathbf{X}}$ à droite par $\mathbf{V}_k\mathbf{V}_k^\top$. Comme
$\mathbf{V}^\top\mathbf{V}_k$ sélectionne les $k$ premières colonnes de
l'identité,

<!--en:e55917e2-->
Projeter sur les $k$ premières directions principales revient donc exactement à
prendre la SVD tronquée au rang $k$ des données centrées. D'après le théorème
d'Eckart-Young en norme de Frobenius, aucune autre projection, ni même aucune
autre matrice de rang $k$, ne peut reconstruire les points centrés avec une
erreur quadratique moindre. La variance écartée $\sum_{i>k}\sigma_i^2/n$ égale
l'erreur quadratique moyenne de reconstruction, et la part de variance
expliquée n'est autre que le rapport d'énergie de l':eqref:`eq_mdl-energy-ratio`
évalué sur $\tilde{\mathbf{X}}$.

<!--en:ace4706c-->
La :numref:`fig_mdl-la-pca` représente un nuage de 300 points d'écarts-types 3
et 0,8 le long d'axes tournés de $\pi/5=36^\circ$, ainsi que ses deux axes
principaux. En population, la première direction concentre
$9/9.64\approx93.4\%$ de la variance et s'aligne sur le grand axe. La cellule
ci-dessous vérifie avec quelle précision un échantillon fini de 300 points
retrouve ces quantités.

<!--en:45926ed7-->
![Nuage de 300 points centré en $(1,0.6)$, d'écarts-types 3 et 0,8 selon des axes tournés de $36^\circ$, et ses axes principaux tracés à partir de la moyenne, chacun de longueur égale à deux écarts-types $2\sigma_i/\sqrt{n}$. Le premier axe pointe dans la direction de variance maximale.](../img/mdl-la-pca.svg)

<!--en:eb56a887-->
D'un tirage aléatoire à l'autre, la première direction principale explique
environ 91 % à 95 % de la variance et tombe à quelques degrés du véritable
grand axe. Si nous oublions de centrer les données, en revanche, le premier
vecteur singulier bascule vers la moyenne du nuage dès que le décalage de cette
moyenne dépasse la dispersion des points ; il décrit alors *où* se situe le
nuage plutôt que *comment* il varie. L'exercice
:exref:`ex_mdl-svd-low-rank-centering-pca` quantifie cet effet.

<!--en:cb16e640-->
## Résolution de systèmes linéaires par la SVD

<!--en:a8b1ed70-->
### Pseudo-inverse et moindres carrés

<!--en:4e9c3e4a-->
Un système linéaire $\mathbf{A}\mathbf{x}=\mathbf{b}$ comportant plus
d'équations que d'inconnues n'admet généralement aucune solution exacte, tandis
qu'un système comportant moins d'équations que d'inconnues en possède une
infinité. Dans les deux situations, nous cherchons la solution au sens des
moindres carrés introduite à la :numref:`sec_mdl-geometry-linear-algebraic-ops`
(en notant la cible $\mathbf{b}$ plutôt que $\mathbf{y}$),

<!--en:95b8d1f1-->
et chaque fois que plusieurs vecteurs $\mathbf{x}$ réalisent le même résidu
minimal, nous retenons celui de plus petite norme.

<!--en:5f298f1e-->
Examinons d'abord l'exemple sous-déterminé le plus simple : une seule équation
à deux inconnues, $x_1+x_2=2$. Ses solutions forment une droite entière, sur
laquelle le résidu est partout nul. Quel point de cette droite choisir ? Ici
$\mathbf{A}=(1\;\;1)$ possède une unique valeur singulière non nulle
$\sigma_1=\sqrt2$, associée au vecteur singulier à droite
$\mathbf{v}_1=(1,1)/\sqrt2$ et à $u_1=1$. L'équation fixe la coordonnée de
$\mathbf{x}$ suivant $\mathbf{v}_1$ à $\sqrt2$, tandis que sa coordonnée
suivant la direction du noyau $\mathbf{v}_2=(1,-1)/\sqrt2$ n'a aucun effet sur
le résidu. Annuler cette coordonnée libre fournit $(1,1)$, pied de la
perpendiculaire abaissée de l'origine sur la droite, de norme $\sqrt2$ ; toute
autre solution $(1+t,1-t)$ possède un carré de norme strictement supérieur,
égal à $2+2t^2$ (:numref:`fig_mdl-la-min-norm`).

<!--en:b8a0c51e-->
![Moindres carrés à une équation et deux inconnues. Tout point de la droite est solution de $x_1+x_2=2$ ; la pseudo-inverse renvoie le plus proche de l'origine, pied de la perpendiculaire.](../img/mdl-la-min-norm.svg)

<!--en:1f796974-->
La règle générale inverse tout simplement chaque valeur singulière non nulle et
transpose les facteurs orthogonaux. La *pseudo-inverse de Moore-Penrose* de
$\mathbf{A}$ est définie par

<!--en:63f78361-->
où $\boldsymbol{\Sigma}^{+}$ est de forme $n\times m$, transposée de celle de
$\boldsymbol{\Sigma}$. Géométriquement, $\mathbf{A}^{+}$ inverse chaque
étirement inversible et envoie le noyau à gauche sur zéro. Pour le cisaillement,
$\mathbf{T}^{+}=\mathbf{T}^{-1}=\left(\begin{smallmatrix}1&-1\\0&1\end{smallmatrix}\right)$ ;
pour $\mathbf{A}=(1\;\;1)$,
$\mathbf{A}^{+}=\mathbf{v}_1\sigma_1^{-1}u_1=(\tfrac12,\tfrac12)^\top$, de
sorte que $\mathbf{A}^{+}\cdot2=(1,1)$.

<!--en:81e3b766-->
**Proposition (moindres carrés de norme minimale).** *Parmi tous les
minimiseurs de $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|$, l'unique minimiseur de
plus petite norme est $\hat{\mathbf{x}}=\mathbf{A}^{+}\mathbf{b}$.*

<!--en:e0de77af-->
**Démonstration.** Effectuons un changement de variables vers les bases
singulières en posant $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ et
$\mathbf{c}=\mathbf{U}^\top\mathbf{b}$. Comme $\mathbf{U}$ est orthogonale,
elle préserve les normes euclidiennes, d'où

<!--en:0e7f86a1-->
Passer dans les bases singulières découple le système en équations scalaires
indépendantes. La première somme est minimisée terme à terme en posant
$y_i=c_i/\sigma_i$ pour $i\le r$. La seconde somme est une constante fixée,
correspondant à la composante de $\mathbf{b}$ extérieure à l'espace des
colonnes, qu'aucun choix de $\mathbf{x}$ ne peut réduire. Par ailleurs, les
coordonnées $y_i$ d'indice $i>r$ n'interviennent pas dans le résidu ; comme
$\|\mathbf{x}\|=\|\mathbf{y}\|$, les annuler fournit l'unique minimiseur de
plus petite norme. Ce choix s'écrit
$\mathbf{y}=\boldsymbol{\Sigma}^{+}\mathbf{c}$, soit en revenant aux variables
initiales
$\hat{\mathbf{x}}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top\mathbf{b}=\mathbf{A}^{+}\mathbf{b}$.
$\blacksquare$

<!--en:35587565-->
Dans les bases singulières, minimiser le résidu et minimiser la norme portent
sur des ensembles disjoints de coordonnées ($i\le r$ d'un côté, $i>r$ de
l'autre), si bien que les deux objectifs sont atteints simultanément. Lorsque
$\mathbf{A}$ est carrée et inversible, chaque $\sigma_i$ est strictement
positive et
$\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top=\mathbf{A}^{-1}$.
Cependant, cette même formule met à nu le danger principal des moindres
carrés : diviser par une minuscule valeur singulière $\sigma_i$ multiplie tout
bruit affectant $\mathbf{b}$ suivant $\mathbf{u}_i$ par $1/\sigma_i$.

<!--en:a18ef6a0-->
Deux remèdes classiques maîtrisent ces directions instables. La *régression
ridge* minimise $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2+\lambda\|\mathbf{x}\|^2$
pour $\lambda>0$, ce qui donne
$\mathbf{x}_\lambda=(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b}$.
La *pseudo-inverse tronquée* $\mathbf{x}_k$ ne conserve quant à elle que les
$k$ premiers termes singuliers de $\mathbf{A}^{+}\mathbf{b}$. En reportant la
SVD et en observant que
$\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}+\lambda\mathbf{I})\mathbf{V}^\top$,
les deux solutions prennent une forme limpide de filtrage spectral :

<!--en:3b731726-->
Toutes deux partent des termes non régularisés
$\mathbf{u}_i^\top\mathbf{b}/\sigma_i$ de la pseudo-inverse. La régression
ridge pondère la composante $i$ par le facteur de filtrage régulier
$\sigma_i^2/(\sigma_i^2+\lambda)$, qui reste proche de 1 lorsque
$\sigma_i^2\gg\lambda$ et tend vers 0 lorsque $\sigma_i^2\ll\lambda$ ; la
troncature applique une fonction échelon brutale valant 1 ou 0. Pour
$\lambda=1$, des valeurs singulières égales à $3$, $1$ et $0.3$ reçoivent des
facteurs de filtrage égaux à $0.9$, $0.5$ et $0.083$. Pour un modèle linéaire
entraîné avec la perte quadratique, la décroissance des poids
(:numref:`sec_weight_decay`) coïncide exactement avec la régression ridge, et
ces facteurs de filtrage montrent précisément quelles directions elle amortit.

<!--en:52285a07-->
**Les équations normales.** La voie classique des manuels pour résoudre un
problème de moindres carrés passe par les équations normales
$\mathbf{A}^\top\mathbf{A}\mathbf{x}=\mathbf{A}^\top\mathbf{b}$. Pour toute
matrice $\mathbf{A}$, leurs solutions sont exactement les minimiseurs au sens
des moindres carrés (puisque
$\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})=\mathbf{0}$ exprime que le
résidu est orthogonal à l'espace des colonnes), et la solution est unique dès
que $\mathbf{A}$ est de plein rang colonne. Sur le plan numérique, toutefois,
former $\mathbf{A}^\top\mathbf{A}$ est une mauvaise idée car cela élève au
carré le nombre de conditionnement (:numref:`subsec_mdl-condition-number`). Les
bibliothèques modernes résolvent donc les problèmes de moindres carrés à l'aide
de la SVD ou d'une factorisation QR.

<!--en:e3b138d3-->
Testons la pseudo-inverse sur un système surdéterminé et sur un système
sous-déterminé. Le premier ajuste une droite $b\approx x_1+x_2 t$ aux quatre
observations $\mathbf{b}=(6,5,7,10)$ relevées en $t=1,2,3,4$ ; le second est
notre unique équation $x_1+x_2=2$.

<!--en:b54fea9d-->
La pseudo-inverse et `np.linalg.lstsq` s'accordent sur la droite ajustée
$3.5+1.4t$, avec un résidu de $\sqrt{4.2}\approx2.049$, et pour l'équation
unique la pseudo-inverse renvoie bien le pied de la perpendiculaire, $(1,1)$.

<!--en:57bea96c-->
### Le nombre de conditionnement

<!--en:c66e5bf6-->
En pratique, les coefficients d'un système linéaire proviennent de mesures
bruitées ou d'arrondis en précision finie. Avant de faire confiance à une
solution calculée, il nous faut savoir dans quelle mesure une infime variation
des données peut altérer le résultat. Un simple système $2\times2$ révèle à
quel point l'amplification peut être spectaculaire. Considérons
$\mathbf{K}\mathbf{x}=\mathbf{b}$ avec
$\mathbf{K}=\left(\begin{smallmatrix}1&1\\1&1.0001\end{smallmatrix}\right)$ et
$\mathbf{b}=(2,2.0001)$. Sa solution exacte est $\mathbf{x}=(1,1)$. Perturbons
maintenant $b_2$ de seulement $10^{-4}$, pour le porter à $2.0002$ : la
solution bondit jusqu'à $(0,2)$. Une perturbation d'environ trois parties pour
$10^5$ sur les données a bouleversé la réponse. Les valeurs singulières de
$\mathbf{K}$, environ $2.00005$ et $5\times10^{-5}$, en livrent la raison.

<!--en:086baca6-->
Le *nombre de conditionnement* d'une matrice $\mathbf{A}$ de rang $r$ est le
rapport entre sa plus grande et sa plus petite valeur singulière non nulle,

<!--en:7179f882-->
Géométriquement, $\kappa(\mathbf{A})$ mesure l'inégalité avec laquelle
$\mathbf{A}$ étire les différentes directions : pour $\mathbf{K}$, il atteint
environ $4\times10^4$, alors que pour le cisaillement il ne vaut que
$\varphi^2\approx2.618$. Lorsque $\mathbf{A}$ est symétrique définie positive,
ses valeurs singulières coïncident avec ses valeurs propres, de sorte que
$\kappa=\lambda_{\max}/\lambda_{\min}$, ce qui redonne le nombre de
conditionnement des cuvettes quadratiques vu à la
:numref:`subsec_mdl-rayleigh`. La proposition suivante montre que
$\kappa(\mathbf{A})$ est le facteur exact d'amplification dans le pire des cas
des erreurs relatives lors de la résolution d'un système linéaire.

<!--en:eccb035e-->
**Proposition (amplification des erreurs).** *Soit $\mathbf{A}$ une matrice
carrée inversible, $\mathbf{A}\mathbf{x}=\mathbf{b}$ avec
$\mathbf{b}\ne\mathbf{0}$, et supposons qu'une perturbation $\delta\mathbf{b}$
déplace la solution en $\mathbf{x}+\delta\mathbf{x}$. Alors*

<!--en:1622e42d-->
*et pour toute matrice $\mathbf{A}$, il existe des vecteurs $\mathbf{b}$ et
$\delta\mathbf{b}$ réalisant le cas d'égalité.*

<!--en:798f848f-->
**Démonstration.** De $\mathbf{A}\,\delta\mathbf{x}=\delta\mathbf{b}$, on tire
$\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$. La plus grande valeur
singulière de $\mathbf{A}^{-1}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top$
est $1/\sigma_n$, de sorte que l':eqref:`eq_mdl-sigma1-variational` donne
$\|\delta\mathbf{x}\|\le\sigma_n^{-1}\|\delta\mathbf{b}\|$. De même,
$\mathbf{b}=\mathbf{A}\mathbf{x}$ entraîne
$\|\mathbf{b}\|\le\sigma_1\|\mathbf{x}\|$. En combinant ces deux inégalités, il
vient

<!--en:37472fe0-->
L'égalité a lieu simultanément dans les deux majorations lorsque
$\mathbf{b}=\mathbf{u}_1$ (ce qui rend $\mathbf{x}=\sigma_1^{-1}\mathbf{v}_1$
aussi court que possible pour un second membre unitaire) et
$\delta\mathbf{b}=\varepsilon\mathbf{u}_n$ (ce qui rend
$\delta\mathbf{x}=\varepsilon\sigma_n^{-1}\mathbf{v}_n$ aussi grand que
possible pour une perturbation d'amplitude $\varepsilon$). $\blacksquare$

<!--en:d0aa2913-->
L'erreur relative sur les données est donc amplifiée d'un facteur au plus égal
à $\kappa$. Pour $\kappa=10^4$, une erreur relative de $10^{-8}$ sur
$\mathbf{b}$ peut devenir une erreur de $10^{-4}$ sur $\mathbf{x}$, faisant
perdre quatre chiffres significatifs d'exactitude. Dans notre exemple
$2\times2$, la variation relative de $\mathbf{b}$ vaut
$10^{-4}/\|\mathbf{b}\|\approx3.5\times10^{-5}$ ; la borne autorise donc une
variation relative de $1.41$ sur $\mathbf{x}$, et la variation effectivement
observée atteint $1.0$. La perturbation $(0,10^{-4})$ projette une fraction
$1/\sqrt2$ de sa longueur le long de la direction la plus amplifiée
$\mathbf{u}_2\approx(1,-1)/\sqrt2$, tandis que $\mathbf{b}$ est presque aligné
avec $\mathbf{u}_1$.

<!--en:e21deea8-->
À l'extrême idéal, une matrice orthogonale a toutes ses valeurs singulières
égales à 1, donc $\kappa=1$ : rotations et symétries n'amplifient jamais les
erreurs. C'est pourquoi calculer avec les facteurs orthogonaux $\mathbf{U}$ et
$\mathbf{V}$ est numériquement sûr, et pourquoi une matrice de poids à
initialisation orthogonale préserve la norme de tout vecteur d'entrée. À
l'extrême opposé, former la matrice de Gram élève le nombre de conditionnement
au carré,

<!--en:37296b6e-->
puisque l':eqref:`eq_mdl-svd-gram` donne la SVD de
$\mathbf{A}^\top\mathbf{A}$, de valeurs singulières $\sigma_i^2$ (pour toute
matrice $\mathbf{A}$, quel que soit son rang). Pour le cisaillement, $\kappa$
passe de $\varphi^2\approx2.62$ à $\varphi^4\approx6.85$. La cellule ci-dessous
vérifie notre exemple $2\times2$ et compare $\kappa(\mathbf{A})$ à
$\kappa(\mathbf{A}^\top\mathbf{A})$ sur la matrice d'ajustement linéaire
précédente.

<!--en:7cd5297c-->
La sortie confirme notre calcul à la main : la solution bondit de $(1,1)$ à
$(0,2)$, avec $\kappa(\mathbf{K})\approx40{,}002$. Même pour la modeste matrice
$4\times2$ d'ajustement d'une droite, $\kappa=7.47$, de sorte que former les
équations normales gonflerait déjà le nombre de conditionnement à
$\kappa^2=55.8$.

<!--en:482971da-->
**Conditionnement et forme d'une cuvette.** Un grand nombre de conditionnement
se manifeste aussi directement en optimisation sous la forme de lignes de
niveau très allongées. Pour un objectif de moindres carrés de plein rang
colonne $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$, la hessienne vaut
$\mathbf{H}=\mathbf{A}^\top\mathbf{A}$, dont les ensembles de niveau sont des
ellipsoïdes de demi-axes proportionnels à $1/\sigma_i$ selon les
$\mathbf{v}_i$. Les lignes de niveau ont donc un rapport d'axes égal à
$\kappa(\mathbf{A})$, tandis que la hessienne elle-même a pour nombre de
conditionnement $\kappa(\mathbf{A})^2$. Dans une vallée aussi étroite, la
descente de gradient zigzague d'une paroi abrupte à l'autre et progresse
lentement le long du fond (:numref:`fig_mdl-la-condition`), à une vitesse de
convergence régie par $\kappa(\mathbf{H})$ que nous établirons à la
:numref:`sec_mdl-gradient-based-optimization`.

<!--en:4ca3db05-->
![Descente de gradient sur une cuvette quadratique bien conditionnée ($\kappa(\mathbf{H})=1.3$, lignes de niveau presque circulaires, trajectoire quasi rectiligne) face à une cuvette mal conditionnée ($\kappa(\mathbf{H})=18$, trajectoire en zigzag à travers une vallée étroite). Les titres des panneaux indiquent le nombre de conditionnement $\kappa(\mathbf{H})$ de la hessienne ; les lignes de niveau sont étirées selon sa racine carrée, soit un facteur d'environ $4.2$ sur le second panneau.](../img/mdl-la-condition.svg)

<!--en:9fe4db5b-->
## La SVD en apprentissage profond

<!--en:cd0c9c2a-->
Trois questions récurrentes de l'entraînement moderne des grands modèles se
ramènent directement aux valeurs singulières d'une matrice de poids : combien
de paramètres requiert un adaptateur de réglage fin, comment construire une
mise à jour qui traite équitablement toutes les directions de l'espace des
poids, et dans quelle mesure une couche isolée peut étirer son entrée.

<!--en:ee942c44-->
### Mises à jour de faible rang

<!--en:c3626c51-->
Mettre à jour chaque paramètre d'un grand modèle préentraîné lors du réglage
fin est coûteux tant en mémoire qu'en calcul. LoRA :cite:`Hu.Shen.Wallis.ea.2021`
l'évite en figeant chaque matrice de poids préentraînée
$\mathbf{W}\in\mathbb{R}^{m\times n}$ et en n'apprenant qu'une correction de
rang $k$ de la forme $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$, où
$\mathbf{B}\in\mathbb{R}^{m\times k}$ et $\mathbf{A}\in\mathbb{R}^{k\times n}$
(ici, $\mathbf{A}$ reprend la notation de l'article pour la projection
descendante de taille $k\times n$, et non la matrice générique des
sous-sections précédentes). L'adaptateur n'utilise que $k(m+n)$ paramètres
entraînables au lieu de $mn$. Pour une couche $4096\times4096$ avec $k=8$, le
nombre de paramètres tombe de $16{,}777{,}216$ à $8\cdot8192=65{,}536$, soit à
peine 0,39 %. Comme l'illustre la :numref:`fig_mdl-la-lora`, la matrice de
poids figée et la branche parallèle de faible rang agissent simultanément sur
la même entrée et additionnent leurs sorties.

<!--en:f61d605c-->
![Architecture de LoRA sur une couche. La matrice préentraînée $\mathbf{W}$ (les $mn = 16.8$ millions de paramètres pour $m=n=4096$) demeure figée ; une branche parallèle comprime d'abord l'entrée en dimension $k=8$ via $\mathbf{A}$ puis la redéploie via $\mathbf{B}$, de sorte que seuls $k(m+n) \approx 65.5$ milliers de paramètres (environ $0.39\%$) sont entraînés. Les deux branches s'additionnent : $\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$. Une fois l'entraînement terminé, $\mathbf{B}\mathbf{A}$ peut être fusionné dans $\mathbf{W}$, sans aucun surcoût au déploiement.](../img/mdl-la-lora.svg)

<!--en:dcbb3191-->
Que nous apprend ici le théorème d'Eckart-Young, et que ne nous dit-il *pas* ?
Si un réglage fin complet produisait une mise à jour de valeurs singulières
$\sigma_1\ge\sigma_2\ge\cdots$, alors Eckart-Young garantit qu'aucun adaptateur
de rang $k$ ne peut approcher cette mise à jour particulière à mieux que
$\sigma_{k+1}$ en norme spectrale ou $(\sum_{i>k}\sigma_i^2)^{1/2}$ en norme de
Frobenius. Il ne dicte *pas* pour autant quel adaptateur la descente de
gradient apprend effectivement. LoRA réussit dès lors qu'*une* mise à jour de
faible rang atteint une perte faible, même s'il ne s'agit pas de la meilleure
approximation de rang $k$ de la mise à jour complète. L'existence de telles
solutions de faible rang pour de nombreuses tâches aval constitue la découverte
empirique au fondement de LoRA. L'exercice
:exref:`ex_mdl-svd-low-rank-weyl-perturbation` encadre l'amplitude dont un
adaptateur de rang $k$ peut perturber les valeurs singulières de $\mathbf{W}$.

<!--en:5b3d41ca-->
### Mises à jour orthogonalisées

<!--en:035c65b5-->
L'optimiseur Muon :cite:`Jordan.Jin.Boza.ea.2024` met à jour une matrice de
poids non pas selon sa matrice brute de momentum $\mathbf{M}$,
mais selon le *facteur polaire* de $\mathbf{M}$, c'est-à-dire la matrice qui
conserve les vecteurs singuliers de $\mathbf{M}$ tout en ramenant chaque valeur
singulière non nulle à 1. La :numref:`sec_muon` motive et développe
l'optimiseur complet ; nous présentons ici les deux outils d'algèbre linéaire
sur lesquels il repose : la nature du facteur polaire et la manière de le
calculer uniquement par des produits matriciels.

<!--en:72c06407-->
**La décomposition polaire.** Pour une matrice carrée $\mathbf{A}$, insérer
$\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ au sein de la SVD la scinde en un
facteur orthogonal multiplié par un étirement symétrique :

<!--en:2fea36e8-->
Ici, $\mathbf{Q}=\mathbf{U}\mathbf{V}^\top$ est orthogonale (comme produit de
matrices orthogonales) et $\mathbf{P}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top$
est symétrique semi-définie positive de valeurs propres $\sigma_i$. Toute
matrice carrée se décompose ainsi en un étirement symétrique suivi d'une
transformation orthogonale, analogue matriciel de l'écriture polaire
$z=e^{i\theta}|z|$ d'un nombre complexe. Notons que $\mathbf{Q}$ n'est pas
nécessairement une rotation pure : lorsque $\mathbf{A}$ est inversible,
$\det\mathbf{Q}=\operatorname{sign}\det\mathbf{A}$, de sorte que $\mathbf{Q}$
comporte une symétrie dès que $\det\mathbf{A}<0$. Pour le cisaillement
$\mathbf{T}$, l':eqref:`eq_mdl-shear-svd` fournit
$\mathbf{Q}=\mathbf{R}_{31.7^\circ}\mathbf{R}_{58.3^\circ}^\top=\mathbf{R}_{-26.6^\circ}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\-1&2\end{smallmatrix}\right)$
(puisque $\tan26.6^\circ=\tfrac12$) et
$\mathbf{P}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\1&3\end{smallmatrix}\right)$.
Un calcul direct confirme que
$\mathbf{Q}\mathbf{P}=\tfrac15\left(\begin{smallmatrix}5&5\\0&5\end{smallmatrix}\right)=\mathbf{T}$
et $\mathbf{P}^2=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)=\mathbf{T}^\top\mathbf{T}$.

<!--en:fadf1e59-->
Pour une matrice rectangulaire $\mathbf{M}$ de SVD réduite
$\mathbf{M}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, le facteur polaire
demeure $\mathbf{U}\mathbf{V}^\top$ : il partage les vecteurs singuliers de
$\mathbf{M}$ et a toutes ses valeurs singulières égales à 1, de sorte que ses
colonnes (lorsque $m\ge n$) ou ses lignes (lorsque $m\le n$) sont orthonormées.
Lorsque $\mathbf{M}$ est de rang déficient ($r<\min(m,n)$), le facteur polaire
n'est plus unique, et le choix canonique naturel est
$\mathbf{U}_r\mathbf{V}_r^\top$ issu de la SVD compacte. L'exercice
:exref:`ex_mdl-svd-low-rank-polar-procrustes` montre que, pour une matrice
carrée, $\mathbf{U}\mathbf{V}^\top$ est aussi la matrice orthogonale la plus
proche de $\mathbf{A}$ en norme de Frobenius.

<!--en:5b1191e1-->
**Polynômes impairs d'une matrice.** Calculer une SVD complète de chaque
matrice de poids à chaque pas d'entraînement serait d'une lenteur prohibitive.
Heureusement, nous pouvons transformer les valeurs singulières sans toucher aux
vecteurs singuliers à l'aide de simples multiplications matricielles.

<!--en:1356a816-->
**Proposition (action des polynômes impairs sur les valeurs singulières).**
*Soient $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ une SVD
réduite et $p(\sigma)=\sum_j c_j\sigma^{2j+1}$ un polynôme impair. Alors*

<!--en:7310fd38-->
**Démonstration.** Comme
$\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$, le
passage aux puissances donne
$(\mathbf{X}^\top\mathbf{X})^j=\mathbf{V}\boldsymbol{\Sigma}^{2j}\mathbf{V}^\top$,
et une multiplication à gauche par
$\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ fournit
$\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j=\mathbf{U}\boldsymbol{\Sigma}^{2j+1}\mathbf{V}^\top$.
Il ne reste qu'à sommer sur $j$. $\blacksquare$

<!--en:9301d807-->
Tout polynôme matriciel impair laisse donc $\mathbf{U}$ et $\mathbf{V}$
inchangées tout en appliquant indépendamment la fonction scalaire $p$ à chaque
valeur singulière. Pour atteindre le facteur polaire
$\mathbf{U}\mathbf{V}^\top$, il suffit dès lors d'un polynôme impair $p$ dont
l'itération envoie toute valeur singulière strictement positive vers 1.

<!--en:daa8383c-->
**Newton-Schulz.** L'*itération de Newton-Schulz* classique
$\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$
applique le polynôme cubique $p(\sigma)=\tfrac12(3\sigma-\sigma^3)$ à chaque
valeur singulière. Ses points fixes sont $0$ et $\pm1$. Sur $(0,1]$, $p$ pousse
chaque valeur vers le haut sans jamais dépasser 1, puisque
$p(\sigma)-\sigma=\tfrac12\sigma(1-\sigma^2)\ge0$ et que $p$ atteint son
maximum en $p(1)=1$. En réalité, $p$ envoie tout l'intervalle $(0,\sqrt3)$ dans
$(0,1]$, si bien que toute valeur initiale prise dans ce *bassin immédiat* de 1
converge vers 1, tandis que des valeurs initiales plus élevées peuvent avoir un
comportement erratique (exercice
:exref:`ex_mdl-svd-low-rank-newton-schulz-basin`). Normaliser la matrice
initiale selon $\mathbf{X}_0=\mathbf{M}/\|\mathbf{M}\|_F$ garantit que chaque
valeur singulière démarre dans $(0,1]$, puisque
$\|\mathbf{M}\|_F\ge\sigma_1(\mathbf{M})$. Toute valeur singulière nulle reste
nulle (car $p(0)=0$), de sorte qu'une matrice $\mathbf{M}$ de rang déficient
converge proprement vers $\mathbf{U}_r\mathbf{V}_r^\top$.

<!--en:9fbfab92-->
Combien d'itérations faut-il ? Au voisinage de 0,
$p(\sigma)\approx\tfrac32\sigma$, de sorte qu'une petite valeur singulière $s$
est multipliée par $3/2$ à chaque pas et a besoin d'environ
$\log_{3/2}(1/s)$ pas pour atteindre l'ordre de l'unité. Au voisinage de 1, un
développement donne $p(1-e)=1-\tfrac32e^2+\tfrac12e^3$ : l'écart est
approximativement élevé au carré à chaque pas, passant de l'ordre de l'unité à
$10^{-6}$ en environ quatre pas supplémentaires. Raccorder ces deux régimes
prédit environ $\log_{3/2}(1/s_{\min})+4$ pas, nombre gouverné par la plus
petite valeur singulière normalisée
$s_{\min}=\sigma_{\min}(\mathbf{M})/\|\mathbf{M}\|_F$. Testons cette estimation
approchée sur une matrice aléatoire $6\times4$ jouant le rôle du momentum.

<!--en:099bde0f-->
Le nombre réel de pas s'accorde avec la prédiction à une itération près, et
l'itéré final approche à moins de $10^{-5}$ le facteur polaire exact issu d'une
SVD complète. Comme $s_{\min}$ fluctue d'un tirage aléatoire à l'autre, le
nombre de pas fluctue également ; une matrice $\mathbf{M}$ presque de rang
déficient demande davantage d'itérations. En pratique, Muon remplace le
polynôme cubique par un polynôme de degré cinq calibré qui sacrifie la
convergence exacte vers 1 au profit de la rapidité
(:numref:`subsec_muon-newton-schulz`).

<!--en:e28da1fa-->
### Mesurer et contrôler le spectre

<!--en:09391158-->
Notre troisième question porte sur l'étirement maximal qu'une couche linéaire
peut infliger à son entrée, et la plus grande valeur singulière y répond
directement. Plus largement, le spectre singulier complet indique si une
matrice est véritablement proche d'un faible rang. Les recettes d'entraînement
modernes encadrent, inspectent et approchent donc les valeurs singulières sans
jamais payer le prix d'une SVD complète.

<!--en:87012e6f-->
**Normalisation spectrale.** D'après l':eqref:`eq_mdl-sigma1-variational`, une
couche linéaire $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$ vérifie
$\|\mathbf{W}\mathbf{x}-\mathbf{W}\mathbf{x}'\|\le\sigma_1\|\mathbf{x}-\mathbf{x}'\|$,
avec égalité dès que $\mathbf{x}-\mathbf{x}'$ est colinéaire à $\mathbf{v}_1$.
La plus petite constante bornant l'amplification des écarts en entrée par une
application est sa *constante de Lipschitz*, qui vaut donc simplement ici
$\sigma_1=\|\mathbf{W}\|_2$. Diviser $\mathbf{W}$ par $\sigma_1$ plafonne
l'étirement de la couche à 1, technique qui stabilise l'entraînement des
discriminateurs de GAN :cite:`Miyato.Kataoka.Koyama.ea.2018`. Plutôt que de
calculer une SVD complète, on estime $\sigma_1$ par la méthode de la puissance
itérée appliquée à $\mathbf{W}^\top\mathbf{W}$
(:numref:`subsec_mdl-power-iteration`). En pratique, on alterne
$\mathbf{u}\leftarrow\mathbf{W}\mathbf{v}$ et
$\mathbf{v}\leftarrow\mathbf{W}^\top\mathbf{u}$ en normalisant à chaque
demi-pas ; l'ensemble réalise une multiplication par
$\mathbf{W}^\top\mathbf{W}$, et $\|\mathbf{W}\mathbf{v}\|$ fournit l'estimation
de $\sigma_1$. Chaque tour rapproche $\mathbf{v}$ de $\mathbf{v}_1$, réduisant
l'erreur d'un facteur voisin de $(\sigma_2/\sigma_1)^2$.
:citet:`Miyato.Kataoka.Koyama.ea.2018` ont constaté empiriquement qu'un seul
tour par pas d'entraînement suffit lorsqu'on repart à chaud du vecteur obtenu
au pas précédent. (Pour une couche convolutive, redimensionner le noyau en une
matrice 2D fournit une approximation de la norme spectrale de la convolution,
mais non sa valeur exacte.)

<!--en:c7346e11-->
**Mesurer le spectre.** Notre estimation précédente de 0,39 % de paramètres
pour LoRA supposait que le rang 8 suffisait. Savoir si une matrice est
réellement proche d'un faible rang dépend entièrement de la vitesse de
décroissance de ses valeurs singulières : il faut donc mesurer avant de
tronquer. La cellule ci-dessous compare deux matrices $400\times500$ : une
matrice gaussienne aléatoire dépourvue de toute structure, et notre
photographie de chat diminuée de la valeur moyenne de ses pixels.

<!--en:894bccc4-->
Le contraste est saisissant. Les valeurs singulières de la matrice gaussienne
s'étalent sur tout l'intervalle de Marchenko-Pastur
$[\sqrt n-\sqrt m,\sqrt n+\sqrt m]\approx[2.4,42.4]$ vu à la
:numref:`subsec_mdl-eckart-young`, sans aucun effondrement : capter 95 % de son
énergie exige un rang d'environ 270 sur 400, de sorte qu'un adaptateur de
faible rang emploierait en réalité *plus* de paramètres que la matrice
initiale. La photographie centrée atteint au contraire 95 % de son énergie dès
le rang 8, ce qui correspond à un adaptateur mobilisant moins de 4 % des
paramètres. Aucune de ces deux matrices n'est une matrice de poids entraînée
d'un réseau de neurones : cette paire illustre seulement les deux extrêmes ;
pour LoRA, la matrice pertinente est la mise à jour propre à la tâche, dont le
spectre doit être mesuré plutôt que postulé.

<!--en:7bff6add-->
**SVD aléatoire.** Lorsqu'une matrice est trop volumineuse pour être factorisée
directement, la *SVD aléatoire* :cite:`Halko.Martinsson.Tropp.2011` calcule une
approximation précise de rang $k$ à l'aide d'une poignée seulement de produits
matrice-vecteur avec $\mathbf{A}$. Son ingrédient central est un *estimateur
d'image* : multiplier $\mathbf{A}$ par une matrice gaussienne aléatoire
$\boldsymbol{\Omega}$ comptant légèrement plus de $k$ colonnes, orthonormaliser
les colonnes de $\mathbf{A}\boldsymbol{\Omega}$ en une matrice $\mathbf{Q}$,
puis calculer la SVD de la matrice bien plus petite
$\mathbf{Q}^\top\mathbf{A}$. Dès que les valeurs singulières décroissent, les
directions singulières dominantes l'emportent dans toute combinaison linéaire
aléatoire des colonnes de $\mathbf{A}$, de sorte que $\mathbf{Q}$ les capte
avec grande probabilité. L'exercice
:exref:`ex_mdl-svd-low-rank-randomized-range-finder` implémente cet algorithme
ainsi qu'un raffinement par la méthode de la puissance itérée pour les spectres à
décroissance lente, et la :numref:`sec_mdl-linear-algebra-further-reading` le
replace dans le cadre plus large de l'esquisse aléatoire.

<!--en:023afb51-->
Gardons enfin à l'esprit trois limites de la SVD. Premièrement, une SVD
complète coûte $O(mn\min(m,n))$ opérations (environ
$4096^3\approx7\times10^{10}$ pour une seule matrice de poids
$4096\times4096$), raison pour laquelle les algorithmes pratiques tels que
Newton-Schulz et les estimateurs d'image aléatoires ne s'appuient que sur des
produits matriciels. Deuxièmement, le faible rang est une propriété des
données, jamais une garantie gratuite, comme vient de l'illustrer la matrice
gaussienne. Troisièmement, la SVD ne saisit que les structures *linéaires* :
des points répartis sur un cercle du plan forment une matrice de données de
rang 2 bien que le cercle soit intrinsèquement de dimension un. Comprendre les
fonctions courbes et les structures non linéaires exige le calcul différentiel,
objet du chapitre suivant.

<!--en:30ac03ff-->
## Résumé

<!--en:4eca3bac-->
Toute matrice réelle $\mathbf{A}$, quelle que soit sa forme, admet une base
orthonormée d'entrée $\{\mathbf{v}_i\}$ et une base orthonormée de sortie
$\{\mathbf{u}_i\}$ entre lesquelles elle agit comme une simple suite
d'étirements positifs ou nuls, $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$
avec $\sigma_1\ge\sigma_2\ge\cdots\ge0$. Cette factorisation découle de
l'application du théorème spectral à la matrice de Gram
$\mathbf{A}^\top\mathbf{A}$, avec
$\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$.

<!--en:4d7b1626-->
De cette unique liste ordonnée de valeurs singulières découlent d'un coup cinq
quantités fondamentales : le rang (nombre de $\sigma_i$ strictement positives),
les normes spectrale et de Frobenius ($\|\mathbf{A}\|_2=\sigma_1$ et
$\|\mathbf{A}\|_F^2=\sum_i\sigma_i^2$), l'approximation optimale de rang $k$
fournie par la SVD tronquée $\mathbf{A}_k$ (théorème d'Eckart-Young, qui
devient l'analyse en composantes principales sur des données centrées), la
pseudo-inverse de Moore-Penrose $\mathbf{A}^{+}$ qui renvoie la solution des
moindres carrés de norme minimale, et le nombre de conditionnement
$\kappa=\sigma_1/\sigma_r$ qui majore l'amplification de l'erreur relative. En
apprentissage profond, ce même spectre singulier dimensionne les adaptateurs de
réglage fin de faible rang, définit le facteur polaire utilisé par Muon et
fournit la constante de Lipschitz maîtrisée par la normalisation spectrale.

<!--en:2294243a-->
## Exercices

<!--en:632be335-->
1. **Normes et étirement maximal.** Le cours a obtenu
   l':eqref:`eq_mdl-sigma1-variational` à partir du théorème spectral.
   L'étirement maximal permet aussi à lui seul de construire la SVD.
    1. Posez $\sigma_1=\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|$,
       supposez $\sigma_1>0$ et construisez une SVD sans recourir au théorème
       spectral. (i) Montrez que le maximum est atteint en un certain vecteur
       unitaire $\mathbf{v}_1$, et posez
       $\mathbf{u}_1=\mathbf{A}\mathbf{v}_1/\sigma_1$. (ii) Pour un vecteur
       unitaire $\mathbf{w}\perp\mathbf{v}_1$, la fonction
       $t\mapsto\|\mathbf{A}(\mathbf{v}_1+t\mathbf{w})\|^2/(1+t^2)$ admet un
       maximum en $t=0$, de sorte que sa dérivée s'y annule. Déduisez-en que
       $\mathbf{u}_1^\top\mathbf{A}\mathbf{w}=0$ : $\mathbf{A}$ envoie
       $\mathbf{v}_1^\perp$ dans $\mathbf{u}_1^\perp$. (iii) Procédez par
       récurrence sur la restriction de $\mathbf{A}$ à $\mathbf{v}_1^\perp$. Où
       la compacité de la sphère unité est-elle intervenue ?
    1. Montrez que
       $\|\mathbf{A}\|_2 \le \|\mathbf{A}\|_F \le \sqrt{r}\,\|\mathbf{A}\|_2$
       avec $r = \operatorname{rank}\mathbf{A}$. Quelles matrices réalisent
       l'égalité de chaque côté ?
    1. Le rapport $\|\mathbf{A}\|_F^2/\|\mathbf{A}\|_2^2$ est appelé *rang
       stable* de $\mathbf{A}$ ; d'après (b), il est compris entre 1 et
       $\operatorname{rank}\mathbf{A}$. Calculez-le sous forme explicite pour
       le spectre décroissant $\sigma_i=e^{-i/12}$, $i=0,\ldots,255$ (série
       géométrique), et montrez qu'il faut le rang 18 pour retenir 95 % de
       l'énergie de ce spectre. Estimez ensuite le rang stable de la matrice
       gaussienne $400\times500$ de la :numref:`subsec_mdl-spectrum-control` à
       partir de $\|\mathbf{G}\|_F^2\approx mn$ et
       $\sigma_1\approx\sqrt m+\sqrt n$, puis comparez-le au rang d'environ 270
       nécessaire pour retenir 95 % de son énergie. Pourquoi le rang stable
       peut-il être très inférieur au rang ?
   :exlabel:`ex_mdl-svd-low-rank-norms-singular-values`

<!--en:acf48602-->
1. **Borne de perturbation de Weyl.** Une mise à jour $\boldsymbol{\Delta}$,
   par exemple une correction LoRA de rang $k$ écrite $\mathbf{B}\mathbf{A}$
   (selon les notations de l'article), modifie les valeurs singulières d'une
   matrice de poids $\mathbf{W}$. L'inégalité de Weyl de
   l':eqref:`eq_mdl-weyl-singular`, démontrée à la
   :numref:`subsec_mdl-eckart-young`, borne l'ampleur de leur déplacement.
    1. Posez $j = 1$ dans l':eqref:`eq_mdl-weyl-singular` et appliquez
       l'inégalité dans les deux sens pour établir
       $|\sigma_i(\mathbf{W}+\boldsymbol{\Delta})-\sigma_i(\mathbf{W})|\le\sigma_1(\boldsymbol{\Delta})$
       pour tout $i$.
    1. Prenez $\mathbf{W} = \operatorname{diag}(1, 2)$ et
       $\boldsymbol{\Delta} = 0.1\,\mathbf{1}\mathbf{1}^\top$. Calculez les
       valeurs singulières de $\mathbf{W}+\boldsymbol{\Delta}$ et comparez
       chaque variation à $\sigma_1(\boldsymbol{\Delta})$.
    1. Supposez maintenant $\operatorname{rank}\boldsymbol{\Delta}\le k$. La
       démonstration en norme de Frobenius de la
       :numref:`subsec_mdl-eckart-young` applique
       l':eqref:`eq_mdl-weyl-singular` avec $j = k+1$ à une matrice de rang au
       plus $k$. Appliquez le même raisonnement à $\boldsymbol{\Delta}$ pour
       obtenir les inégalités d'entrelacement
       $\sigma_{i+k}(\mathbf{W})\le\sigma_i(\mathbf{W}+\boldsymbol{\Delta})$ et
       $\sigma_{i+k}(\mathbf{W}+\boldsymbol{\Delta})\le\sigma_i(\mathbf{W})$.
       Déduisez-en que les rangs de $\mathbf{W}+\boldsymbol{\Delta}$ et de
       $\mathbf{W}$ diffèrent d'au plus $k$, et qu'au plus $k$ valeurs
       singulières de $\mathbf{W}+\boldsymbol{\Delta}$ dépassent
       $\sigma_1(\mathbf{W})$, aussi grand que soit
       $\sigma_1(\boldsymbol{\Delta})$. Pourquoi la borne de (a) ne fournit-elle
       pas ces conclusions ?
   :exlabel:`ex_mdl-svd-low-rank-weyl-perturbation`

<!--en:e054d0e4-->
1. [code] **Centrage en ACP et Fashion-MNIST.** Soient les lignes de
   $\mathbf{X}\in\mathbb{R}^{n\times d}$ des points de données de ligne moyenne
   $\bar{\mathbf{x}}$ et de covariance $\mathbf{C}$, comme dans l'analyse en
   composantes principales de la :numref:`subsec_mdl-pca`.
    1. Montrez que
       $\tfrac1n\mathbf{X}^\top\mathbf{X} = \mathbf{C}+\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$.
    1. Engendrez un nuage analogue à celui de la :numref:`subsec_mdl-pca` (300
       points d'écarts-types 3 et 0,8 le long d'axes tournés de $\pi/5$) et
       translatez chaque point de $c\,(1,-1)/\sqrt2$ pour
       $c\in\{0, 1, 3, 10, 30\}$. Pour chaque valeur de $c$, calculez le
       premier vecteur singulier à droite des données *non centrées*, son angle
       avec l'axe principal $(\cos\frac\pi5, \sin\frac\pi5)$ et le rapport
       $\sigma_1^2/\sum_i\sigma_i^2$.
    1. À l'aide de (a), prédisez à partir des valeurs propres de $\mathbf{C}$
       le décalage à partir duquel le premier vecteur singulier quitte l'axe
       principal pour s'orienter vers la moyenne.
    1. Utilisez de nouveau (a) pour approcher le rapport
       $\sigma_1^2/\sum_i\sigma_i^2$ lorsque $c$ est grand, et déterminez sa
       limite quand $c\to\infty$. En $c = 10$, ce rapport est proche de la part
       de variance expliquée sur les données centrées. Cette coïncidence
       reflète-t-elle la structure des données ou le décalage choisi ?
    1. Chargez les images de test de t-shirts et de pantalons de Fashion-MNIST
       via `d2l.FashionMNIST`, comme à la
       :numref:`sec_mdl-geometry-linear-algebraic-ops`, aplatissez-les en
       vecteurs de longueur 784, centrez-les et calculez les deux premiers
       vecteurs singuliers à droite. Représentez les deux classes dans le plan
       des deux premières composantes principales. Quelle fraction de la
       variance ces deux directions captent-elles ? Calculez l'angle entre
       $\mathbf{v}_1$ et la différence des moyennes de classes
       $\bar{\mathbf{x}}_{\text{trouser}}-\bar{\mathbf{x}}_{\text{t-shirt}}$,
       puis expliquez pourquoi ces deux directions sont proches sans être
       confondues. Enfin, reconstruisez un t-shirt à partir de ses 5, 20 et 50
       premières composantes et indiquez l'erreur relative dans chaque cas.
   :exlabel:`ex_mdl-svd-low-rank-centering-pca`

<!--en:81a78a47-->
1. [code] **Limite sans régularisation et descente de gradient.** Un modèle
   linéaire surparamétré comporte davantage de paramètres que d'équations, de
   sorte que le problème des moindres carrés admet une infinité de minimiseurs.
   La question (a) vaut pour toute forme et tout rang ; les questions (b) et
   (c) portent sur $\mathbf{A}\in\mathbb{R}^{m\times n}$ avec $m < n$.
    1. Utilisez la forme filtrée de l':eqref:`eq_mdl-ridge-filter` pour montrer
       que
       $(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\to\mathbf{A}^{+}$
       lorsque $\lambda\to0^{+}$, pour une matrice $\mathbf{A}$ de forme et de
       rang quelconques. Pourquoi $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$
       n'existe-t-elle pas lorsque $m<n$ ?
    1. La descente de gradient appliquée à
       $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ avec un pas
       $0 < \eta < 2/\sigma_1^2$ itère
       $\mathbf{x}_{t+1} = \mathbf{x}_t-\eta\,\mathbf{A}^\top(\mathbf{A}\mathbf{x}_t-\mathbf{b})$.
       Montrez que $\mathbf{x}_t-\mathbf{x}_0$ demeure dans l'espace des lignes
       de $\mathbf{A}$ et que $\mathbf{x}_t$ converge vers
       $\mathbf{A}^{+}\mathbf{b}+(\mathbf{I}-\mathbf{A}^{+}\mathbf{A})\mathbf{x}_0$.
       Quelle solution l'initialisation $\mathbf{x}_0 = \mathbf{0}$
       sélectionne-t-elle ?
    1. Vérifiez (a) et (b) pour une matrice gaussienne $\mathbf{A}$ de taille
       $20\times50$ et un vecteur gaussien $\mathbf{b}$ : exécutez la descente
       de gradient à partir de $\mathbf{x}_0 = \mathbf{0}$ puis d'un vecteur
       aléatoire $\mathbf{x}_0$, et comparez les deux limites ainsi que leurs
       normes à $\mathbf{A}^{+}\mathbf{b}$.
   :exlabel:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`

<!--en:e3255a09-->
1. [code] **Bassin de convergence de Newton-Schulz.** L'itération de
   Newton-Schulz
   $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$
   de la :numref:`subsec_mdl-orthogonalized-updates` démarre en
   $\mathbf{X} = \mathbf{M}/\|\mathbf{M}\|_F$.
    1. Soit $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ une SVD
       réduite. Montrez directement, sans recourir à
       l':eqref:`eq_mdl-odd-polynomial`, qu'une itération produit
       $\mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$ avec
       $p(\sigma) = \tfrac12(3\sigma-\sigma^3)$ appliqué à chaque coefficient
       diagonal.
    1. Montrez que $(0,\sqrt3)$ est le bassin immédiat de 1 : $p$ l'envoie dans
       $(0, 1]$, et les itérés $p(p(\cdots p(\sigma_0)))$ convergent vers 1
       pour tout $\sigma_0\in(0,\sqrt3)$. Montrez que certaines valeurs
       initiales au-delà de $\sqrt3$ rejoignent aussi 1 (essayez $2.15$) tandis
       que d'autres n'y convergent pas (essayez 2). Développez $p(1-e)$ suivant
       les puissances de $e$. À quelle vitesse la distance à 1 décroît-elle une
       fois devenue petite ?
    1. Pour une matrice gaussienne $\mathbf{M}$ de taille $6\times4$, comptez
       le nombre de pas nécessaires pour atteindre
       $\|\mathbf{X}-\mathbf{U}\mathbf{V}^\top\|_F < 10^{-6}$ lorsque
       l'itération part de $\mathbf{M}/c$ avec $c = \|\mathbf{M}\|_F$ puis avec
       $c = \sigma_1(\mathbf{M})$. Comparez ces deux nombres à
       $\log_{3/2}(1/s_{\min})+4$, où $s_{\min}$ désigne la plus petite valeur
       singulière après mise à l'échelle. Pourquoi Muon divise-t-il par
       $\|\mathbf{M}\|_F$ alors que $\sigma_1(\mathbf{M})$ économise un pas ?
    1. Lancez l'itération à partir de $\mathbf{M}/c$ pour
       $c = \sigma_1(\mathbf{M})/2$ puis pour $c = \sigma_1(\mathbf{M})/2.5$.
       Vers quoi converge-t-elle dans chaque cas ? Expliquez ces deux issues à
       l'aide du polynôme $p$ étudié en (b).
   :exlabel:`ex_mdl-svd-low-rank-newton-schulz-basin`

<!--en:62944835-->
1. [code] **Facteur polaire et problème de Procuste.** ● La décomposition
   polaire de l':eqref:`eq_mdl-polar` écrit une matrice carrée sous la forme
   $\mathbf{A} = \mathbf{Q}\mathbf{P}$ avec $\mathbf{Q}$ orthogonale et
   $\mathbf{P}$ symétrique semi-définie positive.
    1. Montrez que $\mathbf{P} = (\mathbf{A}^\top\mathbf{A})^{1/2}$ est
       uniquement déterminée par $\mathbf{A}$, et que $\mathbf{Q}$ est également déterminée par $\mathbf{A}$ lorsque $\mathbf{A}$ est inversible. Donnez deux
       décompositions polaires distinctes de $\operatorname{diag}(1, 0)$.
    1. Montrez que $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$ est une matrice
       orthogonale la plus proche de $\mathbf{A}$ en norme de Frobenius.
       Ramenez le problème à la maximisation de
       $\operatorname{tr}(\mathbf{R}^\top\mathbf{A})$ sur l'ensemble des
       matrices orthogonales $\mathbf{R}$.
    1. Deux espaces de plongement différant d'une transformation orthogonale
       peuvent être recalés à partir de paires de points
       $\mathbf{X},\mathbf{Y}\in\mathbb{R}^{d\times N}$ en minimisant
       $\|\mathbf{R}\mathbf{X}-\mathbf{Y}\|_F$ sur les matrices orthogonales
       $\mathbf{R}$. Déduisez de (b) que le minimiseur est le facteur polaire
       de $\mathbf{Y}\mathbf{X}^\top$. Testez cette méthode pour $d = 50$,
       $N = 1000$, une matrice orthogonale aléatoire $\mathbf{R}$ (facteur
       $\mathbf{Q}$ de la décomposition QR d'une matrice gaussienne), une
       matrice gaussienne $\mathbf{X}$ et
       $\mathbf{Y} = \mathbf{R}\mathbf{X}+\mathbf{E}$, où $\mathbf{E}$ est à
       coefficients indépendants et identiquement distribués selon
       $\mathcal{N}(0, s^2)$ pour $s\in\{0, 0.1, 1, 3\}$. Comparez
       $\|\hat{\mathbf{R}}-\mathbf{R}\|_F/\sqrt d$ pour cet estimateur et pour
       l'estimateur des moindres carrés sans contrainte
       $\mathbf{Y}\mathbf{X}^{+}$.
   :exlabel:`ex_mdl-svd-low-rank-polar-procrustes`

<!--en:e4bbc2a2-->
1. [code] **Estimateur aléatoire d'image.** ● La SVD aléatoire présentée à la
   :numref:`subsec_mdl-spectrum-control` multiplie $\mathbf{A}$ par une matrice
   gaussienne $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+p)}$, orthonormalise
   $\mathbf{Y} = \mathbf{A}\boldsymbol\Omega$ en $\mathbf{Q}$, puis tronque au
   rang $k$ la SVD de $\mathbf{Q}^\top\mathbf{A}$.
    1. Implémentez cet algorithme. Construisez
       $\mathbf{A}\in\mathbb{R}^{1000\times500}$ sous la forme
       $\mathbf{U}\operatorname{diag}(\sigma_1,\ldots,\sigma_{500})\mathbf{V}^\top$
       avec $\mathbf{U}$ et $\mathbf{V}$ à colonnes orthonormées aléatoires,
       d'abord pour la décroissance rapide $\sigma_i = e^{-i/5}$ puis pour la
       décroissance lente $\sigma_i = 1/i$. Pour $k = 20$ et
       $p\in\{0, 5, 10\}$, divisez l'erreur en norme spectrale de
       l'approximation de rang $k$ par $\sigma_{k+1}$, minimum garanti par
       l':eqref:`eq_mdl-eckart-young`, et calculez la moyenne sur 10 tirages de
       $\boldsymbol\Omega$. Pourquoi le seul suréchantillonnage suffit-il pour
       l'un des spectres mais pas pour l'autre ?
    1. Remplacez $\mathbf{Y}$ par
       $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$ pour
       $q\in\{1, 2\}$. Comment évoluent ces rapports pour chacun des deux
       spectres ? Expliquez l'effet de $q$ à l'aide des valeurs singulières de
       $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$. Combien de produits par
       $\mathbf{A}$ ou $\mathbf{A}^\top$ chaque variante coûte-t-elle ?
   :exlabel:`ex_mdl-svd-low-rank-randomized-range-finder`

<!--en:0cd07d81-->
1. [code] **Seuil dur optimal.** ●● Le seuil
   $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ établi par
   :citet:`Gavish.Donoho.2014` découle du comportement d'une unique composante
   de signal. Soit $\mathbf{A} = \theta\,\mathbf{u}\mathbf{v}^\top+\mathbf{N}$
   une matrice $n\times n$, avec deux vecteurs unitaires
   $\mathbf{u},\mathbf{v}$, un scalaire $\theta > 0$ et une matrice
   $\mathbf{N}$ à coefficients gaussiens indépendants et identiquement
   distribués $\mathcal{N}(0, \sigma_{\text{noise}}^2)$. Posez
   $x = \theta/(\sqrt n\,\sigma_{\text{noise}})$ et notez
   $(\sigma_1, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ le premier triplet
   singulier de $\mathbf{A}$, le signe du couple de vecteurs étant choisi de
   sorte que $\mathbf{u}^\top\hat{\mathbf{u}}\ge0$. Lorsque $n\to\infty$,
   :citet:`Benaych-Georges.Nadakuditi.2012` montrent que $\sigma_1$ tend vers
   le bord du spectre de bruit $2\sqrt n\,\sigma_{\text{noise}}$ et que les
   vecteurs singuliers deviennent orthogonaux à $\mathbf{u}$ et $\mathbf{v}$
   dès que $x\le1$, tandis que pour $x > 1$

   $$\frac{\sigma_1}{\sqrt n\,\sigma_{\text{noise}}}\to x+\frac1x,\qquad
   (\mathbf{u}^\top\hat{\mathbf{u}})^2\to1-\frac1{x^2},\qquad
   (\mathbf{v}^\top\hat{\mathbf{v}})^2\to1-\frac1{x^2}.$$

   La transition en $x = 1$ est le pendant, pour les valeurs singulières, de la
   transition des valeurs propres en $\beta = \sqrt c$ étudiée dans l'exercice
   :exref:`ex_mdl-eigendecomposition-spiked-covariance` de la
   :numref:`sec_mdl-eigendecompositions`.

    1. Deux estimateurs du signal $\theta\,\mathbf{u}\mathbf{v}^\top$ sont la
       troncature de rang un $\sigma_1\hat{\mathbf{u}}\hat{\mathbf{v}}^\top$ et
       la matrice nulle. Exprimez le carré de l'erreur de Frobenius de chacun
       en fonction de $\theta$, $\sigma_1$, $\mathbf{u}^\top\hat{\mathbf{u}}$
       et $\mathbf{v}^\top\hat{\mathbf{v}}$.
    1. À l'aide des limites ci-dessus, montrez que la troncature présente la
       plus petite erreur asymptotique exactement lorsque $x > \sqrt3$, et que
       la valeur singulière correspondante en $x = \sqrt3$ vaut
       $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$. Quelles intensités de
       signal produisent une valeur singulière située au-dessus du bord du
       bruit qu'il convient malgré tout d'écarter ?
    1. Vérifiez (a) et (b) pour $n = 500$ et $\sigma_{\text{noise}} = 1/\sqrt n$,
       avec $x\in\{0.5, 1.2, 1.5, \sqrt3, 2, 3\}$ à raison de 10 tirages par
       valeur : comparez $\sigma_1$, les carrés des cosinus et les deux erreurs
       à leurs limites théoriques.
   :exlabel:`ex_mdl-svd-low-rank-optimal-hard-threshold`

<!--en:a4371b20-->
[Discussions](https://d2l.discourse.group/t/36826)

<!--en:534fc39e-->
Décomposition en valeurs singulières et approximation de faible rang<br>**Deux bases orthonormées · quatre sous-espaces · Eckart-Young et ACP · pseudo-inverse et conditionnement · LoRA et Muon**

<!--en:6349d81d-->
::: {.slide title="Pourquoi une seule base ne suffit pas en apprentissage profond"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:c1455a7b-->
- **Couches rectangulaires et tables de données :** les matrices de poids $\mathbf{W} \in \mathbb{R}^{m \times n}$ et les tables de données $\mathbf{X} \in \mathbb{R}^{n \times d}$ ne sont pas carrées, si bien que leurs valeurs propres n'existent pas.

<!--en:6cda47d3-->
- **Deux bases orthonormées ($\mathbf{V}$ et $\mathbf{U}$) :** associer une base d'entrée $\mathbf{V}$ à une base de sortie $\mathbf{U}$ ramène *toute* matrice à des étirements positifs ou nuls $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$.

<!--en:e9c0303f-->
- **Compression de faible rang :** conserver $k = 20$ composantes de rang 1 d'une photo de chat $400 \times 500$ n'utilise que $9\%$ de l'espace mémoire pour $8\%$ d'erreur relative.

<!--en:5b7ae00f-->
::: {.slide title="La SVD : rotation, étirement le long des axes, rotation"}

<!--en:c638361f-->
[La factorisation]{.kicker}

<!--en:5c02b670-->
- **Théorème ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$) :** toute matrice réelle $m \times n$ se factorise en une matrice orthogonale $\mathbf{U} \in \mathbb{R}^{m \times m}$ (vecteurs singuliers à gauche $\mathbf{u}_i$), une matrice diagonale rectangulaire $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$ avec $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$, et une matrice orthogonale $\mathbf{V} \in \mathbb{R}^{n \times n}$ (vecteurs singuliers à droite $\mathbf{v}_i$).

<!--en:ef55f139-->
- **Action directionnelle ($\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$) :** lire $\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{x}$ de droite à gauche rabat le repère d'entrée $\{\mathbf{v}_i\}$ sur les axes de coordonnées ($\mathbf{V}^\top$), étire l'axe $i$ du facteur $\sigma_i$ ($\boldsymbol{\Sigma}$), puis envoie les axes sur le repère de sortie $\{\mathbf{u}_i\}$ ($\mathbf{U}$).

<!--en:2721299c-->
::: {.slide title="Formes complète, réduite, compacte et dyadique de la SVD"}

<!--en:c5c8a7c2-->
[Représentations de la SVD]{.kicker}

<!--en:0279e1f4-->
- **SVD complète contre SVD réduite :** la SVD complète conserve des matrices orthogonales carrées $\mathbf{U}_{m\times m}, \mathbf{V}_{n\times n}$ ; la SVD réduite conserve $p = \min(m, n)$ colonnes (`full_matrices=False`).

<!--en:a8c3cac7-->
- **SVD compacte ($r = \operatorname{rank}\mathbf{A}$) :** ne conserve que les étirements strictement positifs $\sigma_1 \ge \cdots \ge \sigma_r > 0$.

<!--en:fb35f186-->
- **Somme dyadique :** $\mathbf{A} = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ ordonne les produits dyadiques de rang 1 du plus lourd au plus léger.

<!--en:33106fe2-->
::: {.slide title="Démonstration d'existence : théorème spectral sur AᵀA"}

<!--en:04d85825-->
[Pourquoi la SVD existe toujours]{.kicker}

<!--en:1fbc43da-->
- **1. Diagonaliser la matrice de Gram semi-définie positive $\mathbf{A}^\top\mathbf{A}$ :** ses vecteurs propres orthonormés $\mathbf{v}_1, \ldots, \mathbf{v}_n$ ont pour valeurs propres $\lambda_1 \ge \cdots \ge \lambda_n \ge 0$.

<!--en:0a5b5b14-->
- **2. Transporter vers la sortie ($\sigma_i = \sqrt{\lambda_i}$) :** pour $i \le r$, poser $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$ ; pour $i > r$, $\|\mathbf{A}\mathbf{v}_i\|^2 = 0 \implies \mathbf{A}\mathbf{v}_i = \mathbf{0}$.

<!--en:3ebde1a3-->
- **3. Orthonormalité automatique :** $\mathbf{u}_i^\top\mathbf{u}_j = \frac{\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j} = \delta_{ij}$.

<!--en:ac5ce1c0-->
::: {.slide title="Exemple résolu : SVD du cisaillement défectif T"}

<!--en:3edeee5b-->
[SVD analytique et numérique]{.kicker}

<!--en:1d57f2ef-->
- **Étirements liés au nombre d'or :** pour $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, $\mathbf{T}^\top\mathbf{T} = \left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$ vérifie $\operatorname{tr} = 3, \det = 1$, de valeurs propres $\lambda = (3 \pm \sqrt{5})/2 = \varphi^2, \varphi^{-2}$ avec $\varphi = (1+\sqrt{5})/2 \approx 1.618$, d'où $\sigma_1 = \varphi \approx 1.618$ et $\sigma_2 = 1/\varphi \approx 0.618$.

<!--en:ae7a0261-->
- **Angles d'entrée et de sortie :** résoudre $(\mathbf{T}^\top\mathbf{T} - \varphi^2\mathbf{I})\mathbf{v}_1 = \mathbf{0}$ fournit $\mathbf{v}_1 \propto (1, \varphi)$ à $58.3^\circ$ et $\mathbf{u}_1 = \mathbf{T}\mathbf{v}_1/\varphi \propto (\varphi, 1)$ à $31.7^\circ$, soit $\mathbf{T} = \mathbf{R}_{31.7^\circ}\operatorname{diag}(\varphi, 1/\varphi)\mathbf{R}_{58.3^\circ}^\top$ :

<!--en:23abfc76-->
::: {.slide title="Exemple résolu : SVD du cisaillement défectif T (suite)"}

<!--en:3edeee5b-2-->
[SVD analytique et numérique]{.kicker}

<!--en:5f55c37e-->
::: {.slide title="Construire la SVD d'une matrice rectangulaire à partir de AᵀA en code"}

<!--en:3edeee5b-3-->
[SVD analytique et numérique]{.kicker}

<!--en:d138db82-->
Appliquer la recette de la démonstration à une matrice $3 \times 2$ ($\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$, $\lambda = 12 \pm \sqrt{40}$) reproduit la sortie de `np.linalg.svd` aux changements de signe conjoints $(\mathbf{u}_i, \mathbf{v}_i) \mapsto (-\mathbf{u}_i, -\mathbf{v}_i)$ près :

<!--en:43def4c0-->
**Pourquoi les bibliothèques utilisent la bidiagonalisation de Golub-Kahan :** bien que $\mathbf{A}^\top\mathbf{A}$ démontre l'existence, former $\mathbf{A}^\top\mathbf{A}$ en virgule flottante élève au carré le nombre de conditionnement $\kappa(\mathbf{A})^2$ et efface les petites valeurs singulières. Les solveurs de SVD opèrent par transformations orthogonales directement sur $\mathbf{A}$.

<!--en:6786d638-->
::: {.slide title="Étirement maximal, normes et liens avec les valeurs propres"}

<!--en:1d0451bf-->
[Valeurs singulières et valeurs propres]{.kicker}

<!--en:895624a0-->
- **Normes exprimées par les valeurs singulières :** $\|\mathbf{A}\|_2 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \sigma_1$ (atteint en $\mathbf{v}_1$) et $\|\mathbf{A}\|_F^2 = \sum_{i=1}^r \sigma_i^2$.

<!--en:87b68b3b-->
- **Valeurs singulières $\neq$ modules des valeurs propres :** la matrice fil rouge $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ vérifie $|\lambda_{1,2}| = \sqrt{5} \approx 2.236$, alors que $\sigma_1 \approx 3.618, \sigma_2 \approx 1.382$.

<!--en:8800d6ef-->
- **Identité volumique :** $|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| = 5$.

<!--en:e5633e34-->
::: {.slide title="Les quatre sous-espaces fondamentaux lus sur la SVD"}

<!--en:8d124865-->
[Géométrie des sous-espaces]{.kicker}

<!--en:e24b019b-->
- **Rang exact ($r = \#\{\sigma_i > 0\}$) :** les matrices orthogonales préservent les dimensions, donc $\operatorname{rank}\mathbf{A} = \operatorname{rank}\boldsymbol{\Sigma} = r$.

<!--en:65b49f33-->
- **Bases orthonormées des quatre sous-espaces :**
  - *Espace des lignes* $\operatorname{col}(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_r\} \subseteq \mathbb{R}^n$
  - *Noyau* $\ker(\mathbf{A}) = \operatorname{span}\{\mathbf{v}_{r+1}, \ldots, \mathbf{v}_n\} \subseteq \mathbb{R}^n$
  - *Espace des colonnes* $\operatorname{col}(\mathbf{A}) = \operatorname{span}\{\mathbf{u}_1, \ldots, \mathbf{u}_r\} \subseteq \mathbb{R}^m$
  - *Noyau à gauche* $\ker(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{u}_{r+1}, \ldots, \mathbf{u}_m\} \subseteq \mathbb{R}^m$

<!--en:bcdaf05a-->
- **Bijection sur l'espace des lignes :** $\mathbf{A}$ envoie bijectivement $\mathbf{v}_i \mapsto \sigma_i\mathbf{u}_i$ ($i \le r$) et écrase $\ker\mathbf{A}$ sur zéro.

<!--en:ab12972a-->
::: {.slide title="Rang numérique et seuillage en virgule flottante"}

<!--en:af221f3a-->
[Géométrie des sous-espaces en pratique]{.kicker}

<!--en:32f43893-->
- **Les zéros exacts ne sont pas fiables :** les erreurs d'arrondi perturbent les valeurs singulières d'au plus $\|\mathbf{E}\|_2 \sim \epsilon_{\text{mach}}\sigma_1$ (inégalité de Weyl), si bien qu'un zéro mathématique ressort d'ordinaire autour de $10^{-15}\sigma_1$ et seulement parfois égal à $0$ exact.

<!--en:bafa107f-->
- **Tolérance standard sur le rang :** `np.linalg.matrix_rank` compte les valeurs singulières dépassant $\text{tol} = \sigma_1 \max(m, n)\,\epsilon_{\text{mach}}$ :

<!--en:0de1e335-->
::: {.slide title="SVD tronquée et théorème d'Eckart-Young"}

<!--en:b543f5a2-->
[Meilleure approximation de faible rang]{.kicker}

<!--en:ffd7cb7c-->
- **SVD tronquée au rang $k$ :** $\mathbf{A}_k = \sum_{i=1}^k \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ ne stocke que $k(m + n + 1)$ nombres au lieu de $mn$.

<!--en:2abd922f-->
- **Théorème d'Eckart-Young-Mirsky :** $\mathbf{A}_k$ minimise $\|\mathbf{A} - \mathbf{B}\|$ parmi toutes les matrices de rang $\operatorname{rank}\mathbf{B} \le k$, tant en norme spectrale ($\sigma_{k+1}$) qu'en norme de Frobenius ($\sqrt{\sum_{i>k}\sigma_i^2}$).

<!--en:ff4cebcb-->
- **Unicité :** l'approximation optimale est unique en norme de Frobenius dès que $\sigma_k > \sigma_{k+1}$.

<!--en:08e958b3-->
::: {.slide title="Démontrer Eckart-Young par intersection de sous-espaces"}

<!--en:446a2f57-->
[Démonstration d'Eckart-Young]{.kicker}

<!--en:1c08f8b4-->
- **Décompte de dimensions ($\dim\mathcal{K} + \dim\mathcal{V} > n$) :** toute matrice concurrente $\mathbf{B}$ de rang $\operatorname{rank}\mathbf{B} \le k$ a un noyau $\mathcal{K} = \ker\mathbf{B}$ de dimension au moins $n - k$, tandis que $\mathcal{V} = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_{k+1}\}$ est de dimension $k + 1$.

<!--en:8aa8500f-->
- **Intersection non triviale :** comme $(n - k) + (k + 1) = n + 1 > n$, $\mathcal{K} \cap \mathcal{V}$ contient un vecteur unitaire $\mathbf{x} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i$ ($\sum c_i^2 = 1$) vérifiant $\mathbf{B}\mathbf{x} = \mathbf{0}$.

<!--en:af7cdcdc-->
- **Minoration :** sur ce vecteur $\mathbf{x}$, $\mathbf{A}$ étire encore d'au moins $\sigma_{k+1}$ :
  $$\|\mathbf{A} - \mathbf{B}\|_2^2 \ge \|\mathbf{A}\mathbf{x}\|^2 = \sum_{i=1}^{k+1} c_i^2\sigma_i^2 \ge \sigma_{k+1}^2$$

<!--en:d2fe36ab-->
::: {.slide title="Inégalité de Weyl et démonstration en norme de Frobenius"}

<!--en:bbe6e269-->
[Perturbation et borne de Frobenius]{.kicker}

<!--en:c675117a-->
- **Lemme de Weyl :** $\sigma_{i+j-1}(\mathbf{X} + \mathbf{Y}) \le \sigma_i(\mathbf{X}) + \sigma_j(\mathbf{Y})$ en comparant $\mathbf{X} + \mathbf{Y}$ à la troncature $\mathbf{X}_{i-1} + \mathbf{Y}_{j-1}$ de rang au plus $(i+j-2)$.

<!--en:301f86d1-->
- **Stabilité 1-lipschitzienne ($j = 1$) :** $|\sigma_i(\mathbf{A} + \mathbf{E}) - \sigma_i(\mathbf{A})| \le \|\mathbf{E}\|_2$.

<!--en:b02dc226-->
- **Démonstration pour Frobenius ($j = k + 1$) :** $\sigma_i(\mathbf{A} - \mathbf{B}) \ge \sigma_{k+i}(\mathbf{A}) \implies \|\mathbf{A} - \mathbf{B}\|_F^2 \ge \sum_{i>k}\sigma_i^2$.

<!--en:8325b921-->
::: {.slide title="Eckart-Young sur une photographie 400×500"}

<!--en:f4d7a406-->
[Compression de faible rang]{.kicker}

<!--en:0401e6b4-->
- **Décroissance en loi de puissance ($\sigma_i \propto i^{-1.1}$) :** comme les valeurs singulières des images naturelles décroissent rapidement, $k = 20$ dyades captent $99.4\%$ de l'énergie de Frobenius ($8\%$ d'erreur relative) avec seulement $9\%$ des paramètres, surpassant de près d'un facteur $4\times$ la projection sur les 20 colonnes de plus grande norme de l'image ($31\%$ d'erreur).

<!--en:ee83e44a-->
::: {.slide title="Rapport d'énergie, centrage et débruitage par SVD"}

<!--en:ac2363f5-->
[Choisir le rang k]{.kicker}

<!--en:fc7bc863-->
- **Rapport d'énergie de Frobenius :** la fraction d'énergie quadratique totale retenue au rang $k$ détermine directement l'erreur relative de Frobenius :
  $$\text{Energy}(k) = \frac{\sum_{i \le k} \sigma_i^2}{\sum_{i=1}^r \sigma_i^2} = 1 - \frac{\|\mathbf{A} - \mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2}$$

<!--en:6bc9b36e-->
- **Dominance de la moyenne et débruitage de Gavish-Donoho :** sur la photo non centrée, $\sigma_1^2$ concentre $89\%$ de l'énergie du seul fait de la luminosité moyenne ; en présence d'un bruit additif $\mathbf{A} = \mathbf{B} + \mathbf{N}$ ($\sigma_{\text{noise}}$), le seuillage dur optimal écarte les valeurs singulières inférieures à $\tfrac{4}{\sqrt{3}}\sqrt{n}\,\sigma_{\text{noise}} \approx 2.309\sqrt{n}\,\sigma_{\text{noise}}$.

<!--en:e8285937-->
::: {.slide title="Rapport d'énergie, centrage et débruitage par SVD (suite)"}

<!--en:ac2363f5-2-->
[Choisir le rang k]{.kicker}

<!--en:12883fff-->
::: {.slide title="Analyse en composantes principales par SVD centrée"}

<!--en:01a7963e-->
[Réduction de dimension]{.kicker}

<!--en:71672a77-->
- **Centrer d'abord ($\tilde{\mathbf{X}} = \mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^\top$) :** le sous-espace affine optimal de dimension $k$ passe toujours par la moyenne empirique $\bar{\mathbf{x}}$, avec pour covariance $\mathbf{C} = \tfrac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \tfrac{1}{n}\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$.

<!--en:870e8729-->
- **Variance maximale = erreur minimale :** d'après Rayleigh et Eckart-Young, les premiers vecteurs singuliers à droite $\mathbf{v}_1, \ldots, \mathbf{v}_k$ de $\tilde{\mathbf{X}}$ maximisent simultanément la variance projetée ($\sigma_i^2/n$) et minimisent l'erreur de reconstruction :
  $$\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top = \tilde{\mathbf{X}}_k$$

<!--en:1ea42704-->
::: {.slide title="Variance de l'ACP et erreur de reconstruction en code"}

<!--en:653250e1-->
[L'ACP en pratique]{.kicker}

<!--en:e8327347-->
Sur un nuage de 300 points tourné de $36^\circ$ avec des écarts-types théoriques $3.0$ et $0.8$, la SVD des données centrées retrouve l'axe principal et fait coïncider l'erreur quadratique moyenne de rang 1 avec $\sigma_2^2/n$ :

<!--en:e463bb22-->
**Que se passe-t-il si l'on oublie de centrer ?** Sans soustraire `X.mean(0)`, $\mathbf{v}_1$ pointe de l'origine vers le centre de gravité $\bar{\mathbf{x}}$ du nuage plutôt que selon son axe de plus grande dispersion.

<!--en:aa02b9ce-->
::: {.slide title="La pseudo-inverse de Moore-Penrose A⁺"}

<!--en:c3ab6d89-->
[Résolution de systèmes linéaires]{.kicker}

<!--en:6941a537-->
- **Inverser les étirements non nuls :** pour toute matrice $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{m \times n}$, la *pseudo-inverse de Moore-Penrose* $\mathbf{A}^+ \in \mathbb{R}^{n \times m}$ vaut :
  $$\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$$
  où $\boldsymbol{\Sigma}^+_{ii} = 1/\sigma_i$ si $\sigma_i > 0$ et $0$ sinon.

<!--en:584dadfc-->
- **Moindres carrés de norme minimale ($\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$) :** en coordonnées singulières $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ et $\mathbf{c} = \mathbf{U}^\top\mathbf{b}$, $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 = \sum_{i \le r}(\sigma_i y_i - c_i)^2 + \sum_{i > r} c_i^2$.

<!--en:5a3a695e-->
- **Rôles disjoints :** poser $y_i = c_i/\sigma_i$ ($i \le r$) minimise le résidu, tandis qu'annuler les coordonnées du noyau $y_i = 0$ ($i > r$) minimise $\|\mathbf{x}\| = \|\mathbf{y}\|$.

<!--en:b89786e5-->
::: {.slide title="La régression ridge vue comme filtre spectral"}

<!--en:e5951b8f-->
[Moindres carrés régularisés]{.kicker}

<!--en:88887837-->
- **Pourquoi les petites valeurs singulières sont dangereuses :** dans $\mathbf{A}^+\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\mathbf{v}_i$, diviser par un $\sigma_i$ minuscule amplifie le bruit de mesure suivant $\mathbf{u}_i$ d'un facteur $1/\sigma_i$.

<!--en:dce07e2d-->
- **Facteurs de filtrage ridge contre SVD tronquée :** la régression ridge $\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 + \lambda\|\mathbf{x}\|^2$ (décroissance des poids) amortit progressivement les directions vérifiant $\sigma_i^2 \ll \lambda$ au lieu de les couper brutalement :
  $$\mathbf{x}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b} = \sum_{i=1}^r \underbrace{\frac{\sigma_i^2}{\sigma_i^2 + \lambda}}_{\text{ridge filter}} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i$$

<!--en:476fa6b8-->
::: {.slide title="La régression ridge vue comme filtre spectral (suite)"}

<!--en:e5951b8f-2-->
[Moindres carrés régularisés]{.kicker}

<!--en:dd6280ee-->
::: {.slide title="Le nombre de conditionnement κ(A) = σ₁ / σᵣ"}

<!--en:7fee687a-->
[Sensibilité et conditionnement]{.kicker}

<!--en:951dbff6-->
- **Rapport des étirements extrêmes :** $\kappa(\mathbf{A}) = \sigma_1/\sigma_r \ge 1$ ($\kappa = 1$ pour $\mathbf{Q}$ orthogonale ; $\kappa = \infty$ pour une matrice singulière).

<!--en:8952f9ff-->
- **Amplification de l'erreur relative :** perturber $\mathbf{A}\mathbf{x} = \mathbf{b}$ de $\delta\mathbf{b}$ amplifie l'erreur relative sur la solution d'au plus $\kappa(\mathbf{A})$ : $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$.

<!--en:334a9eb7-->
- **Élévation au carré par la matrice de Gram :** $\kappa(\mathbf{A}^\top\mathbf{A}) = (\sigma_1/\sigma_r)^2 = \kappa(\mathbf{A})^2$.

<!--en:532e26c1-->
::: {.slide title="Amplification par le nombre de conditionnement et vallées étroites"}

<!--en:8ac50f08-->
[Conditionnement en code et en optimisation]{.kicker}

<!--en:1a3f826c-->
- **Zigzags de la descente de gradient :** sur $\tfrac{1}{2}\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2$, les lignes de niveau ont un rapport d'axes $\kappa(\mathbf{A})$ tandis que la hessienne $\mathbf{H} = \mathbf{A}^\top\mathbf{A}$ a pour nombre de conditionnement $\kappa(\mathbf{A})^2$, faisant rebondir la descente de gradient entre les parois abruptes de la vallée.

<!--en:1a4f4500-->
::: {.slide title="LoRA : adaptation de faible rang des poids préentraînés"}

<!--en:c282af95-->
[La SVD en apprentissage profond moderne]{.kicker}

<!--en:66c5e62b-->
- **Branche parallèle de rang $k$ :** LoRA fige une matrice de poids préentraînée $\mathbf{W} \in \mathbb{R}^{m \times n}$ et apprend une correction de rang $k$ de la forme $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$ ($\mathbf{B} \in \mathbb{R}^{m \times k}$, $\mathbf{A} \in \mathbb{R}^{k \times n}$) :
  $$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$$

<!--en:d88c4699-->
- **Compression des paramètres d'un facteur $256\times$ :** pour une couche de transformeur $4096 \times 4096$ ($16.8\text{M}$ de poids), le rang $k = 8$ n'entraîne que $k(m+n) = 65{,}536$ paramètres ($0.39\%$) et fusionne avec $\mathbf{W}$ sans aucun surcoût à l'inférence.

<!--en:e7632779-->
- **Ce que dit Eckart-Young :** toute mise à jour complète $\Delta\mathbf{W}_{\text{full}}$ peut être approchée à $\sigma_{k+1}(\Delta\mathbf{W}_{\text{full}})$ près par un adaptateur de rang $k$ ; LoRA réussit lorsqu'*une* mise à jour de faible rang atteint une perte faible, constat empirique plutôt que conséquence d'Eckart-Young.

<!--en:bb7116ae-->
::: {.slide title="Décomposition polaire et boucle de Newton-Schulz dans Muon"}

<!--en:3404bb3f-->
[Mises à jour matricielles orthogonalisées]{.kicker}

<!--en:848c8ee2-->
- **Facteur polaire ($\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$) :** matrice orthogonale la plus proche ($\sigma_i \to 1$), utilisée par Muon pour mettre à jour toutes les directions actives à l'échelle unité.

<!--en:16ebe4d9-->
- **Boucle de Newton-Schulz par produits matriciels :** itérer $\mathbf{X}_{t+1} = \tfrac{1}{2}(3\mathbf{X}_t - \mathbf{X}_t\mathbf{X}_t^\top\mathbf{X}_t)$ à partir de $\mathbf{M}/\|\mathbf{M}\|_F$ applique $p(\sigma) = \tfrac{1}{2}(3\sigma - \sigma^3) \to 1$.

<!--en:01874494-->
::: {.slide title="Décomposition polaire et boucle de Newton-Schulz dans Muon (suite)"}

<!--en:3404bb3f-2-->
[Mises à jour matricielles orthogonalisées]{.kicker}

<!--en:caa05cc5-->
::: {.slide title="Normalisation spectrale et mesure de la décroissance"}

<!--en:12a018c4-->
[Contrôler et auditer les spectres]{.kicker}

<!--en:4324e5b6-->
- **Contrôle de Lipschitz via $\sigma_1 = \|\mathbf{W}\|_2$ :** puisque $\|\mathbf{W}\mathbf{x} - \mathbf{W}\mathbf{x}'\| \le \sigma_1\|\mathbf{x} - \mathbf{x}'\|$, la normalisation spectrale divise $\mathbf{W}$ par une estimation de $\sigma_1$ suivie au moyen de 1 pas de la méthode de la puissance itérée alternée ($\mathbf{u} \leftarrow \mathbf{W}\mathbf{v}$, $\mathbf{v} \leftarrow \mathbf{W}^\top\mathbf{u}$) par mise à jour.

<!--en:0cf125e8-->
- **Le faible rang se mesure, il ne se présume pas :** comparer une matrice de bruit gaussien $400 \times 500$ à la photographie de chat centrée montre pourquoi la compression de faible rang exige une décroissance spectrale :

<!--en:77589ef0-->
::: {.slide title="Vérification des acquis : SVD, Eckart-Young et conditionnement"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:f2fddd7e-->
1. **Valeurs singulières contre valeurs propres :** pour $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ de valeurs propres $2 \pm i$ ($|\lambda| = \sqrt{5}$), les valeurs singulières valent-elles $\sqrt{5}$ ? Quel lien relie $\sigma_1, \sigma_2$ à $\det\mathbf{A} = 5$ ?

<!--en:e4ee50ac-->
2. **Nombre de conditionnement du cisaillement :** le cisaillement $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ a pour valeurs singulières $\sigma_1 = \varphi$ et $\sigma_2 = 1/\varphi$ ($\varphi \approx 1.618$). Que valent $\kappa(\mathbf{T})$ et $\kappa(\mathbf{T}^\top\mathbf{T})$ ?

<!--en:56eaab30-->
3. **Pseudo-inverse d'un système sous-déterminé :** quelle solution $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ la pseudo-inverse renvoie-t-elle pour l'unique équation $x_1 + x_2 = 2$, et pourquoi ?

<!--en:51647851-->
**Réponses :**
**1.** Non : $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ a pour valeurs propres $\sigma_{1,2}^2 = (15 \pm 5\sqrt{5})/2$, d'où $\sigma_1 \approx 3.618$ et $\sigma_2 \approx 1.382$ ; leur produit vérifie $\sigma_1\sigma_2 = 5 = |\det\mathbf{A}| = |\lambda_1\lambda_2|$.
**2.** $\kappa(\mathbf{T}) = \sigma_1/\sigma_2 = \varphi / (1/\varphi) = \varphi^2 \approx 2.618$, et former la matrice de Gram l'élève au carré : $\kappa(\mathbf{T}^\top\mathbf{T}) = \varphi^4 \approx 6.854$.
**3.** $\hat{\mathbf{x}} = (1, 1)$, unique point de la droite $x_1 + x_2 = 2$ le plus proche de l'origine (composante nulle suivant le vecteur $(1, -1)$ du noyau).

<!--en:bdfd89ce-->
::: {.slide title="Résumé : décomposition en valeurs singulières"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:90899ac6-->
| Concept / outil | Expression mathématique | Propriété fondamentale et rôle en apprentissage profond |

<!--en:7e10e6bb-->
| **SVD et somme dyadique** | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ | Existe pour toute matrice $m \times n$ ; $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$ avec $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ |

<!--en:a31b6905-->
| **Quatre sous-espaces et normes** | $r = \#\{\sigma_i > 0\}$, $\|\mathbf{A}\|_2 = \sigma_1$, $\|\mathbf{A}\|_F^2 = \sum \sigma_i^2$ | $\mathbf{v}_{1..r}$ engendrent l'espace des lignes, $\mathbf{v}_{r+1..n}$ le noyau, $\mathbf{u}_{1..r}$ l'espace des colonnes, $\mathbf{u}_{r+1..m}$ le noyau à gauche |

<!--en:6dcfc3e0-->
| **Eckart-Young et ACP** | $\|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$, $\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i>k} \sigma_i^2$ | La SVD tronquée $\mathbf{A}_k$ est l'approximation optimale de rang $k$ ; sur données centrées, $\tilde{\mathbf{X}}_k$ fournit l'ACP |

<!--en:46013541-->
| **Pseudo-inverse et ridge** | $\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$, filtre $\frac{\sigma_i^2}{\sigma_i^2 + \lambda}$ | $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ est la solution des moindres carrés de norme minimale ; ridge amortit le bruit des petites $\sigma_i$ |

<!--en:507f86d3-->
| **Nombre de conditionnement $\kappa(\mathbf{A})$** | $\kappa(\mathbf{A}) = \sigma_1/\sigma_r$, $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$ | Borne l'amplification d'erreur et l'allongement des vallées ; $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ |

<!--en:a15e9770-->
| **LoRA, Muon et Lipschitz** | $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$, $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$, $\mathbf{W}/\sigma_1$ | LoRA comprime les adaptateurs ; Newton-Schulz calcule $\mathbf{U}\mathbf{V}^\top$ pour Muon ; $\sigma_1$ borne l'étirement d'une couche |
