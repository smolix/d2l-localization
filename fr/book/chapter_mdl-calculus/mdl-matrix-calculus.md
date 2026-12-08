<!--en:f4c72ea5-->
# Calcul matriciel

<!--en:73790c9f-->
Dans les deux sections précédentes, nous avons traité une perte comme une fonction de variables scalaires. À la :numref:`sec_mdl-multivariable_calculus`, nous avons assemblé son gradient sous la forme d'une colonne de dérivées partielles, et à la :numref:`sec_mdl-chain-rule-graphs`, nous avons calculé cette colonne par une passe arrière à travers un graphe portant un seul nombre par nœud. Or un réseau de neurones ne s'écrit pas avec des scalaires : chaque couche transforme un vecteur en un vecteur, et ses poids forment une matrice. Qu'est-ce que la dérivée d'une perte par rapport à un vecteur ou à une matrice, et comment la calculer d'un seul bloc pour une couche entière ?

<!--en:a9950bb3-->
Un réseau suffisamment petit pour être traité à la main montre exactement ce qu'il nous faut. Considérons un réseau à deux entrées, deux neurones cachés ReLU et une sortie,

<!--en:3d87584d-->
où $\boldsymbol\varphi$ applique $\max(0,\cdot)$ à chaque coordonnée. En $\mathbf x=(1,1)$, les pré-activations valent $\mathbf W_1\mathbf x+\mathbf b=(3,-2)$, si bien que le second neurone caché est éteint, le vecteur caché vaut $(3,0)$ et la sortie vaut $g=6$. Un pas d'entraînement soulève trois questions au sujet de cette sortie. Premièrement, si l'entrée se déplace d'un petit vecteur $\boldsymbol\delta$, la sortie varie de $2\delta_1+4\delta_2$, une ligne de deux nombres qui est la transposée du gradient colonne. Deuxièmement, si la matrice de poids varie de $\Delta\mathbf W_1$, la sortie varie de $2\,\Delta W_{11}+2\,\Delta W_{12}$ et ne dépend aucunement de la seconde ligne, de sorte que la dérivée par rapport à une matrice est elle-même une matrice, $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$. Troisièmement, la couche cachée $\mathbf x\mapsto\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ envoie un vecteur sur un vecteur. Ni une pente scalaire ni un vecteur gradient ne suffisent à décrire sa dérivée, alors même que la sortie ne dépend de $\mathbf W_1$ qu'à travers cette couche.

<!--en:9896c009-->
De telles dérivées sont étonnamment faciles à fausser à la main. Si vous oubliez une transposition sur une matrice de poids carrée, les dimensions restent compatibles, aucune erreur n'est signalée et l'entraînement déraille silencieusement. Les tables de référence de dérivées matricielles comptent des centaines de formules, mais les consulter protège bien mal contre ce genre d'étourderie.

<!--en:1fb10f31-->
Cette section répond à ces trois questions à l'aide d'un seul objet et d'un seul principe. La dérivée d'une application à valeurs vectorielles est une matrice, la *matrice jacobienne*, définie comme la meilleure approximation linéaire de l'application. Composer des applications revient à multiplier leurs matrices jacobiennes, si bien que la dérivée d'un réseau devient un produit de matrices, une par couche. Tous les gradients dont une couche a besoin (formes linéaires et quadratiques, moindres carrés, produits matriciels et softmax) découlent alors d'une méthode unique : écrire la variation au premier ordre de la fonction et y lire directement le gradient comme coefficient. Cette même méthode produit la passe arrière de chaque couche utilisée à la :numref:`sec_backprop`, ainsi que $\mathbf p-\mathbf y$, le gradient du classifieur obtenu à la :numref:`subsec_softmax_and_derivatives`.

<!--en:da468fe6-->
Trois résultats méritent d'être retenus : le produit des matrices jacobiennes de l':eqref:`eq_mdl-jacobian-product`, la règle selon laquelle un gradient a toujours la même forme que sa variable, et la règle de rétropropagation de l':eqref:`eq_mdl-matmul-vjp` pour un produit matriciel. Vous pouvez passer la démonstration de la règle de la chaîne en première lecture, mais pas la méthode de la différentielle (:numref:`subsec_mdl-differential-method`), car toute la suite repose sur elle.

<!--en:857f9054-->
Nous utilisons les importations suivantes tout au long de cette section.

<!--en:85828374-->
## La matrice jacobienne

<!--en:034d0cbc-->
### La meilleure approximation linéaire

<!--en:e8b70472-->
Au voisinage de $\mathbf x=(1,1)$, la couche cachée de notre réseau est affine, de sorte que son approximation linéaire y est exacte et ne laisse aucune erreur à analyser. Commençons donc par une application non linéaire courbe que nous réutiliserons comme exemple fil rouge ici et dans la section suivante, avant de revenir au réseau une fois la définition posée :

<!--en:57c9a288-->
En $\mathbf x_0$, l'application vaut $\mathbf f(\mathbf x_0)=(0.9794,\ 0.6250)$. Chacune des deux sorties possède deux dérivées partielles : $\partial f_1/\partial x=1$, $\partial f_1/\partial y=\cos y=0.8776$, $\partial f_2/\partial x=x=0.5$ et $\partial f_2/\partial y=1$. Nous rangeons ces quatre nombres dans une matrice comportant une ligne par sortie et une colonne par entrée,

<!--en:fec0a449-->
La colonne $j$ indique comment réagissent les deux sorties lorsque l'entrée $j$ varie. Cette matrice est la dérivée de $\mathbf f$ en $\mathbf x_0$, au sens où $\mathbf f(\mathbf x_0+\boldsymbol\delta)\approx\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ pour $\boldsymbol\delta$ petit, et aucune autre matrice n'approche $\mathbf f$ d'aussi près.

<!--en:5b6eb18a-->
À une variable, la dérivée est la pente de la meilleure approximation affine, $f(x+\delta)\approx f(x)+f'(x)\,\delta$. La généralisation aux fonctions à valeurs vectorielles repose sur la même approximation locale. Nous disons que $\mathbf f:\mathbb R^n\to\mathbb R^m$ est *différentiable* en $\mathbf x$ s'il existe une matrice $\mathbf J\in\mathbb R^{m\times n}$ telle que

<!--en:d2d1660b-->
c'est-à-dire telle que l'erreur du modèle linéaire $\mathbf f(\mathbf x)+\mathbf J\boldsymbol\delta$, divisée par $\|\boldsymbol\delta\|$, tende vers zéro lorsque $\boldsymbol\delta\to\mathbf 0$. Lorsqu'une telle matrice existe, elle est unique. Nous l'appelons la *matrice jacobienne* (Jacobian matrix) $\mathbf J_{\mathbf f}(\mathbf x)$, et ses coefficients sont tout simplement les dérivées partielles :

<!--en:03a5d172-->
Pour comprendre pourquoi, substituons la perturbation $\boldsymbol\delta=t\,\mathbf e_j$ (un petit pas le long du $j$-ième axe de coordonnées) dans l':eqref:`eq_mdl-jacobian-linearization` et examinons la composante $i$. Diviser par $t$ puis faire tendre $t\to0$ fait apparaître $\partial f_i/\partial x_j$ à l'entrée $(i,j)$, quelle que soit la matrice $\mathbf J$ dont nous étions partis. Les dérivées partielles fournissent donc les coefficients de $\mathbf J$, tandis que l'approximation linéaire en constitue la définition.

<!--en:5c101401-->
L'existence des dérivées partielles ne suffit pas à elle seule à garantir la différentiabilité. Reprenons la fonction $f(x,y)=2xy/(x^2+y^2)$ avec $f(0,0)=0$ de la :numref:`subsec_mdl-gradient` : ses deux dérivées partielles valent $0$ à l'origine, mais $f$ vaut $1$ tout le long de la diagonale $x=y$. La seule matrice jacobienne candidate est le vecteur ligne nul, dont l'erreur d'approximation le long de la diagonale reste égale à $1$ aussi petit que soit $\boldsymbol\delta$ ; $f$ n'admet donc pas de matrice jacobienne à l'origine. La continuité des dérivées partielles suffit à exclure un tel comportement : si chaque dérivée partielle $\partial f_i/\partial x_j$ existe au voisinage de $\mathbf x$ et est continue en $\mathbf x$, alors $\mathbf f$ est différentiable en $\mathbf x$ :cite:`Rudin.1976`.

<!--en:d6346454-->
La :numref:`fig_mdl-cal-jacobian-ellipse` illustre géométriquement cette définition : au voisinage de $\mathbf x_0$, l'application se comporte comme sa matrice jacobienne. Un cercle de rayon $r$ centré en $\mathbf x_0$ a pour image presque exacte l'ellipse $\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ ($\|\boldsymbol\delta\|=r$), dont les demi-axes valent $r$ fois les valeurs singulières de $\mathbf J$ (comme montré à la :numref:`sec_mdl-svd-low-rank`, toute matrice transforme le cercle unité en une ellipse ayant ces demi-axes). Ici, les valeurs singulières valent $1.706$ et $0.329$, si bien que le cercle de rayon $0.35$ devient une ellipse de demi-axes $0.60$ et $0.12$. L'écart maximal entre l'image exacte et l'ellipse vaut $0.061$ pour $r=0.35$ et $0.015$ pour $r=0.175$ : diviser le rayon par deux divise l'écart par quatre.

<!--en:6e36b754-->
![Une application différentiable s'identifie localement à sa matrice jacobienne. Deux cercles de rayons $0.35$ et $0.175$ autour de $\mathbf x_0=(0.5,0.5)$ (à gauche) et leurs images par $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ (à droite, en bleu) comparées aux ellipses $\mathbf f(\mathbf x_0)+\mathbf J(\mathbf x_0)\boldsymbol\delta$ (en orange, pointillés). Les demi-axes de chaque ellipse valent le rayon multiplié par les valeurs singulières $1.71$ et $0.33$ de $\mathbf J$. Diviser le rayon par deux réduit l'écart maximal entre l'image et l'ellipse de $0.061$ à $0.015$, illustrant le reste en $o(\|\boldsymbol\delta\|)$.](../img/mdl-cal-jacobian-ellipse.svg)

<!--en:52fa1559-->
La définition garantit que l'erreur du modèle linéaire divisée par $\|\boldsymbol\delta\|$ tend vers zéro, sans préciser à quelle vitesse. Réduisons une perturbation d'un facteur dix à chaque étape et observons ce rapport.

<!--en:c916787b-->
Le rapport décroît de $0.09$ à $0.009$, $0.0009$ puis $0.00009$. Il tend bien vers zéro, confirmant le reste en $o(\|\boldsymbol\delta\|)$ de la définition. Remarquez qu'il est en outre divisé par dix chaque fois que $\|\boldsymbol\delta\|$ est divisée par dix, ce qui signifie que l'erreur elle-même est divisée par cent et est en $O(\|\boldsymbol\delta\|^2)$. La définition ne garantit que la première propriété ; cette décroissance quadratique plus rapide tient au fait que $\mathbf f$ possède des dérivées secondes continues.

<!--en:aaee95f0-->
### Gradients, hessiennes et forme d'une dérivée

<!--en:99eab6cd-->
Tant le gradient que la hessienne étudiés à la :numref:`sec_mdl-multivariable_calculus` sont des cas particuliers de la matrice jacobienne. Les envisager sous cet angle tranche une question de dimensions qui surgit dans tout calcul à la main : savoir si une dérivée est un vecteur ligne ou un vecteur colonne, et comment disposer une dérivée par rapport à une matrice.

<!--en:3c0fda6b-->
Pour une fonction à valeurs scalaires $f:\mathbb R^n\to\mathbb R$ ($m=1$), la matrice jacobienne se réduit à une unique ligne, $\partial f/\partial\mathbf x=[\partial f/\partial x_1,\ldots,\partial f/\partial x_n]$, et l':eqref:`eq_mdl-jacobian-linearization` devient le développement au premier ordre $f(\mathbf x+\boldsymbol\delta)\approx f(\mathbf x)+(\partial f/\partial\mathbf x)\,\boldsymbol\delta$. À la :numref:`sec_mdl-multivariable_calculus`, nous avions écrit le gradient sous forme de vecteur colonne. Les deux sont simplement transposés l'un de l'autre,

<!--en:a2b3c086-->
et nous utilisons les deux dans cet ouvrage, chacun pour son usage propre. Les matrices jacobiennes d'applications à valeurs vectorielles sont de taille $m\times n$, avec une ligne par sortie, afin que la règle de la chaîne ci-dessous se compose naturellement sans transpositions. Les gradients de fonctions scalaires sont des vecteurs colonnes, $\nabla_{\mathbf x}f$, épousant la forme de $\mathbf x$ pour qu'un optimiseur puisse les soustraire directement. Pour notre réseau d'ouverture, $\partial g/\partial\mathbf x=(2,\ 4)$ est une matrice jacobienne $1\times2$, tandis que $\nabla_{\mathbf x}g=(2,4)^\top$ est le gradient colonne.

<!--en:09191df4-->
Une fonction scalaire d'une matrice $\mathbf W\in\mathbb R^{p\times q}$ requiert une convention supplémentaire. Nous définissons son gradient $\nabla_{\mathbf W}f$ comme la matrice $p\times q$ de coefficients $\partial f/\partial W_{ij}$, de même forme que $\mathbf W$. Le développement au premier ordre s'écrit alors

<!--en:6ed0c8ac-->
où le produit scalaire $\langle\cdot,\cdot\rangle$ multiplie élément par élément deux matrices de mêmes dimensions et fait la somme des produits, exactement comme le produit scalaire usuel des deux matrices aplaties en vecteurs. En d'autres termes, la variation au premier ordre de $f$ est la somme, sur tous les coefficients, du produit « sensibilité fois perturbation ». Dans notre exemple d'ouverture, $\nabla_{\mathbf W_1}g$ est la matrice $2\times2$ $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$, et $\langle\nabla_{\mathbf W_1}g,\Delta\mathbf W_1\rangle=2\,\Delta W_{11}+2\,\Delta W_{12}$ redonne exactement la variation trouvée plus haut. Cela fournit un test de cohérence universel pour toutes les formules de cette section : un gradient a toujours exactement la forme de sa variable. Si le gradient que vous avez établi n'a pas cette forme, il manque une transposition.

<!--en:485f2187-->
Dériver une fois de plus fait apparaître la hessienne. Le champ de gradients $\nabla f:\mathbb R^n\to\mathbb R^n$ est lui-même une application à valeurs vectorielles, et sa matrice jacobienne est la matrice des dérivées partielles secondes, la hessienne $\mathbf H_f$, de coefficients $[\mathbf H_f]_{ij}=\partial^2 f/\partial x_i\partial x_j$. En toute rigueur, $[\mathbf J_{\nabla f}]_{ij}=\partial^2 f/\partial x_j\partial x_i$ applique les deux dérivations dans l'ordre inverse, mais les deux coïncident, et $\mathbf H_f$ est symétrique, dès que les dérivées partielles croisées sont continues (théorème de Clairaut-Schwarz de la :numref:`sec_mdl-multivariable_calculus`).

<!--en:c2908534-->
## La règle de la chaîne pour les matrices jacobiennes

<!--en:97899d81-->
Un réseau de neurones est une composition de couches. Sur un graphe scalaire, la règle de la chaîne faisait la somme des produits de dérivées le long de tous les chemins reliant une entrée à une sortie (:numref:`subsec_mdl-chain-rule-paths`). Lorsque les couches sont des applications à valeurs vectorielles, cette somme sur les chemins devient un produit matriciel.

<!--en:98da1538-->
### La composition vue comme produit matriciel

<!--en:58801f19-->
**Proposition (règle de la chaîne).** *Si $\mathbf f:\mathbb R^n\to\mathbb R^p$ est différentiable en $\mathbf x$ et $\mathbf g:\mathbb R^p\to\mathbb R^m$ est différentiable en $\mathbf f(\mathbf x)$, alors $\mathbf g\circ\mathbf f$ est différentiable en $\mathbf x$ et*

<!--en:70d285b2-->
**Démonstration.** Posons $\mathbf y=\mathbf f(\mathbf x)$, $\mathbf A=\mathbf
J_{\mathbf f}(\mathbf x)$ et $\mathbf B=\mathbf J_{\mathbf g}(\mathbf y)$. L'idée consiste simplement à injecter le modèle linéaire de $\mathbf f$ dans le modèle linéaire de $\mathbf g$. D'après l':eqref:`eq_mdl-jacobian-linearization`, $\mathbf f(\mathbf x+\boldsymbol\delta)=\mathbf y+\mathbf A\boldsymbol\delta
+o(\|\boldsymbol\delta\|)$. En notant ce déplacement $\boldsymbol\eta=\mathbf A\boldsymbol\delta+o(\|\boldsymbol\delta\|)$ et en le passant à $\mathbf g$, nous obtenons

<!--en:f9e388d4-->
La seconde égalité repose sur deux faits. Premièrement, multiplier un reste en $o(\|\boldsymbol\delta\|)$ par la matrice fixe $\mathbf B$ conserve un terme en $o(\|\boldsymbol\delta\|)$. Deuxièmement, comme $\|\boldsymbol\eta\|\le\|\mathbf A\|\,\|\boldsymbol\delta\|+o(\|\boldsymbol\delta\|)$ est majorée par un multiple constant de $\|\boldsymbol\delta\|$, le reste $o(\|\boldsymbol\eta\|)$ issu de $\mathbf g$ est lui aussi en $o(\|\boldsymbol\delta\|)$ ; c'est la seule étape qui ne soit pas purement algébrique. Le coefficient devant $\boldsymbol\delta$ est donc une matrice vérifiant l':eqref:`eq_mdl-jacobian-linearization`, et par unicité il s'agit de la matrice jacobienne de la composée : $\mathbf J_{\mathbf g\circ\mathbf f}=\mathbf B\mathbf A$. $\blacksquare$

<!--en:45fafdb2-->
Examiner un seul coefficient du produit redonne la somme scalaire sur les chemins : $[\mathbf B\mathbf A]_{ik}=\sum_j (\partial g_i/\partial y_j)(\partial f_j/\partial x_k)$ somme, sur toutes les variables intermédiaires $y_j$, le produit des dérivées le long de chaque chemin allant de $x_k$ à $g_i$.

<!--en:8b504874-->
### La matrice jacobienne d'un réseau

<!--en:68938a3f-->
En revenant à notre réseau d'ouverture, nous pouvons le voir comme la composée de trois applications : la transformation affine $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$, l'activation ReLU $\mathbf h=\boldsymbol\varphi(\mathbf a)$ et la sortie linéaire $g=\mathbf w_2^\top\mathbf h$. La première application est déjà affine, de sorte que sa matrice jacobienne vaut $\mathbf W_1$ ; le biais décale la valeur sans modifier la pente. L'activation ReLU agit indépendamment sur chaque coordonnée, avec une pente égale à $1$ là où $a_i>0$ et à $0$ là où $a_i<0$, si bien que sa matrice jacobienne est la matrice diagonale $\operatorname{diag}(\mathbf m)$ formée à partir du *masque* $\mathbf m$ de ces pentes. Enfin, l'application de sortie a pour matrice jacobienne $\mathbf w_2^\top$. En $\mathbf x=(1,1)$, où $\mathbf a=(3,-2)$ et $\mathbf m=(1,0)$, la règle de la chaîne multiplie ces trois facteurs :

<!--en:1ead6a0f-->
Le masque annule la seconde coordonnée de $\mathbf w_2^\top$, si bien que la seconde ligne de $\mathbf W_1$ n'atteint jamais la sortie : les poids d'un neurone inactif ne contribuent en rien à la dérivée (:numref:`fig_mdl-cal-relu-net-jacobian`). La ligne $(2,4)$ obtenue correspond bien à la variation $2\delta_1+4\delta_2$ trouvée en ouverture. Pour une autre entrée, le masque change et la matrice jacobienne avec lui. Par exemple, en $\mathbf x=(2,-3)$, les pré-activations valent $(-4,5)$, le masque bascule à $(0,1)$ et $\mathbf J_g=(0,\ -1)\,\mathbf W_1=(-3,\ 1)$. Comme ReLU est affine par morceaux, une différence finie le long de chaque axe reproduit exactement ces coefficients pour tout pas suffisamment petit pour laisser le masque inchangé (exercice :exref:`ex_mdl-matrix-calculus-relu-jacobian`).

<!--en:e51639d5-->
![La matrice jacobienne du réseau ReLU 2-2-1 en $\mathbf x=(1,1)$ est le produit de trois matrices. La pré-activation du second neurone vaut $-2$, de sorte que son coefficient de masque vaut $0$ et que la seconde ligne de $\mathbf W_1$ n'atteint jamais la sortie : $\mathbf J_g=\mathbf w_2^\top\operatorname{diag}(1,0)\,\mathbf W_1=(2,\ 4)$.](../img/mdl-cal-relu-net-jacobian.svg)

<!--en:20bd6e44-->
Tout perceptron multicouche est constitué de ces deux mêmes types de facteurs. Une couche dense $\mathbf x\mapsto\mathbf W\mathbf x$ a pour matrice jacobienne $\mathbf W$. Une activation élément par élément $\boldsymbol\varphi(\mathbf x)=(\varphi(x_1),\ldots,\varphi(x_n))$ ne couple pas les différentes coordonnées, si bien que sa matrice jacobienne est diagonale : $\mathbf J_{\boldsymbol\varphi}(\mathbf x)=\operatorname{diag}\bigl(\varphi'(x_1),\ldots,\varphi'(x_n)\bigr)$. Cela suppose $\varphi$ dérivable en chaque $x_i$ ; ReLU n'a pas de dérivée en $0$, point où les bibliothèques attribuent une valeur fixe par convention (:numref:`sec_mdl-tangent-fails`). Un réseau de profondeur $K$ est une composée $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$, et itérer l':eqref:`eq_mdl-jacobian-chain` transforme sa dérivée en un produit unique,

<!--en:407c25d6-->
chaque facteur étant évalué à l'entrée de sa propre couche. Pour une alternance de couches denses et d'activations, cela s'écrit $\mathbf J=\operatorname{diag}(\boldsymbol\varphi_K')\,\mathbf W_K\cdots
\operatorname{diag}(\boldsymbol\varphi_1')\,\mathbf W_1$, soit des matrices de poids entrelacées avec des matrices diagonales. Comme multiplier un vecteur par une matrice diagonale revient simplement à mettre chaque coordonnée à l'échelle, chaque facteur d'activation coûte $O(n)$ opérations au lieu de $O(n^2)$.

<!--en:d9a0f71e-->
Définissons maintenant en code ce réseau 2-2-1, que nous réutiliserons plus loin dans la section, et comparons le produit $\mathbf w_2^\top\operatorname{diag}(\mathbf m)\mathbf W_1$ au gradient renvoyé par la différentiation automatique.

<!--en:d7a68f3f-->
Les deux lignes affichent $(2,4)$, comme attendu.

<!--en:2baa70c8-->
Le produit de l':eqref:`eq_mdl-jacobian-product` indique également jusqu'où une dérivée peut croître ou s'atténuer à travers un réseau profond. Lorsque tous les facteurs sont égaux à une même matrice $\mathbf W$ (comme dans un réseau récurrent appliquant la même matrice de poids à chaque pas, en faisant abstraction des activations), le produit se simplifie en $\mathbf W^K$. Pour une matrice diagonalisable $\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, nous avons $\mathbf W^K=\mathbf V\boldsymbol\Lambda^K\mathbf V^{-1}$, de sorte que pour $K$ grand sa norme croît ou décroît comme $|\lambda_{\max}|^K$, où $\lambda_{\max}$ est la valeur propre de plus grand module : $0.9^{50}\approx0.005$, tandis que $1.1^{50}\approx117$. Ce comportement exponentiel constitue le problème de disparition et d'explosion du gradient des réseaux profonds et récurrents (:numref:`sec_numerical_stability`, :numref:`sec_bptt`). Gardez à l'esprit que $|\lambda_{\max}|^K$ ne décrit que le régime asymptotique. Lorsque les vecteurs propres formant $\mathbf V$ sont loin d'être orthogonaux, le produit peut croître pendant de nombreux pas avant de finir par décroître (:numref:`subsec_mdl-transient-growth`), et un produit de facteurs distincts est gouverné par les valeurs singulières plutôt que par les valeurs propres (:numref:`subsec_mdl-jacobian-products`).

<!--en:9b2e77ec-->
Remarquons toutefois une limite importante de l':eqref:`eq_mdl-jacobian-product` pour l'entraînement : elle fournit la dérivée par rapport à l'*entrée*. Les matrices de poids $\mathbf W_k$ y figurent comme des facteurs fixes plutôt que comme des variables, si bien qu'elle n'indique pas encore comment varie la sortie lorsqu'un poids est modifié. Calculer les gradients par rapport aux poids exige une règle supplémentaire par couche, que la :numref:`subsec_mdl-layer-vjp` établit et applique à ce même réseau.

<!--en:79443745-->
### L'ordre de multiplication

<!--en:a3fdaf4e-->
Comme la multiplication matricielle est associative, nous pouvons parenthéser le produit de l':eqref:`eq_mdl-jacobian-product` dans n'importe quel ordre et obtenir exactement la même matrice. Pourtant, les différents parenthésages présentent des coûts radicalement différents, séparés par un facteur qui croît avec la largeur du réseau. Lors de l'entraînement, nous cherchons le gradient d'une perte scalaire $\ell$ ; la chaîne débute donc à gauche par un vecteur ligne : la matrice jacobienne $1\times h$ $\mathbf u^\top=\partial\ell/\partial\mathbf h_K$ de la perte par rapport à la sortie $\mathbf h_K$ de la dernière couche. Multiplier à partir de la gauche maintient un vecteur ligne à chaque étape intermédiaire, de sorte que chaque étape reste un produit matrice-vecteur. Multiplier à partir de la droite forme au contraire de coûteux produits matrice-matrice tout au long de la chaîne jusqu'à ce que le vecteur ligne intervienne tout à la fin. L'ordre économique est celui qui ramène chaque étape à un produit matrice-vecteur.

<!--en:4106138b-->
Un rapide décompte d'opérations rend cet écart concret. Considérons $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ de dimensions $1\times h$, $h\times h$, $h\times h$ et $h\times n$, avec $h=n=1000$, en rappelant que multiplier une matrice $p\times q$ par une matrice $q\times r$ coûte $pqr$ multiplications. En partant de la gauche, nous effectuons trois produits matrice-vecteur pour un total de $h^2+h^2+hn=3\times10^6$ multiplications. En partant de la droite, former $\mathbf J_2\mathbf J_1$ puis $\mathbf J_3(\mathbf J_2\mathbf J_1)$ coûte $h^2n=10^9$ multiplications chacun, et le produit final avec $\mathbf u^\top$ ajoute $hn=10^6$, soit $2.001\times10^9$ au total. Trois millions face à deux milliards représentent un rapport d'environ $670$, soit $2h/3$ (:numref:`fig_mdl-cal-jacobian-chain-order`).

<!--en:c504c6ba-->
![Deux ordres d'évaluation pour $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ avec $h=n=1000$. Depuis la gauche, chaque résultat intermédiaire est une ligne $1\times h$ et chaque étape est un produit matrice-vecteur : $3\times10^6$ multiplications. Depuis la droite, les deux premières étapes sont des produits matrice-matrice de $10^9$ multiplications chacun. Ce sont les dimensions, et non la profondeur, qui fixent le coût.](../img/mdl-cal-jacobian-chain-order.svg)

<!--en:c4f1a8a7-->
Ces deux ordres correspondent à deux sens de parcours du réseau. Multiplier depuis la gauche rétropropage la sensibilité de la sortie à travers les couches, au prix d'un produit matrice-vecteur par couche. Multiplier depuis la droite devient l'ordre économique lorsqu'un vecteur colonne $\mathbf v$ se trouve à l'extrémité droite de la chaîne : cela propage une unique direction d'entrée vers l'avant et produit $\mathbf J\mathbf v$. Les algorithmes qui automatisent ces deux ordres sont appelés différentiation automatique en mode inverse et en mode direct (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:38e2c0b9-->
Le décompte ci-dessus supposait des couches de largeur constante. Lorsque les facteurs présentent des dimensions variables, aucun des deux ordres d'un bout à l'autre n'est nécessairement optimal. Pour une chaîne linéaire, le parenthésage le plus économique peut être déterminé par programmation dynamique (exercice :exref:`ex_mdl-matrix-calculus-chain-order`) ; pour un graphe de calcul quelconque, le problème est NP-complet :cite:`Naumann.2008`.

<!--en:0029658b-->
## Dérivées par rapport aux vecteurs et aux matrices

<!--en:3de79ba0-->
Entraîner une couche requiert le gradient d'une perte scalaire aussi bien par rapport à des vecteurs qu'à des matrices : son entrée, ses poids et son biais. Dans cette section, nous établissons tous les gradients nécessaires à l'aide d'une seule méthode, qui renvoie automatiquement chaque résultat dans la forme même de sa variable.

<!--en:43032a0d-->
### La méthode de la différentielle

<!--en:0fef6d9f-->
Notons $d\mathbf x$ une petite perturbation de la variable et $df$ la partie linéaire en $d\mathbf x$ de la variation correspondante de $f$, c'est-à-dire simplement le terme $\mathbf J\boldsymbol\delta$ de l':eqref:`eq_mdl-jacobian-linearization` dans lequel $\boldsymbol\delta$ est renommé $d\mathbf x$. D'après l':eqref:`eq_mdl-jacobian-linearization` et l':eqref:`eq_mdl-matrix-gradient`, cette partie linéaire s'écrit comme un produit scalaire avec le gradient,

<!--en:039cd052-->
tant pour des variables vectorielles ($\langle\mathbf a,\mathbf b\rangle=\mathbf a^\top\mathbf b$) que pour des variables matricielles. Nous pouvons lire l':eqref:`eq_mdl-differential-rule` de deux manières. Le gradient étant connu, elle indique comment $f$ réagit à une petite variation. La fonction $f$ étant donnée, elle fournit une recette directe pour obtenir le gradient : calculer $df$ à l'aide des règles usuelles de différentiation, réarranger l'expression sous la forme $\langle\mathbf M,\,d\mathbf x\rangle$, et lire directement $\nabla f=\mathbf M$. Cette lecture est sans ambiguïté, car une forme linéaire en $d\mathbf x$ ne peut s'écrire $\langle\mathbf M,d\mathbf x\rangle$ que pour une unique matrice $\mathbf M$ : choisir pour $d\mathbf x$ la matrice ayant un unique $1$ en position $(i,j)$ et des zéros partout ailleurs isole $M_{ij}$.

<!--en:d7cf8408-->
Quatre règles familières suffisent pour calculer $df$. Premièrement, la différentielle est linéaire. Deuxièmement, elle obéit à la règle du produit $d(\mathbf A\mathbf B)=d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$, car le développement de $(\mathbf A+d\mathbf A)(\mathbf B+d\mathbf B)$ ne diffère de $\mathbf A\mathbf B+d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ que par le terme du second ordre $d\mathbf A\,d\mathbf B$. Troisièmement, elle commute avec la transposition, $d(\mathbf A^\top)=(d\mathbf A)^\top$. Quatrièmement, une fonction scalaire appliquée coefficient par coefficient suit la règle de la chaîne scalaire sur chaque entrée, $d\varphi(\mathbf X)=\varphi'(\mathbf X)\odot d\mathbf X$, où $\odot$ désigne la multiplication élément par élément.

<!--en:4c3fabeb-->
Pour ramener $df$ à la forme $\langle\mathbf M,d\mathbf x\rangle$, un seul outil supplémentaire suffit. La *règle de déplacement* fait passer un facteur accolé à $d\mathbf x$ de l'autre côté du produit scalaire :

<!--en:61e38222-->
ce qui découle directement de l'invariance cyclique de la trace, $\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X)$ : $\operatorname{tr}(\mathbf A^\top\mathbf B\mathbf C)=\operatorname{tr}\bigl((\mathbf B^\top\mathbf A)^\top\mathbf C\bigr)
=\operatorname{tr}(\mathbf C\mathbf A^\top\mathbf B)=\operatorname{tr}\bigl((\mathbf A\mathbf C^\top)^\top\mathbf B\bigr)$. Autrement dit, un facteur situé à gauche de la variable passe de l'autre côté sous forme transposée à gauche, tandis qu'un facteur situé à droite passe de l'autre côté sous forme transposée à droite. Un facteur élément par élément traverse quant à lui le produit scalaire sans changement, $\langle\mathbf A,\mathbf B\odot\mathbf C\rangle=\langle\mathbf A\odot\mathbf B,\mathbf C\rangle$, puisque les deux membres valent $\sum_{ij}A_{ij}B_{ij}C_{ij}$.

<!--en:e93aad74-->
Les deux cas les plus simples tiennent chacun en une ligne. Pour une forme linéaire, $d(\mathbf a^\top\mathbf x)=\mathbf a^\top d\mathbf x=\langle\mathbf a,d\mathbf x\rangle$, d'où $\nabla_{\mathbf x}\,\mathbf a^\top\mathbf x=\mathbf a$. Pour une forme quadratique, la règle du produit agit sur chacune des deux occurrences de $\mathbf x$ :

<!--en:5ebf0cf9-->
À la deuxième égalité, nous avons transposé une matrice $1\times1$ : $d\mathbf x^\top\mathbf A\mathbf x$ étant un scalaire, il est égal à sa propre transposée $\mathbf x^\top\mathbf A^\top d\mathbf x$. L'identification du coefficient donne $\nabla_{\mathbf x}\,\mathbf x^\top\mathbf A\mathbf x=(\mathbf A+\mathbf A^\top)\mathbf x$, qui se simplifie en $2\mathbf A\mathbf x$ dès que $\mathbf A$ est symétrique.

<!--en:259581d6-->
Écrire explicitement les indices offre une seconde voie. Coordonnée par coordonnée, la même dérivée vaut $\partial\bigl(\sum_{ij}x_iA_{ij}x_j\bigr)/\partial x_k=\sum_jA_{kj}x_j+\sum_ix_iA_{ik}$, ce qui redonne bien la $k$-ième coordonnée de $(\mathbf A+\mathbf A^\top)\mathbf x$. Les calculs par indices sont plus longs, mais ils ne laissent aucun doute quant aux transpositions ; la :numref:`sec_backprop` y recourt pour établir la règle du produit matriciel.

<!--en:a9834374-->
Un moyen rapide de contrôler n'importe quelle identité matricielle consiste à ramener chaque matrice à la taille $1\times1$, auquel cas la formule doit se réduire à la règle scalaire habituelle. Notre gradient d'une forme quadratique réussit ce contrôle, puisque $\frac{d}{dx}(ax^2)=2ax=(a+a)x$. Cette *vérification $1\times1$* détecte de façon fiable un mauvais coefficient ou un terme oublié, mais elle reste aveugle aux transpositions et à l'ordre des facteurs, car les matrices $1\times1$ commutent et sont égales à leur propre transposée. La règle des dimensions intercepte la plupart des erreurs de transposition, mais malheureusement pas lorsque le facteur est carré : c'est précisément l'écueil signalé au début de cette section. Pour des facteurs carrés, seule une vérification numérique permet de débusquer l'erreur. Prenons $\mathbf A=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ et $\mathbf x=(1,2)$. Alors $\mathbf x^\top\mathbf A\mathbf x=x_1x_2$, dont le gradient exact $(x_2,x_1)=(2,1)$ vaut bien $(\mathbf A+\mathbf A^\top)\mathbf x$. L'intuition naïve $2\mathbf A\mathbf x=(4,0)$, suggérée par la règle scalaire $2ax$, passe la vérification $1\times1$, possède les bonnes dimensions et n'en est pas moins fausse.

<!--en:67c6a4bd-->
La méthode de la différentielle traite les variables matricielles sans le moindre effort supplémentaire. Pour la perte des moindres carrés $\ell=\|\mathbf W\mathbf x-\mathbf y\|^2$ de résidu $\mathbf r=\mathbf W\mathbf x-\mathbf y$, faire varier $\mathbf W$ donne $d\mathbf r=d\mathbf W\,\mathbf x$, et la règle de déplacement fait passer $\mathbf x$ de l'autre côté : $d\ell=2\mathbf r^\top d\mathbf r=\langle 2\mathbf r,\ d\mathbf W\,\mathbf x\rangle
=\langle2\mathbf r\mathbf x^\top,\ d\mathbf W\rangle$. Par conséquent,

<!--en:714d5ea5-->
soit un produit dyadique de rang un entre le résidu et l'entrée, automatiquement de mêmes dimensions que $\mathbf W$. Lorsque c'est $\mathbf x$ qui varie, $d\mathbf r=\mathbf W\,d\mathbf x$ et $\nabla_{\mathbf x}\ell=2\mathbf W^\top\mathbf r$. Dans les deux cas, le gradient vaut deux fois le résidu multiplié par la transposée du facteur qui multiplie la variable.

<!--en:8706aec4-->
### Règles de rétropropagation d'une couche

<!--en:fa1d68a4-->
Au sein d'un réseau, une couche $\mathbf Y=\mathbf F(\mathbf X)$ constitue une étape d'un long calcul aboutissant à une perte scalaire $\ell$. Former sa matrice jacobienne complète est hors de question : une matrice de poids $1000\times1000$ appliquée à un mini-lot de $1000$ exemples produit $10^6$ sorties à partir de $10^6$ poids, si bien que la matrice jacobienne des sorties par rapport aux poids compterait $10^{12}$ coefficients. Heureusement, la rétropropagation demande infiniment moins. Tout ce qu'une couche doit faire, c'est transformer le gradient de la perte par rapport à sa sortie en gradients par rapport à ses entrées et à ses poids. Dans la lignée de la :numref:`subsec_mdl-backpropagation`, nous notons $\bar{\mathbf Y}=\nabla_{\mathbf Y}\ell$ l'adjoint de $\mathbf Y$, désormais une matrice de mêmes dimensions que $\mathbf Y$ regroupant la dérivée totale de la perte par rapport à chaque coefficient de $\mathbf Y$.

<!--en:04dfef0b-->
**Proposition (règle de rétropropagation d'une couche).** *Soit $\mathbf Y=\mathbf F(\mathbf X)$ différentiable en $\mathbf X$ et soit $\ell$ une fonction scalaire différentiable de $\mathbf Y$. Alors l'adjoint $\bar{\mathbf X}$ de la composée $\ell(\mathbf F(\mathbf X))$ est l'unique matrice vérifiant*

<!--en:601c1b10-->
*où $d\mathbf Y$ désigne la variation au premier ordre de $\mathbf F$ engendrée par $d\mathbf X$.*

<!--en:4c2f99ea-->
**Démonstration.** D'après la règle de la chaîne de l':eqref:`eq_mdl-jacobian-chain` (en voyant les matrices comme des vecteurs aplatis), la partie linéaire de la composée est la partie linéaire de $\ell$ appliquée à la partie linéaire de $\mathbf F$ : $d\ell=\langle\bar{\mathbf Y},d\mathbf Y\rangle$. Comme $d\mathbf Y$ dépend linéairement de $d\mathbf X$, il en va de même de $d\ell$, qui s'écrit donc $\langle\mathbf M,d\mathbf X\rangle$ pour une unique matrice $\mathbf M$. D'après l':eqref:`eq_mdl-differential-rule`, $\mathbf M=\bar{\mathbf X}$. $\blacksquare$

<!--en:cafb61c0-->
En pratique, appliquer cette proposition revient simplement à appliquer la règle de déplacement. Pour une couche vectorielle vérifiant $d\mathbf y=\mathbf J\,d\mathbf x$, elle donne $\langle\bar{\mathbf y},\mathbf J\,d\mathbf x\rangle=\langle\mathbf J^\top\bar{\mathbf y},d\mathbf x\rangle$, d'où $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$ : la règle de rétropropagation d'une couche n'est autre que la transposée de sa linéarisation. La transposée d'une application linéaire est également appelée son adjointe, d'où le nom d'adjoint. Réécrite sous la forme $\bar{\mathbf x}^\top=\bar{\mathbf y}^\top\mathbf J$, ce n'est qu'une étape de l'évaluation de gauche à droite dans l':eqref:`eq_mdl-jacobian-product`. Le produit d'un vecteur ligne par une matrice jacobienne est appelé *produit vecteur-jacobienne* (vector-Jacobian product). La proposition nous permet de le calculer pour des variables matricielles sans jamais former la matrice jacobienne.

<!--en:0eaf380a-->
La dérivée de loin la plus fréquente en apprentissage profond est celle d'un produit matriciel. Selon que nous traitons un mini-lot ou un vecteur isolé, les poids se placent à droite ou à gauche des données ; établissons donc simultanément les deux conventions. Un mini-lot $\mathbf X\in\mathbb R^{n\times d}$ comportant un exemple par ligne (la convention suivie dans tout le corps de l'ouvrage) multiplie la matrice de poids $\mathbf W\in\mathbb R^{d\times q}$ pour donner $\mathbf Y=\mathbf X\mathbf W$. La règle du produit donne $d\mathbf Y=d\mathbf X\,\mathbf W+\mathbf X\,d\mathbf W$, et la règle de déplacement sépare le produit scalaire en un terme par variable : $\langle\bar{\mathbf Y},d\mathbf X\,\mathbf W\rangle+\langle\bar{\mathbf Y},\mathbf X\,d\mathbf W\rangle
=\langle\bar{\mathbf Y}\mathbf W^\top,d\mathbf X\rangle+\langle\mathbf X^\top\bar{\mathbf Y},d\mathbf W\rangle$. L'identification des deux coefficients fournit

<!--en:7b52796b-->
Pour un exemple unique écrit sous forme de vecteur colonne, $\mathbf y=\mathbf W\mathbf x$, exactement le même calcul donne

<!--en:77b78cc0-->
ce qui retrouve la structure de l':eqref:`eq_mdl-lstsq-grad` : le gradient par rapport aux poids est le produit dyadique de l'adjoint de sortie par l'entrée. Les deux conventions sont simplement transposées l'une de l'autre. Si $\mathbf x_i^\top$ et $\bar{\mathbf y}_i^\top$ désignent les lignes de $\mathbf X$ et de $\bar{\mathbf Y}$, la formule par mini-lot $\mathbf X^\top\bar{\mathbf Y}=\sum_i\mathbf x_i\bar{\mathbf y}_i^\top$ additionne un tel produit dyadique par exemple.

<!--en:7309c379-->
La passe arrière d'une couche linéaire consiste donc en deux produits matriciels, chacun de même taille que le produit de la passe avant : la passe avant coûte $ndq$ multiplications et la passe arrière en coûte $2ndq$. Le contrôle des dimensions confirme les deux transpositions : $\bar{\mathbf Y}\mathbf W^\top$ est de taille $n\times d$ comme $\mathbf X$, et $\mathbf X^\top\bar{\mathbf Y}$ est de taille $d\times q$ comme $\mathbf W$. Les règles de rétropropagation d'opérations matricielles plus élaborées (inverses, déterminants et factorisations) s'obtiennent par exactement la même méthode :cite:`Giles.2008b`.

<!--en:b65c8f43-->
Deux couches supplémentaires suffisent à compléter un perceptron multicouche. Une activation élément par élément $\mathbf Y=\boldsymbol\varphi(\mathbf X)$ vérifie $d\mathbf Y=\varphi'(\mathbf X)\odot d\mathbf X$, de sorte que déplacer $\varphi'(\mathbf X)$ à travers le produit scalaire donne $\bar{\mathbf X}=\varphi'(\mathbf X)\odot\bar{\mathbf Y}$, c'est-à-dire la matrice jacobienne diagonale rencontrée plus haut, appliquée directement comme un masque. Une addition de biais $\mathbf y=\mathbf z+\mathbf b$ vérifie $d\mathbf y=d\mathbf b$, d'où $\bar{\mathbf b}=\bar{\mathbf y}$. Pour un mini-lot, le biais est diffusé sur toutes les lignes via $\mathbf Z=\mathbf X\mathbf W+\mathbf 1\mathbf b^\top$, qui n'est qu'un autre produit matriciel et donne $\bar{\mathbf b}=\bar{\mathbf Z}^\top\mathbf 1$, sommant l'adjoint sur l'ensemble des exemples. Ces trois règles locales constituent les briques élémentaires à partir desquelles la :numref:`sec_backprop` assemble la passe arrière complète d'un perceptron multicouche.

<!--en:416a7444-->
Elles nous permettent également de retrouver la matrice du gradient des poids évoquée en ouverture. En parcourant à rebours le réseau de la :numref:`fig_mdl-cal-relu-net-jacobian` à partir de $\bar g=1$, couche après couche, en $\mathbf x=(1,1)$ :

<!--en:039dbbd0-->
1. La sortie $g=\mathbf w_2^\top\mathbf h$ donne $\bar{\mathbf h}=\mathbf w_2=(2,-1)$ et $\bar{\mathbf w}_2=\mathbf h=(3,0)$.

<!--en:f0ee916a-->
2. L'activation ReLU donne $\bar{\mathbf a}=\mathbf m\odot\bar{\mathbf h}=(2,0)$, et le biais donne $\bar{\mathbf b}=\bar{\mathbf a}=(2,0)$.

<!--en:032d0326-->
3. La transformation affine $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$ donne $\bar{\mathbf W}_1=\bar{\mathbf a}\,\mathbf x^\top=\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ et $\bar{\mathbf x}=\mathbf W_1^\top\bar{\mathbf a}=(2,4)$.

<!--en:f6f4346c-->
Remarquez que $\bar{\mathbf x}$ est la transposée de la ligne jacobienne $(2,4)$ trouvée précédemment, et que $\bar{\mathbf W}_1$ est bien la matrice obtenue en ouverture en perturbant les poids. Dériver `g` par rapport à $\mathbf W_1$, $\mathbf b$ et $\mathbf w_2$ en code confirme ces trois tableaux.

<!--en:c07086a7-->
Il vaut la peine d'observer où tombent les zéros. Le neurone caché inactif laisse trois zéros dans son sillage : une ligne nulle dans $\bar{\mathbf W}_1$, un zéro dans $\bar{\mathbf b}$ et un zéro dans $\bar{\mathbf w}_2$ (parce que sa sortie $h_2=0$ est précisément ce que multiplie $w_{2,2}$). Un pas d'entraînement sur cette entrée laisse intacts les quatre paramètres associés à ce neurone.

<!--en:ab481cff-->
Il nous reste à présenter le test numérique capable de déceler une transposition mal placée sur un facteur carré. Un test qui ne peut pas échouer ne prouve rien ; nous le concevons donc pour révéler la faute : chaque facteur ci-dessous est une matrice carrée aléatoire (et par conséquent non symétrique), et nous affichons chaque règle exacte à côté d'une formule erronée plausible ayant les mêmes dimensions. Nous testons à la fois la forme quadratique et le produit matriciel. Pour le produit, nous dérivons le scalaire $\langle\bar{\mathbf Y},\mathbf X\mathbf W\rangle$ pour une matrice aléatoire $\bar{\mathbf Y}$ ; d'après notre proposition sur la règle de rétropropagation, ses gradients par rapport à $\mathbf X$ et à $\mathbf W$ sont précisément $\bar{\mathbf X}$ et $\bar{\mathbf W}$.

<!--en:74ac018c-->
Les formules établies affichent `True` et les formules erronées affichent `False`. Ici, la conception même du test importe encore davantage que son résultat. Avec des facteurs rectangulaires, disons $\mathbf X$ de taille $3\times4$ et $\mathbf W$ de taille $4\times2$, les deux conjectures erronées pour le produit ne s'exécuteraient même pas : une transposition mal placée déclencherait une erreur de dimensions avant la moindre comparaison numérique, la règle des dimensions faisant alors son office. De même, avec une matrice $\mathbf A$ symétrique, la formule erronée $2\mathbf A\mathbf x$ aurait coïncidé avec le vrai gradient et serait passée entre les mailles du test. Le cas piégeux est celui d'un facteur carré non symétrique : c'est donc lui qu'une vérification numérique doit tirer au sort.

<!--en:d0ceddc4-->
La règle du produit matriciel traite tout aussi aisément les pertes dans lesquelles les deux facteurs d'un produit sont inconnus, comme la perte de factorisation matricielle $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ de l'exercice :exref:`ex_mdl-matrix-calculus-matmul-rules`. Dans tous les cas, la règle de rétropropagation multiplie l'adjoint entrant par les transposées des facteurs qui multipliaient la variable lors de la passe avant. Remarquez également quelles valeurs de la passe avant exige chaque règle : $\mathbf X$ et $\mathbf W$ pour le produit matriciel, $\varphi'(\mathbf X)$ pour l'activation, et rien du tout pour le biais. Une passe arrière doit conserver en mémoire ces valeurs intermédiaires issues de la passe avant, un coût mémoire que la :numref:`sec_mdl-matrix-calculus-autodiff` mesure directement.

<!--en:5acc5c1a-->
### Softmax et entropie croisée

<!--en:d092ce06-->
La dérivée qu'un classifieur évalue le plus souvent est celle du softmax composé avec la perte d'entropie croisée. Le softmax convertit un vecteur de scores $\mathbf z$, les *logits*, en un vecteur de probabilités : en posant $S=\sum_k e^{z_k}$, nous avons $p_i=e^{z_i}/S$. La même règle de dérivation d'un quotient qui avait fourni la hessienne de log-somme-exp à la :numref:`sec_mdl-multivariable_calculus` pour deux logits donne la matrice jacobienne du softmax pour un nombre quelconque de classes. En notant $\delta_{ij}=1$ si $i=j$ et $0$ sinon,

<!--en:3d2707f7-->
En clair, augmenter le logit $i$ fait croître $p_i$ au taux $p_i(1-p_i)$ et diminuer chacune des autres probabilités $p_j$ au taux $p_ip_j$. À titre de vérification rapide, $\mathbf J\mathbf 1=\mathbf p-\mathbf p(\mathbf p^\top\mathbf 1)=\mathbf 0$ puisque la somme des probabilités vaut un. Il devait en être ainsi, car ajouter une même constante à tous les logits laisse $\mathbf p$ inchangé ; par conséquent, la matrice jacobienne du softmax est toujours singulière.

<!--en:9bcc8f9a-->
Remarquons que $\mathbf J_{\operatorname{softmax}}$ est également symétrique, propriété qu'une matrice jacobienne quelconque n'a aucune raison de posséder. Cela tient au fait qu'il s'agit en réalité d'une hessienne : le softmax est le gradient de la fonction log-somme-exp $\operatorname{LSE}(\mathbf z)=\log\sum_k e^{z_k}$, exemple fil rouge de ce chapitre, puisque $\partial\operatorname{LSE}/\partial z_i=e^{z_i}/S=p_i$, et la matrice jacobienne d'un gradient est sa hessienne. Ce que l':eqref:`eq_mdl-softmax-jacobian` apporte de plus que la formule à deux logits, c'est une interprétation statistique limpide de cette matrice. C'est la matrice de covariance d'un vecteur one-hot tiré selon les probabilités $\mathbf p$, de sorte que pour tout $\mathbf z$ et tout vecteur $\mathbf v$, la forme quadratique $\mathbf v^\top\mathbf J\mathbf v=\sum_ip_iv_i^2-\bigl(\sum_ip_iv_i\bigr)^2$ est la variance des coordonnées de $\mathbf v$ sous la loi $\mathbf p$. Comme une variance n'est jamais négative, cette hessienne est partout semi-définie positive, ce qui démontre que la fonction log-somme-exp est convexe. Un vecteur constant $\mathbf v$ ayant une variance nulle, nous retrouvons une nouvelle fois le vecteur du noyau $\mathbf 1$.

<!--en:a37d3975-->
Composons maintenant le softmax avec la perte d'entropie croisée $\ell=-\sum_i y_i\log p_i$ associée à une distribution cible $\mathbf y$. La règle de la chaîne multiplie la ligne $\partial\ell/\partial\mathbf p=(-y_i/p_i)_i$ par l':eqref:`eq_mdl-softmax-jacobian`, et le calcul algébrique se simplifie de façon spectaculaire :

<!--en:d8179c49-->
Le gradient par rapport aux logits vaut tout simplement la probabilité prédite moins la cible, soit la formule écrite $\hat{\mathbf y}-\mathbf y$ à la :numref:`subsec_softmax_and_derivatives`. Comme la dernière étape n'a utilisé que l'identité $\sum_iy_i=1$, ce résultat vaut pour n'importe quel vecteur de probabilités $\mathbf y$, et pas uniquement pour des étiquettes one-hot : le lissage des étiquettes et les cibles de distillation obéissent donc exactement à la même formule. Pour une cible dont la somme des coordonnées ne vaut pas un, le gradient s'écrit en revanche $(\sum_iy_i)\,\mathbf p-\mathbf y$. En $\mathbf z=(1,-0.5,2)$, par exemple, nous avons $\mathbf p=(0.254,\ 0.057,\ 0.690)$ ; lorsque la deuxième classe est la cible, le gradient vaut $(0.254,\ -0.943,\ 0.690)$.

<!--en:14f97036-->
En pratique, les bibliothèques fusionnent le softmax et l'entropie croisée au sein d'une unique opération élémentaire pour garantir la stabilité numérique (:numref:`subsec_softmax-implementation-revisited`, :numref:`subsec_mdl-stable-softmax`). Ci-dessous, nous calculons la matrice jacobienne du softmax en $\mathbf z$ par différentiation automatique et affichons ses valeurs propres, dont notre argument de variance prédit qu'elles doivent être positives ou nulles avec une valeur propre nulle. Nous dérivons ensuite la perte fusionnée aussi bien pour la cible one-hot ci-dessus que pour la cible à deux entrées actives $\mathbf y=(1,1,0)$, dont la somme des coordonnées ne vaut pas un.

<!--en:45ba0539-->
Les valeurs propres valent $0$, $0.079$ et $0.378$ : une valeur nulle, associée à la direction $\mathbf 1$, et deux valeurs strictement positives. Pour la cible one-hot, le gradient de la perte fusionnée vaut $\mathbf p-\mathbf y=(0.2537,-0.9434,0.6897)$, conformément à notre calcul à la main. Pour la cible à deux entrées actives, en revanche, il renvoie $(-0.4926,-0.8868,1.3793)$, qui correspond à $2\mathbf p-\mathbf y$ plutôt qu'au vecteur $\mathbf p-\mathbf y$ affiché à côté. La règle « prédiction moins cible » est une propriété des cibles de somme égale à un, et non de la perte seule.

<!--en:2673f521-->
Ici, nous avons multiplié $\mathbf J_K\cdots\mathbf J_1$ à la main pour une simple chaîne de trois couches. En pratique, un programme doit gérer des graphes de calcul arbitraires qui se ramifient et convergent, conserver les valeurs de la passe avant requises par chaque règle arrière et calculer tous les gradients pour un coût qui demeure un petit multiple constant d'une évaluation du réseau, quel que soit le nombre de ses paramètres. Ce programme est la différentiation automatique, objet de la :numref:`sec_mdl-matrix-calculus-autodiff`.

<!--en:30ac03ff-->
## Résumé

<!--en:e9db935f-->
La matrice jacobienne d'une application $\mathbf f:\mathbb R^n\to\mathbb R^m$ est la matrice $m\times n$ de sa meilleure approximation linéaire, de coefficients $[\mathbf J_{\mathbf f}]_{ij}=\partial f_i/\partial x_j$ ; tant le gradient (une seule ligne, réécrite en colonne) que la hessienne (la matrice jacobienne du gradient) en sont des cas particuliers. La dérivée d'un réseau par rapport à son entrée est le produit des matrices jacobiennes de ses couches, $\mathbf J_K\cdots\mathbf J_1$, et l'ordre de multiplication en fixe le coût : trois millions contre deux milliards de multiplications pour trois couches de largeur $1000$. La règle de la différentielle $df=\langle\nabla f,d\mathbf x\rangle$ établit automatiquement tous les gradients dont une couche a besoin dans la forme même de leur variable, notamment les règles de rétropropagation du produit matriciel $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ et $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$, ainsi que la simplification du softmax associé à l'entropie croisée en $\mathbf p-\mathbf y$. Si la règle des dimensions et la vérification $1\times1$ interceptent la plupart des étourderies lors d'un calcul à la main, une transposition mal placée sur un facteur carré échappe aux deux et exige un test numérique sur une matrice non symétrique.

<!--en:2294243a-->
## Exercices

<!--en:ccf39f10-->
1. **Matrice jacobienne d'un réseau ReLU.** Soit $\mathbf g(\mathbf x)=\mathbf W_2\,\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ avec $\mathbf W_1\in\mathbb R^{h\times n}$, $\mathbf b\in\mathbb R^h$, $\mathbf W_2\in\mathbb R^{m\times h}$ et l'activation ReLU élément par élément $\boldsymbol\varphi$. Supposez qu'aucune coordonnée de la pré-activation $\mathbf W_1\mathbf x+\mathbf b$ ne soit nulle. D'après l':eqref:`eq_mdl-jacobian-chain`, $\mathbf J_{\mathbf g}(\mathbf x)=\mathbf W_2\mathbf M(\mathbf x)\mathbf W_1$, où la matrice diagonale $\mathbf M(\mathbf x)$ porte le coefficient $1$ pour chaque neurone caché actif et $0$ pour chaque neurone inactif.
    1. Montrez que $\mathbf g(\mathbf x+\boldsymbol\delta)=\mathbf g(\mathbf x)+\mathbf J_{\mathbf g}(\mathbf x)\,\boldsymbol\delta$ est exacte pour tout $\boldsymbol\delta$ suffisamment petit, de sorte que le reste dans l':eqref:`eq_mdl-jacobian-linearization` est identiquement nul. Pour le réseau 2-2-1 étudié dans cette section en $\mathbf x=(1,1)$, déterminez le plus grand $r$ tel que cette égalité soit vérifiée pour tout $\boldsymbol\delta$ satisfaisant $\|\boldsymbol\delta\|_\infty<r$. Pour $n=m=2$, en quoi l'image d'un petit cercle par $\mathbf g$ diffère-t-elle de celle représentée à la :numref:`fig_mdl-cal-jacobian-ellipse` ?
    1. Supposez que $k$ neurones cachés soient actifs en $\mathbf x$. Montrez que $\operatorname{rank}\mathbf J_{\mathbf g}(\mathbf x)\le k$. Pour $n=m=2$ et $k=1$, quelle est l'image d'un petit cercle centré en $\mathbf x$ ?
    1. Décrivez l'ensemble des entrées pour lesquelles au moins une pré-activation s'annule. Qu'advient-il de $\mathbf J_{\mathbf g}$ lorsque $\mathbf x$ traverse cet ensemble ?
   :exlabel:`ex_mdl-matrix-calculus-relu-jacobian`

<!--en:2d87440b-->
1. [code] **Ordre d'évaluation optimal d'une chaîne.** ● D'après l':eqref:`eq_mdl-jacobian-product`, la matrice jacobienne d'une chaîne de $K$ applications est $\mathbf J_K\cdots\mathbf J_1$ avec $\mathbf J_k\in\mathbb R^{d_k\times d_{k-1}}$. Multiplier une matrice $p\times q$ par une matrice $q\times r$ coûte $pqr$ multiplications.
    1. Exprimez en fonction de $d_0,\ldots,d_K$ le coût de l'ordre direct, qui multiplie à partir de la droite, et celui de l'ordre inverse, qui multiplie à partir de la gauche. Évaluez ces deux coûts pour $(d_0,\ldots,d_4)=(1000,10,1000,10,1000)$, une application dont les couches alternent entre grande et petite largeur, et comparez-les au décompte de cette section pour $(1\times h)(h\times h)(h\times h)(h\times n)$.
    1. Écrivez un algorithme de programmation dynamique sur les sous-chaînes $\mathbf J_j\cdots\mathbf J_i$ qui détermine le parenthésage le plus économique, puis exécutez-le sur les dimensions de (a). Quel ordre choisit-il, et quel gain procure-t-il par rapport au meilleur des deux ordres de (a) ?
    1. Pour une sortie scalaire, $d_K=1$, comparez l'optimum à l'ordre inverse sur quelques milliers de vecteurs de dimensions aléatoires, avec $K$ compris entre $2$ et $6$ et chacun des entiers $d_0,\ldots,d_{K-1}$ tiré uniformément dans $\{1,\ldots,10\}$. Caractérisez les vecteurs de dimensions pour lesquels un autre parenthésage s'avère plus économique.
   :exlabel:`ex_mdl-matrix-calculus-chain-order`

<!--en:9ab95190-->
3. [code] **Règles de rétropropagation d'un produit matriciel.**
    1. Pour $\mathbf Y=\mathbf X\mathbf W$, établissez l':eqref:`eq_mdl-matmul-vjp` par la méthode de la différentielle, puis retrouvez-la à l'aide des indices afin de confirmer les transpositions.
    1. Vérifiez ces deux règles à l'aide du produit vecteur-jacobienne `backward(head_grad)` sur $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ et un adjoint aléatoire $\bar{\mathbf Y}$. Comptez le nombre de multiplications du produit avant et des deux produits arrière.
    1. Pour la perte de factorisation $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ avec $\mathbf R=\mathbf X-\mathbf U\mathbf V$, vérifiez numériquement $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ et $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Écrivez ensuite l'étape des moindres carrés alternés qui annule l'un des gradients en maintenant l'autre facteur fixe, et montrez que chaque étape se ramène à une résolution de système linéaire.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:099dd688-->
3. [code] **Règles de rétropropagation d'un produit matriciel.**
    1. Pour $\mathbf Y=\mathbf X\mathbf W$, établissez l':eqref:`eq_mdl-matmul-vjp` par la méthode de la différentielle, puis retrouvez-la à l'aide des indices afin de confirmer les transpositions.
    1. Vérifiez ces deux règles à l'aide du produit vecteur-jacobienne `torch.func.vjp` sur $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ et un adjoint aléatoire $\bar{\mathbf Y}$. Comptez le nombre de multiplications du produit avant et des deux produits arrière.
    1. Pour la perte de factorisation $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ avec $\mathbf R=\mathbf X-\mathbf U\mathbf V$, vérifiez numériquement $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ et $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Écrivez ensuite l'étape des moindres carrés alternés qui annule l'un des gradients en maintenant l'autre facteur fixe, et montrez que chaque étape se ramène à une résolution de système linéaire.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c364a51f-->
3. [code] **Règles de rétropropagation d'un produit matriciel.**
    1. Pour $\mathbf Y=\mathbf X\mathbf W$, établissez l':eqref:`eq_mdl-matmul-vjp` par la méthode de la différentielle, puis retrouvez-la à l'aide des indices afin de confirmer les transpositions.
    1. Vérifiez ces deux règles à l'aide du produit vecteur-jacobienne `tape.gradient(..., output_gradients=...)` sur $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ et un adjoint aléatoire $\bar{\mathbf Y}$. Comptez le nombre de multiplications du produit avant et des deux produits arrière.
    1. Pour la perte de factorisation $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ avec $\mathbf R=\mathbf X-\mathbf U\mathbf V$, vérifiez numériquement $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ et $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Écrivez ensuite l'étape des moindres carrés alternés qui annule l'un des gradients en maintenant l'autre facteur fixe, et montrez que chaque étape se ramène à une résolution de système linéaire.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c0ec462d-->
3. [code] **Règles de rétropropagation d'un produit matriciel.**
    1. Pour $\mathbf Y=\mathbf X\mathbf W$, établissez l':eqref:`eq_mdl-matmul-vjp` par la méthode de la différentielle, puis retrouvez-la à l'aide des indices afin de confirmer les transpositions.
    1. Vérifiez ces deux règles à l'aide du produit vecteur-jacobienne `jax.vjp` sur $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ et un adjoint aléatoire $\bar{\mathbf Y}$. Comptez le nombre de multiplications du produit avant et des deux produits arrière.
    1. Pour la perte de factorisation $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ avec $\mathbf R=\mathbf X-\mathbf U\mathbf V$, vérifiez numériquement $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ et $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Écrivez ensuite l'étape des moindres carrés alternés qui annule l'un des gradients en maintenant l'autre facteur fixe, et montrez que chaque étape se ramène à une résolution de système linéaire.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:871cc9b3-->
4. **Produit vecteur-jacobienne du softmax.** Une passe arrière ne forme jamais la matrice jacobienne du softmax de l':eqref:`eq_mdl-softmax-jacobian`. Elle transforme directement l'adjoint $\mathbf u=\bar{\mathbf p}$ des probabilités en l'adjoint $\bar{\mathbf z}=\mathbf J_{\operatorname{softmax}}^\top\mathbf u$ des logits.
    1. Montrez que $\mathbf J_{\operatorname{softmax}}^\top\mathbf u=\mathbf p\odot\bigl(\mathbf u-(\mathbf p^\top\mathbf u)\,\mathbf 1\bigr)$, où $\odot$ désigne le produit élément par élément. Pour $n$ classes, comptez le nombre d'opérations de cette formule et comparez-le à celui requis pour former $\mathbf J_{\operatorname{softmax}}$ puis la multiplier par $\mathbf u$.
    1. L'auto-attention applique le softmax à chaque ligne d'une matrice de scores $\mathbf S$ de taille $n\times n$ pour produire la matrice de poids $\mathbf P$. Combien de coefficients comporte la matrice jacobienne de $\mathbf P$ par rapport à $\mathbf S$, et combien d'entre eux peuvent être non nuls ? Pour $n=4096$ jetons en float32, comparez la mémoire occupée par la matrice jacobienne complète, par ses seuls coefficients non nuls, et par l'adjoint de $\mathbf S$ que renvoie la formule de (a) appliquée ligne par ligne.

<!--en:cefb1804-->
1. [code] **La matrice jacobienne de LayerNorm.** La normalisation par couche :cite:`Ba.Kiros.Hinton.2016` associe à $\mathbf x\in\mathbb R^n$ le vecteur $\hat{\mathbf x}=(\mathbf x-\mu\mathbf 1)/\sigma$, où $\mu=\frac1n\sum_ix_i$ et $\sigma^2=\frac1n\sum_i(x_i-\mu)^2>0$ (sans paramètre d'échelle appris ni constante $\epsilon$).
    1. Montrez par la méthode de la différentielle que $\mathbf J=\frac1\sigma\bigl(\mathbf I-\frac1n\mathbf 1\mathbf 1^\top-\frac1n\hat{\mathbf x}\hat{\mathbf x}^\top\bigr)$. *Indication :* $d\mu=\frac1n\mathbf 1^\top d\mathbf x$ et $d\sigma=\frac1n\hat{\mathbf x}^\top d\mathbf x$.
    1. Montrez que $\mathbf 1$ et $\hat{\mathbf x}$ sont orthogonaux et que $\|\hat{\mathbf x}\|^2=n$. Déduisez-en que $\sigma\mathbf J$ est la projection orthogonale sur le supplémentaire orthogonal de $\operatorname{span}\{\mathbf 1,\hat{\mathbf x}\}$ et que $\operatorname{rank}\mathbf J=n-2$ pour $n\ge2$. Quelles sont les deux transformations de l'entrée auxquelles LayerNorm est insensible, et pourquoi ?
    1. Vérifiez la formule de (a) ainsi que les deux vecteurs du noyau par rapport à la matrice jacobienne calculée par différentiation automatique pour un vecteur aléatoire $\mathbf x\in\mathbb R^5$, puis affichez les valeurs propres de $\mathbf J$.

<!--en:d89dd310-->
1. **Gradient du log-déterminant.** ● Un flot normalisant :cite:`rezende2015variational` fait passer un vecteur aléatoire $\mathbf X$ à travers des couches inversibles. Pour une couche $\mathbf Y=\mathbf g(\mathbf X)$, la log-densité de $\mathbf Y$ en $\mathbf g(\mathbf x)$ vaut $\log p_{\mathbf X}(\mathbf x)-\log|\det\mathbf J_{\mathbf g}(\mathbf x)|$, d'après la formule de changement de variables pour les densités. Pour une couche linéaire $\mathbf x\mapsto\mathbf A\mathbf x$, le terme correctif vaut $-\log|\det\mathbf A|$, si bien que l'entraînement par maximum de vraisemblance dérive $\log|\det\mathbf A|$ par rapport à $\mathbf A$.
    1. Développez $\det(\mathbf I+t\mathbf M)$ au premier ordre en $t$ et utilisez $\det(\mathbf A+d\mathbf A)=\det\mathbf A\,\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$ pour établir la formule de Jacobi $d\det\mathbf A=\det\mathbf A\,\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$ lorsque $\mathbf A$ est inversible. Déduisez-en à l'aide de l':eqref:`eq_mdl-differential-rule` que $\nabla_{\mathbf A}\log|\det\mathbf A|=\mathbf A^{-\top}$. Pourquoi le signe de $\det\mathbf A$ n'a-t-il aucune incidence ?
    1. Vérifiez cette identité sur une matrice aléatoire inversible $3\times3$ par différences finies centrées appliquées à `np.linalg.slogdet`.
    1. Comment se comporte la norme du gradient lorsque $\mathbf A$ s'approche d'une matrice singulière ? Qu'est-ce que cela implique pour une couche de flot dont la matrice de poids est presque singulière ?

<!--en:7e8e86cf-->
1. **Gradient de la norme spectrale.** ● La normalisation spectrale :cite:`Miyato.Kataoka.Koyama.ea.2018` divise chaque matrice de poids $\mathbf W$ d'un réseau par sa plus grande valeur singulière $\sigma_1(\mathbf W)$, de sorte que l'entraînement dérive $\sigma_1$.
    1. Soit $\mathbf S$ une matrice symétrique réelle admettant une valeur propre simple $\lambda$ associée à un vecteur propre unitaire $\mathbf q$, et perturbons-la en $\mathbf S+t\mathbf E$ avec $\mathbf E$ symétrique. Admettons que $\lambda(t)$ et $\mathbf q(t)$, définis par $(\mathbf S+t\mathbf E)\mathbf q=\lambda\mathbf q$ et $\mathbf q^\top\mathbf q=1$, sont dérivables au voisinage de $t=0$ (le théorème des fonctions implicites l'assure car $\lambda$ est simple). Dérivez ces deux équations en $t=0$ pour établir le théorème de Hellmann-Feynman $\lambda'(0)=\mathbf q^\top\mathbf E\,\mathbf q$, et donnez $\nabla_{\mathbf S}\lambda$ relativement au produit scalaire $\operatorname{tr}(\mathbf A^\top\mathbf B)$.
    1. Appliquez (a) à $\sigma_1(\mathbf W)^2=\lambda_{\max}(\mathbf W^\top\mathbf W)$ pour montrer que $\nabla_{\mathbf W}\sigma_1=\mathbf u_1\mathbf v_1^\top$ lorsque $\sigma_1>0$ est simple, où $\mathbf u_1$ et $\mathbf v_1$ désignent les premiers vecteurs singuliers à gauche et à droite. Pourquoi la condition $\sigma_1>0$ est-elle nécessaire ? Examinez le cas $\mathbf W=\mathbf w\in\mathbb R^{n\times1}$ au voisinage de $\mathbf w=\mathbf 0$. Vérifiez la formule par différences finies centrées sur une matrice aléatoire $5\times3$ en NumPy.
    1. Calculez $\sigma_1(\mathbf I+t\operatorname{diag}(1,-1))$ pour $t$ petit des deux signes. La fonction $\sigma_1$ est-elle différentiable en la matrice identité $2\times2$, et quelle hypothèse de (a) y est mise en défaut ?

    *Adapté de Alan Edelman et Steven G. Johnson, [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf), MIT 18.S096, IAP 2023, Problem 3.*

<!--en:37006531-->
[Discussions](https://d2l.discourse.group/t/36857)

<!--en:e1f80a3e-->
Calcul matriciel<br>**matrice jacobienne · règle de la chaîne et ordre de multiplication · méthode de la différentielle · règles arrière des couches (VJP) · softmax et entropie croisée**

<!--en:d0f87d05-->
::: {.slide title="Des nœuds scalaires aux couches vectorielles et matricielles"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:96efe379-->
- **Réseau ReLU 2-2-1 en $\mathbf{x} = (1, 1)^\top$ :** $g(\mathbf{x}) = \mathbf{w}_2^\top\boldsymbol{\varphi}(\mathbf{W}_1\mathbf{x} + \mathbf{b})$ donne $\mathbf{a} = (3, -2)^\top$, $\mathbf{h} = (3, 0)^\top$ et $g = 6$.

<!--en:64181478-->
- **Trois formes distinctes de dérivées :** matrice jacobienne d'entrée $\partial g/\partial\mathbf{x} \in \mathbb{R}^{1 \times 2}$, gradient des poids $\nabla_{\mathbf{W}_1}g \in \mathbb{R}^{2 \times 2}$ et matrice jacobienne de la couche cachée $\partial\mathbf{h}/\partial\mathbf{x} \in \mathbb{R}^{2 \times 2}$.

<!--en:48cd7aad-->
- **Risque d'oubli de transposition :** oublier une transposition sur une matrice de poids carrée ne lève aucune erreur de dimension ; la méthode de la différentielle élimine ce piège.

<!--en:13c16d9b-->
::: {.slide title="La matrice jacobienne : meilleure application linéaire locale"}

<!--en:d4577a42-->
[Définition et coefficients]{.kicker}

<!--en:ad547e4e-->
- **Linéarisation vectorielle au premier ordre :** $\mathbf{f}(\mathbf{x} + \boldsymbol{\delta}) = \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$, où $[\mathbf{J}_{\mathbf{f}}(\mathbf{x})]_{ij} = \frac{\partial f_i}{\partial x_j}(\mathbf{x}) \in \mathbb{R}^{m \times n}$.

<!--en:132eb3c0-->
- **Lecture par lignes et par colonnes :** la ligne $i$ vaut $\nabla f_i(\mathbf{x})^\top$ ; la colonne $j$ vaut $\partial\mathbf{f}/\partial x_j$.

<!--en:d8265172-->
- **Application courbe $(x+\sin y, y+x^2/2)^\top$ en $(0.5, 0.5)^\top$ :** $\mathbf{J}_{\mathbf{f}} = \left(\begin{smallmatrix}1 & \cos 0.5 \\ 0.5 & 1\end{smallmatrix}\right)$.

<!--en:4642dbb5-->
::: {.slide title="Géométrie de la matrice jacobienne : des cercles aux ellipses"}

<!--en:7dff711d-->
[Distorsion par valeurs singulières]{.kicker}

<!--en:1b9d1321-->
- **Distorsion affine locale :** près de $\mathbf{x}_0 = (0.5, 0.5)^\top$, $\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta})$ agit comme la transformation affine $\mathbf{f}(\mathbf{x}_0) + \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}$.

<!--en:d5894f06-->
- **Les valeurs singulières fixent les demi-axes :** toute matrice envoie un cercle de rayon $r$ sur une ellipse de demi-axes $r\sigma_1$ et $r\sigma_2$, où $\sigma_1 \approx 1.706$ et $\sigma_2 \approx 0.329$ sont les valeurs singulières de $\mathbf{J}(\mathbf{x}_0)$.

<!--en:fb9bbdf0-->
- **Convergence quadratique de l'écart :** au rayon $r = 0.35$, l'image exacte (bleue) s'écarte de l'ellipse jacobienne (orange en pointillés) d'au plus $0.061$ ; réduire le rayon de moitié à $r = 0.175$ divise cet écart par quatre, à $0.015$.

<!--en:03a44dab-->
::: {.slide title="Vérifier la décroissance quadratique du reste de la matrice jacobienne"}

<!--en:7484a6ca-->
[Vérification empirique]{.kicker}

<!--en:3f8fcdd9-->
Réduire le pas $\boldsymbol{\delta}$ d'un facteur dix à chaque étape confirme que l'erreur relative d'approximation linéaire $\|\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta}) - \mathbf{f}(\mathbf{x}_0) - \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}\| / \|\boldsymbol{\delta}\|$ tend linéairement vers zéro avec $\|\boldsymbol{\delta}\|$ :

<!--en:5c404f30-->
**Condition suffisante d'existence de la matrice jacobienne :** tout comme en §{sec_mdl-multivariable_calculus}, l'existence des seules dérivées partielles ne suffit pas ($2xy/(x^2+y^2)$ en $\mathbf{0}$ n'en admet pas) ; si toutes les dérivées partielles $\partial f_i / \partial x_j$ sont **continues** au voisinage de $\mathbf{x}$, $\mathbf{f}$ est différentiable en $\mathbf{x}$ et les applications lisses ($C^2$) présentent une erreur en $O(\|\boldsymbol{\delta}\|^2)$.

<!--en:7ef510b6-->
::: {.slide title="Convention numérateur contre dénominateur et règles de forme"}

<!--en:f2a77ed4-->
[Conventions de dimensions]{.kicker}

<!--en:3ec2624f-->
- **Matrice jacobienne $\mathbf{J}_{\mathbf{f}} \in \mathbb{R}^{m \times n}$ (convention numérateur) :** se compose directement par le produit $\mathbf{J}_{\mathbf{g}}\mathbf{J}_{\mathbf{f}}$ sans transpositions.

<!--en:c94acb1a-->
- **Gradient $\nabla_{\mathbf{X}} f$ (invariant fondamental de forme) :** épouse toujours exactement la forme de $\mathbf{X}$ (colonne $\mathbb{R}^{n \times 1}$ ou matrice $\mathbb{R}^{p \times q}$) via $df = \langle \nabla_{\mathbf{X}} f, d\mathbf{X}\rangle$.

<!--en:0f5e69ed-->
- **Hessienne $\mathbf{H}_f = \mathbf{J}_{\nabla f} \in \mathbb{R}^{n \times n}$ :** matrice jacobienne de l'application gradient.

<!--en:9297b85f-->
::: {.slide title="Règle de la chaîne pour les matrices jacobiennes : produit matriciel"}

<!--en:4bd86744-->
[Composition d'applications]{.kicker}

<!--en:992e4c41-->
- **Règle de la chaîne matricielle :** si $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^p$ et $\mathbf{g} : \mathbb{R}^p \to \mathbb{R}^m$ sont différentiables, alors $\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x}))\,\mathbf{J}_{\mathbf{f}}(\mathbf{x})$.

<!--en:7f494752-->
- **Démonstration en trois lignes :** $\boldsymbol{\eta} = \mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|) \implies \mathbf{g}(\mathbf{y}+\boldsymbol{\eta}) = \mathbf{g}(\mathbf{y}) + \mathbf{B}\mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$.

<!--en:b168b3d1-->
- **Lien avec la somme sur les chemins :** $[\mathbf{B}\mathbf{A}]_{ik} = \sum_{j=1}^p \frac{\partial g_i}{\partial y_j}\frac{\partial f_j}{\partial x_k}$.

<!--en:12f6e8d1-->
::: {.slide title="Matrice jacobienne d'un perceptron multicouche"}

<!--en:1ab75ad2-->
[Facteurs par couche]{.kicker}

<!--en:f631a960-->
- **Trois couches composées dans le réseau $\mathrm{ReLU}$ 2-2-1 :**
  1. la couche affine $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$ a pour matrice jacobienne $\mathbf{J}_1 = \mathbf{W}_1$.
  2. l'activation $\mathrm{ReLU}$ élément par élément $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$ découple les coordonnées, de sorte que sa matrice jacobienne est diagonale : $\mathbf{J}_2 = \operatorname{diag}(\mathbf{m})$ avec le masque indicateur $m_i = \mathbf{1}(a_i > 0)$.
  3. la couche de sortie $g = \mathbf{w}_2^\top \mathbf{h}$ a pour matrice jacobienne ligne $1 \times 2$ le vecteur $\mathbf{J}_3 = \mathbf{w}_2^\top$.

<!--en:25c61bfd-->
- **En $\mathbf{x} = (1, 1)^\top$ ($\mathbf{a} = (3, -2)^\top$, $\mathbf{m} = (1, 0)^\top$) :** le produit donne $(2, 4)$ :
  $$\mathbf{J}_g(\mathbf{x}) = \mathbf{w}_2^\top \operatorname{diag}(\mathbf{m})\,\mathbf{W}_1$$

<!--en:0fbfc3f8-->
::: {.slide title="Vérifier par le code la matrice jacobienne du réseau 2-2-1"}

<!--en:0b41a912-->
[Vérification par autograd]{.kicker}

<!--en:05c5b73e-->
Pour un réseau à $K$ couches $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$, itérer la règle de la chaîne donne $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$, entrelacement de matrices de poids $\mathbf{W}_k$ et de masques diagonaux d'activation $\operatorname{diag}(\boldsymbol{\varphi}_k')$ en $O(n)$ :

<!--en:f64209b0-->
::: {.slide title="Produits jacobiens profonds : normes évanescentes et explosives"}

<!--en:5695923a-->
[Croissance spectrale]{.kicker}

<!--en:f992edef-->
- **Échelle exponentielle en profondeur ($\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$) :** pour un facteur répété $\mathbf{W} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, $\mathbf{W}^K = \mathbf{V}\boldsymbol{\Lambda}^K\mathbf{V}^{-1}$ évolue comme $|\lambda_{\max}|^K$.

<!--en:439bb8d8-->
- **À profondeur $K = 50$ :** $|\lambda_{\max}| = 0.9 \implies 0.9^{50} \approx 0.005$ (disparition) ; $|\lambda_{\max}| = 1.1 \implies 1.1^{50} \approx 117$ (explosion).

<!--en:89772c56-->
- **Gradients par rapport à l'entrée ou aux poids :** $\mathbf{J}_K \cdots \mathbf{J}_1$ donne $\partial g/\partial\mathbf{x}$, tandis que l'entraînement requiert $\nabla_{\mathbf{W}_k}\ell$.

<!--en:72f7e9ca-->
::: {.slide title="Associativité et écart de coût d'un facteur 670×"}

<!--en:a688e324-->
[Ordre de multiplication]{.kicker}

<!--en:db9d17e9-->
- **Même produit, parenthésages différents :** pour dériver une perte scalaire $\ell$, on multiplie un vecteur ligne $1 \times h$ donné par $\mathbf{u}^\top = \partial\ell/\partial\mathbf{h}_3$ avec $\mathbf{J}_3\mathbf{J}_2\mathbf{J}_1$ (où $h = n = 1000$).

<!--en:d649d55e-->
- **De gauche à droite (mode inverse / VJP) :** $(((\mathbf{u}^\top \mathbf{J}_3)\mathbf{J}_2)\mathbf{J}_1)$ maintient un vecteur ligne $1 \times h$ à chaque étape : trois produits matrice-vecteur coûtant $h^2 + h^2 + hn = 3 \times 10^6$ multiplications.

<!--en:a6cb1ef8-->
- **De droite à gauche (piège matrice-matrice) :** former d'abord $\mathbf{J}_2\mathbf{J}_1$ puis $\mathbf{J}_3(\mathbf{J}_2\mathbf{J}_1)$ coûte $2h^2n + hn = 2.001 \times 10^9$ multiplications, soit un **ralentissement d'un facteur $667\times$ ($2h/3$)**.

<!--en:764cda10-->
::: {.slide title="La méthode de la différentielle : une seule règle remplace les tables"}

<!--en:13e64b06-->
[Différentielles du premier ordre]{.kicker}

<!--en:324d75e8-->
- **Étape 1 : développer $df$ :** appliquer la linéarité, la règle du produit matriciel $d(\mathbf{A}\mathbf{B}) = (d\mathbf{A})\mathbf{B} + \mathbf{A}(d\mathbf{B})$, la transposition $d(\mathbf{A}^\top) = (d\mathbf{A})^\top$ et la règle élément par élément $d\varphi(\mathbf{X}) = \varphi'(\mathbf{X})\odot d\mathbf{X}$.

<!--en:4a59db87-->
- **Étape 2 : identifier le produit scalaire canonique :** réarranger sous la forme $df = \langle \mathbf{M}, d\mathbf{X}\rangle = \operatorname{tr}(\mathbf{M}^\top d\mathbf{X})$ et lire directement $\nabla_{\mathbf{X}} f = \mathbf{M}$.

<!--en:47121926-->
::: {.slide title="La règle de déplacement sous la trace pour isoler dX"}

<!--en:9b4b7f38-->
[Algèbre de l'adjoint]{.kicker}

<!--en:4aef26e1-->
- **Invariance cyclique de la trace ($\operatorname{tr}(\mathbf{U}\mathbf{V}) = \operatorname{tr}(\mathbf{V}\mathbf{U})$) :**
  - multiplicateur à gauche : $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$.
  - multiplicateur à droite : $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$.
  - masque de Hadamard : $\langle \mathbf{A}, \mathbf{B} \odot \mathbf{C}\rangle = \langle \mathbf{A} \odot \mathbf{B}, \mathbf{C}\rangle$.

<!--en:f450828a-->
::: {.slide title="Établir les gradients linéaires, quadratiques et des moindres carrés"}

<!--en:e0bca90d-->
[Calculs résolus]{.kicker}

<!--en:8808a9f1-->
- **1. Forme linéaire $\mathbf{a}^\top\mathbf{x}$ :** $df = \langle \mathbf{a}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}$.

<!--en:a20088bb-->
- **2. Forme quadratique $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ :** $df = \langle (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ ($= 2\mathbf{A}\mathbf{x}$ uniquement si $\mathbf{A} = \mathbf{A}^\top$).

<!--en:7c4f3b2d-->
- **3. Moindres carrés $\|\mathbf{W}\mathbf{x} - \mathbf{y}\|_2^2$ :** $d\ell = \langle 2\mathbf{r}\mathbf{x}^\top, d\mathbf{W}\rangle \implies \nabla_{\mathbf{W}}\ell = 2(\mathbf{W}\mathbf{x} - \mathbf{y})\mathbf{x}^\top$.

<!--en:15c5760f-->
::: {.slide title="Vérifications élémentaires : dimensions, cas scalaire 1×1 et test non symétrique"}

<!--en:2bbfdc94-->
[Déboguer les gradients matriciels]{.kicker}

<!--en:58ec089c-->
- **1. Vérification des dimensions :** détecte les transpositions manquantes sur les matrices rectangulaires ($p \neq q$), mais échoue sur les matrices carrées ($p = q$).

<!--en:4d887d7a-->
- **2. Vérification scalaire $1 \times 1$ :** détecte les facteurs $2$ oubliés et les erreurs de signe, mais laisse passer toutes les transpositions.

<!--en:c7c6cd46-->
- **3. Test numérique non symétrique :** comparer au moteur d'autograd sur une matrice carrée aléatoire non symétrique détecte *toutes* les erreurs.

<!--en:4c25d777-->
::: {.slide title="La règle générale de rétropropagation (VJP) d'une couche"}

<!--en:03a307b1-->
[Adjoints de couche]{.kicker}

<!--en:9e452ada-->
- **Pas de tenseurs jacobiens à $10^{12}$ entrées :** une couche $\mathbf{Y} = \mathbf{F}(\mathbf{X})$ transforme directement l'adjoint amont $\bar{\mathbf{Y}} = \nabla_{\mathbf{Y}}\ell$ en $\bar{\mathbf{X}} = \nabla_{\mathbf{X}}\ell$.

<!--en:7e16b360-->
- **Identité de dualité de l'adjoint :** $\bar{\mathbf{X}}$ est l'unique matrice vérifiant $\langle \bar{\mathbf{X}}, d\mathbf{X}\rangle = \langle \bar{\mathbf{Y}}, d\mathbf{Y}\rangle$ pour tout $d\mathbf{X}$.

<!--en:a3d8b867-->
- **VJP vectoriel :** lorsque $d\mathbf{y} = \mathbf{J}\,d\mathbf{x}$, on a $\bar{\mathbf{x}} = \mathbf{J}^\top\bar{\mathbf{y}}$.

<!--en:61c352a7-->
::: {.slide title="Règles de rétropropagation du produit matriciel par lots"}

<!--en:7d71c639-->
[Primitives centrales du MLP]{.kicker}

<!--en:4748213d-->
- **Produit matriciel par lots ($\mathbf{Y} = \mathbf{X}\mathbf{W}$) :** $\langle \bar{\mathbf{Y}}, (d\mathbf{X})\mathbf{W} + \mathbf{X}(d\mathbf{W})\rangle$ donne immédiatement $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$ et $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$.

<!--en:0cd524c4-->
- **Règles élément par élément et de biais :** $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X}) \implies \bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$ ; $\mathbf{Z} = \mathbf{Y} + \mathbf{1}\mathbf{b}^\top \implies \bar{\mathbf{b}} = \bar{\mathbf{Z}}^\top\mathbf{1}$.

<!--en:4ed495b8-->
::: {.slide title="Détecter par le code les erreurs de transposition sur matrices carrées"}

<!--en:1b718c47-->
[Vérification numérique]{.kicker}

<!--en:53ac6452-->
On peut tester directement les règles de rétropropagation du produit matriciel en dérivant la sonde scalaire $s = \langle \bar{\mathbf{Y}}, \mathbf{X}\mathbf{W}\rangle$ sur des matrices $3 \times 3$ aléatoires **carrées non symétriques**, face à des erreurs plausibles de transposition de mêmes dimensions :

<!--en:16ad2ee2-->
Chaque règle établie affiche `True`, tandis que chaque conjecture erronée plausible (`2 A x`, `Ybar W` et `(X^T Ybar)^T`) affiche `False`. Toujours tester les règles de rétropropagation personnalisées sur des matrices non symétriques.

<!--en:9df08b40-->
::: {.slide title="Dérouler à la main tous les gradients des poids du réseau 2-2-1"}

<!--en:94e42837-->
[Balayage complet des couches]{.kicker}

<!--en:fab30781-->
Appliquer à rebours les trois règles locales de VJP depuis $\bar{g} = 1$ en $\mathbf{x} = (1, 1)^\top$ (où $\mathbf{a} = (3, -2)^\top$, masque $\mathbf{m} = (1, 0)^\top$, $\mathbf{h} = (3, 0)^\top$) fournit tous les gradients des paramètres du réseau 2-2-1 :

<!--en:e6d335c1-->
1. **Couche de sortie $g = \mathbf{w}_2^\top\mathbf{h}$ :** $\bar{\mathbf{h}} = \bar{g}\mathbf{w}_2 = (2, -1)^\top$ et $\bar{\mathbf{w}}_2 = \bar{g}\mathbf{h} = (3, 0)^\top$.

<!--en:aee07695-->
2. **$\mathrm{ReLU}$ et biais $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$, $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$ :** $\bar{\mathbf{a}} = \mathbf{m} \odot \bar{\mathbf{h}} = (2, 0)^\top$ et $\bar{\mathbf{b}} = \bar{\mathbf{a}} = (2, 0)^\top$.

<!--en:4bc45c8f-->
3. **Première couche linéaire :** $\bar{\mathbf{W}}_1 = \bar{\mathbf{a}}\mathbf{x}^\top$ $= \begin{pmatrix} 2 & 2 \\ 0 & 0 \end{pmatrix}$ et $\bar{\mathbf{x}} = \mathbf{W}_1^\top\bar{\mathbf{a}} = (2, 4)^\top$.

<!--en:dfa56fb2-->
::: {.slide title="La matrice jacobienne du softmax et la convexité de log-somme-exp"}

<!--en:c389af16-->
[Dérivées d'un classifieur]{.kicker}

<!--en:235473c4-->
- **Matrice jacobienne du softmax :** dériver $p_i = e^{z_i}/\sum_k e^{z_k}$ donne $\mathbf{J}_{\operatorname{softmax}}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, de vecteur nul $\mathbf{1}$ par invariance par translation.

<!--en:d23277f6-->
- **Démonstration statistique de la convexité de LSE :** comme $\mathbf{p} = \nabla\operatorname{LSE}(\mathbf{z})$, on a partout $\mathbf{v}^\top\mathbf{H}_{\operatorname{LSE}}\mathbf{v} = \operatorname{Var}_{I \sim \mathbf{p}}(v_I) \ge 0$.

<!--en:a74927d0-->
::: {.slide title="Softmax + entropie croisée se simplifie en p − y"}

<!--en:09e7377e-->
[Gradient par rapport aux logits]{.kicker}

<!--en:4d9220bf-->
- **Simplification exacte de $1/p_i$ :** multiplier $\frac{\partial\ell}{\partial p_i} = -\frac{y_i}{p_i}$ par $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ élimine $p_i$ au dénominateur.

<!--en:6eaf1fbd-->
- **Formule du gradient sur les logits :** $\nabla_{\mathbf{z}}\ell = \bigl(\sum_{i=1}^C y_i\bigr)\mathbf{p} - \mathbf{y}$, qui se réduit à $\mathbf{p} - \mathbf{y}$ dès que $\sum_{i=1}^C y_i = 1$.

<!--en:80eb705c-->
::: {.slide title="Vérifier le spectre du softmax et le piège d'une cible non normalisée"}

<!--en:f989df99-->
[Vérification par le code]{.kicker}

<!--en:513c7091-->
Pour les logits $\mathbf{z} = (1, -0.5, 2)^\top$, la matrice jacobienne du softmax possède une valeur propre nulle (le long de $\mathbf{1}$) et deux valeurs propres strictement positives, tandis qu'une cible non normalisée à deux entrées actives $\mathbf{y} = (1, 1, 0)^\top$ ($\sum_i y_i = 2$) donne pour gradient $2\mathbf{p} - \mathbf{y}$ au lieu de $\mathbf{p} - \mathbf{y}$ :

<!--en:43215298-->
::: {.slide title="Vérification des acquis : calcul matriciel"}

<!--en:b6d9a92f-->
[Révision et pratique]{.kicker}

<!--en:712482ed-->
Utiliser la méthode de la différentielle, la règle de déplacement sous la trace et la règle de la chaîne jacobienne pour répondre à ces trois questions :

<!--en:dbe7b769-->
1. **Gradient d'une factorisation matricielle :** pour la perte $\ell(\mathbf{U}, \mathbf{V}) = \tfrac{1}{2}\|\mathbf{U}\mathbf{V} - \mathbf{X}\|_F^2$ de résidu $\mathbf{R} = \mathbf{U}\mathbf{V} - \mathbf{X} \in \mathbb{R}^{m \times n}$, avec $\mathbf{U} \in \mathbb{R}^{m \times r}$ et $\mathbf{V} \in \mathbb{R}^{r \times n}$, partir de $d\ell = \langle \mathbf{R}, (d\mathbf{U})\mathbf{V} + \mathbf{U}(d\mathbf{V})\rangle$ pour trouver $\nabla_{\mathbf{U}}\ell$ et $\nabla_{\mathbf{V}}\ell$.

<!--en:1e08faa9-->
2. **Complexité du VJP du softmax :** dans l'auto-attention sur $C$ classes ou jetons, former $\mathbf{J}_{\operatorname{softmax}} \in \mathbb{R}^{C \times C}$ puis multiplier par $\mathbf{u}$ demande $O(C^2)$ opérations. En quelle complexité peut-on évaluer $\mathbf{J}_{\operatorname{softmax}}^\top\mathbf{u} = (\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ sans former $\mathbf{J}$ ?

<!--en:043b5c49-->
3. **Paramètres d'un ReLU mort :** dans le réseau $\mathrm{ReLU}$ 2-2-1 en $\mathbf{x} = (1, 1)^\top$, le neurone caché 2 avait pour pré-activation $a_2 = -2 < 0$. Quels paramètres du neurone 2 ont reçu un gradient non nul sur cet exemple ?

<!--en:557b98b6-->
**Réponses :**

<!--en:bef67de6-->
1. Appliquer la règle de déplacement sous la trace donne $d\ell = \langle \mathbf{R}\mathbf{V}^\top, d\mathbf{U}\rangle + \langle \mathbf{U}^\top\mathbf{R}, d\mathbf{V}\rangle$, d'où $\nabla_{\mathbf{U}}\ell = \mathbf{R}\mathbf{V}^\top \in \mathbb{R}^{m \times r}$ et $\nabla_{\mathbf{V}}\ell = \mathbf{U}^\top\mathbf{R} \in \mathbb{R}^{r \times n}$ (chacun ayant exactement la forme de sa variable).

<!--en:16ff99d8-->
2. Réécrire $(\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ $= \mathbf{p} \odot \bigl(\mathbf{u} - (\mathbf{p}^\top\mathbf{u})\mathbf{1}\bigr)$ ne demande qu'un produit scalaire $\mathbf{p}^\top\mathbf{u}$, une soustraction par diffusion et un produit élément par élément : **temps et mémoire en $O(C)$** au lieu de $O(C^2)$.

<!--en:208a945b-->
3. **Aucun d'entre eux :** la ligne 2 de $\bar{\mathbf{W}}_1$ vaut $(0, 0)$, $\bar{b}_2 = 0$ (car $m_2 = 0$) et $\bar{w}_{2,2} = h_2 = 0$. Si un neurone $\mathrm{ReLU}$ reste négatif sur tout le jeu d'entraînement, la descente de gradient ne met jamais ses poids à jour (« $\mathrm{ReLU}$ mort »).

<!--en:1f9deb9b-->
::: {.slide title="Résumé : calcul matriciel et règles arrière des couches"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:58d4cc85-->
| Opération / concept | Formule directe | Matrice jacobienne / règle arrière VJP |

<!--en:0ba85676-->
| **Linéarisation d'une application sur vecteurs** | $\mathbf{y} = \mathbf{f}(\mathbf{x}) : \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{f}(\mathbf{x}+\boldsymbol{\delta}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}\boldsymbol{\delta}$, $[\mathbf{J}_{\mathbf{f}}]_{ij} = \frac{\partial f_i}{\partial x_j}$ |

<!--en:f36a3421-->
| **Règle de la chaîne et ordre VJP** | $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$ | $\mathbf{u}^\top\mathbf{J} = ((\mathbf{u}^\top\mathbf{J}_K)\cdots)\mathbf{J}_1$ ($O(Kh^2)$ contre $O(Kh^3)$ de droite à gauche) |

<!--en:9008e8e7-->
| **Différentielle et déplacement** | $df = \langle \nabla_{\mathbf{X}}f, d\mathbf{X}\rangle = \operatorname{tr}((\nabla_{\mathbf{X}}f)^\top d\mathbf{X})$ | $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$ $= \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$ |

<!--en:3c8a69e8-->
| **Forme quadratique** | $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $\nabla_{\mathbf{x}} f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ ($= 2\mathbf{A}\mathbf{x}$ ssi $\mathbf{A} = \mathbf{A}^\top$) |

<!--en:3b908d6a-->
| **Couche linéaire par lots** | $\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top$ | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$, $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$, $\bar{\mathbf{b}} = \bar{\mathbf{Y}}^\top\mathbf{1}$ |

<!--en:a29b74ac-->
| **Activation élément par élément** | $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X})$ | $\bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$ (masque diagonal en $O(n)$ opérations) |

<!--en:f93de165-->
| **Softmax et entropie croisée** | $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$, $\ell = -\mathbf{y}^\top\log\mathbf{p}$ | $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ ; $\nabla_{\mathbf{z}}\ell = \mathbf{p} - \mathbf{y}$ (lorsque $\sum_i y_i = 1$) |
