<!--en:57266ae0-->
# Décompositions spectrales

<!--en:f32cc06a-->
Dans la :numref:`sec_mdl-linear-maps`, nous nous sommes demandé ce qu'une matrice fait subir à l'espace lorsqu'elle est appliquée une seule fois. En apprentissage automatique, toutefois, de nombreux calculs appliquent la même matrice de façon répétée. Un réseau linéaire profond composé de couches identiques calcule $\mathbf A^{50}\mathbf x$ au bout de 50 couches, et la descente de gradient sur un objectif quadratique multiplie son erreur par une même matrice fixe à chaque pas. Dans chacun de ces cas, nous voulons savoir si le signal croît, s'éteint ou se stabilise, et à quelle vitesse. Calculer numériquement les puissances de la matrice nous livre les chiffres, mais ne les explique pas.

<!--en:0639cfe4-->
Une marche aléatoire entre deux pages Web offre la version la plus élémentaire de cette question. Supposons qu'une internaute située sur la page 1 reste sur la page 1 ou clique vers la page 2 avec une probabilité $1/2$ dans chaque cas ; depuis la page 2, elle y reste avec probabilité $3/4$ et revient vers la page 1 avec probabilité $1/4$. Notons $\mathbf p_k$ le vecteur des probabilités de présence sur chaque page après $k$ clics. Chaque clic multiplie ce vecteur par une matrice fixe,

<!--en:2c3b1c80-->
dont les colonnes regroupent les probabilités de clic au départ de chaque page et sont donc chacune de somme un. En partant de la page 1 avec $\mathbf p_0=(1,0)$, les premières lois successives sont $(0.5,0.5)$, $(0.375,0.625)$, $(0.344,0.656)$ et $(0.336,0.664)$. Les variations diminuent à chaque clic, comme si la marche se stabilisait sur une loi fixe. Où se trouve l'internaute après 50 clics, et à quelle vitesse la loi converge-t-elle ? PageRank pose très exactement la même question à l'échelle du Web tout entier.

<!--en:7d044185-->
La clé consiste à réécrire le vecteur initial dans les coordonnées de quelques directions privilégiées, les vecteurs propres, le long desquelles la matrice agit simplement comme la multiplication par un scalaire. Dans ces coordonnées, chaque composante évolue indépendamment selon une puissance scalaire $\lambda^k$.

<!--en:b70522ee-->
Dans la :numref:`sec_linear-algebra`, nous avons déjà rencontré les vecteurs propres comme les directions qu'une matrice se contente d'étirer : la matrice symétrique $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ étire $(1,1)$ d'un facteur 3 et $(1,-1)$ d'un facteur 1, et pour toute matrice symétrique nous avions $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$. Nous levons ici l'hypothèse de symétrie. Nous apprenons à déterminer les valeurs propres d'une matrice carrée quelconque, voyons à quelle condition il existe une famille complète de vecteurs propres et ce qui la remplace lorsqu'elle fait défaut, puis démontrons pourquoi la symétrie offre des garanties bien plus fortes.

<!--en:7eca0eaa-->
Trois résultats jouent un rôle central : le développement sur les vecteurs propres de l':eqref:`eq_mdl-eig-power-expansion` pour $\mathbf A^k\mathbf x$, le théorème spectral, et l'écriture d'une forme quadratique comme somme pondérée de carrés dans l':eqref:`eq_mdl-quadform`. Un lecteur pressé peut passer directement de la :numref:`subsec_mdl-diagonalization` à la :numref:`subsec_mdl-spectral-theorem`. Nous renvoyons deux questions pratiques à la :numref:`sec_mdl-spectra-in-practice` : comment localiser et calculer les valeurs propres d'une grande matrice, et dans quelles situations les valeurs propres peuvent nous induire en erreur. Tout au long de cette section, nous effectuons les calculs avec NumPy, dont la fonction `eig` renvoie des valeurs propres complexes dès qu'une matrice réelle en possède.

<!--en:9e830aa9-->
## Valeurs propres et diagonalisation

<!--en:bbd9d45a-->
### Vecteurs propres et valeurs propres

<!--en:3fb5db39-->
Certains vecteurs d'entrée sont simplement remis à l'échelle par $\mathbf P$, comme si la matrice se réduisait à un seul nombre. Appliquer $\mathbf P$ à $(1,2)$ donne $\mathbf P(1,2)=(\tfrac12+\tfrac12,\ \tfrac12+\tfrac32)=(1,2)$, le laissant totalement inchangé, tandis qu'appliquer $\mathbf P$ à $(1,-1)$ donne $(\tfrac12-\tfrac14,\ \tfrac12-\tfrac34)=\tfrac14(1,-1)$. Le long de la première direction, $\mathbf P$ multiplie par $1$ ; le long de la seconde, elle multiplie par $1/4$.

<!--en:7547fdec-->
De façon générale, un vecteur non nul $\mathbf v$ est appelé *vecteur propre* d'une matrice carrée $\mathbf A$, associé à la *valeur propre* $\lambda$, si

<!--en:8f490631-->
Géométriquement, $\mathbf A$ se contente d'étirer un vecteur propre du facteur $\lambda$, en inversant son sens lorsque $\lambda<0$. Pour la matrice $\mathbf P$ de l'internaute, les couples propres $(\lambda,\mathbf v)$ sont $(1,(1,2))$ et $(\tfrac14,(1,-1))$. Nous excluons par définition le vecteur nul des vecteurs propres car il vérifie trivialement l':eqref:`eq_mdl-eigpair` pour tout $\lambda$. En revanche, l'ensemble des solutions de $\mathbf A\mathbf v=\lambda\mathbf v$ pour un $\lambda$ fixé, augmenté de $\mathbf 0$, forme un sous-espace vectoriel appelé *sous-espace propre* associé à $\lambda$.

<!--en:1ad31c5d-->
La valeur propre $\lambda=0$, quant à elle, est parfaitement légitime. Elle signifie que $\mathbf A\mathbf v=\mathbf 0$ pour un certain vecteur non nul $\mathbf v$ : une matrice carrée est donc singulière si et seulement si $0$ figure parmi ses valeurs propres. Notons également qu'une matrice réelle peut fort bien n'admettre aucun vecteur propre réel : une rotation de $90^\circ$ fait tourner toute direction non nulle du plan. Ses valeurs propres s'avèrent être complexes, cas que nous étudions à la :numref:`subsec_mdl-complex-rotation`.

<!--en:21f79e0e-->
Il est tentant de confondre les vecteurs propres avec les axes de l'ellipse obtenue lorsqu'une matrice inversible $2\times2$ agit sur le cercle unité. La :numref:`fig_mdl-la-eig-ellipse` montre pourquoi ces deux notions sont distinctes. Pour la matrice symétrique $\mathbf S$, les vecteurs propres sont effectivement portés par les axes de l'ellipse. Pour la matrice triangulaire supérieure $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$, en revanche, il n'en est rien : ses vecteurs propres sont $(1,0)$ pour $\lambda=1$ et $(1,1)$ pour $\lambda=2$, alors que les axes de l'ellipse pointent à $58^\circ$ et $-32^\circ$ (la :numref:`sec_mdl-svd-low-rank` montre comment les calculer). Les axes de l'ellipse indiquent les directions d'étirement maximal et minimal, tandis que les vecteurs propres indiquent les directions qui ne subissent aucune rotation. Pour les matrices symétriques, ces deux familles de directions coïncident toujours, comme le démontre le théorème spectral de la :numref:`subsec_mdl-spectral-theorem` ; pour une matrice quelconque, ce n'est pas nécessairement le cas.

<!--en:a18eae54-->
![Le cercle unité (en pointillés) et son image (en bleu). À gauche : pour la matrice symétrique $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$, les vecteurs propres unitaires (en vert) sont portés par les axes de l'ellipse, et leurs images (en rouge) sont multipliées par 3 et 1 (pour $\lambda=1$, les deux flèches coïncident). À droite : pour la matrice triangulaire supérieure $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$, les vecteurs propres $(1,0)$ et $(1,1)$ ne s'alignent pas sur les axes de l'ellipse (en gris).](../img/mdl-la-eig-ellipse.svg)

<!--en:be5929af-->
### Le polynôme caractéristique

<!--en:a3f12851-->
Nous avons repéré à vue les vecteurs propres de $\mathbf P$, ce qui ne mène pas bien loin sur des matrices plus grandes. Pour déterminer méthodiquement les valeurs propres d'une matrice carrée quelconque, faisons passer $\lambda\mathbf v$ dans le membre de gauche de l':eqref:`eq_mdl-eigpair` et mettons $\mathbf v$ en facteur :

<!--en:187a344a-->
Il existe une solution non nulle $\mathbf v$ si et seulement si $\mathbf A-\lambda\mathbf I$ possède un noyau non réduit à zéro, c'est-à-dire si et seulement si cette matrice est singulière, soit $\det(\mathbf A-\lambda\mathbf I)=0$. Le développement de ce déterminant produit un polynôme de degré $n$ en $\lambda$, appelé *polynôme caractéristique* $p(\lambda)=\det(\mathbf A-\lambda\mathbf I)$. Ses racines sont exactement les valeurs propres de $\mathbf A$. Une fois connue une racine $\lambda$, la résolution du système linéaire homogène de l':eqref:`eq_mdl-eigvalue_der` fournit le sous-espace propre correspondant.

<!--en:7ae7175b-->
Appliquons cette recette à la matrice de l'internaute :

<!--en:4c5c9a7c-->
Les racines sont $1$ et $1/4$, ce qui retrouve les deux facteurs d'échelle observés plus haut. Comme $\mathbf P-\lambda\mathbf I$ est singulière en chaque racine, une seule ligne suffit à déterminer le vecteur propre. Pour $\lambda=1$, la première ligne de $\mathbf P-\mathbf I$ donne $-\tfrac12v_1+\tfrac14v_2=0$, d'où $v_2=2v_1$, et nous pouvons choisir $\mathbf v=(1,2)$. Pour $\lambda=\tfrac14$, la première ligne de $\mathbf P-\tfrac14\mathbf I$ donne $\tfrac14v_1+\tfrac14v_2=0$, ce qui conduit à $\mathbf v=(1,-1)$. Gardons à l'esprit que tout vecteur propre n'est défini qu'à un facteur scalaire non nul près : si $\mathbf v$ est vecteur propre, alors $c\mathbf v$ l'est aussi pour tout $c\neq0$, puisque les deux membres de l':eqref:`eq_mdl-eigpair` sont multipliés par $c$.

<!--en:73bc5548-->
En pratique, nous confions ce calcul algébrique à une bibliothèque numérique. La fonction `eig` de NumPy renvoie les valeurs propres accompagnées d'une matrice dont les colonnes sont les vecteurs propres associés ; la dernière ligne ci-dessous vérifie l':eqref:`eq_mdl-eigpair` pour tous les couples simultanément.

<!--en:df74775f-->
L'ordre, la normalisation et le signe sont laissés au choix de la bibliothèque : ici, `eig` renvoie les valeurs propres dans l'ordre $1/4$ puis $1$, et les colonnes sont des vecteurs unitaires colinéaires à $(1,-1)$ et $(1,2)$.

<!--en:af6b5808-->
En réalité, les bibliothèques numériques ne forment ni ne résolvent le polynôme caractéristique. Pour $n\ge5$, il n'existe pas de formule générale exprimant les racines d'un polynôme par radicaux, et même pour des valeurs modérées de $n$, les racines sont notoirement sensibles à d'infimes erreurs d'arrondi sur les coefficients du polynôme. À la place, `eig` applique une suite de changements de base orthogonaux qui ramènent progressivement la matrice à une forme triangulaire sans modifier ses valeurs propres. Or une matrice triangulaire affiche directement ses valeurs propres sur sa diagonale : lui retrancher $\lambda\mathbf I$ préserve son caractère triangulaire, et le déterminant d'une matrice triangulaire n'est autre que le produit de ses coefficients diagonaux (:numref:`subsec_mdl-determinant-general`). Pour les matrices beaucoup trop grandes pour être factorisées, la méthode de la puissance itérée (:numref:`subsec_mdl-power-iteration`) extrait les valeurs propres dominantes à l'aide des seuls produits matrice-vecteur.

<!--en:29539ed5-->
### Diagonalisation

<!--en:194a2070-->
Nous sommes désormais en mesure de répondre à notre question initiale concernant $\mathbf P^{50}\mathbf p_0$. Regroupons les deux vecteurs propres de $\mathbf P$ en colonnes d'une matrice $\mathbf V$, et plaçons leurs valeurs propres sur la diagonale de $\boldsymbol\Lambda$ :

<!--en:5af99181-->
Écrites côte à côte colonne par colonne, les deux équations aux vecteurs propres $\mathbf P\mathbf v_i=\lambda_i\mathbf v_i$ se résument sous la forme compacte $\mathbf P\mathbf V=\mathbf V\boldsymbol\Lambda$. Comme $\det\mathbf V=-1-2=-3\neq0$, la matrice $\mathbf V$ est inversible, d'inverse $\mathbf V^{-1}=\tfrac13\left(\begin{smallmatrix}1&1\\2&-1\end{smallmatrix}\right)$. Multiplier à droite par $\mathbf V^{-1}$ donne

<!--en:c013e877-->
Lisez cette factorisation de droite à gauche en trois étapes : passer dans les coordonnées des vecteurs propres ($\mathbf V^{-1}$), dilater chaque coordonnée indépendamment par sa valeur propre ($\boldsymbol\Lambda$), puis revenir aux coordonnées initiales ($\mathbf V$). Une matrice carrée $\mathbf A$ qui peut s'écrire $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, avec $\mathbf V$ inversible et $\boldsymbol\Lambda$ diagonale, est dite *diagonalisable*, et cette factorisation elle-même est sa *décomposition spectrale*. Une telle factorisation existe si et seulement si $\mathbf A$ possède $n$ vecteurs propres linéairement indépendants pour remplir les colonnes de $\mathbf V$.

<!--en:9c027785-->
Élever une matrice diagonalisable à une puissance devient alors immédiat. Dans un produit de $k$ copies de $\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, chaque couple adjacent $\mathbf V^{-1}\mathbf V$ se simplifie :

<!--en:f1a41cf9-->
Les puissances d'une matrice diagonalisable se ramènent ainsi à des puissances de scalaires. En appliquant $\mathbf A^k$ à un vecteur $\mathbf x$ et en notant $\mathbf c=\mathbf V^{-1}\mathbf x$ les coordonnées de $\mathbf x$ dans la base propre (de sorte que $\mathbf x=\sum_i c_i\mathbf v_i$), nous obtenons

<!--en:062341cf-->
Chaque coordonnée propre évolue indépendamment selon la suite géométrique $c_i\lambda_i^k$. Pour l'internaute partant de la page 1, $\mathbf c=\mathbf V^{-1}\mathbf p_0=\tfrac13(1,2)=(\tfrac13,\tfrac23)$, ce qui fournit sous forme explicite la loi après un nombre quelconque $k$ de clics :

<!--en:15192317-->
Voilà qui règle entièrement la question d'ouverture. Lorsque $k$ croît, le second terme s'évanouit et la loi tend vers $\boldsymbol\pi=(1/3,2/3)$ : à long terme, l'internaute passe deux fois plus de temps sur la page 2 que sur la page 1. L'erreur résiduelle vaut $\tfrac23\,4^{-k}$ sur chaque composante et reste constamment dirigée selon le vecteur propre $(1,-1)$. Chaque clic divise cette erreur par $4$ : après 10 clics, elle est tombée à $6\times10^{-7}$, et après 50 clics, elle est inférieure à $10^{-30}$. En guise de vérification élémentaire, poser $k=3$ donne $(\tfrac13+\tfrac1{96},\ \tfrac23-\tfrac1{96})=(0.34375,0.65625)$, ce qui retrouve la troisième itérée calculée au début de la section. La :numref:`fig_mdl-la-markov-iterates` en illustre la géométrie : comme la somme des composantes de chaque $\mathbf p_k$ vaut un, les itérées glissent le long de la droite $x+y=1$ vers le point où la coupe le vecteur propre associé à $\lambda=1$.

<!--en:2bf48901-->
![Les lois successives $\mathbf p_k$ de l'internaute glissent le long de la droite $x+y=1$ vers $\boldsymbol\pi=(1/3,2/3)$, point d'intersection de cette droite avec la direction du vecteur propre $(1,2)$ associé à $\lambda=1$. L'erreur est portée par le vecteur propre $(1,-1)$ associé à $\lambda=1/4$ et est divisée par un facteur 4 à chaque clic.](../img/mdl-la-markov-iterates.svg)

<!--en:85118567-->
Vérifions numériquement que cinquante produits matriciels et le développement spectral à deux termes produisent bien le même vecteur $\mathbf p_{50}$, et contrôlons le rapport de deux erreurs consécutives.

<!--en:2c5b619d-->
Les deux calculs concordent, et chaque rapport d'erreurs consécutives vaut $0.25$. La valeur propre $1$ gouverne la part de $\mathbf p_0$ qui persiste, tandis que la valeur propre $1/4$ gouverne celle qui s'éteint.

<!--en:27981af0-->
La même recette s'applique à d'autres fonctions d'une matrice diagonalisable. Lorsqu'aucune valeur propre n'est nulle, $\mathbf A^{-1}=\mathbf V\boldsymbol\Lambda^{-1}\mathbf V^{-1}$ : il suffit d'inverser chaque valeur propre sur la diagonale. De même, l'exponentielle de matrice $e^{\mathbf A t}=\mathbf V e^{\boldsymbol\Lambda t}\mathbf V^{-1}$, qui résout l'équation différentielle linéaire $\dot{\mathbf x}=\mathbf A\mathbf x$, s'obtient en prenant l'exponentielle de chaque valeur propre ; la :numref:`sec_mdl-odes-solvers` développe cette construction en détail.

<!--en:c69ce60d-->
**Similitude.** La décomposition spectrale nous apprend que $\mathbf P$ et $\boldsymbol\Lambda$ représentent très exactement la même application linéaire écrite dans deux bases différentes. En général, deux matrices reliées par $\mathbf A'=\mathbf B\mathbf A\mathbf B^{-1}$ pour une certaine matrice inversible $\mathbf B$ sont dites *semblables*. La proposition suivante confirme qu'un changement de base ne peut pas modifier les valeurs propres d'une matrice. Elle s'appuie sur la multiplicativité du déterminant établie à la :numref:`sec_mdl-linear-maps`,

<!--en:cb744fdd-->
dont découle en particulier $\det(\mathbf B^{-1})=1/\det\mathbf B$ à partir de $\mathbf B\mathbf B^{-1}=\mathbf I$.

<!--en:1b5c7c3c-->
**Proposition (deux matrices semblables ont même polynôme caractéristique).** *Pour toute matrice carrée $\mathbf A$ et toute matrice inversible $\mathbf B$,*

<!--en:8d49e44c-->
**Démonstration.** Réécrivons $\lambda\mathbf I=\mathbf B(\lambda\mathbf I)\mathbf B^{-1}$ et mettons $\mathbf B$ et $\mathbf B^{-1}$ en facteur : $\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)
=\det\bigl(\mathbf B(\mathbf A-\lambda\mathbf I)\mathbf B^{-1}\bigr)
=\det\mathbf B\,\det(\mathbf A-\lambda\mathbf I)\,\det\mathbf B^{-1}
=\det(\mathbf A-\lambda\mathbf I)$. $\blacksquare$

<!--en:e4ad40da-->
Deux matrices semblables possèdent donc les mêmes valeurs propres avec les mêmes multiplicités en tant que racines, et toute quantité déterminée par le polynôme caractéristique est un *invariant de similitude*. Les deux invariants les plus utiles sont le déterminant et la trace. Pour toute matrice diagonalisable,

<!--en:a2aa7212-->
Le déterminant est ainsi le produit des valeurs propres : toute distorsion de volume introduite par $\mathbf V$ est annulée par $\mathbf V^{-1}$, ne laissant subsister que les dilatations le long des axes opérées par $\boldsymbol\Lambda$. Pour la trace, nous utilisons son invariance par permutation circulaire (:numref:`subsec_mdl-einsum`),

<!--en:fd940d24-->
valable pour tous $\mathbf X$ et $\mathbf Y$ dont les deux produits sont carrés. En posant $\mathbf X=\mathbf V$ et $\mathbf Y=\boldsymbol\Lambda\mathbf V^{-1}$, nous obtenons

<!--en:743470f9-->
La trace est ainsi la somme des valeurs propres. Sur la matrice de l'internaute, ces deux identités se vérifient d'un coup d'œil : $\operatorname{tr}\mathbf P=\tfrac12+\tfrac34=\tfrac54=1+\tfrac14$ et $\det\mathbf P=\tfrac38-\tfrac18=\tfrac14=1\cdot\tfrac14$. Pour toute matrice $2\times2$, ces deux nombres déterminent directement les deux valeurs propres comme racines de $\lambda^2-(\operatorname{tr})\lambda+\det$.

<!--en:7ffdcb0d-->
En réalité, ces deux identités restent vraies pour *toute* matrice carrée, diagonalisable ou non, à condition de compter les valeurs propres dans $\mathbb C$ avec leurs ordres de multiplicité. D'après le *théorème fondamental de l'algèbre* (que nous admettons), tout polynôme de degré $n$ est scindé sur $\mathbb C$ :

<!--en:d37bb527-->
Poser $\lambda=0$ donne immédiatement $\det\mathbf A=\prod_i\lambda_i$. Pour la trace, comparons les coefficients de $\lambda^{n-1}$ dans les deux membres. À droite, ce coefficient vaut $(-1)^{n-1}\sum_i\lambda_i$. À gauche, seul le produit des termes diagonaux de $\mathbf A-\lambda\mathbf I$ atteint le degré $n-1$, ce qui donne $(-1)^{n-1}\sum_i a_{ii}$. Il s'ensuit que $\operatorname{tr}\mathbf A=\sum_i\lambda_i$. Comme les éventuelles valeurs propres non réelles d'une matrice réelle vont par paires de complexes conjugués, leur somme comme leur produit demeurent réels.

<!--en:a27d3c47-->
Enfin, le rang d'une matrice diagonalisable est égal au nombre de ses valeurs propres non nulles, comptées avec multiplicité : multiplier par les matrices inversibles $\mathbf V$ et $\mathbf V^{-1}$ préserve les dimensions, de sorte que $\operatorname{rank}\mathbf A=\operatorname{rank}\boldsymbol\Lambda$. L'exercice :exref:`ex_mdl-eigendecomposition-rank-zero-eigenvalues` examine ce qu'il advient lorsqu'une matrice n'est pas diagonalisable.

<!--en:446c9fb2-->
### Multiplicités algébrique et géométrique

<!--en:6bea9831-->
La matrice de l'internaute possédait deux valeurs propres distinctes et a fourni deux vecteurs propres linéairement indépendants. Ce n'était nullement un hasard : des valeurs propres distinctes engendrent toujours des vecteurs propres indépendants.

<!--en:eee4e989-->
**Proposition (des valeurs propres distinctes donnent des vecteurs propres indépendants).** *Des vecteurs propres associés à des valeurs propres deux à deux distinctes sont linéairement indépendants. En particulier, toute matrice $n\times n$ possédant $n$ valeurs propres distinctes est diagonalisable.*

<!--en:9d7aed42-->
**Démonstration.** Supposons par l'absurde que des vecteurs propres $\mathbf{v}_1,\ldots,\mathbf{v}_m$ associés à des valeurs propres distinctes $\lambda_1,\ldots,\lambda_m$ soient linéairement dépendants. Parmi toutes les relations de liaison non triviales, choisissons-en une comportant le plus petit nombre possible de coefficients non nuls, $\sum_{i=1}^{m} c_i\mathbf{v}_i = \mathbf 0$, quitte à réindexer pour avoir $c_m\neq0$. Une telle relation comporte nécessairement au moins deux coefficients non nuls, car $c_m\mathbf{v}_m=\mathbf 0$ seul imposerait $\mathbf{v}_m=\mathbf 0$. Appliquons maintenant $\mathbf{A}$ à cette relation et retranchons $\lambda_m$ fois la relation initiale :

<!--en:19e8c82c-->
Le terme en $\mathbf{v}_m$ disparaît, laissant une relation plus courte. Or celle-ci demeure non triviale : tout autre coefficient non nul $c_i$ ($i<m$) subsiste sous la forme $c_i(\lambda_i-\lambda_m)\neq0$ puisque les valeurs propres sont distinctes. Cela contredit la minimalité de la relation choisie. Lorsque $\mathbf A$ possède $n$ valeurs propres distinctes, ses $n$ vecteurs propres indépendants forment une base de $\mathbb C^n$ (ou de $\mathbb R^n$ lorsque toutes les valeurs propres sont réelles), de sorte que $\mathbf{V}$ est inversible. $\blacksquare$

<!--en:678684c9-->
Lorsque certaines valeurs propres sont multiples, il faut distinguer deux décomptes. Le nombre de fois où $\lambda$ apparaît comme racine du polynôme caractéristique est sa *multiplicité algébrique* $a(\lambda)$. La dimension de son sous-espace propre, c'est-à-dire le nombre de vecteurs propres linéairement indépendants qu'elle fournit, est sa *multiplicité géométrique* $g(\lambda)$.

<!--en:d92953d6-->
**Proposition.** *Pour toute valeur propre $\lambda$ d'une matrice carrée, on a $1\le g(\lambda)\le a(\lambda)$.*

<!--en:39d7ac7d-->
**Démonstration.** Comme $\mathbf A-\lambda\mathbf I$ est singulière, son noyau n'est pas réduit à zéro, ce qui donne $g\ge1$. Pour la majoration, choisissons une base $\mathbf v_1,\ldots,\mathbf v_g$ du sous-espace propre, complétons-la en une base de $\mathbb C^n$, et rangeons ces vecteurs de base en colonnes d'une matrice $\mathbf B$. Les $g$ premières colonnes de $\mathbf A\mathbf B$ valent simplement $\lambda\mathbf v_1,\ldots,\lambda\mathbf v_g$, si bien que dans cette nouvelle base la matrice prend une forme triangulaire supérieure par blocs :

<!--en:e8b175ab-->
D'après l':eqref:`eq_mdl-similar-charpoly`, cette matrice a le même polynôme caractéristique $p$ que $\mathbf A$. Notons $t$ l'indéterminée du polynôme, puisque $\lambda$ désigne ici notre valeur propre fixée. Retrancher $t\mathbf I$ préserve la structure triangulaire supérieure par blocs, avec pour blocs diagonaux $(\lambda-t)\mathbf I_g$ et $\mathbf Y-t\mathbf I$. Comme le déterminant d'une matrice triangulaire supérieure par blocs est le produit des déterminants de ses blocs diagonaux (:numref:`subsec_mdl-determinant-general`), nous obtenons $p(t)=(\lambda-t)^g\det(\mathbf Y-t\mathbf I)$. Ainsi, $(\lambda-t)^g$ divise le polynôme caractéristique, ce qui signifie que $a\ge g$. $\blacksquare$

<!--en:3832abe5-->
Une valeur propre ne peut jamais fournir plus de vecteurs propres indépendants que son ordre de multiplicité comme racine, mais elle peut en fournir moins. Choisissons à présent une base de chaque sous-espace propre et réunissons tous les vecteurs retenus. La famille obtenue est libre : si une combinaison linéaire de ces vecteurs s'annule, regroupons les termes par valeur propre ; chaque paquet est soit nul, soit un vecteur propre, et la proposition relative aux valeurs propres distinctes impose que chaque paquet soit nul. Une matrice possède par conséquent au plus $\sum_\lambda g(\lambda)$ vecteurs propres linéairement indépendants. Sur $\mathbb C$, la somme des multiplicités algébriques vaut $n$ et $g(\lambda)\le a(\lambda)$ pour tout $\lambda$, d'où un critère limpide : *les vecteurs propres de $\mathbf A$ engendrent $\mathbb C^n$ si et seulement si $g(\lambda)=a(\lambda)$ pour toute valeur propre complexe $\lambda$*.

<!--en:510fa46a-->
Pour qu'une matrice réelle admette une base de vecteurs propres *réels*, toutes ses valeurs propres doivent en outre être réelles. La rotation d'angle $90^\circ$, $\mathbf R_{90}=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$, montre pourquoi cette condition supplémentaire est indispensable : ses valeurs propres $\pm i$ vérifient chacune $g=a=1$, de sorte qu'elle possède une base complète de vecteurs propres complexes, mais pas le moindre vecteur propre réel.

<!--en:8eec5fab-->
Lorsqu'une valeur propre est multiple, la diagonalisabilité peut tomber en défaut. Le contre-exemple le plus simple est le *cisaillement* étudié à la :numref:`subsec_mdl-composition` :

<!--en:414e3129-->
Son polynôme caractéristique vaut $(1-\lambda)^2$, de sorte que $\lambda=1$ est de multiplicité algébrique $2$. Pourtant, $(\mathbf{T}-\mathbf{I})\mathbf{v}=\mathbf 0$ s'écrit $\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf v=\mathbf 0$, ce qui impose $v_2=0$. Le sous-espace propre se réduit donc à la droite engendrée par $(1,0)$, et la multiplicité géométrique vaut $1$. Il n'existe pas de base de vecteurs propres, et le cisaillement n'est pas diagonalisable. Toute matrice vérifiant $g(\lambda)<a(\lambda)$ pour au moins une valeur propre est dite *défective* (ou non diagonalisable). La :numref:`fig_mdl-la-defective-shear` rend ce déficit visible : le cisaillement fait glisser horizontalement chaque droite horizontale proportionnellement à sa hauteur, ne laissant que l'axe des abscisses comme unique droite passant par l'origine qui conserve sa direction. (À l'inverse, une matrice $2\times2$ diagonalisable ayant une valeur propre double $\lambda$ serait nécessairement égale à $\lambda\mathbf I$, qui préserve toutes les directions.)

<!--en:abf8defe-->
![Le cisaillement défectif agissant sur le plan. Chaque droite horizontale glisse vers la droite d'une quantité proportionnelle à sa hauteur, inclinant la grille, tandis que l'axe des $x$ (en vert) est envoyé sur lui-même : $\mathbf{T}\mathbf{e}_1=\mathbf{e}_1$ est l'unique direction propre, associée à $\lambda=1$. L'autre vecteur de base acquiert une composante horizontale, $\mathbf{T}\mathbf{e}_2=(1,1)$, si bien qu'aucune seconde direction n'est préservée : multiplicité géométrique 1 contre multiplicité algébrique 2.](../img/mdl-la-defective-shear.svg)

<!--en:70272054-->
Itérer ce cisaillement montre comment le caractère défectif modifie le comportement des puissances matricielles : $\mathbf T^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$, de sorte que $\mathbf T^k\mathbf e_2=(k,1)$ croît sans borne bien que l'unique valeur propre soit $1$. Aucun développement purement spectral ne peut engendrer ce facteur linéaire $k$. La sous-section suivante explique d'où il provient.

<!--en:1d90e9b8-->
### La forme normale de Jordan

<!--en:9a1af67d-->
Lorsque la multiplicité géométrique est insuffisante, il n'existe pas de base propre. Quelle structure prend alors le relais ? Pour la suite de cet ouvrage, une conséquence importe avant tout : une valeur propre défective multiplie $\lambda^k$ par un polynôme en $k$. Sur le corps des nombres complexes, toute matrice carrée est semblable à une matrice diagonale par blocs construite à partir de *blocs de Jordan*

<!--en:3066d4b8-->
qui sont des blocs de taille $m\times m$ portant une unique valeur propre $\lambda$ tout le long de la diagonale et des $1$ sur la sur-diagonale située immédiatement au-dessus. Cette factorisation est la *forme normale de Jordan* :cite:`Horn.Johnson.2012`, que nous utilisons sans démonstration. D'après l':eqref:`eq_mdl-similar-charpoly`, elle possède les mêmes valeurs propres que la matrice initiale.

<!--en:a1e2deb3-->
Chaque bloc de Jordan fournit exactement un vecteur propre, à savoir son premier vecteur de base. La multiplicité géométrique de $\lambda$ est donc le nombre de blocs associés à $\lambda$, tandis que sa multiplicité algébrique est la somme de leurs tailles. En particulier, une matrice est diagonalisable si et seulement si tous ses blocs de Jordan sont de taille $1\times1$. Le cisaillement $\mathbf T$ de l':eqref:`eq_mdl-defective-shear` se réduit à l'unique bloc $\mathbf{J}_2(1)$.

<!--en:0f68a56c-->
Lorsqu'on l'applique de manière répétée, un bloc de Jordan ne se contente pas d'effectuer une homothétie. Écrivons $\mathbf{J}_m(\lambda)=\lambda\mathbf{I}+\mathbf{N}$, où $\mathbf{N}$ porte des $1$ juste au-dessus de la diagonale et des zéros partout ailleurs. Géométriquement, $\mathbf N$ agit comme un décalage envoyant chaque vecteur de base sur le précédent, de sorte que $\mathbf N^m=\mathbf 0$ (toute matrice dont une puissance s'annule est dite *nilpotente*). Comme $\mathbf{I}$ et $\mathbf{N}$ commutent, nous pouvons développer les puissances par la formule du binôme. Pour $m=2$, tous les termes au-delà des deux premiers contiennent $\mathbf{N}^2=\mathbf 0$, ce qui laisse

<!--en:3222bd81-->
À long terme, la valeur propre tranche toujours entre croissance et décroissance, mais elle est désormais multipliée par un polynôme en $k$ (de degré $m-1$ pour un bloc de taille $m\times m$). Lorsque $|\lambda|=1$, comme pour le cisaillement, les itérées dérivent linéairement. Lorsque $|\lambda|$ est légèrement inférieur à $1$, un phénomène plus surprenant se produit : le coefficient supérieur droit $k\lambda^{k-1}$ commence par croître, culmine vers $k\approx-1/\log|\lambda|$, et ne décroît vers zéro qu'ensuite. Pour $\lambda=0.99$, ce pic se situe vers $k\approx100$, où le coefficient atteint $100\cdot0.99^{99}\approx37$. Vérifions numériquement cette prédiction.

<!--en:3cd4939b-->
Toutes les valeurs propres de $\mathbf{J}$ valent $0.99$, et pourtant la norme de ses puissances grimpe jusqu'à environ $37$ en $k=100$ et vaut encore $27$ en $k=200$ avant que le facteur exponentiel $0.99^k$ ne prenne enfin le dessus. Les valeurs propres à elles seules ne nous avertissent pas de cette croissance transitoire, un phénomène sur lequel nous revenons à la :numref:`subsec_mdl-transient-growth`.

<!--en:fc74a323-->
Les blocs de Jordan représentent une première raison pour laquelle une matrice réelle peut être dépourvue de base propre réelle : elle manque tout simplement de vecteurs propres. La seconde raison est d'une tout autre nature : une matrice réelle peut ne posséder aucun vecteur propre réel dans un plan parce qu'elle *fait tourner* ce plan.

<!--en:d56e2042-->
### Valeurs propres complexes

<!--en:61406e46-->
Considérons la rotation plane d'angle $\theta$ (:numref:`subsec_mdl-orthogonal-matrices`),

<!--en:2218bb3a-->
Dès que $\theta$ n'est pas un multiple de $\pi$, $\mathbf{R}_\theta$ fait tourner tout vecteur réel non nul et ne laisse aucun vecteur propre réel. Son polynôme caractéristique $\lambda^2-2\cos\theta\,\lambda+1$ admet pour racines complexes conjuguées $\lambda=\cos\theta\pm i\sin\theta=e^{\pm i\theta}$. Ici, le module $|\lambda|=1$ traduit le fait que $\mathbf{R}_\theta$ préserve les longueurs, tandis que l'argument $\pm\theta$ encode l'angle de rotation.

<!--en:12b2c821-->
Examinons maintenant la matrice fil rouge $2\times2$ de ce chapitre, dont les coefficients ne laissent transparaître aucune rotation évidente :

<!--en:4c1e32b4-->
Son polynôme caractéristique est $\lambda^2-4\lambda+5$, dont les racines valent $\lambda=2\pm i=\sqrt5\,e^{\pm i\theta}$ avec $\theta=\arctan\tfrac12\approx26.6^\circ$. Pour trouver un vecteur propre associé à $2+i$, lisons la seconde ligne de $\mathbf A-(2+i)\mathbf I$, qui donne $-w_1+(1-i)w_2=0$. En posant $w_2=1$, il vient

<!--en:4709f305-->
Où se cache donc la rotation ? Prenons une matrice réelle quelconque $\mathbf{A}$ admettant un couple propre complexe $\mathbf{A}\mathbf{w}=\lambda\mathbf{w}$, avec $\lambda=a+ib$ et $b\neq0$, puis séparons parties réelle et imaginaire du vecteur propre en posant $\mathbf{w}=\mathbf{u}+i\mathbf{v}$. Développer $\mathbf{A}(\mathbf{u}+i\mathbf{v})=(a+ib)(\mathbf{u}+i\mathbf{v})$ et identifier les parties réelle et imaginaire donne

<!--en:28826672-->
Les deux images restent dans l'espace engendré $\operatorname{span}\{\mathbf{u},\mathbf{v}\}$, de sorte que ce sous-espace est stable par $\mathbf{A}$. De plus, il s'agit d'un véritable plan de dimension deux. En effet, si $\mathbf u$ et $\mathbf v$ étaient colinéaires, l'espace engendré se réduirait à une droite (non nulle puisque $\mathbf w\neq\mathbf 0$) envoyée dans elle-même, sur laquelle $\mathbf A$ agirait par multiplication par un scalaire réel $\mu$. Cela imposerait $\mathbf A\mathbf w=\mu\mathbf w$, rendant $\lambda=\mu$ réel en contradiction avec $b\neq0$. En rangeant $\mathbf{v}$ et $\mathbf{u}$ en colonnes de $\mathbf{B}=[\mathbf{v}\;\;\mathbf{u}]$, les deux identités s'écrivent $\mathbf{A}\mathbf{B}=\mathbf{B}\left(\begin{smallmatrix}a & -b\\ b & \phantom{-}a\end{smallmatrix}\right)$, ou de manière équivalente,

<!--en:d6afe2c1-->
Dans la base $(\mathbf v,\mathbf u)$ de son plan stable, $\mathbf{A}$ agit comme un bloc de similitude directe $r\mathbf R_\theta$ : elle multiplie les longueurs par le module $r$ et fait tourner de l'argument $\theta$. Comme ce calcul n'a utilisé que la relation $\mathbf A\mathbf w=\lambda\mathbf w$, ce bloc ne dépend ni de la norme ni de la phase choisies pour $\mathbf w$. La correspondance fonctionne également à l'envers : si l'on identifie $(x,y)\in\mathbb{R}^2$ au nombre complexe $x+iy$, ce bloc envoie $(x,y)$ sur $(ax-by,\,bx+ay)$, ce qui n'est autre que la multiplication complexe par $a+ib$.

<!--en:292387ad-->
Pour notre matrice fil rouge $\mathbf A$, nous avons $\mathbf B=\left(\begin{smallmatrix}-1&1\\0&1\end{smallmatrix}\right)$ et $\mathbf B^{-1}\mathbf A\mathbf B=\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$, qui dilate d'un facteur $\sqrt5$ et tourne de $26.6^\circ$. On pourrait s'attendre à ce que chaque itération allonge tout vecteur d'un facteur $\sqrt5\approx2.24$. Calculons ce bloc à partir du vecteur propre renvoyé par `eig` et suivons les longueurs effectives des itérées $\mathbf A^k(1,0)$.

<!--en:4d4942de-->
Quel que soit le vecteur propre choisi par `eig`, le bloc obtenu est $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$. Pourtant, les longueurs des vecteurs ne croissent *pas* d'un facteur régulier de $2.24$ à chaque pas. Le long de la trajectoire $(1,0)\to(1,-1)\to(-1,-4)\to(-9,-11)\to(-31,-24)$, les rapports de normes d'un pas au suivant oscillent entre environ $1.4$ et $3.5$. La raison en est que la mise à l'échelle n'est uniforme que dans les coordonnées $(\mathbf v,\mathbf u)$, lesquelles ne sont pas orthonormées. Revenues dans la base canonique, les itérées décrivent une spirale sortante le long d'ellipses allongées, accomplissant un tour complet tous les $2\pi/\theta\approx13.6$ pas environ. Seule la moyenne géométrique asymptotique $\|\mathbf A^k\mathbf x\|^{1/k}$ se stabilise à $\sqrt5$ (atteignant $2.25$ dès $k=20$). Le mouvement ne constitue une rotation rigide accompagnée d'une homothétie uniforme dans la base canonique que lorsque la matrice est *normale*, propriété que nous définissons à la :numref:`subsec_mdl-normal-matrices`.

<!--en:43b636e4-->
À un changement de base réel près, toute matrice carrée réelle est construite à partir des trois comportements élémentaires que nous venons de dégager, pris isolément ou combinés : étirement le long d'une droite, cisaillement au sein d'un bloc de Jordan, et rotation-homothétie dans un plan. Cette décomposition est appelée la *forme de Jordan réelle* :cite:`Horn.Johnson.2012`.

<!--en:0c27975a-->
## Matrices symétriques et formes quadratiques

<!--en:e72e701b-->
### Le théorème spectral

<!--en:17238fe8-->
Quelles matrices garantissent l'existence d'une base orthonormée de vecteurs propres réels ? La symétrie élimine simultanément les deux obstacles que nous venons de rencontrer : elle exclut aussi bien les valeurs propres complexes que tout déficit de vecteurs propres. La matrice symétrique $\mathbf S$ de la :numref:`sec_linear-algebra` illustre ce phénomène. Ses vecteurs propres unitaires $(1,1)/\sqrt2$ et $(1,-1)/\sqrt2$ sont perpendiculaires, ce qui donne

<!--en:f42cda1b-->
Comme la matrice des vecteurs propres $\mathbf V$ est orthogonale ($\mathbf V^\top\mathbf V=\mathbf I$), son inverse n'est autre que sa transposée. Le théorème spectral garantit qu'il en va de même pour *toute* matrice symétrique réelle. C'est le théorème central de ce chapitre : la définie positivité, le quotient de Rayleigh et l'ensemble de la :numref:`sec_mdl-svd-low-rank` reposent sur lui.

<!--en:87c242cf-->
**Théorème (théorème spectral).** *Toute matrice symétrique réelle $\mathbf{A}$ possède des valeurs propres réelles et une base orthonormée de vecteurs propres réels. De manière équivalente,*

<!--en:aa852b09-->
*où $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$ est réelle et $\mathbf{V}$ est orthogonale.*

<!--en:29312ef2-->
Nous démontrons ce résultat en trois étapes : premièrement, toute valeur propre est réelle ; deuxièmement, les vecteurs propres associés à des valeurs propres distinctes sont orthogonaux ; troisièmement, il existe toujours une base orthonormée complète de vecteurs propres. Pour les vecteurs complexes, nous utilisons le produit scalaire hermitien $\langle\mathbf x,\mathbf y\rangle=\mathbf x^*\mathbf y$, où $\mathbf x^*$ désigne la transposée conjuguée (ce qui se réduit au produit scalaire usuel sur les vecteurs réels). Le seul résultat extérieur auquel nous faisons appel est l'existence d'au moins une racine complexe pour le polynôme caractéristique (le théorème fondamental de l'algèbre), qui assure l'existence d'au moins un couple propre sur $\mathbb{C}$. Les parties (i) et (ii) ne prennent que deux lignes chacune ; l'essentiel du travail se concentre dans la partie (iii).

<!--en:2231843f-->
**Démonstration, partie (i) : les valeurs propres sont réelles.** Supposons que $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ avec $\mathbf{v}\neq\mathbf 0$, en autorisant provisoirement des coordonnées complexes. Comme $\mathbf{A}$ est réelle et symétrique, $\mathbf A^*=\mathbf A^\top=\mathbf A$, et par conséquent

<!--en:55fb82c3-->
Puisque $\mathbf{v}^*\mathbf{v}=\|\mathbf v\|^2>0$, nous pouvons diviser les deux membres par cette quantité pour obtenir $\lambda=\bar\lambda$ : la valeur propre est nécessairement réelle. On peut alors choisir son vecteur propre réel lui aussi, puisqu'il est solution du système linéaire homogène à coefficients réels $(\mathbf A-\lambda\mathbf I)\mathbf v=\mathbf 0$. $\blacksquare$

<!--en:7a35d955-->
**Démonstration, partie (ii) : les vecteurs propres associés à des valeurs propres distinctes sont orthogonaux.** Soient $\mathbf{A}\mathbf{u}=\lambda\mathbf{u}$ et $\mathbf{A}\mathbf{v}=\mu\mathbf{v}$ avec $\lambda\neq\mu$, où les deux valeurs propres et les deux vecteurs propres sont réels d'après la partie (i). En utilisant $\mathbf{A}=\mathbf{A}^\top$ pour faire passer $\mathbf{A}$ d'un côté à l'autre du produit scalaire,

<!--en:ef744ba9-->
Ainsi, $(\lambda-\mu)\langle\mathbf{u},\mathbf{v}\rangle=0$. Comme $\lambda\neq\mu$, on a nécessairement $\langle\mathbf{u},\mathbf{v}\rangle=0$. $\blacksquare$

<!--en:4ca5174c-->
**Démonstration, partie (iii) : une base propre orthonormée.** Nous raisonnons par récurrence sur $n$ ; pour $n=1$, l'assertion est immédiate. Pour $n>1$, la partie (i) fournit un couple propre réel $(\lambda_1,\mathbf{v}_1)$ vérifiant $\|\mathbf{v}_1\|=1$. Considérons le supplémentaire orthogonal $U=\mathbf{v}_1^{\perp}$, de dimension $(n-1)$. La symétrie garantit que $\mathbf{A}$ envoie $U$ dans lui-même : pour tout $\mathbf{x}\in U$,

<!--en:d5425b69-->
Choisissons une base orthonormée de $U$ et rangeons ses vecteurs en colonnes d'une matrice $\mathbf Q\in\mathbb R^{n\times(n-1)}$. Comme chaque colonne de $\mathbf A\mathbf Q$ appartient à $U$, nous pouvons écrire $\mathbf A\mathbf Q=\mathbf Q\mathbf C$, où $\mathbf C=\mathbf Q^\top\mathbf A\mathbf Q$ représente la restriction de $\mathbf A$ à $U$. Remarquons que $\mathbf C$ est symétrique, puisque $\mathbf C^\top=\mathbf Q^\top\mathbf A^\top\mathbf Q=\mathbf C$, et de taille $(n-1)\times(n-1)$. Par hypothèse de récurrence, $\mathbf C=\mathbf V'\boldsymbol\Lambda'\mathbf V'^\top$ pour une certaine matrice orthogonale $\mathbf V'$. Examinons à présent les colonnes de $\mathbf Q\mathbf V'$ : elles sont orthonormées car $(\mathbf Q\mathbf V')^\top\mathbf Q\mathbf V'=\mathbf V'^\top\mathbf V'=\mathbf I$ ; elles appartiennent à $U$, et sont donc orthogonales à $\mathbf v_1$ ; enfin, ce sont des vecteurs propres de $\mathbf A$, puisque $\mathbf A\mathbf Q\mathbf V'=\mathbf Q\mathbf C\mathbf V'=\mathbf Q\mathbf V'\boldsymbol\Lambda'$. Les adjoindre à $\mathbf v_1$ fournit la matrice orthogonale $\mathbf V=[\mathbf v_1\;\mathbf Q\mathbf V']$ vérifiant $\mathbf A\mathbf V=\mathbf V\boldsymbol\Lambda$. $\blacksquare$

<!--en:6d6fb659-->
Géométriquement, l':eqref:`eq_mdl-spectral` décompose toute application linéaire symétrique en trois opérations limpides. Tout d'abord, $\mathbf V^\top$ aligne les vecteurs propres orthonormés sur les axes de coordonnées, ce qui constitue une pure rotation, éventuellement combinée à une réflexion (pour $\mathbf S$ ci-dessus, $\det\mathbf V=-1$). Ensuite, $\boldsymbol\Lambda$ étire chaque axe de coordonnées selon sa valeur propre. Enfin, $\mathbf V$ ramène les axes à leur orientation initiale. Voilà démontré pour toute matrice symétrique ce qu'illustrait le panneau gauche de la :numref:`fig_mdl-la-eig-ellipse` sur l'exemple de $\mathbf S$.

<!--en:ae3d4ae4-->
Toute matrice $\mathbf A$, rectangulaire ou carrée, engendre une matrice symétrique $\mathbf A^\top\mathbf A$. Sa forme quadratique $\mathbf x^\top\mathbf A^\top\mathbf A\mathbf x=\|\mathbf A\mathbf x\|^2$ ne peut jamais être strictement négative : c'est une propriété que nous allons maintenant nommer, caractériser et exploiter.

<!--en:8a59a4a6-->
### Définie positivité

<!--en:f45197f6-->
La forme quadratique $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ peut-elle devenir strictement négative ? À elle seule, cette question détermine si un point critique d'une surface de perte est un minimum, si une matrice est une matrice de covariance valide et si un problème de moindres carrés admet une solution unique. Une matrice symétrique $\mathbf{A}$ est dite *semi-définie positive* (SDP), ce que l'on note $\mathbf{A}\succeq0$, si

<!--en:3cbccb37-->
et *définie positive* (DP), ce que l'on note $\mathbf{A}\succ0$, si l'inégalité est stricte pour tout vecteur non nul $\mathbf{x}$. Par exemple, $\mathbf x^\top\mathbf S\mathbf x=2x_1^2+2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1+x_2)^2$ est strictement positif dès que $\mathbf x\neq\mathbf 0$, d'où $\mathbf S\succ0$, tandis que $\left(\begin{smallmatrix}1&0\\0&-1\end{smallmatrix}\right)$ n'est ni définie positive ni semi-définie positive puisque $\mathbf e_2$ donne $-1$. Mettre sous forme canonique à la main devient vite impraticable en dimension supérieure, mais les valeurs propres tranchent nettement la question pour toute matrice symétrique.

<!--en:159f020a-->
**Proposition (caractère défini d'après les valeurs propres).** *Pour toute matrice symétrique $\mathbf{A}$,*

<!--en:0dbf8bc1-->
**Démonstration.** Appliquons le théorème spectral pour écrire $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$, et passons dans les coordonnées des vecteurs propres en posant $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$, changement de base orthogonal qui préserve les longueurs. Il vient alors

<!--en:fa60b274-->
Dans la base de vecteurs propres, la forme quadratique se réduit à une somme pondérée de carrés dont les poids sont les valeurs propres. Si tous les $\lambda_i\ge0$, cette somme est manifestement positive ou nulle. Réciproquement, évaluer en $\mathbf{x}=\mathbf{v}_j$ donne $\mathbf y=\mathbf e_j$ et $\mathbf{v}_j^\top\mathbf{A}\mathbf{v}_j=\lambda_j$, ce qui impose $\lambda_j\ge0$. Le cas défini positif s'établit par le même raisonnement avec des inégalités strictes, puisque $\mathbf y\neq\mathbf 0$ dès que $\mathbf x\neq\mathbf 0$. $\blacksquare$

<!--en:a8965fb8-->
Vérifions l':eqref:`eq_mdl-quadform` sur $\mathbf S$ pour $\mathbf x=\mathbf e_1$ : les coordonnées propres valent $\mathbf y=\mathbf V^\top\mathbf e_1=(1/\sqrt2,1/\sqrt2)$, et la somme pondérée donne $3\cdot\tfrac12+1\cdot\tfrac12=2$, ce qui retrouve bien $\mathbf e_1^\top\mathbf S\mathbf e_1=s_{11}$. Trois conséquences expliquent l'essentiel des apparitions de la définie positivité en apprentissage profond :

<!--en:bfdc9812-->
* **Définie positive implique inversible.** Si $\mathbf{A}\succ0$ et $\mathbf{A}\mathbf{x}=\mathbf 0$, alors $\mathbf{x}^\top\mathbf{A}\mathbf{x}=0$, ce qui impose $\mathbf{x}=\mathbf 0$.

<!--en:68167778-->
* **Les matrices de Gram et de covariance sont semi-définies positives.** Pour toute matrice $\mathbf{X}$, on a $\mathbf{x}^\top\mathbf{X}^\top\mathbf{X}\mathbf{x}=\|\mathbf{X}\mathbf{x}\|^2\ge0$, d'où $\mathbf X^\top\mathbf X\succeq0$. Cette matrice est définie positive si et seulement si $\mathbf{X}$ est de plein rang en colonnes (de sorte que $\mathbf{X}\mathbf{x}=\mathbf 0$ entraîne $\mathbf{x}=\mathbf 0$). Comme la covariance empirique de données centrées est une matrice de Gram divisée par le nombre d'exemples, elle est toujours semi-définie positive.

<!--en:0919117f-->
* **Une hessienne définie positive garantit un minimum local strict.** Supposons $f$ deux fois continûment dérivable avec $\nabla f(\mathbf x^*)=\mathbf 0$, et sa hessienne $\nabla^2 f(\mathbf x^*)$ (la matrice symétrique des dérivées partielles secondes) définie positive. Pour tout petit déplacement $\boldsymbol\delta$, le développement de Taylor à l'ordre deux (:numref:`subsec_mdl-second-order-taylor`) s'écrit $f(\mathbf x^*+\boldsymbol\delta)=f(\mathbf x^*)+\tfrac12\boldsymbol\delta^\top\nabla^2 f(\mathbf x^*)\boldsymbol\delta+o(\|\boldsymbol\delta\|^2)$. D'après l':eqref:`eq_mdl-quadform`, le terme quadratique est minoré par $\tfrac12\lambda_{\min}\|\boldsymbol\delta\|^2>0$, de sorte que $\mathbf x^*$ est un minimum local strict. Notons que cette condition est suffisante mais non nécessaire : $f(x)=x^4$ admet un minimum strict en $0$ bien que sa dérivée seconde y soit égale à $0$.

<!--en:c565d01d-->
La définie positivité se prête également à un test algorithmique rapide, la *factorisation de Cholesky* : $\mathbf{A}\succ0$ si et seulement si $\mathbf{A}=\mathbf{L}\mathbf{L}^\top$ pour une matrice triangulaire inférieure $\mathbf{L}$ à coefficients diagonaux strictement positifs. Un sens est immédiat : une telle matrice $\mathbf{L}$ est inversible, d'où $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\|\mathbf{L}^\top\mathbf{x}\|^2>0$ pour tout vecteur non nul $\mathbf{x}$. Tenter une factorisation de Cholesky constitue la méthode numérique standard pour tester si une matrice est définie positive, et son coût est nettement inférieur au calcul de toutes les valeurs propres. En prime, ce même facteur $\mathbf{L}$ transforme des échantillons gaussiens centrés réduits indépendants $\mathbf z$ en échantillons $\mathbf L\mathbf z$ de covariance $\mathbf L\mathbf L^\top=\mathbf A$.

<!--en:11c70960-->
Géométriquement, le signe des valeurs propres dicte la forme de la surface $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ (:numref:`fig_mdl-la-psd`) : une cuvette lorsque toutes les valeurs propres sont strictement positives, une gouttière plate le long de toute direction associée à une valeur propre nulle, et une selle (ou col) lorsque les signes sont mêlés.

<!--en:0c0093ad-->
![La surface de la forme quadratique $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ pour trois matrices diagonales tire sa géométrie du signe des valeurs propres : une cuvette lorsque tous les $\lambda_i>0$ (définie positive), une gouttière lorsqu'un $\lambda_i=0$ (semi-définie positive) et un col lorsque les signes sont opposés (indéfinie).](../img/mdl-la-psd.svg)

<!--en:25f08722-->
Nous pouvons observer directement la condition de rang des matrices de Gram sur leurs valeurs propres. Ci-dessous, nous comparons une matrice haute $\mathbf{X}$ à colonnes linéairement indépendantes, dont la matrice $\mathbf X^\top\mathbf X$ doit être définie positive, à une matrice dont la seconde colonne est le double de la première, qui doit produire une matrice semi-définie positive possédant une valeur propre nulle.

<!--en:c1ef47ea-->
Les deux valeurs propres sont strictement positives dans le cas de plein rang. Lorsque les colonnes sont liées, l'une des deux tombe à zéro : la forme quadratique s'annule le long de $(2,-1)$, précisément la direction que $\mathbf X$ envoie sur zéro.

<!--en:9b214841-->
### Le quotient de Rayleigh

<!--en:9880eb1d-->
L'identité de l':eqref:`eq_mdl-quadform` fait bien plus que tester des signes : elle caractérise la plus grande et la plus petite valeur propre comme solutions de problèmes d'optimisation. Pour une matrice symétrique $\mathbf{A}$, définissons le *quotient de Rayleigh*

<!--en:e0393cc2-->
Il mesure la valeur de la forme quadratique par unité de longueur au carré, et dès que $\mathbf{x}$ est un vecteur propre, $R(\mathbf{x})$ coïncide avec la valeur propre correspondante. Dans toute cette sous-section, nous ordonnons les valeurs propres par valeur algébrique décroissante, $\lambda_1\ge\cdots\ge\lambda_n$, et non en module.

<!--en:b3fc5281-->
**Proposition (Rayleigh).** *Pour toute matrice symétrique $\mathbf{A}$ de valeurs propres $\lambda_1\ge\cdots\ge\lambda_n$,*

<!--en:5bc1af9b-->
*le maximum et le minimum étant atteints aux vecteurs propres correspondants.*

<!--en:0b420877-->
**Démonstration.** Multiplier $\mathbf{x}$ par un scalaire non nul laisse $R(\mathbf{x})$ invariant ; nous pouvons donc nous restreindre aux vecteurs unitaires. Poser $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ préserve la norme ($\|\mathbf y\|=\|\mathbf x\|=1$) et transforme l':eqref:`eq_mdl-quadform` en $R(\mathbf x)=\sum_i\lambda_i y_i^2$. Il s'agit d'une moyenne pondérée des valeurs propres, affectées de poids positifs ou nuls $y_i^2$ de somme $1$. Toute moyenne pondérée est comprise entre la plus petite et la plus grande des valeurs moyennées, d'où $\lambda_n\le R(\mathbf x)\le\lambda_1$. Concentrer tout le poids sur une seule coordonnée, en $\mathbf x=\mathbf v_1$ ou en $\mathbf x=\mathbf v_n$, atteint chacune des deux bornes. $\blacksquare$

<!--en:34f6061a-->
Pour notre matrice symétrique filée $\mathbf S$, cela nous indique que $R(\mathbf x)$ décrit l'intervalle $[1,3]$, atteignant son maximum le long du vecteur propre à $45^\circ$ et son minimum le long du vecteur propre à $135^\circ$. Toute direction intermédiaire mélange les valeurs propres $1$ et $3$ au prorata des carrés de ses coordonnées propres.

<!--en:9fcb735f-->
Optimiser sur des sous-espaces permet de retrouver également toutes les valeurs propres intermédiaires : le *théorème de Courant-Fischer* affirme que $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$, soit le plus grand quotient de Rayleigh garanti parmi tous les sous-espaces $U$ de dimension $j$ (l'exercice :exref:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`d détaille les étapes de la démonstration).

<!--en:77548198-->
Deux applications des valeurs propres extrêmes reviennent tout au long de ce livre. Premièrement, pour une matrice quelconque $\mathbf A$, le plus grand quotient de Rayleigh de $\mathbf A^\top\mathbf A$ vaut $\max_{\mathbf x\neq\mathbf 0}\|\mathbf A\mathbf x\|^2/\|\mathbf x\|^2$, soit le carré du plus grand facteur d'allongement que $\mathbf A$ puisse imprimer à un vecteur. Deuxièmement, considérons la descente de gradient sur une fonction quadratique strictement convexe $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf A\mathbf x$ avec $\mathbf A\succ0$, dont la mise à jour s'écrit $\mathbf x\leftarrow(\mathbf I-\eta\mathbf A)\mathbf x$. D'après l':eqref:`eq_mdl-eig-power-expansion`, chaque coordonnée propre est multipliée par $1-\eta\lambda_i$ à chaque pas, de sorte que l'itération converge depuis tout point initial si et seulement si $|1-\eta\lambda_i|<1$ pour tout $i$, c'est-à-dire $0<\eta<2/\lambda_{\max}$. La plus grande valeur propre plafonne ainsi le pas d'apprentissage (c'est la constante de régularité $L$ de la :numref:`sec_mdl-gradient-based-optimization`), tandis que pour des pas $\eta\le1/\lambda_{\max}$, la plus petite valeur propre dicte le taux de contraction le plus lent, $1-\eta\lambda_{\min}$. Leur rapport $\lambda_{\max}/\lambda_{\min}$ est le nombre de conditionnement de $\mathbf A$, que la :numref:`subsec_mdl-condition-number` généralise à des matrices quelconques.

<!--en:5f778ebe-->
### Covariance empirique et loi de Marchenko-Pastur

<!--en:1a59b3bd-->
Lorsque nous cherchons une structure dans des données de grande dimension, nous examinons les plus grandes valeurs propres de la matrice de covariance empirique. Pour juger quelles valeurs propres sont véritablement grandes, il nous faut toutefois un point de comparaison : à quoi ressemblent les valeurs propres lorsque les données ne recèlent aucune structure ? Supposons que nous tirions $n$ échantillons de pur bruit en dimension $d$, à coordonnées indépendantes de moyenne $0$ et de variance $1$ (de sorte que la vraie covariance est $\mathbf I$), et que nous les empilions en lignes d'une matrice $\mathbf X\in\mathbb R^{n\times d}$. Les valeurs propres de la covariance empirique $\mathbf C=\tfrac1n\mathbf X^\top\mathbf X$ se regroupent-elles au voisinage de $1$ ? Pour tout vecteur unitaire $\mathbf w$, le quotient de Rayleigh $\mathbf w^\top\mathbf C\mathbf w$ est la variance empirique des données projetées sur $\mathbf w$. Les valeurs propres extrêmes de $\mathbf C$ sont donc les variances empiriques observées le long des directions de plus forte et de plus faible variabilité, c'est-à-dire les quantités mêmes que l'analyse en composantes principales interprète comme de la structure (:numref:`subsec_mdl-pca`).

<!--en:7d4bb3e7-->
De façon surprenante, elles ne se concentrent *pas* autour de $1$. Faisons tendre $d,n\to\infty$ en maintenant fixe le *rapport de forme* $c=d/n\le1$. L'histogramme des valeurs propres de $\mathbf C$ converge alors vers une densité déterministe portée par l'intervalle

<!--en:76069afe-->
appelé *spectre de masse de Marchenko-Pastur* (Marchenko-Pastur bulk) :cite:`Marchenko.Pastur.1967`, et pourvu que le bruit admette un moment d'ordre quatre fini, les valeurs propres extrêmes convergent exactement vers les bords de cet intervalle. Lorsque $c>1$, la matrice $\mathbf C$ est de rang au plus $n<d$, de sorte qu'au moins $d-n$ valeurs propres sont identiquement nulles en sus de ce spectre continu. Même avec quatre exemples par dimension ($c=1/4$), les valeurs propres d'un pur bruit s'étalent sur tout l'intervalle $[0.25,2.25]$ : la variance empirique dans la direction aléatoire la plus fluctuante dépasse le double de la vraie variance, tandis que dans la plus calme elle n'en vaut qu'un quart. Dès $n=4000$ et $d=1000$, cette limite asymptotique est déjà d'une précision saisissante. Vérifions-le.

<!--en:96dd23cd-->
À chaque exécution, la plus petite et la plus grande valeur propre tombent à quelques centièmes des bornes théoriques $0.25$ et $2.25$. Toute valeur propre située à l'intérieur de cet intervalle est indiscernable d'un pur bruit ; seule une valeur propre se détachant nettement au-dessus du bord supérieur témoigne d'une véritable structure. L'exercice :exref:`ex_mdl-eigendecomposition-spiked-covariance` étudie l'intensité minimale qu'un signal doit atteindre pour que sa valeur propre s'échappe de ce spectre de bruit.

<!--en:293d28b6-->
Tout au long de cette section, nous avons tenu deux hypothèses pour acquises : que nous savons effectivement calculer les valeurs propres d'une matrice, et que ces valeurs propres décrivent le comportement de ses puissances au bout de quelques itérations aussi fidèlement qu'à long terme. Pour les grandes matrices comme pour les matrices éloignées de la symétrie, aucune de ces deux hypothèses n'est garantie. La :numref:`sec_mdl-spectra-in-practice` aborde l'une et l'autre.

<!--en:30ac03ff-->
## Résumé

<!--en:fbf997b0-->
Dans les coordonnées des vecteurs propres, une matrice diagonalisable agit comme une liste de scalaires, $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$, ce qui éclaire l'application répétée d'une matrice dans les chaînes de Markov, les réseaux linéaires profonds et la descente de gradient sur des formes quadratiques. Il existe une base complète de vecteurs propres sur $\mathbb C$ si et seulement si la multiplicité géométrique de chaque valeur propre est égale à sa multiplicité algébrique ; dans le cas contraire, des blocs de Jordan introduisent des facteurs polynomiaux en $k$ susceptibles de provoquer une croissance transitoire, tandis que les paires de valeurs propres complexes conjuguées correspondent à une rotation combinée à une homothétie dans un plan stable. Les matrices symétriques réelles échappent à ces deux écueils : elles possèdent toujours des valeurs propres réelles et une base propre orthonormée. Leurs formes quadratiques deviennent des sommes pondérées de carrés, de sorte que le signe des valeurs propres détermine la définie positivité et que les valeurs propres extrêmes coïncident avec les bornes du quotient de Rayleigh. Enfin, les valeurs propres de la covariance empirique d'un pur bruit s'étalent sur l'intervalle de Marchenko-Pastur, ce qui signifie que seules les valeurs propres dépassant le bord supérieur de ce spectre révèlent une structure réelle.

<!--en:2294243a-->
## Exercices

<!--en:bd59a684-->
1. **Trace, déterminant et définie positivité.** Les identités de l':eqref:`eq_mdl-det-eig` et de l':eqref:`eq_mdl-tr-eig` déterminent les deux valeurs propres d'une matrice $2\times2$ par leur somme et leur produit.
    1. Déterminez les valeurs propres de $\left(\begin{smallmatrix}4&1\\1&4\end{smallmatrix}\right)$ à partir de sa seule trace et de son seul déterminant, sans former le polynôme caractéristique. Trouvez ensuite ses vecteurs propres. Procédez de même pour la matrice $\mathbf P$ de l'internaute, de trace $5/4$ et de déterminant $1/4$.
    1. Montrez qu'une matrice symétrique $2\times2$ est définie positive si et seulement si sa trace et son déterminant sont tous deux strictement positifs. Quelles conditions de signe sur la trace et le déterminant caractérisent la semi-définie positivité ?
    1. Chacune des matrices $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$, $\left(\begin{smallmatrix}1&2\\2&1\end{smallmatrix}\right)$ et $\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ est la hessienne de la forme quadratique $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ en son point critique $\mathbf{0}$. À l'aide de la question (b), décidez pour chaque fonction $f$ si l'origine est un minimum strict, un minimum non strict ou un point selle. Pour le point selle, indiquez une direction le long de laquelle $f$ décroît.
    1. Montrez que le facteur de Cholesky $\mathbf{L}$ de $\left(\begin{smallmatrix}a&b\\b&c\end{smallmatrix}\right)$ a pour coefficients diagonaux $\sqrt a$ et $\sqrt{(ac-b^2)/a}$. Pourquoi les conditions d'existence d'un facteur à diagonale strictement positive coïncident-elles avec le critère de la question (b) ?
   :exlabel:`ex_mdl-eigendecomposition-trace-determinant`

<!--en:3db8ce94-->
1. **Rang et valeurs propres nulles.** Cette section a montré que le rang d'une matrice diagonalisable est égal au nombre de ses valeurs propres non nulles, comptées avec multiplicité.
    1. Déterminez le rang et les valeurs propres de $\mathbf{N}=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$. Quelle étape du raisonnement valable pour les matrices diagonalisables tombe en défaut pour $\mathbf{N}$ ?
    1. Notez $g_0$ la multiplicité géométrique de la valeur propre $0$ d'une matrice $\mathbf{A}$ de taille $n\times n$, en posant $g_0=0$ lorsque $0$ n'est pas valeur propre. Montrez que $\operatorname{rank}\mathbf{A}=n-g_0$ pour toute matrice carrée. Déduisez-en que le rang est supérieur ou égal au nombre de valeurs propres non nulles comptées avec leur multiplicité algébrique, avec égalité si et seulement si la valeur propre $0$ n'est pas défective.
    1. Les *valeurs singulières* d'une matrice sont définies par $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$, racines carrées des valeurs propres de la matrice semi-définie positive $\mathbf A^\top\mathbf A$. Déterminez les valeurs singulières de $\mathbf{N}$ ainsi que celles du bloc de Jordan $\mathbf{J}_m(0)$ de la :numref:`subsec_mdl-jordan`. Comparez le nombre de valeurs singulières non nulles au rang et au nombre de valeurs propres non nulles.
   :exlabel:`ex_mdl-eigendecomposition-rank-zero-eigenvalues`

<!--en:5aa1e4c1-->
1. **La matrice de centrage.** Soit $\mathbf{1}\in\mathbb{R}^n$ le vecteur dont toutes les coordonnées valent un, et soit $\mathbf{H}=\mathbf{I}-\tfrac1n\mathbf{1}\mathbf{1}^\top$.
    1. Montrez que $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ est semi-définie positive en écrivant $\mathbf{x}^\top(n\mathbf{I}-\mathbf{1}\mathbf{1}^\top)\mathbf{x}$ comme somme de carrés des différences $x_i-x_j$. Déterminez ensuite toutes les valeurs propres de $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ ainsi que leurs vecteurs propres.
    1. Montrez que $\mathbf{H}$ est symétrique et vérifie $\mathbf{H}^2=\mathbf{H}$, puis déduisez-en ses valeurs propres et son rang à partir de la question (a).
    1. Supposez que les lignes de $\mathbf{X}\in\mathbb{R}^{n\times d}$ représentent $n$ exemples. Retrancher la moyenne empirique à chaque ligne donne $\mathbf{H}\mathbf{X}$, de sorte que la covariance empirique s'écrit $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{H}\mathbf{X}$. Montrez que $\mathbf{C}\succeq0$ et que $\operatorname{rank}\mathbf{C}\le n-1$. Combien de valeurs propres nulles possède au minimum la covariance empirique de plongements de dimension $512$ calculée sur un mini-lot de $256$ exemples ? C'est le régime $c=d/n>1$ de la :numref:`subsec_mdl-sample-covariance-mp`. Quelles opérations sur $\mathbf{C}$ cela interdit-il ?

   *Adapté de Gilbert Strang, [MIT 18.065 Problem Sets](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/cd4c57b7e61b8ca9fdd3511a30aca052_MIT18_065S18PSets.pdf), problèmes du cours 13, problème 4.*
   :exlabel:`ex_mdl-eigendecomposition-centering-matrix`

<!--en:be95b9c1-->
1. [code] **Exactitude des valeurs propres calculées.** ● L'algorithme sous-jacent à `np.linalg.eigvals` est rétro-stable : il renvoie les valeurs propres exactes d'une matrice perturbée $\mathbf{A}+\mathbf{E}$ telle que $\|\mathbf{E}\|_2$ soit de l'ordre de $\epsilon_{\textrm{mach}}\|\mathbf{A}\|_2$, où $\epsilon_{\textrm{mach}}\approx2.2\times10^{-16}$ en double précision :cite:`Golub.Van-Loan.1996`. Or une petite perturbation peut déplacer une valeur propre défective d'une puissance fractionnaire de $\varepsilon$.
    1. Soient $\mathbf{e}_1,\ldots,\mathbf{e}_m$ les vecteurs de la base canonique. Montrez que $\mathbf{J}_m(\lambda)+\varepsilon\,\mathbf{e}_m\mathbf{e}_1^\top$, qui place $\varepsilon$ dans le coin inférieur gauche du bloc de Jordan, a pour valeurs propres $\lambda+\varepsilon^{1/m}\omega$, où $\omega$ décrit les racines $m$-ièmes de l'unité.
    1. Pour $m=1,\ldots,4$, formez $\mathbf{Q}\mathbf{J}_m(2)\mathbf{Q}^\top$ à l'aide d'une matrice orthogonale $\mathbf{Q}$ issue de la factorisation QR d'une matrice gaussienne, et relevez la médiane sur $20$ tirages de $\max_i|\hat\lambda_i-2|$ pour les valeurs propres calculées $\hat\lambda_i$. Comparez cette médiane à $\epsilon_{\textrm{mach}}^{1/m}$. Répétez l'expérience avec la matrice symétrique $\mathbf{Q}(2\mathbf{I})\mathbf{Q}^\top$.
    1. Soient $\mathbf{A}$ et $\mathbf{E}$ deux matrices symétriques. Utilisez la proposition sur le quotient de Rayleigh de la :numref:`subsec_mdl-rayleigh` pour montrer que $\lambda_{\max}(\mathbf{A}+\mathbf{E})\le\lambda_{\max}(\mathbf{A})+\|\mathbf{E}\|_2$ et $\lambda_{\min}(\mathbf{A}+\mathbf{E})\ge\lambda_{\min}(\mathbf{A})-\|\mathbf{E}\|_2$. Comment cela explique-t-il le résultat obtenu dans le cas symétrique en (b) ?
    1. Démontrez le théorème de Courant-Fischer $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$ pour une matrice symétrique $\mathbf A$ de valeurs propres $\lambda_1\ge\cdots\ge\lambda_n$. Pour la majoration, intersectez $U$ avec l'espace engendré $\operatorname{span}(\mathbf v_j,\ldots,\mathbf v_n)$, qui est de dimension $n-j+1$, de sorte que l'intersection contient au moins une droite ; pour la minoration, prenez $U=\operatorname{span}(\mathbf v_1,\ldots,\mathbf v_j)$. Déduisez-en l'inégalité de Weyl $|\lambda_j(\mathbf A+\mathbf E)-\lambda_j(\mathbf A)|\le\|\mathbf E\|_2$ pour tout $j$, qui généralise la question (c) à toutes les valeurs propres.
   :exlabel:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`

<!--en:cb98fd12-->
1. [code] **Pics émergeant du spectre de bruit.** ● La :numref:`subsec_mdl-sample-covariance-mp` interprète l'intervalle de Marchenko-Pastur comme la plage des valeurs propres d'un pur bruit. Supposez à présent que les données recèlent une vraie direction privilégiée : les $n$ échantillons ont des coordonnées gaussiennes indépendantes de variance $1$, à l'exception de la première coordonnée, dont la variance vaut $1+\beta$. Lorsque $n\to\infty$ à rapport $c=d/n$ fixé, :citet:`Baik.Silverstein.2006` montrent que la plus grande valeur propre de $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{X}$ converge vers

   $$
   \lambda_{\max}\to\begin{cases}(1+\sqrt c)^2, & \beta\le\sqrt c,\\
   (1+\beta)\left(1+c/\beta\right), & \beta>\sqrt c.\end{cases}
   $$

    1. Pour $n=2000$ et $d=500$, calculez la plus grande valeur propre de $\mathbf{C}$ pour $\beta\in\{0,0.3,0.5,0.7,1,2\}$, moyennée sur cinq tirages, et comparez-la à la valeur prédite.
    1. Fixez $d=500$ et $\beta=0.4$. Utilisez la formule pour déterminer la taille d'échantillon $n$ au-delà de laquelle la plus grande valeur propre s'échappe de l'intervalle de bruit. Faites ensuite croître la taille d'échantillon selon $n\in\{500,1000,2000,4000,8000\}$, et comparez la plus grande valeur propre au bord supérieur du spectre de bruit, à la prédiction asymptotique ainsi qu'à la plus grande valeur propre obtenue pour $\beta=0$ au même $n$. Pourquoi la séparation reste-t-elle difficile à discerner en $n=4000$ ?
    1. Un praticien conserve les composantes principales dont la valeur propre dépasse le bord supérieur de Marchenko-Pastur. Quelle variance minimale une direction doit-elle présenter lorsque $c=1/4$ pour être retenue ? Combien d'exemples par dimension faut-il pour détecter une direction dont la variance excède celle des autres de $10\%$ ?
   :exlabel:`ex_mdl-eigendecomposition-spiked-covariance`

<!--en:74216e99-->
[Discussions](https://d2l.discourse.group/t/411)

<!--en:91071da4-->
[Discussions](https://d2l.discourse.group/t/1086)

<!--en:d25e7816-->
[Discussions](https://d2l.discourse.group/t/1087)

<!--en:d25e7816-2-->
[Discussions](https://d2l.discourse.group/t/1087)

<!--en:0ad021f7-->
Décompositions spectrales<br>**vecteurs propres · diagonalisation et puissances matricielles · spectres défectifs et complexes · théorème spectral · formes quadratiques**

<!--en:07e092c7-->
::: {.slide title="Applications matricielles répétées : où atterrit P⁵⁰ ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:51515f10-->
- **Applications linéaires itérées en apprentissage automatique :** les réseaux linéaires profonds appliquent $\mathbf{W}^{50}\mathbf{x}$, la descente de gradient sur une forme quadratique fait évoluer l'erreur selon $(\mathbf{I} - \eta\mathbf{H})^k$, et les chaînes de Markov itèrent des matrices de transition $\mathbf{p}_{k+1} = \mathbf{P}\mathbf{p}_k$.

<!--en:b931c8b8-->
- **Internaute aléatoire sur deux pages :** depuis la page 1, cliquer vers la page 1 ou 2 avec probabilité $1/2$ chacune ; depuis la page 2, revenir en 1 avec probabilité $1/4$ ou rester avec probabilité $3/4$ :
  $$\mathbf{P} = \begin{bmatrix}1/2 & 1/4 \\ 1/2 & 3/4\end{bmatrix}$$

<!--en:a5bc4ceb-->
- **Stabilisation rapide :** en partant de $\mathbf{p}_0 = (1, 0)$, les itérées évoluent selon $(0.5, 0.5)$ $\to$ $(0.375, 0.625)$ $\to$ $(0.344, 0.656)$. Les vecteurs propres expliquent à la fois la limite et la vitesse exacte de convergence.

<!--en:d1b9821f-->
::: {.slide title="Vecteurs propres : les directions qu'une matrice se contente d'étirer"}

<!--en:55623f5d-->
[Définition fondamentale]{.kicker}

<!--en:16d1c86a-->
- **Équation aux éléments propres ($\mathbf{v} \neq \mathbf{0}$) :** un vecteur non nul $\mathbf{v}$ est un *vecteur propre* de $\mathbf{A}$ associé à la *valeur propre* $\lambda$ si $\mathbf{A}$ agit sur $\mathbf{v}$ comme une simple multiplication scalaire :
  $$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$$

<!--en:5700a82a-->
- **Couples propres de la matrice de l'internaute :** $\mathbf{P}(1, 2) = 1\cdot(1, 2)$ (direction stationnaire, $\lambda_1 = 1$) et $\mathbf{P}(1, -1) = \tfrac{1}{4}(1, -1)$ (direction d'erreur amortie, $\lambda_2 = 1/4$).

<!--en:66b1f7ef-->
- **Directions sans rotation face aux axes d'étirement maximal :** les vecteurs propres repèrent les directions qui *ne tournent pas* ; ils s'alignent sur les axes de l'ellipse image du cercle unité pour les matrices symétriques, mais pas en général.

<!--en:fc67d781-->
::: {.slide title="Déterminer les valeurs propres via det(A − λI) = 0"}

<!--en:a7d96a6e-->
[Polynôme caractéristique]{.kicker}

<!--en:9220199f-->
- **Condition de singularité :** réécrire $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ sous la forme $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$ montre qu'il existe un vecteur propre non nul $\mathbf{v}$ si et seulement si $\mathbf{A} - \lambda\mathbf{I}$ est singulière :
  $$p(\lambda) = \det(\mathbf{A} - \lambda\mathbf{I}) = 0$$

<!--en:9ed3f91b-->
- **Calcul sur la matrice $2 \times 2$ de l'internaute :** $\det(\mathbf{P} - \lambda\mathbf{I}) = (\tfrac{1}{2}-\lambda)(\tfrac{3}{4}-\lambda) - \tfrac{1}{8} = \lambda^2 - \tfrac{5}{4}\lambda + \tfrac{1}{4} = (\lambda - 1)(\lambda - \tfrac{1}{4})$, d'où les racines $\lambda_1 = 1$ et $\lambda_2 = 1/4$.

<!--en:7a873051-->
- **Résolution des sous-espaces propres :** reporter $\lambda_1 = 1$ dans $(\mathbf{P} - \mathbf{I})\mathbf{v} = \mathbf{0}$ donne $-\tfrac{1}{2}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_1 = (1, 2)$ ; reporter $\lambda_2 = 1/4$ donne $\tfrac{1}{4}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_2 = (1, -1)$.

<!--en:5c8470bc-->
::: {.slide title="Comment les bibliothèques calculent les valeurs propres en pratique"}

<!--en:6b28b2b8-->
[Solveurs spectraux numériques]{.kicker}

<!--en:dc9d14ac-->
- **Ne jamais résoudre $p(\lambda) = 0$ directement :** pour $n \ge 5$, aucune formule par radicaux n'existe, et les racines d'un polynôme présentent une sensibilité catastrophique aux erreurs d'arrondi sur ses coefficients.

<!--en:827cdce7-->
- **Similitudes orthogonales itérées (QR / Schur) :** les solveurs appliquent $\mathbf{A}_{k+1} = \mathbf{Q}_k^\top\mathbf{A}_k\mathbf{Q}_k$ afin d'annuler progressivement les termes sous-diagonaux tout en préservant les valeurs propres.

<!--en:b023b24c-->
- **Lecture triangulaire :** une fois sous forme triangulaire supérieure, $\det(\mathbf{U} - \lambda\mathbf{I}) = \prod_i (u_{ii} - \lambda)$ affiche toutes les valeurs propres sur la diagonale.

<!--en:91f67ff8-->
::: {.slide title="La diagonalisation ramène les puissances matricielles à des scalaires"}

<!--en:68039e91-->
[Diagonalisation]{.kicker}

<!--en:75bae96a-->
- **Factorisation dans une base propre ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$) :** empiler $n$ vecteurs propres indépendants en colonnes de $\mathbf{V}$ donne $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$.

<!--en:b4aabba2-->
- **Télescopage des puissances :** les facteurs internes $\mathbf{V}^{-1}\mathbf{V} = \mathbf{I}$ se simplifient dans $\mathbf{A}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}$, d'où $\mathbf{A}^k\mathbf{x} = \sum_{i=1}^n c_i\lambda_i^k\mathbf{v}_i$ ($\mathbf{c} = \mathbf{V}^{-1}\mathbf{x}$).

<!--en:c67927b8-->
- **Forme explicite pour l'internaute :** $\mathbf{p}_k = \tfrac{1}{3}(1, 2) + \tfrac{2}{3}(\tfrac{1}{4})^k(1, -1) \to (1/3, 2/3)$, l'erreur étant divisée par $4$ à chaque clic.

<!--en:dd43fd2c-->
::: {.slide title="Vérifier le développement spectral sous forme explicite"}

<!--en:5efedb90-->
[Diagonalisation en code]{.kicker}

<!--en:4b09123a-->
Cinquante produits matriciels $\mathbf{P}^{50}\mathbf{p}_0$ et la formule par puissances scalaires $\sum_i c_i \lambda_i^{50}\mathbf{v}_i$ coïncident à la précision machine, les erreurs consécutives étant divisées par $4$ à chaque pas :

<!--en:e940118e-->
**Fonctions générales de matrices :** exactement la même recette dans la base propre définit l'inverse $\mathbf{A}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^{-1}\mathbf{V}^{-1}$ (lorsque tous les $\lambda_i \neq 0$) ainsi que l'exponentielle matricielle $e^{\mathbf{A}t} = \mathbf{V}e^{\boldsymbol{\Lambda}t}\mathbf{V}^{-1}$ pour les équations différentielles en temps continu $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$.

<!--en:e9430aeb-->
::: {.slide title="Invariants de similitude : trace et déterminant"}

<!--en:4aaadf4b-->
[Similitude et invariants]{.kicker}

<!--en:df7b6c5b-->
- **Indépendance vis-à-vis de la base :** deux matrices semblables $\mathbf{A}' = \mathbf{B}\mathbf{A}\mathbf{B}^{-1}$ partagent exactement le même polynôme caractéristique $\det(\mathbf{A} - \lambda\mathbf{I}) = \prod_{i=1}^n (\lambda_i - \lambda)$.

<!--en:a9366444-->
- **Identités de la trace et du déterminant :** $\operatorname{tr}\mathbf{A} = \sum_{i=1}^n \lambda_i$ et $\det\mathbf{A} = \prod_{i=1}^n \lambda_i$ valent pour toute matrice carrée.

<!--en:4ec40e25-->
- **Raccourci $2 \times 2$ :** $p(\lambda) = \lambda^2 - (\operatorname{tr}\mathbf{A})\lambda + \det\mathbf{A} = 0$.

<!--en:57c0eb7c-->
::: {.slide title="Des valeurs propres distinctes garantissent l'indépendance"}

<!--en:9852fda4-->
[Multiplicité et diagonalisabilité]{.kicker}

<!--en:7aac4cfe-->
- **Valeurs propres distinctes $\implies$ vecteurs propres indépendants :** une démonstration par relation de liaison minimale via $\mathbf{A} - \lambda_m\mathbf{I}$ établit que $n$ valeurs propres distinctes diagonalisent toujours $\mathbf{A}$.

<!--en:76573358-->
- **Encadrement des multiplicités ($1 \le g(\lambda) \le a(\lambda)$) :** la multiplicité géométrique $g(\lambda) = \dim\ker(\mathbf{A} - \lambda\mathbf{I})$ ne dépasse jamais la multiplicité algébrique $a(\lambda)$.

<!--en:989bd8ce-->
- **Critère de diagonalisabilité :** $\mathbf{A}$ est diagonalisable sur $\mathbb{C}$ si et seulement si $g(\lambda) = a(\lambda)$ pour toute valeur propre $\lambda$.

<!--en:6da75ed7-->
::: {.slide title="Matrices défectives : le cisaillement n'a pas de base propre"}

<!--en:230650df-->
[Quand la diagonalisation échoue]{.kicker}

<!--en:4f08bac6-->
- **Racine double ($\lambda = 1$ deux fois) :** pour le cisaillement horizontal $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, $\det(\mathbf{T} - \lambda\mathbf{I}) = (1 - \lambda)^2 = 0$, donc la multiplicité algébrique vaut $a(1) = 2$.

<!--en:78bf7c71-->
- **Direction propre unique ($g(1) = 1$) :** résoudre $(\mathbf{T} - \mathbf{I})\mathbf{v} = \left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf{v} = \mathbf{0}$ impose $v_2 = 0$, ne laissant que l'axe horizontal $\operatorname{span}\{(1, 0)\}$.

<!--en:d8a2e493-->
- **Dérive linéaire par itération :** comme $g(1) < a(1)$, $\mathbf{T}$ est *défective* ; ses puissances $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ croissent linéairement en $k$ bien que $\lambda = 1$.

<!--en:227feb56-->
::: {.slide title="Les blocs de Jordan multiplient λᵏ par un polynôme en k"}

<!--en:0f2d91f9-->
[Forme normale de Jordan]{.kicker}

<!--en:abd93422-->
- **Bloc de Jordan ($\mathbf{J}_m(\lambda) = \lambda\mathbf{I} + \mathbf{N}$) :** le décalage nilpotent $\mathbf{N}^m = \mathbf{0}$ donne $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$.

<!--en:cd5fe572-->
- **Amplification transitoire :** pour $\lambda = 0.99$, $k(0.99)^{k-1}$ grimpe jusqu'à $37.0$ en $k = 100$ avant de décroître.

<!--en:123cc1fe-->
::: {.slide title="Les blocs de Jordan multiplient λᵏ par un polynôme en k (suite)"}

<!--en:0f2d91f9-2-->
[Forme normale de Jordan]{.kicker}

<!--en:b8d52b9d-->
::: {.slide title="Des valeurs propres complexes encodent rotation et homothétie"}

<!--en:7a8e3bc2-->
[Spectres complexes des matrices réelles]{.kicker}

<!--en:98e9804b-->
- **Plan réel stable :** séparer parties réelle et imaginaire dans $\mathbf{A}(\mathbf{u} + i\mathbf{v}) = (a + ib)(\mathbf{u} + i\mathbf{v})$ donne $\mathbf{B}^{-1}\mathbf{A}\mathbf{B} = r\mathbf{R}_\theta$ dans la base $\mathbf{B} = [\mathbf{v}\;\;\mathbf{u}]$.

<!--en:7ad9bf2b-->
- **Module et angle :** mise à l'échelle par $r = \sqrt{a^2 + b^2}$ et rotation d'angle $\theta = \arg(a + ib)$.

<!--en:c1f34002-->
- **Matrice fil rouge $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ :** $\lambda = 2 \pm i = \sqrt{5}\,e^{\pm i\,26.6^\circ}$.

<!--en:1da9503e-->
::: {.slide title="Spirales elliptiques de la matrice fil rouge A"}

<!--en:241031c3-->
[Spectres complexes en code]{.kicker}

<!--en:001bb5f3-->
Extraire les parties réelle et imaginaire du vecteur propre complexe transforme $\mathbf{A}$ en le bloc exact $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$, tandis que les coordonnées canoniques font apparaître des rapports de normes non uniformes d'un pas au suivant :

<!--en:a23ab865-->
::: {.slide title="Spirales elliptiques de la matrice fil rouge A (suite)"}

<!--en:241031c3-2-->
[Spectres complexes en code]{.kicker}

<!--en:23094045-->
**Pourquoi les rapports par pas oscillent entre $1.4$ et $3.5$ :** la rotation-homothétie n'est uniforme que dans la base non orthogonale $(\mathbf{v}, \mathbf{u})$ ; en coordonnées canoniques, les itérées décrivent une spirale le long d'ellipses inclinées dont le taux de croissance moyen géométrique se stabilise vers $\sqrt{5} \approx 2.236$.

<!--en:ae095b18-->
::: {.slide title="Trois comportements élémentaires des matrices carrées réelles"}

<!--en:52fed4ce-->
[Synthèse de la forme de Jordan réelle]{.kicker}

<!--en:a5f7d86b-->
- **1. Valeurs propres réelles distinctes :** pure mise à l'échelle exponentielle $\lambda_i^k$ le long d'axes réels (matrice de l'internaute $\mathbf{P}$, matrice symétrique $\mathbf{S}$).

<!--en:8d9b3577-->
- **2. Bloc de Jordan défectif :** dérive ou croissance transitoire de type polynôme fois exponentielle $k\lambda^{k-1}$ (cisaillement $\mathbf{T}$, $\mathbf{J}_2(0.99)$).

<!--en:366a9ee5-->
- **3. Paire complexe conjuguée :** rotation-homothétie $r^k\mathbf{R}_{k\theta}$ dans un plan 2D stable (matrice fil rouge $\mathbf{A}$).

<!--en:31c29a8e-->
::: {.slide title="Le théorème spectral pour les matrices symétriques réelles"}

<!--en:c572779f-->
[Matrices symétriques]{.kicker}

<!--en:934f22cc-->
- **Théorème spectral ($\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$) :** valeurs propres réelles $\boldsymbol{\Lambda}$ et vecteurs propres orthonormés $\mathbf{V}^\top\mathbf{V} = \mathbf{I}$.

<!--en:2831ea0a-->
- **Point (i), $\lambda$ réel :** $\lambda\|\mathbf{v}\|^2 = \mathbf{v}^*\mathbf{A}\mathbf{v} = \bar{\lambda}\|\mathbf{v}\|^2 \implies \lambda \in \mathbb{R}$.

<!--en:c65b9c45-->
- **Point (ii), $\mathbf{v}_i$ orthogonaux :** $(\lambda - \mu)\mathbf{u}^\top\mathbf{v} = 0 \implies \mathbf{u} \perp \mathbf{v}$ dès que $\lambda \neq \mu$.

<!--en:15632d1d-->
::: {.slide title="Démonstration par récurrence et géométrie du théorème spectral"}

<!--en:c572779f-2-->
[Matrices symétriques]{.kicker}

<!--en:061efea5-->
- **Démonstration du point (iii) (récurrence sur le supplémentaire orthogonal) :** étant donné un vecteur propre unitaire $\mathbf{v}_1$ de $\mathbf{A}$, la symétrie laisse stable le sous-espace de dimension $(n-1)$ défini par $U = \mathbf{v}_1^\perp$, car $\mathbf{x} \perp \mathbf{v}_1 \implies (\mathbf{A}\mathbf{x})^\top\mathbf{v}_1 = \mathbf{x}^\top(\mathbf{A}\mathbf{v}_1) = \lambda_1(\mathbf{x}^\top\mathbf{v}_1) = 0$.

<!--en:dc98e144-->
- **Restriction à $U$ :** choisir une base orthonormée $\mathbf{Q} \in \mathbb{R}^{n \times (n-1)}$ de $U$ produit une matrice symétrique plus petite $\mathbf{C} = \mathbf{Q}^\top\mathbf{A}\mathbf{Q}$ de taille $(n-1) \times (n-1)$, dont la base propre orthonormée complète $\mathbf{V} = [\mathbf{v}_1\;\;\mathbf{Q}\mathbf{V}']$.

<!--en:3a880094-->
- **Géométrie rotation–dilatation–rotation :** puisque $\mathbf{V}^{-1} = \mathbf{V}^\top$, appliquer une matrice symétrique $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ consiste simplement à amener par rotation les axes propres orthonormés sur les axes canoniques ($\mathbf{V}^\top$), à étirer chaque axe d'un facteur $\lambda_i$ ($\boldsymbol{\Lambda}$), puis à effectuer la rotation inverse ($\mathbf{V}$).

<!--en:de6b2b71-->
- **Matrice symétrique d'exemple $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ :** les vecteurs propres unitaires $(1, 1)/\sqrt{2}$ ($\lambda_1 = 3$) et $(1, -1)/\sqrt{2}$ ($\lambda_2 = 1$) sont mutuellement orthogonaux et s'alignent directement sur les demi-axes de l'ellipse image.

<!--en:328c3b8e-->
::: {.slide title="Formes quadratiques et définie positivité"}

<!--en:12555027-->
[Formes quadratiques]{.kicker}

<!--en:38094e0a-->
- **Somme de carrés en coordonnées propres :** substituer $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ et $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ découple toute forme quadratique symétrique :
  $$\mathbf{x}^\top\mathbf{A}\mathbf{x} = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y} = \sum_{i=1}^n \lambda_i\,y_i^2 = \sum_{i=1}^n \lambda_i (\mathbf{v}_i^\top\mathbf{x})^2$$

<!--en:472b6319-->
- **Caractère défini d'après le signe des valeurs propres :**
  - *Définie positive* ($\mathbf{A} \succ 0$, cuvette) : $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$ pour tout $\mathbf{x} \neq \mathbf{0} \iff$ tous les $\lambda_i > 0$.
  - *Semi-définie positive* ($\mathbf{A} \succeq 0$, gouttière) : $\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0$ pour tout $\mathbf{x} \iff$ tous les $\lambda_i \ge 0$.
  - *Indéfinie* (col) : valeurs propres $\lambda_i$ de signes opposés.

<!--en:bb2fce15-->
::: {.slide title="Matrices de Gram, hessiennes et test de Cholesky"}

<!--en:1e9896d3-->
[Définie positivité en apprentissage automatique]{.kicker}

<!--en:1337be84-->
- **Où apparaissent les matrices définies et semi-définies positives en apprentissage profond :**
  - *Matrices de Gram et de covariance :* pour toute matrice $\mathbf{X}$, $\mathbf{x}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{x} = \|\mathbf{X}\mathbf{x}\|^2 \ge 0$, donc $\mathbf{X}^\top\mathbf{X} \succeq 0$, et $\mathbf{X}^\top\mathbf{X} \succ 0 \iff \mathbf{X}$ est de plein rang en colonnes.
  - *Minima locaux stricts :* en un point critique $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, une hessienne définie positive $\nabla^2 f(\mathbf{x}^\star) \succ 0$ minore le terme de Taylor d'ordre deux par $\tfrac{1}{2}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$.
  - *Factorisation de Cholesky ($\mathbf{A} = \mathbf{L}\mathbf{L}^\top$) :* tester l'existence d'un facteur de Cholesky triangulaire inférieur $\mathbf{L}$ à diagonale strictement positive offre la vérification numérique la plus rapide de $\mathbf{A} \succ 0$ et engendre des vecteurs gaussiens corrélés $\mathbf{L}\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{A})$.

<!--en:ba99387b-->
::: {.slide title="Le quotient de Rayleigh encadre l'étirement quadratique"}

<!--en:d2aaf5d0-->
[Caractérisation variationnelle]{.kicker}

<!--en:89916bcc-->
- **Moyenne convexe des valeurs propres :** pour $\mathbf{x}$ unitaire ($\mathbf{y} = \mathbf{V}^\top\mathbf{x}$), $R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}} = \sum_{i=1}^n \lambda_i y_i^2 \in [\lambda_{\min}, \lambda_{\max}]$.

<!--en:16caa032-->
- **Étirement maximal :** sur $\mathbf{A}^\top\mathbf{A}$, $\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|^2 = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) = \|\mathbf{A}\|_2^2$.

<!--en:5a86c1fe-->
- **Limite de pas de la descente de gradient :** sur $\tfrac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x}$, la condition $|1 - \eta\lambda_i| < 1$ exige $0 < \eta < 2/\lambda_{\max}$.

<!--en:8604b65e-->
::: {.slide title="Bruit de covariance empirique : loi de Marchenko–Pastur"}

<!--en:05948379-->
[Statistique en grande dimension]{.kicker}

<!--en:23b0ae88-->
- **Spectre de masse de Marchenko–Pastur :** pour $n$ échantillons de pur bruit dans $\mathbb{R}^d$ ($c = d/n$), les valeurs propres de $\mathbf{C} = \tfrac{1}{n}\mathbf{X}^\top\mathbf{X}$ s'étalent sur $[(1 - \sqrt{c})^2, (1 + \sqrt{c})^2]$ ($[0.25, 2.25]$ pour $c = 1/4$).

<!--en:96172acd-->
- **Détection de signal :** seules les valeurs propres dépassant $(1 + \sqrt{c})^2$ reflètent une structure réelle des données.

<!--en:ccc614e8-->
::: {.slide title="Vérification des acquis : valeurs propres, puissances et positivité"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:097cb772-->
1. **Valeurs propres par la trace et le déterminant :** une matrice $2 \times 2$ vérifie $\operatorname{tr}\mathbf{A} = 8$ et $\det\mathbf{A} = 15$. Quelles sont ses valeurs propres ?

<!--en:2ec0b02b-->
2. **Deux façons de tester la définie positivité :** sans calculer les racines de $p(\lambda)$, donner deux démonstrations indépendantes du fait que $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ est définie positive.

<!--en:0e8baef2-->
3. **Déficit de rang lorsque $d > n$ :** si l'on calcule une matrice de covariance empirique $\mathbf{C}$ de taille $512 \times 512$ à partir d'un mini-lot de $n = 256$ plongements centrés, combien de valeurs propres nulles $\mathbf{C}$ possède-t-elle au minimum ?

<!--en:349c6fac-->
**Réponses :**
**1.** Ce sont les racines de $\lambda^2 - 8\lambda + 15 = (\lambda - 3)(\lambda - 5) = 0$, soit $\lambda_1 = 5$ et $\lambda_2 = 3$.
**2.** (i) $\operatorname{tr}\mathbf{S} = 4 > 0$ et $\det\mathbf{S} = 3 > 0$, donc les deux valeurs propres réelles sont strictement positives ; (ii) la mise en carrés donne $\mathbf{x}^\top\mathbf{S}\mathbf{x} = x_1^2 + x_2^2 + (x_1 + x_2)^2 > 0$ pour tout $\mathbf{x} \neq \mathbf{0}$.
**3.** Centrer $256$ lignes laisse un rang au plus égal à $n - 1 = 255$, de sorte que $\mathbf{C}$ possède au moins $512 - 255 = 257$ valeurs propres nulles et ne peut pas être inversée sans régularisation.

<!--en:b878817b-->
::: {.slide title="Résumé : décompositions spectrales"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:4617f689-->
| Concept | Forme mathématique | Propriété clé / rôle en apprentissage profond |

<!--en:b33c887e-->
| **Couple propre et polynôme** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$ | Directions invariantes dilatées de $\lambda$ ; $\operatorname{tr}\mathbf{A} = \sum_i \lambda_i$ et $\det\mathbf{A} = \prod_i \lambda_i$ |

<!--en:bbd9fc94-->
| **Diagonalisation et puissances** | $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, $\mathbf{A}^k\mathbf{x} = \sum_i c_i \lambda_i^k \mathbf{v}_i$ | Existe ssi $g(\lambda) = a(\lambda)$ pour tout $\lambda$ ; découple la dynamique à $k$ pas en puissances scalaires |

<!--en:69f87fcb-->
| **Cas défectif et complexe** | $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$, $\lambda = r e^{\pm i\theta}$ | Un déficit de vecteurs propres crée une croissance transitoire en $k\lambda^{k-1}$ ; les paires complexes font tourner et dilatent un plan 2D |

<!--en:ce6541e9-->
| **Théorème spectral** | $\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ | Toute matrice symétrique réelle admet des valeurs propres réelles et une base propre orthonormée ($\mathbf{V}^{-1} = \mathbf{V}^\top$) |

<!--en:4ce070cf-->
| **Forme quadratique et Rayleigh** | $\mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_i \lambda_i y_i^2$, $R(\mathbf{x}) \in [\lambda_{\min}, \lambda_{\max}]$ | $\mathbf{A} \succ 0 \iff$ tous les $\lambda_i > 0$ ; plafonne le pas de descente de gradient à $\eta < 2/\lambda_{\max}$ |

<!--en:f8d35536-->
| **Spectre de Marchenko–Pastur** | $\lambda(\tfrac{1}{n}\mathbf{X}^\top\mathbf{X}) \in [(1-\sqrt{c})^2, (1+\sqrt{c})^2]$ | Les valeurs propres empiriques d'un bruit pur s'étalent selon $c = d/n$ ; seuls les pics au-dessus de $(1+\sqrt{c})^2$ sont du signal |
