<!--en:e1e173bc-->
# Spectres en pratique

<!--en:3780cc39-->
Dans la :numref:`sec_mdl-eigendecompositions`, nos matrices étaient assez
petites pour être factorisées à la main, et leurs valeurs propres tenaient
toutes leurs promesses : l'écart de distribution du surfeur diminuait d'un
facteur $1/4$ à chaque clic, exactement comme le prédisait la deuxième valeur
propre. Hors des exemples d'école, ce double confort disparaît. La matrice des
liens du Web compte des milliards de lignes : personne n'écrit son polynôme
caractéristique ni n'en calcule la décomposition spectrale complète. Et même
lorsque les valeurs propres sont connues, elles promettent moins qu'il n'y
paraît. Un bloc de Jordan dont les deux valeurs propres valent $0.99$ a tout de
même atteint une norme de 37 avant de décroître (:numref:`subsec_mdl-jordan`),
et la rétropropagation à travers un réseau récurrent multiplie un gradient par
cinquante matrices *différentes* au lieu d'appliquer cinquante fois la même
matrice.

<!--en:195de91f-->
Cette section aborde successivement ces deux difficultés. Premièrement, que
pouvons-nous apprendre sur les valeurs propres d'une matrice bien trop grande
pour être factorisée ? Étonnamment beaucoup : à eux seuls, ses coefficients
confinent toutes les valeurs propres dans quelques disques du plan complexe, et
la multiplication matrice-vecteur répétée, la seule opération qui demeure peu
coûteuse à grande échelle, extrait la plus grande valeur propre et son vecteur
propre associé. C'est ainsi que PageRank fut calculé à l'origine. Deuxièmement,
que passent sous silence les valeurs propres lorsqu'il s'agit d'un nombre fini
d'étapes ou d'un produit de matrices variables ? Ici, le constat invite à la
prudence. Les valeurs propres régissent le comportement asymptotique des
puissances d'une unique matrice ; pour tout le reste, nous avons besoin des
normes matricielles et, en définitive, des valeurs singulières de la
:numref:`sec_mdl-svd-low-rank`.

<!--en:4ef0bfe2-->
Tous les sujets ci-dessous n'ont pas le même poids en apprentissage profond, et
il est utile de savoir où porter son attention. Trois idées reviennent tout au
long de cet ouvrage. La méthode de la puissance itérée
(:numref:`subsec_mdl-power-iteration`) estime le plus grand étirement d'une
couche, mécanisme central de la normalisation spectrale
(:numref:`subsec_mdl-spectrum-control`). La croissance transitoire et les
produits de jacobiennes (voir la :numref:`subsec_mdl-transient-growth` et la
:numref:`subsec_mdl-jacobian-products`) fournissent l'assise mathématique de
l'explosion et de la disparition des gradients étudiées à la
:numref:`sec_bptt`. Enfin, les matrices aléatoires de la
:numref:`subsec_mdl-random-matrices` modélisent les matrices de poids de la
:numref:`sec_numerical_stability` à l'initialisation. Le théorème de
Gershgorin et PageRank sont des jalons classiques moins fréquents en
apprentissage profond, qu'un lecteur pressé pourra parcourir rapidement ; les
pseudospectres (:numref:`subsec_mdl-pseudospectra`) constituent un outil de
diagnostic spécialisé que l'on peut également omettre en première lecture. Tous
les exemples numériques ci-dessous utilisent NumPy.

<!--en:cfbcdcaf-->
## Localisation et calcul des valeurs propres

<!--en:97d3f7a4-->
### Disques de Gershgorin

<!--en:58f1ed31-->
Pouvons-nous savoir approximativement où se situent les valeurs propres d'une
matrice sans jamais les calculer ? Pour une matrice diagonale, les valeurs
propres sont simplement les coefficients diagonaux. L'intuition suggère que si
les coefficients hors diagonale sont petits, les valeurs propres doivent rester
proches de ces coefficients diagonaux. Le théorème suivant rend cette intuition
exacte, et sa démonstration tient en trois lignes.

<!--en:13b558b5-->
**Théorème (Gershgorin** :cite:`Gershgorin.1931`**).** *Soit
$\mathbf{A}=(a_{ij})$ une matrice quelconque de taille $n\times n$, et pour
chaque ligne $i$ soit $r_i=\sum_{j\neq i}|a_{ij}|$ la somme des modules de ses
coefficients hors diagonale. Soit $\mathcal{D}_i$ le disque fermé du plan
complexe de centre $a_{ii}$ et de rayon $r_i$. Alors toute valeur propre de
$\mathbf{A}$ appartient à la réunion $\bigcup_i\mathcal{D}_i$.*

<!--en:f0b641ba-->
**Démonstration.** Supposons $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ avec
$\mathbf{v}\neq\mathbf 0$, et choisissons un indice $i$ où $\mathbf{v}$ atteint
sa plus grande coordonnée en module, de sorte que $|v_i|\ge|v_j|$ pour tout $j$
et $v_i\neq0$. La lecture de la ligne $i$ de
$\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ donne

<!--en:49a45144-->
En divisant les deux membres par $v_i$ puis en passant aux modules, nous
utilisons le fait que $|v_j/v_i|\le 1$ pour tout $j$ :

<!--en:b20da78d-->
ce qui exprime que $\lambda\in\mathcal{D}_i$. $\blacksquare$

<!--en:79e0d74d-->
Observons ce que la démonstration nous dit réellement : chaque valeur propre
tombe dans le disque associé à la ligne où son vecteur propre est maximal en
module. Comme nous ne connaissons pas cette ligne à l'avance, le théorème
garantit seulement que toute valeur propre se trouve quelque part dans la
réunion des $n$ disques. Pour le voir à l'œuvre, considérons la matrice non
symétrique

<!--en:871f4793-->
Ses trois disques ont pour centres $4$, $4$ et $1$, et pour rayons $1$, $1.5$
et $0.5$. Les deux disques centrés en $4$ se chevauchent (en réalité, l'un est
inclus dans l'autre), tandis que le disque centré en $1$ en est totalement
disjoint, puisque $|4-1|=3>1.5+0.5$. Les valeurs propres exactes valent
$3.99\pm0.96i$ et $1.03$ : la paire complexe conjuguée réside dans les deux
disques centrés en $4$, et la valeur propre réelle réside dans le disque isolé
centré en $1$. La :numref:`fig_mdl-la-gershgorin` représente ces disques ainsi
que les valeurs propres.

<!--en:70ab8624-->
![Disques de Gershgorin de la matrice $3\times3$ étudiée dans le texte (centrés aux coefficients diagonaux, de rayons donnés par les sommes des valeurs absolues hors diagonale de chaque ligne) et ses valeurs propres (croix). Les deux disques chevauchants centrés en 4 renferment à eux deux deux valeurs propres, la paire complexe ; le disque disjoint centré en 1 contient la troisième.](../img/mdl-la-gershgorin.svg)

<!--en:f5d358d4-->
Cette répartition, avec deux valeurs propres dans la paire chevauchante et une
dans le disque isolé, n'a rien d'un hasard. *Si une réunion de $m$ disques est
connexe et disjointe de tous les disques restants, elle contient exactement $m$
valeurs propres*, comptées avec multiplicité. La raison en est la continuité :
lorsque nous faisons croître progressivement les coefficients hors diagonale de
zéro jusqu'à leurs valeurs réelles, les valeurs propres partent des
coefficients diagonaux et se déplacent continûment, sans jamais pouvoir
franchir l'intervalle vide séparant des groupes disjoints de disques
:cite:`Horn.Johnson.2012`. Vérifions numériquement les centres, les rayons et
les valeurs propres.

<!--en:6df61825-->
Ici, la paire complexe se situe à une distance $0.96$ de $4$, tout près du bord
du disque intérieur de rayon $1$, ce qui montre que la borne de Gershgorin peut
être presque optimale.

<!--en:89731b45-->
Un corollaire immédiat ne demande aucun calcul. Si $\mathbf{A}$ est *à
diagonale strictement dominante* avec des coefficients diagonaux strictement
positifs, c'est-à-dire $a_{ii}>r_i$ pour tout $i$, alors chaque disque est
strictement inclus dans le demi-plan ouvert droit. Zéro ne peut être valeur
propre, de sorte que $\mathbf{A}$ est automatiquement inversible. Si
$\mathbf{A}$ est en outre symétrique, ses valeurs propres sont réelles et
strictement positives, ce qui la rend définie positive.

<!--en:b5c7190c-->
### Méthode de la puissance itérée

<!--en:12cb0c67-->
Les disques de Gershgorin ne localisent les valeurs propres que
grossièrement. Que faire si nous souhaitons déterminer avec précision une
valeur propre d'une matrice comptant un milliard de lignes ? Factoriser une
telle matrice est hors de question, mais si elle est creuse, nous pouvons
toujours la multiplier à moindre coût par un vecteur. Que se passe-t-il si nous
partons d'un vecteur $\mathbf{v}_0$ et le multiplions simplement par
$\mathbf{A}$ encore et encore ?

<!--en:0fec5fef-->
Le développement des puissances $\mathbf{A}^k\mathbf{x} = \sum_i
c_i\lambda_i^k\mathbf{v}_i$ établi à la :numref:`subsec_mdl-diagonalization`
fournit la réponse. Supposons $\mathbf{A}$ diagonalisable, de vecteurs propres
$\mathbf{v}_i$ ordonnés par module décroissant de leurs valeurs propres, et
supposons que la plus grande valeur propre soit *strictement dominante*,
c'est-à-dire $|\lambda_1|>|\lambda_2|\ge\cdots\ge|\lambda_n|$. (Lorsque
$\mathbf{A}$ est réelle, la dominance stricte impose que $\lambda_1$ soit
également réelle, car une valeur propre complexe non réelle partagerait son
module avec sa conjuguée.) En décomposant $\mathbf{v}_0=\sum_i
c_i\mathbf{v}_i$ et en mettant $\lambda_1^k$ en facteur, il vient

<!--en:5a0cda42-->
Chaque rapport $|\lambda_i/\lambda_1|$ pour $i\ge 2$ est strictement inférieur
à $1$, de sorte que tous les termes suivants tendent vers zéro lorsque $k$
croît. Pourvu que $c_1\neq 0$, la parenthèse converge vers $c_1\mathbf{v}_1$.
Ainsi, la direction de $\mathbf{A}^k\mathbf{v}_0$ se rapproche du vecteur
propre dominant $\mathbf{v}_1$ avec une erreur décroissant comme
$|\lambda_2/\lambda_1|^k$, tandis que sa norme est multipliée à chaque étape
par un facteur tendant vers $|\lambda_1|$. Pour éviter tout dépassement de capacité ou
soupassement des coordonnées, nous renormalisons le vecteur à la
longueur unité après chaque multiplication ; cette boucle élémentaire est la
*méthode de la puissance itérée*
:cite:`Golub.Van-Loan.1996`. Lorsque $\mathbf{A}$ est symétrique, nous pouvons
faire encore mieux pour la valeur propre elle-même : le quotient de Rayleigh de
l'itéré courant converge vers $\lambda_1$ à la vitesse quadratique
$|\lambda_2/\lambda_1|^{2k}$. Comme les vecteurs propres d'une matrice
symétrique sont orthogonaux, un écart angulaire d'ordre $\delta$ ne décale le
quotient de Rayleigh que d'un terme en $O(\delta^2)$ (exercice
:exref:`ex_mdl-eigendecomposition-power-iteration-rates`).

<!--en:358f4c83-->
Nous pouvons observer ces deux vitesses sur un exemple concret de taille
$2\times 2$. Dans la :numref:`sec_linear-algebra`, nous avions calculé les
itérés de $\mathbf{S}=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$
à partir de $\mathbf{e}_1$ : $(2,1)$, $(5,4)$, $(14,13)$, et plus généralement
$\bigl((3^k+1)/2,\,(3^k-1)/2\bigr)$. En fonction des vecteurs propres unitaires
$\mathbf{v}_1=(1,1)/\sqrt2$ et $\mathbf{v}_2=(1,-1)/\sqrt2$, nous avons
$\mathbf{e}_1=(\mathbf{v}_1+\mathbf{v}_2)/\sqrt2$, d'où

<!--en:89e04bde-->
Avec $|\lambda_2/\lambda_1|=1/3$, l'erreur directionnelle est divisée par $3$ à
chaque étape : le sinus de l'angle avec $\mathbf{v}_1$ vaut $0.316$, $0.110$ et
$0.037$ pour $k=1,2,3$. Parallèlement, l'erreur sur le quotient de Rayleigh est
divisée par $9$ à chaque étape : $0.2$, $0.024$ et $0.0027$. La
:numref:`fig_mdl-la-power-iter` trace ces deux courbes en échelle
logarithmique.

<!--en:d5557aff-->
![Méthode de la puissance itérée sur $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ à partir de $\mathbf e_1$. L'erreur de direction est divisée par un facteur 3 à chaque pas, tandis que l'estimation de la valeur propre s'améliore d'un facteur 9 par pas, le taux élevé au carré issu de l'orthogonalité des vecteurs propres. Les droites en tirets représentent $3^{-k}$ et $2\cdot9^{-k}$.](../img/mdl-la-power-iter.svg)

<!--en:60bc8016-->
Quand la méthode de la puissance itérée peut-elle échouer ? Deux hypothèses de
l':eqref:`eq_mdl-power-iter` importent. Premièrement, le vecteur initial doit
posséder une composante non nulle suivant $\mathbf{v}_1$ ($c_1\neq 0$) ; tirer
$\mathbf{v}_0$ au hasard le garantit avec probabilité un. Deuxièmement, la plus
grande valeur propre doit être strictement dominante. Si le plus grand module
est partagé par une paire de valeurs propres complexes conjuguées, la
composante dominante de l'itéré tourne indéfiniment dans un plan au lieu de se
stabiliser sur une droite. Le rapport de deux normes consécutives oscille alors
sans fin, tout comme pour la matrice fil rouge de la
:numref:`subsec_mdl-complex-rotation`. Même dans ce cas, toutefois, la moyenne
géométrique $\|\mathbf A^k\mathbf v_0\|^{1/k}$ converge encore vers le plus
grand module.

<!--en:57f7afb6-->
Les matrices à coefficients strictement positifs échappent totalement à cet
écueil : comme nous le verrons à la :numref:`subsec_mdl-pagerank`, le théorème
de Perron-Frobenius garantit l'existence d'une valeur propre réelle, simple et
strictement dominante. Vérifions-le en exécutant 200 pas de la méthode de la
puissance itérée sur une matrice aléatoire $5\times 5$ dont les coefficients sont
tirés uniformément sur $[0,1]$, à partir d'un vecteur aléatoire, puis en
comparant le rapport final des normes au véritable plus grand module des
valeurs propres.

<!--en:aa1feedf-->
Sur chaque tirage, le rapport des normes coïncide avec le plus grand module des
valeurs propres sur toutes les décimales affichées. Pour mesurer à quel point
cette convergence rapide est typique, calculons le rapport spectral
$|\lambda_2/\lambda_1|$ sur 10 000 matrices à coefficients strictement positifs de ce type. À titre de
comparaison, nous tirons également 10 000 matrices à coefficients gaussiens
centrés réduits, dépourvues de toute garantie de positivité, et mesurons la
fréquence à laquelle leurs valeurs propres dominantes forment une paire
complexe conjuguée.

<!--en:28a95d0e-->
Pour des coefficients uniformes strictement positifs, le rapport spectral se
situe entre environ $0.14$ et $0.37$ dans neuf tirages sur dix, de sorte que
200 itérations ramènent l'erreur de direction bien en deçà de la précision en
virgule flottante. Pour des coefficients gaussiens, en revanche, environ quatre
tirages sur dix présentent une paire complexe dominante, et sur ces matrices le
rapport des normes ne se stabilise jamais.

<!--en:cd04626c-->
### PageRank

<!--en:bdcc93ad-->
Pour les matrices à coefficients positifs ou nuls, le vecteur propre dominant
est souvent l'objet même que nous cherchons, et la méthode de la puissance itérée est
le moyen de le calculer. Pour préciser quand ce vecteur propre est unique et
bien posé, disons qu'une matrice à coefficients positifs ou nuls est
*irréductible* si, dans le graphe orienté qui place un arc $j\to i$ chaque fois
que $a_{ij}>0$, tout sommet peut atteindre tout autre sommet. Le *théorème de
Perron-Frobenius* :cite:`Horn.Johnson.2012` garantit que toute matrice
irréductible à coefficients positifs ou nuls possède une valeur propre réelle
strictement positive égale au plus grand module de toutes ses valeurs propres,
que cette valeur propre est simple et que son vecteur propre peut être choisi à
coordonnées strictement positives. Si tous les coefficients de la matrice sont
strictement positifs, cette valeur propre est en outre strictement dominante,
c'est-à-dire que toute autre valeur propre est de module strictement inférieur.

<!--en:e70e0e8c-->
L'algorithme PageRank original de Google :cite:`Brin.Page.1998` formule le
classement des pages Web exactement comme un tel problème de vecteur propre.
Considérons un Web miniature de trois pages reliées par les liens $1\to2$,
$2\to1$ et $2\to3$. Un surfeur aléatoire suit un lien sortant choisi
uniformément au hasard. La page $3$ n'ayant aucun lien sortant, nous corrigeons
ce cul-de-sac en autorisant le surfeur à sauter de la page $3$ vers n'importe
quelle page de manière équiprobable. La matrice de transition corrigée
$\mathbf{P}$ est stochastique par colonnes, sa colonne $j$ rassemblant les
probabilités de clic au départ de la page $j$ :

<!--en:97973814-->
À long terme, la fraction du temps que le surfeur passe sur chaque page est la
distribution stationnaire $\boldsymbol{\pi}$ vérifiant
$\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$. Nous pouvons résoudre ce système
à la main : les lignes $1$ et $3$ donnent toutes deux
$\pi_1=\tfrac12\pi_2+\tfrac13\pi_3=\pi_3$, et reporter $\pi_1=\pi_3$ dans la
ligne $1$ fournit $\pi_2=\tfrac43\pi_3$. En normalisant les coordonnées pour
que leur somme vaille $1$, nous obtenons $\boldsymbol{\pi}=(0.3,0.4,0.3)$. La
page $2$ arrive en tête car la page $1$ lui envoie tous ses clics, tandis que
la page $2$ partage les siens entre les pages $1$ et $3$. Les valeurs propres
de $\mathbf{P}$ sont $1$, $-\tfrac23$ et $0$, de sorte que la méthode de la
puissance itérée converge depuis n'importe quelle distribution initiale au taux de
$2/3$ par étape.

<!--en:4dedcb62-->
En réalité, *toute* matrice stochastique par colonnes admet $1$ pour valeur
propre de module maximal. D'une part, comme la somme de chaque colonne vaut
$1$, nous avons $\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$, ce qui signifie
que $1$ est valeur propre de $\mathbf{P}^\top$, et donc aussi de $\mathbf{P}$
(une matrice et sa transposée ont le même polynôme caractéristique, car
$\det\mathbf{X}^\top=\det\mathbf{X}$). D'autre part, appliquer le théorème de
Gershgorin à $\mathbf{P}^\top$, dont les lignes sont les colonnes de
$\mathbf{P}$, place chaque valeur propre dans un disque de centre $p_{ii}\ge 0$
et de rayon $1-p_{ii}$ ; chacun de ces disques est inclus dans le disque unité.

<!--en:5a014a71-->
Le Web réel est cependant bien plus désordonné que notre exemple à trois
pages : il renferme des cycles de liens et des poches isolées de pages dont un
surfeur ne peut s'échapper. La matrice corrigée $\mathbf{P}$ peut alors cesser
d'être irréductible ou posséder plusieurs valeurs propres de module $1$. Par
exemple, un simple cycle de quatre pages a pour valeurs propres $\pm 1$ et
$\pm i$, si bien que la méthode de la puissance itérée non amortie n'y converge jamais
(exercice :exref:`ex_mdl-eigendecomposition-pagerank-damping`). PageRank résout
ces deux difficultés d'un seul coup en itérant la matrice *amortie*

<!--en:59a39ac2-->
qui décrit un surfeur suivant un lien au hasard avec probabilité $0.85$ et se
téléportant vers une page tirée uniformément au hasard avec probabilité $0.15$.
Comme tous les coefficients de $\mathbf{G}$ sont strictement positifs, le
théorème de Perron-Frobenius s'applique par construction. Mieux encore,
:citet:`Haveliwala.Kamvar.2003` montrent que $|\lambda_2(\mathbf{G})|\le\alpha$,
de sorte que l'erreur de la méthode de la puissance itérée diminue d'au moins un
facteur $0.85$ à chaque étape, aussi enchevêtré que soit le graphe des liens.
Cette seule borne a rendu PageRank praticable à l'échelle du Web : cinquante
balayages divisent l'erreur par plus de $3000$ ($0.85^{50}\approx 3\times
10^{-4}$), quel que soit le nombre de milliards de pages du graphe.

<!--en:3df2dfa3-->
À l'échelle du Web, $\mathbf{P}$ est stockée sous forme creuse à raison d'un
coefficient par lien, et la matrice pleine $\mathbf{G}$ n'est jamais assemblée
explicitement. Pour tout vecteur de probabilités $\mathbf{p}$ (vérifiant
$\mathbf{1}^\top\mathbf{p}=1$), on évalue
$\mathbf{G}\mathbf{p}=\alpha\mathbf{P}\mathbf{p}+(1-\alpha)\tfrac1n\mathbf{1}$
au moyen d'un unique produit matrice-vecteur creux suivi d'un décalage
constant. La correction des culs-de-sac pour les pages sans liens sortants est
un terme de rang un traité exactement de la même manière.

<!--en:e6957210-->
## Itération et stabilité

<!--en:833db468-->
### Le rayon spectral

<!--en:bb43f978-->
La méthode de la puissance itérée a mis en avant un nombre particulier : le plus grand
module des valeurs propres. Ce nombre est appelé *rayon spectral*,
$\rho(\mathbf{A})=\max_i|\lambda_i|$, et régit le taux de croissance à long
terme des puissances d'une unique matrice fixée. La formule de Gelfand rend cet
énoncé exact : pour toute matrice carrée $\mathbf{A}$ et toute norme
matricielle,

<!--en:039e84e6-->
La moitié immédiate de cette identité, $\rho(\mathbf{A})\le\|\mathbf{A}^k\|^{1/k}$
pour tout $k\ge 1$, fait l'objet de l'exercice
:exref:`ex_mdl-eigendecomposition-spectral-radius-norms`.

<!--en:b72bdc5c-->
Ce que la formule de Gelfand ne nous dit *pas*, c'est ce qui se produit à une
étape finie fixée $k$, et nous avons déjà rencontré deux matrices pour
lesquelles cet écart est décisif. Le cisaillement
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ vérifie
$\rho(\mathbf{T})=1$, mais ses puissances
$\mathbf{T}^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$
croissent sans borne, de sorte que $\rho\le 1$ ne maintient même pas les itérés
bornés. Le bloc de Jordan $\mathbf{J}_2(0.99)$ vérifie $\rho<1$ et finit
nécessairement par tendre vers zéro, mais ses puissances grimpent jusqu'à une
norme de $37$ avant de redescendre, si bien que $\rho<1$ n'exclut pas une forte
croissance transitoire. Dans quel cas, dès lors, les valeurs propres
contrôlent-elles *chaque* étape et non la seule limite asymptotique ?

<!--en:30ac121b-->
### Matrices normales

<!--en:709d24c4-->
Nos deux contre-exemples, le cisaillement et le bloc de Jordan, sont
défectifs : ils manquent de vecteurs propres pour former une base. Allons droit
à l'extrême opposé et considérons les matrices qui admettent une base
*orthonormée* de vecteurs propres. Une telle matrice agit indépendamment selon
des directions deux à deux orthogonales, de sorte que ses valeurs propres
devraient tout expliquer à chaque étape.

<!--en:f288ab87-->
Une matrice réelle est dite *normale* si elle commute avec sa transposée,
$\mathbf{A}^\top\mathbf{A}=\mathbf{A}\mathbf{A}^\top$ (pour une matrice
complexe, on remplace la transposée par la transconjuguée $\mathbf{A}^*$, en
imposant $\mathbf{A}^*\mathbf{A}=\mathbf{A}\mathbf{A}^*$). Les matrices
symétriques, les matrices orthogonales et les blocs de rotation-homothétie
$r\mathbf{R}_\theta$ de la :numref:`subsec_mdl-complex-rotation` sont tous
normaux. À l'inverse, notre matrice fil rouge
$\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ n'est
pas normale :
$\mathbf{A}\mathbf{A}^\top=\left(\begin{smallmatrix}5&5\\5&10\end{smallmatrix}\right)$,
tandis que
$\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$.
Ce défaut de commutation est la raison pour laquelle ses itérés décrivaient des
spirales elliptiques plutôt que circulaires.

<!--en:8c40641f-->
Le *théorème spectral complexe* :cite:`Horn.Johnson.2012` caractérise
entièrement cette classe : une matrice est normale si et seulement si elle
admet une base propre orthonormée sur $\mathbb{C}$, c'est-à-dire
$\mathbf{A}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ avec $\mathbf{U}$
unitaire ($\mathbf{U}^*\mathbf{U}=\mathbf{I}$). La démonstration suit le même
raisonnement par récurrence que le théorème spectral réel de la
:numref:`subsec_mdl-spectral-theorem`.

<!--en:fc5aaf26-->
Pour mesurer l'amplification dans le pire des cas en une seule étape, notons
$\|\mathbf{X}\|_2=\max_{\|\mathbf{x}\|=1}\|\mathbf{X}\mathbf{x}\|$ la *norme
spectrale* de $\mathbf{X}$, soit le plus grand facteur par lequel $\mathbf{X}$
peut dilater un vecteur. Comme un changement de base unitaire préserve les
normes euclidiennes, toute puissance d'une matrice normale vérifie

<!--en:da05fbcc-->
Pour une matrice normale, les valeurs propres contrôlent l'amplification dans
le pire des cas à chaque étape $k$, et pas seulement asymptotiquement.

<!--en:f7227730-->
Que se passe-t-il lorsque $\mathbf{A}$ est diagonalisable,
$\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, sans être normale ?
La matrice des vecteurs propres $\mathbf{V}$ n'est alors plus orthogonale, et
la sous-multiplicativité de la norme spectrale ne fournit plus que la majoration

<!--en:01376cd7-->
Le préfacteur $\kappa_2(\mathbf{V})$ est le nombre de conditionnement
(:numref:`subsec_mdl-condition-number`) de la matrice des vecteurs propres. Il
vaut $1$ lorsque les vecteurs propres sont orthogonaux et devient
arbitrairement grand lorsque deux vecteurs propres pointent presque dans la
même direction. La croissance transitoire qu'il autorise a une explication
géométrique limpide : la compensation. Lorsque des vecteurs propres sont
presque colinéaires, un simple vecteur unitaire ne peut s'écrire que comme
combinaison d'immenses composantes propres qui s'annulent presque mutuellement.
À mesure que l'on applique $\mathbf{A}$, ces composantes s'amortissent à des
vitesses différentes, la délicate compensation se défait et la norme de l'itéré
gonfle fortement avant que la décroissance exponentielle commune ne finisse par
l'emporter.

<!--en:dd19c715-->
### Croissance transitoire

<!--en:ae2ff35d-->
La matrice la plus simple qui mette en évidence cette croissance transitoire
est la matrice triangulaire supérieure $2\times 2$

<!--en:ece013d5-->
Ses valeurs propres sont ses coefficients diagonaux $0.9$ et $0.8$. Toutes deux
se situent bien à l'intérieur du cercle unité et, comme elles sont distinctes,
$\mathbf{M}$ est diagonalisable. Calculons ses vecteurs propres à la main et
décomposons le vecteur unitaire $\mathbf{e}_2=(0,1)$ dans cette base. Pour
$\lambda=0.9$, la seconde ligne de $\mathbf{M}-0.9\mathbf{I}$ s'écrit
$-0.1v_2=0$, ce qui donne $\mathbf{v}_1=(1,0)$. Pour $\lambda=0.8$, la première
ligne de $\mathbf{M}-0.8\mathbf{I}$ s'écrit $0.1v_1+4v_2=0$, ce qui donne
$\mathbf{v}_2=(-40,1)$. Remarquons à quel point ces deux directions sont
proches : l'angle qui les sépare n'est que de
$\arctan(1/40)\approx 1.4^\circ$. Décomposer $\mathbf{e}_2$ dans cette base
presque colinéaire fournit $\mathbf{e}_2=40\mathbf{v}_1+\mathbf{v}_2$, et le
développement des puissances dans la base propre
(:numref:`subsec_mdl-diagonalization`) donne

<!--en:8a4b4d40-->
En $k=0$, un vecteur de norme $1$ est obtenu comme différence de deux
composantes propres de longueur voisine de $40$. Ces deux composantes
décroissent à chaque étape, mais comme $0.8^k$ diminue plus vite que $0.9^k$,
leur compensation se défait et la somme commence par croître. La première
coordonnée $40(0.9^k-0.8^k)$ atteint son maximum là où sa dérivée par rapport à
$k$ s'annule, c'est-à-dire lorsque $(9/8)^k=\ln 0.8/\ln 0.9$, soit en
$k\approx 6.4$ avec un pic d'environ $10.8$. La
:numref:`fig_mdl-la-transient-cancel` illustre les deux composantes en $k=0$ et
en $k=6$. À titre de comparaison, la borne générale de
l':eqref:`eq_mdl-nonnormal-power-bound` évaluée avec des vecteurs propres
unitaires donne $\kappa_2(\mathbf{V})=80$ et prédit
$\|\mathbf{M}^6\|_2\le 80\cdot 0.9^6\approx 42.5$. La majoration est bien
vérifiée, quoique prudente d'un facteur quatre par rapport au véritable maximum
de $10.8$.

<!--en:6a84b1a9-->
![Croissance de $\mathbf M^k\mathbf e_2$ avant amortissement. À gauche : en $k=0$, le vecteur unitaire $\mathbf e_2$ est la différence de deux composantes propres de longueur voisine de 40 qui se compensent presque. À droite : six pas plus tard, les deux composantes ont décru de $0.9^6$ et $0.8^6$, rompant la compensation et produisant un vecteur plus de dix fois plus long. L'axe vertical est dilaté d'un facteur 30 environ ; à l'échelle réelle, $\mathbf v_1$ et $\mathbf v_2$ ne sont séparés que de $1.4^\circ$.](../img/mdl-la-transient-cancel.svg)

<!--en:1e27a491-->
Vérifions ce calcul numériquement et comparons $\mathbf{M}$ à la matrice
diagonale $\boldsymbol{\Lambda}=\operatorname{diag}(0.9,0.8)$, qui possède
exactement les mêmes valeurs propres mais est normale.

<!--en:aadf0122-->
Exprimé dans la base des vecteurs propres unitaires, $\mathbf{e}_2$ porte deux
coefficients de module proche de $40$, correspondant aux longueurs de
$40\mathbf{v}_1$ et $\mathbf{v}_2$. La norme spectrale $\|\mathbf{M}^k\|_2$
grimpe jusqu'à $10.8$ en $k=6$, tandis que $\|\boldsymbol{\Lambda}^k\|_2$ ne
dépasse jamais sa valeur initiale $1$. Bien que les deux matrices partagent les
mêmes valeurs propres, la matrice normale contracte dès le premier pas alors
que la matrice non normale croît d'un facteur supérieur à dix avant de
s'amortir. Le panneau gauche de la :numref:`fig_mdl-la-transient-growth` trace
les deux trajectoires en échelle logarithmique ; passé le pic, les deux courbes
finissent par redescendre avec la même pente $\log 0.9$, conformément à la
formule de Gelfand.

<!--en:9b516838-->
![À gauche : $\|\mathbf M^k\|_2$ et $\|\boldsymbol\Lambda^k\|_2$ pour les mêmes valeurs propres 0,9 et 0,8 ; $\mathbf M$ grimpe jusqu'à 10,8 en $k=6$ avant que les deux courbes ne décroissent avec la pente $\log 0.9$. À droite : les $\varepsilon$-pseudospectres pour $\varepsilon=0.05,0.1,0.2,0.4$ ; autour de la matrice normale $\boldsymbol\Lambda$, ce sont de simples disques de rayon $\varepsilon$, tandis qu'autour de $\mathbf M$ ils débordent largement hors du cercle unité.](../img/mdl-la-transient-growth.svg)

<!--en:25473ad4-->
### Pseudospectres

<!--en:57f5db21-->
Cette sous-section introduit un outil de diagnostic de la non-normalité plutôt
qu'un phénomène nouveau, et peut être sautée en première lecture. Au-delà de la
croissance transitoire, un second symptôme de non-normalité réside dans
l'extrême sensibilité des valeurs propres aux petites perturbations. Pour
rendre cette sensibilité visible, le *$\varepsilon$-pseudospectre* rassemble
tous les nombres complexes qui deviennent valeurs propres de
$\mathbf{A}+\mathbf{E}$ pour une certaine perturbation $\mathbf{E}$ de norme
spectrale au plus $\varepsilon$. Commodément, ce même ensemble se calcule
directement à partir de la *résolvante* $(z\mathbf{I}-\mathbf{A})^{-1}$ :

<!--en:dd534921-->
où la norme de la résolvante est par convention infinie aux valeurs propres de
$\mathbf{A}$ elle-même. Démontrer l'équivalence de ces deux définitions fait
l'objet de l'exercice
:exref:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`. Pour une
matrice normale, la norme de la résolvante en $z$ est simplement l'inverse de
la distance de $z$ à la valeur propre la plus proche, de sorte que
$\Lambda_\varepsilon(\mathbf{A})$ n'est autre que la réunion des disques de
rayon $\varepsilon$ centrés aux valeurs propres. Pour une matrice non normale
telle que $\mathbf{M}$, la norme de la résolvante peut être considérablement
plus grande, comme nous pouvons le vérifier en $z=1$ sur le cercle unité.

<!--en:d13b722a-->
Pour $\boldsymbol{\Lambda}$, la norme de la résolvante vaut $10$, soit
l'inverse de la distance $0.1$ entre $1$ et la valeur propre $0.9$. Pour
$\mathbf{M}$, elle bondit à $200.3$ : une infime perturbation d'amplitude
$1/200.3\approx 0.005$ suffit déjà à pousser une valeur propre de $\mathbf{M}$
sur le cercle unité, alors que $\boldsymbol{\Lambda}$ exige une perturbation
vingt fois plus grande, de taille $0.1$ (panneau droit de la
:numref:`fig_mdl-la-transient-growth`). Comme les erreurs d'arrondi en virgule
flottante agissent à la manière d'une petite perturbation des coefficients de
la matrice, les valeurs propres calculées numériquement pour une matrice
fortement non normale peuvent se révéler étonnamment imprécises. La
:numref:`sec_mdl-linear-algebra-further-reading` prolonge cette discussion avec
le théorème matriciel de Kreiss.

<!--en:430b18b7-->
### Produits de jacobiennes

<!--en:0f25ecc4-->
Jusqu'ici, nous avons multiplié un vecteur de façon répétée par la *même*
matrice. Les réseaux de neurones récurrents (:numref:`sec_bptt`) mettent en
défaut jusqu'à cette hypothèse. Une couche récurrente met à jour son état caché
selon $\mathbf{h}_t=\phi(\mathbf{W}\mathbf{h}_{t-1}+\cdots)$, en réutilisant la
même matrice de poids $\mathbf{W}$ à chaque pas, mais la rétropropagation dans
le temps multiplie le gradient par la suite des jacobiennes instantanées
$\mathbf{D}_t=\partial\mathbf{h}_t/\partial\mathbf{h}_{t-1}$ :

<!--en:374b355b-->
Comme la non-linéarité $\phi$ est évaluée en un état caché différent à chaque
pas de temps, les jacobiennes $\mathbf{D}_1,\ldots,\mathbf{D}_T$ sont des
matrices distinctes, et la théorie des puissances d'une unique matrice ne
s'applique plus.

<!--en:959ff8d5-->
De fait, les rayons spectraux des facteurs pris isolément ne nous apprennent
strictement rien sur leur produit. Considérons les deux matrices $2\times 2$

<!--en:c04b4aa4-->
Les matrices $\mathbf{D}_1$ et $\mathbf{D}_2$ sont toutes deux nilpotentes de
rayon spectral $\rho=0$, de sorte que toute puissance de l'une ou de l'autre
s'annule dès le deuxième pas. Pourtant, leur produit a pour rayon spectral
$\rho=4$ : $\mathbf{D}_1$ recopie la seconde coordonnée dans la première tout
en la doublant, et $\mathbf{D}_2$ la renvoie aussitôt dans la seconde en la
doublant de nouveau.

<!--en:a8f2515a-->
Il est donc précieux de bien distinguer trois quantités lorsqu'on étudie des
applications linéaires itérées. Le *rayon spectral* donne le taux de croissance
asymptotique des puissances d'une unique matrice fixe. La *norme spectrale*
borne tout produit fini de matrices variables, car la sous-multiplicativité
fournit $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2\le\prod_t\|\mathbf{D}_t\|_2$
(dans notre exemple, $4\le 2\cdot 2$). Enfin, le *plus grand exposant de
Lyapunov*

<!--en:f2ae87c8-->
mesure le taux moyen de croissance logarithmique par pas le long d'un long
produit de matrices variables. Lorsque les facteurs sont des matrices
aléatoires indépendantes et identiquement distribuées, cette limite existe avec
probabilité un sous des hypothèses peu restrictives
:cite:`Furstenberg.Kesten.1960`.

<!--en:fbe5d67d-->
Lorsqu'un gradient remonte une suite de jacobiennes telle que $\mu>0$, il croît
exponentiellement et explose ; lorsque $\mu<0$, il décroît exponentiellement et
s'évanouit :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`. Remarquons
que les remèdes classiques de l'apprentissage profond agissent sur les normes
et les jacobiennes plutôt que sur les valeurs propres. L'initialisation
orthogonale :cite:`Saxe.McClelland.Ganguli.2014` choisit une matrice de poids
orthogonale afin qu'une récurrence linéaire préserve la norme euclidienne de
tout vecteur à chaque pas, garantie bien plus forte que $\rho=1$. L'écrêtage du
gradient plafonne directement la norme du gradient à l'issue de la
rétropropagation. Enfin, les architectures à portes telles que les LSTM et les
GRU modifient les jacobiennes elles-mêmes en aménageant des chemins le long
desquels certaines directions sélectionnées se propagent avec des facteurs
proches de $1$ (:numref:`subsec_bptt-gradient-pathologies`).

<!--en:3f1f985e-->
### Matrices aléatoires à l'initialisation

<!--en:8c5e8c7e-->
Quelle taille atteignent le rayon spectral et la norme spectrale pour les
matrices de poids aléatoires d'un réseau de neurones fraîchement initialisé ?
Considérons une matrice $\mathbf{A}$ de taille $n\times n$ à coefficients
gaussiens centrés réduits indépendants, appelée *ensemble de Ginibre* réel
:cite:`Ginibre.1965`. Lorsque $n\to\infty$, ses valeurs propres rééchelonnées
par $1/\sqrt{n}$ se répartissent uniformément sur le disque unité du plan
complexe. C'est la *loi du cercle*, démontrée en toute généralité par
:citet:`Tao.Vu.2010` pour des coefficients indépendants et identiquement
distribués de moyenne $0$ et de variance $1$. La loi du cercle indique où se
concentrent presque toutes les valeurs propres, sans toutefois exclure à elle
seule quelques valeurs aberrantes isolées. Un théorème distinct établit
qu'aucune valeur aberrante ne s'échappe du cercle unité, de sorte que
$\rho(\mathbf{A})/\sqrt{n}\to 1$ avec probabilité un :cite:`Geman.1986`.

<!--en:7a366850-->
La norme spectrale se comporte tout autrement :
$\|\mathbf{A}\|_2/\sqrt{n}\to 2$ :cite:`Yin.Bai.Krishnaiah.1988`. C'est un cas
particulier de la loi de Marchenko-Pastur
(:numref:`subsec_mdl-sample-covariance-mp`) pour un rapport de forme $c=1$ : la
plus grande valeur propre de $\tfrac1n\mathbf{A}^\top\mathbf{A}$ converge vers
le bord supérieur $(1+\sqrt{c})^2=4$, et $\|\mathbf{A}\|_2^2$ vaut simplement
$n$ fois cette valeur propre. Dès $n=1000$, un unique tirage aléatoire tombe
tout près de ces deux limites asymptotiques.

<!--en:aac88fc8-->
Pour $n$ grand, le rayon spectral se situe à quelques pour cent de $\sqrt{n}$
tandis que l'étirement maximal avoisine $2\sqrt{n}$ : une matrice gaussienne
aléatoire étire certains vecteurs deux fois plus loin que ses valeurs propres
ne le laisseraient penser. Les schémas d'initialisation usuels divisent les
poids aléatoires par $\sqrt{\textrm{fan-in}}$ pour une tout autre raison. Avec
des coefficients de variance $1/n$, nous obtenons
$\mathbb{E}\|\mathbf{A}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ pour tout vecteur fixé
$\mathbf{x}$, de sorte que les carrés des normes sont préservés en moyenne.
Avoir un rayon spectral voisin de $1$ n'est qu'un effet secondaire et, comme
l'a montré la :numref:`subsec_mdl-jacobian-products`, cela ne contrôle nullement
un produit de matrices distinctes. Fait surprenant, un long produit de matrices
indépendantes dotées exactement de cette mise à l'échelle *contracte* un
vecteur typique, donnant $\mu<0$, alors même que chaque facteur individuel
préserve en moyenne le carré de la norme. L'explication tient à la concavité du
logarithme : pour un vecteur unitaire $\mathbf{x}$, l'espérance de
$\log\|\mathbf{A}\mathbf{x}\|^2$ est strictement inférieure au logarithme de
l'espérance de $\|\mathbf{A}\mathbf{x}\|^2$ (qui vaut $\log 1 = 0$), or ce sont
les logarithmes qui s'additionnent le long d'un produit profond (exercice
:exref:`ex_mdl-eigendecomposition-lyapunov-random-products`).

<!--en:167805fb-->
Aussi bien la matrice non normale $\mathbf{M}$ que la matrice gaussienne
aléatoire conduisent au même constat : les valeurs propres nous renseignent
bien peu sur l'ampleur avec laquelle une matrice étire les vecteurs sur un
nombre fini d'étapes, et pour les matrices rectangulaires les valeurs propres
n'existent même pas. Pour mesurer directement l'étirement d'une matrice
quelconque, quelle que soit sa forme, nous nous tournons à présent vers les
valeurs singulières de la :numref:`sec_mdl-svd-low-rank`.

<!--en:30ac03ff-->
## Résumé

<!--en:3e86da7d-->
Même sans factoriser une matrice, les disques de Gershgorin localisent ses
valeurs propres directement à partir de ses coefficients, et la méthode de la
puissance itérée extrait le couple propre dominant au taux géométrique
$|\lambda_2/\lambda_1|$, mécanisme au cœur de PageRank. Le rayon spectral
$\rho(\mathbf{A})$ régit le taux de croissance asymptotique des puissances
d'une unique matrice fixée, et rien de plus : une matrice non normale peut
croître fortement avant de s'amortir, et les valeurs propres de facteurs pris
isolément ne révèlent rien sur un produit de matrices variables. Pour les
produits d'applications variables, la norme spectrale borne les étapes finies
et le plus grand exposant de Lyapunov fournit le taux moyen à long terme. Une
matrice gaussienne aléatoire de taille $n\times n$ à l'initialisation illustre
concrètement l'écart entre valeurs propres et étirement : son rayon spectral
avoisine $\sqrt{n}$, tandis que sa norme spectrale avoisine $2\sqrt{n}$.

<!--en:2294243a-->
## Exercices

<!--en:360736b9-->
1. **Rayon spectral et normes.** Le rayon spectral minore toute puissance d'une
   matrice, et pour les matrices normales il la majore également.
    1. Montrez que $\rho(\mathbf{A})\le\|\mathbf{A}^k\|_2^{1/k}$ pour toute
       matrice carrée $\mathbf{A}$ et tout $k\ge1$.
    1. La chaîne d'égalités de l':eqref:`eq_mdl-normal-power-norm` utilise deux
       propriétés sans démonstration. Montrez que
       $\|\mathbf{U}\mathbf{X}\mathbf{U}^*\|_2=\|\mathbf{X}\|_2$ pour toute
       matrice unitaire $\mathbf{U}$ et toute matrice carrée $\mathbf{X}$, et
       que la norme spectrale d'une matrice diagonale est le plus grand module
       de ses coefficients diagonaux.
    1. Montrez que la réciproque de l':eqref:`eq_mdl-normal-power-norm` est
       fausse : trouvez une matrice $3\times3$ qui n'est pas normale mais
       vérifie $\|\mathbf{A}^k\|_2=\rho(\mathbf{A})^k$ pour tout $k\ge1$.
    1. Pour un réel $t>0$ donné, construisez une matrice diagonalisable
       $2\times2$ de rayon spectral $1/2$ telle que $\|\mathbf{A}\|_2>t$.
   :exlabel:`ex_mdl-eigendecomposition-spectral-radius-norms`

<!--en:97b33b61-->
1. [code] **Vitesses de convergence de la méthode de la puissance itérée.** Soit
   $\mathbf{S}$ la matrice de la :numref:`fig_mdl-la-power-iter`.
    1. D'après l':eqref:`eq_mdl-power-iter`, l'écart directionnel entre l'itéré
       et $\mathbf{v}_1$ décroît au taux $|\lambda_2/\lambda_1|=1/3$. Combien
       d'itérations faut-il pour le diviser par un facteur $100$ ?
    1. Soit $\mathbf{A}$ une matrice symétrique de vecteur propre unitaire
       $\mathbf{v}_1$ associé à $\lambda_1$, et posez
       $\mathbf{x}=\mathbf{v}_1+\delta\mathbf{u}$ pour un vecteur unitaire
       $\mathbf{u}$ orthogonal à $\mathbf{v}_1$. Montrez que le quotient de
       Rayleigh de la :numref:`subsec_mdl-rayleigh` vérifie
       $R(\mathbf{x})-\lambda_1=O(\delta^2)$, sans terme linéaire en $\delta$.
       À quel taux le quotient de Rayleigh des itérés de la méthode de la
       puissance itérée converge-t-il dès lors vers $\lambda_1$ ? À quel endroit le
       raisonnement utilise-t-il la symétrie de $\mathbf A$ ?
    1. Répétez l'expérience de la :numref:`fig_mdl-la-power-iter` pour la
       matrice $\left(\begin{smallmatrix}1&0.1\\0.1&1\end{smallmatrix}\right)$,
       qui possède les mêmes vecteurs propres que $\mathbf S$ et pour valeurs
       propres 1,1 et 0,9 en partant d'un vecteur initial aléatoire. Tracez le
       sinus de l'angle avec $\mathbf v_1$ ainsi que l'erreur du quotient de
       Rayleigh en échelle logarithmique sur 30 pas. Prédisez les deux pentes
       et le nombre de pas nécessaires à chaque erreur pour être divisée par un
       facteur 100, puis expliquez pourquoi cette matrice converge tellement
       plus lentement que $\mathbf S$.
   :exlabel:`ex_mdl-eigendecomposition-power-iteration-rates`

<!--en:0a32180b-->
1. [code] **Pseudospectres et croissance transitoire.** ● Soient $\mathbf{M}$
   la matrice non normale de l':eqref:`eq_mdl-nonnormal-example` et
   $\boldsymbol\Lambda=\operatorname{diag}(0.9,0.8)$ la matrice normale ayant
   les mêmes valeurs propres, comme à la :numref:`subsec_mdl-transient-growth`.
    1. Démontrez l'égalité des deux ensembles de
       l':eqref:`eq_mdl-pseudospectrum`. Montrez d'abord que
       $\|(z\mathbf I-\mathbf A)^{-1}\|_2=1/\sigma_{\min}(z\mathbf I-\mathbf A)$,
       où $\sigma_{\min}(\mathbf X)=\min_{\|\mathbf x\|=1}\|\mathbf X\mathbf x\|$.
       Pour la première inclusion, prenez deux vecteurs unitaires $\mathbf u$
       et $\mathbf v$ vérifiant $(z\mathbf{I}-\mathbf{A})\mathbf{v}=\sigma\mathbf{u}$
       avec $\sigma=\sigma_{\min}(z\mathbf I-\mathbf A)$, et montrez que $z$
       est valeur propre de $\mathbf{A}+\sigma\mathbf{u}\mathbf{v}^*$. Pour
       l'inclusion réciproque, appliquez
       $(z\mathbf I-\mathbf A)\mathbf x=\mathbf E\mathbf x$ à un vecteur propre
       $\mathbf x$ de $\mathbf A+\mathbf E$. À l'aide des normes de la
       résolvante affichées à la :numref:`subsec_mdl-pseudospectra`, quelle
       taille de perturbation fait de $z=1$ une valeur propre d'une version
       perturbée de $\mathbf{M}$, et quelle taille faut-il pour
       $\boldsymbol\Lambda$ ?
    1. Supposez que $\|\mathbf{A}^k\|_2\le K_0$ pour tout $k\ge0$. Montrez que
       pour $|z|>1$, la série $\sum_{k\ge0}\mathbf{A}^k/z^{k+1}$ converge vers
       $(z\mathbf{I}-\mathbf{A})^{-1}$, et déduisez-en que

       $$
       \sup_{k\ge0}\|\mathbf{A}^k\|_2\;\ge\;K(\mathbf{A})=\sup_{|z|>1}\,(|z|-1)\,\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2 .
       $$

       La quantité $K(\mathbf{A})$ est appelée constante de Kreiss. Reformulez
       cette minoration en termes de pseudospectres : si
       $\Lambda_\varepsilon(\mathbf{A})$ contient un point situé à une distance
       $\delta$ à l'extérieur du cercle unité, quelle taille minimale doit
       atteindre au moins une puissance de $\mathbf{A}$ ?
    1. Évaluez numériquement $K(\mathbf{M})$ sur une grille de points $z$ tels
       que $|z|>1$, et comparez le résultat à la plus grande norme
       $\|\mathbf{M}^k\|_2$ affichée à la
       :numref:`subsec_mdl-transient-growth`. Calculez $K(\boldsymbol\Lambda)$
       à la main.
   :exlabel:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`

<!--en:3196912e-->
1. [code] **Amortissement dans PageRank.** ● Soient $\mathbf{P}$ une matrice
   stochastique par colonnes de taille $n\times n$ et
   $\mathbf{G}=\alpha\mathbf{P}+(1-\alpha)\tfrac1n\mathbf{1}\mathbf{1}^\top$
   avec $0<\alpha<1$, la matrice amortie de la :numref:`subsec_mdl-pagerank`.
    1. Soit $\mathbf{P}\mathbf{x}=\lambda\mathbf{x}$. Montrez que
       $\mathbf{1}^\top\mathbf{x}=0$ dès que $\lambda\neq1$, et que
       $\mathbf{G}\mathbf{x}=\alpha\lambda\mathbf{x}$ dès que
       $\mathbf{1}^\top\mathbf{x}=0$.
    1. La valeur propre $1$ de $\mathbf{P}$ peut être multiple, comme c'est le
       cas lorsque les liens se scindent en poches déconnectées. Vous pourrez
       admettre que toute matrice stochastique par colonnes $\mathbf P$ possède
       un vecteur propre à coordonnées positives ou nulles associé à la valeur
       propre 1 (une distribution stationnaire). Montrez que les vecteurs
       $\mathbf{x}$ de ce sous-espace propre vérifiant
       $\mathbf{1}^\top\mathbf{x}=0$ forment un sous-espace de dimension égale
       à celle du sous-espace propre diminuée d'une unité. Concluez que, pour
       $\mathbf{P}$ diagonalisable, les valeurs propres de $\mathbf{G}$ sont
       $1$ et $\alpha\lambda_2(\mathbf{P}),\ldots,\alpha\lambda_n(\mathbf{P})$,
       ce qui fournit la borne $|\lambda_2(\mathbf{G})|\le\alpha$ établie par
       :citet:`Haveliwala.Kamvar.2003`.
    1. Quatre pages forment un cycle orienté $1\to2\to3\to4\to1$. Déterminez
       les valeurs propres de leur matrice de liens $\mathbf{P}$. Pourquoi la
       méthode de la puissance itérée non amortie initialisée sur la page $1$ ne
       converge-t-elle jamais ?
    1. Avec $\alpha=0.85$ sur le cycle de la question (c), exécutez la méthode
       de la puissance itérée sur $\mathbf{G}$ à partir de la page $1$ et comptez le
       nombre d'itérations nécessaires pour que la distance $\ell_1$ à la
       distribution stationnaire passe sous $10^{-8}$. Comparez avec la
       prédiction $0.85^k\le10^{-8}$ issue de (b).
    1. Vérifiez numériquement sur l'exemple à trois pages de la
       :numref:`subsec_mdl-pagerank` que les valeurs propres de $\mathbf G$
       valent $\alpha$ fois celles de $\mathbf P$, hormis la valeur propre 1,
       et que la distribution stationnaire passe de $(0.3,0.4,0.3)$ à environ
       $(0.303,0.394,0.303)$. Pourquoi l'amortissement la rapproche-t-il de la
       distribution uniforme ?
   :exlabel:`ex_mdl-eigendecomposition-pagerank-damping`

<!--en:693ae722-->
1. [code] **Exposants de Lyapunov de produits aléatoires.** ●● Soient
   $\mathbf{D}_1,\mathbf{D}_2,\ldots$ des matrices indépendantes de taille
   $n\times n$ à coefficients indépendants $\mathcal{N}(0,1/n)$, modèle
   linéaire des jacobiennes d'un réseau profond initialisé selon la variance
   entrante, et soit $\mathbf{x}_0$ un vecteur unitaire. D'après la
   :numref:`subsec_mdl-random-matrices`, chaque facteur possède un rayon
   spectral proche de $1$ pour $n$ grand. La
   :numref:`subsec_mdl-jacobian-products` résume la croissance du produit par
   son plus grand exposant de Lyapunov

   $$
   \mu=\lim_{T\to\infty}\frac1T\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|,
   $$

   qui existe avec probabilité un d'après le théorème de Furstenberg et Kesten.
    1. Montrez que $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ pour
       tout vecteur fixé $\mathbf{x}$, de sorte que cette mise à l'échelle
       préserve les carrés des normes en moyenne.
    1. Posez $\mathbf{u}_0=\mathbf{x}_0$ et
       $\mathbf{u}_t=\mathbf{x}_t/\|\mathbf{x}_t\|$ pour les itérés
       $\mathbf{x}_t=\mathbf{D}_t\cdots\mathbf{D}_1\mathbf{x}_0$. Sachant
       $\mathbf{D}_1,\ldots,\mathbf{D}_{t-1}$, quelle est la loi de
       $n\|\mathbf{D}_t\mathbf{u}_{t-1}\|^2$ ? Déduisez-en une écriture de
       $\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ comme somme de
       termes indépendants. À l'aide de l'identité
       $\mathbb{E}\log\chi^2_n=\psi(n/2)+\log2$, où $\psi$ désigne la fonction
       digamma, établissez la formule explicite obtenue par
       :citet:`Cohen.Newman.1984`

       $$
       \mu=\tfrac12\bigl(\psi(n/2)+\log2-\log n\bigr).
       $$

    1. Montrez que $\mu<0$ pour tout $n$, bien que (a) soit vérifiée. Évaluez
       $\mu$ explicitement pour $n=1$ en utilisant
       $\psi(1/2)=-\gamma_{\textrm{E}}-2\log2$, où
       $\gamma_{\textrm{E}}\approx0.5772$ est la constante d'Euler. À l'aide du
       développement $\psi(x)=\log x-\tfrac1{2x}+O(x^{-2})$, montrez que
       $\mu\approx-1/(2n)$ lorsque $n$ est grand.
    1. Simulez $T=10^4$ pas avec renormalisation pour $n\in\{1,2,5,50\}$, et
       comparez l'exposant mesuré à la formule de (b) ainsi qu'aux logarithmes
       du rayon spectral et de la plus grande valeur singulière d'un facteur
       isolé. Par quel facteur une entrée typique est-elle contractée dans un
       réseau linéaire de largeur $50$ et de profondeur $100$ sous cette
       initialisation ? Que révèle cette comparaison sur les trois quantités de
       la :numref:`subsec_mdl-jacobian-products` ?
   :exlabel:`ex_mdl-eigendecomposition-lyapunov-random-products`

<!--en:fb71d175-->
[Discussions](https://d2l.discourse.group/t/36876)

<!--en:6a644630-->
Spectres en pratique<br>**Disques de Gershgorin · méthode de la puissance itérée et PageRank · croissance transitoire non normale · produits de jacobiennes · matrices aléatoires**

<!--en:363792c5-->
::: {.slide title="Matrices à un milliard de lignes et valeurs propres trompeuses"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:02f75663-->
- **La taille interdit toute factorisation en $O(n^3)$ :** à l'échelle du Web ou des LLM, seuls les produits matrice-vecteur $\mathbf{A}\mathbf{v}$ demeurent abordables.

<!--en:faea6a4b-->
- **Croissance transitoire à horizon fini :** même lorsque tous les $|\lambda_i| < 1$, les puissances non normales $\|\mathbf{M}^k\|_2$ peuvent décupler avant de décroître.

<!--en:5518b10c-->
- **Jacobiennes variables en BPTT :** la rétropropagation récurrente multiplie $T$ matrices distinctes $\mathbf{D}_1^\top\cdots\mathbf{D}_T^\top$ dont les valeurs propres individuelles ne garantissent rien.

<!--en:75657658-->
::: {.slide title="Les disques de Gershgorin encadrent les valeurs propres à partir des coefficients"}

<!--en:f76e120b-->
[Localisation des valeurs propres]{.kicker}

<!--en:debe8bad-->
- **Disques par sommes de lignes :** pour chaque ligne $i$ de $\mathbf{A}$, le disque $\mathcal{D}_i$ a pour centre $a_{ii}$ et pour rayon $r_i = \sum_{j \neq i} |a_{ij}|$.

<!--en:3b253ada-->
- **Démonstration en trois lignes :** si $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ et $|v_i| = \max_j |v_j| > 0$, la ligne $i$ donne $(\lambda - a_{ii})v_i = \sum_{j \neq i} a_{ij}v_j$, d'où :
  $$|\lambda - a_{ii}| \le \sum_{j \neq i} |a_{ij}|\,\frac{|v_j|}{|v_i|} \le r_i$$

<!--en:4068d52a-->
- **Composantes connexes et dominance diagonale :** une réunion connexe de $m$ disques disjointe des autres enferme $m$ valeurs propres ; si $a_{ii} > r_i$ pour tout $i$, $0 \notin \bigcup_i \mathcal{D}_i$ donc $\mathbf{A}$ est inversible (et définie positive si elle est symétrique).

<!--en:6b25c62d-->
::: {.slide title="Vérifier les disques de Gershgorin sur une matrice 3×3"}

<!--en:f76e120b-2-->
[Localisation des valeurs propres]{.kicker}

<!--en:2d7278cd-->
Pour $\mathbf{A} = \left(\begin{smallmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{smallmatrix}\right)$, les deux disques chevauchants autour de $4$ enferment la paire complexe $3.99 \pm 0.96i$, tandis que le disque isolé autour de $1$ enferme $1.03$ :

<!--en:21d294f6-->
**Quasi-optimalité :** les valeurs propres complexes se situent à une distance $0.96$ du centre $4$, effleurant presque le bord de rayon $1$ du premier disque.

<!--en:94379014-->
::: {.slide title="La méthode de la puissance itérée extrait le couple propre dominant"}

<!--en:69eb0e75-->
[Calcul de valeurs propres à grande échelle]{.kicker}

<!--en:6d55e295-->
- **Multiplications répétées et normalisation :** lorsque $|\lambda_1| > |\lambda_2| \ge \cdots \ge |\lambda_n|$ et que $\mathbf{v}_0 = \sum_i c_i\mathbf{v}_i$ vérifie $c_1 \neq 0$, mettre $\lambda_1^k$ en facteur donne :
  $$\mathbf{A}^k\mathbf{v}_0 = \lambda_1^k\Bigl(c_1\mathbf{v}_1 + \sum_{i \ge 2} c_i\Bigl(\frac{\lambda_i}{\lambda_1}\Bigr)^k \mathbf{v}_i\Bigr)$$

<!--en:905f40ba-->
- **Vitesse linéaire sur la direction ($|\lambda_2/\lambda_1|^k$) :** la normalisation $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|$ aligne $\mathbf{v}_k$ sur $\mathbf{v}_1$ au taux géométrique $|\lambda_2/\lambda_1|$ ($1/3$ par pas sur $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$).

<!--en:9d267347-->
- **Vitesse quadratique de Rayleigh ($|\lambda_2/\lambda_1|^{2k}$) :** pour $\mathbf{A}$ symétrique, l'orthogonalité des vecteurs propres fait qu'une erreur angulaire $\delta$ ne décale $R(\mathbf{v}_k)$ que de $O(\delta^2)$ ($1/9$ par pas sur $\mathbf{S}$).

<!--en:d9168e09-->
::: {.slide title="La méthode de la puissance itérée en code et ses cas d'échec"}

<!--en:9a5869a5-->
[Méthode de la puissance itérée]{.kicker}

<!--en:0617b8d9-->
Sur une matrice strictement positive $5 \times 5$, 200 pas de la méthode de la puissance itérée retrouvent $|\lambda_1|$ à 10 décimales près, tandis que les matrices dont le plus grand module provient d'une paire complexe conjuguée ne stabilisent jamais leur direction :

<!--en:2c28ae53-->
**Matrices strictement positives contre matrices gaussiennes :** sur $10{,}000$ tirages aléatoires $5 \times 5$, les matrices uniformes à coefficients strictement positifs possèdent une valeur propre réelle strictement dominante dans $100\%$ des cas (rapport spectral entre $0.14$ et $0.37$), tandis que les matrices gaussiennes centrées réduites présentent une paire dominante complexe dans $\sim 40\%$ des cas, faisant osciller indéfiniment le rapport des normes.

<!--en:27aac536-->
::: {.slide title="PageRank et le théorème de Perron-Frobenius"}

<!--en:4c92166b-->
[Vecteurs propres à l'échelle du Web]{.kicker}

<!--en:e579a3e5-->
- **Perron-Frobenius :** toute matrice à coefficients strictement positifs admet une unique valeur propre réelle strictement dominante $\lambda_1 = \rho(\mathbf{A})$ associée à un vecteur propre strictement positif.

<!--en:00a3ec43-->
- **Matrice de Google amortie ($\alpha = 0.85$) :** combiner la matrice stochastique par colonnes $\mathbf{P}$ avec une téléportation uniforme $\mathbf{G} = \alpha\mathbf{P} + (1-\alpha)\tfrac{1}{n}\mathbf{1}\mathbf{1}^\top$ brise les culs-de-sac et les cycles en garantissant $|\lambda_2(\mathbf{G})| \le 0.85$.

<!--en:a0b7fd87-->
- **Balayage creux :** évalue $\mathbf{G}\mathbf{p} = \alpha\mathbf{P}\mathbf{p} + \tfrac{1-\alpha}{n}\mathbf{1}$ en temps proportionnel au nombre de liens ($O(\text{edges})$).

<!--en:a9f1a7cf-->
::: {.slide title="Le rayon spectral ne régit que la limite asymptotique"}

<!--en:9248b6ab-->
[Itération et stabilité]{.kicker}

<!--en:4888cdff-->
- **Formule de Gelfand :** $\rho(\mathbf{A}) = \max_i |\lambda_i| = \lim_{k\to\infty} \|\mathbf{A}^k\|^{1/k}$ ne fixe que le taux asymptotique lorsque $k \to \infty$.

<!--en:235ccd88-->
- **Pourquoi $\rho \le 1$ échoue à $k$ fini :** le cisaillement $\mathbf{T}$ vérifie $\rho = 1$ mais $\|\mathbf{T}^k\|_2 \sim k \to \infty$, et $\mathbf{J}_2(0.99)$ vérifie $\rho = 0.99 < 1$ mais grimpe jusqu'à $37$ en $k = 100$.

<!--en:614a4031-->
::: {.slide title="Matrices normales contre amplification non normale"}

<!--en:77049e3b-->
[Applications normales et non normales]{.kicker}

<!--en:1f9bb4bd-->
- **Matrice normale ($\mathbf{A}^\top\mathbf{A} = \mathbf{A}\mathbf{A}^\top$) :** une base propre unitaire $\mathbf{A} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ garantit $\|\mathbf{A}^k\|_2 = \rho(\mathbf{A})^k$ à chaque étape $k$.

<!--en:9f12ec49-->
- **Borne non normale :** lorsque les vecteurs propres ne sont pas orthogonaux, $\|\mathbf{A}^k\|_2 \le \kappa_2(\mathbf{V})\rho(\mathbf{A})^k$.

<!--en:35e37ed0-->
- **Rupture de compensation :** des vecteurs propres presque colinéaires ($\kappa_2(\mathbf{V}) \gg 1$) engendrent d'immenses composantes opposées à $k = 0$ qui se découplent aux pas finis $k$.

<!--en:6118cb1f-->
::: {.slide title="Croissance transitoire issue de vecteurs propres presque colinéaires"}

<!--en:dbba610a-->
[Dynamique non normale]{.kicker}

<!--en:ee57fef8-->
- **Valeurs propres distinctes à l'intérieur du disque unité :** $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ a pour valeurs propres $\lambda_1 = 0.9$ et $\lambda_2 = 0.8$, avec des vecteurs propres $\mathbf{v}_1 = (1, 0)$ et $\mathbf{v}_2 = (-40, 1)$ séparés de seulement $1.4^\circ$.

<!--en:8e39f269-->
- **Rupture de compensation :** écrire $\mathbf{e}_2 = (0, 1) = 40\mathbf{v}_1 + \mathbf{v}_2$ donne :
  $$\mathbf{M}^k\mathbf{e}_2 = \begin{bmatrix}40(0.9^k - 0.8^k) \\ 0.8^k\end{bmatrix}$$

<!--en:47f4a7ef-->
- **Pic décuplé en $k = 6$ :** comme $0.8^k$ décroît plus vite que $0.9^k$, la différence culmine à $\|\mathbf{M}^6\|_2 \approx 10.8$ avant de s'amortir.

<!--en:8a6d6298-->
::: {.slide title="Comparer la matrice non normale M à la matrice normale Λ en code"}

<!--en:dbba610a-2-->
[Dynamique non normale]{.kicker}

<!--en:5172015d-->
Bien que $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ et $\boldsymbol{\Lambda} = \operatorname{diag}(0.9, 0.8)$ partagent exactement les mêmes valeurs propres, $\boldsymbol{\Lambda}^k$ se contracte de façon monotone dès l'étape 1 tandis que $\mathbf{M}^k$ produit une amplification d'un facteur dix :

<!--en:5b4b919d-->
::: {.slide title="Pseudospectres et sensibilité des valeurs propres"}

<!--en:f3abd0d1-->
[Diagnostics de non-normalité]{.kicker}

<!--en:39d21b5e-->
- **$\varepsilon$-pseudospectre $\Lambda_\varepsilon(\mathbf{A})$ :** ensemble des $z \in \mathbb{C}$ qui sont valeurs propres de $\mathbf{A} + \mathbf{E}$ pour une perturbation $\|\mathbf{E}\|_2 \le \varepsilon$, soit de façon équivalente les points où la norme de la résolvante vérifie :
  $$\|(z\mathbf{I} - \mathbf{A})^{-1}\|_2 \ge \frac{1}{\varepsilon}$$

<!--en:cb394462-->
- **Disques normaux contre renflement non normal :** en $z = 1$, $\|(\mathbf{I} - \boldsymbol{\Lambda})^{-1}\|_2 = 1/(1 - 0.9) = 10$, tandis que $\|(\mathbf{I} - \mathbf{M})^{-1}\|_2 = 200.3$ : une infime perturbation d'amplitude $\varepsilon \approx 0.005$ suffit à pousser une valeur propre de $\mathbf{M}$ sur le cercle unité.

<!--en:0c305e28-->
::: {.slide title="Produits de jacobiennes variables dans les réseaux récurrents"}

<!--en:6e8ced2d-->
[Rétropropagation dans le temps]{.kicker}

<!--en:c6bc1682-->
- **Jacobiennes variables en BPTT :** la rétropropagation multiplie $T$ matrices instantanées distinctes $\nabla_{\mathbf{h}_0}\mathcal{L} = \mathbf{D}_1^\top\mathbf{D}_2^\top\cdots\mathbf{D}_T^\top\nabla_{\mathbf{h}_T}\mathcal{L}$.

<!--en:51a52ce8-->
- **Un rayon spectral nul peut tout de même exploser :** les matrices nilpotentes $\mathbf{D}_1 = \left(\begin{smallmatrix}0&2\\0&0\end{smallmatrix}\right)$ et $\mathbf{D}_2 = \left(\begin{smallmatrix}0&0\\2&0\end{smallmatrix}\right)$ vérifient toutes deux $\rho = 0$, mais $\mathbf{D}_2\mathbf{D}_1 = \operatorname{diag}(0, 4)$ a pour rayon spectral $\rho = 4$ et explose comme $4^{T/2}$.

<!--en:2a03068a-->
::: {.slide title="Trois quantités pour les applications linéaires itérées"}

<!--en:b054dd38-->
[Hiérarchie de stabilité]{.kicker}

<!--en:0dd4b945-->
- **Rayon spectral $\rho(\mathbf{A})$ :** taux de croissance asymptotique ($k \to \infty$) des puissances d'*une unique* matrice fixée.

<!--en:f330e47e-->
- **Norme spectrale $\|\mathbf{A}\|_2 = \sigma_1$ :** étirement maximal en 1 pas ; borne les produits finis $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2 \le \prod_t \|\mathbf{D}_t\|_2$.

<!--en:362b268a-->
- **Plus grand exposant de Lyapunov $\mu$ :** taux exponentiel asymptotique $\lim_{T\to\infty}\frac{1}{T}\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ d'un produit de matrices variables.

<!--en:5fd65042-->
::: {.slide title="Matrices de poids aléatoires à l'initialisation"}

<!--en:35911c1c-->
[Théorie des matrices aléatoires]{.kicker}

<!--en:40ce8d1d-->
- **Loi du cercle contre étirement d'un facteur $2\times$ :** une matrice gaussienne $n \times n$ vérifie $\rho(\mathbf{A}) \approx \sqrt{n}$ mais présente un étirement maximal $\|\mathbf{A}\|_2 \approx 2\sqrt{n}$.

<!--en:bcc5f510-->
- **Paradoxe des produits profonds ($\mu < 0$) :** la mise à l'échelle par la variance entrante $\mathcal{N}(0, 1/n)$ préserve $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2 = \|\mathbf{x}\|^2$, mais la concavité de $\log$ fait décroître les produits profonds au taux $\mu \approx -1/(2n)$.

<!--en:7f1e7b86-->
::: {.slide title="Pourquoi l'apprentissage profond a maintenant besoin des valeurs singulières"}

<!--en:fc9c4e1c-->
[Transition vers la SVD]{.kicker}

<!--en:5718d64b-->
- **Quatre angles morts des valeurs propres :** les couches rectangulaires ($m \neq n$), les cisaillements défectifs, la croissance transitoire non normale et l'écart d'étirement d'un facteur $2\times$ des poids gaussiens aléatoires.

<!--en:1a3806a6-->
- **Le remède de la SVD (§{sec_mdl-svd-low-rank}) :** deux bases orthonormées distinctes en entrée ($\mathbf{V}$) et en sortie ($\mathbf{U}$) décomposent *toute* matrice en étirements positifs ou nuls $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$.

<!--en:c1b2f971-->
::: {.slide title="Vérification des acquis : disques, méthode de la puissance itérée et stabilité"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:548ea2c8-->
1. **Inversibilité par Gershgorin :** expliquer d'un coup d'œil à l'aide des disques de Gershgorin pourquoi $\mathbf{A} = \left(\begin{smallmatrix}5&-1&1\\2&6&-1\\0&1&4\end{smallmatrix}\right)$ est nécessairement inversible sans calculer son déterminant.

<!--en:492f2992-->
2. **Vitesse de la méthode de la puissance itérée :** pour une matrice symétrique $\mathbf{S}$ de valeurs propres $\lambda_1 = 3$ et $\lambda_2 = 1$, par quel facteur l'erreur sur le quotient de Rayleigh $3 - R(\mathbf{v}_k)$ est-elle divisée à chaque pas de la méthode de la puissance itérée ?

<!--en:a6dbd879-->
3. **Rayon spectral contre norme :** la condition $\rho(\mathbf{A}) \le 1$ garantit-elle que $\|\mathbf{A}^k\|_2$ reste bornée pour tout $k \ge 1$ ? Donner un contre-exemple de taille $2 \times 2$.

<!--en:32f0878e-->
**Réponses :**
**1.** Les trois disques associés aux lignes ont pour centres $5, 6, 4$ et pour rayons $2, 3, 1$ ; comme $a_{ii} > r_i$ sur chaque ligne, tous les disques résident dans $\operatorname{Re}(z) \ge 3 > 0$, de sorte que $0$ ne peut être valeur propre et que $\mathbf{A}$ est inversible.
**2.** L'erreur directionnelle est réduite d'un facteur $|\lambda_2/\lambda_1| = 1/3$ par pas, tandis que l'erreur sur le quotient de Rayleigh décroît au taux élevé au carré $(1/3)^2 = 1/9$ par pas.
**3.** Non : le cisaillement défectif $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ vérifie $\rho(\mathbf{T}) = 1$, alors que $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ a une norme $\|\mathbf{T}^k\|_2 \sim k \to \infty$.

<!--en:00ace665-->
::: {.slide title="Résumé : spectres en pratique"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:e125323f-->
- **Localisation et extraction des valeurs propres :** les disques de Gershgorin encadrent le spectre en $O(n^2)$, la méthode de la puissance itérée converge comme $|\lambda_2/\lambda_1|^k$ et l'amortissement de PageRank plafonne $|\lambda_2(\mathbf{G})| \le 0.85$.

<!--en:abed2638-->
- **Stabilité au-delà des valeurs propres :** les matrices non normales peuvent croître jusqu'à $\kappa_2(\mathbf{V})\rho(\mathbf{A})^k$, les jacobiennes variables en BPTT exigent normes spectrales et portes, et les matrices gaussiennes étirent jusqu'à $2\sqrt{n}$.
