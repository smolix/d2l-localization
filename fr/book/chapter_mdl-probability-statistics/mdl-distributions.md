<!--en:347eb5bd-->
# Lois de probabilité

<!--en:9c57a222-->
Dans la :numref:`sec_mdl-random_variables` et la :numref:`sec_mdl-joint-distributions`, nous avons développé un langage général pour décrire les grandeurs aléatoires : fonctions de masse de probabilité, densités, espérances et variances. Tout modèle prédictif d'apprentissage profond parle ce langage, qu'il le formule explicitement ou non. Un classifieur binaire produit un unique nombre, la probabilité que l'étiquette vaille 1. Un modèle de langage produit une probabilité pour chaque *jeton* (token) de son vocabulaire, sous la contrainte que leur somme vaille un. Un réseau de régression prédit un nombre réel et s'entraîne en minimisant l'erreur quadratique. Dans chaque cas, le modèle choisit implicitement une distribution de probabilité pour ses étiquettes, et ce choix détermine la fonction de perte qu'il minimise. Quelles sont ces lois, d'où viennent-elles, et comment calculons-nous leur moyenne et leur variance ?

<!--en:24211856-->
De façon surprenante, un simple lancer de pièce va nous guider à travers presque toute la réponse. Supposons qu'une pièce tombe sur face 9 fois en 13 lancers. Si la pièce est équilibrée, à quel point ce résultat est-il inhabituel ? Répondre à cette question exige de connaître la loi du nombre de faces obtenues lors de lancers répétés, qui se trouve être exactement la même loi que celle qui régit le nombre d'exemples de test correctement classés par un classifieur. Comme nous allons le voir sous peu, la probabilité d'observer 9 fois face est d'environ 9 %.

<!--en:c4e90364-->
L'idée centrale de cette section est qu'une poignée de lois fondamentales naissent toutes de cet unique lancer de pièce. Compter les faces sur un nombre fixé de lancers donne la loi binomiale. Considérer un grand nombre de lancers dont chacun ne tombe que rarement sur face conduit à la loi de Poisson, et le temps d'attente jusqu'au prochain événement rare suit la loi exponentielle. Additionner un grand nombre de lancers ordinaires puis les renormaliser produit la loi gaussienne. Comme chaque loi est construite à partir de briques plus simples, sa moyenne et sa variance découlent directement de sa construction, chaque fois au moyen d'un argument court et éclairant.

<!--en:2ce2354e-->
Choisir la bonne loi n'est pas une simple affaire de notation. Un modèle de comptage dont la variance est trop faible, par exemple, rendra trompeusement étroite chaque barre d'erreur qu'on en déduit. Trois résultats de cette section ont une portée qui dépasse largement son cadre : la limite de Poisson et ses temps d'attente, le théorème central limite et la formule de conditionnement des vecteurs gaussiens. À l'inverse, les lois uniforme discrète, gamma et de Laplace peuvent être survolées en première lecture.

<!--en:da4f12a7-->
La :numref:`fig_mdl-prob-family-tree` retrace la manière dont les lois que nous allons étudier se construisent les unes à partir des autres.

<!--en:3f030837-->
![Toutes les lois de cette section naissent d'un unique lancer de pièce. Les flèches pleines construisent une nouvelle loi (par sommation, temps d'attente, signe aléatoire, vecteur de coordonnées ou équiprobabilité), tandis que les flèches pointillées passent à la limite lorsque le nombre d'épreuves ou de points augmente. Les lois de Poisson et exponentielle décrivent le même flux d'événements, comptés sur des fenêtres ou chronométrés entre arrivées.](../img/mdl-prob-family-tree.svg)

<!--en:3ff3f687-->
## Lois discrètes

<!--en:c3ea68ea-->
Une variable aléatoire discrète prend ses valeurs dans un ensemble dénombrable, tel que $\{0,1\}$ ou $\{0,1,2,\dots\}$. Sa loi est définie par une fonction de masse de probabilité $P(X=k)\ge0$ vérifiant $\sum_k P(X=k)=1$. Sa moyenne vaut $\mathbb{E}[X]=\sum_k k\,P(X=k)$ et sa variance $\textrm{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2$. La :numref:`fig_mdl-prob-discrete-pmfs` donne un aperçu des lois discrètes que nous rencontrerons dans cette partie, évaluées sur nos exemples fil rouge.

<!--en:9b48a888-->
![Quatre fonctions de masse de probabilité sur les exemples fil rouge. Bernoulli$(9/13)$ : un unique lancer d'une pièce calée sur la fréquence observée de faces. Binomiale$(13,\frac{1}{2})$ : le nombre de faces en 13 lancers équilibrés, la tige orange mettant en évidence $P(X=9)=715/8192\approx0.087$. Poisson$(4)$ : requêtes par minute reçues par un serveur au rythme moyen de quatre. Une loi catégorielle sur quatre classes produite par les logits $(2, 1, 0.1, -1)$, représentée en regard de la probabilité uniforme $1/4$. Les lois binomiale et de Poisson culminent près de leurs moyennes ($6.5$ et $4$) et partagent une même échelle verticale ; les deux panneaux comptant moins d'issues en partagent une autre.](../img/mdl-prob-discrete-pmfs.svg)

<!--en:0c1a3cab-->
### Loi de Bernoulli

<!--en:ed5d7b19-->
La grandeur aléatoire la plus simple ne comporte que deux issues : une pièce tombe sur face ou sur pile, un utilisateur clique sur une publicité ou l'ignore, un classifieur prédit correctement ou non un exemple. Un seul nombre décrit entièrement cette expérience : la probabilité $p$ de l'issue portant l'étiquette $1$.

<!--en:c658080b-->
Une variable aléatoire de *Bernoulli* $X\sim\mathrm{Bernoulli}(p)$ prend la valeur $1$ avec la probabilité $p$ et la valeur $0$ avec la probabilité $1-p$, où $0\le p\le1$. Les deux cas se réunissent élégamment en une unique formule :

<!--en:7ae0cbce-->
Ici, l'exposant agit comme un interrupteur : lorsque $x=1$, la formule se réduit à $p$, et lorsque $x=0$, elle se réduit à $1-p$.

<!--en:26c8eb14-->
Les moments se calculent aisément (comme dans la :numref:`sec_prob`). La moyenne vaut simplement $\mathbb{E}[X]=1\cdot p + 0\cdot(1-p)=p$. Comme $X$ ne prend que les valeurs $0$ et $1$, nous avons $X^2=X$, de sorte que $\mathbb{E}[X^2]=p$ également. La variance vaut par conséquent $\textrm{Var}(X)=p-p^2=p(1-p)$, soit le produit des probabilités des deux issues. Elle s'annule lorsque l'issue est certaine ($p=0$ ou $p=1$) et atteint son maximum $\tfrac14$ pour une pièce équilibrée ($p=\tfrac12$).

<!--en:ea17f015-->
En apprentissage profond, un classifieur binaire produit une estimation $\hat p$ de la probabilité que l'étiquette $y$ soit égale à $1$. D'après l':eqref:`eq_mdl-bernoulli_pmf`, l'opposé de la log-probabilité qu'il attribue à l'étiquette observée s'écrit $-\log P(y)=-y\log\hat p-(1-y)\log(1-\hat p)$, ce qui n'est autre que la perte d'*entropie croisée binaire*. Entraîner un classifieur par entropie croisée binaire équivaut donc à ajuster une loi de Bernoulli sur chaque étiquette.

<!--en:4ae3db6c-->
Deux pièces distinctes interviendront dans ce qui suit, et il importe de ne pas les confondre. Notre question initiale porte sur une pièce équilibrée, $p=\tfrac12$. À l'opposé, la pièce dont la probabilité épouse nos données observées vérifie $p=9/13\approx0.69$, et un lancer unique de cette pièce a pour variance $\tfrac{9}{13}\cdot\tfrac{4}{13}\approx0.21$.

<!--en:1a7a39c2-->
### Loi binomiale

<!--en:203c61d6-->
Revenons à notre énigme initiale : nous cherchons la loi du nombre de faces obtenues en 13 lancers équilibrés, et en particulier la probabilité d'en observer 9.

<!--en:328d2b8d-->
Commençons par le plus petit cas non trivial, celui de deux lancers. Les quatre issues possibles sont PP, FP, PF et FF, ce qui donne

<!--en:deeb9016-->
Le facteur $2$ dans $P(X=1)$ compte les deux manières d'ordonner une face et un pile, et d'après la formule du binôme la somme des trois probabilités vaut $(p+1-p)^2=1$.

<!--en:6f945cdb-->
En général, le nombre de faces en $n$ lancers est la somme de $n$ variables indicatrices, à raison d'une par lancer. Si les lancers $X_1,\dots,X_n$ sont indépendants et suivent chacun la loi $\mathrm{Bernoulli}(p)$ avec le même paramètre $p$, leur somme suit la loi *binomiale* :

<!--en:cf7207ee-->
Il existe $\binom nk$ façons de choisir lesquels des $k$ lancers parmi $n$ tombent sur face et, par indépendance, chaque suite particulière a pour probabilité $p^k(1-p)^{n-k}$. Multiplier le nombre de suites par la probabilité de l'une d'entre elles donne la fonction de masse binomiale :

<!--en:f6b93e74-->
Pour $n=2$, on retrouve bien les trois probabilités ci-dessus. Pour notre pièce équilibrée, obtenir 9 fois face en 13 lancers peut se produire selon $\binom{13}{9}=715$ suites distinctes, chacune de probabilité $2^{-13}=1/8192$, d'où

<!--en:4b907eb7-->
La probabilité d'observer 9 fois face *ou davantage* vaut $(715+286+78+13+1)/8192$, soit $1093/8192\approx0.133$. Savoir si une probabilité de queue de $13.3\%$ suffit à mettre en doute l'équilibre de la pièce est une question statistique que nous laissons de côté pour l'instant.

<!--en:c6670502-->
**Moyenne et variance.** Calculer directement $\sum_k k\,P(X=k)$ à partir de la fonction de masse serait fastidieux. En revanche, la représentation sous forme de somme de l':eqref:`eq_mdl-binomial_sum` livre les deux moments en une ligne. L'espérance étant linéaire pour toute famille de variables aléatoires, dépendantes ou non,

<!--en:fac42b00-->
Pour la variance, rappelons d'après la :numref:`sec_mdl-joint-distributions` que des variables indépendantes ont une covariance nulle, si bien que la variance d'une somme de variables *indépendantes* est égale à la somme de leurs variances :

<!--en:13817f08-->
Ainsi, $n$ lancers indépendants ont $n$ fois la moyenne et $n$ fois la variance d'un lancer unique. Pour 13 lancers équilibrés, la moyenne vaut $6.5$, la variance $3.25$ et l'écart-type $\sqrt{3.25}\approx1.80$. Observer 9 fois face nous place à $(9-6.5)/1.80\approx1.4$ écart-type au-dessus de la moyenne.

<!--en:ecfa16d2-->
Notons que ces deux formules de moments reposent sur des hypothèses différentes, nuance qu'il est facile de négliger. La moyenne $np$ reste valable même si les lancers sont dépendants, et si le lancer $i$ possède sa propre probabilité $p_i$, la moyenne devient simplement $\sum_i p_i$. La formule de la variance, en revanche, exige de manière cruciale l'indépendance. Si nos 13 « lancers » n'étaient en réalité qu'un unique lancer équilibré recopié 13 fois, $X$ ne prendrait que les valeurs $0$ ou $13$, et sa variance vaudrait $13^2\cdot\tfrac14=42.25$, soit treize fois plus que $np(1-p)$.

<!--en:69f88e04-->
**Le rapport de termes consécutifs.** Évaluer directement l':eqref:`eq_mdl-binomial_pmf` fait intervenir des factorielles, qui provoquent rapidement un dépassement numérique lorsque $n$ est grand. Heureusement, nous pouvons calculer toute la fonction de masse sans la moindre factorielle en examinant le rapport de deux probabilités consécutives, dans lequel toutes les factorielles se simplifient :

<!--en:c71fa8df-->
Ce rapport possède une interprétation combinatoire directe. À partir d'une configuration comportant $k$ faces, nous pouvons choisir n'importe lequel des $n-k$ piles restants et le retourner en face ; chaque configuration à $k+1$ faces ainsi obtenue est atteinte de $k+1$ manières, et le facteur $p/(1-p)$ remplace la probabilité d'un pile par celle d'une face. Partir de $P(X=0)=(1-p)^n$ et multiplier successivement par ce rapport engendre toute la fonction de masse. De plus, ce rapport dépasse $1$ tant que $k+1<(n+1)p$ et passe sous $1$ ensuite, démontrant que la fonction de masse binomiale croît régulièrement jusqu'à un unique pic proche de sa moyenne avant de redescendre.

<!--en:f6012660-->
Cette récurrence tient en trois lignes de Python. Nous l'encapsulons dans une fonction réutilisable, car nous lui comparerons plus bas aussi bien la limite de Poisson que la courbe en cloche gaussienne.

<!--en:96648dab-->
Comme attendu, la récurrence par rapports restitue $715/8192\approx0.0873$ ainsi que la probabilité de queue $0.1334$.

<!--en:151ade6a-->
### Loi de Poisson

<!--en:86ed125c-->
De nombreux comptages réels ne possèdent aucune borne supérieure naturelle $n$. Supposons qu'un serveur web reçoive des requêtes au rythme moyen de $\lambda=4$ par minute, sans plafond fixé sur le nombre susceptible d'arriver. Quelle est la probabilité d'observer une minute totalement silencieuse, ou au contraire une brusque rafale de 10 requêtes ou plus ?

<!--en:aea28694-->
Pour relier ce problème à notre modèle de lancers de pièce, imaginons que nous découpions la minute en $n$ minuscules sous-intervalles. Notre modèle pose deux hypothèses simplificatrices : chaque sous-intervalle est assez court pour que deux requêtes n'arrivent jamais dans la même tranche, et les tranches se comportent comme des épreuves indépendantes de même probabilité d'arrivée $4/n$. Sous ces hypothèses, le nombre total de requêtes en une minute suit la loi $\mathrm{Binomial}(n,4/n)$. Sa moyenne vaut $n\cdot\tfrac4n=4$ pour tout $n$, et sa variance $4(1-\tfrac4n)$ se rapproche régulièrement de $4$. La probabilité d'une minute silencieuse vaut $(1-\tfrac4n)^n$, soit $0.0115$ pour $n=20$, $0.0169$ pour $n=100$ et $0.0182$ pour $n=1000$, convergeant vers $e^{-4}\approx0.0183$. Les probabilités se stabilisent à mesure que le découpage s'affine, révélant l'existence d'une loi limite bien définie.

<!--en:74adbe0e-->
**Établissement de la limite.** Considérons $\mathrm{Binomial}(n,\lambda/n)$ à comptage $k$ fixé lorsque $n\to\infty$. Réécrire la fonction de masse binomiale fait apparaître quatre facteurs, dont trois admettent des limites élémentaires :

<!--en:2231b7a7-->
Le premier facteur est un produit de $k$ fractions qui tendent chacune vers $1$ ; le troisième est la limite classique $(1-\lambda/n)^n\to e^{-\lambda}$ qui définit la fonction exponentielle ; et le dernier tend vers $1$ car $k$ est maintenu fixe. Le même argument vaut pour toute suite de probabilités de succès $p_n$ vérifiant $np_n\to\lambda$, puisque $(1-p_n)^n\to e^{-\lambda}$ reste vraie. Ce résultat est connu sous le nom de *loi des événements rares*, et les facteurs restants fournissent la fonction de masse de *Poisson* d'intensité $\lambda>0$ :

<!--en:c042841d-->
Nous notons $X\sim\mathrm{Poisson}(\lambda)$. Chaque fois qu'un comptage résulte d'un grand nombre d'occasions indépendantes, chacune individuellement peu probable, avec un total espéré fixe $\lambda$, la loi de Poisson apparaît. La somme de ses probabilités vaut un immédiatement d'après le développement en série entière $\sum_{k\ge0}\lambda^k/k!=e^{\lambda}$.

<!--en:6e361b0a-->
**Moyenne et variance.** Nous pouvons lire directement les deux moments sur la fonction de masse. Dans la somme définissant $\mathbb{E}[X]$, le terme $k=0$ est nul, le facteur $k$ se simplifie avec $k!$, et le décalage d'indice $j=k-1$ fait apparaître la probabilité totale d'une variable de Poisson :

<!--en:41a10812-->
Appliquer exactement la même astuce à $k(k-1)$ fournit $\mathbb{E}[X(X-1)]=\lambda^2$, d'où découle la variance :

<!--en:fb21a712-->
Une signature caractéristique de la loi de Poisson est l'égalité de sa moyenne et de sa variance. Pour notre serveur web, $P(X=0)=e^{-4}\approx0.018$, $P(X=4)=\tfrac{4^4}{4!}e^{-4}\approx0.195$ et $P(X\ge10)\approx0.008$ : une minute silencieuse survient environ une fois par heure, et une rafale de dix requêtes ou plus environ une fois toutes les deux heures. Cette égalité entre moyenne et variance constitue aussi un diagnostic précieux. Si les comptages de requêtes observés sur de nombreuses minutes présentent une variance plusieurs fois supérieure à leur moyenne, alors au moins l'une de nos hypothèses de modélisation est mise en défaut (peut-être le trafic fluctue-t-il au cours de l'heure, ou certaines requêtes déclenchent-elles des requêtes secondaires en cascade), et les barres d'erreur déduites d'un modèle de Poisson seront dangereusement étroites. Le remède classique, consistant à rendre aléatoire l'intensité de Poisson elle-même, est exploré à l'exercice :exref:`ex_mdl-distributions-gamma-poisson-mixture`.

<!--en:4798a581-->
**Le processus de Poisson.** Étendre notre schéma de découpage à tout l'axe du temps avec un taux $\lambda$ par unité de temps fournit un modèle d'événements arrivant en temps continu. Toute fenêtre de durée $t$ contient $nt$ tranches ; son nombre d'événements suit donc la loi $\mathrm{Binomial}(nt,\lambda/n)$, qui converge vers $\mathrm{Poisson}(\lambda t)$. Des fenêtres disjointes portent sur des tranches disjointes, ce qui rend leurs comptages indépendants. Ce flux d'événements en temps continu est le *processus de Poisson* d'intensité $\lambda$. Dans la partie suivante, nous verrons que les temps d'attente séparant ses événements suivent la loi exponentielle.

<!--en:c30b6d84-->
Comme la loi binomiale, la fonction de masse de Poisson obéit à un rapport simple entre termes consécutifs, $P(X=k+1)/P(X=k)=\lambda/(k+1)$. Utilisons-le pour calculer les probabilités liées à notre serveur et confronter les moments à $100{,}000$ minutes simulées.

<!--en:17082123-->
Les comptages simulés présentent une moyenne et une variance toutes deux très proches de $4$.

<!--en:a2115e8a-->
**La convergence de la loi binomiale vers la loi de Poisson.** À quelle vitesse $\mathrm{Binomial}(n,4/n)$ converge-t-elle vers $\mathrm{Poisson}(4)$ ? Superposons leurs fonctions de masse et mesurons l'écart au moyen de la *distance en variation totale*, $\tfrac12\sum_k|P_{\mathrm{Bin}}(k)-P_{\mathrm{Poi}}(k)|$, égale au plus grand écart entre les probabilités que les deux lois attribuent à un même événement.

<!--en:05ec967c-->
Pour $n=5$, la loi binomiale ne peut pas dépasser cinq requêtes et son pic est visiblement trop haut. Dès $n=100$, les deux fonctions de masse sont visuellement indiscernables. La distance en variation totale passe de $0.056$ en $n=20$ à $0.010$ en $n=100$ puis $0.001$ en $n=1000$, décroissant approximativement en proportion de $1/n$.

<!--en:eac65fb9-->
### Lois catégorielle et multinomiale

<!--en:9d7d123a-->
Un classifieur à $K$ classes, ou un modèle de langage prédisant le prochain jeton au sein d'un vocabulaire, choisit parmi plus de deux issues. La loi catégorielle n'est autre qu'une pièce à $K$ faces.

<!--en:b7e518eb-->
Une variable aléatoire *catégorielle* prend ses valeurs dans $\{1,\dots,K\}$ avec des probabilités définies par un vecteur $\mathbf p=(p_1,\dots,p_K)$, où $p_k\ge0$ et $\sum_k p_k=1$ :

<!--en:d36501a7-->
Lorsque $K=2$, on retrouve la loi de Bernoulli. Dans les réseaux de neurones, nous prédisons rarement des probabilités directement ; le réseau produit plutôt des scores réels non contraints $z_1,\dots,z_K$ appelés *logits*, puis les convertit en une distribution catégorielle au moyen de la fonction *softmax* :

<!--en:4eca3589-->
Le passage à l'exponentielle garantit que chaque coordonnée est strictement positive, et la division par la somme assure que leur total vaut un. Par exemple, les logits $\mathbf z=(2,1,0.1,-1)$ produisent $\mathbf p\approx(0.638,0.235,0.095,0.032)$. En codant la vraie classe par un vecteur one-hot $\mathbf y$, l'opposé de la log-probabilité attribuée à l'étiquette observée vaut $-\log p_y=-\sum_k y_k\log p_k$, soit la perte d'*entropie croisée softmax* de la :numref:`subsec_softmax-regression-loss-func`. Tout comme l'entropie croisée binaire ajuste une loi de Bernoulli, l'entropie croisée softmax ajuste une loi catégorielle sur chaque étiquette.

<!--en:ce7e4082-->
**La loi uniforme discrète.** La loi catégorielle la plus simple attribue la même probabilité à chaque issue. Sur $\{1,\dots,n\}$ avec $p_k=1/n$, c'est la loi *uniforme discrète* $\mathrm{Unif}\{1,\dots,n\}$ : un dé équilibré, ou un indice tiré uniformément au hasard. Sa moyenne et sa variance découlent des sommes classiques $\sum_{i=1}^n i=\tfrac{n(n+1)}2$ et $\sum_{i=1}^n i^2=\tfrac{n(n+1)(2n+1)}6$ :

<!--en:bbd3a0a9-->
La moyenne tombe exactement au point milieu, tandis que la variance croît en $n^2$ car les issues couvrent une plage de largeur $n-1$. Pour un dé équilibré à six faces, la moyenne vaut $3.5$ et la variance $35/12\approx2.92$.

<!--en:cbd92dc5-->
**La loi multinomiale.** De même que répéter $n$ fois une épreuve de Bernoulli conduit à la loi binomiale, tirer $n$ échantillons indépendants d'une loi catégorielle et dénombrer les apparitions de chaque classe conduit à la loi *multinomiale*. Le vecteur de comptages $\mathbf x=(x_1,\dots,x_K)$, soumis à la contrainte $\sum_k x_k=n$, a pour fonction de masse

<!--en:c66d664d-->
Comme pour la loi binomiale, le coefficient multinomial en facteur dénombre les suites de $n$ tirages donnant les effectifs $\mathbf x$, et le produit exprime la probabilité de chacune de ces suites. Pour $K=2$, ce coefficient se réduit à $\binom{n}{x_1}$ et nous retrouvons la loi binomiale ($13!/(9!\,4!)=715$). Si l'on observe une classe $k$ isolément, chaque tirage tombe soit dans la classe $k$, soit ailleurs, de sorte que $x_k\sim\mathrm{Binomial}(n,p_k)$ avec $\mathbb{E}[x_k]=np_k$ et $\textrm{Var}(x_k)=np_k(1-p_k)$. Sur l'ensemble des classes conjointement, le vecteur de comptages a pour moyenne $n\mathbf p$ et pour matrice de covariance $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$, établie à l'exercice :exref:`ex_mdl-distributions-multinomial-covariance`. Remarquons que tous les coefficients hors diagonale sont négatifs : le nombre total de tirages $n$ étant fixé, tout effectif supplémentaire dans une classe se fait nécessairement au détriment des autres. Lorsque $n=1$, le vecteur de comptages n'est autre que l'encodage one-hot d'un unique tirage catégoriel.

<!--en:f155a755-->
Calculons les probabilités softmax associées à nos logits d'exemple et tirons $10{,}000$ échantillons selon la loi catégorielle correspondante afin d'en vérifier les fréquences empiriques.

<!--en:e54bf8b7-->
Les fréquences empiriques s'accordent avec $\mathbf p$ à environ un point de pourcentage près.

<!--en:3369f693-->
## Lois continues

<!--en:6b46beb6-->
Une variable aléatoire continue est décrite par une fonction de densité de probabilité $p(x)\ge0$ vérifiant $\int p(x)\,dx=1$. Les probabilités correspondent aux aires sous la courbe de densité, et les espérances ainsi que les variances sont des intégrales, comme à la :numref:`sec_mdl-random_variables`. Nous commençons par la loi exponentielle, car le processus de Poisson nous l'a déjà livrée.

<!--en:339bd65f-->
### Loi exponentielle

<!--en:bddaf459-->
Revenons à notre serveur web. La loi de Poisson nous indique combien de requêtes arrivent en une minute. Un ingénieur qui configure un délai d'expiration pose une question étroitement liée au sujet du même flux de trafic : combien de temps attendrons-nous avant l'arrivée de la prochaine requête ?

<!--en:141a480d-->
Fait remarquable, ces deux questions partagent la même réponse. Attendre plus d'une minute la prochaine requête est très exactement le même événement qu'observer zéro requête au cours de cette minute, de sorte que $P(\text{wait}>1)=P(N=0)=e^{-4}\approx0.018$, la probabilité de Poisson que nous avons déjà calculée. La :numref:`fig_mdl-prob-poisson-timeline` illustre comment ces deux lois décrivent un seul et même flux d'événements.

<!--en:d04011d2-->
![Un même flux de requêtes arrivant à un taux moyen de quatre par minute, vu de deux manières. (a) Instants d'arrivée sur trois minutes : les fenêtres unitaires contiennent $N = 4$, $2$ et $5$ requêtes, tandis que $T_1$, $T_2$ et $T_3$ sont les trois premiers temps d'attente. (b) Le nombre de requêtes en une minute suit une loi de Poisson$(4)$, si bien qu'une minute silencieuse a pour probabilité $e^{-4}\approx0.018$. (c) La probabilité qu'une attente dépasse $t$ minutes vaut $e^{-4t}$, soit une droite en échelle logarithmique ; attendre plus d'une minute et observer une minute silencieuse constituent le même événement.](../img/mdl-prob-poisson-timeline.svg)

<!--en:7944805a-->
Exactement le même raisonnement s'applique à toute durée $t\ge0$. Dans un processus de Poisson d'intensité $\lambda$, le temps d'attente $T$ entre l'instant $0$ et le premier événement dépasse $t$ si et seulement si l'intervalle $[0,t]$ ne contient aucun événement. Comme le comptage sur $[0,t]$ suit la loi $\mathrm{Poisson}(\lambda t)$, nous obtenons

<!--en:8d6f9c1f-->
La fonction de répartition est donc $F(t)=1-e^{-\lambda t}$, et sa dérivation donne la densité de la *loi exponentielle* de paramètre $\lambda>0$ :

<!--en:38bd3834-->
Autrement dit, la densité mesure la vitesse à laquelle décroît la probabilité d'une fenêtre vide. Comme les tranches futures d'un processus de Poisson après n'importe quelle arrivée constituent de nouvelles épreuves indépendantes, le temps d'attente après chaque événement suit la même loi : les écarts entre arrivées consécutives sont des variables aléatoires indépendantes de loi $\mathrm{Exp}(\lambda)$.

<!--en:7aca24db-->
**Moyenne et variance.** Deux intégrations par parties rapides donnent les moments. En utilisant $\int_0^\infty u\,e^{-u}\,du=[-ue^{-u}]_0^\infty+\int_0^\infty e^{-u}\,du=1$ et $\int_0^\infty u^2e^{-u}\,du=[-u^2e^{-u}]_0^\infty+2\int_0^\infty u\,e^{-u}\,du=2$, le changement de variable $u=\lambda t$ fournit

<!--en:633c9d9a-->
Conformément à l'intuition, un taux d'arrivée plus élevé implique des attentes plus courtes. À raison de quatre requêtes par minute, l'attente moyenne est de $\tfrac14$ de minute, soit 15 secondes. La médiane $m$ vérifie $F(m)=\tfrac12$, ce qui donne $m=\log2/\lambda\approx10.4$ secondes : la moitié des attentes durent moins d'environ 10 secondes alors même que la moyenne vaut 15. Comme la densité culmine en $t=0$ et s'étire en une longue queue à droite, la moyenne est tirée nettement au-dessus de la médiane.

<!--en:d12c6d2a-->
**Absence de mémoire.** Supposons que vous ayez déjà attendu $s$ minutes sans voir de requête. Quelle est la probabilité que vous deviez attendre encore au moins $t$ minutes ?

<!--en:aa7da7dc-->
Le temps déjà passé à attendre ne vous apprend strictement rien sur l'attente restante. Parmi toutes les lois continues sur $(0,\infty)$, la loi exponentielle est la seule à posséder cette propriété d'*absence de mémoire*, comme le démontre l'exercice :exref:`ex_mdl-distributions-memoryless-converse`. L'absence de mémoire trace aussi la frontière du domaine d'application du modèle. Une ampoule dont le filament s'use à l'usage a d'autant plus de chances de griller dans l'heure qui suit qu'elle est ancienne : sa durée de vie n'est donc pas exponentielle.

<!--en:fe468cfb-->
**La loi Gamma.** Que se passe-t-il si nous cherchons le temps $T_k$ jusqu'à l'arrivée de la $k$-ième requête ? Comme $T_k$ est la somme de $k$ temps d'attente exponentiels indépendants, la linéarité de l'espérance et l'indépendance donnent immédiatement son espérance $k/\lambda$ et sa variance $k/\lambda^2$. Sa densité découle elle aussi directement du processus de Poisson : la $k$-ième arrivée survient après l'instant $t$ si et seulement si au plus $k-1$ événements se produisent dans $[0,t]$, de sorte que

<!--en:f9766818-->
Lorsque nous dérivons le $j$-ième terme par rapport à $t$, la règle du produit donne $-\lambda e^{-\lambda t}\frac{(\lambda t)^j}{j!}+\lambda e^{-\lambda t}\frac{(\lambda t)^{j-1}}{(j-1)!}$. Remarquez comment le second morceau annule le premier morceau du terme précédent. La somme entière se télescope et ne laisse subsister que le premier morceau du dernier terme ($j=k-1$) :

<!--en:0826f835-->
Pour $k=1$, nous retrouvons la densité exponentielle. Pour étendre cette famille au-delà des entiers $k$, nous remplaçons $(k-1)!$ par la *fonction gamma* $\Gamma(z)=\int_0^\infty u^{z-1}e^{-u}\,du$ pour $z>0$. Une intégration par parties montre que $\Gamma(z+1)=z\,\Gamma(z)$, et comme $\Gamma(1)=1$, nous avons $\Gamma(n+1)=n!$ pour tout entier positif ou nul $n$. Cela définit la *loi Gamma* de paramètre de forme $\alpha>0$ et de paramètre d'intensité $\beta>0$ :

<!--en:e67e4696-->
Le changement de variable $u=\beta t$ ramène l'intégrale de $p(t)$ à $\Gamma(\alpha)/\Gamma(\alpha)=1$, et cette même substitution donne $\mathbb{E}[T]=\Gamma(\alpha+1)/(\beta\,\Gamma(\alpha))=\alpha/\beta$ ainsi que $\textrm{Var}(T)=\alpha/\beta^2$. Lorsque $\alpha=k$ et $\beta=\lambda$, ces expressions coïncident avec les moments du $k$-ième temps d'attente. Pour notre serveur web, la 4e requête arrive au bout de $1$ minute en moyenne avec un écart-type de $0.5$ minute, et $P(T_4>1)=P(N(1)\le3)\approx0.43$ : dans 43 % des minutes, moins de quatre requêtes arrivent, bien que la moyenne soit de quatre.

<!--en:03edf881-->
**Échantillonnage.** Rappelons d'après la :numref:`sec_mdl-random_variables` que la méthode d'inversion de la fonction de répartition transforme un tirage uniforme $U$ en un échantillon de n'importe quelle loi continue de fonction de répartition inversible $F$ en calculant $X=F^{-1}(U)$. Pour la loi exponentielle, $F^{-1}(q)=-\log(1-q)/\lambda$, d'où $T=-\log(1-U)/\lambda$. Bien que $1-U$ et $U$ aient la même loi, écrire $1-U$ importe en pratique : les générateurs de nombres aléatoires renvoient des valeurs dans $[0,1)$, où $U=0$ peut survenir et où $-\log U$ provoquerait un dépassement de capacité vers l'infini.

<!--en:e6984394-->
Si notre lien entre le processus de Poisson et la loi exponentielle est sans faille, nous devons pouvoir exécuter la construction à rebours : engendrer des écarts exponentiels indépendants, les cumuler en instants d'arrivée et retrouver des comptages de Poisson par minute. Vérifions-le avec $60{,}000$ écarts au taux $4$ et examinons les $10{,}000$ premières minutes.

<!--en:996cf679-->
Les comptages simulés présentent bel et bien une moyenne et une variance proches de $4$. Tant la proportion de minutes silencieuses que la proportion d'attentes supérieures à une minute se situent tout près de $e^{-4}$, et la proportion de minutes comptant au plus trois requêtes correspond à la prédiction Gamma $P(T_4>1)\approx0.43$. Engendrer des écarts exponentiels reproduit les comptages de Poisson.

<!--en:e561bed1-->
### Loi uniforme

<!--en:6293004f-->
Chaque échantillonneur de cette section part de la même matière première : un nombre tiré uniformément au hasard dans $[0,1)$. Cette distribution, généralisée à n'importe quel intervalle borné, est la loi uniforme continue.

<!--en:33e14e21-->
La *loi uniforme* $U(a,b)$ sur un intervalle $[a,b]$ avec $a<b$ possède une densité constante, fixée par la condition que son intégrale vaille un :

<!--en:caa618a5-->
Tout sous-intervalle de même longueur reçoit la même probabilité, à savoir sa longueur divisée par $b-a$. Les deux premiers moments s'obtiennent par intégration directe. Pour la variance, il est plus propre de centrer l'intervalle en son milieu afin qu'il s'étende de $-c$ à $c$ avec $c=\tfrac{b-a}2$ :

<!--en:c84e2989-->
En particulier, $U(0,1)$ a pour moyenne $\tfrac12$ et pour variance $\tfrac1{12}$, tandis que $U(-\sqrt3,\sqrt3)$ a pour variance $(2\sqrt3)^2/12=1$. Remarquez que cette formule est la limite continue de la loi uniforme discrète : $n$ points équiprobables espacés de $h$ ont une variance égale à $h^2(n^2-1)/12$, qui converge vers $(b-a)^2/12$ lorsque les points remplissent $[a,b]$ avec $nh=b-a$. Par inversion de la fonction de répartition, $U(0,1)$ peut être transformée en n'importe quelle loi continue, comme nous venons de le faire pour la loi exponentielle. Visuellement, la loi uniforme a une densité plate, des bords francs et aucune queue : elle ne ressemble en rien à une gaussienne. Cela en fait le banc d'essai idéal lorsque nous verrons plus bas le théorème central limite transformer des sommes de variables uniformes en courbe en cloche.

<!--en:a7504b76-->
### Loi gaussienne

<!--en:3cc7b822-->
Notre rapport de termes consécutifs calcule n'importe quelle probabilité binomiale avec une grande précision, mais il ne nous dit pas à quoi ressemble la distribution dans son ensemble. Existe-t-il une expression analytique simple de sa forme au voisinage du pic ? Fait remarquable, oui, et seules l'espérance et la variance de la pièce y figurent. Cela nous amène à la distribution de probabilité la plus importante en probabilités et en apprentissage automatique.

<!--en:9cbe033c-->
**Le log-rapport près de la moyenne.** Posons $q=1-p$ et mesurons le comptage par son écart $x$ à la moyenne, soit $k=np+x$. En substituant cette écriture dans le rapport successif de la loi binomiale, on obtient

<!--en:ccc7fa91-->
Lorsque $x$ est de l'ordre de l'écart-type $\sqrt{npq}$ et que $n$ est grand, les quotients $x/(nq)$ et $(x+1)/(np)$ sont tous deux petits. En prenant le logarithme et en appliquant l'approximation linéaire $\log(1+\epsilon)\approx\epsilon$, il vient

<!--en:573db108-->
où nous avons regroupé les fractions grâce à $\frac1{nq}+\frac1{np}=\frac{p+q}{npq}=\frac{1}{npq}$. Au premier ordre, chaque pas de $\log P(X=k)$ à $\log P(X=k+1)$ varie linéairement avec la distance $x$ à la moyenne, avec la pente $-1/(npq)$. Quel type de fonction présente un accroissement qui varie linéairement ? Une parabole. En effet, la parabole $-x^2/(2npq)$ varie de

<!--en:1dcb8fb5-->
lorsque $x$ augmente de $1$. Cela correspond au pas de $\log P$ à une minuscule constante $(p-q)/(2npq)$ près, qui s'annule complètement pour une pièce équilibrée et qui, dans le cas général, ne s'accumule qu'à hauteur de $O(1/\sqrt n)$ sur les $\sqrt{npq}$ pas autour du pic. Nous en concluons que

<!--en:5c45b19f-->
pour une certaine constante $C$, en tout comptage $k=np+x$ situé à quelques écarts-types de la moyenne, que $np$ soit entier ou non (pour nos 13 lancers, $np=6.5$). En passant à l'exponentielle des deux côtés, nous voyons que près de son pic la loi binomiale épouse la forme d'une courbe en cloche, $e^{C}e^{-x^2/(2npq)}$, centrée sur la moyenne et dont la largeur est fixée par son écart-type $\sqrt{npq}$. Comme nous avons négligé les restes d'ordre supérieur de façon informelle, il s'agit d'une esquisse de déduction plutôt que d'une démonstration rigoureuse ; la version rigoureuse est le *théorème de Moivre-Laplace*, la toute première forme du théorème central limite.

<!--en:9ec62950-->
**La constante de normalisation.** Pour déterminer la constante $C$, nous utilisons le fait que la somme des probabilités doit valoir un. Comme les comptages entiers sont espacés de $1$, la somme de la cloche sur tous les $k$ est étroitement approchée par l'intégrale $e^C\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx$. Tout se ramène donc à évaluer $I=\int_{-\infty}^\infty e^{-x^2/2}\,dx$. À première vue, cette intégrale semble désespérée, car $e^{-x^2/2}$ n'admet pas de primitive élémentaire. L'astuce classique consiste à calculer $I^2$ : vue comme intégrale double sur le plan, le passage en coordonnées polaires $x=r\cos\theta$, $y=r\sin\theta$ d'élément d'aire $dx\,dy=r\,dr\,d\theta$ rend l'intégrande élémentaire :

<!--en:2e3a9f10-->
On en tire $I=\sqrt{2\pi}$. Le facteur supplémentaire $r$ issu du déterminant jacobien polaire confère à $r\,e^{-r^2/2}$ la primitive élémentaire $-e^{-r^2/2}$, qui fait défaut à $e^{-x^2/2}$ prise isolément. Le changement de variable $x=\sqrt{npq}\,u$ donne ensuite $\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx=\sqrt{2\pi npq}$, ce qui fixe $e^C=1/\sqrt{2\pi npq}$ et laisse

<!--en:54780370-->
Testons cette approximation sur nos 13 lancers équilibrés, où $npq=3.25$ et où $k=9$ correspond à $x=2.5$ : la cloche donne $e^{-2.5^2/6.5}/\sqrt{2\pi\cdot3.25}\approx0.0846$, étonnamment proche de la valeur exacte $0.0873$ même pour un $n$ aussi petit. Ci-dessous, nous mesurons la rapidité avec laquelle l'approximation par la cloche s'affine lorsque $n$ croît.

<!--en:115dce97-->
Pour $n=13$ et $k=9$, la cloche n'est inférieure que d'environ 3 %, et son erreur relative au pic tombe de $1.7\%$ pour $n=13$ à $0.25\%$ pour $n=100$ puis $0.03\%$ pour $n=1000$, en décroissant grosso modo comme $1/n$.

<!--en:495b5557-->
**La loi normale centrée réduite.** L'exposant parabolique suggère un changement d'échelle naturel. Le comptage centré réduit $Y^{(n)}=(X-np)/\sqrt{npq}$ est d'espérance $0$ et de variance $1$ pour tout $n$, et ses valeurs possibles sont espacées de $1/\sqrt{npq}$. Dans ces unités, notre approximation en cloche s'écrit $P(X=k)\approx\phi(y)/\sqrt{npq}$ en $y=(k-np)/\sqrt{npq}$ : une densité lisse $\phi(y)$ multipliée par le pas de la grille, où

<!--en:bc197bfd-->
C'est la densité de la *loi normale centrée réduite* (ou gaussienne centrée réduite) $\mathcal N(0,1)$, loi limite de la binomiale centrée réduite. Son intégrale vaut un puisque $I=\sqrt{2\pi}$, et son espérance est $0$ par symétrie autour de l'origine. Pour la variance, une intégration par parties avec $u=x$ et $dv=x\,e^{-x^2/2}\,dx$ donne

<!--en:c94327ba-->
Ainsi, la loi normale centrée réduite a pour variance $1$. En translatant $Y$ de $\mu$ et en la mettant à l'échelle par $\sigma>0$, on obtient $X=\mu+\sigma Y$. D'après la formule de changement de variables de la :numref:`sec_mdl-joint-distributions`, sa densité vaut $\phi((x-\mu)/\sigma)/\sigma$, ce qui définit la *loi gaussienne* (ou loi normale) générale :

<!--en:0b1941d5-->
Comme $X=\mu+\sigma Y$, son espérance vaut $\mu$ et sa variance vaut $\sigma^2$ : les deux paramètres sont directement les deux premiers moments, $\sigma$ réglant la largeur de la cloche.

<!--en:d5dab0ec-->
**Le théorème central limite.** Si nous revenons sur notre calcul, bien peu de propriétés propres au jeu de pile ou face sont entrées dans la forme finale au-delà de l'espérance et de la variance. De fait, le théorème général n'a besoin de rien d'autre. Soient $X_1,X_2,\dots$ des variables aléatoires indépendantes et identiquement distribuées d'espérance $\mu$ et de variance finie $0<\sigma^2<\infty$, et posons $S_n=\sum_{i=1}^n X_i$. Alors, pour tout réel $y$,

<!--en:38d99fba-->
En toutes lettres, la somme centrée réduite d'un grand nombre de copies indépendantes de *n'importe quelle* distribution de variance finie converge vers la loi normale centrée réduite. Pour des termes de Bernoulli, c'est le théorème de Moivre-Laplace ; pour la démonstration générale, voir :cite:`Wasserman.2013`. Seules l'espérance et la variance des termes individuels survivent à la limite, raison pour laquelle les grandeurs issues d'une multitude de petits effets indépendants, comme le bruit d'un capteur ou d'une mesure, prennent si fidèlement une allure gaussienne.

<!--en:f342f020-->
**Sommes de variables uniformes.** Le théorème central limite est encore plus frappant lorsqu'on l'observe en action. Partons de $U(0,1)$, qui est totalement plate avec des bords nets et des queues nulles, sommons $n$ tirages indépendants, centrons et réduisons par la moyenne $n/2$ et l'écart-type $\sqrt{n/12}$, puis comparons les histogrammes obtenus avec $\phi$.

<!--en:c7f9cecc-->
Pour $n=1$, nous observons le plateau plat de la loi uniforme, et pour $n=2$ un triangle pointu. Dès $n=8$, l'histogramme épouse étroitement la cloche gaussienne, et pour $n=32$ les deux courbes deviennent indiscernables à la résolution du graphique.

<!--en:90e00c2f-->
L'hypothèse de variance finie ne peut toutefois pas être abandonnée. Comme nous l'avons vu à la :numref:`sec_mdl-random_variables`, les moyennes de tirages de Cauchy ne se stabilisent jamais quel que soit le nombre d'échantillons moyennés, alors que la moyenne de $n$ variables normales centrées réduites suit la loi $\mathcal N(0,1/n)$ et se concentre étroitement autour de zéro.

<!--en:1d98deb6-->
**Bruit gaussien et erreur quadratique.** Lorsqu'un réseau de régression prédit $\hat y$ et modélise l'étiquette observée par $y\sim\mathcal N(\hat y,\sigma^2)$, l'opposé de la log-probabilité qu'il attribue à $y$ s'écrit $-\log p(y)=(y-\hat y)^2/(2\sigma^2)+\tfrac12\log(2\pi\sigma^2)$. À un facteur d'échelle strictement positif et une constante additive près, c'est la perte quadratique (:numref:`subsec_normal_distribution_and_squared_loss`).

<!--en:6c4a1f43-->
### Loi de Laplace

<!--en:84a4d796-->
Comme l'erreur quadratique croît de façon quadratique, un résidu de $10$ est pénalisé cent fois plus lourdement qu'un résidu de $1$, ce qui permet à une poignée de valeurs aberrantes de dévier fortement l'ajustement. Une perte qui ne croît que linéairement, l'erreur absolue, correspond à une distribution de bruit à queues plus lourdes (:numref:`subsec_linreg-loss-menu`).

<!--en:ec329098-->
Pour la construire, prenons un signe aléatoire équilibré $S$ tel que $P(S=1)=P(S=-1)=\tfrac12$, ainsi qu'une variable exponentielle indépendante $E$ de moyenne $b>0$ (et de taux $1/b$), puis posons $X=\mu+SE$.Chaque fois que $S=1$, $X$ se situe au-dessus de $\mu$ avec $X-\mu=E$, de sorte que pour $x>\mu$ la densité vaut $\tfrac12\cdot\tfrac1b e^{-(x-\mu)/b}$. Par symétrie, la même expression vaut en dessous de $\mu$ en remplaçant $x-\mu$ par $|x-\mu|$. On obtient ainsi la *loi de Laplace* :

<!--en:740a4a1a-->
Chaque moitié de la distribution porte la moitié de la masse d'une loi exponentielle. La densité est symétrique autour de $\mu$, y forme une pointe anguleuse et décroît exponentiellement des deux côtés.

<!--en:ccc86d24-->
**Moyenne et variance.** Les deux moments découlent immédiatement de $X=\mu+SE$. Par indépendance, $\mathbb{E}[SE]=\mathbb{E}[S]\,\mathbb{E}[E]=0$, d'où $\mathbb{E}[X]=\mu$. Et comme $S^2=1$ toujours, la variance est simplement le moment d'ordre deux de la loi exponentielle, soit $2/\lambda^2$ avec $\lambda=1/b$ :

<!--en:80fc47d2-->
**Bruit de Laplace et erreur absolue.** Si un réseau de régression modélise l'étiquette par $y\sim\mathrm{Laplace}(\hat y,b)$, sa log-probabilité négative vaut $-\log p(y)=|y-\hat y|/b+\log 2b$, soit l'erreur absolue à un facteur d'échelle et une constante près. Employée comme distribution a priori sur les poids d'un modèle, la densité de Laplace engendre la pénalité $\ell_1$ égale à $\|\mathbf w\|_1$ du LASSO :cite:`Tibshirani.1996`. De plus, lorsqu'on ajuste un paramètre de position $\mu$ sur des données $x_1,\dots,x_m$, maximiser la probabilité de Laplace revient à minimiser $\sum_i|x_i-\mu|$, minimum atteint en la médiane empirique. Tandis qu'un seul point corrompu peut entraîner la moyenne empirique arbitrairement loin, il ne décale la médiane que d'au plus un rang.

<!--en:7a17b1b5-->
**Queues de distribution.** La :numref:`fig_mdl-prob-continuous-pdfs` compare les densités uniforme, gaussienne et de Laplace mises à l'échelle pour partager la même variance. À variance égale $\sigma^2=2b^2$, la probabilité qu'une variable de Laplace tombe à plus de trois écarts-types de son centre vaut $P(|X-\mu|>3\sigma)=e^{-3\sigma/b}=e^{-3\sqrt2}\approx0.014$, contre $0.0027$ pour la gaussienne : environ cinq fois plus de masse dans les queues.

<!--en:129b7ccf-->
![Trois densités de variance unité : la loi uniforme sur $[-\sqrt{3},\sqrt{3}]$, la loi normale centrée réduite et la loi de Laplace de paramètre $b=1/\sqrt{2}$. (a) Densités en échelle linéaire. (b) Les mêmes densités en échelle logarithmique, où la gaussienne est une parabole, la loi de Laplace forme deux demi-droites et la loi uniforme est un plateau plat s'arrêtant en $\pm\sqrt{3}$. Au-delà de trois écarts-types, la loi de Laplace porte environ cinq fois la probabilité de queue de la gaussienne.](../img/mdl-prob-continuous-pdfs.svg)

<!--en:708bcbc5-->
Vérifions directement cette comparaison des queues en échantillonnant la loi de Laplace à partir de sa construction (un signe aléatoire multiplié par une variable exponentielle) et en comptant la fréquence à laquelle les tirages dépassent trois écarts-types.

<!--en:09370717-->
Les deux variances empiriques tombent tout près de $2$, tandis que les proportions au-delà de trois écarts-types ressortent au voisinage de $0.014$ et $0.003$.

<!--en:bfa39425-->
## La gaussienne multivariée

<!--en:33e12480-->
En apprentissage profond, les grandeurs aléatoires sont rarement scalaires : le bruit d'une image, les représentations latentes d'un modèle génératif et les prédictions sur un lot d'entrées sont tous des vecteurs dont les coordonnées interagissent. La gaussienne multivariée est la seule distribution sur des vecteurs corrélés qui demeure analytiquement maniable sous presque toutes les opérations qui nous intéressent. Comme fil conducteur, considérons un couple de coordonnées de variance $2$ chacune et de covariance $1$ :

<!--en:b03c987a-->
### Courbes de niveau et vecteurs propres

<!--en:8bfba234-->
La *gaussienne multivariée* $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ sur $\mathbb R^d$ est paramétrée par un vecteur moyenne $\boldsymbol\mu$ et une matrice de covariance symétrique définie positive $\boldsymbol\Sigma$. Sa densité s'écrit

<!--en:407dc20e-->
où $|\boldsymbol\Sigma|$ désigne le déterminant de $\boldsymbol\Sigma$. Pour $d=1$, cette formule se réduit à l':eqref:`eq_mdl-gaussian_pdf`. Comme $\mathbf x$ n'intervient dans la densité qu'à travers la forme quadratique placée dans l'exposant, la densité est constante sur les ensembles de niveau où cette forme quadratique est constante. Quelle est la géométrie de ces lignes de niveau ?

<!--en:38b5c1ec-->
**Le fil conducteur à la main.** Prenons $\boldsymbol\mu=\mathbf 0$ et faisons tourner les axes de coordonnées de $45^\circ$ vers les coordonnées somme et différence $u=(x_1+x_2)/\sqrt2$ et $w=(x_1-x_2)/\sqrt2$. Leurs variances et leur covariance se déduisent directement des éléments de $\boldsymbol\Sigma$ :

<!--en:0f5e8c9f-->
Dans ces coordonnées tournées, la matrice de covariance est diagonale. Les nouveaux axes sont simplement les vecteurs propres $\mathbf v_1=(1,1)/\sqrt2$ et $\mathbf v_2=(1,-1)/\sqrt2$ de $\boldsymbol\Sigma$, associés aux valeurs propres $\gamma_1=3$ et $\gamma_2=1$ (en effet, $\boldsymbol\Sigma\mathbf v_1=(3,3)/\sqrt2=3\mathbf v_1$).

<!--en:be61d7e7-->
**Le cas général.** D'après le théorème spectral, toute matrice symétrique admet une base orthonormée de vecteurs propres, $\boldsymbol\Sigma=\mathbf V\operatorname{diag}(\gamma_1,\dots,\gamma_d)\mathbf V^\top$ avec $\mathbf V^\top\mathbf V=\mathbf I$, et le caractère défini positif garantit que chaque valeur propre vérifie $\gamma_i>0$. Le passage aux coordonnées propres $\mathbf u=\mathbf V^\top(\mathbf x-\boldsymbol\mu)$ transforme la forme quadratique en une simple somme pondérée de carrés :

<!--en:1b62ed1d-->
L'ensemble de niveau où cette somme vaut $r^2$ est un ellipsoïde aligné sur les vecteurs propres $\mathbf v_i$, dont les demi-axes ont pour longueurs $r\sqrt{\gamma_i}$. Ainsi, les lignes de niveau de toute gaussienne multivariée sont des ellipsoïdes dont les axes principaux sont les vecteurs propres de $\boldsymbol\Sigma$, étirés proportionnellement aux écarts-types $\sqrt{\gamma_i}$. Pour notre fil conducteur, ce sont des ellipses inclinées à $45^\circ$ dont le rapport d'axes vaut $\sqrt3:1$ (:numref:`fig_mdl-prob-mvn-contours`, à gauche). Comme $|\boldsymbol\Sigma|=\prod_i\gamma_i$, la densité se factorise également en $\mathbf u$ sous la forme d'un produit de $d$ gaussiennes unidimensionnelles : le long des directions propres, les coordonnées sont indépendantes et de variances $\gamma_i$. Dans le cas particulier $\boldsymbol\Sigma=\sigma^2\mathbf I$, les ensembles de niveau sont des sphères et les coordonnées d'origine sont déjà indépendantes.

<!--en:a32775dc-->
![La gaussienne bivariée servant de fil conducteur, dont la matrice de covariance $\boldsymbol{\Sigma}$ a pour lignes $(2, 1)$ et $(1, 2)$. (a) 400 échantillons et trois courbes d'isodensité sur lesquelles la forme quadratique dans l'exposant vaut $1$, $4$ et $9$. Les axes des ellipses suivent les vecteurs propres de $\boldsymbol{\Sigma}$ avec des demi-longueurs proportionnelles à $\sqrt{\gamma_1} = \sqrt{3}$ et $\sqrt{\gamma_2} = 1$ ; les flèches $\mathbf{v}_1$ et $\mathbf{v}_2$ atteignent la courbe intermédiaire. (b) L'observation $x_2 = 2$ coupe la densité le long de la droite en tirets et produit pour $x_1$ la densité conditionnelle $\mathcal{N}(1, \frac{3}{2})$. Sur l'ensemble des coupes, les moyennes conditionnelles s'alignent sur $x_1 = x_2/2$ et la variance conditionnelle reste fixée à $3/2$.](../img/mdl-prob-mvn-contours.svg)

<!--en:42d5e5ab-->
Une mise en garde mérite d'être signalée d'emblée. En grande dimension, notre intuition de basse dimension d'une cloche concentrée près de la moyenne peut induire en erreur : un vecteur normal centré réduit dans $\mathbb R^d$ a presque toujours une norme proche de $\sqrt d$, et deux tirages indépendants sont presque orthogonaux. Nous démontrerons ces deux propriétés à la :numref:`sec_mdl-concentration-generalization`.

<!--en:1913697b-->
### Applications linéaires et échantillonnage

<!--en:8502b00e-->
En pratique, nous construisons couramment de nouveaux vecteurs gaussiens à partir de vecteurs existants en mélangeant leurs coordonnées ou en les projetant sur un sous-espace. Il s'agit dans les deux cas d'applications linéaires, et l'une des grandes raisons de la commodité des gaussiennes est que les transformations linéaires préservent le caractère gaussien. Nous établissons d'abord ce résultat pour les matrices carrées inversibles, ce qui suffit pour l'échantillonnage ; les projections rectangulaires suivront à la sous-section suivante une fois montré que tout sous-vecteur d'un vecteur gaussien est lui-même gaussien.

<!--en:6e87cd8e-->
**Proposition (applications linéaires inversibles).** Soient $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ dans $\mathbb R^d$, $\mathbf A$ une matrice inversible de taille $d\times d$ et $\mathbf b\in\mathbb R^d$. Alors

<!--en:b647e172-->
**Démonstration.** Par linéarité de l'espérance, la moyenne et la matrice de covariance annoncées valent pour toute distribution admettant des moments d'ordre deux finis : $\mathbb{E}[(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)^\top]$ est égal à $\mathbf A\,\mathbb{E}[(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^\top]\,\mathbf A^\top
=\mathbf A\boldsymbol\Sigma\mathbf A^\top$. Il reste seulement à vérifier que la densité transformée est gaussienne. D'après la formule de changement de variables de la :numref:`sec_mdl-joint-distributions`, la densité de $\mathbf y=\mathbf A\mathbf x+\mathbf b$ vaut $p_{\mathbf y}(\mathbf y)=p_{\mathbf x}(\mathbf A^{-1}(\mathbf y-\mathbf b))/|\det\mathbf A|$. En posant $\mathbf c=\mathbf y-\mathbf A\boldsymbol\mu-\mathbf b$, l'exposant se réécrit $-\tfrac12\mathbf c^\top\mathbf A^{-\top}\boldsymbol\Sigma^{-1}\mathbf A^{-1}\mathbf c
=-\tfrac12\mathbf c^\top(\mathbf A\boldsymbol\Sigma\mathbf A^\top)^{-1}\mathbf c$, tandis que le facteur de normalisation vérifie $|\det\mathbf A|\,|\boldsymbol\Sigma|^{1/2}=|\mathbf A\boldsymbol\Sigma\mathbf A^\top|^{1/2}$. Ainsi, $p_{\mathbf y}$ est bien la densité gaussienne ayant la moyenne et la covariance annoncées. $\blacksquare$

<!--en:15c0f788-->
L'inversibilité est ici nécessaire. Si $\mathbf A=\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$, les deux coordonnées de sortie sont toujours identiques et $\mathbf A\boldsymbol\Sigma\mathbf A^\top=\left(\begin{smallmatrix}6&6\\6&6\end{smallmatrix}\right)$ est singulière. Le vecteur aléatoire résultant vit entièrement sur la droite $y_1=y_2$ et ne possède pas de densité bidimensionnelle dans le plan.

<!--en:886ec9f6-->
**Échantillonnage par facteur matriciel.** Comment tirer selon $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ lorsque notre générateur de nombres aléatoires ne produit que des variables issues de la loi normale centrée réduite indépendantes ? Empilons $d$ tirages indépendants en un vecteur $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$, dont la densité conjointe est le produit de $d$ copies de $\phi$. Pour toute matrice carrée $\mathbf L$ vérifiant $\mathbf L\mathbf L^\top=\boldsymbol\Sigma$, $\mathbf L$ est nécessairement inversible (puisque $\boldsymbol\Sigma$ est définie positive), et notre proposition garantit que $\mathbf x=\boldsymbol\mu+\mathbf L\mathbf z$ est gaussien de moyenne $\boldsymbol\mu$ et de matrice de covariance $\mathbf L\,\mathbf I\,\mathbf L^\top=\boldsymbol\Sigma$.

<!--en:5a35df12-->
En bref, la multiplication par un facteur matriciel transforme un bruit indépendant en un bruit corrélé. Comme $\mathbf x$ est une fonction lisse et différentiable de $\boldsymbol\mu$ et de $\mathbf L$ à tirage $\mathbf z$ fixé, cette même construction constitue l'*astuce de reparamétrisation* (reparameterization trick) qui permet aux autoencodeurs variationnels d'effectuer la rétropropagation à travers des couches stochastiques (:numref:`subsec_mdl-stochastic-gradient-estimators`). Le facteur le plus rapide à calculer est le *facteur de Cholesky* : toute matrice symétrique définie positive admet une unique décomposition de Cholesky $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ où $\mathbf L$ est triangulaire inférieure à éléments diagonaux strictement positifs. Pour notre fil conducteur, l'identification terme à terme de $\mathbf L\mathbf L^\top$ avec $\boldsymbol\Sigma$ donne $L_{11}=\sqrt2$, puis $L_{21}=\Sigma_{21}/L_{11}=1/\sqrt2$, et enfin $L_{22}=\sqrt{\Sigma_{22}-L_{21}^2}=\sqrt{3/2}$ ; de fait, $L_{21}^2+L_{22}^2=\tfrac12+\tfrac32=2$.

<!--en:dd2f97a5-->
N'importe quelle autre racine matricielle convient tout aussi bien, par exemple le facteur spectral $\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\dots,\sqrt{\gamma_d})$. Comme le montre l'exercice :exref:`ex_mdl-distributions-two-factors`, deux facteurs d'une même matrice $\boldsymbol\Sigma$ ne diffèrent que par une matrice orthogonale. En pratique, les échantillonneurs des bibliothèques varient : beaucoup emploient le facteur de Cholesky, tandis que `multivariate_normal` dans NumPy utilise par défaut un facteur issu de la décomposition en valeurs singulières.

<!--en:a358c28c-->
Plutôt que d'appeler l'échantillonneur d'une bibliothèque, implémentons directement la recette de Cholesky afin d'observer le mécanisme à l'œuvre et de vérifier tant la covariance empirique que ses valeurs propres.

<!--en:d232ac58-->
Le facteur de Cholesky coïncide avec notre calcul à la main, la covariance empirique s'accorde avec $\boldsymbol\Sigma$ à environ $0.01$ près, et ses valeurs propres se situent tout près de $1$ et $3$.

<!--en:7ebbadcc-->
### Conditionnement

<!--en:b71a714d-->
Il arrive fréquemment que nous observions certaines coordonnées d'un vecteur gaussien et souhaitions inférer les autres. Dans notre fil conducteur, si nous observons $x_2=2$, où devons-nous nous attendre à trouver $x_1$ ? Découpons le vecteur en deux blocs $\mathbf x=(\mathbf x_1,\mathbf x_2)$ et partitionnons sa moyenne et sa matrice de covariance de manière compatible :

<!--en:3cb47ec4-->
L'astuce du conditionnement gaussien est géométrique et limpide : retrancher à $\mathbf x_1$ la prédiction linéaire de $\mathbf x_1$ fondée sur $\mathbf x_2$. Ce qu'il reste est un résidu qui ne porte plus aucune information sur $\mathbf x_2$.

<!--en:3d445012-->
**Proposition (résidu et loi marginale).** Posons $\mathbf B=\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}$. Alors le résidu $\mathbf r=\mathbf x_1-\mathbf B\mathbf x_2$ est indépendant de $\mathbf x_2$, et la distribution marginale du second bloc est $\mathbf x_2\sim\mathcal N(\boldsymbol\mu_2,\boldsymbol\Sigma_{22})$.

<!--en:ff0701ca-->
**Démonstration.** Comme $\boldsymbol\Sigma_{22}$ est un bloc diagonal principal d'une matrice définie positive, elle est définie positive et donc inversible. Par construction, le résidu est non corrélé avec $\mathbf x_2$ : $\textrm{Cov}(\mathbf r,\mathbf x_2)=\boldsymbol\Sigma_{12}-\mathbf B\boldsymbol\Sigma_{22}=\mathbf 0$. L'application linéaire $\mathbf x\mapsto(\mathbf r,\mathbf x_2)$ correspond à la matrice carrée par blocs $\left(\begin{smallmatrix}\mathbf I&-\mathbf B\\\mathbf 0&\mathbf I\end{smallmatrix}\right)$, dont le déterminant vaut $1$, si bien que $(\mathbf r,\mathbf x_2)$ est conjointement gaussien d'après notre proposition sur les applications linéaires inversibles. Comme ses blocs de covariance hors diagonale s'annulent ($\textrm{Cov}(\mathbf r,\mathbf x_2)=\mathbf 0$), sa matrice de covariance est diagonale par blocs. Par conséquent, l'inverse de la matrice de covariance est lui aussi diagonal par blocs, la forme quadratique dans l'exposant se sépare nettement en une fonction de $\mathbf r$ plus une fonction de $\mathbf x_2$, et le déterminant se factorise en le produit des déterminants des deux blocs. La densité conjointe se factorise donc en une densité gaussienne en $\mathbf r$ multipliée par une densité gaussienne en $\mathbf x_2$ : les deux blocs sont indépendants, et $\mathbf x_2$ a pour moyenne $\boldsymbol\mu_2$ et pour covariance $\boldsymbol\Sigma_{22}$. $\blacksquare$

<!--en:076fa17e-->
Toute la démonstration repose sur le choix de $\mathbf B$ annulant la corrélation entre le résidu et $\mathbf x_2$. En prime, la seconde affirmation prouve que tout sous-vecteur marginal d'un vecteur gaussien est lui-même gaussien (pour le premier bloc, il suffit d'échanger l'ordre des blocs, ce qui est une application linéaire inversible). Cela règle immédiatement le cas des applications linéaires rectangulaires que nous avions différé plus haut.

<!--en:03dcaa03-->
**Corollaire (matrices larges).** Si $\mathbf A$ est une matrice de taille $m\times d$ de plein rang ligne $m\le d$ et $\mathbf b\in\mathbb R^m$, alors $\mathbf A\mathbf x+\mathbf b\sim\mathcal N(\mathbf A\boldsymbol\mu+\mathbf b,\mathbf A\boldsymbol\Sigma\mathbf A^\top)$. En effet, nous pouvons compléter $\mathbf A$ par $d-m$ lignes supplémentaires afin de former une matrice inversible de taille $d\times d$ ; l'image de $\mathbf x$ par celle-ci est gaussienne, et $\mathbf A\mathbf x+\mathbf b$ n'est autre que le premier bloc de cette image.

<!--en:3707674d-->
Conditionner par rapport à $\mathbf x_2$ devient dès lors immédiat. Comme $\mathbf x_1=\mathbf r+\mathbf B\mathbf x_2$ et que $\mathbf r$ est indépendant de $\mathbf x_2$, fixer $\mathbf x_2$ ne fait que translater la variable gaussienne $\mathbf r$ du vecteur connu $\mathbf B\mathbf x_2$. Le résidu a pour moyenne $\boldsymbol\mu_1-\mathbf B\boldsymbol\mu_2$ et pour covariance $\boldsymbol\Sigma_{11}-\mathbf B\boldsymbol\Sigma_{21}-\boldsymbol\Sigma_{12}\mathbf B^\top+\mathbf B\boldsymbol\Sigma_{22}\mathbf B^\top$, ce qui se simplifie en $\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ ; la loi de $\mathbf x_1\mid\mathbf x_2$ est donc gaussienne de paramètres

<!--en:d0445f9f-->
Deux propriétés de l':eqref:`eq_mdl-mvn_conditional` ressortent : la moyenne conditionnelle est une fonction affine du bloc observé $\mathbf x_2$, et la covariance conditionnelle ne dépend aucunement de la valeur observée. Dans notre fil conducteur, $\mathbf B=\tfrac12$, si bien que l'observation $x_2=2$ donne pour moyenne conditionnelle $\tfrac12\cdot2=1$ et pour variance conditionnelle $2-1\cdot\tfrac12\cdot1=\tfrac32$. Ainsi, $x_1\mid x_2=2\sim\mathcal N(1,\tfrac32)$, ce qui correspond à la coupe horizontale en $x_2=2$ représentée dans la :numref:`fig_mdl-prob-mvn-contours` (à droite).

<!--en:9e0349ad-->
Remarquez que $\mathbf B$ est la matrice de régression linéaire prédisant $\mathbf x_1$ à partir de $\mathbf x_2$ : le multiple de $\mathbf x_2$ dont la soustraction ne laisse aucune corrélation. Dans une gaussienne multivariée, l'espérance conditionnelle *est* une régression linéaire lue directement sur la matrice de covariance. Parallèlement, la covariance conditionnelle, appelée en algèbre linéaire *complément de Schur* de $\boldsymbol\Sigma_{22}$ (:numref:`subsec_mdl-block-matrices`), ne dépasse jamais $\boldsymbol\Sigma_{11}$, car le terme retranché $\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ est semi-défini positif. Observer $x_2$ réduit notre incertitude sur $x_1$ d'une variance de $2$ à $\tfrac32$. Lorsque $\mathbf x_2$ représente les valeurs observées d'une fonction inconnue et $\mathbf x_1$ ses valeurs en de nouvelles entrées de test, cette formule devient la régression par processus gaussien (:numref:`chap_gp`).

<!--en:84a0008c-->
Un lecteur attentif objectera peut-être qu'une covariance nulle n'implique pas l'indépendance en général. C'est exact, et notre démonstration s'est appuyée sur une propriété plus forte : le fait que $(\mathbf r,\mathbf x_2)$ soit *conjointement* gaussien. Sans ce caractère conjointement gaussien, la conclusion tombe en défaut. Prenons par exemple $Z\sim\mathcal N(0,1)$ et un signe aléatoire équilibré indépendant $S$. Alors $SZ$ suit aussi marginalement la loi $\mathcal N(0,1)$ et vérifie $\textrm{Cov}(SZ,Z)=\mathbb{E}[S]\,\mathbb{E}[Z^2]=0$, alors même que $|SZ|=|Z|$, de sorte que les deux variables sont fortement dépendantes.

<!--en:11eb9907-->
Nous pouvons aussi vérifier directement le conditionnement gaussien sur nos échantillons de Cholesky, sans recourir à la moindre formule matricielle : il suffit de conserver les échantillons dont la coordonnée $x_2$ tombe à moins de $0.05$ de $2$, d'examiner la distribution de leurs valeurs de $x_1$ et de contrôler le résidu $r=x_1-\tfrac12x_2$.

<!--en:a57c03c8-->
Comme prévu, le résidu présente une covariance proche de $0$ avec $x_2$ et une variance proche de $\tfrac32$. Environ quatre mille échantillons tombent dans la tranche retenue, et leurs valeurs de $x_1$ ont une moyenne proche de $1$ et une variance proche de $\tfrac32$, conformément à $\mathcal N(1,\tfrac32)$.

<!--en:e7515d36-->
Deux questions naturelles restent ouvertes. Premièrement, presque toutes les lois que nous avons rencontrées partagent un même gabarit algébrique, que la :numref:`sec_mdl-exponential-family` exploite pour unifier leurs fonctions de perte, leurs gradients et leurs mises à jour conjuguées. Deuxièmement, notre calcul initial de $715/8192$ supposait la pièce équilibrée ; inférer un biais inconnu à partir de 13 lancers et quantifier notre incertitude à son sujet fait l'objet de la :numref:`sec_mdl-statistics`.

<!--en:30ac03ff-->
## Résumé

<!--en:ddb20b16-->
Le tableau ci-dessous rassemble les lois de probabilité introduites dans cette section, dans l'ordre de leur apparition. Sur les lignes catégorielle et multinomiale, chaque tirage est représenté par un vecteur one-hot, conformément à la façon dont la perte d'entropie croisée encode les étiquettes de classe.

<!--en:e75a183b-->
| Distribution | Loi de masse ou densité | Espérance | Variance | Hypothèse de modélisation |

<!--en:6fb87587-->
| $\mathrm{Bernoulli}(p)$ | $p^x(1-p)^{1-x}$ | $p$ | $p(1-p)$ | une issue binaire oui/non |

<!--en:7a7423dc-->
| $\mathrm{Binomial}(n,p)$ | $\binom nk p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | $n$ fixé, épreuves indépendantes, même $p$ |

<!--en:c7062a16-->
| $\mathrm{Poisson}(\lambda)$ | $\lambda^k e^{-\lambda}/k!$ | $\lambda$ | $\lambda$ | nombreuses occasions rares indépendantes ; moyenne égale à la variance |

<!--en:1ab0176b-->
| $\mathrm{Categorical}(\mathbf p)$ | $p_k$ | $\mathbf p$ | $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ | une issue parmi $K$ |

<!--en:908eb515-->
| $\mathrm{Multinomial}(n,\mathbf p)$ | :eqref:`eq_mdl-multinomial_pmf` | $n\mathbf p$ | $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$ | $n$ fixé, tirages indépendants |

<!--en:32999ceb-->
| $\mathrm{Unif}\{1,\dots,n\}$ | $1/n$ | $(n+1)/2$ | $(n^2-1)/12$ | valeurs équiprobables |

<!--en:75b73820-->
| $\mathrm{Exp}(\lambda)$ | $\lambda e^{-\lambda t}$, $t\ge0$ | $1/\lambda$ | $1/\lambda^2$ | taux d'événements constant (sans vieillissement) |

<!--en:31131b41-->
| $\mathrm{Gamma}(\alpha,\beta)$ | $\beta^\alpha t^{\alpha-1}e^{-\beta t}/\Gamma(\alpha)$ | $\alpha/\beta$ | $\alpha/\beta^2$ | instant du $\alpha$-ième événement ($\alpha$ entier) |

<!--en:0f1b0873-->
| $U(a,b)$ | $1/(b-a)$ sur $[a,b]$ | $(a+b)/2$ | $(b-a)^2/12$ | intervalles de même longueur équiprobables |

<!--en:46d836a1-->
| $\mathcal N(\mu,\sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | somme de nombreux petits effets indépendants de variance finie |

<!--en:bb63a554-->
| $\mathrm{Laplace}(\mu,b)$ | $\frac{1}{2b}e^{-\lvert x-\mu\rvert/b}$ | $\mu$ | $2b^2$ | queues symétriques à décroissance exponentielle |

<!--en:b3814baf-->
| $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ | :eqref:`eq_mdl-mvn_pdf` | $\boldsymbol\mu$ | $\boldsymbol\Sigma$ | coordonnées conjointement gaussiennes |

<!--en:02c88fab-->
Plusieurs autres distributions importantes apparaissent ailleurs dans ce chapitre : la loi de Cauchy à la :numref:`sec_mdl-random_variables`, la loi log-normale à la :numref:`sec_mdl-joint-distributions`, les lois bêta et de Dirichlet à la :numref:`sec_mdl-exponential-family`, ainsi que les lois binomiale négative, géométrique et $t$ de Student dans les exercices :exref:`ex_mdl-distributions-gamma-poisson-mixture`, :exref:`ex_mdl-distributions-memoryless-converse` et :exref:`ex_mdl-distributions-student-t`.

<!--en:a38d50f7-->
Une famille resserrée de distributions de probabilité modélise les étiquettes et le bruit de la plupart des systèmes d'apprentissage automatique, et la log-probabilité négative de chacune fournit une fonction de perte d'entraînement standard. Toutes naissent d'un simple lancer de pièce par le biais de sommes, de passages à la limite, de temps d'attente, de signes aléatoires ou de vecteurs corrélés. Ces constructions nous livrent en quelques lignes l'espérance, la variance et l'algorithme d'échantillonnage de chaque loi. Le théorème central limite explique pourquoi la loi gaussienne émerge chaque fois que s'additionnent de nombreux petits effets indépendants de variance finie. Enfin, les gaussiennes multivariées restent stables par transformation linéaire et par conditionnement, le conditionnement d'un bloc par rapport à un autre se ramenant directement à une régression linéaire.

<!--en:2294243a-->
## Exercices

<!--en:8c32e9de-->
1. **Mélange Gamma-Poisson.** Supposons que l'intensité de Poisson soit elle-même aléatoire, $\lambda\sim\mathrm{Gamma}(\alpha,\beta)$ de densité donnée par l':eqref:`eq_mdl-gamma_pdf`, et que $X\mid\lambda\sim\mathrm{Poisson}(\lambda)$.
    1. Utilisez la formule de l'espérance totale $\mathbb{E}[X]=\mathbb{E}\bigl[\mathbb{E}[X\mid\lambda]\bigr]$ et la formule de la variance totale

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\lambda)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\lambda]\bigr)
       $$

       pour calculer $\mathbb{E}[X]$ et $\textrm{Var}(X)$. Exprimez la variance en fonction de la moyenne $m=\alpha/\beta$ et du paramètre de forme $\alpha$. Dans quelle limite de $\alpha$ et de $\beta$ la loi de Poisson réapparaît-elle ?
    1. Montrez que $X$ admet pour fonction de masse de probabilité la loi *binomiale négative*

       $$P(X=k)=\frac{\Gamma(k+\alpha)}{k!\,\Gamma(\alpha)}\Bigl(\frac{\beta}{1+\beta}\Bigr)^{\alpha}\Bigl(\frac{1}{1+\beta}\Bigr)^{k},\qquad k=0,1,2,\dots,$$

       en intégrant par rapport à $\lambda$ à l'aide de la constante de normalisation de la loi Gamma.
    1. Un jeu de données de comptage a pour moyenne empirique $2$ et pour variance empirique $6$. Choisissez $\alpha$ et $\beta$ de sorte que le modèle reproduise ces deux valeurs. Quelle loi classique obtenez-vous ?
   :exlabel:`ex_mdl-distributions-gamma-poisson-mixture`

<!--en:d754c2e4-->
1. **Réciproque de l'absence de mémoire.** ● La loi exponentielle est sans mémoire. Cet exercice en établit la réciproque.
    1. Soit $X>0$ une variable aléatoire continue dont la fonction de survie $G(t)=P(X>t)$ vérifie $G(s+t)=G(s)\,G(t)$ pour tous $s,t\ge0$. Montrez que $G(t)=e^{-\lambda t}$ pour un certain $\lambda>0$. Partez de $G(1)$, étendez la formule aux rationnels $t$, puis utilisez le fait que $G$ est décroissante. Pourquoi $G(1)$ ne peut-elle valoir ni $0$ ni $1$ ?
    1. Soit $X$ à valeurs dans $\{1,2,\dots\}$ vérifiant $P(X>s+t\mid X>s)=P(X>t)$ pour tous entiers $s,t\ge0$. Montrez que $X$ suit une loi géométrique, $P(X>t)=(1-p)^t$ pour un certain $p\in(0,1]$.
   :exlabel:`ex_mdl-distributions-memoryless-converse`

<!--en:df3f37e2-->
1. [extended] **Caractère groupé des occurrences de mots.** ●● :citet:`Church.Gale.1995` ont constaté que les comptages de mots dans un texte varient d'un document à l'autre plus que ne le permet un modèle de Poisson, et que des mélanges de Poisson tels que la loi binomiale négative les ajustent mieux. Reproduisez ce résultat à petite échelle sur *The Time Machine* (:numref:`sec_text-sequence`). Téléchargez le texte avec `d2l.download(d2l.DATA_URL + 'timemachine.txt')`, ne conservez que les lettres comme le fait `d2l.TimeMachine._preprocess`, découpez-le en mots, puis tronçonnez la suite de mots en segments consécutifs de $L=500$ mots qui joueront le rôle de documents.
    1. Pour chacun des mots « the », « and », « of », « time », « traveller », « weena » et « morlocks », comptez ses occurrences dans chaque segment et calculez le rapport de la variance empirique à la moyenne empirique de ces comptages. Quel rapport un modèle de Poisson prédit-il ? Quels mots s'en écartent le plus ?
    1. Ajustez par maximum de vraisemblance un modèle de Poisson et un modèle binomial négatif (exercice :exref:`ex_mdl-distributions-gamma-poisson-mixture` (b)) aux comptages de chaque mot, puis comparez les log-vraisemblances maximisées. Paramétrez la loi binomiale négative par sa moyenne $m$ et son paramètre de forme $\alpha$. L'estimateur du maximum de vraisemblance de $m$ étant la moyenne empirique, seul $\alpha$ nécessite une recherche unidimensionnelle, par exemple sur une grille logarithmique.
    1. Pour chaque mot, comparez la proportion empirique de segments ne contenant pas le mot, ainsi que l'*adaptation* empirique $P(X\ge2\mid X\ge1)$, aux prédictions des deux modèles ajustés. Que mesure l'adaptation, et pourquoi un modèle de Poisson la sous-estime-t-il pour un nom comme « traveller » ?
    1. Répétez la question (a) pour des longueurs de segments $L\in\{100,250,500,2000\}$. Supposons que l'intensité d'un mot dans un segment soit égale à $L$ fois un taux par mot tiré d'une loi Gamma de paramètre de forme fixé. Utilisez l'exercice :exref:`ex_mdl-distributions-gamma-poisson-mixture` (a) pour prédire comment le rapport variance/moyenne croît avec $L$, et comparez cette prédiction à vos mesures.
   :exlabel:`ex_mdl-distributions-word-burstiness`

<!--en:b7d74877-->
1. **La loi $t$ de Student comme mélange d'échelle Gamma.** ● Une gaussienne dont la précision (l'inverse de la variance) est elle-même aléatoire présente des queues plus lourdes que n'importe quelle gaussienne. Il en résulte la loi $t$ de Student, que la :numref:`sec_mdl-statistics` utilise pour la moyenne d'un petit échantillon. Soient $\tau\sim\mathrm{Gamma}(\nu/2,\nu/2)$ de densité donnée par l':eqref:`eq_mdl-gamma_pdf` (paramètres de forme et d'intensité tous deux égaux à $\nu/2$, pour un certain $\nu>0$) et $X\mid\tau\sim\mathcal N(\mu,1/\tau)$.
    1. Intégrez par rapport à $\tau$ pour montrer que $X$ admet pour densité

       $$p(x)=\frac{\Gamma\bigl(\frac{\nu+1}{2}\bigr)}{\sqrt{\pi\nu}\,\Gamma\bigl(\frac{\nu}{2}\bigr)}\Bigl(1+\frac{(x-\mu)^2}{\nu}\Bigr)^{-(\nu+1)/2},$$

       c'est-à-dire la *loi $t$ de Student* à $\nu$ degrés de liberté. *Indication :* $\int_0^\infty\tau^{a-1}e^{-c\tau}\,d\tau=\Gamma(a)/c^a$ pour $a,c>0$.
    1. Montrez que $p(x)$ décroît comme $|x|^{-(\nu+1)}$, de sorte que $\mathbb{E}|X-\mu|^k$ n'est fini que pour $k<\nu$. Quelle loi de la :numref:`sec_mdl-random_variables` correspond au cas $\nu=1$ ?
    1. Montrez que $\textrm{Var}(X)=\nu/(\nu-2)$ pour $\nu>2$ au moyen de la formule de la variance totale,

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\tau)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\tau]\bigr).
       $$

    1. [code] Tirez $10^5$ échantillons pour $\nu=3$ et $\mu=0$ selon la recette du mélange (d'abord $\tau$, puis $X$), et comparez la proportion vérifiant $|X|>3$ à la valeur gaussienne $0.0027$. Tirez ensuite $10^4$ moyennes empiriques de 20 tirages chacune et comparez leur écart-type à $\sqrt{3/20}$.
   :exlabel:`ex_mdl-distributions-student-t`

<!--en:7be2d800-->
1. **Deux facteurs d'une même matrice de covariance.** ● Soit $\boldsymbol\Sigma=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$.
    1. Calculez à la main le facteur de Cholesky $\mathbf L$, ainsi que le facteur spectral $\mathbf M=\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\sqrt{\gamma_2})$ à partir des vecteurs propres et valeurs propres trouvés dans le texte. Vérifiez que $\mathbf L\mathbf L^\top=\mathbf M\mathbf M^\top=\boldsymbol\Sigma$.
    1. Montrez que deux facteurs inversibles quelconques vérifiant $\mathbf M_1\mathbf M_1^\top=\mathbf M_2\mathbf M_2^\top$ satisfont $\mathbf M_2=\mathbf M_1\mathbf Q$ avec $\mathbf Q$ matrice orthogonale (*indication :* posez $\mathbf Q=\mathbf M_1^{-1}\mathbf M_2$). Quelle est la loi de $\mathbf Q\mathbf z$ pour $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$ ? Déduisez-en que $\boldsymbol\mu+\mathbf M_1\mathbf z$ et $\boldsymbol\mu+\mathbf M_2\mathbf z$ suivent la même loi.
    1. *Blanchiment.* Montrez que $\mathbf z=\mathbf L^{-1}(\mathbf x-\boldsymbol\mu)$ a pour matrice de covariance $\mathbf I$ lorsque $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$. Expliquez pourquoi le calcul de $\mathbf z$ pour un vecteur $\mathbf x$ demande environ $d^2$ opérations une fois $\mathbf L$ connue, contre environ $d^3/3$ pour calculer $\mathbf L$.
    1. [code] Échantillonnez $10{,}000$ points à l'aide de chaque facteur, affichez les deux matrices de covariance empiriques, blanchissez les échantillons de Cholesky par résolution triangulaire et affichez la covariance du résultat.
   :exlabel:`ex_mdl-distributions-two-factors`

<!--en:a7502904-->
1. **Superposition, amincissement et ordre des arrivées.** ● Des requêtes parviennent à un serveur depuis deux sources indépendantes qui sont des processus de Poisson d'intensités $\lambda_1$ et $\lambda_2$.
    1. Montrez que le flux fusionné est un processus de Poisson d'intensité $\lambda_1+\lambda_2$. Utilisez l'image du découpage en tranches, ou montrez à l'aide de la formule du binôme que la somme de comptages indépendants $\mathrm{Poisson}(\lambda_1)$ et $\mathrm{Poisson}(\lambda_2)$ suit la loi $\mathrm{Poisson}(\lambda_1+\lambda_2)$.
    1. Chaque requête d'un processus d'intensité $\lambda$ est journalisée indépendamment avec probabilité $q$. Montrez que les requêtes journalisées forment un processus de Poisson d'intensité $q\lambda$ : conditionnez par le nombre de requêtes et sommez une loi binomiale contre une loi de Poisson. Avec $\lambda=4$ par minute et $q=\tfrac14$, quelle est la probabilité qu'aucune requête ne soit journalisée au cours d'une minute ?
    1. Sachant qu'exactement $n$ événements sont tombés dans $[0,t]$, montrez que leurs instants d'arrivée suivent la loi de $n$ tirages indépendants selon $U(0,t)$ triés par ordre croissant. Utilisez l'image du découpage en tranches : chaque tranche a la même probabilité d'abriter un événement.
    1. [code] Simulez un processus d'intensité $4$ pendant $1{,}000$ minutes à l'aide d'écarts exponentiels, amincissez-le avec $q=\tfrac14$, et vérifiez que les comptages amincis par minute ont une moyenne et une variance proches de $1$. Recueillez les positions à l'intérieur de la minute des événements appartenant aux minutes qui comptent exactement trois événements, et vérifiez que leur histogramme est plat.
   :exlabel:`ex_mdl-distributions-poisson-process`

<!--en:d9980e62-->
1. **Matrice de covariance de la loi multinomiale.** ● Écrivez le vecteur de comptages multinomial sous la forme $\mathbf x=\sum_{i=1}^n\mathbf e_{Y_i}$, somme de $n$ vecteurs one-hot indépendants tels que $P(Y_i=k)=p_k$.
    1. Montrez que $\mathbb{E}[\mathbf e_Y]=\mathbf p$ et $\textrm{Cov}(\mathbf e_Y)=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$, et déduisez-en que $\mathbb{E}[\mathbf x]=n\mathbf p$ et $\textrm{Cov}(\mathbf x)=n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$. Lisez directement $\textrm{Var}(x_k)=np_k(1-p_k)$ et $\textrm{Cov}(x_j,x_k)=-np_jp_k$ pour $j\ne k$. Pourquoi toutes les covariances hors diagonale sont-elles négatives ?
    1. Montrez que $\textrm{Cov}(\mathbf x)\mathbf 1=\mathbf 0$, et expliquez ce résultat par la contrainte $\sum_kx_k=n$.
    1. Pour 12 lancers d'un dé équilibré, calculez $\textrm{Var}(x_k)$, $\textrm{Cov}(x_j,x_k)$ ainsi que la corrélation entre deux comptages.
    1. Montrez que $x_k$ pris isolément suit la loi $\mathrm{Binomial}(n,p_k)$ en regroupant les $K-1$ autres classes en une seule.
   :exlabel:`ex_mdl-distributions-multinomial-covariance`

<!--en:8086baee-->
[Discussions](https://d2l.discourse.group/t/417)

<!--en:b338af67-->
[Discussions](https://d2l.discourse.group/t/1098)

<!--en:be82cb5b-->
[Discussions](https://d2l.discourse.group/t/1099)

<!--en:be82cb5b-2-->
[Discussions](https://d2l.discourse.group/t/1099)

<!--en:2f695721-->
Lois de probabilité usuelles : d'un simple lancer de pièce à la gaussienne multivariée<br>**Bernoulli et binomiale · Poisson et exponentielle · catégorielle et softmax · gaussienne et TCL · Laplace · gaussienne multivariée et conditionnement**

<!--en:9b8b90e5-->
::: {.slide title="Toute perte d'entraînement correspond à une loi de probabilité"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:be0e89da-->
- **Perte = opposé de la log-vraisemblance :** tout réseau prédictif choisit implicitement une distribution $p(y \mid \hat{y})$ pour ses cibles et minimise $-\log p(y \mid \hat{y})$.

<!--en:a8f5d9d7-->
- **Quatre correspondances canoniques :** Bernoulli $\to$ entropie croisée binaire ; catégorielle $\to$ entropie croisée multiclasse ; gaussienne $\to$ erreur quadratique ($L_2$) ; Laplace $\to$ erreur absolue ($L_1$).

<!--en:a83a377c-->
- **Au-delà des prédictions ponctuelles :** mal spécifier la variance (p. ex. une loi de Poisson sur des comptages en rafales) rend les intervalles de confiance dangereusement trop étroits.

<!--en:9ffb2dc0-->
::: {.slide title="Un seul lancer de pièce engendre tout l'arbre généalogique"}

<!--en:fd45406e-->
[La lignée générative]{.kicker}

<!--en:a7d556f8-->
- Chaque loi de cette section se construit à partir d'un unique lancer de pièce $\mathrm{Bernoulli}(p)$ :
  - **Somme finie de $n$ lancers :** $\mathrm{Binomial}(n, p)$.
  - **Limite des événements rares ($n \to \infty, np \to \lambda$) :** $\mathrm{Poisson}(\lambda)$.
  - **Temps d'attente dans un flux de Poisson :** $\mathrm{Exp}(\lambda)$ ($1$re arrivée) et $\mathrm{Gamma}(k, \lambda)$ ($k$-ième arrivée).
  - **Signe aléatoire $\times$ exponentielle :** $\mathrm{Laplace}(\mu, b)$.
  - **Somme centrée réduite ($n \to \infty$) :** $\mathcal{N}(\mu, \sigma^2)$ (TCL) et vecteur corrélé $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$.

<!--en:cba8f502-->
::: {.slide title="Quatre lois discrètes sur les exemples fil rouge"}

<!--en:b03fd427-->
[Fonctions de masse de probabilité discrètes]{.kicker}

<!--en:1a809f7e-->
- Une fonction de masse discrète attribue une masse $P(X = k) \ge 0$ à des issues dénombrables avec $\sum_k P(X = k) = 1$ :
  1. **$\mathrm{Bernoulli}(9/13)$ :** un lancer calé sur la fréquence empirique de la pièce ($0.692$ contre $0.308$).
  2. **$\mathrm{Binomial}(13, 1/2)$ :** nombre de faces en $13$ lancers équilibrés, culminant en $6$ et $7$ ($\mu = 6.5$).
  3. **$\mathrm{Poisson}(4)$ :** requêtes par minute d'un serveur web au taux $\lambda = 4$, non borné sur $\{0, 1, 2, \dots\}$.
  4. **$\mathrm{Categorical}(\mathbf{p})$ :** loi softmax à quatre classes issue des logits $\mathbf{z} = (2, 1, 0.1, -1)$.

<!--en:cae9762b-->
::: {.slide title="La loi de Bernoulli : une épreuve binaire unique"}

<!--en:de672da8-->
[Issue unique 0/1]{.kicker}

<!--en:8c815701-->
- **Moments via $X^2 = X$ :** $\mathbb{E}[X] = p$ et $\mathrm{Var}(X) = \mathbb{E}[X^2] - p^2 = p(1 - p)$.

<!--en:a3f3d9ce-->
- **Parabole de variance :** $\mathrm{Var}(X) = p(1-p)$ s'annule en $p \in \{0, 1\}$ et culmine à **$1/4 = 0.25$** pour une pièce équilibrée ($p = 1/2$), contre $0.213$ en $p = 9/13$.

<!--en:2abed7fc-->
::: {.slide title="La loi binomiale : compter les faces en n lancers"}

<!--en:bfc2813e-->
[Somme d'épreuves de Bernoulli indépendantes]{.kicker}

<!--en:6c7af69d-->
- **Structure combinatoire :** $\binom{n}{k}$ suites distinctes de $k$ faces et $n-k$ piles, chacune de probabilité $p^k(1-p)^{n-k}$.

<!--en:10f63352-->
- **Moments tirés de $X = \sum_{i=1}^n X_i$ :** $\mathbb{E}[X] = np$ et, par indépendance, $\mathrm{Var}(X) = np(1 - p)$ (si les $13$ lancers recopiaient un seul lancer équilibré, la variance bondirait d'un facteur $13\times$, passant de $3.25$ à $42.25$).

<!--en:ea1cb172-->
::: {.slide title="Évaluation binomiale sans factorielles par rapports successifs"}

<!--en:bca767b1-->
[Stabilité numérique et unimodalité]{.kicker}

<!--en:ff27ced0-->
Évaluer $n!$ dépasse la capacité des flottants 64 bits dès $n > 170$. Prendre le rapport de deux probabilités consécutives élimine toutes les factorielles :

<!--en:f88bc5b9-->
- **Sens combinatoire et pic :** à partir de $k$ faces, chacun des $n - k$ piles peut basculer en face de $k + 1$ façons équivalentes ; le rapport dépasse $1$ si et seulement si $k + 1 < (n + 1)p$, prouvant que la loi binomiale croît jusqu'à un unique pic proche de $np$.

<!--en:5b7de97d-->
::: {.slide title="Évaluation binomiale sans factorielles par rapports successifs (suite)"}

<!--en:bca767b1-2-->
[Stabilité numérique et unimodalité]{.kicker}

<!--en:11435805-->
::: {.slide title="La loi des événements rares : de la loi binomiale à Poisson"}

<!--en:3d389bf4-->
[Comptages non bornés en temps continu]{.kicker}

<!--en:695c476e-->
- **Découpage du temps continu :** diviser une minute en $n$ créneaux minuscules de probabilité d'arrivée $p_n = \lambda/n$ ; lorsque $n \to \infty$, $(1 - \lambda/n)^n \to e^{-\lambda}$ et $\binom{n}{k}n^{-k} \to 1/k!$.

<!--en:8b94319b-->
- **Égalité moyenne-variance :** pour $X \sim \mathrm{Poisson}(\lambda)$, $\mathbb{E}[X] = \mathrm{Var}(X) = \lambda$.

<!--en:cb872ee5-->
::: {.slide title="Convergence vers la limite de Poisson et surdispersion"}

<!--en:557274fa-->
[Vitesse d'approximation et diagnostics de modélisation]{.kicker}

<!--en:c4d45977-->
- **Vitesse de convergence :** la distance en variation totale $\frac{1}{2}\sum_k |P_{\mathrm{Bin}}(k) - P_{\mathrm{Poi}}(k)|$ décroît en $O(1/n)$ ($0.056$ pour $n=20$ $\to$ $0.010$ pour $n=100$ $\to$ $0.001$ pour $n=1000$).

<!--en:781a7b13-->
- **Trafic serveur à $\lambda = 4\text{ req/min}$ :**
  - Minute silencieuse : $P(X = 0) = e^{-4} \approx 0.0183$.
  - Comptage modal : $P(X = 4) = \frac{4^4}{4!}e^{-4} \approx 0.195$.
  - Rafale ($\ge 10$) : $P(X \ge 10) \approx 0.008$.

<!--en:45b7e73b-->
- **Diagnostic de surdispersion :** si la variance empirique des comptages dépasse la moyenne ($\mathrm{Var} \gg \mathbb{E}$), les taux d'arrivée fluctuent ou se regroupent (utiliser alors un mélange Gamma-Poisson / loi binomiale négative).

<!--en:3e8061e0-->
::: {.slide title="Lois catégorielle, softmax et multinomiale"}

<!--en:3b9f66dc-->
[Étiquettes multiclasses et comptages de jetons]{.kicker}

<!--en:475605e7-->
Un classifieur à $K$ classes ou un modèle de langage généralise la pièce de Bernoulli à $K$ issues :

<!--en:a13991bc-->
- **Catégorielle et softmax ($n = 1$ tirage) :** envoie des logits non contraints $\mathbf{z} \in \mathbb{R}^K$ vers des probabilités $P(X = k) = p_k$ :
  $$p_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad -\log P(\mathbf{y}) = -\sum_{k=1}^K y_k \log p_k$$

<!--en:7b1f2f5f-->
- **Uniforme discrète ($\mathrm{Unif}\{1, \dots, n\}$) :** $p_k = 1/n$ donne une moyenne $\frac{n+1}{2}$ et une variance $\frac{n^2 - 1}{12}$ ($3.5$ et $\frac{35}{12}$ pour un dé).

<!--en:9ac16832-->
- **Multinomiale ($n$ tirages indépendants) :** le vecteur d'effectifs $\mathbf{x} = (x_1, \dots, x_K)$ vérifiant $\sum_k x_k = n$ a pour fonction de masse $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$, pour moyenne $n\mathbf{p}$ et pour covariance $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ (termes hors diagonale $-np_j p_k < 0$).

<!--en:b6cea9aa-->
Évaluation du softmax sur les logits $\mathbf{z} = (2, 1, 0.1, -1)$ et vérification des fréquences sur $10{,}000$ tirages :

<!--en:fa812af6-->
::: {.slide title="Processus de Poisson et temps d'attente exponentiels"}

<!--en:750d1371-->
[Comptages par fenêtre face aux intervalles entre arrivées]{.kicker}

<!--en:a9f0bcf8-->
- Dans un **processus de Poisson** en temps continu d'intensité $\lambda$, le comptage sur toute fenêtre de durée $t$ suit $N(t) \sim \mathrm{Poisson}(\lambda t)$.

<!--en:5d6b5cb8-->
- **Dualité fondamentale :** le temps d'attente $T$ jusqu'à la première requête dépasse $t$ *si et seulement si* zéro requête n'arrive sur $[0, t]$ :
  $$P(T > t) = P\bigl(N(t) = 0\bigr) = e^{-\lambda t}, \quad t \ge 0$$

<!--en:bfa4e218-->
- Dériver $F(t) = 1 - e^{-\lambda t}$ fournit la **loi exponentielle** $T \sim \mathrm{Exp}(\lambda)$ :
  $$p(t) = \lambda e^{-\lambda t} \quad (t \ge 0), \qquad \mathbb{E}[T] = \frac{1}{\lambda}, \qquad \mathrm{Var}(T) = \frac{1}{\lambda^2}$$

<!--en:d5e3c356-->
- Pour $\lambda = 4\text{/min}$ : l'attente moyenne vaut $15\text{ s}$, tandis que l'attente médiane $F^{-1}(0.5) = \frac{\log 2}{\lambda}$ vaut $10.4\text{ s}$.

<!--en:1ac8de18-->
::: {.slide title="Absence de mémoire, temps d'attente Gamma et échantillonnage"}

<!--en:cf2d394f-->
[Vérification du flux en temps continu]{.kicker}

<!--en:456df775-->
- **Propriété d'absence de mémoire :** le temps d'attente écoulé $s$ n'apporte aucune information sur l'attente restante $t$ :
  $$P(T > s + t \mid T > s) = \frac{P(T > s + t)}{P(T > s)} = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(T > t)$$

<!--en:16ff41d5-->
- **Instant de la $k$-ième arrivée ($T_k \sim \mathrm{Gamma}(k, \lambda)$) :** puisque $T_k > t \iff N(t) \le k - 1$, la dérivation de $\sum_{j=0}^{k-1} e^{-\lambda t}\frac{(\lambda t)^j}{j!}$ se télescope pour donner la **densité Gamma** $p(t) = \frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$, d'espérance $\frac{\alpha}{\beta}$ et de variance $\frac{\alpha}{\beta^2}$.

<!--en:b7421a70-->
- **Échantillonnage par inversion ($T = -\log(1 - U)/\lambda$) :** écrire $1 - U$ au lieu de $U \in [0, 1)$ évite $-\log(0) = \infty$ :

<!--en:19f004aa-->
::: {.slide title="La loi uniforme continue"}

<!--en:27d66424-->
[Densité constante et moments]{.kicker}

<!--en:25a1fdc5-->
- **Variance par centrage :** translater $[a, b]$ en $[-c, c]$ avec $c = (b-a)/2$ donne $\mathrm{Var}(X) = \int_{-c}^c \frac{y^2}{2c}\,dy = \frac{c^2}{3} = \frac{(b-a)^2}{12}$.

<!--en:45814418-->
- **Repères clés :** $U(0, 1)$ a pour variance $1/12$ ; $U(-\sqrt{3}, \sqrt{3})$ est de moyenne $0$ et de variance unité $1$.

<!--en:29240674-->
::: {.slide title="Du rapport binomial à la parabole gaussienne"}

<!--en:6de538bf-->
[Déduction de Moivre-Laplace]{.kicker}

<!--en:74154de4-->
Quelle forme prend $\mathrm{Binomial}(n, p)$ près de sa moyenne $np$ ? On pose $q = 1 - p$, on repère le comptage $k = np + x$ par son écart $x$ à la moyenne et on prend le logarithme du rapport successif à l'aide de $\log(1 + \epsilon) \approx \epsilon$ :

<!--en:35623e71-->
- **Pente linéaire $\implies$ log-probabilité parabolique :** comme chaque pas unitaire en $x$ fait varier $\log P$ de $-\frac{x}{npq}$, la somme des pas s'intègre en la parabole $\log P(X = np + x) \approx C - \frac{x^2}{2npq}$, soit $P(X = np + x) \approx \frac{1}{\sqrt{2\pi npq}}e^{-x^2/(2npq)}$ :

<!--en:a23c295f-->
::: {.slide title="Constante de normalisation gaussienne, moments et perte quadratique"}

<!--en:3f337f25-->
[L'astuce de l'intégrale en coordonnées polaires]{.kicker}

<!--en:8e47c401-->
Pour normaliser la densité de la loi normale centrée réduite $\phi(y) = \frac{1}{\sqrt{2\pi}}e^{-y^2/2}$, on évalue $I = \int_{-\infty}^\infty e^{-x^2/2}\,dx$ en l'élevant au carré sous forme d'intégrale 2D et en passant en coordonnées polaires $(x, y) = (r\cos\theta, r\sin\theta)$ avec $dx\,dy = r\,dr\,d\theta$ :

<!--en:44758ccc-->
- **Variance unité par intégration par parties ($u = x, dv = xe^{-x^2/2}dx$) :**
  $$\int_{-\infty}^{\infty} x^2 \phi(x)\,dx = \frac{1}{\sqrt{2\pi}}\left(\bigl[-xe^{-x^2/2}\bigr]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx\right) = 0 + 1 = 1$$

<!--en:35df7c38-->
- **Loi gaussienne générale $X = \mu + \sigma Y \sim \mathcal{N}(\mu, \sigma^2)$ :** le changement de variables donne $p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$, dont la log-vraisemblance négative $-\log p(y \mid \hat{y}) = \frac{(y - \hat{y})^2}{2\sigma^2} + \frac{1}{2}\log(2\pi\sigma^2)$ correspond à la **perte quadratique**.

<!--en:2b65336f-->
::: {.slide title="Le théorème central limite en action"}

<!--en:bc50bf4c-->
[Convergence universelle des sommes centrées réduites]{.kicker}

<!--en:fe29a608-->
- **Théorème central limite (TCL) :** pour *toute* suite i.i.d. $X_1, X_2, \dots$ d'espérance $\mu$ et de variance finie $0 < \sigma^2 < \infty$, la somme centrée réduite $S_n = \sum_{i=1}^n X_i$ converge en loi vers $\mathcal{N}(0, 1)$ :
  $$\lim_{n \to \infty} P\!\left(\frac{S_n - n\mu}{\sigma\sqrt{n}} \le y\right) = \Phi(y) = \int_{-\infty}^y \phi(u)\,du$$

<!--en:cd32a8f3-->
- **Observer des lois uniformes devenir gaussiennes :** une seule variable $U(0, 1)$ ($n=1$) est un rectangle plat ; $n=2$ donne un triangle ; dès $n=8$ et $n=32$, la somme centrée réduite est visuellement indiscernable de $\phi(y)$.

<!--en:5fb95017-->
- **Pourquoi la variance finie est indispensable :** les tirages de Cauchy ($\sigma^2 = \infty$) ne convergent jamais par moyennage.

<!--en:8d930244-->
::: {.slide title="Loi de Laplace, perte L1 et queues lourdes"}

<!--en:c946b0c7-->
[Un signe aléatoire multiplié par une exponentielle]{.kicker}

<!--en:4cce817e-->
- **Construction :** multiplier un signe équilibré indépendant $S \in \{\pm 1\}$ par une variable exponentielle $E \sim \mathrm{Exp}(1/b)$ et translater de $\mu$ donne $X = \mu + SE \sim \mathrm{Laplace}(\mu, b)$ :
  $$p(x) = \frac{1}{2b}\exp\!\left(-\frac{|x - \mu|}{b}\right)$$

<!--en:ec09f75f-->
- **Moments tirés de $X = \mu + SE$ :** puisque $S^2 = 1$ et $\mathbb{E}[S] = 0$, on a $\mathbb{E}[X] = \mu$ et $\mathrm{Var}(X) = \mathbb{E}[E^2] = 2b^2$.

<!--en:f5c419c5-->
- **Rôle en apprentissage profond :**
  * L'opposé de la log-densité donne la **perte $L_1$ / erreur absolue moyenne** $|y - \hat{y}|/b$ (minimisée par la médiane empirique, robuste aux valeurs aberrantes).
  * Utilisée comme distribution a priori sur les poids, elle conduit à la **régularisation $\ell_1$ du LASSO** $\|\mathbf{w}\|_1$.

<!--en:9c7f896b-->
::: {.slide title="Simuler la masse de queue des lois de Laplace et gaussienne"}

<!--en:a7c77eb4-->
[Cinq fois plus de probabilité au-delà de 3σ]{.kicker}

<!--en:bfbc0379-->
À variance égale $\sigma^2 = 2b^2$, la queue de Laplace décroît en $e^{-|x|/\sigma \cdot \sqrt{2}}$ plutôt qu'en $e^{-x^2/(2\sigma^2)}$, plaçant $P(|X - \mu| > 3\sigma) = e^{-3\sqrt{2}} \approx 1.43\%$ au-delà de $3\sigma$ contre $0.27\%$ pour une gaussienne ($5.3\times$ plus lourde) :

<!--en:9164cba8-->
**Pourquoi la perte quadratique est sensible aux valeurs aberrantes :** sur une valeur aberrante à $10\sigma$, la log-vraisemblance négative gaussienne subit une pénalité de $\frac{1}{2}(10)^2 = 50$, tandis que celle de Laplace ne subit que $10\sqrt{2} \approx 14.1$ avec un gradient constant borné $\pm 1/b$.

<!--en:44c3b3bf-->
::: {.slide title="La gaussienne multivariée et ses ellipsoïdes propres"}

<!--en:ecbd6f93-->
[Géométrie des vecteurs aléatoires corrélés]{.kicker}

<!--en:be38eb99-->
- Un vecteur $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ dans $\mathbb{R}^d$ de matrice de covariance symétrique définie positive $\boldsymbol{\Sigma} \succ \mathbf{0}$ a pour densité :
  $$p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$$

<!--en:b106d2f5-->
- **Diagonalisation spectrale :** écrire $\boldsymbol{\Sigma} = \mathbf{V}\mathrm{diag}(\gamma_1, \dots, \gamma_d)\mathbf{V}^\top$ et effectuer la rotation $\mathbf{u} = \mathbf{V}^\top(\mathbf{x} - \boldsymbol{\mu})$ découple l'exposant en gaussiennes 1D indépendantes :
  $$(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu}) = \sum_{i=1}^d \frac{u_i^2}{\gamma_i}$$

<!--en:32141a56-->
- **Fil conducteur $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$ :** les vecteurs propres $\mathbf{v}_{1,2} = \frac{1}{\sqrt{2}}(1, \pm 1)^\top$ ont pour valeurs propres $\gamma_1 = 3, \gamma_2 = 1$ (ellipse inclinée à $45^\circ$ de demi-axes $\propto \sqrt{3} : 1$).

<!--en:a6967033-->
::: {.slide title="Applications linéaires et reparamétrisation de Cholesky"}

<!--en:35e909a0-->
[Stabilité affine et échantillonnage de vecteurs corrélés]{.kicker}

<!--en:8194fac0-->
**Proposition (stabilité affine) :** si $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ dans $\mathbb{R}^d$ et $\mathbf{A} \in \mathbb{R}^{m \times d}$ est de plein rang ligne $m \le d$, alors

<!--en:b9c84239-->
- **Échantillonnage par factorisation de Cholesky ($\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$) :** tirer un bruit issu de la loi normale centrée réduite $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ et poser $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$, où $\mathbf{L}$ est triangulaire inférieure ($\mathbf{L}\mathbf{I}\mathbf{L}^\top = \boldsymbol{\Sigma}$). Pour $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$, $\mathbf{L} = \begin{pmatrix}\sqrt{2} & 0 \\ 1/\sqrt{2} & \sqrt{3/2}\end{pmatrix}$.

<!--en:b91e9ff2-->
- **Astuce de reparamétrisation des VAE :** comme $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$ est différentiable par rapport à $\boldsymbol{\mu}$ et à $\mathbf{L}$ à $\mathbf{z}$ fixé, la rétropropagation des gradients traverse proprement les couches gaussiennes stochastiques.

<!--en:5ee5b552-->
::: {.slide title="Conditionner une gaussienne revient à une régression linéaire"}

<!--en:119817a3-->
[Astuce du résidu orthogonal et complément de Schur]{.kicker}

<!--en:c90005d8-->
Partitionner $\mathbf{x} = (\mathbf{x}_1, \mathbf{x}_2)$ de moyenne $(\boldsymbol{\mu}_1, \boldsymbol{\mu}_2)$ et de covariance par blocs $\boldsymbol{\Sigma} = \begin{pmatrix}\boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12} \\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22}\end{pmatrix}$. Choisir la matrice de régression $\mathbf{B} = \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}$ afin que le résidu $\mathbf{r} = \mathbf{x}_1 - \mathbf{B}\mathbf{x}_2$ soit non corrélé avec $\mathbf{x}_2$ :

<!--en:c7847108-->
- Puisque $\mathbf{x}_1 = \mathbf{r} + \mathbf{B}\mathbf{x}_2$ et $\mathbf{r} \perp \mathbf{x}_2$, conditionner par rapport à $\mathbf{x}_2$ translate simplement $\mathbf{r}$ de $\mathbf{B}\mathbf{x}_2$, ce qui donne $\mathbf{x}_1 \mid \mathbf{x}_2 \sim \mathcal{N}(\boldsymbol{\mu}_{1\mid 2}, \boldsymbol{\Sigma}_{1\mid 2})$ :
  $$\boldsymbol{\mu}_{1\mid 2} = \boldsymbol{\mu}_1 + \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2), \qquad \boldsymbol{\Sigma}_{1\mid 2} = \boldsymbol{\Sigma}_{11} - \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}\boldsymbol{\Sigma}_{21}$$

<!--en:672eaee2-->
- **Fil conducteur ($x_2 = 2$, $B = 1/2$) :** $x_1 \mid x_2 = 2 \sim \mathcal{N}\!\left(0 + \frac{1}{2}(2),\ 2 - \frac{1^2}{2}\right) = \mathcal{N}\!\left(1,\ \frac{3}{2}\right)$ :

<!--en:2af70ca3-->
::: {.slide title="Vérification des acquis : temps d'attente de Poisson, TCL et conditionnement"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:10d327ba-->
Testez l'intuition sur trois calculs issus du catalogue de distributions :

<!--en:7d8a7109-->
1. **Comptages de Poisson et attentes exponentielles :** les requêtes arrivent selon un taux de Poisson $\lambda = 4$ par minute. Quelle est la probabilité d'une minute silencieuse ($0$ requête), et quelle est la probabilité d'attendre plus de $30$ secondes ($t = 0.5\text{ min}$) la prochaine requête ?

<!--en:77c42351-->
2. **Conditionnement d'une gaussienne bivariée :** soit $(X_1, X_2)$ un couple conjointement gaussien de moyenne $\mathbf{0}$, de variances unités $\Sigma_{11} = \Sigma_{22} = 1$ et de corrélation $\rho \in (-1, 1)$. Quelle est la loi conditionnelle $X_1 \mid X_2 = x_2$ ?

<!--en:cb72c487-->
3. **Importance du caractère conjointement gaussien :** si $Z \sim \mathcal{N}(0, 1)$ et si $S \in \{\pm 1\}$ est un signe aléatoire équilibré, $Z$ et $Y = SZ$ suivent chacune marginalement la loi $\mathcal{N}(0, 1)$ avec $\mathrm{Cov}(Y, Z) = 0$. Pourquoi $Y \mid Z = 2$ ne suit-elle pas la loi $\mathcal{N}(0, 1)$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:276a51a7-->
1. $P(N(1) = 0) = \mathbf{e^{-4} \approx 0.0183}$. Attendre plus de $t = 0.5\text{ min}$ correspond à l'événement $N(0.5) = 0$, de probabilité $e^{-4(0.5)} = \mathbf{e^{-2} \approx 0.1353}$.

<!--en:396a46e8-->
2. Ici $B = \Sigma_{12}\Sigma_{22}^{-1} = \rho$, d'où **$X_1 \mid X_2 = x_2 \sim \mathcal{N}(\rho x_2,\ 1 - \rho^2)$**. À noter que la variance conditionnelle $1 - \rho^2$ ne dépend jamais de la valeur observée $x_2$.

<!--en:2ab5d2ab-->
3. Le couple $(Y, Z)$ n'est **pas conjointement gaussien** (toute la masse repose sur les deux droites $y = \pm z$). Sachant $Z = 2$, $Y$ ne peut prendre que les valeurs $+2$ ou $-2$, chacune avec probabilité $1/2$.

<!--en:67b33aaf-->
::: {.slide title="Résumé : lois de probabilité discrètes"}

<!--en:ef6e3502-->
[Points clés (partie I)]{.kicker}

<!--en:943ea4fc-->
| Distribution | Loi de masse $P(X = k)$ | Espérance $\mathbb{E}[X]$ | Variance $\mathrm{Var}(X)$ | Rôle en modélisation et apprentissage profond |

<!--en:b9c61cb7-->
| **$\mathrm{Bernoulli}(p)$** | $p^x(1-p)^{1-x}$, $x \in \{0,1\}$ | $p$ | $p(1-p)$ | Classification binaire et entropie croisée binaire |

<!--en:48830141-->
| **$\mathrm{Binomial}(n, p)$** | $\binom{n}{k}p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | Prédictions exactes sur un jeu de test de $n$ exemples |

<!--en:336d67b6-->
| **$\mathrm{Poisson}(\lambda)$** | $\lambda^k e^{-\lambda}/k!$, $k \ge 0$ | $\lambda$ | $\lambda$ | Comptages d'événements rares et régression de comptage |

<!--en:fd11187a-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $p_k = e^{z_k}/\sum_j e^{z_j}$ | $\mathbf{p}$ (encodage one-hot) | $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ | Softmax multiclasse et prédiction de jetons des LLM |

<!--en:6ef7d960-->
| **$\mathrm{Multinomial}(n, \mathbf{p})$** | $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$ | $n\mathbf{p}$ | $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ | Histogrammes sac de mots et effectifs par classe |

<!--en:6786601f-->
| **$\mathrm{Unif}\{1, \dots, n\}$** | $1/n$ | $\frac{n+1}{2}$ | $\frac{n^2 - 1}{12}$ | Indexation aléatoire de mini-lots et brassage |

<!--en:57f100db-->
::: {.slide title="Résumé : lois de probabilité continues"}

<!--en:5327d7c2-->
[Points clés (partie II)]{.kicker}

<!--en:3025ad6c-->
| Distribution | Densité $p(x)$ | Espérance $\mathbb{E}[X]$ | Variance $\mathrm{Var}(X)$ | Rôle en modélisation et apprentissage profond |

<!--en:2e59a659-->
| **$\mathrm{Exp}(\lambda)$** | $\lambda e^{-\lambda t}$ ($t \ge 0$) | $1/\lambda$ | $1/\lambda^2$ | Temps d'attente sans mémoire entre arrivées |

<!--en:812c730e-->
| **$\mathrm{Gamma}(\alpha, \beta)$** | $\frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$ ($t > 0$) | $\alpha/\beta$ | $\alpha/\beta^2$ | Somme de $\alpha$ attentes ; loi a priori conjuguée pour les taux |

<!--en:3a1d254b-->
| **$\mathrm{Unif}(a, b)$** | $\frac{1}{b-a}$ sur $[a, b]$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ | Graine aléatoire de base pour l'échantillonnage par inversion |

<!--en:64f79db8-->
| **$\mathcal{N}(\mu, \sigma^2)$** | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | Limite du TCL, perte quadratique et initialisation des poids |

<!--en:b5df4e2b-->
| **$\mathrm{Laplace}(\mu, b)$** | $\frac{1}{2b}e^{-\|x-\mu\|/b}$ | $\mu$ | $2b^2$ | Perte $L_1$ / MAE robuste et parcimonie $\ell_1$ du LASSO |

<!--en:b93e8bfa-->
| **$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$** | $(2\pi)^{-d/2}\|\boldsymbol{\Sigma}\|^{-1/2}e^{-\frac{1}{2}\|\mathbf{x}-\boldsymbol{\mu}\|_{\boldsymbol{\Sigma}^{-1}}^2}$ | $\boldsymbol{\mu}$ | $\boldsymbol{\Sigma}$ | Reparamétrisation de Cholesky des VAE et conditionnement des PG |
