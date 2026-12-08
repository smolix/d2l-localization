<!--en:5deb788f-->
# L'équation de Fokker-Planck et le flot de probabilité

<!--en:723a8449-->
La section précédente a simulé le processus d'Ornstein-Uhlenbeck, l'équation différentielle stochastique $dX=-X\,dt+\sqrt2\,dW$ qui attire une particule vers l'origine tout en lui imprimant des impulsions aléatoires de bruit. Chaque exécution a tracé des trajectoires différentes, et aucune trajectoire individuelle ne peut être prédite. Pourtant, quelque chose se répète d'une exécution à l'autre. Lancez cent mille particules en $x=2$ et observez leur histogramme à l'instant $t=0.5$ : à chaque exécution, on retrouve la même courbe en cloche, centrée près de $1.21$ avec un écart-type voisin de $0.80$. L'aléa des trajectoires se compense en moyenne, et la densité du nuage évolue de manière déterministe. Quelle équation gouverne ce mouvement ?

<!--en:1a69af30-->
Adriaan Fokker et Max Planck ont établi cette équation pour des particules soumises à une force constante et à des chocs aléatoires :cite:`Fokker.1914,Planck.1917`, et Andrey Kolmogorov a montré qu'elle régit la densité de toute diffusion :cite:`Kolmogorov.1931`. Elle comporte deux termes : la dérive transporte la densité, tandis que le bruit la lisse. Ce lissage peut aussi s'écrire comme un transport, un flot qui déplace la probabilité des régions de forte densité vers celles de faible densité. Vu à l'échelle de la densité, le bruit agit comme une vitesse déterministe.

<!--en:f2ff599e-->
Ce résultat est essentiel pour les modèles génératifs. Un modèle de diffusion génère des données en parcourant à rebours un processus de bruitage. Aucune application ne ramène l'extrémité d'une trajectoire bruitée à son point de départ, puisque de nombreux points de départ conduisent au même point d'arrivée. Mais nous savons comment la densité de l'ensemble du nuage a évolué, et nous pouvons construire des processus dont la densité varie en sens inverse. L'un est une équation différentielle ordinaire, obtenue en remplaçant le bruit par le flot sortant ; ses particules présentent à tout instant le même histogramme que le processus stochastique. L'autre est à nouveau un processus stochastique, qui transforme le bruit en données. Dans les deux cas, la dérive et l'intensité du bruit relèvent de notre choix. Une seule quantité nous est imposée : la direction dans laquelle la log-densité croît, en tout point et à tout instant.

<!--en:3fe6f6c5-->
Nous vérifions chaque étape sur le processus d'Ornstein-Uhlenbeck et sur une densité de « données » bimodale pour laquelle cette direction admet une forme explicite. Pour des données réelles, elle est inconnue, et c'est la question que nous laisserons ouverte. Si les détails des démonstrations s'estompent, trois formules doivent rester : l'équation de Fokker-Planck :eqref:`eq_mdl-dyn-fokker-planck`, l'identité :eqref:`eq_mdl-dyn-diffusion-as-transport` qui transforme son terme de lissage en transport et la famille des processus inverses :eqref:`eq_mdl-dyn-reverse-family`. Un lecteur familier du théorème de la divergence peut passer directement la :numref:`sec_mdl-dyn-vector-calculus`, tandis que la formule de vraisemblance et le calcul de biais situés à la fin peuvent attendre une seconde lecture.

<!--en:3d4de2cc-->
## Des trajectoires aux densités

<!--en:b8bb2d34-->
### Trajectoires et lois marginales

<!--en:6373d13a-->
Toute EDS considérée dans cette section s'écrit

<!--en:43f40f67-->
avec une dérive $\mathbf{f} : \mathbb{R}^d \times [0, T] \to \mathbb{R}^d$, une amplitude scalaire de bruit $g(t)$, un mouvement brownien $\mathbf W$ en dimension $d$ et un état initial aléatoire $\mathbf{X}_0 \sim p_0$. Sur un court pas de temps, la particule se déplace de $\mathbf f\,dt$ plus une impulsion gaussienne indépendante de variance $g^2\,dt$ sur chaque coordonnée.

<!--en:8acbd7ce-->
Une réalisation du mouvement brownien produit une trajectoire $\mathbf{X}_t$, différente à chaque exécution. L'objet de cette section est au contraire la densité $p_t(\mathbf{x})$ de la variable aléatoire $\mathbf{X}_t$, appelée **marginale temporelle** (time-marginal). Elle prend la moyenne sur les deux sources d'aléa, le tirage de $\mathbf{X}_0$ et le bruit rencontré en chemin, et cette mise en moyenne la rend déterministe.

<!--en:3aac8262-->
Notre processus fil conducteur est le processus d'Ornstein-Uhlenbeck (OU) de la :numref:`sec_mdl-ornstein-uhlenbeck`, $dX = -\theta X\,dt + g\,dW$. Issu d'un point $X_0 = x_0$, il a pour loi marginale le noyau gaussien que nous écrivons

<!--en:6649c4d8-->
Nous fixons $\theta = 1$ et $g = \sqrt{2}$ dans toute la section, de sorte que la variance sature à $g^2/(2\theta)=1$ et que la loi stationnaire est $\mathcal{N}(0, 1)$. La dérive déplace le centre du nuage et le bruit l'élargit ; l'équation de Fokker-Planck traduira ces deux actions en opérateurs agissant sur $p_t$.

<!--en:24fd990a-->
### Lois marginales simulées

<!--en:a2355ded-->
La section consacrée aux EDS a comparé les moments d'un tel nuage avec le noyau. Ici, nous observons l'histogramme complet : $100{,}000$ particules partent de $x_0 = 2$ et évoluent par pas d'Euler-Maruyama de taille $\Delta t = 0.002$ (:numref:`sec_mdl-euler-maruyama`), et aux instants $t=0.1$, $0.5$ et $2$ le nuage est tracé en regard de sa densité gaussienne exacte.

<!--en:41271ca0-->
À chacun des trois instants, l'histogramme épouse sa courbe théorique. D'après l':eqref:`eq_mdl-dyn-ou-marginal`, les courbes ont pour moyenne $2e^{-t}$ et pour écart-type $\sqrt{1-e^{-2t}}$ ; elles sont tracées à partir de la formule, sans ajustement au nuage. À $t = 2$, la moyenne vaut encore $2e^{-2}\approx0.27$, soit environ un quart d'écart-type de la loi stationnaire $\mathcal{N}(0, 1)$ : oublier la condition initiale prend du temps. Il ne s'agit que d'une seule exécution, mais les trois courbes qu'elle recouvre ne contiennent aucun aléa. Une deuxième exécution différerait sur chaque trajectoire tout en épousant les mêmes courbes. Il est temps d'établir l'équation qui les gouverne.

<!--en:44670dc0-->
## L'équation de Fokker-Planck

<!--en:04849f06-->
Une trajectoire brownienne n'est pas dérivable par rapport au temps, mais la moyenne d'une fonction lisse de $\mathbf X_t$ sur l'ensemble des trajectoires l'est. Pour transformer un énoncé portant sur des moyennes en un énoncé portant sur la densité, il faut transférer les dérivées de la fonction vers la densité, ce qui repose sur trois propriétés des champs dans $\mathbb R^d$.

<!--en:f6675c26-->
### Divergence, laplacien et intégration par parties

<!--en:da7698ce-->
Ces trois outils se construisent à partir du gradient étudié à la :numref:`sec_mdl-multivariable_calculus`, et chacun possède une interprétation physique dont nous aurons de nouveau besoin. Soient $\mathbf{u} : \mathbb{R}^d \to \mathbb{R}^d$ un champ vectoriel lisse, que nous visualisons comme la vitesse d'un fluide, et $\psi : \mathbb{R}^d \to \mathbb{R}$ un champ scalaire lisse.

<!--en:c20c886b-->
**Divergence.** Nous cherchons à savoir quelle quantité de fluide quitte une petite boîte par unité de temps. La **divergence** de $\mathbf u$ est le champ scalaire

<!--en:ff5cd6fa-->
Elle mesure le taux net auquel le fluide s'échappe d'une boîte infinitésimale entourant $\mathbf{x}$, divisé par le volume de cette boîte : strictement positif à une source, strictement négatif à un puits. Deux champs plans en illustrent l'éventail. Le champ dilatant $\mathbf u=(x_1,x_2)$ vérifie $\nabla\cdot\mathbf u=1+1=2$, si bien que toute boîte d'aire $A$ perd du fluide au taux $2A$, où qu'elle se trouve. La rotation $\mathbf u=(-x_2,x_1)$ vérifie $\nabla\cdot\mathbf u=0+0=0$ : le fluide circule sans qu'aucune boîte n'en gagne ni n'en perde. Une divergence nulle ne signifie donc pas que le champ est nul. La :numref:`fig_mdl-dyn-divergence-boxes` vérifie ces deux énoncés sur une même boîte.

<!--en:8596b229-->
![La divergence comme flux sortant net, sur la boîte de côté $0.5$ centrée en $(0.6,0.4)$. Chaque flèche verte représente la composante normale du champ au milieu d'un côté, orientée vers l'extérieur pour un flux sortant et vers le côté pour un flux entrant. (a) Pour $\mathbf u=(x_1,x_2)$, le fluide entre par les côtés gauche et inférieur et sort par les côtés droit et supérieur ; le flux sortant dépasse le flux entrant de $2\times$ l'aire. (b) Pour la rotation $\mathbf u=(-x_2,x_1)$, le flux entrant par les côtés droit et inférieur est égal au flux sortant par les deux autres.](../img/mdl-dyn-divergence-boxes.svg)

<!--en:9ab22b6a-->
En sommant le flux sortant d'un grand nombre de petites boîtes, toutes les faces intérieures s'annulent deux à deux, ne laissant subsister que le flux à travers la frontière extérieure. C'est le **théorème de la divergence** : pour un domaine borné $\Omega$ de normale unitaire sortante $\mathbf{n}$,

<!--en:dc9fdda4-->
La divergence totale à l'intérieur d'un domaine est égale au flux sortant net à travers sa frontière. En dimension un, on retrouve le théorème fondamental de l'analyse, $\int_a^b u'(x)\,dx = u(b) - u(a)$. Nous admettons ce théorème sans démonstration ; sa preuve figure dans tout cours de calcul différentiel à plusieurs variables.

<!--en:9d08c5cb-->
**Laplacien.** Nous souhaitons mesurer l'écart entre la valeur d'une fonction et celles de son voisinage. Le **laplacien** est la divergence du gradient (placé devant une fonction, $\Delta$ désigne cet opérateur et non un accroissement comme dans $\Delta t$),

<!--en:5ef247a9-->
Il compare la valeur de $\psi$ en un point à sa moyenne sur une petite sphère de rayon $r$ centrée en ce point : cette moyenne vaut $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$, comme l'établit l'exercice :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`. En dimension un, pour $\psi(x)=x^2$, la « sphère » se réduit aux deux points $x\pm r$, la moyenne vaut $\frac12\big((x-r)^2+(x+r)^2\big)=x^2+r^2$ et $\frac{r^2}{2}\psi''=r^2$, de sorte que la formule est exacte sans reste (en $x=1$, $r=0.3$, la moyenne vaut $1.09$). Ainsi, $\Delta \psi > 0$ signifie que $\psi$ se situe en dessous de sa moyenne locale. Un laplacien nul n'implique pas que la fonction soit constante : $\psi=x_1^2-x_2^2$ vérifie $\Delta \psi=2-2=0$ et coïncide avec sa moyenne sur tout cercle.

<!--en:d5f8ad32-->
**Intégration par parties.** C'est la forme en dimension $d$ de la règle unidimensionnelle vue à la :numref:`subsec_mdl-integration-by-parts`, et l'outil qui permet de faire passer une dérivée d'un facteur à l'autre. Si $\psi$ et $\mathbf{u}$ sont lisses et que $\psi\,\mathbf u$ décroît assez vite à l'infini (dans cette section, parce que $\psi$ s'annule hors d'un ensemble borné ou parce que les deux facteurs ont des queues gaussiennes), alors

<!--en:46d98936-->
La dérivée passe de $\mathbf u$ à $\psi$, avec un changement de signe.

<!--en:0929cfd6-->
**Démonstration.** La règle de dérivation d'un produit donne $\nabla \cdot (\psi \mathbf{u}) = \nabla \psi \cdot \mathbf{u} + \psi\, \nabla \cdot \mathbf{u}$. Intégrons les deux membres sur une boule de rayon $R$ et faisons tendre $R \to \infty$. D'après le théorème de la divergence, le membre de gauche est le flux de $\psi\mathbf{u}$ à travers la sphère de rayon $R$, qui tend vers zéro sous l'hypothèse de décroissance. $\blacksquare$

<!--en:9df5453d-->
Appliquée deux fois, d'abord avec $\mathbf{u} = \nabla p$ puis en échangeant les rôles, cette formule transfère un laplacien entier d'un facteur à l'autre sous le signe intégral, et les deux signes moins se compensent : $\int \psi\, \Delta p = -\int\nabla \psi\cdot\nabla p = \int p\, \Delta \psi$.

<!--en:a6416302-->
### Du lemme d'Itô à l'EDP

<!--en:5d25c5a3-->
Établissons à présent l'équation vérifiée par $p_t$. Dans toute la suite, nous supposons que $\mathbf f$ est continûment différentiable en $\mathbf x$ et continue en $t$, que $g$ est continue, que $p_t$ est lisse et strictement positive et que l'on peut dériver par rapport à $t$ sous le signe intégral.

<!--en:00f83b33-->
L'idée consiste à observer le nuage à travers des moyennes. Si $\phi$ est une fonction bosse lisse égale à $1$ sur une petite boîte et à $0$ en dehors d'une boîte légèrement plus grande, alors $\mathbb{E}[\phi(\mathbf{X}_t)]$ approche la probabilité de la boîte. Connaître l'évolution temporelle de toutes ces moyennes détermine l'évolution de la densité. Prenons donc une **fonction test** lisse quelconque $\phi : \mathbb{R}^d \to \mathbb{R}$ qui s'annule en dehors d'un ensemble borné.

<!--en:f991ded3-->
Le lemme d'Itô (:numref:`sec_mdl-ito-lemma`) est la règle de la chaîne pour les trajectoires d'une EDS. Pour $d\mathbf X=\mathbf f\,dt+\mathbf G\,d\mathbf W$, il ajoute à la règle de la chaîne usuelle le terme du second ordre $\tfrac12\sum_{ij}(\mathbf G\mathbf G^\top)_{ij}\,\partial_i\partial_j\phi$, car le carré de l'accroissement brownien $(dW)^2$ est d'ordre $dt$ et non négligeable. Lorsque $\mathbf{G} = g(t)\, \mathbf I$, ce terme vaut $\tfrac12 g^2$ fois le laplacien de $\phi$ :

<!--en:5a8063f0-->
La variation de la fonction se décompose en une partie de dérive, formée de la règle de la chaîne et de la correction laplacienne, et une partie de bruit. Prenons maintenant l'espérance. L'intégrale d'Itô de $g\nabla\phi$ est de moyenne nulle, car chaque accroissement brownien est indépendant de l'intégrande évalué au début de cet accroissement (:numref:`sec_mdl-ito-integral`). Le terme de bruit disparaît :

<!--en:c8811a6f-->
La moyenne de $\phi$ varie selon la moyenne du taux donné par le lemme d'Itô. Les deux membres s'écrivent comme des intégrales par rapport à la densité marginale. En notant $\mathbb{E}[\,\cdot\,] = \int (\cdot)\, p_t(\mathbf{x})\, d\mathbf{x}$ et en faisant passer $d/dt$ sous l'intégrale,

<!--en:890b0a15-->
Au membre de droite, les dérivées portent encore sur $\phi$ ; nous les transférons sur $p_t$ par intégration par parties selon l':eqref:`eq_mdl-dyn-integration-by-parts`. Comme $\phi$ s'annule hors d'un ensemble borné, aucun terme de bord n'apparaît et aucune condition de décroissance sur $p_t$ n'est requise. Le terme de dérive nécessite un seul transfert, avec $\psi=\phi$ et $\mathbf u=\mathbf fp_t$ ; le terme de diffusion en exige deux, dont les signes s'annulent :

<!--en:e9bb5405-->
En reportant ces deux expressions, on obtient une unique intégrale contre $\phi$ :

<!--en:bcd9e346-->
Cette égalité vaut pour toute fonction test $\phi$. L'expression entre crochets est continue, et une fonction continue dont l'intégrale contre toute fonction bosse est nulle est identiquement nulle (une bosse placée là où elle serait strictement positive donnerait une intégrale strictement positive). Le crochet s'annule donc ponctuellement, et $p_t$ vérifie l'**équation de Fokker-Planck**, également appelée *équation progressive de Kolmogorov* :

<!--en:438eb6f8-->
Le premier terme traduit la contribution de la dérive, le second celle du bruit. Pour un bruit matriciel $\mathbf G\,d\mathbf W$, le second terme devient $\tfrac12\sum_{ij}\partial_i\partial_j(a_{ij}p_t)$ avec $\mathbf a=\mathbf G\mathbf G^\top$ ; l'exercice :exref:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise` détaille ce qui change alors. :citet:`Risken.1996` rassemblent les nombreuses variantes de cette équation employées en physique.

<!--en:b359bd42-->
Cette démonstration ne fournit qu'un seul sens : la densité marginale de l'EDS résout l'équation. Nous aurons besoin plus loin de la réciproque, à savoir qu'une solution issue de $p_0$ *est* la loi marginale, ce qui exige l'unicité de la solution. Celle-ci est garantie sous des hypothèses peu restrictives, vérifiées par toutes les dérives que nous utiliserons : $g>0$, et une dérive lipschitzienne en $\mathbf x$ uniformément en $t$, c'est-à-dire dont la pente en $\mathbf x$ est bornée par une même constante pour tout $t$. Parmi les densités de probabilité de loi initiale donnée, la solution est alors unique (:citet:`Bogachev.Krylov.Rockner.ea.2015` en donnent des énoncés précis). Nous utiliserons cette unicité sans démonstration en le signalant à chaque fois.

<!--en:98c1c432-->
### L'équation de la chaleur et les deux termes

<!--en:4ee8c4fe-->
Coupons la dérive. L'équation de Fokker-Planck se réduit alors à l'**équation de la chaleur**,

<!--en:d1b88882-->
La densité augmente partout où elle se situe en dessous de sa moyenne locale. Avant tout énoncé général, vérifions-le en un point. Prenons $g=1$, $d=1$ et $p_t=\mathcal N(0,t)$, la loi du mouvement brownien issu de $0$. Avec $p=e^{-x^2/(2t)}/\sqrt{2\pi t}$, une dérivation directe donne $\partial_tp=p\,\big(\tfrac{x^2}{2t^2}-\tfrac1{2t}\big)$ et $\partial_{xx}p=p\,\big(\tfrac{x^2}{t^2}-\tfrac1t\big)$. En $x=0$, $t=1$ : $p=0.399$, $\partial_tp=-0.1995$ et $\tfrac12\partial_{xx}p=-0.1995$. Le pic s'affaisse exactement à la vitesse prédite par le laplacien.

<!--en:b30f59aa-->
Plus généralement, une gaussienne $\mathcal N(\mathbf m,v_t\mathbf I)$ résout l'équation de la chaleur lorsque sa variance croît selon $v_t=v_0+g^2t$ pour $g$ constant, ou selon $v_t=v_0+\int_0^tg(\tau)^2\,d\tau$ lorsque $g$ dépend du temps. On retrouve la loi $\textrm{Var}(W_t)=t$ du mouvement brownien. Le bruit seul correspond à la famille *à explosion de variance* de la :numref:`sec_mdl-why-randomness`, que les modèles de diffusion emploient avec une fonction $g(t)$ croissante.

<!--en:2959e017-->
Interprétons maintenant les deux termes de l':eqref:`eq_mdl-dyn-fokker-planck`. Le premier, $-\nabla \cdot (\mathbf{f} p)$, est l'*advection* : il retire de la densité partout où la dérive emporte plus de masse hors d'une petite boîte qu'elle n'y en amène. Le second, $\tfrac12 g^2 \Delta p$, est la *diffusion* : il élève la densité là où elle est inférieure à sa moyenne locale et l'abaisse là où elle lui est supérieure. C'est la correction d'Itô $(dW)^2 = dt$, lue à l'échelle de la densité.

<!--en:8212a5d8-->
### Solutions gaussiennes de l'équation d'OU

<!--en:d37b718d-->
Pour le processus d'OU, nous connaissons la solution sous forme explicite, ce qui nous permet de tester l'équation sur toute une famille de solutions. Avec $f(x) = -\theta x$ en dimension un, l':eqref:`eq_mdl-dyn-fokker-planck` s'écrit

<!--en:9f2dd602-->
L'inconnue d'une équation aux dérivées partielles est une fonction tout entière, que l'on résout rarement à la main. Ici, la chance nous sourit : pour une gaussienne, l'équation se ramène à deux équations différentielles ordinaires, l'une pour la moyenne et l'autre pour la variance.

<!--en:cf23432a-->
**Proposition (solutions gaussiennes de l'équation d'OU).** *Soit $p(x, t) = \mathcal{N}(x; m(t), v(t))$ une densité gaussienne de moyenne dérivable $m(t)$ et de variance $v(t) > 0$. Alors $p$ résout l'équation de Fokker-Planck d'OU si et seulement si*

<!--en:4ad842c0-->
**Démonstration.** Pour une gaussienne, $\partial_x p = -\frac{x - m}{v}\, p$. Un calcul direct de dérivation met chaque membre de l'EDP sous la forme du produit de $p$ par un polynôme du second degré en $(x - m)$ :

<!--en:5e319ad4-->
tandis qu'en écrivant $x = (x - m) + m$ dans le terme de dérive,

<!--en:4996f511-->
Les fonctions $1, (x - m), (x - m)^2$ étant linéairement indépendantes, les deux membres ne coïncident pour tout $x$ que lorsque leurs coefficients sont égaux : $\dot{m} = -\theta m$ pour le terme linéaire et $\dot{v} = g^2 - 2\theta v$ pour le terme quadratique (le terme constant redonne cette dernière relation). $\blacksquare$

<!--en:95cbf5a7-->
La moyenne décroît exponentiellement et la variance relaxe vers $g^2/(2\theta)$. La résolution des deux EDO à partir de $m(0)=m_0$ et $v(0)=v_0$ donne

<!--en:751a0016-->
Pour un départ ponctuel, $v_0=0$, on retrouve le noyau :eqref:`eq_mdl-dyn-ou-marginal` pour tout $t>0$, si bien que la densité de transition de la :numref:`sec_mdl-ornstein-uhlenbeck` résout l'équation de Fokker-Planck.

<!--en:2db35c03-->
Le point fixe $\dot m = \dot v = 0$ est donné par $m = 0$, $v = g^2/(2\theta)$ : la gaussienne stationnaire correspond au régime permanent $\partial_t p = 0$ de l'EDP (l'exercice :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density` l'établit sans supposer a priori une forme gaussienne). En posant $\theta = 0$, on retrouve $\dot v = g^2$ pour l'équation de la chaleur.

<!--en:28a8b1f4-->
Cette simplification a une cause et une limite. La dérive étant linéaire, une gaussienne demeure gaussienne et ses deux premiers moments forment un système fermé. Pour la dérive à double puits $f(x)=x-x^3$ du même exercice, l'équation sur $\mathbb{E}[X^2]$ fait intervenir $\mathbb{E}[X^4]$, celle sur $\mathbb{E}[X^4]$ fait intervenir $\mathbb{E}[X^6]$, et la hiérarchie ne se referme jamais.

<!--en:2dfe2d3a-->
### Linéarité et mélanges

<!--en:c6f01e8a-->
Les données réelles n'étant pas gaussiennes non plus, il nous faut une densité dotée de davantage de structure mais que l'on puisse encore suivre sous forme explicite. Sous une dérive linéaire, un mélange de gaussiennes remplit ce rôle. Notre densité de « données » fil conducteur est

<!--en:c2cc3da6-->
deux modes bien séparés d'écart-type $0.5$. Un tirage selon $p_0$ choisit une composante $\mathcal N(\mu_k,v_k)$ puis un point suivant celle-ci. D'après le noyau :eqref:`eq_mdl-dyn-ou-marginal`, $X_t$ s'écrit $\alpha_tX_0$ plus une variable indépendante $\mathcal N(0,\sigma_t^2)$. Conditionnellement à la composante, c'est donc la somme de deux gaussiennes indépendantes, de moyenne $\alpha_t\mu_k$ et de variance $\alpha_t^2v_k+\sigma_t^2$, et la moyenne sur le choix de la composante fournit la loi marginale : le mélange des composantes évoluées. Pour $\theta=1$ et $g=\sqrt2$, on obtient le mélange des lois $\mathcal N\big(\pm2e^{-t},\,1-0.75\,e^{-2t}\big)$, sous forme explicite à tout instant.

<!--en:ee4190d7-->
On lit directement la même propriété sur l'équation de Fokker-Planck, qui est linéaire en $p$. Une combinaison $w_1p^{(1)}_t+w_2p^{(2)}_t$ de solutions est par conséquent encore solution, et d'après l'unicité énoncée après l':eqref:`eq_mdl-dyn-fokker-planck`, c'est bien la loi marginale associée à l'état initial mélangé. Sous le processus d'OU, chaque composante gaussienne suit indépendamment les EDO des moments :eqref:`eq_mdl-dyn-moment-odes`.

<!--en:884adef6-->
Toutes les expériences qui suivent reposent sur cette loi marginale ; nous la définissons donc une fois pour toutes, avec sa fonction de répartition et un échantillonneur. Les paramètres sont passés en arguments explicites afin que les exercices puissent les modifier.

<!--en:37e79d75-->
Une fois la formule explicite codée, nous pouvons l'injecter directement dans l'EDP. Les deux membres sont évalués sur une grille aux instants $t=0.25$, $1$ et $3$, avec $\partial_t$ approchée par différence finie centrée en temps et les dérivées en $x$ par `np.gradient`. Les différences finies laissent un résidu même pour une solution exacte ; la cellule utilise donc deux grilles dont la seconde est deux fois plus fine : l'erreur de troncature de ces schémas du second ordre doit être divisée par quatre.

<!--en:edc9233c-->
Le résidu se situe trois à cinq ordres de grandeur sous $\partial_tp$ à chaque instant ($4\times10^{-6}$ contre $0.44$ à $t=0.25$ ; à $t=3$, la densité ne bouge presque plus, et $10^{-6}$ se compare à $3\times10^{-3}$), et la grille raffinée le divise bien par quatre aux trois instants. Ce qui subsiste n'est que l'erreur de troncature. Le raisonnement mathématique n'avait pas besoin de ce calcul ; la cellule prémunit simplement contre une erreur de code dont dépendraient toutes les expériences suivantes.

<!--en:132c8017-->
## La fonction de score

<!--en:5e1bb060-->
Le terme de lissage de l'équation de Fokker-Planck va se révéler être un transport déguisé, dont la vitesse se construit à partir d'un unique champ : le gradient de $\log p_t$. L'identité $\nabla p=p\,\nabla\log p$ le fait apparaître au cœur du laplacien (:numref:`sec_mdl-continuity-equation`). Toutes les constructions qui suivent reposent sur ce champ ; étudions-le donc d'abord en prenant notre mélange comme exemple principal.

<!--en:1479a3a8-->
### Définition et géométrie

<!--en:f3caede8-->
La question est de savoir quelle direction, depuis un point $\mathbf x$, mène le plus rapidement vers des points plus probables. Le **score** d'une densité $p_t$ y répond :

<!--en:3709530f-->
Le score est un champ vectoriel sur l'espace des données qui pointe dans le sens de la montée de la log-densité. Le gradient est pris par rapport à l'entrée $\mathbf{x}$, et non par rapport aux paramètres d'un modèle ; la :numref:`sec_mdl-fisher-divergence` a introduit ce score des données en l'opposant au score paramétrique du maximum de vraisemblance.

<!--en:ca846ffe-->
La norme de $\mathbf s_t$ est le taux de croissance spatial de $\log p_t$, soit $\|\nabla p_t\|/p_t$. Elle est donc élevée là où la densité est faible mais varie rapidement, dans les queues et dans les vallées séparant les modes, et non là où la densité est forte. Le score s'annule aux points critiques de $p_t$ : modes, minima locaux et points selles, que sa dérivée permet de distinguer.

<!--en:25857132-->
Commençons par une gaussienne. Pour $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf I)$, la log-densité vaut $-\|\mathbf{x} - \boldsymbol{\mu}\|^2 / (2v) + \textrm{const}$, d'où

<!--en:e101fcf5-->
C'est le ressort linéaire rencontré à la :numref:`sec_mdl-fisher-divergence` : il rappelle vers la moyenne, avec une raideur d'autant plus grande que la variance est faible. Pour $\mu=0$, $v=0.25$ et $x=1$, il vaut $-4$, soit une force de rappel quatre fois supérieure à celle d'une variance unité. Pour une matrice de covariance générale, ce ressort s'écrit $-\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu})$. La :numref:`fig_mdl-dyn-score-field` illustre le champ de score d'une densité bimodale en dimension deux.

<!--en:106c121a-->
![Le score $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$ d'un mélange gaussien à deux composantes, tracé sur les lignes de niveau de la densité. Les flèches pointent vers les densités croissantes et s'annulent aux points critiques ; les points orange marquent les deux modes, et le point de symétrie qui les sépare est un troisième zéro, de courbure différente. Les flèches ont leur longueur réelle $\|\nabla p\|/p$, plafonnée à $4$ dans les queues lointaines où elle croît sans borne ; elles sont courtes près des modes et du point selle.](../img/mdl-dyn-score-field.svg)

<!--en:7e1f7b00-->
### Le score d'un mélange de gaussiennes

<!--en:1b9bcac3-->
Notre densité de données étant un mélange, il nous faut son score sous une forme que nous puissions évaluer et interpréter. Pour $p(x) = \sum_k w_k\, N_k(x)$ de poids $w_k$ et de composantes $N_k(x)=\mathcal{N}(x; \mu_k, v_k)$, dérivons directement $\log p$ :

<!--en:21d566ba-->
Le score du mélange est une moyenne pondérée des ressorts de ses composantes. Le poids $r_k(x)$ est la *responsabilité* de la composante $k$, c'est-à-dire la probabilité a posteriori qu'une observation située en $x$ provienne d'elle, comme à la :numref:`sec_mdl-fisher-divergence`. Pour deux composantes de poids égaux, de moyennes $\pm\mu$ et de variance commune $v_0$, les responsabilités se ramènent à une fonction logistique de $x$ et le score prend la forme explicite

<!--en:d031ed00-->
Au voisinage de chaque mode, $\tanh \to \pm 1$ et le score se confond avec le ressort local $-(x \mp \mu)/v_0$. Pour notre mélange fil conducteur, $\mu=2$ et $v_0=0.25$, ce qui donne $s_0(x)=8\tanh(8x)-4x$. En $x = 0$, le score s'annule – c'est le troisième point critique – et il s'écarte de zéro avec la pente

<!--en:3abfdc56-->
Une pente strictement positive signifie que $x=0$ est un minimum de la densité, donc un point répulsif du flot ascendant $\dot x=s_0(x)$. Le mélange possède deux modes exactement lorsque $\mu^2>v_0$ ; dès que $\mu^2\le v_0$, ils fusionnent en un seul (exercice :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`).

<!--en:636765c7-->
Dans le code, nous utilisons la formule générale :eqref:`eq_mdl-dyn-mixture-score`, avec un softmax numériquement stable pour les responsabilités, car les expériences ultérieures requièrent le score de $p_t$ à tout instant. L'expression en tangente hyperbolique, les zéros et la pente $60$ servent de tests de validation de l'implémentation.

<!--en:79b9e352-->
Les vérifications réussissent : les deux formules coïncident à la précision machine, et les zéros ainsi que la pente se trouvent exactement aux valeurs calculées. La figure révèle en outre les zones où le score est grand : dans la vallée entre les modes, où la densité est presque nulle mais où son logarithme remonte abruptement vers chacun des deux modes, ainsi que dans les queues.

<!--en:c59094b0-->
## L'équation de continuité et l'EDO de flot de probabilité

<!--en:b301868d-->
L'équation de Fokker-Planck décrit des particules animées d'un mouvement aléatoire. Quelle loi gouverne des particules qui se déplacent de façon déterministe ? Il s'avère que ces deux lois coïncident dès que l'on exprime le bruit sous la forme d'une vitesse.

<!--en:5434c366-->
### Conservation de la probabilité

<!--en:d5af3bd9-->
Oublions un instant le bruit. Supposons que chaque particule suive un champ de vitesse $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$. À quelle EDP obéit leur densité $q_t$ ? La probabilité n'étant ni créée ni détruite, la masse contenue dans un domaine fixe $\Omega$ ne peut varier qu'en traversant sa frontière. Les particules franchissent un petit élément de surface à un taux égal au produit de la densité par la vitesse. Nous appelons cette densité de flux le **courant de probabilité**, $\mathbf j=q\,\mathbf u$ : en chaque point, il mesure le débit de probabilité par unité d'aire à travers une surface placée en ce point. Le bilan de masse sur le domaine s'écrit

<!--en:1d6af6d8-->
où le théorème de la divergence :eqref:`eq_mdl-dyn-divergence-theorem` a transformé le flux au bord en une intégrale de volume. La masse intérieure varie à l'opposé du flux sortant net. Comme $\Omega$ est arbitraire, les intégrandes coïncident en tout point, ce qui donne l'**équation de continuité** :

<!--en:13d525ca-->
La densité en un point diminue au rythme auquel le courant y diverge. En dimension un, ce bilan s'écrit $\partial_t \int_a^b q\,dx = j(a) - j(b)$ : ce qui entre en $a$ moins ce qui sort en $b$. La :numref:`fig_mdl-dyn-fokker-planck-flux` l'illustre.

<!--en:fd321551-->
![L'équation de continuité vue comme bilan de flux. La vitesse est ici une dérive constante $f$ et la densité est notée $p$ : la densité $p(x)$ (en bleu) est entraînée par $f$, ce qui engendre le courant de probabilité $j(x)=f\,p(x)$. Sur la fenêtre allant de $a$ à $b$ sur le flanc droit de la bosse, la masse intérieure (en orange) croît au taux $j(a)-j(b)$, le flux entrant net : il entre davantage de courant en $a$ qu'il n'en sort en $b$ car la densité est plus élevée en $a$.](../img/mdl-dyn-fokker-planck-flux.svg)

<!--en:1c5e2f77-->
Ce bilan précise également ce qui se produit aux bords du domaine. Sur $\mathbb R^d$ tout entier, nous supposons que le courant s'annule à l'infini. Pour l'équation de Fokker-Planck, cela signifie que $\mathbf fp_t$ et $\nabla p_t$ tendent vers zéro, ce qu'assurent des queues gaussiennes même lorsque la dérive d'OU croît linéairement. L'intégration de l':eqref:`eq_mdl-dyn-continuity` sur $\mathbb{R}^d$ donne alors $\frac{d}{dt}\int q_t = 0$ : la probabilité totale est conservée. Sur un domaine borné, une condition aux limites *réfléchissante* impose $\mathbf j\cdot\mathbf n=0$, ce qui conserve aussi la masse, tandis qu'une frontière *absorbante* impose $q=0$ et laisse la masse s'échapper.

<!--en:77fd497c-->
Deux cas simples montrent l'équation à l'œuvre en dimension un. Pour une translation $u=c$, l'équation s'écrit $\partial_tq+c\,\partial_xq=0$, de solution $q_t(x)=q_0(x-ct)$ : le profil glisse sans se déformer. Pour une contraction $u=-x$, chaque particule suit $x(t)=x(0)e^{-t}$, le nuage se contracte d'un facteur $e^{-t}$ et, comme la masse de chaque intervalle est préservée, la densité transportée le long de chaque trajectoire est multipliée par $e^{t}$.

<!--en:3112051c-->
Cette contraction suggère une loi générale pour la densité observée le long d'une particule en mouvement. En développant la divergence à l'aide de la règle du produit,

<!--en:858624cb-->
l'équation de continuité devient $\partial_tq+\mathbf u\cdot\nabla q=-q\,\nabla\cdot\mathbf u$. D'après la règle de la chaîne, le membre de gauche est la dérivée temporelle de $q$ le long d'une trajectoire $\mathbf x(t)$ de $\dot{\mathbf x}=\mathbf u$. En divisant par $q$,

<!--en:328ec41f-->
Le long d'une trajectoire, la log-densité décroît au taux de la dilatation locale. Pour la contraction, $\nabla\cdot u=-1$ et la log-densité croît au taux $1$, conformément au calcul précédent. Les trajectoires de $\dot{\mathbf x}=\mathbf u$ sont appelées **caractéristiques** de l'équation de continuité. Cette relation n'est autre que la formule de changement de variables instantané de la :numref:`sec_mdl-continuous-normalizing-flows`, démontrée là-bas directement le long des trajectoires.

<!--en:e3734599-->
### La diffusion vue comme transport

<!--en:c3ae7de3-->
L'équation de Fokker-Planck :eqref:`eq_mdl-dyn-fokker-planck` n'a pas encore la forme d'une équation de continuité : à côté du terme de transport $-\nabla \cdot (\mathbf{f} p)$ figure un laplacien. La règle de la chaîne transforme ce laplacien en terme de transport. Ce calcul d'une seule ligne est le plus fécond de toute la section. Partout où $p > 0$,

<!--en:24bf620d-->
ce qui n'est autre que la dérivée de $\log p$ lue à l'envers, et par conséquent

<!--en:432932dd-->
Le terme de diffusion est la divergence d'un courant égal au produit de la densité par $+\tfrac12 g^2\nabla\log p$. Passé au membre de gauche d'une équation de continuité, il apparaît affecté d'un signe moins, sous la forme d'une vitesse $-\tfrac12 g^2\nabla\log p$.

<!--en:4bc28830-->
**Proposition (Fokker-Planck est une équation de continuité).** *Partout où $p_t > 0$, l'équation de Fokker-Planck :eqref:`eq_mdl-dyn-fokker-planck` équivaut à*

<!--en:f59a5933-->
**Démonstration.** Reportons l':eqref:`eq_mdl-dyn-diffusion-as-transport` dans l':eqref:`eq_mdl-dyn-fokker-planck` et regroupons les deux divergences :

<!--en:4e081798-->
À l'échelle des densités, l'EDS déplace la probabilité exactement comme si chaque particule suivait la vitesse $\mathbf u_t$ : la dérive augmentée d'une poussée descendant le gradient de la log-densité. Le courant associé vaut

<!--en:a3744fe6-->
L'équation de la chaleur montre concrètement l'allure de cette vitesse. Prenons $\mathbf f=0$ et $p_t=\mathcal N(0,v_t)$ en dimension un avec $v_t=v_0+g^2t$. Le score vaut $-x/v_t$, d'où

<!--en:8dcf4565-->
La vitesse pointe vers l'extérieur en proportion de la distance au centre, et elle faiblit à mesure que la densité s'étale. L'EDO $\dot x=g^2x/(2v_t)$ est à variables séparables : $\frac{d}{dt}\log x=\frac{g^2}{2v_t}=\frac12\frac{d}{dt}\log v_t$, d'où

<!--en:d862a973-->
Chaque particule est dilatée du même facteur, et une gaussienne dilatée d'un facteur $\sqrt{v_t/v_0}$ possède une variance $v_t$, égale à celle engendrée par le mouvement brownien. Pour $v_0=g=1$ et $t=3$, chaque particule voit sa distance à l'origine doublée. Une particule brownienne partie de $x=1$ aboutit quant à elle en $1$ plus un tirage d'écart-type $\sqrt3\approx1.73$. Les deux processus produisent à tout instant le même histogramme, mais déplacent les particules individuelles différemment (:numref:`fig_mdl-dyn-diffusion-outward-flow`).

<!--en:b52985ed-->
![L'équation de la chaleur $\partial_tp=\frac12\partial_{xx}p$ issue de $p_0=\mathcal N(0,1)$, résolue sous forme de flot. (a) La densité en $t=0$ et en $t=3$, avec la vitesse $u_0(x)=x/2$ représentée par des flèches sur l'axe : orientée vers l'extérieur et proportionnelle à la distance. La particule située en $x=1$ atteint $x=2$ en $t=3$, et la densité qu'elle transporte diminue de moitié. (b) Trajectoires du flot $x(0)\sqrt{1+t}$, lisses et sans croisement, comparées à trois trajectoires browniennes issues de $x=1$ et à leur enveloppe à un écart-type $1\pm\sqrt t$.](../img/mdl-dyn-diffusion-outward-flow.svg)

<!--en:3f0d4629-->
Cette construction connaît toutefois une limite. Lorsque $v_0\to0$, la vitesse aux petits temps vaut $g^2x/(2g^2t)=x/(2t)$, qui n'est pas bornée quand $t\to0$. Un flot déterministe ne peut étaler une masse ponctuelle en une gaussienne qu'au moyen d'un champ qui explose à l'instant initial, car un flot lipschitzien envoie toujours un point unique sur un point unique.

<!--en:03838ec2-->
La cellule suivante exécute cet exemple. À partir d'un unique tirage de $20{,}000$ points selon $\mathcal N(0,1)$, elle forme à $t=3$ un nuage brownien (en ajoutant un accroissement indépendant $\mathcal N(0,3)$) ainsi qu'un nuage de flot en intégrant $\dot x=x/(2(1+t))$ par la méthode de Heun (:numref:`sec_mdl-euler-runge-kutta`). Elle affiche les deux écarts-types et l'écart maximal entre le nuage de flot et le double de l'échantillon initial.

<!--en:2bae5f92-->
Les deux nuages présentent un écart-type de $2.00$ à une erreur d'échantillonnage d'ordre $0.01$ près, et l'application de flot coïncide avec $x\mapsto2x$ à une erreur de Heun inférieure à $10^{-5}$ près. Des chocs aléatoires et un étirement déterministe ont engendré le même histogramme.

<!--en:d7a1b7fe-->
### L'EDO de flot de probabilité

<!--en:4cdcd580-->
L'équation de la chaleur n'était qu'un premier exemple. La proposition précédente garantit que la même construction s'applique à toute EDS de notre forme : suivre la vitesse $\mathbf u_t$ définit une EDO,

<!--en:ab8dde3c-->
l'**EDO de flot de probabilité** :cite:`song2021score`. La proposition suivante constitue le premier des deux résultats fondamentaux que les modèles génératifs retiennent de cette section.

<!--en:bcbf2838-->
**Proposition (le jumeau déterministe).** *Soit $p_t$ la densité marginale de $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$, $\mathbf{X}_0 \sim p_0$, supposée lisse et strictement positive afin de vérifier l'équation de Fokker-Planck. Supposons que $\mathbf u_t$ soit continue en $t$, continûment différentiable en $\mathbf x$ et lipschitzienne en $\mathbf x$ de constante indépendante de $t$. Soit $\mathbf{x}(t)$ la solution de l':eqref:`eq_mdl-dyn-pf-ode` avec $\mathbf{x}(0) \sim p_0$. Alors $\mathbf{x}(t) \sim p_t$ pour tout $t$ : l'EDO et l'EDS partagent toutes leurs marginales temporelles.*

<!--en:fa7688b1-->
**Démonstration.** D'après le théorème d'existence et d'unicité de la :numref:`sec_mdl-ode-existence-uniqueness`, un champ lipschitzien de constante indépendante de $t$ admet une unique trajectoire passant par chaque point, vers l'avant comme vers l'arrière, de sorte que son application de flot à l'instant $t$ est une bijection de $\mathbb R^d$. Notons $q_t$ la densité de l'état de l'EDO. Il n'y a ici aucune circularité : le champ $\mathbf{u}_t$ est construit à partir de $p$, et non de $q$ ; c'est donc une vitesse connue, et $q_t$ obéit à l'équation de continuité $\partial_t q + \nabla \cdot (q \mathbf{u}_t)=0$. Par la proposition précédente, $p_t$ résout cette même équation, avec la même condition initiale $q_0 = p_0$. L'établissement de la loi d'évolution de la log-densité :eqref:`eq_mdl-dyn-log-density-rule` n'utilisait que cette EDP ; par conséquent, le long de chaque caractéristique, $\log q_t$ et $\log p_t$ varient au même taux $-\nabla\cdot\mathbf u_t$ en partant de valeurs égales. Comme les caractéristiques atteignent tout point de l'espace, $q_t = p_t$ partout. $\blacksquare$

<!--en:52f109a3-->
L'hypothèse de Lipschitz est vérifiée pour la dérive d'OU ainsi que pour le score d'une gaussienne ou d'un mélange gaussien dont les composantes ont des variances strictement positives, sa pente restant bornée pour $t$ dans $[0,T]$.

<!--en:1dc37f5b-->
Les lois marginales coïncident, mais non les trajectoires. Une trajectoire d'EDS est irrégulière et en croise d'autres. Une trajectoire d'EDO est lisse, et deux trajectoires ne se rencontrent jamais au même point au même instant par unicité (panneau (b) de la :numref:`fig_mdl-dyn-diffusion-outward-flow`).

<!--en:02bb7aee-->
L'EDO donne également accès à la vraisemblance. En intégrant la loi de variation de la log-densité :eqref:`eq_mdl-dyn-log-density-rule` avec $q_t=p_t$ le long d'une trajectoire entre $0$ et $T$, on obtient

<!--en:ad9a3717-->
La log-densité d'un point de données est égale à la log-densité de son image à l'instant $T$, presque gaussienne et facile à évaluer, augmentée de la dilatation accumulée en chemin. En remplaçant le score exact par un score appris, on obtient, à l'erreur du solveur près, la log-densité du *modèle* défini par ce champ :cite:`song2021score`. C'est l'une des deux quantités par lesquelles on rapporte la vraisemblance d'un modèle de diffusion, l'autre étant une borne variationnelle (:numref:`sec_diffusion-design-space`).

<!--en:5c5184eb-->
### Comparaison des marginales de l'EDS et de l'EDO

<!--en:b1e8732b-->
Le flot de la chaleur se résumait à la dilatation d'une seule gaussienne. Sur le mélange, la proposition est mise à plus rude épreuve : la densité change de forme, passant de deux modes à un seul, et le processus irrégulier comme le processus lisse doivent néanmoins s'accorder à tout instant. À partir d'un même échantillon tiré de $p_0$, nous lançons deux nuages de $20{,}000$ particules : l'un suit l'EDS par des pas d'Euler-Maruyama, l'autre suit l'EDO de flot de probabilité par des pas de Heun utilisant le score exact. Comme étalon, nous calculons la distance de Kolmogorov-Smirnov à un échantillon entre chaque nuage et la fonction de répartition exacte de $p_t$, c'est-à-dire l'écart maximal entre les fonctions de répartition empirique et exacte. Pour un échantillon exact de taille $n$, cette distance ne dépasse $1.36/\sqrt n$ que dans $5\%$ des cas. Avant d'examiner la sortie, devinez pour lequel des deux nuages la distance varie le plus d'un instantané au suivant.

<!--en:ea80f902-->
Dans la plupart des exécutions, les deux nuages restent dans la bande de $0.0096$ aux trois instants, avec des distances comprises entre environ $0.003$ et $0.01$. Une valeur dépassant légèrement ce seuil n'a rien d'alarmant : la bande correspond à un seuil de $5\%$, qu'un échantillon exact franchit une fois sur vingt. À $t=0.25$, la loi marginale est encore bimodale et les deux histogrammes reproduisent fidèlement ses deux modes ; à $t=1$, elle n'en compte plus qu'un (l'instant de fusion vaut $0.78$, voir l'exercice :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`).

<!--en:a737b9c2-->
Venons-en à la devinette. La distance de l'EDO demeure identique aux trois instants, jusqu'au dernier chiffre affiché. Une application strictement croissante qui transporte $p_0$ sur $p_t$ transporte du même coup la fonction de répartition empirique de l'échantillon ; le nuage de l'EDO conserve donc la distance de son échantillon initial, à la seule erreur du solveur près. Le nuage de l'EDS est en revanche brassé par un nouveau bruit à chaque pas, ce qui fait fluctuer sa distance.

<!--en:3a916e91-->
## Retournement du temps

<!--en:72df63eb-->
L'EDS directe transforme les données en bruit. La génération exige de dérouler ce processus à rebours, du bruit vers les données. Cela peut sembler impossible : on ne sait pas résoudre l'équation de la chaleur à rebours à partir d'une densité finale arbitraire, car le lissage efface des détails que rien ne saurait restaurer. Mais nous ne la résolvons pas à rebours : la famille directe $p_t$ est donnée, et nous cherchons uniquement un processus qui visite ces mêmes lois dans l'ordre inverse (:numref:`fig_mdl-dyn-forward-reverse`) ; sa dérive contiendra $\nabla\log p_t$, où sont conservés les détails effacés. L'EDO de flot de probabilité intégrée à rebours constitue un tel processus. Pour l'EDS, la réponse est moins immédiate : le processus rétrograde est encore une diffusion, et sa dérive porte une correction par le score double de celle de l'EDO.

<!--en:5d32bcbb-->
![Les lois marginales directes du mélange fil conducteur $p_0=\frac12\mathcal N(-2,0.25)+\frac12\mathcal N(2,0.25)$ sous le processus d'OU de paramètres $\theta=1$ et $g=\sqrt2$, exactes à tout instant. Les processus inverses de cette section parcourent ces mêmes marginales de droite à gauche. Le sommet plat vers $t\approx0.78$ correspond à l'instant où les deux modes fusionnent.](../img/mdl-dyn-forward-reverse.svg)

<!--en:422b0f12-->
### La formule de Bayes sur un pas infinitésimal

<!--en:ce5f1f52-->
Pour inverser un petit pas, utilisons la formule de Bayes afin de demander d'où venait une particule. Sur un bref intervalle $\tau$, le pas direct est donné par la gaussienne d'Euler-Maruyama (:numref:`sec_mdl-euler-maruyama`) :

<!--en:d5d184dc-->
Conditionnons maintenant par le point d'arrivée $\mathbf{x}_{t+\tau} = \mathbf{y}$. La formule de Bayes exprime la loi des points de départ probables comme le noyau direct repondéré par la densité marginale à l'instant $t$ :

<!--en:c7687878-->
Un point de départ est vraisemblable s'il pouvait atteindre $\mathbf y$ et s'il était déjà probable au départ. Passons au logarithme et développons $\log p_t(\mathbf{x})$ au voisinage du point d'arrivée : $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y}) \cdot \nabla \log p_t(\mathbf{y})$. Le déplacement $\mathbf x-\mathbf y$ étant de taille $\sqrt{\tau}$, le terme quadratique négligé est d'ordre $\tau$ et ne modifie la distribution a posteriori qu'à un ordre supérieur. À ce même ordre, on peut évaluer $\mathbf f$ en $\mathbf y$ plutôt qu'en $\mathbf x$, puisque $\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)$ est d'ordre $\sqrt\tau$ et se trouve multiplié par $\tau$. Or ajouter un terme linéaire à l'exposant d'une gaussienne décale sa moyenne du produit de la variance par la pente sans modifier sa variance (par mise sous forme canonique). Ici, l'exposant vaut $-\|\mathbf{x} - (\mathbf{y} - \mathbf{f}(\mathbf y,t)\,\tau)\|^2 / (2 g^2 \tau)$, la variance est $g^2\tau$ et la pente vaut $\nabla \log p_t(\mathbf{y})$ :

<!--en:708e3d72-->
Un pas rétrograde se compose donc d'une impulsion gaussienne de même variance $g^2\tau$, dont la dérive est la dérive directe corrigée par le facteur complet $g^2$ multiplié par le score. La marginale $p_t$ joue le rôle d'une distribution a priori qui infléchit le pas inversé vers les régions où se trouvait la densité des données.

<!--en:b2871f17-->
### L'EDS à temps inversé

<!--en:87065731-->
Ce calcul sur un pas reste heuristique : il repose sur un développement au premier ordre à partir d'un noyau approché. :citet:`Anderson.1982` a démontré qu'il fournit néanmoins la réponse exacte pour le processus complet. Énonçons son théorème sans démonstration : le retournement temporel de la diffusion $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ est l'**EDS à temps inversé**

<!--en:c01c2576-->
intégrée de $t = T$ jusqu'à $t = 0$. Ici, $\bar{\mathbf{W}}$ désigne un mouvement brownien parcouru à rebours dans le temps ; en simulation, cela revient simplement à tirer un nouvel accroissement gaussien indépendant à chaque pas rétrograde. Lancé depuis $\mathbf{X}_T \sim p_T$, ce processus admet pour marginale $p_t$ à tout instant intermédiaire et restitue en $t=0$ la densité des données. Le théorème d'Anderson identifie la loi du processus inversé dans son ensemble ; ci-dessous, nous démontrons uniquement l'égalité des lois marginales, qui est la seule propriété requise pour l'échantillonnage.

<!--en:c3b9e5aa-->
Lue pas à pas, cette équation redonne le calcul de la sous-section précédente. Redescendre de $t+\tau$ à $t$ correspond à un pas $dt=-\tau$, de sorte que la particule se déplace de $-[\mathbf f-g^2\nabla\log p_t]\,\tau$ plus une impulsion de variance $g^2\tau$, ce qui est exactement la gaussienne de l':eqref:`eq_mdl-dyn-reverse-step`. Pour le calcul, il est plus commode d'utiliser une horloge qui avance. Dans l'**horloge inversée** $\bar t=T-t$, ce même processus devient une EDS ordinaire de dérive $-\mathbf f+g^2\,\nabla\log p_t$ et de bruit $g$ : la dérive change de signe avec le sens d'écoulement du temps, tandis que le bruit y est indifférent.

<!--en:8bee5a33-->
Le cas le plus simple se vérifie à la main. Prenons le processus d'OU à l'état stationnaire, $p_t=\mathcal N(0,1)$ pour tout $t$, avec $\theta=1$, $g=\sqrt2$ et un score égal à $-x$. La vitesse du flot de probabilité vaut $-x-\tfrac12\cdot2\cdot(-x)=0$ : les particules de l'EDO restent immobiles et le nuage demeure distribué selon $\mathcal N(0,1)$. Dans l'horloge inversée, l'EDS inverse a pour dérive $-f+g^2s_t=x-2x=-x$ et pour bruit $\sqrt2$, soit exactement le même processus d'OU. Le processus d'OU stationnaire est son propre retourné temporel.

<!--en:7a1b6361-->
Si l'on remplaçait $g^2$ par $\tfrac12g^2$, la dérive inverse vaudrait $x-x=0$ et le nuage s'étalerait comme un mouvement brownien au lieu de rester stationnaire. L'EDS inverse a donc impérativement besoin du facteur complet $g^2$, le double de la correction de l'EDO. Toute une famille d'échantillonneurs permet d'éclairer ce facteur.

<!--en:23970973-->
**Proposition (une famille à marginales fixées).** *Soit $p_t$ la densité marginale de l'EDS directe, sous les hypothèses de la proposition du jumeau déterministe et en supposant de plus $\mathbf f$ lipschitzienne en $\mathbf x$. Pour tout $\lambda \ge 0$, l'EDS à temps inversé d'amplitude de bruit $\lambda g$ et de dérive*

<!--en:184f6410-->
*admet les marginales $p_t$ lorsqu'elle part de $p_T$. Le choix $\lambda = 1$ donne l'EDS inverse d'Anderson :eqref:`eq_mdl-dyn-reverse-sde` ; le choix $\lambda = 0$ donne l'EDO de flot de probabilité :eqref:`eq_mdl-dyn-pf-ode`.*

<!--en:c90b185e-->
Plus un échantillonneur injecte de bruit, plus sa correction par le score doit être forte.

<!--en:67a709fd-->
**Démonstration.** Travaillons dans l'horloge inversée $\bar t = T - t$ et posons $q_{\bar t} = p_{T-\bar t}$, l'évolution de la densité lue à rebours, de sorte que $\partial_{\bar t} q = -\partial_t p = \nabla \cdot (\mathbf{f} q) - \tfrac12 g^2 \Delta q$, où $\mathbf f$ et $g$ sont évalués au temps direct $T-\bar t$. Un processus $d\mathbf{Y} = \mathbf{b}'\,d\bar t + \lambda g\, d\mathbf{W}$ écrit dans l'horloge inversée obéit à sa propre équation de Fokker-Planck $\partial_{\bar t} q = -\nabla \cdot (q\, \mathbf{b}') + \tfrac{\lambda^2}{2} g^2 \Delta q$. Pour que les deux équations coïncident, il faut

<!--en:b2df838d-->
où *les deux* laplaciens ont été réécrits sous forme de transport grâce à l':eqref:`eq_mdl-dyn-diffusion-as-transport`. Cette égalité est satisfaite en prenant $\mathbf{b}' = -\mathbf{f} + \tfrac{1+\lambda^2}{2} g^2 \nabla \log q$. Une dérive $\mathbf b'$ dans l'horloge inversée correspond à une dérive $-\mathbf b'$ en temps direct, ce qui établit l':eqref:`eq_mdl-dyn-reverse-family`. Il reste à passer de l'égalité des équations d'évolution et de la condition initiale $q_0 = p_T$ à l'égalité des lois marginales, étape qui requiert l'unicité. Pour $\lambda = 0$, c'est l'argument le long des caractéristiques du jumeau déterministe. Pour $\lambda > 0$, c'est l'unicité énoncée après l':eqref:`eq_mdl-dyn-fokker-planck`, que nous avons admise ; elle s'applique car $\mathbf b'$ est lipschitzienne dès que $\mathbf f$ et $\mathbf u_t$ le sont. $\blacksquare$

<!--en:e2b67213-->
Cette démonstration explique aussi le facteur deux. Un processus inverse de bruit $\lambda g$ lisse sa propre densité ; sa dérive doit donc annuler deux lissages à la fois. Un premier terme $\tfrac12 g^2 \nabla \log p_t$ annule le lissage direct : c'est toute la correction de l'EDO de flot de probabilité, qui n'injecte aucun bruit. Un second terme $\tfrac{\lambda^2}2 g^2 \nabla \log p_t$ compense le lissage causé par le bruit propre du processus inverse. Le choix d'Anderson $\lambda = 1$ réunit ces deux moitiés. Les lois marginales ne déterminent toutefois pas la dérive de manière unique : toute autre dérive produisant les mêmes marginales diffère de $\mathbf b'$ d'un champ $\mathbf w$ vérifiant $\nabla\cdot(q\mathbf w)=0$, et l'exercice :exref:`ex_mdl-fokker-planck-probability-flow-divergence-free` construit de tels champs.

<!--en:83b394fb-->
À quoi sert ce degré de liberté ? Le bruit permet à un échantillonneur d'oublier. Une erreur sur la loi de l'état, qu'elle vienne d'un départ qui n'est pas tout à fait $p_T$ ou d'un pas antérieur, est intégralement transportée par l'EDO jusqu'à $t=0$ : son application de flot est bijective et n'efface rien. Le bruit d'une EDS dissipe une partie de cette erreur (l'exercice :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch` rend ces deux affirmations précises). En contrepartie, le terme de score est plus grand et un long pas bruité introduit sa propre erreur. Les échantillonneurs des modèles de diffusion choisissent $\lambda$ en arbitrant entre ces deux effets (:numref:`sec_diffusion-samplers`). Quel que soit ce choix, l'échantillonneur requiert le même champ $\nabla\log p_t$, si bien qu'une seule estimation du score suffit à toute la famille.

<!--en:18047dc2-->
La :numref:`fig_mdl-dyn-lambda-family` illustre trois valeurs de $\lambda$ sur le mélange fil conducteur. Les trajectoires déterministes bifurquent vers les deux modes autour de $\bar t\approx2.2$, soit près du temps direct $0.78$, à l'instant où la marginale cesse d'être bimodale.

<!--en:41ac9ef8-->
![Trajectoires à temps inversé issues des quatre mêmes points de départ en $t=T$, utilisant le score exact du mélange fil conducteur avec la dérive $\mathbf{f} - \tfrac{1+\lambda^2}{2} g^2 \nabla \log p_t$ et le bruit $\lambda g$. L'EDO de flot de probabilité ($\lambda = 0$) est déterministe ; $\lambda = 0.5$ et l'EDS inverse d'Anderson ($\lambda = 1$) ajoutent du bruit ainsi qu'une correction par le score plus marquée. Les trois histogrammes en $t=0$, de $20{,}000$ particules chacun (à droite), concordent avec la densité des données $p_0$.](../img/mdl-dyn-lambda-family.svg)

<!--en:c519badb-->
### Échantillonnage à temps inversé

<!--en:94cdf334-->
Générons maintenant des données en utilisant le score exact en guise de réseau entraîné. Pour cette expérience, rendons les données asymétriques. Les modes conservent leur position et leur largeur, mais les quatre cinquièmes de la masse sont placés à gauche : $p_0=0.8\,\mathcal N(-2,0.25)+0.2\,\mathcal N(2,0.25)$. Un échantillonneur partant d'un bruit symétrique doit alors retrouver aussi bien les proportions que l'emplacement des modes – une épreuve à laquelle il pourrait échouer.

<!--en:1574b215-->
Nous tirons $20{,}000$ points selon $\mathcal{N}(0, 1)$, qui remplace $p_T$ en $T = 3$, puis nous intégrons l'EDS inverse d'Anderson jusqu'à $t = 0$ par des pas d'Euler-Maruyama dans l'horloge inversée. La cellule mesure d'abord l'écart entre $p_T$ et $\mathcal N(0,1)$, puis compare l'échantillon obtenu aux données : masse située à gauche de l'origine, moyennes et écarts-types des modes et distance de KS à $p_0$ mise en regard de celle d'un échantillon exact de même taille.

<!--en:37c994ca-->
L'échantillonneur restitue fidèlement les données. Ses modes tombent à moins de $0.02$ environ de $\pm2$, leurs largeurs sont proches de $0.5$ et quatre cinquièmes des particules finissent à gauche, au centième près. Ce dernier chiffre mérite toute notre attention. La moitié des particules sont parties à droite de l'origine, et rien dans l'échantillonneur ne mentionne les poids du mélange hormis le score. Où le score loge-t-il cette information ? Pas près de $t=0$ : à cet instant, les responsabilités dans l':eqref:`eq_mdl-dyn-mixture-score` valent $0$ ou $1$ partout où la densité n'est pas négligeable, et le score se réduit à l'un des deux ressorts $-(x\pm2)/0.25$, quels que soient les poids. C'est la cécité du score aux poids de modes éloignés déjà mise en évidence à la :numref:`sec_mdl-fisher-divergence`. Pas en $t=3$ non plus : les deux composantes y sont presque confondues avec la même gaussienne, et la responsabilité de celle de gauche avoisine son poids $0.8$ quelle que soit la position de la particule. Mais les deux ressorts coïncident alors presque eux aussi : leur différence vaut $2m_t/v_t$, pour des moyennes de composantes $\mp m_t$ et une variance $v_t$, soit à peine $0.2$ en $t=3$ contre $16$ en $t=0$. Pondérer par $0.8$ et $0.2$ deux ressorts quasi identiques ne produit qu'une légère poussée uniforme vers la gauche, sans décider du mode final d'aucune particule.

<!--en:f53b09bb-->
Les poids agissent entre ces deux extrêmes, pendant que les modes se séparent. Les deux composantes ont la même responsabilité au point $x^*_t=v_t\ln(0.8/0.2)/(2m_t)$. Une particule située à gauche de ce seuil a plus de chances de provenir de la composante gauche et, sous le processus inverse, plus de chances d'y aboutir. En $t=3$, cette ligne de partage des eaux se trouve en $x^*\approx7$, loin à droite de toutes les particules. En $t=1$, elle s'est rapprochée jusqu'à $0.85$, si bien qu'une particule située en $x=+0.5$ a encore plus de chances de finir à gauche qu'à droite. En $t=0$, elle se stabilise à $0.09$, au fond de la vallée, mais à ce stade la vallée s'est déjà vidée. À fort bruit, les poids sont présents partout sans rien trancher ; à faible bruit, ils trancheraient, mais plus aucune particule ne s'y trouve.

<!--en:612bbd4c-->
La distribution initiale n'était pas tout à fait exacte, et cela n'a guère eu d'importance. Avec des poids inégaux, $p_T$ n'a pas entièrement oublié les données : sa moyenne vaut $-1.2\,e^{-3}\approx-0.06$, et la première ligne affiche un écart allant jusqu'à $0.0145$ par rapport à $\mathcal N(0,1)$, pour un pic à $0.40$. Le bruit de l'EDS inverse efface l'essentiel de ce décalage initial : il ne coûte qu'environ $0.002$ sur la masse du mode gauche, moins que la fluctuation binomiale de $0.003$ de la proportion affichée. L'EDO de flot de probabilité, qui n'oublie rien, perdrait plusieurs fois davantage (exercice :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`).

<!--en:39077580-->
L'échantillonneur n'est pas exact, et la ligne donnant la distance de KS n'en livre qu'un indice discret. Les deux distances sont de l'ordre du seuil de $0.0096$. Celle de l'échantillonneur est généralement la plus élevée et franchit la bande environ une fois sur six, là où un échantillon exact ne le fait qu'une fois sur vingt. Une seule exécution de cette taille ne suffit pas à distinguer un tel échantillonneur d'un tirage exact. Outre le point de départ, une seconde source d'erreur intervient : la discrétisation. Le schéma d'Euler-Maruyama étant d'ordre faible un (:numref:`sec_mdl-euler-maruyama`), sa sortie présente un biais proportionnel au pas. Ce biais se loge dans les largeurs des modes, mais une unique exécution ne peut l'y mesurer : l'erreur de Monte-Carlo sur un écart-type estimé à partir de $M$ échantillons vaut l'écart-type divisé par $\sqrt{2M}$, soit environ $0.003$ pour le mode gauche avec ses $16{,}000$ échantillons et $0.006$ pour le mode droit avec $4{,}000$.

<!--en:e4f1abe9-->
On peut isoler ce biais sans échantillonner. Pour des données gaussiennes $\mathcal N(2,0.25)$, correspondant au seul mode droit, la marginale reste une gaussienne $\mathcal N(m_t,v_t)$ de score $-(x-m_t)/v_t$ ; chaque pas rétrograde est alors affine en $x$, et la moyenne $m$ ainsi que la variance $V$ de l'état de l'échantillonneur suivent une récurrence exacte. En notant $\kappa_t=\theta-g^2/v_t$ la pente de la dérive inverse, cette récurrence s'écrit $m\leftarrow m+\Delta t\,(\kappa_tm+g^2m_t/v_t)$ et $V\leftarrow(1+\kappa_t\Delta t)^2V+g^2\Delta t$. Initialisée à la vraie loi $p_T$, elle ne comporte aucune autre erreur que celle de discrétisation. La cellule l'évalue sur des grilles uniformes allant de $300$ à $2{,}400$ pas, puis répartit un budget de $1{,}500$ pas de deux manières : uniformément, ou en concentrant $1{,}000$ d'entre eux sur $t\le0.5$.

<!--en:b707ca9a-->
Sur les quatre premières grilles, l'excès de largeur au-dessus de $0.5$ vaut $0.0096$, $0.0047$, $0.0024$ et $0.0012$ : il est divisé par deux chaque fois que le pas est divisé par deux, comme le veut un biais du premier ordre. À $600$ pas, la grille de notre simulation, il vaut $0.005$. C'est précisément l'ordre de grandeur de l'excès attendu sur les largeurs affichées, et aussi celui de leur erreur de Monte-Carlo : une seule simulation ne peut le discerner, tandis que la récurrence le résout exactement.

<!--en:77f9f8fc-->
Les deux dernières lignes posent la question du placement des pas. Répartir $1{,}500$ pas uniformément élimine les six dixièmes du biais à $600$ pas. Raffiner les pas d'un facteur dix uniquement sur $t\le0.5$, pour un même total de $1{,}500$ pas, en supprime près des neuf dixièmes. Comme un raffinement d'un facteur dix divise par dix le biais provenant de la zone raffinée, la chute de $0.0047$ à $0.0006$ montre que la quasi-totalité du biais final provient des pas effectués sur $t\le0.5$, soit le dernier sixième du parcours inverse.

<!--en:b0e28ba9-->
Deux phénomènes se conjuguent. D'une part, la dérive inverse y est la plus raide, avec une pente $\theta-g^2/v_0=1-8=-7$ en $t=0$ contre $-1$ près de $t=T$, de sorte que chaque pas commet une erreur plus importante. D'autre part, une erreur commise tôt dans la remontée du temps est contractée par tous les pas ultérieurs via le facteur $(1+\kappa_t\Delta t)^2<1$ de la récurrence, tandis qu'une erreur commise lors des tout derniers pas atteint la sortie sans atténuation. Pour des données plus étroites, la pente $\theta-g^2/v_0$ croît sans borne et le pas finit par se heurter à la limite de stabilité étudiée à la :numref:`sec_mdl-stiffness-implicit` ; nous en sommes loin ici. L'exercice :exref:`ex_mdl-fokker-planck-probability-flow-step-placement` quantifie ces deux effets et recherche la répartition optimale.

<!--en:069819aa-->
Tout cela reposait sur un score que nous savions écrire explicitement. Les données formaient un mélange à deux composantes, et les seules erreurs résiduelles provenaient du biais d'Euler-Maruyama et du léger écart entre $p_T$ et $\mathcal N(0,1)$. Les données réelles n'offrent aucune formule de ce genre, et calculer $p_t$ en résolvant l'équation de Fokker-Planck est hors de question : une grille de $100$ cellules par axe compte $100^d$ inconnues, où $d$ est le nombre de pixels. Le score doit donc être appris (:numref:`sec_mdl-score-matching-diffusion-flow`). Pour des images, nous ne disposons que d'échantillons de $p_0$ et de rien d'autre.

<!--en:30ac03ff-->
## Résumé

<!--en:a280bae1-->
La densité d'une EDS $d\mathbf X=\mathbf f\,dt+g\,d\mathbf W$ obéit à l'équation de Fokker-Planck $\partial_tp=-\nabla\cdot(\mathbf fp)+\tfrac12g^2\Delta p$ : la dérive transporte la densité et le bruit la lisse. Comme $\nabla p=p\nabla\log p$, ce lissage est lui-même un transport, de vitesse $-\tfrac12g^2\nabla\log p$, de sorte que la même densité est déplacée par une équation différentielle ordinaire, l'EDO de flot de probabilité $\dot{\mathbf x}=\mathbf f-\tfrac12g^2\nabla\log p_t$. Cette EDO possède à tout instant les lois marginales de l'EDS, des trajectoires lisses qui ne se croisent jamais et une formule de vraisemblance. Ces mêmes densités peuvent être parcourues en sens inverse par toute une famille de processus de bruit $\lambda g$ et de dérive $\mathbf f-\tfrac{1+\lambda^2}2g^2\nabla\log p_t$. Une moitié de la correction par le score annule le lissage direct tandis que le reste compense le bruit propre injecté par l'échantillonneur, raison pour laquelle l'EDS inverse d'Anderson ($\lambda=1$) porte une correction double de celle de l'EDO ($\lambda=0$). Nous avons établi ce résultat pour les lois marginales, en admettant l'unicité pour l'équation de Fokker-Planck, et cité le théorème d'Anderson pour le processus complet. Guidée par le score exact, l'EDS inverse a transformé un bruit symétrique en un mélange de poids $0.8$ et $0.2$, retrouvant aussi bien les modes que leurs proportions ; celles-ci se jouent à niveau de bruit intermédiaire, au moment où les modes se séparent. Dans tous ces échantillonneurs, la seule inconnue demeure le score $\nabla\log p_t$.

<!--en:2294243a-->
## Exercices

<!--en:4f5c5338-->
1. **Le laplacien comme opérateur de moyenne.** Prendre la moyenne d'une fonction lisse $\psi$ sur la sphère de rayon $r$ centrée en $\mathbf{x}$ donne $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$, comme annoncé à la :numref:`sec_mdl-dyn-vector-calculus`.
    1. Soit $\mathbf{e}$ un vecteur uniformément distribué sur la sphère unité de $\mathbb{R}^d$. Montrez par symétrie que $\mathbb{E}[e_i] = 0$, $\mathbb{E}[e_i e_j] = \delta_{ij}/d$ et $\mathbb{E}[e_i e_j e_k] = 0$. Utilisez ces moments dans un développement de Taylor de $\psi(\mathbf{x} + r\mathbf{e})$ pour démontrer la formule de moyenne. Pourquoi aucun terme en $r^3$ n'apparaît-il ?
    1. En dimension un, la sphère se réduit à la paire de points $x \pm \delta$. Montrez qu'un pas d'Euler explicite appliqué à l'équation de la chaleur $\partial_t p = D\,\partial_{xx} p$, en remplaçant $\partial_{xx} p$ par la différence centrée $(p_{i+1} - 2p_i + p_{i-1})/\delta^2$, remplace chaque $p_i$ par une combinaison pondérée de $p_{i-1}$, $p_i$ et $p_{i+1}$ dont les poids sont de somme unité. Déterminez le plus grand pas $\Delta t$ pour lequel ces trois poids restent positifs ou nuls. Pourquoi l'itération ne peut-elle alors jamais créer de nouveau maximum ?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`

<!--en:f1cd7307-->
1. **Équations des moments à partir de la formulation faible.** La loi d'évolution :eqref:`eq_mdl-dyn-expectation-evolution` a été établie pour des fonctions test s'annulant hors d'un ensemble borné. Supposons qu'elle reste valide pour des fonctions polynomiales $\phi$, ce que justifient les queues gaussiennes des densités étudiées dans cette section.
    1. Pour le processus d'OU unidimensionnel, prenez $\phi(x) = x$ puis $\phi(x) = x^2$ et établissez les EDO vérifiées par la moyenne $m(t)$ et la variance $v(t)$ de $X_t$. Montrez que l'on retrouve les EDO des moments :eqref:`eq_mdl-dyn-moment-odes` pour toute loi initiale $p_0$, gaussienne ou non. Vérifiez ce résultat à l'aide de `mixture_params` en calculant la moyenne et la variance du mélange bimodal à l'instant $t$.
    1. Pour l'EDS linéaire $d\mathbf{X} = \mathbf A\mathbf{X}\,dt + g\,d\mathbf{W}$ dans $\mathbb{R}^d$ avec une matrice constante $\mathbf A$, utilisez $\phi(\mathbf{x}) = x_i$ et $\phi(\mathbf{x}) = x_i x_j$ pour montrer que la moyenne et la covariance vérifient $\dot{\mathbf{m}} = \mathbf A\mathbf{m}$ et $\dot{\boldsymbol\Sigma} = \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^\top + g^2 \mathbf I$. Quelle équation matricielle une covariance stationnaire doit-elle résoudre ?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`

<!--en:aeb683b2-->
1. **Densité stationnaire par annulation du courant.**
    1. Posez $\partial_t p = 0$ dans l'équation de Fokker-Planck d'OU, $0 = \theta\,\partial_x(x p) + \tfrac12 g^2 \partial_{xx} p$. Intégrez une fois par rapport à $x$ et déduisez de la décroissance à l'infini que la constante d'intégration, égale à l'opposé du courant de probabilité :eqref:`eq_mdl-dyn-probability-current`, est nulle. Résolvez l'EDO du premier ordre obtenue et montrez que $p_\infty = \mathcal{N}(0, g^2/(2\theta))$ sans supposer de forme gaussienne.
    1. Reprenez ce raisonnement pour une dérive générale $f(x)$ à $g$ constant et exprimez $p_\infty$ à l'aide d'un potentiel $U$ vérifiant $f = -U'$. Réciproquement, étant donnée une densité $p \propto e^{-E(x)}$, déterminez la dérive qui rend $p$ stationnaire et exprimez-la en fonction du score de $p$.
    1. Appliquez ce résultat à la dérive à double puits $f(x) = x - x^3$ avec $g = \sqrt{2}$ et déterminez les modes de $p_\infty$. Que se passe-t-il pour la dérive instable $f(x) = \theta x$ avec $\theta > 0$ ?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-stationary-density`

<!--en:7e2ec036-->
1. **Fusion des modes.** Considérez le mélange symétrique à deux composantes dont le score est donné par l':eqref:`eq_mdl-dyn-tanh-score`.
    1. Établissez l':eqref:`eq_mdl-dyn-tanh-score` à partir de la formule des responsabilités :eqref:`eq_mdl-dyn-mixture-score`.
    1. Montrez que le score possède trois zéros lorsque $\mu^2 > v_0$ et le seul zéro $x = 0$ lorsque $\mu^2 \le v_0$. Classez chaque zéro comme maximum local ou minimum local de la densité. (Indication : la pente en $0$ vaut $(\mu^2-v_0)/v_0^2$.)
    1. Sous le processus d'OU, le mélange demeure symétrique, avec des moyennes de composantes $\pm\mu e^{-\theta t}$ et la variance de composante calculée par `mixture_params`. Déterminez l'instant $t^*$ auquel $p_t$ cesse d'être bimodale pour les paramètres de la section, $\mu = 2$, $v_0 = 0.25$, $\theta = 1$ et $g = \sqrt{2}$.
    1. Que signifie ce changement en $t^*$ pour un échantillonneur à temps inversé qui part du bruit ? (:citet:`Biroli.Bonnaire.deBortoli.ea.2024` analysent l'analogue en grande dimension de cette brisure de symétrie et lui donnent le nom de spéciation.)
   :exlabel:`ex_mdl-fokker-planck-probability-flow-mode-merging`

<!--en:710a6b8a-->
1. [code] **Bruit dépendant de l'état.** ● Pour une EDS $d\mathbf X=\mathbf f\,dt+\mathbf G(\mathbf X,t)\,d\mathbf W$ à bruit matriciel, notons $\mathbf a=\mathbf G\mathbf G^\top$. La correction d'Itô s'écrit alors $\tfrac12\sum_{ij}a_{ij}\,\partial_i\partial_j\phi$, et deux intégrations par parties, $\int p\,a_{ij}\,\partial_i\partial_j\phi=\int\phi\,\partial_i\partial_j(a_{ij}p)$, donnent $\partial_tp=-\nabla\cdot\mathbf j$ avec le courant

   $$
   j_i=f_i\,p-\tfrac12\sum_k\partial_k(a_{ik}\,p)
   $$

   et, après division par $p$, la vitesse du flot de probabilité

   $$
   \mathbf u=\mathbf f-\tfrac12\,\mathbf a\,\nabla\log p-\tfrac12\,\nabla\cdot\mathbf a,
   \qquad(\nabla\cdot\mathbf a)_i=\sum_k\partial_ka_{ik}.
   $$

   Une matrice constante ne fait que remplacer $g^2$ par $\mathbf a$ devant le score ; une matrice $\mathbf a$ dépendant de l'état ajoute le dernier terme. Considérez maintenant $dX = g(X)\,dW$ sans dérive, avec une fonction lisse strictement positive $g$, sur le cercle $[0, 1)$ muni de conditions aux limites périodiques.
    1. Spécialisez le courant matriciel et la vitesse générale ci-dessus à cette EDS. Montrez qu'une densité stationnaire possède un courant constant, que la périodicité force cette constante à s'annuler, puis déterminez $p_\infty$.
    1. En remplaçant simplement la constante $g^2$ de l':eqref:`eq_mdl-dyn-fokker-planck` par $g(x)^2$, on obtient l'EDP $\partial_t p = \tfrac12 g(x)^2\,\partial_{xx} p$. Quelle densité stationnaire cette EDP prédit-elle ?
    1. Simulez $50{,}000$ particules issues de la loi uniforme à l'aide du schéma d'Euler-Maruyama, pour $g(x) = 1 + \tfrac12 \sin(2\pi x)$ et $\Delta t = 10^{-3}$ jusqu'à $t = 2$, en repliant les positions modulo $1$. Comparez l'histogramme aux deux prédictions. Où les particules s'accumulent-elles, et pourquoi ?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise`

<!--en:1d1bfa73-->
1. [code] **Fokker-Planck sur une grille.** ● Subdivisez $[-6, 6]$ en $N$ cellules de largeur $\delta = 12/N$ et de centres $x_i$, et notons $p_i(t)$ l'approximation de la densité dans la cellule $i$. Une discrétisation conservative de l'équation d'OU affecte à chaque interface intérieure $x_{i+1/2}$ le courant

   $$j_{i+1/2} = f(x_{i+1/2})\,\frac{p_i + p_{i+1}}{2} - \frac{g^2}{2}\,\frac{p_{i+1} - p_i}{\delta},$$

   impose un courant nul sur les deux faces extérieures et fait évoluer $\dot{p}_i = -(j_{i+1/2} - j_{i-1/2})/\delta$. On obtient un système linéaire $\dot{\mathbf{p}} = \mathbf F\mathbf{p}$.
    1. Montrez que $\sum_i p_i\,\delta$ est conservée pour tout $\mathbf{p}$, analogue discret du théorème de la divergence :eqref:`eq_mdl-dyn-divergence-theorem`, et précisez quelle condition aux limites de la :numref:`sec_mdl-continuity-equation` imposent les courants extérieurs nuls.
    1. Construisez $\mathbf F$ pour $\theta = 1$, $g = \sqrt{2}$ et $\delta = 0.05$. En partant du mélange bimodal `p_t(x, 0.0)` évalué aux centres des cellules, intégrez jusqu'à $t = 0.5$ par Euler explicite au pas $\Delta t = 10^{-3}$ puis par Euler implicite au pas $\Delta t = 10^{-2}$ (un appel à `np.linalg.solve` par pas). Comparez les deux résultats à `p_t(x, 0.5)`.
    1. Augmentez le pas d'Euler explicite à partir de $10^{-3}$ et déterminez le plus grand pas qui demeure stable jusqu'à $t = 5$, durée suffisante pour laisser croître un mode instable amorcé par les erreurs d'arrondi. Reliez ce pas à la valeur propre la plus négative $-\nu$ de $\mathbf F$ via la borne $\Delta t < 2/\nu$ de la :numref:`sec_mdl-stiffness-implicit`. Comment cette limite évolue-t-elle lorsque $\delta$ est divisé par deux ? Comparez-la à la condition obtenue à l'exercice :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`b.
    1. Une grille comportant $100$ cellules par axe en dimension $d$ compte $100^d$ inconnues. Évaluez ce nombre pour $d = 2$ et pour $d = 784$, le nombre de pixels d'une image $28 \times 28$. Qu'est-ce que cela implique quant à la manière dont les modèles de diffusion utilisent l'équation de Fokker-Planck ?

   *Adapté de l'ouvrage publié par :citet:`Sarkka.Solin.2019`, exercice 5.3.*
   :exlabel:`ex_mdl-fokker-planck-probability-flow-grid`

<!--en:f4321fd8-->
1. **Champs de vitesse à divergence nulle.** ● Soit $\mathbf R$ une matrice constante antisymétrique de taille $d \times d$.
    1. Montrez que $\nabla \cdot (p\,\mathbf R\nabla \log p) = 0$ pour toute densité lisse strictement positive $p$. Déduisez-en que, pour tout $\beta \in \mathbb{R}$, l'EDO $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) + \beta \mathbf R \nabla \log p_t(\mathbf{x})$, où $\mathbf{u}_t$ est donné par l':eqref:`eq_mdl-dyn-pf-velocity`, possède les mêmes lois marginales que l'EDO de flot de probabilité.
    1. Considérez le processus d'OU bidimensionnel à l'état stationnaire, $p_t = \mathcal{N}(\mathbf{0}, \frac{g^2}{2\theta} \mathbf I)$ pour tout $t$, et $\mathbf R = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$. Montrez que la vitesse du flot de probabilité s'annule et décrivez les trajectoires de l'EDO modifiée.
    1. Incorporez maintenant la rotation dans l'EDS elle-même : $d\mathbf{X} = (-\theta \mathbf I + \beta \mathbf R)\mathbf{X}\,dt + g\,d\mathbf{W}$ dans $\mathbb{R}^2$. Utilisez l'équation de covariance de l'exercice :exref:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`b pour montrer que $\frac{g^2}{2\theta} \mathbf I$ est une covariance stationnaire pour tout $\beta$, de sorte que l'EDS admet la même densité stationnaire qu'en (b). Calculez son courant stationnaire, c'est-à-dire le courant :eqref:`eq_mdl-dyn-probability-current` associé à cette EDS. Pourquoi l'argument de l'exercice :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density`a, qui force un courant stationnaire à s'annuler, échoue-t-il en dimension deux ?
    1. Supposons que $\mathbf{f} = -\nabla U$, de sorte que $\mathbf{u}_t$ est un champ de gradient. Parmi tous les champs de vitesse $\mathbf{w}$ dont l'équation de continuité :eqref:`eq_mdl-dyn-continuity` admet $p_t$ pour solution, montrez que $\mathbf{u}_t$ minimise l'énergie cinétique $\mathbb{E}_{p_t}\|\mathbf{w}\|^2$. La formulation de Benamou-Brenier :cite:`Benamou.Brenier.2000` minimise en outre cette même énergie par rapport au chemin de densités $p_t$.
   :exlabel:`ex_mdl-fokker-planck-probability-flow-divergence-free`

<!--en:00cec83e-->
1. **Pas rétrograde gaussien exact.** ● Soit $p_t = \mathcal{N}(m_t, v_t)$ une loi marginale gaussienne du processus d'OU. Sur un pas $\tau$, la transition directe exacte s'écrit $X_{t+\tau} \mid X_t = x \sim \mathcal{N}(\alpha_\tau x, \sigma_\tau^2)$ avec $\alpha_\tau = e^{-\theta\tau}$ et $\sigma_\tau^2 = \frac{g^2}{2\theta}(1 - e^{-2\theta\tau})$, d'après le noyau :eqref:`eq_mdl-dyn-ou-marginal`.
    1. Par conditionnement gaussien, montrez que

       $$X_t \mid X_{t+\tau} = y \;\sim\; \mathcal{N}\!\left(\frac{\sigma_\tau^2\, m_t + \alpha_\tau v_t\, y}{v_{t+\tau}},\; \frac{\sigma_\tau^2\, v_t}{v_{t+\tau}}\right).$$

       Ici, $v_{t+\tau} = \alpha_\tau^2 v_t + \sigma_\tau^2$ désigne la variance marginale à l'instant $t + \tau$.
    1. Développez la moyenne et la variance au premier ordre en $\tau$ et retrouvez le pas inverse :eqref:`eq_mdl-dyn-reverse-step`, y compris le facteur complet $g^2$ devant le score.
   :exlabel:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`

<!--en:6e3a5872-->
1. [code] **Placement des pas.** ● La fonction `em_reverse_width` renvoie l'écart-type exact en sortie du schéma d'Euler-Maruyama inverse sur les données $\mathcal N(2, 0.25)$ pour toute grille temporelle. Le texte a comparé deux grilles de $1{,}500$ pas.
    1. Partez de la grille uniforme à $600$ pas et raffinez les pas d'un facteur dix uniquement sur $t \le c$, pour $c \in \{0.1, 0.25, 0.5, 1, 2\}$. Relevez le nombre total de pas et l'excès de largeur. Un raffinement d'un facteur dix divise par dix le biais issu de la zone raffinée : déduisez-en la part du biais à $600$ pas qui provient de $t \le c$. Combien de pas supplémentaires placés sur $t \le 0.1$ accomplissent le même travail que les $900$ pas uniformes supplémentaires du texte ? Le texte invoque deux raisons expliquant la prépondérance de ces derniers pas. Mesurez chacune d'elles sur la grille uniforme : pour l'unique pas quittant $t \in \{0.1, 0.5, 3\}$, calculez l'erreur sur $V$ qu'il commet lorsqu'il part de la variance exacte $v_t$, ainsi que le facteur par lequel les pas suivants multiplient cette erreur avant d'atteindre $t = 0$.
    1. Avec un budget fixé à $N = 1{,}500$ pas, testez les grilles $t_i = T\,(i/N)^\rho$ pour $\rho \in \{1, 1.5, 2, 3, 4, 6\}$. Quelle valeur de $\rho$ donne le plus faible excès ? Pourquoi une valeur trop grande de $\rho$ dégrade-t-elle à nouveau la précision ?
    1. Sur la grille quadratique $\rho = 2$, le biais reste-t-il du premier ordre en $1/N$ ? Vérifiez-le pour $N = 750$, $1{,}500$ et $3{,}000$. Qu'a changé la grille : l'ordre de convergence ou la constante ?
    1. Reprenez la question (b) pour des données plus étroites, $v_0 = 0.01$, où la pente de la dérive inverse en $t = 0$ vaut $1 - 2/0.01 = -199$, et comparez chaque excès à la largeur cible $0.1$. Comment l'exposant optimal $\rho$ se déplace-t-il ? Qu'est-ce que cela suggère pour des données dont la variance est faible dans certaines directions ? (La :numref:`sec_diffusion-samplers` concentre les pas des échantillonneurs d'images vers les faibles niveaux de bruit au moyen d'une grille en loi de puissance sur le niveau de bruit.)
   :exlabel:`ex_mdl-fokker-planck-probability-flow-step-placement`

<!--en:fffb6fde-->
1. [extended] **Décalage de la loi a priori : EDO face à l'EDS.** ●● Les échantillonneurs partent de la loi de référence $q_T = \mathcal{N}(0, 1)$ au lieu de la loi exacte $p_T$. Ce projet compare la manière dont l'EDS inverse et l'EDO de flot de probabilité inverse propagent ce décalage initial jusqu'à $t = 0$. Utilisez les poids asymétriques $w=(0.8, 0.2)$ de l'échantillonneur inverse de la :numref:`sec_mdl-time-reversal`, qui rendent $p_T$ visiblement différente de $q_T$ pour les petites valeurs de $T$ : passez `**uneven` à `p_t`, `score_t`, `mixture_cdf` et `sample_p0`, ainsi que `score=lambda x, t: score_t(x, t, **uneven)` à `pf_velocity`.
    1. Exécutez l'EDS inverse d'Anderson comme dans le texte et l'EDO de flot de probabilité à temps inversé par des pas de Heun, toutes deux initialisées selon $q_T$, pour $T \in \{0.25, 0.5, 1, 2, 3\}$ avec un pas $\Delta t = 0.005$. Relevez la proportion d'échantillons vérifiant $x < 0$, dont la cible vaut $0.8$. Le cas de l'EDS en $T = 3$ correspond à l'exécution du texte.
    1. Le théorème d'Anderson vaut pour l'ensemble du processus : issue de $X_T = y$, l'EDS inverse produit $X_0 \sim p(x_0 \mid x_T = y)$. Déduisez-en une prédiction de la masse du mode gauche pour l'EDS sous la forme de l'espérance, pour $y \sim q_T$, d'une responsabilité de $p_T$ (:eqref:`eq_mdl-dyn-mixture-score`). Pour l'EDO, utilisez le fait que son application de flot de $x_T$ vers $x_0$ est strictement croissante et envoie $p_T$ sur $p_0$ afin de prédire la masse du mode gauche à partir de la fonction de répartition de la loi normale centrée réduite et des fonctions de répartition de $p_T$ et $p_0$. Évaluez ces deux prédictions par quadrature numérique et comparez-les aux mesures empiriques.
    1. Notons $q_0$ la loi de sortie d'un échantillonneur. À l'aide de l'inégalité de traitement des données de la :numref:`sec_mdl-tv-pinsker`, démontrez que la sortie de l'EDO vérifie $D_{\textrm{KL}}(q_0 \| p_0) = D_{\textrm{KL}}(q_T \| p_T)$, tandis que celle de l'EDS vérifie $D_{\textrm{KL}}(q_0 \| p_0) \le D_{\textrm{KL}}(q_T \| p_T)$.
    1. Calculez $D_{\textrm{KL}}(q_T \| p_T)$ ainsi que $D_{\textrm{KL}}(q_0 \| p_0)$ pour l'EDS par quadrature numérique pour chaque valeur de $T$. La loi a posteriori $p(x_0 \mid x_T = y)$ est un mélange gaussien à deux composantes dont les paramètres découlent de l'exercice :exref:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`a, de sorte que $q_0$ s'obtient par une intégrale unidimensionnelle en $y$. De quel facteur l'EDS réduit-elle le décalage en $T = 1$ ?
    1. Reprenez la mesure de la question (a) en $T = 1$ pour les échantillonneurs de la famille :eqref:`eq_mdl-dyn-reverse-family` avec $\lambda \in \{0, 0.5, 1, 2\}$. Quel échantillonneur choisiriez-vous lorsque l'horizon direct $T$ doit rester court ? Qu'est-ce qui limite la valeur maximale de $\lambda$ à taille de pas fixée ?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`

<!--en:2c61b585-->
[Discussions](https://d2l.discourse.group/t/36839)

<!--en:1a871a8c-->
Équation de Fokker-Planck, EDS à temps inversé et flot de probabilité<br>**EDP de la densité marginale · fonction de score · diffusion vue comme transport · EDO de flot de probabilité · retournement du temps d'Anderson**

<!--en:f650b20c-->
::: {.slide title="100 000 trajectoires aléatoires tracent exactement le même histogramme"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:bbe0f240-->
Sous l'EDS d'Ornstein-Uhlenbeck $dX = -X\,dt + \sqrt{2}\,dW$, chaque trajectoire individuelle est imprévisible. Pourtant, lancer $100{,}000$ particules depuis $x_0 = 2$ produit exactement le même histogramme en cloche $\mathcal{N}(2e^{-t}, 1 - e^{-2t})$ à chaque exécution :

<!--en:6d088baf-->
**Des trajectoires aléatoires aux densités déterministes :** quelle équation aux dérivées partielles régit la densité marginale $p_t(\mathbf{x})$ d'un nuage gouverné par une EDS, et comment remonter cette évolution du bruit vers les données ?

<!--en:574bcf43-->
::: {.slide title="Analyse vectorielle : divergence, laplacien et intégration par parties"}

<!--en:b6b1294c-->
[Préliminaires mathématiques]{.kicker}

<!--en:b9624fe0-->
Transformer le lemme d'Itô sur les moyennes de particules en une EDP sur $p_t(\mathbf{x})$ repose sur trois opérateurs à plusieurs variables :

<!--en:66198edd-->
- **Divergence ($\nabla \cdot \mathbf{u} = \sum_{i=1}^d \partial_i u_i$) :** flux sortant net par unité de volume ($\nabla\cdot(x_1, x_2) = 2$ ; rotation pure $\nabla\cdot(-x_2, x_1) = 0$). Par le **théorème de la divergence**, $\int_\Omega \nabla\cdot\mathbf{u}\,d\mathbf{x} = \oint_{\partial\Omega} \mathbf{u}\cdot\mathbf{n}\,dS$.

<!--en:b59cbca8-->
- **Laplacien ($\Delta \psi = \nabla \cdot \nabla \psi = \sum_{i=1}^d \partial_i^2 \psi$) :** mesure l'écart entre $\psi(\mathbf{x})$ et sa moyenne sur une petite sphère locale ($\bar{\psi}_r(\mathbf{x}) - \psi(\mathbf{x}) \approx \frac{r^2}{2d}\Delta\psi(\mathbf{x})$).

<!--en:56eb066a-->
- **Intégration par parties :** pour des champs décroissant à l'infini, déplacer $\nabla\cdot$ change une fois le signe, tandis que déplacer $\Delta$ le change deux fois :
  $$\int \psi\,(\nabla\cdot\mathbf{u})\,d\mathbf{x} = -\int \nabla\psi \cdot \mathbf{u}\,d\mathbf{x}, \quad \int \psi\,\Delta p\,d\mathbf{x} = \int p\,\Delta\psi\,d\mathbf{x}$$

<!--en:cf59c634-->
::: {.slide title="Établir Fokker-Planck, I : évolution espérée d'une fonction test"}

<!--en:fbb3dd92-->
[Formulation faible]{.kicker}

<!--en:42d389d2-->
Une trajectoire irrégulière $\mathbf{X}_t$ d'EDS n'a pas de dérivée temporelle, mais l'espérance $\mathbb{E}[\phi(\mathbf{X}_t)]$ de toute fonction test lisse à support compact (« bosse ») $\phi: \mathbb{R}^d \to \mathbb{R}$ est dérivable en temps :

<!--en:c541b8d2-->
1. **Appliquer le lemme d'Itô multivarié :** le long de $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$, la correction $(dW)^2 = dt$ ajoute $\frac{1}{2}g(t)^2\Delta\phi$ :
   $$d\phi(\mathbf{X}_t) = \left(\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right)dt + g(t)\,\nabla\phi(\mathbf{X}_t) \cdot d\mathbf{W}_t$$

<!--en:e5d90590-->
2. **Prendre l'espérance sur toutes les trajectoires :** l'intégrale d'Itô étant centrée ($\mathbb{E}[\int g\nabla\phi \cdot d\mathbf{W}] = 0$), le terme stochastique s'annule entièrement :
   $$\frac{d}{dt}\mathbb{E}\!\left[\phi(\mathbf{X}_t)\right] = \mathbb{E}\!\left[\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right]$$

<!--en:0e60aa0e-->
::: {.slide title="Établir Fokker-Planck, II : intégration par parties"}

<!--en:4fd84fb0-->
[L'EDP de la densité]{.kicker}

<!--en:ab315503-->
Transférer les dérivées de la fonction bosse $\phi(\mathbf{x})$ vers $p_t(\mathbf{x})$ par intégration par parties fournit l'**EDP de Fokker-Planck** :

<!--en:6e5180dc-->
- **Deux opérateurs antagonistes :** l'**advection** du premier ordre $-\nabla\cdot(\mathbf{f}p_t)$ transporte la masse le long de la dérive $\mathbf{f}$, tandis que la **diffusion** du second ordre $\tfrac12 g^2\Delta p_t$ étale les pics vers les vallées.

<!--en:6d56de9e-->
::: {.slide title="Advection face à la diffusion et équation de la chaleur"}

<!--en:9a713599-->
[Interprétation physique]{.kicker}

<!--en:66024b42-->
Chaque opérateur au second membre de $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ remodèle le nuage de probabilité de manière complémentaire :

<!--en:118e9e58-->
- **Advection ($-\nabla\cdot(\mathbf{f}p_t)$) :** transport déterministe du premier ordre par la dérive. Elle accroît la densité partout où le champ vectoriel $\mathbf{f}$ fait entrer davantage de masse de probabilité dans une petite boîte qu'il n'en fait sortir.

<!--en:fa237b86-->
- **Diffusion ($\frac{1}{2}g(t)^2\Delta p_t$) :** lissage laplacien du second ordre, traduction de la correction d'Itô $(dW)^2 = dt$ à l'échelle de la densité. Elle abaisse les pics ($\Delta p_t < 0$) et comble les creux ($\Delta p_t > 0$).

<!--en:bee3c388-->
- **Équation de la chaleur ($\mathbf{f} = \mathbf{0}$) :** couper la dérive laisse $\partial_t p_t = \frac{1}{2}g(t)^2\Delta p_t$. Toute gaussienne isotrope $\mathcal{N}(\mathbf{m}, v_t\mathbf{I})$ la résout avec une variance croissant linéairement $v_t = v_0 + \int_0^t g(\tau)^2\,d\tau$ (en $x=0, t=1, g=1$, $\partial_t p$ et $\frac{1}{2}\partial_{xx}p$ valent tous deux $-\frac{1}{2\sqrt{2\pi}} \approx -0.1995$).

<!--en:74e1d709-->
::: {.slide title="EDO des moments gaussiens pour Ornstein-Uhlenbeck"}

<!--en:22211144-->
[Fermeture exacte des moments]{.kicker}

<!--en:e4dbf22a-->
Injecter une forme gaussienne $p(x, t) = \mathcal{N}(x; m(t), v(t))$ dans l'EDP de Fokker-Planck 1D d'OU $\partial_t p = \theta\partial_x(xp) + \tfrac12 g^2\partial_{xx}p$ ramène l'EDP à deux EDO scalaires :

<!--en:07c60fda-->
- **Équilibre stationnaire ($\dot{m} = \dot{v} = 0$) :** en $m_\infty = 0$ et $v_\infty = \frac{g^2}{2\theta}$, la compression vers l'origine due à la dérive compense partout la diffusion laplacienne vers l'extérieur.

<!--en:bbeed52a-->
::: {.slide title="Linéarité de Fokker-Planck et lois marginales de mélanges"}

<!--en:2ce89724-->
[Banc d'essai bimodal]{.kicker}

<!--en:354e9947-->
Comme l'EDP de Fokker-Planck est linéaire en $p_t$, tout mélange convexe de solutions gaussiennes $p_0(x) = \sum_k w_k \mathcal{N}(x; \mu_k, v_{0,k})$ évolue en appliquant indépendamment les EDO des moments à chaque composante :

<!--en:2aae11fc-->
Doubler la grille spatiale de $4{,}001$ à $8{,}001$ points divise le résidu en différences centrées de l'EDP par $4.0\times$ à chaque instant $t$, confirmant la convergence d'ordre deux vers zéro.

<!--en:7eb37a64-->
::: {.slide title="La fonction de score : remonter la pente de la log-densité"}

<!--en:80f5b137-->
[Le champ de score]{.kicker}

<!--en:fb066839-->
Le **score** d'une densité de probabilité $p_t(\mathbf{x})$ est le gradient de sa log-densité par rapport à l'état $\mathbf{x}$ :

<!--en:33ece05f-->
- **Le score gaussien est un ressort linéaire :** pour $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf{I})$,
  $$\nabla_{\mathbf{x}}\log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}$$
  rappelant les particules vers la moyenne $\boldsymbol{\mu}$ avec une raideur $1/v$.

<!--en:7a48d211-->
- **Points critiques et queues :** $\mathbf{s}_t(\mathbf{x}) = \mathbf{0}$ aux modes, minima locaux et points selles de $p_t$, tandis que $\|\mathbf{s}_t(\mathbf{x})\|$ est maximal dans les vallées de faible densité et les queues lointaines où $\log p_t$ varie fortement.

<!--en:1a6a452e-->
::: {.slide title="Score analytique d'un mélange de gaussiennes"}

<!--en:8449628a-->
[Ressorts pondérés par les responsabilités]{.kicker}

<!--en:93d47b2a-->
Pour un mélange $p(x) = \sum_k w_k N_k(x)$ de composantes gaussiennes $N_k(x) = \mathcal{N}(x; \mu_k, v_k)$, dériver $\log p(x)$ exprime le score comme une moyenne pondérée a posteriori des ressorts des différentes composantes :

<!--en:30f4e3e3-->
- **Formule symétrique à deux modes ($w_1 = w_2 = \frac{1}{2}$, $\mu_k = \pm\mu$, $v_k = v_0$) :** les responsabilités se simplifient en une sigmoïde logistique, ce qui donne un score en tangente hyperbolique :
  $$s_0(x) = \frac{\mu\tanh(\mu x / v_0) - x}{v_0} = 8\tanh(8x) - 4x \qquad (\mu = 2, v_0 = 0.25)$$

<!--en:ab63569d-->
- **Critère de bimodalité :** à l'origine $x = 0$, la pente vaut $s_0'(0) = \frac{\mu^2 - v_0}{v_0^2} = 60 > 0$ (un minimum de densité séparant deux modes situés près de $\approx \pm 2$ dès que $\mu^2 > v_0$ ; les modes fusionnent en un seul lorsque $\mu_t^2 \le v_t$).

<!--en:9bb70960-->
::: {.slide title="Vérifier le score du mélange et la géométrie de sa vallée"}

<!--en:1b718c47-->
[Vérification numérique]{.kicker}

<!--en:fa3b70a1-->
Comparer le score général `score_t(x, 0)` fondé sur les responsabilités softmax avec la formule analytique en `tanh` confirme l'accord à la précision machine et met en évidence la forte force de rappel à travers la vallée centrale :

<!--en:5a12088d-->
::: {.slide title="Conservation de la probabilité et équation de continuité"}

<!--en:2697c2dd-->
[Transport déterministe]{.kicker}

<!--en:c8b69982-->
Lorsque des particules suivent de manière déterministe un champ de vitesse d'EDO $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$, la masse de probabilité est conservée. Le flux traversant une surface par unité d'aire et de temps est le **courant de probabilité** $\mathbf{j}(\mathbf{x}, t) = q_t(\mathbf{x})\mathbf{u}(\mathbf{x}, t)$ :

<!--en:a1d92721-->
- **Bilan intégral de masse :** d'après le théorème de la divergence, le taux de variation de la probabilité contenue dans tout domaine $\Omega$ vaut l'opposé du flux sortant net au bord :
  $$\frac{d}{dt}\int_\Omega q_t\,d\mathbf{x} = -\oint_{\partial\Omega} \mathbf{j}\cdot\mathbf{n}\,dS = -\int_\Omega \nabla\cdot(q_t\mathbf{u})\,d\mathbf{x}$$

<!--en:cb5f3398-->
- **Équation de continuité :** la conservation locale en tout point impose :
  $$\partial_t q_t + \nabla \cdot (q_t\,\mathbf{u}) = 0$$

<!--en:f70beae0-->
- **Log-densité le long des caractéristiques :** développer $\nabla\cdot(q_t\mathbf{u}) = \mathbf{u}\cdot\nabla q_t + q_t\nabla\cdot\mathbf{u}$ redonne la formule de trace de Liouville $\frac{d}{dt}\log q_t(\mathbf{x}(t)) = -\nabla\cdot\mathbf{u}(\mathbf{x}(t), t)$.

<!--en:0b4439a1-->
::: {.slide title="L'identité clé : réécrire la diffusion comme un transport"}

<!--en:299904ec-->
[Relier les EDS et les EDO]{.kicker}

<!--en:d0798315-->
L'identité $\nabla p_t = p_t\nabla\log p_t$ transforme le laplacien du second ordre $\tfrac12 g^2\Delta p_t$ en la divergence d'un transport du premier ordre :

<!--en:5fbb5b45-->
- **Vitesse du flot de probabilité $\mathbf{u}_t$ :** à l'échelle des densités marginales, les chocs browniens aléatoires agissent exactement comme une vitesse déterministe $-\tfrac12 g^2\nabla\log p_t$ poussant la probabilité vers les densités plus faibles.

<!--en:90d206d8-->
::: {.slide title="Exemple résolu : résoudre l'équation de la chaleur comme un flot"}

<!--en:a8607d2b-->
[Flot de probabilité sortant]{.kicker}

<!--en:07448e14-->
Considérons un mouvement brownien pur ($\mathbf{f} = \mathbf{0}, g = 1$) issu de $p_0 = \mathcal{N}(0, v_0)$, de sorte que $p_t = \mathcal{N}(0, v_t)$ avec $v_t = v_0 + t$ et un score $\nabla\log p_t(x) = -x/v_t$ :

<!--en:2665687d-->
- **Vitesse du flot sortant :**
  $$u_t(x) = -\frac{1}{2}g^2\nabla\log p_t(x) = \frac{x}{2v_t} = \frac{x}{2(v_0 + t)}$$

<!--en:00c4231c-->
- **Trajectoires exactes de l'EDO :** la séparation des variables dans $\dot{x} = \frac{x}{2(v_0 + t)}$ fournit des rayons lisses qui ne se croisent jamais :
  $$x(t) = x(0)\sqrt{\frac{v_0 + t}{v_0}}$$

<!--en:74eac005-->
- **Même histogramme, trajectoires différentes :** pour $v_0 = 1$ en $t = 3$, l'EDO dilate chaque particule de façon déterministe d'un facteur $\sqrt{4} = 2\times$, retrouvant la loi marginale $\mathcal{N}(0, 4)$ des trajectoires browniennes irrégulières.

<!--en:6bdf1eea-->
::: {.slide title="Simuler le flot de chaleur : chocs browniens face à l'EDO de Heun"}

<!--en:1b718c47-2-->
[Vérification numérique]{.kicker}

<!--en:4fcb6a25-->
À partir de $20{,}000$ tirages $z \sim \mathcal{N}(0, 1)$, ajouter un accroissement brownien $\mathcal{N}(0, 3)$ et intégrer $\dot{x} = \frac{x}{2(1+t)}$ par la méthode de Heun produisent tous deux un nuage $\mathcal{N}(0, 2^2)$ en $T = 3$ :

<!--en:4ba932b1-->
::: {.slide title="L'EDO de flot de probabilité : jumeau déterministe d'une EDS"}

<!--en:44f0b790-->
[EDO de flot de probabilité]{.kicker}

<!--en:f9862ba6-->
Pour toute EDS $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$, définir une EDO de vitesse $\mathbf{u}_t$ fournit un processus déterministe qui partage exactement la même densité marginale $p_t(\mathbf{x})$ à tout instant $t \in [0, T]$ :

<!--en:0a70aa1a-->
- **Pourquoi les marginales coïncident :** comme $\mathbf{u}_t$ vérifie $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$, la densité $q_t$ de l'EDO et la densité $p_t$ de l'EDS obéissent à la même équation de continuité depuis $q_0 = p_0$, si bien que $\log q_t$ et $\log p_t$ évoluent au même taux $-\nabla\cdot\mathbf{u}_t$ le long de toute caractéristique.

<!--en:0cd4e6b1-->
- **Évaluation exacte de la vraisemblance :** intégrer la formule de trace de Liouville de $0$ à $T$ transforme tout modèle de diffusion fondé sur le score en un flot normalisant continu :
  $$\log p_0(\mathbf{x}(0)) = \log p_T(\mathbf{x}(T)) + \int_0^T \nabla \cdot \mathbf{u}_t(\mathbf{x}(t))\,dt$$

<!--en:8bfbe9b3-->
::: {.slide title="Comparer les marginales de l'EDS et de l'EDO de flot de probabilité sur le mélange"}

<!--en:e8c39627-->
[Évolution bimodale]{.kicker}

<!--en:119bdd86-->
Évolution de $20{,}000$ particules issues du mélange bimodal $p_0 = \frac{1}{2}\mathcal{N}(-2, 0.25) + \frac{1}{2}\mathcal{N}(2, 0.25)$ par Euler-Maruyama sur l'EDS d'OU face à la méthode de Heun sur l'EDO de flot de probabilité :

<!--en:acb3b65f-->
::: {.slide title="Comparer les marginales de l'EDS et de l'EDO de flot de probabilité sur le mélange (suite)"}

<!--en:e8c39627-2-->
[Évolution bimodale]{.kicker}

<!--en:9bac3446-->
Pourquoi `KS(ODE)` garde-t-elle exactement la même valeur à tout instant $t$ ? En 1D, l'application de flot $\Phi_t$ de l'EDO est strictement croissante et envoie la vraie fonction de répartition $F_0$ sur $F_t$ : elle transporte ainsi les quantiles empiriques de l'échantillon initial sans ajouter le moindre bruit de rééchantillonnage stochastique.

<!--en:9efce19b-->
::: {.slide title="Retournement du temps : parcourir à rebours les marginales directes"}

<!--en:d10dc090-->
[Inversion générative]{.kicker}

<!--en:438bd955-->
L'EDS directe lisse les données $p_0$ vers le bruit $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$ (fusionnant les deux modes en $t^* \approx 0.78$). Comment parcourir le processus de droite à gauche ($t: T \to 0$) pour générer des données à partir du bruit ?

<!--en:61e7dca1-->
- **Pourquoi remonter le flot de la chaleur est possible ici :** résoudre à rebours l'équation de la chaleur brute $\partial_t p = \frac{1}{2}g^2\Delta p$ depuis un profil inconnu est un problème mal posé. Ici, en revanche, les marginales directes $p_t$ sont **déjà fixées**, et leur score $\nabla\log p_t$ fournit exactement la force de rappel ascendante qui annule le lissage.

<!--en:611653a0-->
::: {.slide title="Formule de Bayes infinitésimale sur un pas rétrograde"}

<!--en:307dbea5-->
[Établir la dérive inverse]{.kicker}

<!--en:c3c4c136-->
D'après la formule de Bayes, $p(\mathbf{x}_t = \mathbf{x} \mid \mathbf{x}_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\,p_t(\mathbf{x})$. En développant $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y})\cdot\nabla\log p_t(\mathbf{y})$ et en mettant sous forme canonique l'exposant gaussien, la moyenne rétrograde se décale de $+g^2\tau\nabla\log p_t(\mathbf{y})$, ce qui conduit à l'**EDS à temps inversé d'Anderson** ($t : T \to 0$) :

<!--en:3b6c243a-->
::: {.slide title="EDS à temps inversé d'Anderson et facteur deux"}

<!--en:342b2927-->
[Diffusion à temps inversé]{.kicker}

<!--en:b7318c67-->
Le passage à la limite continue $\tau \to 0$ fournit l'**EDS à temps inversé d'Anderson**, intégrée à rebours de $t = T$ jusqu'à $t = 0$ :

<!--en:375ab9e9-->
- **Horloge inversée croissante ($\bar{t} = T - t \in [0, T]$) :** avancer selon $\bar{t}$ ($d\bar{t} = -dt > 0$) inverse le signe de la dérive déterministe tout en conservant l'amplitude de bruit $g$ :
  $$d\mathbf{Y}_{\bar{t}} = \Big[-\mathbf{f}(\mathbf{Y}_{\bar{t}}, T - \bar{t}) + g(T - \bar{t})^2\,\nabla\log p_{T-\bar{t}}(\mathbf{Y}_{\bar{t}})\Big]\,d\bar{t} + g(T - \bar{t})\,d\mathbf{W}_{\bar{t}}$$

<!--en:4f8a437d-->
- **Vérification élémentaire sur l'OU stationnaire ($p_t \equiv \mathcal{N}(0, 1)$, $f = -x$, $g = \sqrt{2}$, $s_t = -x$) :**
  - **EDO de flot de probabilité :** $u_t(x) = f - \frac{1}{2}g^2 s_t = -x - 1(-x) = 0$ (les particules restent immobiles).
  - **EDS inverse en $\bar{t}$ :** la dérive vaut $-f + g^2 s_t = +x + 2(-x) = -x$ avec un bruit $\sqrt{2}$ (l'OU stationnaire est son propre retourné temporel). Avec seulement $\frac{1}{2}g^2$, la dérive inverse serait $0$ et le nuage s'étalerait indéfiniment comme un mouvement brownien pur.

<!--en:20c708bf-->
::: {.slide title="La famille λ d'échantillonneurs inverses partageant les mêmes marginales"}

<!--en:d97b7a5b-->
[Unifier les échantillonneurs EDO et EDS]{.kicker}

<!--en:751d3f38-->
Pourquoi l'EDS inverse comporte-t-elle **deux fois** la correction de score ($g^2\nabla\log p_t$) de l'EDO de flot de probabilité ($\frac{1}{2}g^2\nabla\log p_t$) ? Toutes deux appartiennent à une famille à un paramètre de processus inverses d'amplitude de bruit $\lambda g$ ($\lambda \ge 0$) :

<!--en:ef5e0dcb-->
- **Dérive de la famille inverse ($t: T \to 0$) :**
  $$\mathbf{b}_\lambda(\mathbf{x}, t) = \mathbf{f}(\mathbf{x}, t) - \frac{1 + \lambda^2}{2}g(t)^2\,\nabla\log p_t(\mathbf{x})$$

<!--en:486ec2b8-->
- **Pourquoi deux moitiés sont nécessaires :** dans l'horloge inversée $\bar{t} = T - t$, un premier terme $+\frac{1}{2}g^2\nabla\log p_t$ annule le lissage direct de Fokker-Planck ($\lambda = 0$, l'**EDO de flot de probabilité**). L'injection d'un bruit inverse $\lambda g\,d\mathbf{W}_{\bar{t}}$ introduit un nouveau lissage laplacien $+\frac{\lambda^2}{2}g^2\Delta p_t$, qui exige un rappel supplémentaire $+\frac{\lambda^2}{2}g^2\nabla\log p_t$ vers les fortes densités pour être compensé ($\lambda = 1$, l'**EDS inverse d'Anderson**).

<!--en:ad0689b9-->
::: {.slide title="Générer des modes asymétriques à partir d'un bruit symétrique"}

<!--en:4b09b2eb-->
[Échantillonnage à temps inversé]{.kicker}

<!--en:3d27183e-->
Lancement de $20{,}000$ particules depuis un bruit a priori symétrique $\mathcal{N}(0, 1)$ en $T = 3$ et intégration de l'EDS inverse d'Anderson jusqu'à $t = 0$ sur le mélange **asymétrique** $p_0 = 0.8\,\mathcal{N}(-2, 0.25) + 0.2\,\mathcal{N}(2, 0.25)$ :

<!--en:537810b7-->
::: {.slide title="Générer des modes asymétriques à partir d'un bruit symétrique (suite)"}

<!--en:4b09b2eb-2-->
[Échantillonnage à temps inversé]{.kicker}

<!--en:300ee2e5-->
- **Quand le score répartit-il les poids 80 % / 20 % des modes ?**
  - **Pas en $t = 0$ :** dans chaque mode, $r_k(x) \in \{0, 1\}$, si bien que $s_0(x) \approx -(x \pm 2)/0.25$ est aveugle aux poids du mélange $(0.8, 0.2)$.
  - **Pas en $t = 3$ :** les deux composantes se recouvrent près de $\mathcal{N}(0, 1)$, de sorte que leurs ressorts coïncident presque.
  - **À bruit intermédiaire ($t \approx 1$) :** la frontière d'égale responsabilité $x_t^* = \frac{v_t}{2m_t}\ln\frac{0.8}{0.2}$ balaye $+0.85$, aiguillant les particules situées dans $x \in (0, 0.85)$ vers le mode gauche plus lourd à mesure que les deux pics se séparent.

<!--en:a76fd3fa-->
::: {.slide title="Biais de discrétisation et placement des pas près de t = 0"}

<!--en:183c9730-->
[Où les pas du solveur comptent le plus]{.kicker}

<!--en:e061e2ab-->
Suivre la récurrence exacte de la variance d'Euler-Maruyama inverse sur un mode gaussien unique $\mathcal{N}(2, 0.25)$ ($\text{true width} = 0.5$) isole le biais de discrétisation sans bruit de Monte-Carlo :

<!--en:c6a19b9b-->
- **97 % du biais provient de $t \le 0.5$ :** raffiner les pas d'un facteur $10\times$ uniquement sur le dernier sixième de la remontée ($t \in [0, 0.5]$) réduit l'excès de largeur de $0.0047$ à $0.0006$.

<!--en:c6ac5a24-->
- **Deux causes cumulées :** (1) la pente de la dérive inverse $\kappa_t = \theta - g^2/v_t$ est maximale en $t = 0$ ($1 - 2/0.25 = -7$ contre $-1$ près de $t = T$), et (2) les erreurs précoces aux grands $t$ sont contractées à chaque pas suivant par le facteur $(1 + \kappa_t\Delta t)^2 < 1$, tandis que les erreurs commises près de $t = 0$ atteignent la sortie sans atténuation.

<!--en:18ffc04c-->
::: {.slide title="Vérification des acquis : Fokker-Planck, scores et retournement du temps"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:46ed138e-->
Questions de synthèse sur l'évolution des densités et les processus à temps inversé :

<!--en:281303fa-->
1. **Score d'une gaussienne étroite :** pour $p(x) = \mathcal{N}(x; 3, 0.1^2)$, que vaut le score $s(x) = \nabla_x \log p(x)$ en $x = 3.2$, et dans quel sens pointe-t-il ?

<!--en:15889d86-->
2. **Bruit inverse personnalisé ($\lambda = \sqrt{3}$) :** si un échantillonneur à temps inversé pour $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ injecte un bruit d'amplitude $\sqrt{3}\,g$, quelle dérive $\mathbf{b}(\mathbf{x}, t)$ doit-il employer pour préserver exactement les marginales $p_t$ ?

<!--en:80c65ec3-->
3. **Décalage de la loi a priori en $t = T$ :** pourquoi l'EDS inverse d'Anderson ($\lambda = 1$) retrouve-t-elle plus fidèlement les poids $0.8 / 0.2$ des modes à partir de $\mathcal{N}(0, 1)$ en $T = 3$ que l'EDO déterministe de flot de probabilité ($\lambda = 0$) ?

<!--en:557b98b6-->
**Réponses :**

<!--en:75eb8786-->
1. $s(x) = -\frac{x - 3}{0.01} = -100(x - 3)$, d'où $s(3.2) = -20$, qui pointe fortement vers la gauche (en rappel vers le mode $\mu = 3$).

<!--en:d7c5fb5b-->
2. En appliquant $\mathbf{b}_\lambda = \mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$ avec $\lambda^2 = 3$, il vient $\mathbf{b}_{\sqrt{3}} = \mathbf{f} - 2g^2\nabla\log p_t$.

<!--en:867a3d20-->
3. Pour un horizon fini $T = 3$, $p_T$ conserve une moyenne $-1.2e^{-3} \approx -0.06 \ne 0$. Comme l'EDO de flot de probabilité est une bijection déterministe, elle préserve exactement les quantiles de la loi initiale décalée $\mathcal{N}(0, 1)$ jusqu'à $t = 0$, tandis que l'injection de bruit de l'EDS inverse brasse les trajectoires et dissipe ce décalage initial.

<!--en:96152d03-->
::: {.slide title="Résumé : Fokker-Planck, flot de probabilité et retournement du temps"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:50c29906-->
| Équation / Objet | Forme mathématique | Rôle en modélisation générative |

<!--en:95222129-->
| **EDP de Fokker-Planck** | $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ | Évolution déterministe de la densité marginale $p_t(\mathbf{x})$ d'une EDS |

<!--en:f6c3a5c8-->
| **Fonction de score** | $\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_t(\mathbf{x}) = \frac{\nabla p_t(\mathbf{x})}{p_t(\mathbf{x})}$ | Remonte la pente de la log-densité ; seule inconnue requise pour l'inversion |

<!--en:4f46bbc5-->
| **Diffusion comme transport** | $\frac{1}{2}g^2\Delta p_t = \nabla\cdot\big(p_t \cdot \frac{1}{2}g^2\nabla\log p_t\big)$ | Convertit le lissage laplacien en une vitesse de continuité $-\frac{1}{2}g^2\mathbf{s}_t$ |

<!--en:2ab80947-->
| **EDO de flot de probabilité** | $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\nabla\log p_t(\mathbf{x})$ | Jumeau déterministe partageant toutes les marginales $p_t$ de l'EDS ; fournit la vraisemblance exacte |

<!--en:4fc36745-->
| **EDS inverse d'Anderson** | $d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\nabla\log p_t(\mathbf{X})\big]\,dt + g(t)\,d\bar{\mathbf{W}}$ | Génère les données $p_0$ à partir du bruit $p_T$ ; le facteur complet $g^2$ compense les bruits direct et inverse |

<!--en:79a6903a-->
| **Famille $\lambda$ d'échantillonneurs** | Dérive $\mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$, bruit $\lambda g$ | Interpole entre l'EDO déterministe ($\lambda=0$) et l'EDS inverse ($\lambda=1$) |
