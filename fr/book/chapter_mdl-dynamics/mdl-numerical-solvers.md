<!--en:546b4f5c-->
# Solveurs numériques

<!--en:e43f4612-->
Quiconque a déjà entraîné un réseau a vu une exécution exploser parce que le taux d'apprentissage était trop grand. Il est tentant d'en accuser la surface de perte, avec ses vallées abruptes et ses plateaux. Pourtant, le même phénomène se produit sur la perte la plus simple qui soit. La descente de gradient sur la cuvette $\mathcal L(x)=25x^2$ effectue le pas $x\leftarrow x-\eta\cdot 50x$, et pour tout taux d'apprentissage supérieur à $\eta=0.04$, les itérés croissent sans borne, bien que la cuvette possède un unique minimum et ne présente aucune difficulté. Si la perte n'est pas en cause, d'où vient le problème ?

<!--en:91530045-->
La réponse provient d'un domaine plus ancien. La descente de gradient résout pas à pas l'équation différentielle $\dot x=-50x$, qui prescrit de descendre la pente à une vitesse proportionnelle à son inclinaison. C'est l'équation de décroissance résolue dans la :numref:`sec_mdl-odes-solvers`, cinquante fois plus rapide, et sa solution exacte $x(t)=e^{-50t}x_0$ décroît vers zéro depuis tout point de départ. Euler a proposé en 1768 de résoudre une telle équation en suivant la flèche pendant une courte durée $h$, puis en la relisant, et le taux d'apprentissage joue le rôle de $h$. Un pas multiplie $x$ par $1-50h$. Avec $h=0.01$, le facteur vaut $0.5$, et la solution calculée décroît comme la solution exacte. Avec $h=0.05$, il vaut $-1.5$, là où le facteur exact est $e^{-2.5}=0.08$, si bien que la solution calculée change de signe et croît. L'équation est stable ; les pas ne le sont pas. Dans la section précédente, les valeurs propres d'une équation livraient son mouvement exact. Ici, ces mêmes valeurs propres décident jusqu'à quelle taille un pas peut suivre ce mouvement.

<!--en:fa89fc08-->
L'apprentissage profond rencontre cet écart entre une équation et ses pas partout où il progresse par pas discrets : dans la descente de gradient (:numref:`sec_gd`), dans les couches d'un réseau résiduel (:numref:`sec_resnet`) et dans les échantillonneurs des modèles de diffusion et de flow matching (:numref:`sec_diffusion-samplers`). Un échantillonneur évalue un réseau une ou deux fois à chaque pas, de sorte que le nombre de pas fixe le coût d'une image.

<!--en:38fc6e00-->
Trois questions déterminent ce que vaut une résolution pas à pas. À quelle distance s'écarte-t-elle de la solution exacte ? Comment peut-elle s'en écarter moins à travail égal ? Et quelle longueur un pas peut-il atteindre avant que les erreurs ne s'amplifient au lieu de s'éteindre ? Il se trouve qu'un seul objet répond aux trois : le facteur par lequel un pas multiplie la solution, qui valait $1-50h$ pour Euler sur la cuvette. À la fin de la section, nous reviendrons à la descente de gradient et demanderons ce qu'un meilleur solveur apporterait à l'entraînement.

<!--en:645cb1c5-->
## Méthode d'Euler explicite

<!--en:5d44593e-->
Une trajectoire est son point de départ augmenté de la vitesse accumulée en chemin. Sur un pas court, la proposition d'Euler est la plus rudimentaire possible : faire comme si la vitesse conservait la valeur qu'elle a au début du pas. Voyons d'abord ce que cela produit sur une équation dont nous connaissons la réponse.

<!--en:0f030a11-->
Prenons $\dot x=x$ de $x_0=1$ jusqu'à $T=1$, où la réponse exacte est $e=2.718$. Découpons l'intervalle en $n$ pas de longueur $h=1/n$, et avançons à chaque pas avec la vitesse mesurée à son début : $x\leftarrow x+hx=(1+1/n)x$. Au bout de $n$ pas, $x_n=(1+1/n)^n$. C'est un dollar placé à 100 % d'intérêt annuel composé $n$ fois par an :

<!--en:de84b685-->
| erreur | 0,718 | 0,468 | 0,277 | 0,153 | 0,080 | 0,041 | 0,0037 |

<!--en:ef86f06a-->
Les rapports d'erreurs consécutives valent $1.53,1.69,1.82,1.90,1.95$ : doubler le nombre de pas se rapproche de plus en plus d'une division de l'erreur par deux. Même une capitalisation quotidienne reste à plus d'un tiers de centime en dessous de $e$ dollars.

<!--en:e1d340b7-->
Nous avons déjà rencontré cette limite lente. La capitalisation $(\mathbf I+t\mathbf A/n)^n$ de la :numref:`sec_mdl-odes-solvers` était la méthode d'Euler avant d'en porter le nom : $n$ pas de longueur $t/n$ le long d'un champ linéaire. Le développement qui y a été établi, $(1+\lambda t/n)^n\approx e^{\lambda t}\bigl(1-\tfrac{(\lambda t)^2}{2n}\bigr)$, donne l'erreur sur le dollar pour $\lambda t=1$. Elle vaut environ $e/(2n)=1.36\,h$. Une erreur proportionnelle à $h$ est ce que nous appellerons l'ordre un.

<!--en:82b26256-->
Pour un champ général $\mathbf f(\mathbf x,t)$, avec une taille du pas $h$ et une grille $t_n = nh$, où $n$ compte désormais le nombre de pas effectués jusque-là, la méthode d'**Euler explicite** s'écrit

<!--en:6aeaa37c-->
La méthode suit la flèche au point courant pendant une durée $h$, puis relit le champ. De manière équivalente, c'est le développement de Taylor de la solution exacte tronqué après le terme linéaire, et l'erreur commise sur un pas correspond au premier terme négligé. Si $\|\ddot{\mathbf{x}}(t)\| \le M$ le long de la solution, alors

<!--en:bc4a5936-->
Le reste $\mathbf r_n$ est l'**erreur locale** : ce qu'un seul pas perd lorsqu'il part de la solution exacte. Ce que nous voulons connaître est l'**erreur globale**, la distance à la solution exacte au terme de tous les pas jusqu'à un horizon fixé $T$. Une erreur locale d'ordre $h^2$ ne procure pas une erreur globale d'ordre $h^2$. Atteindre $T$ demande $T/h$ pas, leurs erreurs locales s'accumulent et chaque pas peut amplifier l'erreur déjà commise. Une puissance de $h$ est perdue. La démonstration est courte, et sa structure importe plus que sa constante.

<!--en:81759ae2-->
**Proposition (Euler converge à l'ordre 1).** *Soit $\mathbf{f}$ une application $L$-lipschitzienne en $\mathbf{x}$, c'est-à-dire $\|\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)\|\le L\|\mathbf x-\mathbf y\|$ pour tous $\mathbf x$, $\mathbf y$ et $t$, et supposons que la solution de $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ issue de $\mathbf x(0)=\mathbf x_0$ vérifie $\|\ddot{\mathbf{x}}(t)\| \le M$ sur $[0, T]$. Alors les itérés d'Euler de l':eqref:`eq_mdl-ode-euler-update` issus du même point de départ vérifient*

<!--en:b42bdd0e-->
**Démonstration.** Posons $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$ et retranchons l'identité de Taylor ci-dessus de la mise à jour de l':eqref:`eq_mdl-ode-euler-update` :

<!--en:d1761ff8-->
Chaque pas multiplie l'erreur existante par au plus $1 + hL$ et lui ajoute au plus $Mh^2/2$. En déroulant la récurrence à partir de $\varepsilon_0 = 0$, on somme une série géométrique :

<!--en:9a66f6c6-->
en utilisant $(1 + hL)^n \le e^{nhL} \le e^{LT}$. $\blacksquare$

<!--en:9273439c-->
Pour $\dot x=x$ sur $[0,1]$, nous avons $M=\max|\ddot x|=e$ et $L=1$, de sorte que la borne vaut $\tfrac e2(e-1)h=2.3\,h$, contre une erreur réelle de $1.36\,h$ : le bon ordre, avec une constante pessimiste. La structure de cette borne se retrouve pour tout solveur. Une erreur locale d'ordre $h^{p+1}$ par pas devient une erreur globale d'ordre $h^p$ après $T/h$ pas, gonflée par le facteur $e^{LT}$ qui mesure avec quelle intensité la dynamique amplifie les erreurs anciennes. Une méthode dont l'erreur globale est d'ordre $h^p$ est dite d'**ordre** $p$ ; la méthode d'Euler est d'ordre $1$.

<!--en:019c23f2-->
Le facteur $e^{LT}$ est la partie grossière de l'estimation. La constante $L$ retient l'inclinaison maximale du champ et non le sens dans lequel il penche, si bien que la borne ne distingue pas un champ qui écarte les trajectoires d'un champ qui les rapproche. Pour l'équation de la cuvette $\dot x=-50x$ sur $[0,1]$, ce facteur vaut $e^{50}\approx5\times10^{21}$, inutilisable à quelque pas que puisse prendre un ordinateur, alors même que de petits pas suivent fidèlement la décroissance. Un champ contractant réclame une analyse propre, à laquelle nous viendrons après avoir élevé l'ordre.

<!--en:60d9f9de-->
## Méthodes de Runge-Kutta

<!--en:276d4a4e-->
Euler s'engage sur la pente mesurée au début du pas pendant que la trajectoire s'en écarte. Les méthodes de Runge-Kutta mesurent la pente en plusieurs points à l'intérieur du pas et combinent ces mesures. La :numref:`fig_mdl-dyn-solver-geometry` illustre un pas de taille $h=1$ sur $\dot x=x$ à partir de $x=1$.

<!--en:7a3f026f-->
![Un pas de taille $h=1$ sur $\dot x=x$ à partir de $x=1$. (a) Euler suit la pente initiale et aboutit à $2$. (b) La méthode du point milieu n'effectue un demi-pas que pour y mesurer la pente, $1.5$, et aboutit à $2.5$. (c) RK4 mesure quatre pentes, $1$, $1.5$, $1.75$ et $2.75$, en prend la moyenne pondérée par $\tfrac16(1,2,2,1)$ et aboutit à $2.708$ ; la valeur exacte est $e=2.718$.](../img/mdl-dyn-solver-geometry.svg)

<!--en:30fba58b-->
### Point milieu, Heun et RK4

<!--en:3fb3d4fc-->
L'amélioration la plus simple, la **méthode du point milieu**, effectue un demi-pas d'Euler à seule fin d'y mesurer la pente, puis accomplit le vrai pas avec cette pente. En notant $\mathbf f(\mathbf x)$ un champ indépendant du temps, elle s'écrit $\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \tfrac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$. Une ligne de développement de Taylor en dimension un montre pourquoi cela aide :

<!--en:9ac2361f-->
Le développement exact est $x(t+h) = x + h\dot{x} + \tfrac{h^2}{2}\ddot{x} + O(h^3)$ avec $\ddot{x} = \tfrac{d}{dt} f(x(t)) = f' f$, de sorte que le terme en $h^2$ est désormais exact au lieu d'être absent. L'erreur locale est en $O(h^3)$ et l'ordre global vaut $2$, pour deux évaluations du champ par pas.

<!--en:e7c79286-->
La méthode du point milieu consacre sa première évaluation à un demi-pas. La **méthode de Heun** effectue au contraire un pas d'essai complet d'Euler, puis fait la moyenne des pentes aux deux extrémités du pas :

<!--en:da5f42f5-->
Si la méthode du point milieu correspond à la règle du point milieu pour une intégrale, celle-ci correspond à la règle des trapèzes. La même ligne de Taylor lui confère le même ordre $2$, pour le même coût de deux évaluations. Des deux, c'est la méthode de Heun qu'il faut retenir, car de nombreux échantillonneurs de diffusion l'utilisent (:numref:`sec_diffusion-samplers`).

<!--en:7943ba0a-->
Quatre mesures de pente donnent la méthode polyvalente de référence du calcul scientifique, **Runge-Kutta classique (RK4)**, qui remonte à Kutta en 1901 :

<!--en:e6175620-->
La mise à jour prend la moyenne de quatre mesures de pente en comptant deux fois les deux mesures prises au point milieu. Ce sont les poids de la formule de Simpson, $\int_a^b g \approx \tfrac{b-a}{6}\bigl(g(a) + 4g(\tfrac{a+b}{2}) + g(b)\bigr)$, qui intègre exactement les polynômes de degré trois, la part du point milieu étant répartie entre deux évaluations.

<!--en:811dac54-->
### La fonction de stabilité

<!--en:0f1418a3-->
Pourquoi l'ordre $4$ ? Sur un champ linéaire, un seul calcul suffit à répondre. Considérons l'équation scalaire $\dot y=\lambda y$, avec $\lambda$ réel ou complexe. On l'appelle l'*équation test*, et elle représente d'un coup tous les champs linéaires : chaque mode de $\dot{\mathbf x}=\mathbf A\mathbf x$ lui obéit, avec $\lambda$ valeur propre de $\mathbf A$ (:numref:`sec_mdl-odes-solvers`). Sa solution exacte acquiert le facteur $e^{h\lambda}$ sur une durée $h$. Chaque méthode multiplie $y$ à chaque pas par une fonction fixe de $z=h\lambda$, que nous pouvons comparer à $e^z$.

<!--en:c529b63f-->
**Proposition (fonctions de stabilité).** *Sur l'équation test, en posant $z=h\lambda$, un pas de chaque méthode multiplie $y$ par sa **fonction de stabilité** $R(z)$ :*

<!--en:e2bd3ed2-->
**Démonstration.** Pour RK4, les quatre mesures valent $k_1=\lambda y$, $k_2=\lambda y(1+\tfrac z2)$, $k_3=\lambda y(1+\tfrac z2+\tfrac{z^2}4)$ et $k_4=\lambda y(1+z+\tfrac{z^2}2+\tfrac{z^3}4)$, chacune obtenue par substitution de la précédente. La mise à jour vaut $y+\tfrac z6\left(6+3z+z^2+\tfrac{z^3}4\right)y$, soit le polynôme annoncé multiplié par $y$. Pour Euler, on obtient $y+zy$. Pour la méthode du point milieu, $y+h\lambda(y+\tfrac z2y)$, et pour Heun, $y+\tfrac z2(y+(1+z)y)$ ; toutes deux donnent $(1+z+\tfrac{z^2}2)y$. $\blacksquare$

<!--en:606372e4-->
Chaque fonction $R$ est le polynôme de Taylor du facteur exact $e^z$, tronqué à l'ordre de la méthode. Pour RK4, $e^z-R_{\textrm{RK4}}(z)=z^5/120+O(z^6)$, de sorte que sur cette équation un pas commet une erreur en $O(h^5)$ et $T/h$ pas une erreur en $O(h^4)$. Pour des champs non linéaires quatre fois continûment différentiables et lipschitziens en $\mathbf x$, une identification de Taylor plus longue donne les mêmes ordres : le point milieu et Heun sont d'ordre $2$, RK4 d'ordre $4$ :cite:`Hairer.Norsett.Wanner.1993`. Nous ne le démontrons pas ; le développement de quatre évaluations imbriquées remplit des pages sans grand enseignement. La fonction de stabilité est l'objet à retenir de cette section. La fidélité avec laquelle elle suit $e^z$ près de $z=0$ mesure la précision d'une méthode, et la taille qu'elle prend loin de zéro décidera quels pas sont stables.

<!--en:f6b8e29a-->
### Ordre à coût égal

<!--en:4b9f8926-->
Il reste à mesurer ces ordres et à comparer les méthodes à nombre égal d'évaluations du champ. En code, les deux extrémités de la famille tiennent chacune en quelques lignes pour un champ `f` indépendant du temps.

<!--en:565e2302-->
En échelle log-log, $\textrm{error} \approx C h^p$ est une droite de pente $p$, de sorte que les pentes mesurées doivent valoir $1$ et $4$. Nous le vérifions sur la spirale $\dot{\mathbf x}=\mathbf A\mathbf x$ de la :numref:`fig_mdl-dyn-ode-field`, dont les valeurs propres sont $-0.5\pm\mathrm i$. Un point y perd sa norme au taux $\tfrac12$ tout en tournant à vitesse unité, si bien qu'en partant de $\mathbf x_0=(2,0)$, l'état exact en $T=2$ est $e^{-1}(2\cos 2,\,2\sin 2)=(-0.306,\,0.669)$, de norme $0.736$ (:numref:`sec_mdl-odes-solvers`).

<!--en:2a614077-->
Sur un champ linéaire, nous pouvons prédire les constantes aussi bien que les pentes. Sur la spirale, un pas de l'un ou l'autre solveur est une rotation combinée à un changement d'échelle, tout comme le mouvement exact. Un solveur dont le facteur s'écarte d'une certaine fraction sur chaque mode s'écarte donc de la même fraction de la norme $0.736$ du point final exact. Pour Euler, cette fraction est celle trouvée pour les intérêts composés, $|\lambda T|^2/(2n)$. Ici $|\lambda T|^2=5$, de sorte qu'Euler doit se tromper d'une fraction $2.5/n$ de la norme, soit $1.84/n$.

<!--en:ada0ab01-->
Pour RK4, cette fraction découle de la fonction de stabilité. Un pas se trompe d'une fraction $|z|^5/120$, avec $|z|=|\lambda T|/n=\sqrt5/n$, et les erreurs de $n$ pas s'additionnent. La somme représente $5^{5/2}/(120\,n^4)$ de la norme, soit $0.343/n^4$. La cellule divise le pas par deux six fois de suite, de $8$ pas à $512$.

<!--en:182a4789-->
Les pentes ajustées valent $1.04$ et $4.02$, légèrement au-dessus de $1$ et $4$ parce que l'ajustement inclut des pas aussi grossiers que $h=0.25$, où les termes suivants des développements pèsent encore. À $512$ pas, les erreurs valent $3.6\times10^{-3}$ et $5.0\times10^{-12}$, exactement ce que prédisent $1.84/n$ et $0.343/n^4$. Les pentes masquent toutefois le coût. RK4 lit le champ quatre fois par pas : une comparaison équitable lui accorde donc quatre fois moins de pas. Avec les mêmes $512$ évaluations du champ, soit $128$ pas, RK4 atteint $1.3\times10^{-9}$, six ordres de grandeur en dessous d'Euler. Pour égaler cette précision, la loi $1.84/n$ d'Euler exige plus d'un milliard de pas. En général, une méthode d'ordre $p$ requiert un nombre de pas proportionnel à $\varepsilon^{-1/p}$ pour atteindre une erreur $\varepsilon$.

<!--en:55edef41-->
Les solveurs utilisés en pratique choisissent aussi la taille du pas chemin faisant. Une *paire emboîtée* telle que Dormand-Prince calcule des solutions d'ordres $4$ et $5$ à partir des mêmes évaluations et prend leur différence comme estimation de l'erreur locale :cite:`Dormand.Prince.1980`. Le solveur raccourcit alors le pas là où l'estimation est grande et l'allonge là où elle est petite. L'exercice :exref:`ex_mdl-odes-solvers-adaptive-steps` construit le plus simple de ces contrôleurs.

<!--en:6207ca76-->
Toutes ces méthodes repartent de zéro à chaque pas et jettent les pentes mesurées au pas précédent. Une méthode *à pas multiples* les conserve. La plus simple, la **méthode d'Adams-Bashforth** à deux pas, ne lit le champ qu'une fois par pas et extrapole à partir des deux dernières lectures :

<!--en:8f796d9e-->
La parenthèse s'écrit $\mathbf f(\mathbf x_n)+\tfrac12[\mathbf f(\mathbf x_n)-\mathbf f(\mathbf x_{n-1})]$, c'est-à-dire la droite passant par les deux lectures prolongée d'un demi-pas supplémentaire. C'est une estimation de la pente au milieu du pas à venir : on retrouve donc la méthode du point milieu où la pente médiane est tirée de la mémoire plutôt que d'une seconde évaluation, soit l'ordre $2$ au coût d'Euler. Deux avantages sont perdus en contrepartie. Le premier pas n'a pas de prédécesseur et doit être effectué par une méthode à un pas, et les poids $\tfrac32$ et $-\tfrac12$ ne valent que pour des pas égaux et doivent être recalculés dès que la taille du pas varie. Lorsqu'une évaluation équivaut à une passe dans un grand réseau, l'économie l'emporte largement sur ces deux contraintes, et les échantillonneurs à pas multiples de la :numref:`sec_diffusion-samplers` reposent sur ce pas.

<!--en:eaa695e8-->
## Raideur et méthodes implicites

<!--en:eb60392d-->
L'ordre mesure la précision d'un pas lorsqu'il est petit. La stabilité pose une tout autre question : les erreurs accumulées au fil de nombreux pas s'éteignent-elles ou s'amplifient-elles ? Pour Euler et RK4, la réponse plafonne la taille du pas, aussi modeste que soit la précision souhaitée.

<!--en:ad8c863b-->
Le plus petit système qui manifeste ce problème comporte deux modes découplés, $\dot{\mathbf x}=\mathrm{diag}(-50,-1)\,\mathbf x$ issu de $(1,1)$ et suivi jusqu'à $T=1$. À cet instant, le mode rapide a décru jusqu'à $e^{-50}\approx10^{-22}$ tandis que le mode lent vaut $e^{-1}=0.368$. Après $t\approx0.1$, seul subsiste le mode lent, que des pas de $h=0.1$ suivraient sans peine. Pourtant, la coordonnée rapide obéit à l'équation d'ouverture $\dot x=-50x$, qu'Euler multiplie par $1-50h$ à chaque pas tant que dure l'intégration. Un système est **raide** lorsque certaines valeurs propres de la jacobienne ont une partie réelle négative de grande amplitude par rapport à la vitesse de variation de la solution d'intérêt : un mode éteint depuis longtemps fixe encore la taille du pas.

<!--en:10b3cea0-->
Quels pas sont autorisés ? La fonction de stabilité donne la réponse. Sur l'équation test $\dot y=\lambda y$, dont la solution décroît si et seulement si $\operatorname{Re}\lambda<0$, une méthode transforme $y_0$ en $R(z)^ny_0$ après $n$ pas. Le mode calculé décroît donc si et seulement si $|R(z)|<1$. Pour Euler explicite, cela s'écrit $|1+z|<1$, et pour un réel $\lambda<0$, cela équivaut à $-2<h\lambda<0$, soit

<!--en:05b129df-->
Pour la cuvette, $2/|\lambda|=2/50=0.04$ est précisément le taux d'apprentissage au-delà duquel les itérés de l'exemple d'ouverture divergeaient.

<!--en:e55b4c44-->
En dessous de ce seuil, nous obtenons aussi ce qui manquait à la borne d'erreur de la méthode d'Euler : une analyse adaptée à un champ contractant. Un pas multiplie désormais l'erreur déjà commise par $|1+h\lambda|<1$, là où la démonstration générale ne pouvait majorer ce facteur que par $1+hL$. Pour $h\le1/|\lambda|$, la somme géométrique de cette démonstration reste inférieure à $1/(h|\lambda|)$, et la borne devient $Mh/(2|\lambda|)$ : l'ancienne borne débarrassée de son exponentielle. Pour l'équation de la cuvette issue de $x_0=1$, où $M=2500$, cela donne $25\,h$, à moins d'un facteur trois de l'erreur réelle.

<!--en:19b1ec62-->
### Méthode d'Euler implicite

<!--en:31d5282a-->
Raccourcir le pas est une première issue. L'autre paraît curieuse au premier abord : effectuer le pas d'Euler avec la pente prise à la *fin* du pas,

<!--en:06eda6da-->
C'est la méthode d'**Euler implicite**. L'inconnue $\mathbf x_{n+1}$ figure des deux côtés de l'égalité, une contrainte que nous laissons de côté le temps de voir ce que la méthode accomplit.

<!--en:1b9fb10a-->
**Proposition (Euler implicite est stable pour tout pas).** *Sur l'équation test avec $\operatorname{Re}\lambda<0$, Euler implicite a pour fonction de stabilité $R(z)=1/(1-z)$, et $|R(z)|<1$ pour tout pas $h>0$.*

<!--en:a485a3d3-->
**Démonstration.** Un pas s'écrit $y_{n+1}=y_n+h\lambda y_{n+1}$, d'où $y_{n+1}=y_n/(1-z)$, et $|1-z|\ge\operatorname{Re}(1-z)=1-\operatorname{Re}z>1$ dès que $\operatorname{Re}z<0$. $\blacksquare$

<!--en:37d55f17-->
La raison se comprend sans algèbre. Euler explicite extrapole avec la pente au point où il se trouve, et sur un mode abrupt cette pente, maintenue sur un grand pas, l'entraîne loin au-delà de zéro. Euler implicite cherche le point dont la propre pente ramène là où nous sommes. Un point presque éteint n'a presque plus de pente, si bien qu'aucun pas, aussi long soit-il, ne peut dépasser la cible.

<!--en:6a77b7b3-->
Venons-en à la contrainte : le champ est évalué en un point encore inconnu, de sorte que chaque pas demande de résoudre une équation, à savoir un système linéaire lorsque le champ est linéaire et quelques itérations de Newton sinon (exercice :exref:`ex_mdl-odes-solvers-stiff-newton`). De telles méthodes sont dites *implicites* ; Euler explicite et RK4, qui calculent le nouvel état par une formule directe, sont *explicites*. Un pas implicite vaut le coût de sa résolution lorsque c'est la stabilité, et non la précision, qui imposerait le pas d'une méthode explicite.

<!--en:dfc130dd-->
Exécutons maintenant les deux méthodes sur le système à deux modes pour cinq tailles de pas, Euler implicite effectuant une résolution linéaire par pas. Vous pouvez prédire la première ligne : pour $h=0.1$, Euler explicite multiplie dix fois la coordonnée rapide par $1-5=-4$.

<!--en:1efc0272-->
Pour $h=0.1$, les deux méthodes approchent le mode lent à environ $5\%$ de la valeur exacte ($0.349$ et $0.386$ contre $0.368$), une précision suffisante pour bien des usages. Euler explicite renvoie néanmoins $4^{10}\approx10^6$ sur la composante rapide, dont la vraie valeur est $10^{-22}$. Pour $h=0.05$, son facteur est le $-1.5$ de l'ouverture, appliqué vingt fois. Pour $h=0.04$, le facteur vaut $-1$, et la composante rapide change de signe à chaque pas sans jamais décroître. (Le zéro de la ligne $h=0.02$ est exact : on y a $1-50h=0$, et un seul pas élimine le mode rapide.) Euler explicite exige $h<0.04$, un pas auquel son mode lent est déjà exact à environ $2\%$ près. Nous demandions $5\%$, et la stabilité nous a contraints à calculer à $2\%$.

<!--en:ae40c71a-->
Euler implicite demeure stable quelle que soit la taille du pas. Son erreur sur le mode lent reste l'erreur en $O(h)$ d'une méthode du premier ordre : la stabilité n'apporte pas la précision.

<!--en:fded8e25-->
### Régions de stabilité

<!--en:c5efb513-->
Euler explicite a une limite de pas et Euler implicite n'en a aucune. Où se situent les autres méthodes ? Un tracé dans le plan complexe de $z$ les montre toutes d'un coup. La **région de stabilité** d'une méthode est l'ensemble $\{z:|R(z)|<1\}$ où sa mise à jour décroît. Une méthode est **A-stable** si sa région contient tout le demi-plan gauche ouvert $\operatorname{Re}z<0$ : elle fait décroître tout mode décroissant, quel que soit le pas :cite:`Dahlquist.1963`. Euler implicite est A-stable, puisque sa région couvre tout l'extérieur du disque unité fermé centré en $+1$.

<!--en:a0efdaf4-->
La :numref:`fig_mdl-dyn-stability-regions` repère nos exemples. Le pas d'ouverture $h=0.05$ sur $\dot x=-50x$ correspond au point $z=-2.5$, hors du disque d'Euler, tandis que $h=0.01$ correspond à $z=-0.5$, à l'intérieur. La spirale, avec $\lambda=-0.5\pm\mathrm i$, donne $|1+z|^2=(1-h/2)^2+h^2$, quantité strictement inférieure à $1$ si et seulement si $h<0.8$ ; en $h=0.8$, ses deux points $-0.4\pm0.8\,\mathrm i$ se trouvent sur le cercle. Une rotation pure place $z$ sur l'axe imaginaire, qui ne touche le disque d'Euler qu'à l'origine, de sorte qu'Euler explicite amplifie toute oscillation non amortie quelle que soit la taille du pas (exercices :exref:`ex_mdl-odes-solvers-rotating-modes` et :exref:`ex_mdl-odes-solvers-symplectic-euler`). Le pas exact $e^{z}$ de la :numref:`subsec_mdl-ode-driven-linear` est de module strictement inférieur à un sur tout le demi-plan gauche, comportement qu'imite Euler implicite et non Euler explicite.

<!--en:88e11a72-->
![Régions de stabilité dans le plan complexe de $z = h\lambda$ pour l'équation test $\dot{y} = \lambda y$ ; un mode décroissant réside dans le demi-plan gauche. Euler explicite ne décroît qu'à l'intérieur du disque $\lvert 1 + z \rvert < 1$, dont la trace réelle est $-2 < h\lambda < 0$ ; RK4 l'élargit en une région lobée atteignant $\approx -2.79$ sur l'axe réel ; Euler implicite est stable partout hors du disque centré en $+1$, en particulier sur tout le demi-plan gauche, ce qui définit l'A-stabilité. Les points repérés correspondent au pas d'ouverture $h=0.05$, au pas $h=0.01$ et à la spirale pour $h=0.8$, au bord du disque d'Euler.](../img/mdl-dyn-stability-regions.svg)

<!--en:16211bed-->
Aucune méthode de Runge-Kutta explicite n'est A-stable, quel que soit son nombre d'étages. Sa fonction $R$ est un polynôme (exercice :exref:`ex_mdl-odes-solvers-rotating-modes`), et tout polynôme non constant croît sans borne lorsque $z$ s'éloigne sur le demi-axe réel négatif. Monter en ordre ne guérit donc pas la raideur. La région de RK4 s'arrête sur l'axe réel en $z=-2.79$, racine négative de $R_{\textrm{RK4}}(z)=1$. Sur l'équation de la cuvette, elle autorise $h<2.79/50=0.056$ là où Euler autorise $0.04$, tout en lisant le champ quatre fois par pas. C'est pourquoi les méthodes implicites sont réservées aux champs raides, tandis que les méthodes explicites restent le choix par défaut partout ailleurs. Le champ raide que les lecteurs de cet ouvrage rencontrent le plus souvent est le gradient d'une perte dont la courbure est forte dans certaines directions et faible dans d'autres.

<!--en:cfd6ef4d-->
## La descente de gradient vue comme solveur

<!--en:b47892d7-->
L'ouverture ne traitait qu'une coordonnée. En dimension supérieure, le même facteur apparaît une fois par valeur propre de la hessienne. Descendre continûment une perte $\mathcal L$, toujours dans la direction opposée au gradient, définit le **flot de gradient**

<!--en:9553715e-->
un champ qui s'annule aux points critiques de $\mathcal L$ et le long des trajectoires duquel la perte ne fait que diminuer : $\tfrac{d}{dt}\mathcal L(\mathbf{x}(t)) = \nabla \mathcal L^\top \dot{\mathbf{x}} = -\|\nabla \mathcal L\|^2 \le 0$. La descente de gradient de taux d'apprentissage $\eta$, $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla \mathcal L(\mathbf{x}_k)$, est la méthode d'Euler explicite de l':eqref:`eq_mdl-ode-euler-update` appliquée à ce flot avec $h = \eta$.

<!--en:851035c2-->
La :numref:`sec_mdl-gradient-based-optimization` établit le plafond du taux d'apprentissage $\eta<2/\lambda_{\max}(\mathbf H)$ sur une forme quadratique de hessienne $\mathbf H$ et étudie la vitesse de convergence en dessous de ce seuil. Nous ne reprenons pas l'étude de la vitesse. En revanche, nous établissons une nouvelle fois ce plafond, en trois flèches, car c'est le chemin emprunté qu'apporte le point de vue des solveurs. Notons $\boldsymbol\delta=\mathbf x-\mathbf x^\star$ l'écart par rapport à un minimum $\mathbf x^\star$ de hessienne $\mathbf H$. Au voisinage du minimum, le flot se linéarise, et chaque valeur propre $\lambda_i$ de $\mathbf H$ devient un mode décroissant de taux $-\lambda_i$, copie conforme de l'équation test :

<!--en:f96333d6-->
Le plafond du taux d'apprentissage n'est donc autre que le bord du disque de stabilité d'Euler, atteint par le mode le plus abrupt en $z=-\eta\lambda_{\max}=-2$. La première flèche fige la hessienne, de sorte que ce plafond est un énoncé sur une forme quadratique. Sur un réseau de neurones, la hessienne évolue au cours de l'entraînement, et une exécution lancée au-dessus du plafond n'explose souvent pas : sa plus grande valeur propre redescend vers $2/\eta$, et la perte continue de diminuer à long terme, quoique pas nécessairement à chaque pas (:numref:`subsec_mdl-edge-of-stability`).

<!--en:71f04f56-->
Si cette lecture est juste, le plafond vient de la méthode d'Euler, et un autre solveur doit avoir un autre plafond. Vérifions cette prédiction sur la vallée sur laquelle la :numref:`sec_mdl-gradient-based-optimization` balaie le taux d'apprentissage, $\mathcal L(\mathbf x)=\tfrac12\mathbf x^\top\mathbf H\mathbf x$ avec $\mathbf H=\mathrm{diag}(10,1)$ (cette section-là place la coordonnée plate en premier). Son flot de gradient $\dot{\mathbf x}=-\mathbf H\mathbf x$ possède un mode abrupt de taux $-10$ et un mode plat de taux $-1$. Depuis $(1,1)$, nous effectuons $100$ pas de taille $\eta$ avec trois solveurs. Euler explicite coïncide avec la descente de gradient, dont le plafond vaut $2/10=0.2$. RK4 lit quatre fois le gradient par pas, et comme sa région de stabilité atteint $-2.79$ sur l'axe réel (:numref:`fig_mdl-dyn-stability-regions`), son plafond doit valoir $0.279$. Euler implicite, $\mathbf x_{k+1}=(\mathbf I+\eta\mathbf H)^{-1}\mathbf x_k$, ne doit en avoir aucun. Pour chaque exécution, la cellule affiche les facteurs par lesquels un pas multiplie les deux modes, $R(-10\eta)$ et $R(-\eta)$, ainsi que la norme de l'itéré après les $100$ pas. Ces facteurs sont mesurés en appliquant un pas à la matrice identité.

<!--en:fc2b09ff-->
Chaque solveur possède son propre plafond, là où s'arrête sa région de stabilité. Euler explicite converge en $\eta=0.19$, avec un facteur abrupt de $-0.9$, et diverge en $\eta=0.21$, avec $-1.1$. RK4 converge encore en $\eta=0.27$ et diverge en $0.29$. Euler implicite converge en $\eta=0.25$, au-dessus du plafond de la descente de gradient, ainsi qu'en $\eta=25$, bien au-dessus des deux autres, où ses facteurs valent $0.004$ et $0.038$ et où cent pas ne laissent plus rien de mesurable de l'itéré. L'ouverture demandait où se situe le problème s'il ne vient pas de la perte. La réponse est que ce plafond est un quotient. La perte fournit son dénominateur, $\lambda_{\max}$, et le solveur fournit son numérateur, égal à $2$ pour Euler explicite et à $2.79$ pour RK4. Euler implicite n'a aucun plafond.

<!--en:ff23c38a-->
Faut-il alors entraîner nos réseaux avec RK4 ? Non. Son plafond est $1.4$ fois plus élevé et son pas consomme quatre gradients, de sorte que chaque gradient fait progresser le flot d'au plus $0.07$, contre $0.2$ pour la descente de gradient. Les gradients supplémentaires servent à serrer de plus près la trajectoire du flot de gradient, or un optimiseur n'a que faire du chemin suivi : seul lui importe le point où ce chemin aboutit. Quitter la trajectoire n'est d'ailleurs pas seulement une erreur. Au second ordre en $\eta$, les itérés de la descente de gradient suivent le flot d'une perte modifiée qui pénalise les grands gradients, si bien que l'erreur commise par Euler en tant que solveur agit comme un régularisateur (exercice :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization`).

<!--en:07317821-->
Les deux méthodes échouent aussi différemment. Le facteur abrupt d'Euler quitte l'intervalle stable par $-1$, et l'itéré bondit d'un versant à l'autre de la vallée pour retomber plus haut à chaque fois. Le facteur de RK4 est strictement positif sur tout l'axe réel et sort par $+1$ : en $\eta=0.29$, il vaut $1.187$, et l'itéré s'éloigne du minimum d'un seul côté sans jamais changer de signe. Le zigzag appartient lui aussi à la méthode d'Euler. Le momentum, remède habituel à ces oscillations, résout une autre équation : la boule lourde de Polyak discrétise $m\ddot{\mathbf x}+c\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$, le mouvement d'une bille dotée d'une masse et soumise à un frottement :cite:`Polyak.1964` (exercice :exref:`ex_mdl-odes-solvers-heavy-ball-ode`).

<!--en:59ac732b-->
Euler implicite ne fait que s'améliorer à mesure que le pas grandit, puisque ses facteurs $1/(1+\eta\lambda_i)$ diminuent. Le revers est la résolution implicite. Son pas $\mathbf x_{k+1}=\mathbf x_k-\eta\nabla\mathcal L(\mathbf x_{k+1})$ exprime que le gradient de $\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$ s'annule en $\mathbf x_{k+1}$, ce qui, pour une perte convexe, en fait le pas proximal $\mathrm{prox}_{\eta\mathcal L}(\mathbf x_k)$ de la :numref:`subsec_mdl-proximal-operators`, appliqué à la perte elle-même. Sur notre forme quadratique, cela se résume à un système linéaire. Sur un réseau, c'est un problème d'optimisation à part entière à chaque pas, et pour un grand $\eta$ c'est précisément le problème initial que nous cherchions à résoudre.

<!--en:326727c5-->
La vallée n'est autre que le système raide de la :numref:`sec_mdl-stiffness-implicit` sous une forme adoucie, avec des taux $10$ et $1$ au lieu de $50$ et $1$, et $\eta$ à la place de $h$. Pour tout $\eta<0.2$, le facteur plat $1-\eta$ de la descente de gradient reste supérieur à $0.8$ (le tableau affiche $0.81$ en $\eta=0.19$), de sorte que la direction plate perd moins d'un cinquième de sa longueur par pas, quelle que soit la rapidité de la direction abrupte. En général, elle perd moins de la fraction $2\lambda_{\min}/\lambda_{\max}$, soit un cinq-centième pour un nombre de conditionnement de $1000$. La stabilité fixe $\eta$ via $\lambda_{\max}$, puis $\lambda_{\min}$ fixe la vitesse : le nombre de conditionnement de la hessienne est la raideur du flot de gradient. Sur une forme quadratique, un taux d'apprentissage qui diverge est une instabilité de solveur.

<!--en:6a75e3de-->
Nous connaissions les valeurs propres de chaque champ de cette section avant même d'effectuer le premier pas, parce que nous avions écrit le champ nous-mêmes. Un champ donné par un réseau ne fournit aucune liste de ce genre. La :numref:`sec_mdl-neural-odes-cnf` prend un champ appris comme modèle à part entière, où les couches jouent le rôle de pas d'Euler, et étudie comment un tel modèle s'entraîne et comment il transforme une densité de probabilité.

<!--en:30ac03ff-->
## Résumé

<!--en:3d6884e8-->
Un solveur numérique remplace une trajectoire par des pas discrets, et deux propriétés permettent de le juger. Son ordre $p$ indique à quelle vitesse l'erreur décroît avec le pas : une erreur locale en $O(h^{p+1})$ s'accumule en une erreur globale en $O(h^p)$, avec $p=1$ pour Euler et $p=4$ pour RK4. Sa région de stabilité indique quels pas n'explosent pas : Euler explicite exige $|1+h\lambda|<1$, Euler implicite est stable sur tout le demi-plan gauche au prix de la résolution d'une équation à chaque pas, et un système est raide lorsqu'un mode rapide éteint depuis longtemps continue d'imposer la taille du pas. Sur un champ linéaire, ces deux propriétés se lisent directement sur la fonction de stabilité $R(h\lambda)$, facteur par lequel un pas multiplie un mode. La descente de gradient n'étant autre qu'Euler explicite sur $\dot{\mathbf x}=-\nabla\mathcal L$, son plafond $\eta<2/\lambda_{\max}(\mathbf H)$ coïncide avec le bord de la région d'Euler, et le mauvais conditionnement équivaut à la raideur.

<!--en:2294243a-->
## Exercices

<!--en:34455f45-->
1. [code] **Taille de pas adaptative.** ● Une paire emboîtée estime l'erreur locale à partir de deux méthodes d'ordres différents. La paire la plus simple utilise les étages $\mathbf{k}_1 = \mathbf{f}(\mathbf{x})$ et $\mathbf{k}_2 = \mathbf{f}(\mathbf{x} + h\mathbf{k}_1)$ de la méthode de Heun : la valeur d'Euler $\mathbf{x} + h\mathbf{k}_1$ et celle de Heun $\mathbf{x} + \tfrac{h}{2}(\mathbf{k}_1 + \mathbf{k}_2)$ diffèrent de $\Delta = \tfrac{h}{2}\|\mathbf{k}_2 - \mathbf{k}_1\|$. Un contrôleur accepte le pas, en conservant la valeur de Heun, lorsque $\Delta \le \texttt{tol}$, et poursuit dans tous les cas avec la taille du pas

   $$
   h \leftarrow h \min\!\Big(2,\ \max\!\big(0.2,\ 0.9\sqrt{\texttt{tol}/\Delta}\,\big)\Big).
   $$

    1. Quel ordre de l'erreur locale l'exposant $1/2$ suppose-t-il ?
    1. Implémentez ce contrôleur en partant de $h = 0.1$ et en raccourcissant le dernier pas pour qu'il s'arrête exactement en $T$. Intégrez le champ en spirale `f` depuis `x0` jusqu'à $T = 2$ pour $\texttt{tol} = 10^{-2}, 10^{-3}, \ldots, 10^{-6}$. Comptez les évaluations du champ, y compris celles des pas rejetés, et comparez l'erreur au point final exact `x_true`. Comment le nombre d'évaluations évolue-t-il en fonction de $\texttt{tol}$ ?
    1. Intégrez le champ de `A_stiff` de $(1, 1)$ jusqu'à $T = 10$ avec $\texttt{tol} = 10^{-3}$ et tracez les tailles de pas acceptées en fonction du temps. À quelle valeur se stabilisent-elles une fois le mode rapide éteint ? Expliquez cette valeur à l'aide de la fonction de stabilité de Heun $1 + z + z^2/2$ donnée dans l':eqref:`eq_mdl-ode-stability-function`.
   :exlabel:`ex_mdl-odes-solvers-adaptive-steps`

<!--en:2313d4b8-->
1. **Modes tournants.** ● L'exemple raide possède des valeurs propres réelles. Une valeur propre complexe $\lambda$ intervient par l'intermédiaire de $z = h\lambda$, coordonnée de la :numref:`fig_mdl-dyn-stability-regions`, et sa partie imaginaire peut décider de la stabilité d'un pas.
    1. Pour le champ en spirale de la :numref:`fig_mdl-dyn-ode-field`, de valeurs propres $-0.5 \pm \mathrm i$, le texte a établi qu'Euler explicite décroît pour $h < 0.8$. Déterminez le plus grand pas stable analogue pour la méthode de Heun à partir de sa fonction de stabilité dans l':eqref:`eq_mdl-ode-stability-function` (la condition est une équation du troisième degré en $h$ ; résolvez-la numériquement), ainsi que pour RK4. La méthode de Heun lit le champ deux fois par pas et RK4 quatre fois. Laquelle des trois méthodes couvre le plus de temps par évaluation du champ sans croître ?
    1. Pour le champ de rotation $\dot{\mathbf{x}} = \left(\begin{smallmatrix}0&-b\\b&0\end{smallmatrix}\right)\mathbf{x}$, montrez qu'Euler explicite multiplie $\|\mathbf{x}\|$ par $\sqrt{1 + h^2 b^2}$ à chaque pas et qu'Euler implicite la divise par ce même facteur. Par quel facteur chacune des deux méthodes modifie-t-elle $\|\mathbf{x}\|$ sur un tour complet, soit $2\pi/(hb)$ pas, lorsque $hb = 0.1$ ?
    1. La fonction de stabilité de RK4 est la dernière formule de l':eqref:`eq_mdl-ode-stability-function`, et le carré de son module sur l'axe imaginaire gouverne la rotation. Montrez que $|R(\mathrm iy)|^2 = 1 - y^6/72 + y^8/576$ pour tout réel $y$, et déterminez la plage de valeurs de $hb$ sur laquelle RK4 n'amplifie pas la rotation.
    1. Une méthode de Runge-Kutta explicite à $s$ étages calcule $\mathbf{k}_i = \mathbf{f}\big(\mathbf{x}_n + h\sum_{j<i} a_{ij}\mathbf{k}_j\big)$ pour $i = 1, \ldots, s$ et $\mathbf{x}_{n+1} = \mathbf{x}_n + h\sum_{i} b_i\mathbf{k}_i$, comme le fait RK4 dans l':eqref:`eq_mdl-ode-rk4-update`. Montrez que sa fonction de stabilité est un polynôme en $z$ de degré au plus $s$. Pourquoi cela exclut-il l'A-stabilité pour toute méthode explicite ?
   :exlabel:`ex_mdl-odes-solvers-rotating-modes`

<!--en:26e4fb3e-->
1. [code] **Pas implicites sur un champ non linéaire raide.** ● Le système raide étudié dans le texte étant linéaire et diagonal, chaque pas d'Euler implicite se réduisait à une résolution linéaire. Prenons à la place le pendule amorti $\dot\phi=\omega$, $\dot\omega=-\sin\phi-c\,\omega$ de la :numref:`subsec_mdl-ode-linearization` soumis au fort amortissement $c=50$, de $(\phi,\omega)=(1,0)$ jusqu'à $T=2$.
    1. Calculez les valeurs propres de sa jacobienne $\mathbf J(\phi,\omega)=\left(\begin{smallmatrix}0&1\\-\cos\phi&-c\end{smallmatrix}\right)$ au point bas $(0,0)$, ainsi que les limites de taille du pas qu'elles impliquent pour Euler explicite et pour RK4.
    1. Montrez qu'une fois le régime transitoire rapide éteint, le mouvement vérifie approximativement $\dot\phi=-\sin\phi/c$, et calculez $\phi(2)$ à partir de cette équation unidimensionnelle.
    1. Un pas d'Euler implicite résout $\mathbf g(\mathbf y)=\mathbf y-\mathbf x_n-h\mathbf f(\mathbf y)=\mathbf 0$ en l'inconnue $\mathbf y=\mathbf x_{n+1}$. Écrivez l'itération de Newton $\mathbf y\leftarrow\mathbf y-(\mathbf I-h\mathbf J(\mathbf y))^{-1}\mathbf g(\mathbf y)$ associée, et implémentez Euler implicite avec trois itérations de Newton par pas, initialisées en $\mathbf x_n$.
    1. Exécutez Euler explicite, RK4 et Euler implicite avec $n=20$, $33$, $36$ et $100$ pas égaux ($h=0.1$, $0.061$, $0.056$ et $0.02$), en prenant pour référence une solution calculée avec `rk4` en $2^{16}$ pas. Quelles exécutions explosent, et les limites de la partie a les prédisent-elles ? Trouvez ensuite pour chaque méthode le plus petit entier $n$ donnant une erreur finale inférieure à $10^{-4}$, et comptez les évaluations du champ et de la jacobienne requises. Pour quelle méthode est-ce la précision qui fixe $n$, et pour laquelle est-ce la stabilité ?
   :exlabel:`ex_mdl-odes-solvers-stiff-newton`

<!--en:b151aa68-->
1. [code] **Euler symplectique et séparation d'opérateurs.** ● L'oscillateur harmonique $\dot q=p$, $\dot p=-q$ conserve $q^2+p^2$. Euler explicite spirale vers l'extérieur de ses orbites circulaires et Euler implicite vers l'intérieur. La mise à jour d'*Euler symplectique* fait avancer $q$ avec l'ancien $p$, puis $p$ avec le nouveau $q$ : $q_{n+1}=q_n+hp_n$, $p_{n+1}=p_n-hq_{n+1}$.
    1. Écrivez cette mise à jour sous la forme d'une matrice $\mathbf S_h$ agissant sur $(q,p)$ et montrez que $\det\mathbf S_h=1$ pour tout $h$, de sorte que la mise à jour conserve les aires comme le flot exact, tandis que la matrice d'Euler explicite a pour déterminant $1+h^2$.
    1. Montrez que les valeurs propres de $\mathbf S_h$ sont distinctes et situées sur le cercle unité si et seulement si $0<h<2$. Que se passe-t-il en $h=2$ et pour $h>2$ ?
    1. Montrez que $q^2+p^2+hqp$ est conservée exactement par la mise à jour. Quelle est  l'allure de sa ligne de niveau passant par $(1,0)$, et jusqu'à quelle distance de l'origine l'orbite calculée peut-elle s'éloigner pour $h=0.5$ et pour $h=1$ ? (Indication : le rapport des longueurs des axes de la forme quadratique vaut $\sqrt{(2+h)/(2-h)}$.)
    1. Intégrez de $(1,0)$ jusqu'à $T=200$ avec Euler explicite, Euler implicite et Euler symplectique pour $h=0.1$ et $h=1$, et indiquez la plus grande et la plus petite valeur de $\|(q,p)\|$ le long de chaque trajectoire.
    1. La mise à jour équivaut au flot exact de $\dot q=p$ à $p$ figé pendant une durée $h$, suivi du flot exact de $\dot p=-q$ à $q$ figé. Écrivez les deux générateurs $\mathbf P$ et $\mathbf Q$ dont la somme est la matrice de l'oscillateur, calculez $e^{h\mathbf P}$, $e^{h\mathbf Q}$ et $e^{h(\mathbf P+\mathbf Q)}$, et montrez que $e^{h\mathbf Q}e^{h\mathbf P}=\mathbf S_h$ diffère de $e^{h(\mathbf P+\mathbf Q)}$ par des termes d'ordre $h^2$. La formule explicite de la spirale dans la :numref:`sec_mdl-odes-solvers` séparait une exponentielle sans aucune erreur. Quelle propriété utilisée alors fait défaut ici ? La séparation symétrique $e^{h\mathbf Q/2}e^{h\mathbf P}e^{h\mathbf Q/2}$ est l'intégrateur *saute-mouton* du Monte-Carlo hamiltonien :cite:`Neal.2011` ; quel est son ordre ?
   :exlabel:`ex_mdl-odes-solvers-symplectic-euler`

<!--en:2302f9cb-->
1. [code] **Régularisation implicite du gradient.** ●● La descente de gradient étant Euler explicite sur le flot de gradient (:numref:`sec_mdl-gd-as-solver`), chaque pas s'écarte du flot de $\mathcal L$ en $O(\eta^2)$. L'analyse d'erreur rétrograde cherche un champ modifié $\tilde{\mathbf{f}} = \mathbf{f} + \eta\mathbf{f}_1$ dont le flot exact sur une durée $\eta$ coïncide avec un pas d'Euler à $O(\eta^3)$ près. :citet:`Barrett.Dherin.2021` montrent que, pour la descente de gradient, ce champ est encore un champ de gradient, associé à la perte modifiée

   $$
   \tilde{\mathcal L}(\mathbf{x}) = \mathcal L(\mathbf{x}) + \frac{\eta}{4}\|\nabla \mathcal L(\mathbf{x})\|^2 .
   $$

    1. Développez le flot exact de $\tilde{\mathbf{f}}$ sur une durée $\eta$ au second ordre et montrez que $\mathbf{f}_1 = -\tfrac12(\partial\mathbf{f}/\partial\mathbf{x})\,\mathbf{f}$. Établissez l'expression de $\tilde{\mathcal L}$ pour $\mathbf{f} = -\nabla \mathcal L$. Quelles régions de l'espace des paramètres le terme ajouté pénalise-t-il ?
    1. Pour $\mathcal L(x) = \tfrac{\lambda}{2}x^2$ avec $0 < \eta\lambda < 1$, montrez que les itérés de la descente de gradient se trouvent exactement sur le flot de gradient de $\tfrac{\tilde{\lambda}}{2}x^2$ avec $\tilde{\lambda} = -\log(1 - \eta\lambda)/\eta$. Développez $\tilde{\lambda}$ en puissances de $\eta$ et comparez-le à la courbure de $\tilde{\mathcal L}$.
    1. La descente de gradient sur cette forme quadratique converge encore pour $1 < \eta\lambda < 2$, avec des itérés de signes alternés. Les trajectoires d'un champ scalaire autonome lipschitzien ne pouvant se croiser, l'application de flot au temps $\eta$ d'un tel champ préserve l'ordre. Déduisez-en qu'aucun champ de ce type ne passe par les valeurs des itérés aux instants $k\eta$. Pour une forme quadratique de hessienne $\mathbf H$ en dimension $d$, montrez que, pour tout point initial ayant une composante non nulle suivant le vecteur propre dominant, les itérés n'appartiennent au flot d'aucun champ de gradient $-\nabla\big(\tfrac12\mathbf{x}^\top\tilde{\mathbf H}\mathbf{x}\big)$ dès que $\eta \ge 1/\lambda_{\max}(\mathbf H)$.
    1. Pour $\mathcal L(x) = x^4/4 + x^2/2$ et $x_0 = 1.5$, exécutez la descente de gradient jusqu'à $T = 1$ avec $\eta = 0.1, 0.05, 0.025, 0.0125$. Calculez les flots de gradient de $\mathcal L$ et de $\tilde{\mathcal L}$ jusqu'à $T = 1$ avec `rk4` et un grand nombre de pas, le second étant recalculé séparément pour chaque valeur de $\eta$. Ajustez les pentes des deux erreurs finales de la descente de gradient en fonction de $\eta$.
   :exlabel:`ex_mdl-odes-solvers-implicit-gradient-regularization`

<!--en:de4ebfaa-->
1. **La boule lourde comme EDO discrétisée.** ● Le momentum de boule lourde $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla \mathcal L(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$ discrétise l'équation $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x})$ d'une bille de masse $m$ soumise à un frottement $c$.
    1. Remplacez $\ddot{\mathbf{x}}(t_k)$ par la différence centrée $(\mathbf{x}_{k+1} - 2\mathbf{x}_k + \mathbf{x}_{k-1})/h^2$ et $\dot{\mathbf{x}}(t_k)$ par la différence rétrograde $(\mathbf{x}_k - \mathbf{x}_{k-1})/h$. Montrez que l'on retrouve la mise à jour de la boule lourde et exprimez $\eta$ et $\beta$ en fonction de $m$, $c$ et $h$.
    1. Pour $\mathcal L(x) = \tfrac{\lambda}{2}x^2$, l'EDO est un oscillateur amorti, en régime critique lorsque $c = 2\sqrt{m\lambda}$. Exprimez cette condition à l'aide de $\eta$, $\beta$ et $\lambda$. La récurrence de la boule lourde est en amortissement critique lorsque son polynôme caractéristique $z^2 - (1 + \beta - \eta\lambda)z + \beta$ admet une racine double. Déterminez la valeur correspondante de $\beta$ et comparez les deux conditions lorsque $\eta\lambda$ est petit.
    1. La récurrence de la boule lourde sur cette forme quadratique converge si et seulement si $0 < \eta\lambda < 2(1 + \beta)$ pour $0 \le \beta < 1$ (l'exercice :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a de la :numref:`sec_mdl-gradient-based-optimization` en demande la démonstration). Traduisez cette condition en une condition portant sur $h$, $m$, $c$ et $\lambda$. L'EDO décroît pour tout $\lambda > 0$, mais pas sa discrétisation. Quel est le plus grand pas stable $h$ lorsque $c \to 0$, exprimé en fonction de la pulsation $\sqrt{\lambda/m}$ de l'oscillateur ? Quelle valeur propre de la hessienne d'une forme quadratique mal conditionnée fixe la limite de pas ?
   :exlabel:`ex_mdl-odes-solvers-heavy-ball-ode`

<!--en:c211ac20-->
[Discussions](https://d2l.discourse.group/t/36897)

<!--en:bbb83c9e-->
Solveurs numériques d'EDO : précision, raideur et optimisation<br>**Euler et Runge-Kutta · erreur locale et erreur globale · fonction de stabilité R(z) · raideur et A-stabilité · descente de gradient**

<!--en:ba7c2bbb-->
::: {.slide title="Pourquoi la descente de gradient explose sur une cuvette simple"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:7ea217b6-->
Lorsqu'un entraînement diverge pour un grand taux d'apprentissage $\eta$, il est tentant d'incriminer une surface de perte pathologique. Pourtant, la divergence survient dès la parabole convexe la plus simple $\mathcal{L}(x) = 25x^2$ :

<!--en:0d986400-->
- **La descente de gradient comme méthode d'Euler :** la mise à jour $x_{k+1} = x_k - \eta \cdot 50x_k = (1 - 50\eta)x_k$ est un pas d'Euler explicite de taille $h = \eta$ sur l'EDO du flot de gradient $\dot{x} = -50x$.

<!--en:908210d3-->
- **Flot exact face aux pas discrets :** la trajectoire continue exacte $x(t) = e^{-50t}x_0$ décroît de façon monotone vers zéro depuis tout point initial.

<!--en:bb99b826-->
- **Instabilité liée à la taille du pas :** pour $h = 0.01$, Euler multiplie par $1 - 50(0.01) = 0.5$ et converge ; pour $h = 0.05$, le flot exact contracte d'un facteur $e^{-2.5} \approx 0.082$, mais Euler multiplie par $1 - 50(0.05) = -1.5$, inversant le signe et provoquant l'explosion.

<!--en:a82f52d0-->
L'équation différentielle $\dot{x} = -50x$ est parfaitement stable : ce sont les **pas numériques** qui deviennent instables dès que $h > 2/50 = 0.04$.

<!--en:07faf183-->
::: {.slide title="Euler explicite vu comme intérêts composés sur un champ vectoriel"}

<!--en:b9a796ef-->
[Solveur du premier ordre]{.kicker}

<!--en:5c8283f8-->
Avec une taille du pas $h = T/n$ et des instants de grille $t_n = nh$, **Euler explicite** fige la flèche de vitesse au début de chaque pas :

<!--en:478ff266-->
- **Intérêts composés sur $\dot{x} = x$ ($x_0 = 1, T = 1$) :** $n$ pas calculent $x_n = (1 + 1/n)^n \to e \approx 2.7183$.

<!--en:9f2059d6-->
- **Précision du premier ordre ($p = 1$) :** doubler $n$ divise par deux l'erreur finale $|x_n - e| \approx \frac{e}{2n} \approx 1.36\,h$.

<!--en:2f40e769-->
::: {.slide title="Erreur locale de troncature et accumulation de l'erreur globale"}

<!--en:44a9369d-->
[Analyse d'erreur I]{.kicker}

<!--en:740bea4f-->
- **Erreur locale de troncature ($\|\mathbf{r}_n\| \le \frac12 M h^2$) :** un unique pas d'Euler partant de la trajectoire exacte commet une erreur en $O(h^2)$.

<!--en:c04dd962-->
- **Récurrence d'erreur sur un pas :** pour un champ $L$-lipschitzien, l'erreur globale $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$ vérifie $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac12 M h^2$.

<!--en:1c341ff4-->
- **Pourquoi une puissance de $h$ est perdue :** sommer $n = T/h$ pas divise par $h$, ce qui donne l'ordre global $p = 1$ : $\varepsilon_n \le \frac{Mh}{2L}(e^{LT} - 1) = O(h)$.

<!--en:81157bf2-->
::: {.slide title="Démonstration de la convergence globale d'ordre 1 d'Euler explicite"}

<!--en:0c621399-->
[Analyse d'erreur II]{.kicker}

<!--en:40db3060-->
Dérouler la récurrence $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac{1}{2}Mh^2$ depuis $\varepsilon_0 = 0$ sur $n \le T/h$ pas revient à sommer une série géométrique :

<!--en:7ffe9e99-->
- **Où se perd une puissance de $h$ :** l'accumulation de $T/h$ erreurs locales en $O(h^{p+1})$ divise par $h$, ce qui produit une erreur globale d'**ordre $p$** ($O(h^p)$).

<!--en:23a774b8-->
- **Quand $e^{LT}$ est fine ou pessimiste :** sur le champ dilatant $\dot{x} = x$ ($L=1, M=e$), la borne donne $2.3h$ contre une erreur réelle de $1.36h$. Sur le champ contractant $\dot{x} = -50x$, $L = 50$ ignore le signe de la pente et prédit $e^{50} \approx 5 \times 10^{21}$, alors que des pas stables contractent en réalité les erreurs passées du facteur $|1 - 50h| < 1$.

<!--en:4fedd32f-->
::: {.slide title="Sonder les pentes à l'intérieur du pas : géométrie de Runge-Kutta"}

<!--en:571d3e30-->
[Solveurs d'ordre supérieur]{.kicker}

<!--en:9cdbaa4a-->
Euler explicite s'en tient à la pente initiale tandis que la trajectoire s'incurve. Les **méthodes de Runge-Kutta** sondent le champ vectoriel en des points intermédiaires à l'intérieur du pas pour annuler les termes de Taylor d'ordre supérieur :

<!--en:79046679-->
Sur $\dot{x} = x$ depuis $x_0 = 1$ en un unique grand pas $h = 1$ (valeur exacte $e \approx 2.718$) : Euler atteint $2.0$, le point milieu atteint $2.5$, et RK4 à 4 étages atteint $2.708$ (à moins de $0.4\%$).

<!--en:72a7c90f-->
::: {.slide title="Solveurs du second ordre : point milieu et méthode de Heun"}

<!--en:48cdf035-->
[Méthodes d'ordre 2]{.kicker}

<!--en:0cc698ad-->
Évaluer le champ vectoriel **deux fois par pas** reproduit le terme d'ordre $O(h^2)$ de dérivée seconde $\ddot{x} = f'(x)f(x)$ du développement de Taylor exact, laissant une erreur locale en $O(h^3)$ et une erreur globale d'**ordre $p = 2$** :

<!--en:c2c62708-->
- **Méthode explicite du point milieu :** effectue un demi-pas d'essai d'Euler pour échantillonner la pente au point milieu $t_n + h/2$ :
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \frac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$$

<!--en:40551695-->
- **Vérification de Taylor (1D) :**
  $$x + h f\!\left(x + \tfrac{h}{2}f\right) = x + hf + \tfrac{h^2}{2}f'f + O(h^3)$$

<!--en:7ff0d111-->
- **Méthode de Heun (règle du trapèze explicite) :** effectue un pas d'essai complet d'Euler et fait la moyenne des pentes initiale et finale :
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + \frac{h}{2}\Big[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}\big(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n)\big)\Big]$$

<!--en:d264344f-->
- **Rôle dans les modèles de diffusion :** les échantillonneurs modernes de diffusion et de flow matching (tels que EDM) emploient la méthode de Heun pour réduire fortement le nombre de pas.

<!--en:283822c8-->
::: {.slide title="Méthode de Runge-Kutta classique d'ordre quatre (RK4)"}

<!--en:bfe7f948-->
[Le solveur de référence]{.kicker}

<!--en:a70a245a-->
**RK4 classique** sonde quatre pentes par pas (début $\mathbf{k}_1$, deux points milieux $\mathbf{k}_2, \mathbf{k}_3$ et extrémité $\mathbf{k}_4$) combinées avec les poids de Simpson :

<!--en:a5848813-->
- **Précision d'ordre quatre ($O(h^4)$) :** diviser $h$ par deux réduit l'erreur globale d'un facteur $2^4 = 16\times$ (contre $2\times$ pour Euler et $4\times$ pour Heun) au prix de $4$ évaluations du champ par pas.

<!--en:82dc0d4a-->
::: {.slide title="La fonction de stabilité R(z) sur l'équation test"}

<!--en:06e0b45b-->
[Polynôme unificateur]{.kicker}

<!--en:6ac81d98-->
Sur un mode propre scalaire $\dot{y} = \lambda y$ ($z = h\lambda$), un pas du solveur multiplie l'état par sa **fonction de stabilité** $y_{n+1} = R(z)y_n$ :

<!--en:80c84f4e-->
- **Polynômes de Taylor explicites :** Euler $R(z) = 1 + z$ ($p=1$) ; point milieu et Heun $R(z) = 1 + z + \tfrac12 z^2$ ($p=2$) ; RK4 tronque $e^z$ jusqu'au terme $\frac{1}{24}z^4$ ($p=4$).

<!--en:d4573137-->
- **Double rôle de $R(z)$ :** l'accord avec $e^z$ au voisinage de $z = 0$ fixe l'**ordre de précision** $p$ ; la région $\{|R(z)| < 1\}$ fixe la **stabilité numérique**.

<!--en:1436ad64-->
::: {.slide title="Implémenter Euler explicite et RK4 en code"}

<!--en:a5a60910-->
[Implémentation épurée]{.kicker}

<!--en:28680d2e-->
Les deux solveurs explicites ne demandent qu'une boucle sur $n$ pas de taille $h = T/n$ et des évaluations du champ vectoriel `f(x)` :

<!--en:fd9db6c2-->
::: {.slide title="Ordre de précision à travail de calcul égal"}

<!--en:1cf1469e-->
[Évaluation sur la spirale]{.kicker}

<!--en:47a8e1a0-->
Sur la spirale plane $\mathbf{A} = -\frac{1}{2}\mathbf{I} + \mathbf{K}$ ($\lambda = -0.5 \pm \mathrm{i}$, $|\lambda T|^2 = 5$ en $T = 2$), $R(z)$ prédit des erreurs globales de $1.84/n$ pour Euler et de $0.343/n^4$ pour RK4 :

<!--en:d9f8dd70-->
- **Pentes log-log mesurées :** la régression linéaire confirme l'ordre $1.04$ pour Euler et $4.02$ pour RK4.

<!--en:f15f84e0-->
- **Budget égal (512 évaluations) :** $512$ pas d'Euler donnent une erreur de $3.6 \times 10^{-3}$, tandis que $128$ pas de RK4 ($4 \times 128 = 512$ évaluations) atteignent $1.3 \times 10^{-9}$, soit six ordres de grandeur de précision en plus.

<!--en:31451ab8-->
- **Coût d'Euler pour égaler RK4 :** atteindre $1.3 \times 10^{-9}$ avec Euler exige $n \approx 1.4 \times 10^9$ évaluations.

<!--en:f28a6094-->
::: {.slide title="Taille de pas adaptative et intégrateurs symplectiques"}

<!--en:31657a86-->
[Solveurs spécialisés]{.kicker}

<!--en:7a5786de-->
- **Contrôle adaptatif du pas (Dormand-Prince RK45) :** compare deux ordres emboîtés $p$ et $p+1$ sur les mêmes étages ($\Delta = \|\hat{\mathbf{x}} - \mathbf{x}\|$) et ajuste $h \leftarrow 0.9\,h(\text{tol}/\Delta)^{1/(p+1)}$.

<!--en:f2c8eea6-->
- **Euler symplectique et saute-mouton (HMC) :** mettre à jour $q_{n+1} = q_n + h p_n$ puis $p_{n+1} = p_n - h q_{n+1}$ sur des oscillateurs hamiltoniens conserve exactement l'aire de l'espace des phases ($\det\mathbf{S}_h = 1$) pour tout $h$, et maintient les orbites bornées pour $h < 2$.

<!--en:f4bd28f2-->
::: {.slide title="Raideur : des modes rapides éteints brident encore le pas"}

<!--en:6d547161-->
[Le goulot d'étranglement de la raideur]{.kicker}

<!--en:b76babdd-->
Un système est **raide** lorsqu'un mode à décroissance rapide impose de minuscules pas explicites longtemps après que ce mode s'est éteint :

<!--en:9e46467c-->
- **Le piège de stabilité :** dès $t = 0.1$, $x_1(t) = e^{-50t}$ a disparu et $h = 0.1$ suit $e^{-t}$ à $5\%$ près. Pourtant, Euler explicite multiplie $x_1$ par $1 - 50(0.1) = -4$ à chaque pas et explose à moins que $h < 2/50 = 0.04$.

<!--en:8994408e-->
::: {.slide title="Euler implicite et A-stabilité inconditionnelle"}

<!--en:82949b24-->
[Solveurs implicites]{.kicker}

<!--en:dabc3368-->
**Euler implicite** évalue la flèche de vitesse à l'*extrémité finale* du pas :

<!--en:b2d6b740-->
- **A-stabilité inconditionnelle :** $|(1 - z)^{-1}| < 1$ sur tout le demi-plan gauche $\operatorname{Re}z < 0$ (pour $h = 0.1, \lambda = -50$, il amortit d'un facteur $1/6$ par pas au lieu d'exploser).

<!--en:24e4a138-->
- **Compromis de calcul :** exige une résolution linéaire ou de Newton à chaque pas.

<!--en:9cb54836-->
::: {.slide title="Mesurer la raideur : pas explicites face aux pas implicites"}

<!--en:f473cea7-->
[Expérience numérique]{.kicker}

<!--en:82d1b9fa-->
Comparaison d'Euler explicite et d'Euler implicite sur $\dot{\mathbf{x}} = \mathrm{diag}(-50, -1)\mathbf{x}$ en $T = 1$ pour des tailles de pas $h \in [0.01, 0.10]$ :

<!--en:6b79e2f9-->
Pour $h = 0.10$, les deux solveurs suivent le mode lent $e^{-1} \approx 0.3679$ à moins de $5\%$ près ($0.3487$ et $0.3855$), mais Euler explicite fait exploser le mode rapide à $1.0 \times 10^6$ tandis qu'Euler implicite l'amortit à $1.7 \times 10^{-8}$.

<!--en:830cd541-->
::: {.slide title="Régions de stabilité dans le plan complexe z = hλ"}

<!--en:d317149d-->
[A-stabilité]{.kicker}

<!--en:456894ca-->
La **région de stabilité** $\{z \in \mathbb{C} : |R(z)| < 1\}$ d'un solveur indique quelles combinaisons de taille du pas $h$ et de valeur propre $\lambda$ décroissent :

<!--en:136fe23c-->
- **Disque d'Euler explicite ($|1 + z| < 1$) :** disque unité centré en $-1$, atteignant $z = -2$ sur l'axe réel. Les rotations non amorties ($z = \mathrm{i}hb$) se trouvent hors du disque et spiralent vers l'extérieur pour tout $h > 0$.

<!--en:bac227e0-->
- **Région lobée de RK4 :** atteint $z \approx -2.79$ sur le demi-axe réel négatif et couvre un segment de l'axe imaginaire.

<!--en:0c16df45-->
- **Aucune méthode RK explicite n'est A-stable :** toute méthode de Runge-Kutta explicite à $s$ étages possède un polynôme $R(z)$ de degré $\le s$, qui diverge nécessairement lorsque $|z| \to \infty$. Seuls les solveurs implicites tels qu'Euler implicite couvrent tout le demi-plan gauche $\operatorname{Re}z < 0$ (**A-stabilité**).

<!--en:85195b7e-->
::: {.slide title="La descente de gradient est Euler explicite sur le flot de gradient"}

<!--en:1c4ce518-->
[L'optimisation vue comme dynamique]{.kicker}

<!--en:5ee043f2-->
La descente continue de plus forte pente sur une perte $\mathcal{L}(\mathbf{x})$ définit le **flot de gradient** $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$, le long duquel $\frac{d}{dt}\mathcal{L}(\mathbf{x}(t)) = -\|\nabla\mathcal{L}\|^2 \le 0$. La descente de gradient de taux d'apprentissage $\eta$ est Euler explicite avec $h = \eta$ :

<!--en:0d3a0a16-->
- **Le plafond du taux d'apprentissage :** chaque valeur propre $\lambda_i > 0$ de la hessienne $\mathbf{H}$ évolue avec $z_i = -\eta\lambda_i$. La stabilité $|1 - \eta\lambda_i| < 1$ de tous les modes impose :
  $$\eta < \frac{2}{\lambda_{\max}(\mathbf{H})}$$

<!--en:f57ab85f-->
- **Le mauvais conditionnement est une raideur :** $\eta$ étant plafonné par la plus forte courbure $\lambda_{\max}$, la direction la plus plate $\lambda_{\min}$ se contracte d'au plus $2\lambda_{\min}/\lambda_{\max} = 2/\kappa$ par pas.

<!--en:c16e7de7-->
::: {.slide title="Trois solveurs sur une vallée quadratique mal conditionnée"}

<!--en:f473cea7-2-->
[Expérience numérique]{.kicker}

<!--en:45d0e585-->
Intégration du flot de gradient $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ sur $\mathcal{L}(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top\mathrm{diag}(10, 1)\mathbf{x}$ pendant $100$ pas de taille $\eta$ :

<!--en:d0323da4-->
**Le plafond est un quotient :** la hessienne de la perte fournit le dénominateur $\lambda_{\max} = 10$, tandis que la borne réelle de stabilité du solveur fournit le numérateur ($2 / 10 = 0.20$ pour Euler, $2.79 / 10 = 0.279$ pour RK4 et $\infty$ pour Euler implicite).

<!--en:411d1ff6-->
::: {.slide title="Pourquoi les optimiseurs d'apprentissage profond utilisent Euler (et le momentum)"}

<!--en:a723b9bd-->
[Compromis système]{.kicker}

<!--en:735171b8-->
- **Temps de flot maximal par gradient :** pour $\lambda_{\max} = 10$, Euler avance de $0.200$ unité de temps de flot par évaluation de gradient, tandis que RK4 à 4 étages n'avance que de $0.279/4 = 0.070$ unité par gradient.

<!--en:54eb5147-->
- **Points d'arrivée plutôt que chemins :** l'optimisation ne s'intéresse qu'à atteindre $\mathbf{x}^\star$, et l'erreur rétrograde d'Euler régularise implicitement $\mathcal{L}(\mathbf{x}) + \frac{\eta}{4}\|\nabla\mathcal{L}(\mathbf{x})\|^2$.

<!--en:97d1095f-->
- **Le momentum change d'EDO :** le momentum de boule lourde discrétise un oscillateur amorti du second ordre $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla\mathcal{L}$ pour atteindre un passage à l'échelle en $\sqrt{\kappa}$ à raison de $1$ gradient par pas.

<!--en:397ebff9-->
::: {.slide title="Vérification des acquis : ordre, raideur et régions de stabilité"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:1e5981e1-->
Traiter ces trois questions sur les solveurs :

<!--en:1b0cb434-->
1. **Échelle d'erreur et travail de calcul :** on divise par deux la taille du pas $h \to h/2$ sur une EDO régulière. De quel facteur l'erreur globale diminue-t-elle pour la **méthode de Heun** et pour **RK4** ?

<!--en:250cae3c-->
2. **Plafond de pas sur la spirale :** pour la spirale plane de valeurs propres $\lambda = -0.5 \pm \mathrm{i}$, Euler explicite vérifie $|1 + h\lambda|^2 = (1 - 0.5h)^2 + h^2$. Quelle est la plus grande taille du pas $h$ pour laquelle les itérés d'Euler décroissent ?

<!--en:c41a9a82-->
3. **Mode de divergence :** lorsque $\eta$ dépasse légèrement le plafond de stabilité sur $\dot{x} = -10x$, en quoi la divergence d'**Euler** en $\eta = 0.21$ diffère-t-elle visuellement de celle de **RK4** en $\eta = 0.29$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:65ad4bbd-->
1. Pour Heun (ordre 2), l'erreur est divisée par $2^2 = 4\times$ ; pour RK4 (ordre 4), elle est divisée par $2^4 = 16\times$.

<!--en:cd9ec00d-->
3. Le multiplicateur d'Euler $R(-2.1) = 1 - 2.1 = -1.1 < -1$ est négatif, de sorte que les itérés **zigzagent** d'un bord à l'autre du fond de la vallée avec une amplitude croissante. Le polynôme de RK4 $R(-2.9) = +1.187 > 1$ est strictement positif, de sorte que les itérés **remontent la pente de façon monotone** d'un seul côté sans changer de signe.

<!--en:5ec6dc14-->
::: {.slide title="Résumé : solveurs numériques et stabilité"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:dd344759-->
| Solveur / concept | Mise à jour ou formule | Ordre $p$ | Condition de stabilité ($z = h\lambda$) | Rôle en apprentissage profond |

<!--en:6c7f95b6-->
| **Euler explicite** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n, t_n)$ | $1$ ($O(h)$) | $\|1 + z\| < 1$ ($h < 2/\|\lambda\|$) | Descente de gradient, blocs ResNet, DDIM |

<!--en:eced7ecc-->
| **Méthode de Heun** | $\mathbf{x}_n + \frac{h}{2}[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n))]$ | $2$ ($O(h^2)$) | $\|1 + z + \frac{1}{2}z^2\| < 1$ | Échantillonneurs à 2 étages de diffusion et de flow matching |

<!--en:fe10109e-->
| **RK4 classique** | $\mathbf{x}_n + \frac{h}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$ | $4$ ($O(h^4)$) | $\|1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24}\| < 1$ | Flots normalisants continus de haute précision |

<!--en:b5539711-->
| **Euler implicite** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1})$ | $1$ ($O(h)$) | $\|(1 - z)^{-1}\| < 1$ (A-stable sur $\operatorname{Re}z < 0$) | Systèmes raides et optimisation proximale |

<!--en:5c013ba7-->
| **Flot de gradient** | $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$, $\mathbf{J} = -\mathbf{H}$ | – | $\eta < 2/\lambda_{\max}(\mathbf{H})$ sous Euler | Explique l'explosion du taux d'apprentissage et le nombre de conditionnement $\kappa$ |
