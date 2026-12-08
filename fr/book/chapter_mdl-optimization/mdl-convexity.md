<!--en:75c07670-->
# Convexité

<!--en:ff8ee6bf-->
Lorsqu'un entraînement s'achève, nous ne savons en général qu'une seule chose du point où il s'est arrêté : la perte n'y décroît plus. La descente de gradient munie d'un pas sûr atteint de manière fiable un tel point, où le gradient est presque nul (:numref:`sec_mdl-gradient-based-optimization`), et la méthode de Newton y parvient plus vite encore, même lorsque ce point stationnaire se révèle être un point selle (:numref:`sec_mdl-curvature-methods`). Aucune de ces deux garanties ne nous dit si un point bien meilleur se cache ailleurs. Dans cette section, nous demandons à quelles conditions un point stationnaire est effectivement le meilleur point possible, et à quelle vitesse la descente de gradient y converge.

<!--en:3c25e1d1-->
Une expérience unidimensionnelle simple montre que la question n'a rien d'académique. Supposons que nous exécutions exactement la même boucle de descente de gradient à partir de $500$ points initiaux aléatoires, d'abord sur la cuvette $f(x) = (x - \tfrac12)^2$, puis sur le double puits incliné $\phi(x) = (x^2 - 1)^2 + x/2$. Sur la cuvette, toutes les exécutions sans exception atterrissent sur le même minimiseur. Sur le double puits, près de la moitié des exécutions restent piégées dans une vallée moins profonde dont la perte se situe près d'une unité entière au-dessus du minimum global. Ces trajectoires bloquées présentent pourtant un gradient nul, ce qui est tout ce que promet une garantie de stationnarité, et l'examen du seul gradient ne donne aucun indice qu'une vallée plus profonde existe à proximité.

<!--en:2e54a59c-->
La différence entre ces deux fonctions tient à une unique propriété géométrique. Toute corde tracée entre deux points de la cuvette se situe au-dessus de son graphe, tandis que le double puits présente des cordes qui passent sous la courbe. Les fonctions dont les cordes se situent toujours sur ou au-dessus de leur graphe sont dites *convexes*, et pour elles notre question initiale reçoit la réponse la plus nette qui soit : tout minimum local est un minimum global. La démonstration tient en trois lignes (:numref:`subsec_mdl-local-global`). Sous ce résultat repose un fait plus utile encore : toute tangente à une fonction convexe demeure sous son graphe sur le domaine tout entier, de sorte qu'une information locale en un seul point contraint la fonction partout. Sommer ce minorant tangent le long des itérés de la descente de gradient fournit des vitesses de convergence valables depuis n'importe quel point de départ. En prendre la moyenne suivant une variable aléatoire donne l'inégalité de Jensen, outil central des chapitres consacrés aux probabilités et à la théorie de l'information.

<!--en:7a9de611-->
Nous couvrons ici un assez vaste terrain, où tous les résultats n'ont pas le même poids. Trois idées méritent d'être gardées en tête à tout moment : la minoration par la tangente, le fait que tout minimum local est global, et la vitesse de convergence linéaire de la descente de gradient, dont la démonstration repose sur une unique inégalité qui subsiste même en l'absence de convexité. Nous commençons par les ensembles convexes et trois critères équivalents caractérisant les fonctions convexes, nous en déduisons les conséquences principales, puis nous assemblons un bref formulaire permettant de reconnaître les pertes convexes. Comme les fonctions de perte des réseaux profonds ne sont pas convexes, nous concluons en examinant quelles parties de la théorie s'y transposent. Si vous êtes pressé, vous pouvez lire les conditions de la corde et de la tangente dans la :numref:`subsec_mdl-three-lenses` et passer directement à la :numref:`subsec_mdl-why-convexity-matters`. Deux exemples nous accompagneront de bout en bout : la forme quadratique fil conducteur du chapitre $\tfrac12(x_1^2 + 1000\,x_2^2)$ pour mesurer les vitesses de convergence, et le double puits $\phi$, qui met en échec chacun des tests de convexité auxquels nous le soumettons.

<!--en:3896d366-->
## Ensembles convexes

<!--en:b850c450-->
Comme les fonctions convexes sont définies le long de segments reliant des points de leur domaine, commençons par les ensembles dans lesquels vivent ces points. Le domaine d'une perte, la région réalisable d'un problème sous contraintes et l'ensemble de tous les minimiseurs sont autant d'ensembles. Heureusement, une boîte à outils succincte nous suffit : une définition, trois grandes familles d'exemples classiques et une règle permettant de construire de nouveaux ensembles convexes à partir d'anciens.

<!--en:21ba3fb9-->
### Définition et exemples

<!--en:89f8bc2d-->
Géométriquement, un ensemble est convexe si le segment de droite reliant deux quelconques de ses points demeure entièrement contenu dans cet ensemble. Formellement, un ensemble $C \subseteq \mathbb{R}^d$ de points en dimension $d$ est **convexe** si

<!--en:274230d2-->
À mesure que $\theta$ varie de $1$ à $0$, la combinaison $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ décrit le segment reliant $\mathbf{x}$ à $\mathbf{y}$. La :numref:`fig_mdl-opt-convex-vs-nonconvex-set` oppose un ensemble convexe à un croissant non convexe et illustre les deux ensembles convexes les plus fréquents en apprentissage profond : le simplexe des probabilités et un demi-espace.

<!--en:eb0bdfd1-->
![Ensembles convexes face à un ensemble non convexe. À gauche : un ensemble convexe, où le segment joignant deux points quelconques reste à l'intérieur. Au milieu : un croissant non convexe, où une corde reliant deux de ses points sort de l'ensemble. À droite : le simplexe des probabilités $\{\mathbf{p}\succeq0,\ \mathbf{1}^\top\mathbf{p}=1\}$ et un demi-espace $\{\mathbf{x}:\mathbf{a}^\top\mathbf{x}\leq b\}$, tous deux convexes.](../img/mdl-opt-convex-vs-nonconvex-set.svg)

<!--en:f2f3f9c0-->
Pour voir ce qu'exclut la définition, considérons la couronne $\{\mathbf{x} : 1 \le \|\mathbf{x}\| \le 2\}$. Elle contient à la fois $(\tfrac32, 0)$ et $(-\tfrac32, 0)$, mais leur milieu est l'origine, située dans le trou central. Un seul milieu manquant suffit à enfreindre l':eqref:`eq_mdl-opt-convex-set`.

<!--en:4fa3d563-->
Trois familles d'ensembles convexes couvrent presque tout ce que nous rencontrons dans ce chapitre. Premièrement, tout hyperplan $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ et tout demi-espace $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ sont convexes par linéarité de $\mathbf{a}^\top\mathbf{x}$ : une moyenne pondérée de deux nombres égaux à $b$ (ou inférieurs ou égaux à $b$) est encore égale à $b$ (ou inférieure ou égale à $b$). Deuxièmement, toute boule de norme $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ est convexe d'après l'inégalité triangulaire et l'homogénéité, $\|\theta\mathbf{x} + (1-\theta)\mathbf{y}\| \le \theta\|\mathbf{x}\| + (1-\theta)\|\mathbf{y}\| \le r$. Cette simple vérification couvre à la fois les boules $\ell_2$ de la décroissance des poids et de l'écrêtage du gradient et les boules $\ell_1$ des régularisations favorisant la parcimonie. La troisième famille est le simplexe des probabilités $\Delta = \{\mathbf{p} \in \mathbb{R}^d : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$, où $\mathbf{p} \succeq 0$ signifie que chaque élément est positif. Les poids d'attention, les probabilités de classes et les poids de mélange appartiennent tous à $\Delta$, dont la convexité découle immédiatement de notre règle suivante.

<!--en:3df53121-->
### Construire de nouveaux ensembles convexes

<!--en:e068cc9e-->
L'intersection d'une famille quelconque d'ensembles convexes, finie ou infinie, est toujours convexe. Si deux points appartiennent à l'intersection, ils appartiennent à chaque ensemble de la famille, de sorte que le segment qui les joint reste dans chacun d'eux et par conséquent dans leur intersection. Intuitivement, un ensemble convexe n'a pas de creux, et découper un ensemble sans creux à l'aide d'un autre ensemble sans creux ne saurait en créer un. La réunion, en revanche, n'offre aucune garantie semblable : $[0,1] \cup [2,3]$ est la réunion de deux intervalles convexes, mais le segment reliant $1$ à $2$ sort de l'ensemble.

<!--en:f6a475ab-->
Cette unique règle d'intersection certifie d'un coup deux ensembles fondamentaux. Le simplexe des probabilités est l'intersection d'un hyperplan ($\mathbf{1}^\top\mathbf{p} = 1$) et de $d$ demi-espaces ($-p_i \le 0$) : il est donc convexe. De même, l'ensemble des matrices symétriques semi-définies positives (SDP) est convexe car il s'écrit comme l'intersection d'une infinité de demi-espaces : pour chaque vecteur fixé $\mathbf{z}$, la contrainte $\mathbf{z}^\top \mathbf{A} \mathbf{z} \ge 0$ est une simple inégalité linéaire portant sur les éléments de $\mathbf{A}$.

<!--en:44646dcb-->
Nous pouvons également construire un ensemble convexe de l'intérieur vers l'extérieur. L'**enveloppe convexe** d'un ensemble $S$ est l'ensemble de toutes les moyennes pondérées $\sum_i \theta_i \mathbf{x}_i$ de points $\mathbf{x}_i \in S$ avec $\theta_i \ge 0$ et $\sum_i \theta_i = 1$. Elle est convexe, et c'est en fait le plus petit ensemble convexe contenant $S$ (exercice :exref:`ex_mdl-convexity-prove-jensen-s-finite`). Vu sous cet angle, le simplexe des probabilités n'est autre que l'enveloppe convexe des vecteurs de la base canonique $\mathbf{e}_1, \ldots, \mathbf{e}_d$ : toute distribution de probabilité est une moyenne pondérée de certitudes.

<!--en:533dffd2-->
## Fonctions convexes

<!--en:f9e4bff9-->
Tout comme un ensemble convexe est dépourvu de creux, une fonction convexe est une fonction dont le graphe s'incurve vers le haut sans jamais replonger dans une seconde vallée. Nous établissons maintenant trois critères équivalents de convexité, faisant intervenir respectivement zéro, une et deux dérivées, suivis de deux raffinements : la forte convexité, qui gouverne la vitesse de convergence de la descente de gradient, et les sous-gradients, qui permettent de traiter les pertes présentant des points anguleux. Si vous ne devez retenir qu'un seul de ces trois critères, retenez le deuxième : la minoration par la tangente est le moteur de presque toutes les démonstrations de cette section.

<!--en:8ef3421c-->
### La condition de la corde

<!--en:e91f5187-->
Le premier critère ne requiert aucune dérivée, ce qui lui permet de s'appliquer aussi aisément à la valeur absolue et à la perte charnière qu'aux objectifs lisses. Une fonction $f : C \to \mathbb{R}$ définie sur un domaine convexe $C$ est **convexe** si son graphe se situe sur ou au-dessous de toute corde reliant deux de ses points :

<!--en:9857a3e8-->
Ici, le membre de gauche évalue $f$ en un point du segment reliant $\mathbf{x}$ à $\mathbf{y}$, tandis que le membre de droite donne l'ordonnée de la corde rectiligne joignant $(\mathbf{x}, f(\mathbf{x}))$ à $(\mathbf{y}, f(\mathbf{y}))$ à la verticale de ce point. Vérifions un cas concret : pour $f(x) = x^2$ avec $x = 0$, $y = 2$ et $\theta = \tfrac12$, le graphe se situe en $f(1) = 1$ tandis que la corde passe à la hauteur $\tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$, et l'on a bien $1 \le 2$. Pour $x$, $y$ et $\theta$ quelconques, le développement des carrés montre que l'écart vertical entre la corde et le graphe vaut

<!--en:6fdc76d6-->
Ainsi $x^2$ est convexe, avec un écart qui croît quadratiquement avec l'éloignement des deux points. Nous retrouverons exactement cette expression un peu plus loin sous la forme de la variance dans l'inégalité de Jensen.

<!--en:ba992571-->
Deux notions voisines méritent d'être nommées dès à présent. Si l'inégalité de l':eqref:`eq_mdl-opt-chord` est stricte dès que $\mathbf{x} \neq \mathbf{y}$ et $\theta \in (0, 1)$, nous disons que $f$ est **strictement convexe** ; si $-f$ est convexe, nous disons que $f$ est **concave**. Remarquons qu'une fonction linéaire $f(x) = x$ est convexe (et concave) mais non strictement convexe, car toutes ses cordes reposent directement sur son graphe. Notons aussi pourquoi le domaine $C$ doit être convexe : sans cette exigence, le point intermédiaire $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ pourrait ne même pas appartenir au domaine de définition de $f$.

<!--en:6cff0c2c-->
Fonctions convexes et ensembles convexes sont les deux faces d'une même pièce géométrique. L'**épigraphe** de $f$ est la région située sur et au-dessus de son graphe, $\{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$. Une fonction $f$ est convexe si et seulement si son épigraphe est un ensemble convexe, car une corde reliant deux points de l'épigraphe demeure au-dessus du graphe précisément lorsque l':eqref:`eq_mdl-opt-chord` est vérifiée. La convexité se transmet également des fonctions aux ensembles par leurs **ensembles de sous-niveau** $\{\mathbf{x} \in C : f(\mathbf{x}) \le c\}$ : si $f(\mathbf{x}) \le c$ et $f(\mathbf{y}) \le c$, l'inégalité de la corde donne immédiatement $f(\theta\mathbf{x} + (1-\theta)\mathbf{y}) \le \theta c + (1-\theta) c = c$. C'est pourquoi toute contrainte d'inégalité $g(\mathbf{x}) \le 0$ définie par une fonction convexe $g$ découpe automatiquement un domaine réalisable convexe. La :numref:`fig_mdl-opt-epigraph-sublevel`(a) illustre ces deux ensembles pour une parabole.

<!--en:51ced664-->
![Épigraphes et ensembles de sous-niveau. (a) L'épigraphe de la fonction convexe $f(x) = \tfrac12 x^2 + \tfrac14$ (zone grisée, s'étendant vers le haut sans borne) est un ensemble convexe, de sorte que la corde joignant deux quelconques de ses points reste à l'intérieur. Couper l'épigraphe à la hauteur $c$ et projeter sur l'axe des $x$ donne l'ensemble de sous-niveau $\{f \le c\}$. (b) Tout ensemble de sous-niveau de $f(x) = \sqrt{|x|}$ est un intervalle, mais son épigraphe n'est pas convexe : le milieu de la corde se situe sous le graphe.](../img/mdl-opt-epigraph-sublevel.svg)

<!--en:cfa27d6b-->
Attention toutefois : la réciproque est fausse. Tout ensemble de sous-niveau de $f(x) = \sqrt{|x|}$ est un intervalle convexe $\{|x| \le c^2\}$, et pourtant $f$ elle-même n'est pas convexe. Pour $x = 0$, $y = 1$ et $\theta = \tfrac12$, le graphe se situe en $\sqrt{1/2} \approx 0.71$ alors que la corde passe au-dessous, à la hauteur $0.5$ (:numref:`fig_mdl-opt-epigraph-sublevel`(b)).

<!--en:2a5e20d5-->
### Tout minimum local est global

<!--en:11cd2ece-->
Fait remarquable, la seule condition de la corde suffit déjà à répondre à la question posée en ouverture. La :numref:`fig_mdl-opt-local-equals-global` met en regard les deux paysages : un unique bassin sur un objectif convexe, face à deux bassins concurrents sur le double puits.

<!--en:4d0516ac-->
![(a) Sur un objectif convexe, la descente de gradient à petit pas fixe atteint le minimiseur global quel que soit le point initial. (b) Sur un double puits, la même mise à jour issue de départs différents aboutit à des minimums différents ; les deux bassins se rejoignent au maximum local.](../img/mdl-opt-local-equals-global.svg)

<!--en:14171149-->
**Proposition (les minimums locaux sont globaux).** *Si $f$ est convexe sur un ensemble convexe $C$, tout minimiseur local de $f$ sur $C$ est un minimiseur global.*

<!--en:14a5c097-->
**Démonstration.** Soient $\mathbf{x}^\star$ un minimiseur local et $\mathbf{y} \in C$ un autre point quelconque. Pour $\theta > 0$ assez petit, le point $\mathbf{z}_\theta = (1-\theta)\mathbf{x}^\star + \theta\mathbf{y}$ situé sur le segment menant vers $\mathbf{y}$ tombe dans le voisinage où $\mathbf{x}^\star$ est minimal. Combiner la minimalité locale et l'inégalité de la corde donne

<!--en:b27b891b-->
Retranchons $(1-\theta)f(\mathbf{x}^\star)$ aux deux membres et divisons par $\theta > 0$ pour obtenir $f(\mathbf{x}^\star) \le f(\mathbf{y})$. $\blacksquare$

<!--en:6c1143fe-->
L'image géométrique est tout aussi limpide : s'il existait quelque part dans $C$ un point $\mathbf{y}$ strictement meilleur, la corde issue de $\mathbf{x}^\star$ en direction de $\mathbf{y}$ plongerait aussitôt vers le bas, forçant le graphe à passer sous $f(\mathbf{x}^\star)$ arbitrairement près de $\mathbf{x}^\star$, en contradiction avec la minimalité locale.

<!--en:f62d9851-->
Exécutons maintenant l'expérience décrite en ouverture pour observer numériquement cette proposition. Nous appliquons la même boucle de descente de gradient (pas $0.05$, $600$ itérations) à la cuvette $(x - \tfrac12)^2$ et au double puits $\phi$, à partir des mêmes $500$ points tirés uniformément sur $[-1.5, 1.5]$. Le pas étant petit, chaque itéré descend la pente sans franchir la bosse centrale, si bien qu'une trajectoire sur $\phi$ doit aboutir dans le puits situé de son propre côté du maximum local. Nous calculons ce maximum local comme racine de $\phi'(x) = 4x^3 - 4x + \tfrac12$ et vérifions si la proportion de départs situés à sa droite correspond à la proportion d'exécutions qui terminent dans le puits droit moins profond.

<!--en:46aa4227-->
Sur la cuvette, les $500$ exécutions convergent toutes vers $x = 0.5$ aux erreurs d'arrondi numérique près. Sur le double puits, les trajectoires se répartissent nettement en deux groupes : l'un en $x \approx -1.0575$ avec $\phi \approx -0.515$, et l'autre en $x \approx 0.9304$ avec $\phi \approx 0.483$, soit près d'une unité plus haut. Le maximum local séparant les deux bassins se trouve en $x \approx 0.127$, de sorte qu'une fraction $(1.5 - 0.127)/3 \approx 0.458$ des départs uniformes tombe à sa droite. D'un tirage aléatoire à l'autre, la part observée oscille à quelques points de pourcentage de $46\%$, en accord avec la prédiction au bruit d'échantillonnage de $500$ départs près.

<!--en:8ec25432-->
Les deux expériences ont fait tourner exactement le même optimiseur ; seul l'objectif a changé. La convexité élimine le second bassin, même si elle ne garantit pas à elle seule que la descente de gradient atteindra le minimiseur : cela requiert encore la régularité et un pas sûr, comme dans la :numref:`subsec_mdl-gd-smoothness`.

<!--en:a849caf9-->
### La condition du premier ordre

<!--en:65c97375-->
La condition de la corde a le mérite de ne demander aucune dérivée, mais les démonstrations d'optimisation reposent sur les gradients. Lorsque $f$ est différentiable, la convexité prend une forme équivalente du premier ordre : l'hyperplan tangent en tout point est un *minorant global* de la fonction,

<!--en:84f06534-->
Vérifions-le sur $f(x) = x^2$ en $x = 1$ : la tangente a pour équation $1 + 2(y - 1) = 2y - 1$, et l'écart vertical entre le graphe et la tangente vaut $y^2 - (2y - 1) = (y - 1)^2 \ge 0$ pour tout $y$. Mesurons la force de l'énoncé de l':eqref:`eq_mdl-opt-first-order` : un unique gradient, évalué en un unique point $\mathbf{x}$, minore $f$ en tout autre point du domaine. Presque toutes les démonstrations de la suite de cette section s'appuient sur cette seule inégalité. La :numref:`fig_mdl-opt-chord-above-graph` place côte à côte les deux premiers critères : les cordes restent au-dessus du graphe, tandis que les tangentes restent au-dessous.

<!--en:992465aa-->
![Deux conditions équivalentes. (a) La corde reliant deux points du graphe se situe au-dessus du graphe : $f(\theta\mathbf{x}+(1-\theta)\mathbf{y})\le\theta f(\mathbf{x})+(1-\theta)f(\mathbf{y})$. (b) La tangente en tout point se situe sous le graphe : $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$.](../img/mdl-opt-chord-above-graph.svg)

<!--en:995af2b5-->
### La condition du second ordre

<!--en:237024ae-->
Pour des objectifs lisses, le moyen le plus rapide de vérifier la convexité est le plus souvent un critère matriciel. Lorsque $f$ est deux fois différentiable sur un domaine convexe **ouvert** $C$, $f$ est convexe si et seulement si sa hessienne est partout semi-définie positive :

<!--en:767c0037-->
En dimension un, cela se réduit à la règle familière $f''(x) \ge 0$ : la courbe est tournée vers le haut. En dimension $d$, cela signifie que chaque coupe unidimensionnelle passant par $\mathbf{x}$ s'incurve vers le haut, puisque $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v}$ est la dérivée seconde de $f$ le long de la droite dirigée par $\mathbf{v}$ (:numref:`sec_mdl-multivariable_calculus`).

<!--en:11f5ca83-->
Ce test matriciel règle immédiatement trois exemples fondamentaux. Premièrement, une forme quadratique $\tfrac12\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{b}^\top\mathbf{x}$ associée à une matrice symétrique $\mathbf{A}$ a pour hessienne constante $\mathbf{A}$ : elle est donc convexe si et seulement si $\mathbf{A} \succeq 0$. Deuxièmement, la perte des moindres carrés $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ associée à une matrice de données $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n$ exemples, $d$ poids) a pour hessienne $\mathbf{X}^\top \mathbf{X}$ ; comme $\mathbf{v}^\top \mathbf{X}^\top\mathbf{X} \mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$ pour tout $\mathbf{v}$, le problème des moindres carrés est toujours convexe (:numref:`subsec_mdl-psd`). Troisièmement, les fonctions scalaires $e^x$, $-\log x$ et $x \log x$ sont toutes convexes sur leur domaine, puisque leurs dérivées secondes $e^x$, $1/x^2$ et $1/x$ sont strictement positives partout.

<!--en:16be4dec-->
Pourquoi avons-nous exigé que le domaine $C$ soit ouvert ? Sur un domaine de dimension inférieure, seules comptent les directions qui demeurent dans $C$ : par exemple, $x^2 - y^2$ est convexe lorsqu'on la restreint à la droite $y = 0$, bien que sa hessienne complète en dimension deux soit indéfinie.

<!--en:cd477d12-->
Vérifions à présent que ces trois critères sélectionnent exactement la même classe de fonctions. La démonstration comporte quatre courtes étapes, dont la deuxième mérite particulièrement d'être retenue : appliquer la minoration par la tangente au point *intermédiaire* d'une corde fait s'annuler les termes de gradient, exactement l'astuce qui nous servira à démontrer l'inégalité de Jensen.

<!--en:986a4d51-->
**Proposition (équivalence des trois caractérisations).** *Soit $f$ une fonction différentiable sur un domaine convexe ouvert $C$. Alors la condition de la corde de l':eqref:`eq_mdl-opt-chord` et la condition du premier ordre de l':eqref:`eq_mdl-opt-first-order` sont équivalentes. Si $f$ est deux fois différentiable, toutes deux équivalent à $\nabla^2 f(\mathbf{x}) \succeq 0$ sur $C$.*

<!--en:e4bcfe29-->
**Démonstration.** *(Corde $\Rightarrow$ premier ordre.)* Fixons $\mathbf{x}, \mathbf{y} \in C$ et $\theta \in (0, 1]$. Appliquons l'inégalité de la corde au point intermédiaire $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$, retranchons $f(\mathbf{x})$ aux deux membres et divisons par $\theta$ :

<!--en:d53a5641-->
Lorsque $\theta \downarrow 0$, le membre de gauche tend vers la dérivée directionnelle $\nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$, ce qui donne l':eqref:`eq_mdl-opt-first-order`.

<!--en:e0c7e4fb-->
*(Premier ordre $\Rightarrow$ corde.)* Posons $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ et appliquons deux fois la minoration par la tangente en $\mathbf{z}$, une fois vers chaque extrémité :

<!--en:82d30ac3-->
Multiplions la première inégalité par $\theta$, la seconde par $1 - \theta$, puis additionnons-les. Les termes linéaires se regroupent en $\nabla f(\mathbf{z})^\top(\theta\mathbf{x} + (1-\theta)\mathbf{y} - \mathbf{z}) = 0$, laissant l':eqref:`eq_mdl-opt-chord`.

<!--en:477e3ca3-->
*(Second ordre $\Rightarrow$ premier ordre.)* Restreignons $f$ au segment reliant $\mathbf{x}$ à $\mathbf{y}$ en posant $g(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$. Sa dérivée seconde vaut $g''(t) = (\mathbf{y} - \mathbf{x})^\top \nabla^2 f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))\,(\mathbf{y} - \mathbf{x}) \ge 0$. D'après la formule de Taylor-Lagrange (:numref:`sec_mdl-single_variable_calculus`), $g(1) = g(0) + g'(0) + \tfrac12 g''(\tau)$ pour un certain $\tau \in (0, 1)$. Omettre le reste positif fournit l':eqref:`eq_mdl-opt-first-order`.

<!--en:9e1372f8-->
*(Premier ordre $\Rightarrow$ second ordre.)* Supposons par l'absurde que $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} < 0$ pour un certain $\mathbf{x} \in C$ et une direction $\mathbf{v}$. Le développement de Taylor de $f$ suivant $\mathbf{v}$ donne

<!--en:27160f2f-->
Pour $t > 0$ suffisamment petit, le terme quadratique strictement négatif l'emporte sur le reste en $o(t^2)$, de sorte que $f(\mathbf{x} + t\mathbf{v})$ passe strictement au-dessous de la valeur tangente $f(\mathbf{x}) + t \nabla f(\mathbf{x})^\top\mathbf{v}$, contredisant l':eqref:`eq_mdl-opt-first-order`. $\blacksquare$

<!--en:ef309e68-->
### Vérification numérique des trois critères

<!--en:1d016cbd-->
Mettons ces trois critères à l'épreuve numériquement sur deux fonctions de perte : l'objectif des moindres carrés $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ avec $n = 20$ exemples aléatoires et $d = 2$ poids, et le double puits $\phi$ de notre expérience initiale. Pour les moindres carrés, nous connaissons déjà les expressions exactes des écarts : en développant les carrés comme pour $x^2$, l'écart de corde (graphe moins corde) vaut $-\tfrac12\theta(1-\theta)\|\mathbf{X}(\mathbf{u} - \mathbf{v})\|^2$ et l'écart de tangente (tangente moins graphe) vaut $-\tfrac12\|\mathbf{X}(\mathbf{v} - \mathbf{u})\|^2$, tous deux négatifs ou nuls. Pour chaque perte, le code ci-dessous tire au hasard $1{,}000$ cordes et tangentes dans $[-1.5, 1.5]^d$, relève la plus forte violation de chaque type et examine la plus petite valeur propre de la hessienne sur l'échantillon.

<!--en:8db38376-->
Pour les moindres carrés, aucune corde tirée au hasard ne passe sous le graphe, aucune tangente ne passe au-dessus, et les valeurs propres de la hessienne demeurent positives, exactement comme l'annonçait le calcul algébrique. Le double puits échoue aux trois vérifications : sa pire corde coupe près d'une unité sous le graphe entre des points situés dans les deux vallées, ses tangentes traversent la courbe, et sa dérivée seconde descend près de $-4$ au sommet de la bosse centrale, où $\phi''(0) = -4$. Relevons toutefois une asymétrie entre ces tests. L'échantillonnage aléatoire peut *réfuter* la convexité (une seule mauvaise corde constitue un contre-exemple complet pour $\phi$), mais il ne peut jamais la *démontrer* ; pour les moindres carrés, il s'est seulement avéré incapable de trouver une violation. Ce qui démontre la convexité des moindres carrés, c'est le critère de la hessienne, car $\mathbf{X}^\top \mathbf{X}$ est la même matrice semi-définie positive en tout $\mathbf{w}$.

<!--en:f2f22fcf-->
### Convexité stricte et forte convexité

<!--en:a6b7b66f-->
La simple convexité autorise encore des portions arbitrairement plates, sur lesquelles la descente de gradient peut ramper aussi lentement que l'on veut. Pour garantir une convergence rapide, il nous faut une courbure minorée loin de zéro partout. Trois fonctions élémentaires illustrent cette hiérarchie, représentée sur la :numref:`fig_mdl-opt-convexity-hierarchy`(a). La droite $f(x) = x$ est convexe mais non strictement convexe, car ses cordes reposent directement sur son graphe. La quartique $x^4$ est strictement convexe (sa dérivée seconde $12x^2$ ne s'annule qu'en $0$, de sorte que sa pente croît strictement partout), mais $f''(0) = 0$ la laisse complètement plate au minimiseur. La parabole $x^2$, à l'inverse, possède une courbure constante $f''(x) = 2$ en tout point.

<!--en:ffcfe37f-->
La forte convexité traduit ce constat en une borne quantitative. Pour $\mu > 0$, une fonction $f$ est **$\mu$-fortement convexe** si lui retrancher une forme quadratique de courbure $\mu$ laisse une fonction convexe, c'est-à-dire si $h(\mathbf{x}) = f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ est convexe. Lorsque $f$ est différentiable, appliquer la condition du premier ordre à $h$ (dont le gradient vaut $\nabla f(\mathbf{x}) - \mu\mathbf{x}$) et utiliser l'identité $\|\mathbf{y}\|^2 - \|\mathbf{x}\|^2 - 2\mathbf{x}^\top(\mathbf{y} - \mathbf{x}) = \|\mathbf{y} - \mathbf{x}\|^2$ fournit l'inégalité équivalente

<!--en:a585a5b1-->
Géométriquement, le graphe de $f$ doit se tenir non seulement au-dessus de sa tangente en $\mathbf{x}$, mais au-dessus d'une parabole de courbure $\mu$ qui lui est tangente en ce point. Appliquer la condition du second ordre à $h$ donne le critère matriciel : une fonction deux fois différentiable $f$ est $\mu$-fortement convexe si et seulement si $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ partout, où $\mathbf{I}$ désigne la matrice identité. Ainsi $x^2$ est $2$-fortement convexe, tandis que $x^4$ n'est fortement convexe sur aucun voisinage de $0$ puisque $f''(0) = 0 < \mu$ pour tout $\mu > 0$. Notons aussi un bénéfice pratique immédiat : ajouter la pénalité ridge $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ à n'importe quelle perte convexe rend aussitôt la somme $\lambda$-fortement convexe, puisque retrancher $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ redonne la perte convexe initiale. La décroissance des poids ne se contente pas de contracter les paramètres ; elle garantit la forte convexité.

<!--en:93c9238c-->
![(a) Convexe, strictement convexe, fortement convexe : $x$ a ses cordes sur son graphe, $x^4$ est plate à l'origine, $x^2$ présente partout une courbure. (b) Une fonction $\mu$-fortement convexe et $L$-lisse, ici $f(x)=\tfrac12x^2+3\log\cosh x$, est encadrée par deux paraboles tangentes en $x_0=1$, de courbures $\mu=1$ et $L=4$ ; leur rapport est $\kappa$.](../img/mdl-opt-convexity-hierarchy.svg)

<!--en:d5ffa2c7-->
La forte convexité est le pendant naturel de la régularité. Rappelons d'après la :numref:`subsec_mdl-gd-smoothness` que $f$ est **$L$-lisse** lorsque son gradient est $L$-lipschitzien, $\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$ ; pour une fonction convexe deux fois différentiable, cela équivaut à $\nabla^2 f \preceq L\mathbf{I}$. La régularité place un plafond quadratique au-dessus du graphe, $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$, tandis que la forte convexité place un plancher quadratique donné par l':eqref:`eq_mdl-opt-strong-convexity` au-dessous. Ensemble, elles enserrent $f$ entre deux paraboles tangentes de courbures $\mu$ et $L$, comme l'illustre la :numref:`fig_mdl-opt-convexity-hierarchy`(b) pour $f(x) = \tfrac12 x^2 + 3\log\cosh x$, dont la dérivée seconde $f''(x) = 1 + 3/\cosh^2 x$ varie entre $\mu = 1$ et $L = 4$.

<!--en:fed5d6cb-->
Le rapport $\kappa = L/\mu$ est le **nombre de conditionnement**, qui généralise le rapport des valeurs propres rencontré pour les formes quadratiques dans la :numref:`subsec_mdl-quadratic-model`. Sur notre forme quadratique fil conducteur $\tfrac12(x_1^2 + 1000\,x_2^2)$, les courbures extrêmes valent $\mu = 1$ et $L = 1000$, ce qui donne $\kappa = 10^3$.

<!--en:c8455b4b-->
### Sous-gradients

<!--en:69d13674-->
Des fonctions de perte importantes telles que la norme $\ell_1$, $\|\mathbf{x}\|_1$, et la perte charnière $\max(0, 1 - z)$ comportent des coins vifs où aucun gradient n'existe et où l':eqref:`eq_mdl-opt-first-order` ne peut être écrite telle quelle. Plutôt que de renoncer à la minoration par la tangente, nous conservons le *rôle* que jouait le gradient, à savoir produire un minorant affine global, et nous érigeons ce rôle en définition. Un vecteur $\mathbf{g}$ est un **sous-gradient** de $f$ en $\mathbf{x}$ si

<!--en:46e4a657-->
L'ensemble de tous les sous-gradients en $\mathbf{x}$ s'appelle le **sous-différentiel**, noté $\partial f(\mathbf{x})$. Partout où une fonction convexe $f$ est différentiable, le sous-différentiel se réduit à un unique vecteur, $\{\nabla f(\mathbf{x})\}$. En un point anguleux, en revanche, il s'ouvre en tout un éventail de pentes d'appui (:numref:`fig_mdl-opt-subgradient-fan`). Pour $f(x) = |x|$ en $x = 0$, toute pente $g \in [-1, 1]$ vérifie $|y| \ge g y$ pour tout $y$, de sorte que $\partial f(0) = [-1, 1]$ ; de même, pour la perte charnière $\max(0, 1 - z)$ au point anguleux $z = 1$, nous obtenons $\partial f(1) = [-1, 0]$.

<!--en:1c09a385-->
![Au point anguleux de $f(x) = |x|$, le gradient n'existe pas, mais le sous-différentiel forme un ensemble : chaque pente $g \in \left(-1, 1\right)$ définit une droite d'appui située sous le V, et les deux pentes extrêmes $\pm 1$ épousent les branches elles-mêmes, si bien que $\partial f(0)$ est l'intervalle entier allant de $-1$ à $1$. L'élément de pente nulle (en orange) fournit le certificat d'optimalité $0 \in \partial f(0)$ : le coin est certifié comme minimum sans différentiabilité.](../img/mdl-opt-subgradient-fan.svg)

<!--en:656c7b8d-->
Il en découle aussitôt un critère d'optimalité sans dérivée : $\mathbf{x}^\star$ minimise $f$ si et seulement si $\mathbf{0} \in \partial f(\mathbf{x}^\star)$. La démonstration est une tautologie d'une ligne : poser $\mathbf{g} = \mathbf{0}$ dans l':eqref:`eq_mdl-opt-subgradient` s'écrit $f(\mathbf{y}) \ge f(\mathbf{x}^\star)$ pour tout $\mathbf{y}$, ce qui est littéralement la définition d'un minimiseur global.

<!--en:e58b5bd5-->
Une fonction convexe admet-elle toujours un sous-gradient ? En tout point intérieur de son domaine, oui, propriété sur laquelle nous nous appuierons pour démontrer l'inégalité de Jensen. En dimension un, la raison est élémentaire. Pour tous points $a < b < c$ d'un intervalle ouvert où $f$ est convexe, réarranger l'inégalité de la corde en $b$ donne

<!--en:c948b032-->
ce qui signifie que les pentes des cordes sont croissantes de gauche à droite. Par conséquent, le taux d'accroissement $q(x) = (f(x) - f(x_0))/(x - x_0)$ en tout point intérieur $x_0$ est croissant en $x$, de sorte que ses limites à gauche et à droite, c'est-à-dire les dérivées à gauche et à droite $f'_-(x_0) \le f'_+(x_0)$, existent toutes deux et sont finies. Toute pente $g \in [f'_-(x_0), f'_+(x_0)]$ est un sous-gradient : pour $y > x_0$, nous avons $q(y) \ge f'_+(x_0) \ge g$, qui se réécrit $f(y) \ge f(x_0) + g(y - x_0)$, et le cas $y < x_0$ est symétrique.

<!--en:4db7a88a-->
Cette même garantie s'étend en dimension $d$ : en tout point intérieur de son domaine, une fonction convexe possède au moins un sous-gradient, de sorte qu'un hyperplan d'appui peut toujours se glisser sous son graphe (:citet:`Rockafellar.1970` ; :citet:`Boyd.Vandenberghe.2004`, section 2.5). Nous admettrons ce résultat. Gardons toutefois à l'esprit qu'en tant que direction de recherche, un sous-gradient est bien plus faible qu'un véritable gradient : faire un pas suivant $-\mathbf{g}$ ne fait pas nécessairement décroître $f$ (au minimum $x = 0$ de $|x|$, le sous-gradient valide $g = \tfrac12$ envoie en $-\eta/2$, ce qui augmente la perte). Pour cette raison, la méthode du sous-gradient exige des pas décroissants et converge lentement, avec une erreur ne diminuant qu'en $1/\sqrt{k}$.

<!--en:06502333-->
## Conséquences de la convexité

<!--en:e1c57cd9-->
La suite de cet ouvrage s'appuie sur trois conséquences majeures de la convexité, qui jaillissent toutes trois de la même source géométrique : une droite ou un hyperplan d'appui minorant partout la fonction. Moyennée suivant une variable aléatoire, cette minoration fournit l'inégalité de Jensen. Évaluée en un point stationnaire, elle certifie l'optimalité globale, affinant ce que la :numref:`subsec_mdl-local-global` avait déduit de la seule condition de la corde. Sommée le long des pas de la descente de gradient, elle convertit un progrès local en vitesses globales de convergence. L'inégalité de Jensen forme un tout autonome : si votre lecture porte uniquement sur l'optimisation, vous pouvez passer directement à la sous-section suivante.

<!--en:89da2f99-->
### L'inégalité de Jensen

<!--en:7cef0fc3-->
Pertes en espérance, log-vraisemblances moyennes et divergences KL se heurtent toutes à la même question élémentaire : comment comparer l'image d'une moyenne et la moyenne des images ? L'exemple le plus simple à deux points indique le sens de l'inégalité. Soit $Z$ prenant les valeurs $0$ et $2$ avec probabilité $\tfrac12$ chacune, et soit $f(x) = x^2$. Évaluer $f$ en la moyenne donne $f(\mathbb{E}[Z]) = f(1) = 1$, alors que moyenner $f$ sur les issues donne $\mathbb{E}[f(Z)] = \tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$. L'écart de $1$ n'est autre que la variance de $Z$ ; en fait, pour $f(x) = x^2$, la différence $\mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ est toujours égale à la variance. Revenons à la :numref:`fig_mdl-opt-chord-above-graph`(a) : l'inégalité de la corde effectue très exactement cette comparaison pour une loi à deux points affectés des poids $\theta$ et $1 - \theta$, et l'écart $\theta(1-\theta)(x - y)^2$ calculé plus haut pour $x^2$ est la variance de cette loi.

<!--en:865080bc-->
Rien dans ce raisonnement ne se limite à deux points. En appliquant l':eqref:`eq_mdl-opt-chord` par récurrence (exercice :exref:`ex_mdl-convexity-prove-jensen-s-finite`), nous obtenons la forme finie

<!--en:1c0a0085-->
Comme des poids positifs de somme égale à un définissent une distribution de probabilité discrète sur les points $\mathbf{x}_i$, la généralisation naturelle consiste à remplacer la moyenne finie par une espérance quelconque.

<!--en:ec16afbb-->
**Proposition (inégalité de Jensen).** *Soient $f$ une fonction convexe sur un ensemble convexe $C \subseteq \mathbb{R}^d$ et $\mathbf{Z}$ un vecteur aléatoire à valeurs dans $C$, tel que $\mathbb{E}\|\mathbf{Z}\| < \infty$ et dont l'espérance $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ appartient à l'intérieur de $C$. Alors*

<!--en:3485b54c-->
*Si $f$ est strictement convexe, l'égalité a lieu si et seulement si $\mathbf{Z} = \mathbf{m}$ avec probabilité un.*

<!--en:4cb30ec0-->
**Démonstration.** Comme $\mathbf{m}$ appartient à l'intérieur de $C$, $f$ possède au moins un sous-gradient $\mathbf{g} \in \partial f(\mathbf{m})$. L'hyperplan d'appui en $\mathbf{m}$ minore simultanément $f$ pour toutes les réalisations : d'après l':eqref:`eq_mdl-opt-subgradient`,

<!--en:7ff0f251-->
Prenons maintenant l'espérance des deux membres. Comme $\mathbb{E}[\mathbf{Z} - \mathbf{m}] = \mathbf{0}$, le terme linéaire s'annule, laissant $\mathbb{E}[f(\mathbf{Z})] \ge f(\mathbf{m})$. Lorsque $f$ est strictement convexe, cet hyperplan d'appui ne touche le graphe *qu'en* $\mathbf{m}$ : s'il le touchait également en un point $\mathbf{x} \neq \mathbf{m}$, la stricte convexité imposerait $f\bigl(\tfrac{\mathbf{x} + \mathbf{m}}{2}\bigr) < \tfrac12 f(\mathbf{x}) + \tfrac12 f(\mathbf{m})$, plaçant le graphe strictement sous l'hyperplan d'appui au point milieu, ce qui est contradictoire. L'inégalité ponctuelle est donc stricte dès que $\mathbf{Z} \neq \mathbf{m}$, si bien que l'égalité en espérance impose $\mathbf{Z} = \mathbf{m}$ avec probabilité un. $\blacksquare$

<!--en:8ec1afc7-->
En prime, cette même minoration ponctuelle montre que $f(\mathbf{Z})$ est minorée par une variable aléatoire intégrable, de sorte que $\mathbb{E}[f(\mathbf{Z})]$ est toujours bien définie (éventuellement égale à $+\infty$, auquel cas l'inégalité est immédiate). En termes simples, disperser une variable aléatoire à espérance fixée ne peut qu'accroître l'espérance d'une fonction convexe. Pour une fonction concave $f$, le sens de l'inégalité s'inverse : $\mathbb{E}[f(\mathbf{Z})] \le f(\mathbb{E}[\mathbf{Z}])$.

<!--en:12ebdb6d-->
En apprentissage automatique, l'application la plus fréquente de l'inégalité de Jensen est la démonstration de la positivité de la divergence KL ; la :numref:`sec_mdl-information_theory` retrouve ce même résultat sous le nom d'inégalité de Gibbs.

<!--en:9f86bada-->
**Corollaire (positivité de la divergence KL).** *Pour deux lois de probabilité $p$ et $q$ définies sur un même alphabet fini, telles que $q(x) > 0$ partout où $p(x) > 0$,*

<!--en:3dbf6202-->
*avec égalité si et seulement si $p = q$.*

<!--en:5e9dad9b-->
**Démonstration.** Tirons $Z \sim p$ et appliquons l'inégalité de Jensen à la fonction convexe au sens strict $-\log$ et à la variable aléatoire strictement positive $R = q(Z)/p(Z)$ :

<!--en:3c3d5ca9-->
où la dernière étape utilise $\sum_{x : p(x) > 0} q(x) \le 1$. D'après le cas d'égalité de l'inégalité de Jensen, il y a égalité si et seulement si $R$ est constante avec probabilité un et si $q$ n'attribue aucune masse hors du support de $p$, autrement dit si $q = c\,p$ avec $c = 1$. $\blacksquare$

<!--en:b001c2ef-->
Appliquer la même idée à la fonction concave $\log$ fournit l'**inégalité arithmético-géométrique** classique : pour tous nombres strictement positifs $x_1, \ldots, x_N$, la concavité donne $\log\bigl(\tfrac1N \sum_i x_i\bigr) \ge \tfrac1N \sum_i \log x_i$, et le passage à l'exponentielle des deux membres produit

<!--en:7a07b059-->
avec égalité si et seulement si tous les $x_i$ sont égaux, puisque $\log$ est strictement concave. De même, la borne inférieure de la vraisemblance marginale (ELBO) de la :numref:`sec_mdl-latent-em-elbo`, qui minore le logarithme d'une espérance, n'est autre qu'une application directe de l'inégalité de Jensen à $\log$.

<!--en:5f110595-->
Testons numériquement à la fois l'écart de Jensen et le cas d'égalité de la divergence KL. D'abord, pour $Z \sim \mathcal{N}(0, 1)$ et $f(x) = e^x$, nous pouvons calculer les deux membres sous forme explicite, soit $\mathbb{E}[e^Z] = \sqrt{e} \approx 1.649$ contre $e^{\mathbb{E}[Z]} = 1$, et observer avec quelle précision une estimation de Monte-Carlo les retrouve. Ensuite, lorsque nous mélangeons $q$ à $p$ selon $(1 - \varepsilon)p + \varepsilon q$, à quelle vitesse la divergence KL s'annule-t-elle : linéairement en $\varepsilon$, ou plus vite ?

<!--en:1ca47878-->
Les moyennes de Monte-Carlo tombent juste autour de $1.65$ contre $1.00$ ; tirer davantage d'échantillons réduit le bruit d'estimation, mais l'écart structurel de Jensen demeure fixe. Dans l'expérience sur la divergence KL, celle-ci s'annule bien plus vite que $\varepsilon$ : chaque réduction d'un facteur dix de $\varepsilon$ divise la divergence médiane par cent environ. Le développement limité du logarithme en donne la raison : $D_{\textrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \tfrac{\varepsilon^2}{2}\sum_x (q(x) - p(x))^2/p(x)$ dès que $\varepsilon\,q(x)/p(x)$ est petit pour tout $x$. (Les couples pour lesquels $p$ attribue une très faible probabilité à un symbole entrent en dernier dans ce régime quadratique, raison pour laquelle nous relevons la médiane plutôt que le maximum.) L'égalité est approchée quadratiquement, et n'est atteinte qu'à la limite $q \to p$.

<!--en:5a805be6-->
### Minimums locaux et globaux

<!--en:ef4ab970-->
Nous avons déjà démontré que tout minimum local d'une fonction convexe est global (:numref:`subsec_mdl-local-global`). Trois propriétés complémentaires en découlent tout aussi aisément, chacune en une seule ligne. Premièrement, l'ensemble de tous les minimiseurs globaux est convexe : si $\mathbf{x}$ et $\mathbf{y}$ atteignent tous deux la valeur minimale $f^\star$, l'inégalité de la corde contraint tout point du segment qui les joint à valoir au plus $f^\star$. Deuxièmement, pour une fonction convexe différentiable $f$ sur un ouvert, $\nabla f(\mathbf{x}) = \mathbf{0}$ entraîne immédiatement $f(\mathbf{x}) = f^\star$, car la condition du premier ordre à gradient nul s'écrit $f(\mathbf{y}) \ge f(\mathbf{x})$ pour tout $\mathbf{y}$. Troisièmement, un petit gradient garantit un petit écart de sous-optimalité : évaluer la condition du premier ordre en direction d'un minimiseur $\mathbf{x}^\star$ donne $f(\mathbf{x}) - f^\star \le \nabla f(\mathbf{x})^\top(\mathbf{x} - \mathbf{x}^\star) \le \|\nabla f(\mathbf{x})\|\,\|\mathbf{x} - \mathbf{x}^\star\|$. Ainsi, le résultat de stationnarité de la :numref:`subsec_mdl-gd-smoothness`, selon lequel la descente de gradient de pas $\eta = 1/L$ fait tendre vers zéro la plus petite norme de gradient, se hisse pour les objectifs convexes au rang de garantie sur la *valeur de la perte* elle-même, pourvu que les itérés demeurent à distance bornée de $\mathbf{x}^\star$. Dans la :numref:`subsec_mdl-convergence-rates`, nous prouverons que tel est bien le cas et établirons la vitesse exacte.

<!--en:d8e6b35a-->
Gardons à l'esprit deux choses que la simple convexité ne garantit *pas* : un minimiseur n'est pas nécessairement unique (une fonction convexe peut être plate sur tout un segment), et il peut même ne pas exister ($e^x$ tend vers $0$ lorsque $x \to -\infty$ sans jamais l'atteindre). La stricte convexité exclut la multiplicité des minimiseurs, et la forte convexité garantit à la fois l'existence et l'unicité.

<!--en:f07bf119-->
**Proposition (unicité).** *Une fonction strictement convexe $f$ admet au plus un minimiseur. Une fonction continue $\mu$-fortement convexe $f$ sur un ensemble convexe fermé non vide $C$ d'intérieur non vide en admet exactement un.*

<!--en:10ba11d5-->
**Démonstration.** Supposons que $\mathbf{x} \neq \mathbf{y}$ soient deux minimiseurs globaux de valeur $f^\star$. D'après l'inégalité stricte de la corde en $\theta = \tfrac12$, leur milieu vérifierait $f\bigl(\tfrac{\mathbf{x} + \mathbf{y}}{2}\bigr) < f^\star$, ce qui est contradictoire. Comme la forte convexité implique la stricte convexité, il ne reste qu'à prouver l'existence. Nous la démontrons pour une fonction différentiable $f$ sur $C = \mathbb{R}^d$, ce qui couvre les pertes sans contrainte de cet ouvrage ; le cas général suit les mêmes étapes à l'aide d'un sous-gradient de $f - \tfrac{\mu}{2}\|\cdot\|^2$ en un point intérieur de $C$. Fixons un point initial quelconque $\mathbf{x}_0$. Dans l':eqref:`eq_mdl-opt-strong-convexity`, le terme linéaire est minoré par $-\|\nabla f(\mathbf{x}_0)\|\,\|\mathbf{y} - \mathbf{x}_0\|$, de sorte que $f(\mathbf{y}) > f(\mathbf{x}_0)$ dès que $\|\mathbf{y} - \mathbf{x}_0\| > 2\|\nabla f(\mathbf{x}_0)\|/\mu$. L'ensemble de sous-niveau $\{\mathbf{y} : f(\mathbf{y}) \le f(\mathbf{x}_0)\}$ est donc borné, et la continuité de $f$ garantit qu'il est fermé. Toute fonction continue sur un ensemble fermé borné non vide y atteint son minimum, et le minimum sur cet ensemble de sous-niveau est automatiquement le minimum global sur $\mathbb{R}^d$. $\blacksquare$

<!--en:53e948e4-->
Les hypothèses techniques portant sur $C$ et sur la continuité ne font qu'écarter des fonctions pathologiques sautant brusquement vers le haut au bord de leur domaine, qui ne se rencontrent jamais parmi les pertes de ce livre. En revanche, l'absence de minimiseur de $e^x$ se manifeste bel et bien en apprentissage automatique : l'exercice :exref:`ex_mdl-convexity-minimizer-existence` la relie directement à la régression logistique sur des données linéairement séparables.

<!--en:268ca032-->
### Vitesses de convergence

<!--en:ff0caaf1-->
La convexité nous indique *où* s'arrête la descente de gradient, mais non *à quelle vitesse* elle y parvient, et en matière de vitesse la simple convexité promet étonnamment peu. Comparons $f(x) = x^2$ et $f(x) = x^4$ : toutes deux sont strictement convexes avec pour unique minimiseur $0$, mais seule $x^2$ est fortement convexe. Exécutons exactement la même boucle de descente de gradient ($\eta = \tfrac18$, en partant de $x_0 = 1$) sur ces deux fonctions pendant $10^4$ pas et observons l'écart de comportement.

<!--en:b0ddb527-->
Le contraste est saisissant. Sur $x^2$, chaque pas multiplie l'itéré par le facteur constant $1 - 2\eta = 0.75$, le faisant passer sous $10^{-6}$ en seulement $49$ pas ; la perte sort presque aussitôt par le bas du graphique. Sur $x^4$, au contraire, chaque pas multiplie $x_k$ par $1 - 4\eta x_k^2$, facteur de contraction qui se rapproche inexorablement de $1$ à mesure que l'itéré aborde la vallée plate en $0$. Les produits affichés $x_k\sqrt{k}$ se stabilisent près de $1$, montrant que $x_k$ ne décroît que comme $1/\sqrt{k}$ et vaut encore $0.01$ après $10{,}000$ pas. En échelle log–log, l'écart de perte $x_k^4$ trace par conséquent une droite de pente $-2$. La stricte convexité écarte les minimiseurs multiples, mais ne saurait garantir une convergence rapide ; une vitesse géométrique exige $\mu > 0$.

<!--en:ccc25186-->
Les deux propositions suivantes donnent à ce contraste une portée tout à fait générale : toute fonction convexe au sens fort et lisse converge géométriquement à l'image de $x^2$, tandis qu'en l'absence de $\mu > 0$ seule une décroissance en $O(1/k)$ est garantie. Les deux démonstrations partent du **lemme de descente** de la :numref:`subsec_mdl-gd-smoothness` : pour une fonction $L$-lisse $f$ et le pas de gradient $\mathbf{x}_{k+1} = \mathbf{x}_k - \tfrac1L\nabla f(\mathbf{x}_k)$,

<!--en:cd59d500-->
Chaque pas abaisse l'objectif d'au moins $\|\nabla f(\mathbf{x}_k)\|^2/(2L)$. Sur une fonction non convexe générale, cela prouve seulement que le gradient tend vers zéro. La convexité fournit le chaînon manquant entre le gradient et l'écart de sous-optimalité : tant que $f(\mathbf{x}_k) - f^\star$ demeure grand, le gradient est nécessairement assez grand pour continuer à progresser, empêchant les itérés de stagner loin de l'optimum.

<!--en:acabd28d-->
**Proposition (descente de gradient sur les fonctions convexes lisses).** *Soit $f$ une fonction convexe et $L$-lisse admettant un minimiseur $\mathbf{x}^\star$. La descente de gradient de pas $\eta = 1/L$ vérifie, pour tout $k \ge 1$,*

<!--en:c746bd44-->
Ainsi, l'écart de perte décroît au moins aussi vite que $1/k$, à proportion de la constante de régularité et du carré de la distance initiale au minimiseur. Pour fixer les ordres de grandeur, si $L = 1$ et $\|\mathbf{x}_0 - \mathbf{x}^\star\| = 10$, la borne vaut $50/k$, garantissant un écart inférieur à $10^{-2}$ en $5{,}000$ pas.

<!--en:ede5f310-->
**Démonstration.** Combinons le lemme de descente et la condition du premier ordre de l':eqref:`eq_mdl-opt-first-order` évaluée en $\mathbf{x}_k$ vers l'optimum, $f(\mathbf{x}_k) - f(\mathbf{x}^\star) \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$ :

<!--en:1bda333e-->
Vient alors l'étape décisive : mettons sous forme canonique le membre de droite afin de le transformer en la différence de deux carrés de distances à $\mathbf{x}^\star$,

<!--en:357c2142-->
Remarquons que la seconde norme n'est autre que $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2$. En sommant sur $j = 0, \ldots, k - 1$, le membre de droite se télescope proprement :

<!--en:7528e2f5-->
Comme le lemme de descente garantit que $f(\mathbf{x}_j)$ est décroissante, le dernier terme $f(\mathbf{x}_k) - f(\mathbf{x}^\star)$ est le plus petit de la somme, de sorte que $k\left(f(\mathbf{x}_k) - f(\mathbf{x}^\star)\right)$ est majoré par la somme totale. Diviser par $k$ donne l':eqref:`eq_mdl-opt-rate-convex`. $\blacksquare$

<!--en:c6a596ad-->
Deux traits de cette démonstration méritent d'être soulignés. Premièrement, la dimension $d$ n'y apparaît jamais : un modèle comptant un milliard de poids mais doté de la même constante $L$ et de la même distance initiale bénéficie très exactement de la même garantie dans le pire cas. Deuxièmement, avant sommation, le membre de gauche de l'inégalité par pas est positif, $f(\mathbf{x}_{k+1}) - f^\star \ge 0$, ce qui impose $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \|\mathbf{x}_k - \mathbf{x}^\star\|$ : chaque pas rapproche monotonement l'itéré de chacun des minimiseurs.

<!--en:1cab575b-->
L'ajout de la forte convexité transforme cette décroissance en $1/k$ en une convergence géométrique.

<!--en:0dbd6b5d-->
**Proposition (vitesse linéaire sous forte convexité).** *Soit $f$ une fonction $\mu$-fortement convexe et $L$-lisse, de minimiseur $\mathbf{x}^\star$. La descente de gradient de pas $\eta = 1/L$ vérifie*

<!--en:01106eb8-->
Autrement dit, chaque itération retranche au moins une fraction $\mu/L = 1/\kappa$ de l'écart de perte restant.

<!--en:3e2f2a65-->
**Démonstration.** La preuve se découpe en deux courtes étapes. D'abord, la forte convexité minore le carré de la norme du gradient en fonction de l'écart de sous-optimalité. Minimisons par rapport à $\mathbf{y}$ les deux membres de l':eqref:`eq_mdl-opt-strong-convexity` : le membre de gauche atteint son minimum $f(\mathbf{x}^\star)$, tandis que le membre de droite est une simple forme quadratique en $\mathbf{y}$ minimisée en $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$, où elle vaut $f(\mathbf{x}) - \tfrac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2$. En réarrangeant, nous obtenons

<!--en:98fe0429-->
Ensuite, reportons directement l':eqref:`eq_mdl-opt-pl` dans le lemme de descente :

<!--en:99bbb3a5-->
Appliquer cette contraction $k$ fois achève la démonstration. $\blacksquare$

<!--en:d5ce0f53-->
Examinons attentivement la seconde moitié de cette démonstration : elle n'a plus fait appel à la convexité, mais uniquement à l'inégalité de l':eqref:`eq_mdl-opt-pl`. Nous reviendrons sur ce fait remarquable dans la :numref:`subsec_mdl-beyond-convexity`. Mesurons également l'immense gain de vitesse par rapport au cas non fortement convexe : atteindre une précision relative $\epsilon$ ne demande plus qu'environ $\kappa \log(1/\epsilon)$ pas au lieu de $O(1/\epsilon)$. Sur notre forme quadratique fil conducteur avec $\kappa = 10^3$, gagner six chiffres de précision, soit $(1 - 10^{-3})^k \le 10^{-6}$, prend environ $13{,}800$ pas selon cette borne.

<!--en:b382bfd5-->
À quel point l':eqref:`eq_mdl-opt-rate-strong` est-elle serrée en pratique ? Mesurons-la sur un problème de moindres carrés dont la hessienne $\mathbf{X}^\top\mathbf{X}$ a par construction pour valeurs propres $1$ et $10$ ($\mu = 1$, $L = 10$, $\kappa = 10$). Nous exécutons la descente de gradient de pas $\eta = 1/L$ et suivons le rapport réel par pas entre écarts de perte successifs, $(f(\mathbf{w}_{k+1}) - f^\star)/(f(\mathbf{w}_k) - f^\star)$.

<!--en:5bc5eb4b-->
Notre borne promet un facteur de contraction de $0.9$ par pas, et pourtant, dès le deuxième pas, le rapport mesuré vaut $0.81$, c'est-à-dire $(1 - \mu/L)^2$. (Le tout premier rapport dépend de la direction initiale aléatoire et varie d'une exécution à l'autre.) Examiner la mise à jour dans la base de vecteurs propres de $\mathbf{X}^\top\mathbf{X}$ explique ce qu'il s'est produit. Pour $\eta = 1/L$, le premier pas multiplie la composante propre raide de $\mathbf{w} - \mathbf{w}^\star$ par $1 - L/L = 0$, l'annulant purement et simplement. En dimension deux, seule subsiste la composante lente ; sa distance à $\mathbf{w}^\star$ se contracte d'un facteur $1 - \mu/L$ par pas, si bien que l'écart de perte, quadratique en cette distance, se contracte d'un facteur $(1 - \mu/L)^2$. En dimension supérieure, le rapport remonte vers $(1 - \mu/L)^2$ à mesure que les composantes propres plus rapides s'éteignent.

<!--en:98c55b1d-->
Notre courte démonstration a cédé un carré sur le facteur de contraction. Une analyse plus fine établit que la descente de gradient de pas $\eta = 1/L$ contracte en réalité $f - f^\star$ d'un facteur $(1 - \mu/L)^2$ par pas sur *toute* fonction convexe au sens $\mu$-fort et $L$-lisse :cite:`Taylor.Hendrickx.Glineur.2018`, le cas d'égalité étant atteint par les formes quadratiques ; l'exercice :exref:`ex_mdl-convexity-distance-contraction` démontre la borne très proche $\kappa(1 - \mu/L)^{2k}$. Pour revenir à notre forme quadratique de conditionnement $\kappa = 10^3$, gagner six chiffres de précision sur l'écart de perte (trois chiffres sur la distance au minimiseur) coûte environ $13{,}800$ pas d'après notre borne élémentaire, environ $6{,}900$ pas au taux réel $(1 - \mu/L)^2$, et moitié moins encore, soit $3{,}454$ pas, au pas fixe optimal $\eta = 2/(\mu + L)$. C'est la moitié des $6{,}908$ pas dénombrés dans la :numref:`sec_mdl-gradient-based-optimization` à ce même pas pour gagner six chiffres sur la distance. Un premier facteur deux provenait du relâchement de notre démonstration, et le second du doublement du pas.

<!--en:f4bde6c4-->
## Reconnaître la convexité

<!--en:83281031-->
L'optimalité globale et des vitesses de convergence nettes ne sont utiles que si nous savons déterminer au préalable si une fonction de perte donnée est convexe. Calculer des hessiennes à la main devient vite fastidieux (et échoue complètement aux points anguleux), si bien qu'en pratique nous vérifions rarement la convexité à partir de zéro. Nous reconnaissons plutôt les objectifs convexes en les assemblant à partir de briques élémentaires convexes.

<!--en:3cd93f17-->
### Règles de stabilité des fonctions convexes

<!--en:28eb4318-->
Quatre opérations élémentaires préservent la convexité, et presque toutes les pertes convexes de l'apprentissage automatique se construisent à partir d'atomes convexes de base à l'aide de ces quatre seules règles.

<!--en:332dc3eb-->
1. **Sommes pondérées à coefficients positifs.** Si $f_1, \ldots, f_m$ sont convexes et $w_i \ge 0$, alors $\sum_i w_i f_i$ est convexe : il suffit de multiplier l'inégalité de la corde de chaque $f_i$ par $w_i$ et d'additionner. En particulier, moyenner une perte convexe par exemple sur un jeu d'entraînement produit toujours un objectif convexe.

<!--en:892140b2-->
2. **Pré-composition par une application affine.** Si $f$ est convexe, il en va de même de $\mathbf{x} \mapsto f(\mathbf{A}\mathbf{x} + \mathbf{b})$ : une application affine envoie le segment joignant $\mathbf{x}$ et $\mathbf{y}$ sur le segment joignant leurs images avec exactement le même poids $\theta$, de sorte que l'inégalité de la corde se transporte directement. En conséquence, toute perte convexe par rapport aux *prédictions* d'un modèle est automatiquement convexe par rapport aux *poids d'un modèle linéaire* produisant ces prédictions.

<!--en:d752cea1-->
3. **Maximum et supremum ponctuels.** Si chaque $f_i$ est convexe, alors $\max_i f_i$ l'est aussi. La démonstration la plus rapide passe par les épigraphes : l'épigraphe d'un maximum ponctuel est l'intersection des épigraphes individuels, et toute intersection d'ensembles convexes est convexe. Par suite, l'enveloppe supérieure de n'importe quelle famille de fonctions affines est convexe, quelle que soit la taille de cette famille.

<!--en:f0dfff30-->
4. **Composition monotone.** Si $g$ est convexe et si $h$ est à la fois convexe *et croissante*, alors la composée $h \circ g$ est convexe. Deux lignes suffisent à le démontrer :

   $$
   h\bigl(g(\theta\mathbf{x} + (1-\theta)\mathbf{y})\bigr)
   \;\le\; h\bigl(\theta g(\mathbf{x}) + (1-\theta) g(\mathbf{y})\bigr)
   \;\le\; \theta\, h(g(\mathbf{x})) + (1-\theta)\, h(g(\mathbf{y})),
   $$

   où la première inégalité utilise la convexité de $g$ jointe à la croissance de $h$, et la seconde la convexité de $h$. N'oubliez pas l'hypothèse de croissance sur $h$ : $h(t) = t^2$ est convexe mais non croissante, et la composer avec la fonction convexe $g(x) = x^2 - 1$ engendre le double puits non convexe $(x^2 - 1)^2$ (qui devient $\phi$ après ajout de $x/2$).

<!--en:90e53495-->
Ces quatre règles certifient d'un seul coup presque toutes les pertes convexes usuelles. La perte charnière $\max(0, 1 - y\,\mathbf{w}^\top\mathbf{x})$ est le maximum de deux fonctions affines de $\mathbf{w}$ (règles 3 et 2). La norme $\ell_1$, $\|\mathbf{w}\|_1 = \sum_i \max(w_i, -w_i)$, est une somme de maximums de fonctions affines (règles 1, 3 et 2). La perte logistique $\log(1 + e^{-y\,\mathbf{w}^\top\mathbf{x}})$ part de la fonction scalaire $t \mapsto \log(1 + e^t)$, convexe car sa dérivée seconde $e^t/(1 + e^t)^2$ est strictement positive, pré-composée par une application affine (règle 2) puis sommée sur les exemples d'entraînement (règle 1). Ajouter la pénalité ridge $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ à l'une quelconque de ces pertes produit un objectif fortement convexe. Notons toutefois que la règle 3 ne transmet pas automatiquement la forte convexité : $\max(x^2, 1 - x)$ est convexe, mais coïncide avec la droite affine sans courbure $1 - x$ sur tout l'intervalle $(-1.618, 0.618)$ compris entre les deux racines de $x^2 = 1 - x$, de sorte qu'elle n'est pas fortement convexe.

<!--en:08fc6ea5-->
Observons ce qui brille par son absence dans cette liste : la composition avec une application interne qui n'est ni affine ni convexe. Un réseau de neurones à deux couches $\mathbf{W}_2\,\mathrm{relu}(\mathbf{W}_1\mathbf{x})$ est précisément une telle composée en ses poids, et c'est très exactement là que la convexité se rompt (:numref:`subsec_mdl-beyond-convexity`).

<!--en:1c77ea07-->
### Log-somme-exp et covariance du softmax

<!--en:97aa70eb-->
Une perte fondamentale échappe de peu aux quatre règles précédentes : la fonction log-somme-exp $\mathrm{lse}(\mathbf{x}) = \log \sum_{i=1}^d e^{x_i}$, au cœur de toute perte d'entropie croisée avec softmax. Géométriquement, $\mathrm{lse}(\mathbf{x})$ est une approximation supérieure lisse de $\max_i x_i$ qui ne la dépasse jamais de plus de $\log d$. Plutôt que de chercher à la faire entrer de force dans les règles de composition, nous pouvons certifier directement sa convexité grâce à sa hessienne, laquelle possède une interprétation probabiliste remarquablement limpide.

<!--en:433510e8-->
**Proposition (la fonction log-somme-exp est convexe).** *La hessienne de $\mathrm{lse}$ en $\mathbf{x}$ vaut*

<!--en:b75a86fd-->
*qui est la matrice de covariance de l'encodage à un seul élément non nul d'une classe tirée selon $\mathbf{s}$. Toute matrice de covariance étant semi-définie positive, $\mathrm{lse}$ est convexe.*

<!--en:b7f541a3-->
**Démonstration.** Une première dérivation donne $\partial\, \mathrm{lse} / \partial x_i = e^{x_i} / \sum_k e^{x_k} = s_i$, de sorte que le gradient de $\mathrm{lse}$ est simplement le vecteur softmax $\mathbf{s}$. Dériver une seconde fois $s_i = e^{x_i}/\sum_k e^{x_k}$ par la règle du quotient fournit

<!--en:ec5af53f-->
qui est l'élément $(i, j)$ de $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ (la même jacobienne du softmax établie dans la :numref:`sec_mdl-matrix-calculus`). Soient maintenant $Y$ un indice de classe aléatoire tiré avec les probabilités $P(Y = i) = s_i$ et $\mathbf{e}_Y$ son vecteur indicateur. Alors $\mathbb{E}[\mathbf{e}_Y] = \mathbf{s}$ et $\mathbb{E}[\mathbf{e}_Y \mathbf{e}_Y^\top] = \mathrm{diag}(\mathbf{s})$, si bien que la hessienne s'identifie littéralement à $\textrm{Cov}(\mathbf{e}_Y) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$. Toute matrice de covariance est semi-définie positive ; explicitement, pour toute direction $\mathbf{v}$,

<!--en:ec06593b-->
Autrement dit, la courbure de log-somme-exp suivant une direction $\mathbf{v}$ n'est autre que la variance de la coordonnée $v_Y$ sous la loi softmax.

<!--en:5658f425-->
Trois conséquences pratiques découlent aussitôt de cette formule. Premièrement, la perte d'entropie croisée vue comme fonction des logits, $\ell(\mathbf{z}) = \mathrm{lse}(\mathbf{z}) - z_y$ pour la vraie classe $y$, est la fonction log-somme-exp diminuée d'un terme linéaire, donc elle est convexe. Deuxièmement, la régression softmax (:numref:`sec_softmax`) injecte des logits affines $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ dans $\ell(\mathbf{z})$ : d'après la règle 2, la perte est donc convexe par rapport aux poids, et entraîner un classifieur linéaire sur des caractéristiques fixées est toujours un problème convexe. Troisièmement, la formule de variance prédit immédiatement une valeur propre *nulle* suivant le vecteur constant $\mathbf{1}$, puisque $\textrm{Var}(v_Y) = 0$ dès que tous les éléments $v_i$ sont égaux. Cette direction plate traduit l'invariance par translation $\mathrm{lse}(\mathbf{x} + c\mathbf{1}) = \mathrm{lse}(\mathbf{x}) + c$ qui rend possible l'évaluation numériquement stable du softmax. Cette même jacobienne $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ gouverne également la passe arrière de chaque tête d'attention, dont les poids d'attention sont le softmax des scores requête–clé (:numref:`sec_attention-scoring-functions`).

<!--en:c0f7d4e9-->
Jusqu'où la courbure de log-somme-exp peut-elle monter ? Comme le démontre l'exercice :exref:`ex_mdl-convexity-smoothing-maximum`, aucune valeur propre de sa hessienne ne dépasse jamais $\tfrac12$, quels que soient les logits, de sorte que $\tfrac12$ constitue une constante globale de régularité. Où ce plafond est-il approché, et quelle est la courbure de la perte pour des logits typiques ? Ci-dessous, nous tirons $10{,}000$ vecteurs aléatoires de logits à six classes, les multiplions par un facteur d'échelle $c$, et relevons à la fois la plus grande valeur propre de la hessienne sur l'ensemble des tirages et la médiane.

<!--en:bd729257-->
Comme prévu, la plus grande valeur propre ne dépasse jamais $\tfrac12$, confirmant que l'entropie croisée avec softmax est $\tfrac12$-lisse par rapport aux logits à toute température. Lorsque les logits sont petits ($c = 0.1$), le softmax est presque uniforme sur les six classes et la courbure se maintient juste au-dessus de $\tfrac16$. Aux échelles intermédiaires, la courbure typique culmine avec une médiane proche de $0.3$. En revanche, lorsqu'on augmente davantage $c$, un clivage apparaît : un tirage typique devient très tranché (presque concentré sur une seule classe), si bien que sa courbure médiane s'effondre vers zéro ; la perte est presque complètement plate autour d'une prédiction sûre d'elle. Parallèlement, le *maximum* sur les $10{,}000$ tirages grimpe vers $\tfrac12$, porté par les rares tirages où les deux plus grands logits sont presque ex æquo et où le softmax partage équitablement sa masse entre deux classes.

<!--en:b5b089fc-->
## Au-delà de la convexité

<!--en:d7a42409-->
Les réseaux de neurones profonds n'ont pas de paysages de perte convexes. Dans cette dernière sous-section, nous montrons pourquoi à l'aide de deux simples poids scalaires, identifions la condition plus faible qui préserve la vitesse de convergence linéaire de la descente de gradient sans convexité, et demandons comment un optimiseur sélectionne une solution particulière lorsqu'il existe une infinité de minimiseurs globaux.

<!--en:c66d598f-->
### Réseaux non convexes

<!--en:6a58ade7-->
Considérons $f(a, b) = (ab - 1)^2$ : un modèle linéaire à deux poids scalaires empilés en série sous une perte quadratique, autrement dit le réseau « profond » le plus simple qui soit. Comme le montre la :numref:`fig_mdl-opt-factored-model`, ses minimiseurs globaux forment l'hyperbole $\{ab = 1\}$. Or nous avons démontré dans la :numref:`subsec_mdl-why-convexity-matters` que l'ensemble des minimiseurs de toute fonction convexe est nécessairement convexe, tandis qu'une hyperbole ne l'est manifestement pas : le milieu des deux minimiseurs $(1, 1)$ et $(-1, -1)$ est l'origine $(0, 0)$, où $f(0, 0) = 1$ se situe bien au-dessus de la valeur minimale $0$. L'origine est un point stationnaire et non un minimum : sa hessienne $\nabla^2 f(0, 0)$ a pour valeurs propres $\pm 2$, ce qui en fait un point selle.

<!--en:e46f10de-->
![Le modèle à deux poids $(ab-1)^2$. Ses minimiseurs forment l'hyperbole $ab=1$, qui n'est pas convexe : le milieu de $(1,1)$ et $(-1,-1)$ est l'origine, où $f=1$ et où la hessienne a pour valeurs propres $\pm2$.](../img/mdl-opt-factored-model.svg)

<!--en:90b1a8e7-->
Les réseaux de neurones réels perdent la convexité pour une raison structurelle très proche. Permuter les unités cachées d'une couche quelconque, conjointement avec leurs poids entrants et sortants, laisse inchangée la fonction entrée–sortie calculée par le réseau, de sorte que chaque minimiseur s'accompagne automatiquement d'une multitude de copies symétriques disséminées dans l'espace des paramètres. Génériquement, ces copies sont distinctes, et prendre la moyenne de deux d'entre elles altère la fonction représentée et accroît la perte, tout comme la moyenne de $(1, 1)$ et $(-1, -1)$ tombait sur le point selle à l'origine. Un ensemble de minimiseurs contenant des points distincts sans contenir leurs milieux ne saurait appartenir à un objectif convexe.

<!--en:d0bed95d-->
Même un minuscule réseau à deux unités ReLU manifeste déjà ce phénomène. Le vecteur de paramètres $(w_1, v_1, w_2, v_2) = (1, 1, -1, 1)$ dans $v_1\,\mathrm{relu}(w_1 x) + v_2\,\mathrm{relu}(w_2 x)$ calcule $|x|$, et échanger les deux unités calcule $|x|$ à l'identique. Pourtant, prendre la moyenne de ces deux vecteurs de paramètres annule les poids d'entrée et écrase le réseau sur la fonction identiquement nulle.

<!--en:5593b62f-->
### La condition de Polyak–Łojasiewicz

<!--en:7fdb4db3-->
Rappelez-vous le fonctionnement de notre démonstration de la convergence linéaire sous forte convexité : elle n'utilisait la convexité *qu'à* la première étape, pour établir l':eqref:`eq_mdl-opt-pl`, tandis que la seconde étape n'y faisait plus aucun appel. Cette inégalité intermédiaire porte un nom propre. Une fonction $f$ de borne inférieure $f^\star$ vérifie l'**inégalité de Polyak–Łojasiewicz (PL)** de constante $\mu > 0$ si $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\,(f(\mathbf{x}) - f^\star)$ pour tout $\mathbf{x}$, condition introduite indépendamment par Polyak et Łojasiewicz en 1963 :cite:`Polyak.1963,Lojasiewicz.1963`. Intuitivement, elle exprime que le gradient ne peut être petit que là où la perte est déjà proche de l'optimum.

<!--en:de626095-->
**Proposition (vitesse linéaire sous la condition PL).** *Soit $f$ une fonction $L$-lisse, minorée de borne inférieure $f^\star = \inf f$, et vérifiant l'inégalité PL de constante $\mu$. Alors la descente de gradient de pas $\eta = 1/L$ vérifie $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k\,(f(\mathbf{x}_0) - f^\star)$.*

<!--en:a470dc02-->
**Démonstration.** Il suffit de reprendre mot pour mot la seconde moitié de la démonstration sous forte convexité : combiner le lemme de descente avec l'inégalité PL donne $f(\mathbf{x}_{k+1}) - f^\star \le (1 - \mu/L)(f(\mathbf{x}_k) - f^\star)$ :cite:`Karimi.Nutini.Schmidt.2016`, et itérer $k$ fois achève la preuve. $\blacksquare$

<!--en:48619841-->
Ce qui rend la condition PL si séduisante, c'est l'ampleur de la non-convexité qu'elle tolère. Une fonction PL peut présenter de multiples minimiseurs, des variétés entières de minimiseurs plats et des régions de courbure négative. Deux exigences restent toutefois non négociables : tout point stationnaire doit être un minimiseur global (puisque $\nabla f(\mathbf{x}) = \mathbf{0}$ force $f(\mathbf{x}) = f^\star$), *et* $f - f^\star$ doit croître au moins quadratiquement lorsqu'on s'éloigne de l'ensemble des minimiseurs. La quartique $x^4$ illustre l'importance de cette seconde exigence : elle ne possède qu'un seul point stationnaire, son minimum global, mais viole la condition PL car $\tfrac12 f'(x)^2 = 8x^6$ ne peut demeurer supérieur à $\mu x^4$ lorsque $x \to 0$, quel que soit $\mu > 0$. C'est précisément pour cette raison que la descente de gradient rampait sur $x^4$ dans la :numref:`subsec_mdl-convergence-rates`. En bref, la forte convexité implique la condition PL (comme nous l'avons démontré plus haut), mais la réciproque est fausse.

<!--en:6c7efbd6-->
L'exemple classique de fonction PL non convexe est $f(x) = x^2 + 3\sin^2 x$, dont la dérivée seconde $2 + 6\cos 2x$ plonge jusqu'à $-4$ et culmine en $L = 8$. Estimons numériquement sa constante PL sur $[-5, 5]$ et exécutons la descente de gradient à partir de $x_0 = 4.5$ avec le pas $\eta = \tfrac1{16} = 1/(2L)$. (Nous choisissons $1/(2L)$ plutôt que $1/L$ parce qu'en $\eta = 1/L$ le facteur de contraction local $1 - f''(0)\,\eta$ s'annule à l'origine, masquant le régime asymptotique.) En $\eta = 1/(2L)$, le majorant quadratique garantit une diminution par pas de $\tfrac{3}{8L} f'(x_k)^2$, que l'inégalité PL convertit en le facteur de contraction $1 - \tfrac{3\mu}{4L}$.

<!--en:efad8e5b-->
La constante PL sur $[-5, 5]$ vaut $\mu \approx 0.1755$, tandis que le minimum de $f''$ vaut $-4$ : la fonction est bien non convexe tout en vérifiant PL. Cette fenêtre suffit, car en dehors d'elle le rapport $\tfrac12 f'(x)^2 / f(x)$ reste largement supérieur à cette valeur et tend vers $2$ lorsque $|x| \to \infty$ ; l'exercice :exref:`ex_mdl-convexity-show-that-polyak-ojasiewicz` démontre cette borne.

<!--en:cb1e8a8a-->
Avec cette valeur de $\mu$, le facteur garanti est d'environ $0.98$ par pas. Le plus grand rapport mesuré, environ $0.978$, provient de $x \approx 2.2$, là où $\tfrac12 f'(x)^2/f(x)$ atteint son minimum $\mu$ : en ce point, la garantie est donc presque exacte. Au voisinage du minimiseur, le rapport se stabilise à $0.25$. Cette limite provient de l'approximation quadratique locale : au voisinage de $0$, $f \approx \tfrac12 f''(0)\,x^2$ avec $f''(0) = 8$, chaque pas multiplie $x$ par $1 - 8/16 = \tfrac12$, et l'écart de perte, quadratique en $x$, par $\tfrac14$.

<!--en:a3c12568-->
La condition PL peut aussi n'être vérifiée que sur une partie de l'espace. Pour $(ab - 1)^2$, le gradient satisfait $\tfrac12\|\nabla f\|^2 = 2(a^2 + b^2) f$, de sorte que la condition PL a lieu avec la constante $2r^2$ sur la région $\{a^2 + b^2 \ge r^2\}$, mais sans aucune constante valide près du point selle à l'origine. Les analyses des réseaux larges établissent de telles inégalités PL locales au voisinage des solutions interpolantes :cite:`Liu.Zhu.Belkin.2022`, ce qui fournit une vitesse de convergence pour la perte d'entraînement sans rien affirmer quant à la généralisation.

<!--en:f10c4872-->
### Biais implicite

<!--en:df0273ff-->
Lorsqu'une perte admet de nombreux minimiseurs globaux, qu'elle soit convexe ou non, c'est l'optimiseur qui détermine lequel il atteint : il présente un **biais implicite**. En apprentissage profond, ce phénomène n'a rien d'anecdotique. Un réseau comptant plus de poids que d'exemples d'entraînement peut ajuster ses données de multiples façons, toutes associées à la même perte d'entraînement mais produisant des prédictions différentes ailleurs, si bien que le choix parmi elles gouverne la généralisation du modèle. Le cas le plus simple est celui des moindres carrés sous-déterminés, avec moins d'exemples que de poids et une matrice $\mathbf{X}$ de plein rang ligne. Chaque gradient $\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ appartient au sous-espace engendré par les lignes de $\mathbf{X}$, de sorte que les itérés partis de $\mathbf{w}_0 = \mathbf{0}$ ne le quittent jamais. La limite est par conséquent l'unique solution interpolante appartenant à cet espace des lignes, à savoir l'interpolant *de norme minimale* que calcule la pseudo-inverse (exercice :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent` de la :numref:`sec_mdl-svd-low-rank`). Pour la régression logistique sur des données séparables, la perte n'admet aucun minimiseur fini, et pourtant la direction des itérés converge vers le séparateur à marge maximale, solution de la machine à vecteurs de support à marge rigide :cite:`Soudry.Hoffer.Nacson.ea.2018` (exercice :exref:`ex_mdl-convexity-max-margin-bias`). Le minimiseur sélectionné dépend du modèle, de la perte, du point initial et de la règle de mise à jour. Un préconditionneur diagonal fixe $\mathbf{D}$, par exemple, conduit à l'interpolant qui minimise $\mathbf{w}^\top\mathbf{D}^{-1}\mathbf{w}$ au lieu de $\|\mathbf{w}\|^2$ (exercice :exref:`ex_mdl-convexity-implicit-bias-verified`), si bien que les pas par coordonnée d'Adam (:numref:`sec_adam`) n'ont aucune raison de sélectionner la même solution que la descente de gradient.

<!--en:4557e09f-->
Tous les résultats de cette section supposent des gradients exacts et des poids libres de parcourir $\mathbb{R}^d$ tout entier. L'entraînement réel recourt à des gradients sur mini-lots qui ne sont justes qu'en moyenne (:numref:`sec_mdl-stochastic-gradient-methods`), et un vecteur de poids confiné à une boule, un simplexe ou un demi-espace requiert les projections et les multiplicateurs de la :numref:`sec_mdl-constrained-optimization-duality`.

<!--en:30ac03ff-->
## Résumé

<!--en:3b1d6e3c-->
Une fonction convexe se situe au-dessous de ses cordes. Pour les fonctions différentiables, cela équivaut à se situer au-dessus de chacune de leurs tangentes, et pour les fonctions deux fois différentiables, à avoir une hessienne semi-définie positive ; en un point anguleux, un sous-gradient prend le relais du gradient. Comme un seul gradient minore la fonction partout, tout point stationnaire est un minimiseur global, et le lemme de descente se traduit en vitesses globales de convergence pour la descente de gradient : $L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$ pour une fonction convexe lisse $f$, et un facteur $1 - \mu/L$ par pas sous forte convexité, soit environ $\kappa\log(1/\epsilon)$ pas. L'inégalité de Jensen est l'inégalité de la corde appliquée aux espérances et entraîne $D_{\textrm{KL}} \ge 0$. Quatre règles de stabilité certifient la perte charnière, la norme $\ell_1$ et la perte logistique ; la fonction log-somme-exp, et avec elle l'entropie croisée avec softmax, est convexe parce que sa hessienne est une matrice de covariance. Les fonctions de perte des réseaux de neurones sont génériquement non convexes. Là où une inégalité PL est satisfaite, la convergence linéaire subsiste sans convexité, et parmi de multiples minimiseurs la dynamique de l'optimiseur en sélectionne un.

<!--en:2294243a-->
## Exercices

<!--en:f452c86c-->
1. **Sous-différentiels de normes et de maximums.** Calculez chaque sous-différentiel à partir de la définition de l':eqref:`eq_mdl-opt-subgradient`.
    1. Calculez $\partial \|\mathbf{x}\|_2$ en tout $\mathbf{x} \in \mathbb{R}^d$, y compris en $\mathbf{x} = \mathbf{0}$.
    1. Soit $f(\mathbf{x}) = \max_i x_i$, et soit $\mathcal{A}(\mathbf{x}) = \{i : x_i = f(\mathbf{x})\}$ l'ensemble de ses coordonnées actives. Montrez que $\partial f(\mathbf{x})$ est l'enveloppe convexe de $\{\mathbf{e}_i : i \in \mathcal{A}(\mathbf{x})\}$. La rétropropagation à travers un max-pooling transmet le gradient entrant à une seule entrée maximale : elle utilise donc un unique sommet $\mathbf{e}_i$ de cette enveloppe. Supposez que deux entrées ou plus soient ex æquo. Montrez qu'un petit pas suivant $-\mathbf{e}_i$ ne fait pas décroître $f$. Pour quels $\mathbf{g} \in \partial f(\mathbf{x})$ le vecteur $-\mathbf{g}$ est-il une direction de descente, et lequel d'entre eux rend la dérivée directionnelle de $f$ suivant $-\mathbf{g}/\|\mathbf{g}\|$ la plus négative ?
    1. Utilisez (a) et le critère d'optimalité $\mathbf{0} \in \partial(\cdot)$ pour minimiser $\lambda\|\mathbf{w}\|_2 + \tfrac12\|\mathbf{w} - \mathbf{z}\|^2$ sur $\mathbf{w} \in \mathbb{R}^d$, ce qui fournit l'opérateur proximal de $\lambda\|\cdot\|_2$. Comparez la structure des zéros de la solution à celle du seuillage doux coordonnée par coordonnée, $w_i = \mathrm{sign}(z_i)\max(|z_i| - \lambda, 0)$. Quel est l'effet de cette pénalité lorsque $\mathbf{w}$ regroupe les poids sortants d'une unité cachée ?
   :exlabel:`ex_mdl-convexity-compute-full-subdifferential-f`

<!--en:ea60ac33-->
1. **Combinaisons convexes et inégalité de Jensen.** Notez $\sum_{i=1}^N \theta_i \mathbf{x}_i$ avec $\theta_i \ge 0$ et $\sum_i \theta_i = 1$ une combinaison convexe de $N$ points.
    1. Montrez par récurrence sur $N$ qu'un ensemble convexe $C$ contient toute combinaison convexe de points de $C$. C'est l'inclusion qui complète la caractérisation de l'enveloppe convexe dans la :numref:`subsec_mdl-convex-sets`.
    1. Appliquez (a) à l'épigraphe d'une fonction convexe $f$ pour établir la forme finie de l':eqref:`eq_mdl-opt-jensen-finite` de l'inégalité de Jensen.
    1. Soit $f$ deux fois différentiable telle que $\alpha \le f'' \le \beta$ sur un intervalle contenant les valeurs d'une variable aléatoire $Z$ d'espérance $m$ et de variance $s^2$. Montrez que l'écart de Jensen $\mathbb{E}[f(Z)] - f(m)$ est compris entre $\alpha s^2/2$ et $\beta s^2/2$. Vérifiez ces bornes sur l'exemple à deux points du texte, $Z \in \{0, 2\}$ avec $f(x) = x^2$, où $\alpha = \beta = 2$. Appliquez ensuite le résultat à $f = -\log$ afin d'encadrer $\log \mathbb{E}[Z] - \mathbb{E}[\log Z]$ pour une variable $Z$ à valeurs dans $[a, b] \subset (0, \infty)$.
   :exlabel:`ex_mdl-convexity-prove-jensen-s-finite`

<!--en:79416eb2-->
1. **Existence de minimiseurs.** Soit $\ell(\mathbf{w}) = \sum_i \log\bigl(1 + e^{-y_i \mathbf{w}^\top \mathbf{x}_i}\bigr)$ la perte logistique associée à des étiquettes $y_i \in \{\pm 1\}$, et soit $\mathbf{X}$ la matrice de lignes $\mathbf{x}_i^\top$. La proposition d'unicité de la :numref:`subsec_mdl-why-convexity-matters` établit qu'une fonction convexe au sens strict admet au plus un minimiseur, et qu'une fonction convexe au sens fort et continue sur un convexe fermé non vide d'intérieur non vide en admet exactement un.
    1. Supposez qu'il existe un vecteur $\mathbf{w}$ vérifiant $y_i \mathbf{w}^\top \mathbf{x}_i > 0$ pour tout $i$, autrement dit que les données soient linéairement séparables par un hyperplan passant par l'origine. Montrez que $\inf_{\mathbf{w}} \ell(\mathbf{w}) = 0$ et que $\ell$ n'admet aucun minimiseur.
    1. Montrez que $\ell$ est strictement convexe dès que $\mathbf{X}$ est de plein rang colonne. Pourquoi cela ne contredit-il pas (a) ?
    1. Montrez que $\ell(\mathbf{w}) + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ possède exactement un minimiseur pour tout $\lambda > 0$ et pour tout jeu de données. Quelle hypothèse de la proposition d'unicité la pénalité apporte-t-elle ?
   :exlabel:`ex_mdl-convexity-minimizer-existence`

<!--en:bedbd322-->
1. **La condition PL au-delà de la convexité.** La cellule consacrée à $f(x) = x^2 + 3\sin^2 x$ mesure sa constante PL $\mu \approx 0.1755$ sur la fenêtre $[-5, 5]$.
    1. Minorez $|f'(x)|$ et majorez $f(x)$ pour $|x| \ge 5$. Déduisez-en que l'inégalité PL de l':eqref:`eq_mdl-opt-pl` est valable sur $\mathbb{R}$ tout entier avec la constante mesurée sur cette fenêtre.
    1. Soit $\mathbf{X} \in \mathbb{R}^{n \times d}$ avec $n < d$ de plein rang ligne, et posez $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$. Montrez que $f$ n'est pas fortement convexe et admet une infinité de minimiseurs, mais vérifie l'inégalité PL avec $\mu = \lambda_{\min}(\mathbf{X}\mathbf{X}^\top)$, la plus petite valeur propre de $\mathbf{X}\mathbf{X}^\top$. Quelle vitesse linéaire la descente de gradient de pas $\eta = 1/L$ atteint-elle alors, et comment $L$ est-elle reliée à $\mathbf{X}\mathbf{X}^\top$ ?
   :exlabel:`ex_mdl-convexity-show-that-polyak-ojasiewicz`

<!--en:f2de82c9-->
1. [code] **Contraction de la distance.** ● La vitesse de l':eqref:`eq_mdl-opt-rate-strong` garantit le facteur par pas $1 - \mu/L$ pour $f - f^\star$, mais la cellule de vérification mesure $(1 - \mu/L)^2$. Soit $f$ deux fois continûment différentiable vérifiant $\mu \mathbf{I} \preceq \nabla^2 f \preceq L \mathbf{I}$, et posez $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$. Deux propriétés établies dans la :numref:`sec_mdl-gradient-based-optimization` interviennent : le plafond quadratique $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$ et le pas $\eta^\star = 2/(\mu + L)$, meilleur pas fixe sur une forme quadratique.
    1. Écrivez $\nabla f(\mathbf{x}_k) = \bar{\mathbf{H}}_k (\mathbf{x}_k - \mathbf{x}^\star)$ avec $\bar{\mathbf{H}}_k = \int_0^1 \nabla^2 f\bigl(\mathbf{x}^\star + s(\mathbf{x}_k - \mathbf{x}^\star)\bigr)\,ds$. Montrez que

       $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \max\bigl(|1 - \eta\mu|,\, |1 - \eta L|\bigr)\, \|\mathbf{x}_k - \mathbf{x}^\star\|.$$

    1. Posez $\eta = 1/L$ et $\kappa = L/\mu$. Combinez (a) avec la minoration de l':eqref:`eq_mdl-opt-strong-convexity` et le plafond quadratique, tous deux évalués en $\mathbf{x}^\star$, pour prouver que $f(\mathbf{x}_k) - f^\star \le \kappa\,(1 - \mu/L)^{2k}\,(f(\mathbf{x}_0) - f^\star)$. À partir de quel rang $k$ cette borne est-elle plus forte que celle de l':eqref:`eq_mdl-opt-rate-strong` ?
    1. Prédisez la contraction par pas de $f - f^\star$ sur la matrice de conditionnement $\kappa = 10$ de la cellule de vérification au pas $\eta^\star = 2/11$. (Indication : les deux composantes suivant les vecteurs propres sont multipliées par des nombres de valeur absolue $9/11$.) Vérifiez cette prédiction en modifiant le pas dans la cellule, et expliquez pourquoi, contrairement au cas $\eta = 1/L$, le premier rapport n'a plus rien de particulier.
   :exlabel:`ex_mdl-convexity-distance-contraction`

<!--en:dd06d228-->
1. **Lissage du maximum.** ● Un maximum de fonctions affines, forme caractéristique des objectifs de type charnière ou dans le pire cas, présente un point anguleux partout où deux de ses branches coïncident. Pour une température $\tau > 0$, posez $\mathrm{lse}_\tau(\mathbf{z}) = \tau\, \mathrm{lse}(\mathbf{z}/\tau)$ pour $\mathbf{z} \in \mathbb{R}^m$. Cette technique de lissage est due à :citet:`Nesterov.2005`.
    1. Montrez que $\max_j z_j \le \mathrm{lse}(\mathbf{z}) \le \max_j z_j + \log m$, et déduisez-en que $\max_j z_j \le \mathrm{lse}_\tau(\mathbf{z}) \le \max_j z_j + \tau\log m$.
    1. Utilisez l':eqref:`eq_mdl-opt-lse-hessian` pour montrer que la plus grande valeur propre de $\nabla^2 \mathrm{lse}_\tau(\mathbf{z})$ vaut au plus $1/(2\tau)$, en majorant $\textrm{Var}(v_Y)$ par $\mathbb{E}[(v_Y - c)^2]$ pour une constante $c$ bien choisie. Cette borne est-elle atteinte ?
    1. Soient $F(\mathbf{w}) = \max_j (\mathbf{A}\mathbf{w} + \mathbf{r})_j$ et $F_\tau(\mathbf{w}) = \mathrm{lse}_\tau(\mathbf{A}\mathbf{w} + \mathbf{r})$, et supposez que $F_\tau$ possède un minimiseur à distance au plus $R$ de $\mathbf{w}_0$. Montrez à l'aide de (b) que $F_\tau$ est $L$-lisse pour $L = \|\mathbf{A}\|_2^2/(2\tau)$, et que $k$ pas de descente de gradient sur $F_\tau$ avec $\eta = 1/L$ donnent

       $$F(\mathbf{w}_k) - \min F \le \tau \log m + \frac{\|\mathbf{A}\|_2^2 R^2}{4\tau k}.$$

       Choisissez $\tau$ pour minimiser cette borne, et donnez le nombre de pas garantissant une erreur au plus $\epsilon$. Comment évolue ce nombre lorsqu'une méthode accélérée d'erreur $O(LR^2/k^2)$ remplace la descente de gradient ?
   :exlabel:`ex_mdl-convexity-smoothing-maximum`

<!--en:6f2dfe68-->
1. [code] **Biais implicite et choix de l'optimiseur.** ● L'exercice :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent` de la :numref:`sec_mdl-svd-low-rank` démontre analytiquement que la descente de gradient sur $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$, pour $\mathbf{X} \in \mathbb{R}^{n \times d}$ avec $n < d$ de plein rang ligne, initialisée en $\mathbf{w}_0 = \mathbf{0}$, demeure dans l'espace des lignes de $\mathbf{X}$ et converge vers l'interpolant de norme minimale $\mathbf{X}^+\mathbf{y}$. Ici, le point de départ reste fixé en $\mathbf{w}_0 = \mathbf{0}$ et seul l'algorithme varie. Prenez un système aléatoire $4 \times 10$, et comparez la limite atteinte par chaque méthode ainsi que sa norme à `np.linalg.pinv(X) @ y`.
    1. Exécutez la descente de gradient avec $\eta = 1/\lambda_{\max}(\mathbf{X}^\top \mathbf{X})$, et suivez la norme de la composante de $\mathbf{w}_k$ orthogonale à l'espace des lignes, calculée à l'aide du projecteur $\mathbf{I} - \mathbf{X}^+\mathbf{X}$.
    1. Le momentum de la boule lourde met à jour $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla f(\mathbf{w}_k) + \beta(\mathbf{w}_k - \mathbf{w}_{k-1})$. Montrez que ses itérés restent dans l'espace des lignes et prédisez leur limite. Vérifiez cette prédiction avec le pas de (a) et $\beta = 0.9$.
    1. Remplacez la mise à jour par le pas à préconditionnement diagonal $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\, \mathbf{D} \mathbf{X}^\top (\mathbf{X}\mathbf{w}_k - \mathbf{y})$, où $\mathbf{D}$ est une matrice diagonale fixe dont les éléments sont tirés uniformément dans $[0.1, 10]$ et $\eta = 1/\lambda_{\max}(\mathbf{D}^{1/2} \mathbf{X}^\top \mathbf{X} \mathbf{D}^{1/2})$. Utilisez le changement de variable $\mathbf{u} = \mathbf{D}^{-1/2}\mathbf{w}$ pour déterminer la limite sous forme explicite, puis vérifiez-la numériquement. La limite est-elle encore l'interpolant de norme euclidienne minimale ? Qu'est-ce que cela suggère quant au biais implicite des méthodes adaptatives telles qu'Adam (:numref:`sec_adam`), dont les pas par coordonnée agissent comme $\mathbf{D}$ ?
    1. Exécutez la descente cyclique exacte par coordonnées pendant 1000 balayages, avec $\mathbf{A} = \mathbf{X}^\top \mathbf{X}$, $\mathbf{b} = \mathbf{X}^\top \mathbf{y}$ et la mise à jour $w_j \leftarrow (b_j - \sum_{i \ne j} A_{ji} w_i)/A_{jj}$ tour à tour pour $j = 1, \ldots, d$. Vérifiez que la limite interpole les données. S'agit-il de l'interpolant de norme minimale, et quelle étape de l'argument fondé sur l'espace des lignes tombe en défaut ? Répétez l'expérience trois fois en tirant les coordonnées uniformément au hasard. La limite dépend-elle du tirage ?
   :exlabel:`ex_mdl-convexity-implicit-bias-verified`

<!--en:e208cbb4-->
1. [extended] **Biais de marge maximale de la descente de gradient.** ●● Sur des données séparées par un hyperplan passant par l'origine, la perte logistique n'admet aucun minimiseur (partie (a) de l'exercice :exref:`ex_mdl-convexity-minimizer-existence`). :citet:`Soudry.Hoffer.Nacson.ea.2018` démontrent que la descente de gradient appliquée à cette perte diverge néanmoins dans une direction bien déterminée : les itérés vérifient $\mathbf{w}_k = \hat{\mathbf{w}} \log k + \boldsymbol{\rho}_k$, avec $\boldsymbol{\rho}_k$ borné pour presque tout jeu de données, où

   $$\hat{\mathbf{w}} = \mathop{\mathrm{argmin}}_{\mathbf{w}} \|\mathbf{w}\| \quad \textrm{subject to} \quad y_i \mathbf{w}^\top \mathbf{x}_i \ge 1 \textrm{ for all } i$$

   est la solution de la SVM à marge rigide, de marge $\gamma = 1/\|\hat{\mathbf{w}}\|$. Le vecteur $\hat{\mathbf{w}}$ est caractérisé par $\hat{\mathbf{w}} = \sum_i \alpha_i y_i \mathbf{x}_i$ avec $\alpha_i \ge 0$, où $\alpha_i = 0$ sauf si $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i = 1$ ; les points réalisant l'égalité sont les vecteurs de support.
    1. Établissez heuristiquement cette direction. Remplacez la perte logistique par sa queue exponentielle $e^{-q}$ en fonction de la marge $q = y_i \mathbf{w}^\top \mathbf{x}_i$, et supposez que $\mathbf{w}_k = g(k)\,\mathbf{u} + O(1)$ avec $\|\mathbf{u}\| = 1$ et $g(k) \to \infty$. Montrez que l'opposé du gradient est asymptotiquement une combinaison à coefficients positifs des vecteurs $y_i\mathbf{x}_i$ ayant la plus petite marge $y_i \mathbf{u}^\top \mathbf{x}_i$. Déduisez-en que $\mathbf{u}$ est colinéaire et de même sens que $\hat{\mathbf{w}}$.
    1. Établissez la vitesse de croissance. En ne conservant que les vecteurs de support dans le flot de gradient $\dot{\mathbf{w}} = -\nabla \ell(\mathbf{w})$, montrez que $\dot g \approx c\, e^{-\gamma g}$ pour une constante $c > 0$, et concluez que $\|\mathbf{w}(t)\| \approx \|\hat{\mathbf{w}}\| \log t$.
    1. Prenez les vecteurs de support $\mathbf{x}_1 = (0.5, 1.5)$ et $\mathbf{x}_2 = (1.5, 0.5)$ d'étiquette $+1$, leurs opposés d'étiquette $-1$, ainsi que 12 points aléatoires, 6 par classe, vérifiant $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i > 1$ pour $\hat{\mathbf{w}} = (\tfrac12, \tfrac12)$. Soit $\mathbf{X}$ la matrice $16 \times 2$ de lignes $\mathbf{x}_i^\top$. Exécutez la descente de gradient sur la somme des pertes logistiques à partir de $\mathbf{w}_0 = \mathbf{0}$ avec $\eta = 1/\|\mathbf{X}\|_2^2$ pendant $10^6$ pas, ce qui ne prend que quelques secondes en NumPy vectorisé. Tracez, en fonction de $k$ sur un axe logarithmique, la norme $\|\mathbf{w}_k\|$, la perte d'entraînement, l'angle entre $\mathbf{w}_k$ et $\hat{\mathbf{w}}$, ainsi que l'écart de marge $\gamma - \min_i y_i \mathbf{w}_k^\top \mathbf{x}_i / \|\mathbf{w}_k\|$. Comparez la pente de $\|\mathbf{w}_k\|$ en fonction de $\log k$ au résultat de (b).
    1. L'erreur de classification sur l'entraînement s'annule dès les tout premiers pas. De quel facteur l'écart de marge et la perte d'entraînement évoluent-ils entre $k = 10^3$ et $k = 10^6$ ? Qu'implique cette comparaison quant à un arrêt de l'entraînement dès que l'erreur d'entraînement atteint zéro ?
   :exlabel:`ex_mdl-convexity-max-margin-bias`

<!--en:aee20456-->
1. **Convexité de la fonction de log-partition.** Cet exercice généralise la proposition sur log-somme-exp aux fonctions de log-partition sur lesquelles s'appuie la :numref:`sec_mdl-exponential-family`. Pour un ensemble fini $\mathcal{X}$, des poids $h(x) > 0$, des statistiques $\mathbf{T}(x) \in \mathbb{R}^p$ et des paramètres naturels $\boldsymbol{\eta} \in \mathbb{R}^p$ (qui ne désignent pas ici un pas d'apprentissage), posez $A(\boldsymbol{\eta}) = \log\sum_{x \in \mathcal{X}} h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x))$ et $p_{\boldsymbol{\eta}}(x) = h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x) - A(\boldsymbol{\eta}))$.
    1. Montrez que $\nabla A(\boldsymbol{\eta}) = \mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}]$ et $\nabla^2 A(\boldsymbol{\eta}) = \textrm{Cov}_{\boldsymbol{\eta}}[\mathbf{T}]$, l'espérance et la covariance étant prises sous $p_{\boldsymbol{\eta}}$.
    1. Déduisez-en que $A$ est convexe, et qu'elle est strictement convexe si et seulement si aucun vecteur non nul $\mathbf{v}$ ne rend $\mathbf{v}^\top\mathbf{T}(x)$ constante sur $\mathcal{X}$.
    1. Retrouvez l':eqref:`eq_mdl-opt-lse-hessian` en posant $\mathcal{X} = \{1, \ldots, d\}$, $\mathbf{T}(x) = \mathbf{e}_x$ et $h \equiv 1$, et indiquez la direction suivant laquelle $A$ est plate.
    1. Pour des observations $x_1, \ldots, x_n$ de statistique moyenne $\bar{\mathbf{T}} = \tfrac1n\sum_i \mathbf{T}(x_i)$, montrez que l'opposé de la log-vraisemblance moyenne $A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top\bar{\mathbf{T}} - \tfrac1n\sum_i \log h(x_i)$ est convexe en $\boldsymbol{\eta}$, et que tout minimiseur vérifie $\mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}] = \bar{\mathbf{T}}$ (égalisation des moments). Dans le cas softmax de (c), pourquoi n'existe-t-il aucun minimiseur lorsqu'une classe n'est jamais observée ?
   :exlabel:`ex_mdl-convexity-log-partition`

<!--en:0773990d-->
[Discussions](https://d2l.discourse.group/t/36830)

<!--en:80446db9-->
Convexité<br>**ensembles convexes · cordes, tangentes et hessiennes · sous-gradients · inégalité de Jensen · vitesses de convergence · condition PL**

<!--en:9cd731ab-->
::: {.slide title="Quand un point stationnaire est-il globalement optimal ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:fff4d3fb-->
La descente de gradient de pas $\eta = 1/L$ atteint de façon fiable un point où $\nabla f(\mathbf{x}) \approx \mathbf{0}$, et la méthode de Newton y parvient encore plus vite. Pourtant, la stationnarité locale seule ne permet pas de savoir si une vallée beaucoup plus profonde existe ailleurs :

<!--en:b07e8d6b-->
- **Expérience ($500$ départs aléatoires sur $[-1.5, 1.5]$) :** exécuter la même descente de gradient ($600$ pas, $\eta = 0.05$) sur deux fonctions 1D :
  - **Cuvette quadratique** $f(x) = (x - \tfrac12)^2$ : toutes les exécutions convergent vers l'unique minimum global $x^\star = 0.5$.
  - **Double puits incliné** $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$ : environ $46\%$ des exécutions restent piégées en $x \approx 0.93$ ($\phi \approx 0.48$), près d'une unité au-dessus du minimum global en $x \approx -1.06$ ($\phi \approx -0.52$).

<!--en:3f48f90c-->
- **La ligne de partage géométrique :** toute corde tracée entre deux points de la cuvette reste au-dessus de son graphe, tandis que les cordes enjambant la bosse centrale du double puits coupent sous la courbe.

<!--en:ad64379f-->
- **Ce qu'apporte la convexité :** sur une fonction convexe, tout hyperplan tangent minore globalement l'objectif, faisant de $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ un certificat irréfutable d'optimalité globale.

<!--en:b195e95c-->
::: {.slide title="Ensembles convexes : les segments restent dans l'ensemble"}

<!--en:a8826c43-->
[Ensembles convexes]{.kicker}

<!--en:f0dd9e3b-->
Un ensemble $C \subseteq \mathbb{R}^d$ est **convexe** si le segment de droite joignant deux points quelconques $\mathbf{x}, \mathbf{y} \in C$ demeure entièrement dans $C$ pour tout $\theta \in [0, 1]$ :

<!--en:ddf9d996-->
- **Contre-exemple non convexe :** la couronne $\{1 \le \|\mathbf{x}\|_2 \le 2\}$ contient $(\pm\tfrac32, 0)$, mais leur milieu $\mathbf{0}$ tombe dans le trou central.

<!--en:33ed726c-->
- **Trois familles fondamentales :**
  1. **Hyperplans et demi-espaces :** $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ et $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ (par linéarité).
  2. **Boules de norme :** $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ pour toute norme (par inégalité triangulaire et homogénéité).
  3. **Simplexe des probabilités :** $\Delta = \{\mathbf{p} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{p} = 1\}$.

<!--en:916d6604-->
::: {.slide title="Intersections et enveloppes convexes construisent de nouveaux ensembles"}

<!--en:a8826c43-2-->
[Ensembles convexes]{.kicker}

<!--en:b13e7b3f-->
- **Toute intersection préserve la convexité :** si chaque $C_i$ est convexe, alors $\bigcap_{i \in \mathcal{I}} C_i$ est convexe (p. ex. le simplexe $\Delta$ et le cône SDP $\mathbb{S}_+^d$).

<!--en:e99a2684-->
- **Enveloppe convexe (de l'intérieur vers l'extérieur) :** le plus petit ensemble convexe contenant $S$ est l'ensemble de toutes les combinaisons convexes :
  $$\mathrm{conv}(S) = \left\{\sum_{i=1}^m \theta_i \mathbf{x}_i : \mathbf{x}_i \in S,\; \theta_i \ge 0,\; \sum_{i=1}^m \theta_i = 1\right\}$$

<!--en:e2ff44f4-->
::: {.slide title="Critère d'ordre zéro : les cordes restent au-dessus du graphe"}

<!--en:4015f8bd-->
[Fonctions convexes]{.kicker}

<!--en:f2ee8071-->
Une fonction $f : C \to \mathbb{R}$ définie sur un ensemble convexe $C$ est **convexe** si toute corde se situe sur ou au-dessus de son graphe ($\theta \in [0, 1]$) :

<!--en:d8437643-->
- **Épigraphes :** $f$ est convexe si et seulement si $\mathrm{epi}(f) = \{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$ est un ensemble convexe.

<!--en:02ecbaff-->
- **Ensembles de sous-niveau :** tout ensemble de sous-niveau $\{\mathbf{x} : f(\mathbf{x}) \le c\}$ d'une fonction convexe est convexe (bien que la réciproque échoue pour $\sqrt{|x|}$).

<!--en:3fa07f14-->
::: {.slide title="Tout minimum local d'une fonction convexe est global"}

<!--en:b100cd5e-->
[Optimalité globale]{.kicker}

<!--en:4ac05efc-->
L'inégalité de corde d'ordre zéro exclut immédiatement les faux minimums locaux :

<!--en:b06df74f-->
- **Théorème :** si $f$ est convexe sur un ensemble convexe $C$, tout minimiseur local $\mathbf{x}^\star$ de $f$ sur $C$ est un minimiseur global.

<!--en:d36cceac-->
- **Démonstration en trois lignes :** pour tout $\mathbf{y} \in C$ et tout petit $\theta > 0$, le point $\mathbf{z}_\theta = (1 - \theta)\mathbf{x}^\star + \theta\mathbf{y}$ appartient au voisinage local où $\mathbf{x}^\star$ est minimal :
  $$f(\mathbf{x}^\star) \le f(\mathbf{z}_\theta) \le (1 - \theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y})$$

<!--en:84c3b383-->
- En retranchant $(1-\theta)f(\mathbf{x}^\star)$ et en divisant par $\theta > 0$, on obtient $f(\mathbf{x}^\star) \le f(\mathbf{y})$ pour tout $\mathbf{y} \in C$.

<!--en:20076d86-->
::: {.slide title="Bassins concurrents sur le double puits incliné"}

<!--en:b100cd5e-2-->
[Optimalité globale]{.kicker}

<!--en:f32d4238-->
Exécuter $600$ pas de descente de gradient ($\eta = 0.05$) à partir de $500$ initialisations aléatoires uniformes sur $[-1.5, 1.5]$ oppose le bassin unique de $(x - \tfrac12)^2$ aux deux bassins de $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$ :

<!--en:40b9f993-->
- Le maximum local séparant les deux bassins de $\phi$ est la racine médiane de $\phi'(x) = 4x^3 - 4x + \tfrac12 = 0$ en $x_{\max} \approx 0.127$, de sorte qu'une fraction $(1.5 - 0.127)/3 \approx 45.8\%$ des départs atterrit dans le puits droit sous-optimal.

<!--en:4a1cec23-->
::: {.slide title="Critère du premier ordre : les tangentes minorent f"}

<!--en:4015f8bd-2-->
[Fonctions convexes]{.kicker}

<!--en:76b2b73b-->
Lorsque $f$ est différentiable sur un ensemble convexe $C$, la convexité équivaut à exiger que l'hyperplan tangent en tout point $\mathbf{x} \in C$ soit un **minorant global** de $f$ pour tout $\mathbf{y} \in C$ :

<!--en:9744116a-->
- **Pourquoi ce critère alimente les démonstrations d'optimisation :** un *unique* gradient évalué en $\mathbf{x}$ minore $f(\mathbf{y})$ sur le domaine tout entier.

<!--en:53dacb90-->
- **Certificat d'optimalité immédiat :** si $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, alors $f(\mathbf{y}) \ge f(\mathbf{x}^\star) + \mathbf{0}^\top(\mathbf{y} - \mathbf{x}^\star) = f(\mathbf{x}^\star)$ pour tout $\mathbf{y} \in C$.

<!--en:20ee7bd0-->
::: {.slide title="Critère du second ordre : hessienne semi-définie positive"}

<!--en:4015f8bd-3-->
[Fonctions convexes]{.kicker}

<!--en:e89c6ac0-->
Lorsque $f$ est deux fois différentiable sur un ensemble convexe *ouvert* $C$, $f$ est convexe si et seulement si sa matrice hessienne est partout semi-définie positive :

<!--en:0f766e7c-->
- **Interprétation géométrique :** toute coupe 1D $g(t) = f(\mathbf{x} + t\mathbf{v})$ a une dérivée seconde positive $g''(0) = \mathbf{v}^\top \nabla^2 f(\mathbf{x})\mathbf{v} \ge 0$, si bien que la surface s'incurve vers le haut dans chaque direction.

<!--en:01ffc71f-->
- **Exemples fondamentaux certifiés en une ligne :**
  - *Formes quadratiques :* $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{b}^\top\mathbf{x}$ vérifie $\nabla^2 f(\mathbf{x}) = \mathbf{A}$, donc elle est convexe $\iff \mathbf{A} \succeq \mathbf{0}$.
  - *Moindres carrés linéaires :* $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ vérifie $\nabla^2 f(\mathbf{w}) = \mathbf{X}^\top\mathbf{X}$, et $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$ pour tout $\mathbf{v}$.
  - *Atomes scalaires :* $e^x$ ($f'' = e^x > 0$), $-\log x$ sur $x > 0$ ($f'' = 1/x^2 > 0$) et $x\log x$ sur $x > 0$ ($f'' = 1/x > 0$).

<!--en:10f50a00-->
::: {.slide title="Comment les trois caractérisations s'impliquent mutuellement"}

<!--en:7a33f583-->
[Démonstration d'équivalence]{.kicker}

<!--en:12728b35-->
Les trois critères définissent exactement la même classe de fonctions lisses :

<!--en:23c30b95-->
- **Ordre 0 $\Rightarrow$ ordre 1 :** diviser l'inégalité de la corde en $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ par $\theta$ et faire tendre $\theta \downarrow 0$.

<!--en:26d83a91-->
- **Ordre 1 $\Rightarrow$ ordre 0 :** appliquer la minoration par la tangente en $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ vers $\mathbf{x}$ et $\mathbf{y}$, puis prendre leur somme pondérée.

<!--en:c5b90c0c-->
- **Ordre 1 $\iff$ ordre 2 :** par développement de Taylor 1D le long de $\mathbf{x} + t(\mathbf{y}-\mathbf{x})$, l'écart au-dessus de la tangente vaut $\tfrac12(\mathbf{y}-\mathbf{x})^\top\nabla^2 f(\mathbf{z}_\tau)(\mathbf{y}-\mathbf{x}) \ge 0$.

<!--en:559519a0-->
::: {.slide title="Tester numériquement cordes, tangentes et hessiennes"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:b3fb47aa-->
Tirer $1{,}000$ couples de points aléatoires sur $[-1.5, 1.5]^d$ permet de tester les trois conditions sur les moindres carrés $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ par rapport au double puits $\phi(x)$ :

<!--en:ea5f41fe-->
**Asymétrie des tests numériques :** un seul écart strictement positif de corde ou de tangente fournit un contre-exemple complet qui *réfute* la convexité du double puits ($\phi''(0) = -4 < 0$), tandis que prouver la convexité des moindres carrés exige la démonstration analytique $\mathbf{X}^\top\mathbf{X} \succeq \mathbf{0}$.

<!--en:f4e8803e-->
::: {.slide title="Convexité stricte contre forte convexité et plancher quadratique"}

<!--en:4ee0f87f-->
[Forte convexité]{.kicker}

<!--en:87a72c3c-->
La convexité simple et même stricte autorise des régions arbitrairement plates où la descente de gradient rampe (telles que $f(x) = x^4$ près de $x = 0$, où $f''(0) = 0$). La **$\mu$-forte convexité** ($\mu > 0$) impose que $f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ soit convexe :

<!--en:cd37f07f-->
- **Caractérisation matricielle :** pour $f$ deux fois différentiable, la $\mu$-forte convexité a lieu si et seulement si $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ partout (chaque valeur propre de la hessienne vaut au moins $\mu$).

<!--en:ec5e6b50-->
- **Existence et unicité :** toute fonction convexe au sens $\mu$-fort et continue sur un convexe fermé a des ensembles de sous-niveau bornés et possède donc un *unique* minimiseur global $\mathbf{x}^\star$.

<!--en:f78a8d75-->
- **Pourquoi la décroissance des poids facilite l'optimisation :** ajouter $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ à toute perte convexe rend immédiatement l'objectif $\lambda$-fortement convexe.

<!--en:16d3105b-->
::: {.slide title="Encadrement de courbure et nombre de conditionnement"}

<!--en:4ee0f87f-2-->
[Forte convexité]{.kicker}

<!--en:f1ca05d7-->
Combiner la $\mu$-forte convexité et la $L$-régularité ($\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$) encadre $f(\mathbf{y})$ entre deux paraboles tangentes en tout point $\mathbf{x}$ :

<!--en:92cbef3c-->
- **Plancher quadratique ($\mu$) :**
  $$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:8dd0cb9b-->
- **Plafond quadratique ($L$) :**
  $$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{L}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:16168754-->
- **Nombre de conditionnement général :** $\kappa = L/\mu \ge 1$ ($\mu = 1, L = 4 \implies \kappa = 4$ pour $\tfrac12 x^2 + 3\log\cosh x$ à droite).

<!--en:0f324e80-->
::: {.slide title="Sous-gradients : hyperplans d'appui aux points anguleux"}

<!--en:50f1e4aa-->
[Convexité non lisse]{.kicker}

<!--en:0e1c0b7d-->
Les pertes convexes non lisses telles que $\|\mathbf{x}\|_1$ et la perte charnière $\max(0, 1 - z)$ présentent des points anguleux dépourvus de gradient. Un vecteur $\mathbf{g} \in \mathbb{R}^d$ est un **sous-gradient** de $f$ en $\mathbf{x}$ s'il définit un hyperplan d'appui global pour tout $\mathbf{y}$ :

<!--en:a940a468-->
- **Sous-différentiel $\partial f(\mathbf{x})$ :** ensemble de tous les sous-gradients en $\mathbf{x}$ (p. ex. $\partial|x|(0) = [-1, 1]$).

<!--en:509d0cb4-->
- **Règle universelle d'optimalité :** $\mathbf{x}^\star$ est un minimiseur global de $f$ si et seulement si $\mathbf{0} \in \partial f(\mathbf{x}^\star)$.

<!--en:d7b945fa-->
::: {.slide title="Inégalité de Jensen : espérance de fonctions convexes"}

<!--en:fcd9e0bd-->
[Conséquences de la convexité]{.kicker}

<!--en:f0f71b66-->
Pour toute fonction convexe $f : C \to \mathbb{R}$ et tout vecteur aléatoire $\mathbf{Z} \in C$ d'espérance $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ :

<!--en:0e181874-->
- **Démonstration en trois lignes :** choisir un sous-gradient $\mathbf{g} \in \partial f(\mathbf{m})$ de sorte que $f(\mathbf{Z}) \ge f(\mathbf{m}) + \mathbf{g}^\top(\mathbf{Z} - \mathbf{m})$ ; le passage à l'espérance annule le terme linéaire $\mathbf{g}^\top\mathbb{E}[\mathbf{Z} - \mathbf{m}] = 0$.

<!--en:239bfef5-->
- **Cas d'égalité stricte :** pour $f$ strictement convexe, il y a égalité si et seulement si $\mathbf{Z} = \mathbf{m}$ presque sûrement.

<!--en:a7b455d2-->
::: {.slide title="L'inégalité de Jensen démontre que la divergence KL est ≥ 0"}

<!--en:e3be9381-->
[Théorie de l'information]{.kicker}

<!--en:51b32d5b-->
L'inégalité de Jensen est l'outil central derrière les inégalités fondamentales des probabilités, de la statistique et de l'inférence variationnelle :

<!--en:284e65a3-->
- **Positivité de la divergence KL (inégalité de Gibbs) :** pour deux lois $p, q$ avec $R = q(Z)/p(Z)$ où $Z \sim p$, appliquer l'inégalité de Jensen à la fonction convexe au sens strict $-\log$ :
  $$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p\big[-\log R\big] \ge -\log\big(\mathbb{E}_p[R]\big) = -\log\sum_x p(x)\frac{q(x)}{p(x)} = -\log 1 = 0$$
  La stricte convexité de $-\log$ garantit $D_{\mathrm{KL}}(p \,\|\, q) = 0 \iff R = 1$ presque sûrement $\iff p = q$.

<!--en:3bf2bb19-->
- **Inégalité arithmético-géométrique :** appliquer Jensen à la fonction concave $\log$ donne $\frac{1}{N}\sum_{i=1}^N x_i \ge \big(\prod_{i=1}^N x_i\big)^{1/N}$ pour $x_i > 0$.

<!--en:582a684b-->
- **Borne inférieure de la vraisemblance marginale (ELBO) :** minorer $\log \mathbb{E}_{q(z)}[p(x, z)/q(z)] \ge \mathbb{E}_{q(z)}[\log(p(x, z)/q(z))]$ fonde les auto-encodeurs variationnels et l'algorithme EM.

<!--en:96f818c0-->
::: {.slide title="Vérification par Monte-Carlo de Jensen et du comportement de la divergence KL"}

<!--en:e3be9381-2-->
[Théorie de l'information]{.kicker}

<!--en:d1fb8799-->
Tirer $10^6$ échantillons suivant la loi normale centrée réduite $Z \sim \mathcal{N}(0, 1)$ confirme l'écart structurel fixe de Jensen pour $f(x) = e^x$, tandis que mélanger $q$ à $p$ met en évidence la convergence quadratique en $O(\varepsilon^2)$ de la divergence KL :

<!--en:a21b110e-->
- Pour $Z \sim \mathcal{N}(0, 1)$, $\mathbb{E}[e^Z] = e^{1/2} \approx 1.6487 > 1 = e^{\mathbb{E}[Z]}$.

<!--en:542a5403-->
- Chaque réduction d'un facteur $10\times$ de $\varepsilon$ divise $D_{\mathrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \frac{\varepsilon^2}{2}\sum_x \frac{(q(x)-p(x))^2}{p(x)}$ par $100\times$.

<!--en:780a0661-->
::: {.slide title="Pourquoi la simple convexité peut encore ramper : x² contre x⁴"}

<!--en:9050d033-->
[Vitesses de convergence]{.kicker}

<!--en:e3c6fb43-->
Les fonctions $f(x) = x^2$ et $f(x) = x^4$ sont toutes deux lisses et strictement convexes d'unique minimiseur global $x^\star = 0$, mais seule $x^2$ est fortement convexe. Exécuter la descente de gradient ($\eta = 1/8$, $x_0 = 1$) révèle un écart de vitesse considérable :

<!--en:2796c0b6-->
- Sur $x^2$ ($\mu = 2$), $x_k = (0.75)^k$ passe sous $10^{-6}$ en $49$ pas ; sur $x^4$ ($f''(0) = 0$), le facteur de contraction $1 - 4\eta x_k^2 \to 1$ et $x_k \sim 1/\sqrt{k}$ ($f(x_k) \sim 1/k^2$).

<!--en:165fdd8a-->
::: {.slide title="Démontrer la vitesse en O(1/k) de la descente convexe lisse"}

<!--en:92320639-->
[Démonstration de convergence]{.kicker}

<!--en:81d7acc1-->
Pour toute fonction convexe et $L$-lisse $f$ admettant un minimiseur $\mathbf{x}^\star$, la descente de gradient de pas $\eta = 1/L$ vérifie :

<!--en:d162cd14-->
- **Étape 1 : combiner le lemme de descente et la minoration tangente :** comme $f(\mathbf{x}_k) - f^\star \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$,
  $$f(\mathbf{x}_{j+1}) - f^\star \le \nabla f(\mathbf{x}_j)^\top(\mathbf{x}_j - \mathbf{x}^\star) - \frac{1}{2L}\|\nabla f(\mathbf{x}_j)\|^2$$

<!--en:34ed45c4-->
- **Étape 2 : compléter le carré en une diminution de distance :**
  $$f(\mathbf{x}_{j+1}) - f^\star \le \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \big\|\mathbf{x}_j - \tfrac{1}{L}\nabla f(\mathbf{x}_j) - \mathbf{x}^\star\big\|^2\Big) = \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \|\mathbf{x}_{j+1} - \mathbf{x}^\star\|^2\Big)$$

<!--en:bb5f595e-->
- **Étape 3 : télescoper sur $j = 0, \ldots, k-1$ :** comme $f(\mathbf{x}_j)$ est décroissante, $k(f(\mathbf{x}_k) - f^\star) \le \sum_{j=0}^{k-1}(f(\mathbf{x}_{j+1}) - f^\star) \le \frac{L}{2}\|\mathbf{x}_0 - \mathbf{x}^\star\|^2$, indépendamment de la dimension $d$.

<!--en:52dd19f1-->
::: {.slide title="Démontrer la vitesse linéaire sous forte convexité"}

<!--en:92320639-2-->
[Démonstration de convergence]{.kicker}

<!--en:73099295-->
L'ajout de la $\mu$-forte convexité rehausse la vitesse sous-linéaire en $O(1/k)$ en une convergence géométrique (linéaire) :

<!--en:ea749ebe-->
- **Étape 1 : minorer la norme du gradient par l'écart de sous-optimalité :** minimiser par rapport à $\mathbf{y}$ les deux membres du plancher quadratique $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$ (le membre de droite atteint son minimum en $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$) :
  $$f^\star \ge f(\mathbf{x}) - \frac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2 \implies \frac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\big(f(\mathbf{x}) - f^\star\big)$$

<!--en:2526f1eb-->
- **Étape 2 : reporter dans le lemme de descente en $\eta = 1/L$ :**
  $$f(\mathbf{x}_{k+1}) - f^\star \le \big(f(\mathbf{x}_k) - f^\star\big) - \frac{1}{2L}\|\nabla f(\mathbf{x}_k)\|^2 \le \left(1 - \frac{\mu}{L}\right)\big(f(\mathbf{x}_k) - f^\star\big)$$

<!--en:582851f3-->
- **Contraction géométrique :** dérouler $k$ pas donne $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f(\mathbf{x}_0) - f^\star)$, atteignant une précision relative $\epsilon$ en $O(\kappa \log(1/\epsilon))$ itérations.

<!--en:4d93f125-->
::: {.slide title="Mesurer le véritable facteur de contraction sur les formes quadratiques"}

<!--en:63718f6d-2-->
[Vérification empirique]{.kicker}

<!--en:2f4003d3-->
Tester la descente de gradient de pas $\eta = 1/L$ sur un problème de moindres carrés de valeurs propres $\mu = 1$ et $L = 10$ ($\kappa = 10$) montre que l'écart de perte réel se contracte d'un facteur $(1 - \mu/L)^2 = 0.81$ plutôt que $1 - \mu/L = 0.90$ :

<!--en:3928dd22-->
- **Pourquoi le facteur est élevé au carré :** en $\eta = 1/L$, le premier pas multiplie l'erreur suivant le vecteur propre raide par $1 - L/L = 0$ ; la distance lente restante diminue d'un facteur $1 - \mu/L = 0.9$ par pas, si bien que l'écart de perte quadratique diminue de $(1 - \mu/L)^2 = 0.81$.

<!--en:0c6ba39e-->
::: {.slide title="Quatre règles de stabilité pour reconnaître les pertes convexes"}

<!--en:1f29e515-->
[Calcul convexe]{.kicker}

<!--en:8afceaec-->
- **Sommes à poids positifs et entrées affines :** $\sum_{i=1}^m w_i f_i(\mathbf{x})$ ($w_i \ge 0$) et $\mathbf{w} \mapsto f(\mathbf{X}\mathbf{w} + \mathbf{b})$ préservent la convexité.

<!--en:18639ae6-->
- **Maximum ponctuel :** $\max_i f_i(\mathbf{x})$ est convexe car $\mathrm{epi}(\max_i f_i) = \bigcap_i \mathrm{epi}(f_i)$ (certifie la perte charnière et $\|\mathbf{w}\|_1$).

<!--en:b03d5ac7-->
- **Composition monotone :** $h(g(\mathbf{x}))$ est convexe lorsque $g$ est convexe et $h$ est convexe *et croissante* (omettre la monotonie donne le double puits non convexe $(x^2 - 1)^2$).

<!--en:8d7280ca-->
::: {.slide title="Log-somme-exp et hessienne de covariance du softmax"}

<!--en:1f29e515-2-->
[Calcul convexe]{.kicker}

<!--en:d9ebe4a6-->
Pour l'entropie croisée multiclasse, $\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^d e^{x_i}$ a pour gradient $\nabla\mathrm{lse}(\mathbf{x}) = \mathbf{s} = \mathrm{softmax}(\mathbf{x})$ et pour hessienne la covariance d'un vecteur indicateur de classe $\mathbf{e}_Y$ tiré selon $Y \sim \mathbf{s}$ :

<!--en:94281aa2-->
- Comme $v_Y$ est bornée, $\lambda_{\max}(\nabla^2\mathrm{lse}(\mathbf{x})) \le \tfrac12$ partout ($\tfrac12$-lisse), avec une courbure nulle suivant $\mathbf{1}$ (invariance par translation) et quasi nulle lorsque les prédictions sont très confiantes.

<!--en:d6629923-->
::: {.slide title="Pourquoi les réseaux de neurones profonds sont non convexes"}

<!--en:c74a1608-->
[Au-delà de la convexité]{.kicker}

<!--en:ad1e3d46-->
Même un réseau scalaire à deux poids $f(a, b) = (ab - 1)^2$ brise la convexité, car la composition avec une couche interne non affine viole les règles de stabilité :

<!--en:5befc1c4-->
- **Ensemble de minimiseurs non convexe :** les minimiseurs globaux forment l'hyperbole $\{ab = 1\}$. Le milieu de $(1, 1)$ et $(-1, -1)$ est l'origine $(0, 0)$, qui est un point selle avec $f(0, 0) = 1$ et des valeurs propres de hessienne égales à $\pm 2$.

<!--en:4dfbf226-->
- **Symétrie de permutation dans les réseaux profonds :** permuter les $m$ unités cachées d'une couche produit $m!$ vecteurs de paramètres distincts ayant exactement la même perte, dont les milieux écrasent les caractéristiques cachées et augmentent la perte.

<!--en:7339282e-->
::: {.slide title="Condition de Polyak–Łojasiewicz et biais implicite"}

<!--en:c74a1608-2-->
[Au-delà de la convexité]{.kicker}

<!--en:65b591a7-->
Dans la démonstration sous forte convexité, la convexité ne servait *qu'à* établir l'**inégalité de Polyak–Łojasiewicz (PL)** :

<!--en:48dedfb4-->
- **Paysages PL non convexes :** $f(x) = x^2 + 3\sin^2 x$ vérifie $f''(x) \in [-4, 8]$ (non convexe), mais satisfait PL avec $\mu \approx 0.1755$ et converge linéairement. Les réseaux larges surparamétrés vérifient des conditions PL locales au voisinage de variétés de minimiseurs interpolants, où le **biais implicite** de l'optimiseur sélectionne une solution précise (p. ex. norme $\ell_2$ minimale ou marge maximale).

<!--en:c812d48e-->
::: {.slide title="Vérification des acquis : convexité, vitesses et sous-gradients"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:a36280b3-->
Questions de synthèse sur les critères de convexité, les sous-gradients et les vitesses de convergence :

<!--en:180ee966-->
1. On considère $f(x) = x\log x$ sur $x > 0$. La fonction $f$ est-elle convexe sur $(0, \infty)$ ? Est-elle $\mu$-fortement convexe sur $(0, 1]$ ? Est-elle $\mu$-fortement convexe sur $(0, \infty)$ ?

<!--en:ee1df048-->
2. Quel est le sous-différentiel $\partial f(z)$ de la perte charnière $f(z) = \max(0, 1 - z)$ au point anguleux $z = 1$ ?

<!--en:5a73af4e-->
3. Sur $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ avec $\eta = 1/L = 10^{-3}$, combien de pas faut-il pour réduire $f(\mathbf{x}_k) - f^\star$ d'un facteur $10^{-6}$ selon la borne générale $(1 - \mu/L)^k$ par rapport au taux quadratique exact $(1 - \mu/L)^{2k}$ ?

<!--en:ca5ab381-->
**Réponses :** **(1)** Comme $f''(x) = 1/x > 0$, $f$ est strictement convexe sur $(0, \infty)$. Sur $(0, 1]$, $f''(x) \ge 1$, donc elle est $1$-fortement convexe. Sur $(0, \infty)$, $f''(x) = 1/x \to 0$ lorsque $x \to \infty$, de sorte qu'aucun $\mu > 0$ ne peut minorer $f''(x)$ globalement. **(2)** La dérivée à gauche vaut $f'_-(1) = -1$ et la dérivée à droite vaut $f'_+(1) = 0$, d'où $\partial f(1) = [-1, 0]$. **(3)** La borne générale $(1 - 10^{-3})^k \le 10^{-6}$ donne $k \approx 13{,}815$ pas ; la contraction quadratique exacte $(1 - 10^{-3})^{2k}$ divise ce compte par deux à $\approx 6{,}908$ pas (et le pas optimal $\eta^\star = 2/(\mu+L)$ le divise encore par deux à $3{,}454$).

<!--en:cb6f66c4-->
::: {.slide title="Résumé : convexité et garanties d'optimisation"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:66c27d60-->
| Classe de fonctions | Condition mathématique caractéristique | Propriétés des minimiseurs | Vitesse de GD ($\eta = 1/L$) | Exemples canoniques |

<!--en:ce0bffd7-->
| **Convexe ($L$-lisse)** | $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$ ($\nabla^2 f \succeq \mathbf{0}$) | Local = global ; ensemble des minimiseurs convexe | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | Moindres carrés, pertes logistique et softmax |

<!--en:6c5c2cde-->
| **Strictement convexe** | Inégalité stricte de corde/tangente pour $\mathbf{x} \neq \mathbf{y}$ | Au plus un minimiseur global | Sous-linéaire si $f''(\mathbf{x}^\star) = 0$ (p. ex. $x^4 \sim 1/k^2$) | $x^4$, $e^x$, divergence KL $D_{\mathrm{KL}}(p \,\|\, q)$ |

<!--en:36cf1f76-->
| **$\mu$-fortement convexe** | $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I} \succ \mathbf{0}$ ($\kappa = L/\mu$) | Un unique minimiseur global $\mathbf{x}^\star$ existe toujours | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | Toute perte convexe + régularisation ridge $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |

<!--en:9812987c-->
| **Convexe non lisse** | Hyperplan d'appui $\mathbf{g} \in \partial f(\mathbf{x})$ | $\mathbf{x}^\star$ optimal $\iff \mathbf{0} \in \partial f(\mathbf{x}^\star)$ | $O(1/\sqrt{k})$ avec pas de sous-gradient décroissants | Pénalité $\ell_1$ $\|\mathbf{w}\|_1$, perte charnière de SVM |

<!--en:90b66439-->
| **PL non convexe** | $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu(f(\mathbf{x}) - f^\star)$ | Tout point stationnaire est un minimum global | $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k(f_0 - f^\star)$ | $x^2 + 3\sin^2 x$ ; réseaux larges interpolants localement |
