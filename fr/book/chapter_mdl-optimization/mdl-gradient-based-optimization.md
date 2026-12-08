<!--en:df8214b0-->
# Descente de gradient et courbure

<!--en:384ebabe-->
En pratique, le taux d'apprentissage est généralement choisi par tâtonnements : nous fixons une valeur, observons la perte et la réduisons si l'entraînement diverge. Comme chaque pas se déplace dans le sens opposé au gradient de la perte, le gradient fixe la direction tandis que le taux d'apprentissage ne règle que la distance parcourue. Pourtant, un mauvais choix de distance rend l'entraînement soit péniblement lent, soit instable. Jusqu'où pouvons-nous nous fier à un pas suivant le gradient, et combien d'itérations cette limite nous impose-t-elle ?

<!--en:3cda0bea-->
Une fonction de deux variables seulement suffit à révéler la difficulté. Considérons la cuvette elliptique $f(x, y) = \tfrac12(x^2 + 10\,y^2)$, dont la courbure est dix fois plus prononcée selon $y$ que selon $x$, et partons du point $(2, 1)$, où $f = 7$ et $\nabla f = (2, 10)$. Un pas de taille $\eta$ dans le sens opposé au gradient mène au point $(2 - 2\eta,\, 1 - 10\eta)$. Avec $\eta = 0.01$, la perte bouge à peine et descend à $6.01$. Avec $\eta = 0.1$, elle chute nettement à $1.62$. Avec $\eta = 0.25$, elle *remonte* à $12.4$. Chacun de ces pas pointait pourtant vers le bas ; seule la longueur du pas a changé.

<!--en:ab4f8d17-->
La responsable est la courbure. Un pas assez court pour rester stable le long de l'axe raide $y$ progresse à pas comptés le long de l'axe plat $x$. Même le meilleur taux d'apprentissage fixe nécessite $69$ itérations pour réduire l'erreur d'un facteur $10^6$ (six chiffres de précision). Si l'on porte le rapport des courbures à $1000$ – le fil conducteur de ce chapitre, $\tfrac12(x_1^2 + 1000\,x_2^2)$ – la descente de gradient exige $6{,}908$ pas. L'ajout de momentum ramène ce nombre à $315$. Nous effectuerons les calculs à la main sur la cuvette la plus douce, dont la hessienne $\mathrm{diag}(1, 10)$ rend chaque valeur facile à vérifier, et nous indiquerons en parallèle les nombres correspondants pour l'exemple plus raide du chapitre.

<!--en:8bf0f06f-->
Nous construisons l'analyse en trois étapes. Tout d'abord, nous formalisons la régularité afin de transformer l'approximation linéaire locale de la :numref:`sec_mdl-multivariable_calculus` en une garantie sur des pas finis, ce qui conduit au lemme de descente (:eqref:`eq_mdl-opt-descent-lemma`). Ensuite, nous résolvons exactement la descente de gradient sur les fonctions quadratiques, où le rapport des courbures apparaît comme le nombre de conditionnement et détermine le pas optimal de l':eqref:`eq_mdl-opt-optimal-step`. Enfin, nous introduisons le momentum et établissons sa loi de convergence en $\sqrt\kappa$ dans l':eqref:`eq_mdl-opt-hb-rate`. Tout au long de cette section, nos méthodes se contentent de respecter la courbure sans la modéliser ; les méthodes qui modélisent directement la courbure, telles que la méthode de Newton, sont traitées à la :numref:`sec_mdl-curvature-methods`. Nous supposons également ici disposer de gradients exacts, réservant les gradients bruités de l'entraînement par mini-lots à la :numref:`sec_mdl-stochastic-gradient-methods`. Tout le code ci-dessous repose uniquement sur NumPy, de sorte que chaque mise à jour se lit directement en regard de son équation.

<!--en:7ad2277a-->
## Directions de descente et régularité

<!--en:c6f64149-->
Chaque pas de gradient tranche deux questions : dans quelle direction se déplacer, et sur quelle distance. La première reçoit une réponse immédiate grâce au développement de Taylor au premier ordre. La seconde exige de savoir à quelle vitesse le gradient lui-même peut varier, une hypothèse qui transforme une approximation linéaire locale en une garantie valable pour des pas de longueur finie.

<!--en:2badfefb-->
### La direction de plus forte pente

<!--en:ffdb048f-->
Dans notre exemple introductif, nous avons avancé suivant $-\nabla f$ sans nous demander si une autre direction pouvait être préférable. Pour comprendre pourquoi l'opposé du gradient constitue le choix naturel, développons $f : \mathbb{R}^d \to \mathbb{R}$ au premier ordre. Un petit pas de taille $\eta > 0$ suivant une direction $\mathbf{d}$ modifie la valeur de la fonction de

<!--en:085324e4-->
Au premier ordre, la variation vaut simplement $\eta$ fois la dérivée directionnelle $\nabla f(\mathbf{x})^\top \mathbf{d}$. Nous disons que $\mathbf{d}$ est une **direction de descente** en $\mathbf{x}$ dès que $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$.

<!--en:f16c6ba1-->
**Proposition (directions de descente et direction de plus forte pente).** *Soit $f$ une fonction différentiable en $\mathbf{x}$ telle que $\nabla f(\mathbf{x}) \neq \mathbf{0}$.*

<!--en:f51e7d57-->
1. *Si $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$, alors $f(\mathbf{x} + \eta\,\mathbf{d}) < f(\mathbf{x})$ pour tout $\eta > 0$ suffisamment petit.*

<!--en:915e23af-->
2. *Parmi tous les vecteurs unitaires, la dérivée directionnelle est minimisée de manière unique par l'opposé du gradient normalisé :*

<!--en:9fda6ef0-->
**Démonstration.** Pour la première assertion, posons $\varphi(\eta) = f(\mathbf{x} + \eta\,\mathbf{d})$. Par dérivation d'une fonction composée, $\varphi'(0) = \nabla f(\mathbf{x})^\top \mathbf{d} < 0$, de sorte que le taux d'accroissement $(\varphi(\eta) - \varphi(0))/\eta$ est strictement négatif pour tout $\eta > 0$ suffisamment petit ; d'où $\varphi(\eta) < \varphi(0)$. Pour la seconde assertion, l'inégalité de Cauchy-Schwarz donne $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|\,\|\mathbf{d}\| = -\|\nabla f(\mathbf{x})\|$ pour tout vecteur unitaire $\mathbf{d}$, avec égalité si et seulement si $\mathbf{d}$ est un multiple scalaire strictement négatif de $\nabla f(\mathbf{x})$. L'unique vecteur unitaire vérifiant cette propriété est $-\nabla f(\mathbf{x})/\|\nabla f(\mathbf{x})\|$, et il atteint la borne. $\blacksquare$

<!--en:11b66a64-->
Sur notre cuvette introductive, la direction unitaire de plus forte pente en $(2, 1)$ vaut $-(2, 10)/\sqrt{104} = (-0.196, -0.981)$, avec une pente $-\|\nabla f\| = -10.198$. La direction de coordonnée $(-1, 0)$ descend également, mais avec une pente bien plus douce égale à $-2$. En réalité, les directions de descente remplissent tout le demi-espace ouvert des vecteurs formant un angle aigu avec $-\nabla f$ ; l'opposé du gradient sélectionne simplement la plus raide d'entre elles. Comme ce résultat porte sur des pentes (la limite de pas infiniment courts), vérifions maintenant avec quelle fidélité ces pentes prédisent la diminution réelle sur un petit pas fini, $\eta = 0.01$, le long de quatre directions unitaires.

<!--en:ca1de743-->
Pour $\eta = 0.01$, chaque variation réelle coïncide avec $\eta$ fois la pente directionnelle à moins d'un pour cent près ; le modèle du premier ordre constitue donc un guide fiable pour de petits pas. La différentiabilité ne promet rien de plus : une diminution pour des pas suffisamment petits. Savoir jusqu'où va ce « suffisamment petit » est la question que nous abordons à présent.

<!--en:9cc17f4a-->
### Régularité et lemme de descente

<!--en:da9c59ce-->
La **descente de gradient** répète le pas de plus forte pente avec une **taille de pas** (ou un taux d'apprentissage) fixe $\eta > 0$ :

<!--en:7a5226f7-->
Dans toute cette section, $k$ indexe les itérations et nous notons en abrégé $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$. Le développement de Taylor au premier ordre a justifié la direction $-\mathbf{g}_k$, mais il ne dit rien de la distance sur laquelle on peut s'y fier : dès que l'itéré s'éloigne suffisamment pour que le gradient change de manière notable, $\mathbf{g}_k$ ne décrit plus $f$. Pour certifier une taille de pas finie, il nous faut borner la vitesse à laquelle le gradient peut varier.

<!--en:6293e642-->
**Définition ($L$-régularité).** Une fonction différentiable $f$ est dite **$L$-lisse** (smooth) si son gradient varie d'au plus $L$ par unité de distance :

<!--en:c415e265-->
Lorsque $f$ est deux fois continûment différentiable, la $L$-régularité équivaut à exiger que chaque valeur propre de sa hessienne appartienne à $[-L, L]$. Des valeurs propres bornées entraînent l':eqref:`eq_mdl-opt-smoothness` en intégrant la hessienne le long du segment reliant $\mathbf{y}$ à $\mathbf{x}$, et la réciproque découle d'un passage à la limite sur le taux d'accroissement (exercice :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`a). En bref, $L$ plafonne la courbure dans toutes les directions. Notre cuvette introductive possède une hessienne constante $\mathrm{diag}(1, 10)$, donc $L = 10$. À l'inverse, une fonction dont la courbure croît sans borne n'admet aucune constante de régularité globale : $\tfrac14 x^4$ vérifie $f''(x) = 3x^2$, si bien qu'aucun $L$ global fini n'existe. Nous traiterons ce cas sous peu à l'aide de la recherche linéaire avec rebroussement.

<!--en:71281cbf-->
La régularité rehausse le plan tangent local en un majorant global, un plafond quadratique :

<!--en:3edee3cc-->
Géométriquement, le graphe de $f$ ne peut jamais s'élever au-dessus de son plan tangent en $\mathbf{x}$ de plus de $\tfrac{L}{2}$ fois le carré de la distance. Avant de démontrer cette inégalité, substituons un pas de gradient $\mathbf{y} = \mathbf{x} - \eta\,\mathbf{g}$ et observons la compétition entre les deux termes. La baisse linéaire du premier ordre $\eta\,\|\mathbf{g}\|^2$ croît proportionnellement à $\eta$, tandis que la pénalité quadratique de courbure $\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ croît en $\eta^2$. Pour $\eta$ petit, la baisse linéaire l'emporte ; en $\eta = 2/L$, les deux termes s'annulent exactement.

<!--en:018bd01e-->
**Proposition (lemme de descente).** *Si $f$ est $L$-lisse, alors le pas de gradient de l':eqref:`eq_mdl-opt-gd-step` vérifie*

<!--en:0e55d43e-->
*En particulier, $f$ décroît strictement dès que $0 < \eta < 2/L$ et $\mathbf{g}_k \neq \mathbf{0}$. La décroissance garantie est maximale en $\eta = 1/L$, où $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$.*

<!--en:ef0294e1-->
**Démonstration.** Établissons d'abord le plafond quadratique de l':eqref:`eq_mdl-opt-quadratic-ceiling`. Restreignons $f$ au segment reliant $\mathbf{x}$ à $\mathbf{y}$ en posant $\psi(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ pour $t \in [0, 1]$, de sorte que $\psi'(t) = \nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x}))^\top (\mathbf{y} - \mathbf{x})$. L'application du théorème fondamental de l'analyse, de l'inégalité de Cauchy-Schwarz et de la condition de Lipschitz de l':eqref:`eq_mdl-opt-smoothness` donne

<!--en:6ce317e1-->
En substituant le pas de gradient $\mathbf{y} = \mathbf{x}_k - \eta\,\mathbf{g}_k$, nous obtenons

<!--en:97b8ac03-->
Le facteur $\eta(1 - L\eta/2)$ est strictement positif si et seulement si $0 < \eta < 2/L$, et il atteint son maximum en $\eta = 1/L$. $\blacksquare$

<!--en:21f0cd1a-->
Remarquons que la démonstration ne compare les gradients qu'entre $\mathbf{x}_k$ et les points du segment menant à $\mathbf{x}_{k+1}$ ; il suffit donc que $\nabla f$ soit $L$-lipschitzien sur ce segment. Testons le lemme sur notre cuvette introductive, où $\|\mathbf{g}\|^2 = 104$ et $L = 10$. En $\eta = 1/L = 0.1$, la borne garantit $f \le 7 - 104/20 = 1.8$. En $\eta = 0.01$, elle garantit $f \le 7 - 104 \cdot 0.01 \cdot 0.95 = 6.012$. En $\eta = 0.25 > 2/L$, le facteur $1 - L\eta/2$ devient négatif et la borne repasse au-dessus de la valeur initiale, n'offrant plus aucune garantie. À quel point ces bornes sont-elles serrées par rapport aux valeurs réellement atteintes par les trois pas ?

<!--en:509e9a9b-->
Pour les deux pas stables, les bornes sont remarquablement serrées : $6.0102$ se situe juste en dessous de $6.012$, et $1.62$ reste nettement sous $1.8$. En $\eta = 0.25$, la borne $13.5$ dépasse largement la valeur de départ $f = 7$, et le pas dépasse effectivement le fond pour monter à $12.375$. La :numref:`fig_mdl-opt-descent-lemma-slice` trace les deux courbes en fonction de $\eta$. Suivant la direction de recherche, $\mathbf{g}^\top\mathrm{diag}(1, 10)\,\mathbf{g} = 1004$, de sorte que l'objectif réel est la parabole $7 - 104\,\eta + 502\,\eta^2$, tandis que le plafond quadratique est $7 - 104\,\eta + 520\,\eta^2$. Les deux paraboles s'épousent d'aussi près parce que ce gradient pointe presque le long de l'axe raide, là où la courbure directionnelle est proche de $L$.

<!--en:9a138444-->
![Le lemme de descente sur l'exemple introductif. Le long de $-\mathbf{g}$ à partir de $(2,1)$, l'objectif réel est la parabole inférieure et le plafond quadratique $f-\eta\|\mathbf{g}\|^2+\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ est la parabole supérieure, tangente en $\eta=0$. La minimisation du plafond en $\eta=1/L=0.1$ garantit $f\le 1.8$, et le pas atteint $1.62$. Au-delà de $2/L=0.2$, le plafond repasse au-dessus de la valeur initiale et ne garantit plus rien ; en $\eta=0.25$, l'objectif grimpe à $12.4$.](../img/mdl-opt-descent-lemma-slice.svg)

<!--en:34f134c7-->
En résumé, le pas $\eta = 1/L$ minimise le plafond quadratique, et il est garanti que $f$ demeure sous ce plafond. La :numref:`sec_mdl-single_variable_calculus` développe le même argument géométrique à une variable.

<!--en:c7df1c87-->
### Points stationnaires sans convexité

<!--en:190a3f20-->
De façon remarquable, le lemme de descente à lui seul, sans la moindre hypothèse de convexité, impose déjà une limite quantitative sur une longue exécution : le gradient ne peut pas rester grand indéfiniment.

<!--en:340e8d12-->
**Proposition (la descente de gradient trouve des points stationnaires approchés).** *Soit $f$ une fonction $L$-lisse et minorée par $f_{\mathrm{low}}$, et exécutons l':eqref:`eq_mdl-opt-gd-step` avec $\eta = 1/L$. Alors, pour tout $K \ge 1$,*

<!--en:03e6b2b2-->
**Démonstration.** En $\eta = 1/L$, le lemme de descente se réécrit $\|\mathbf{g}_k\|^2 \le 2L\,(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1}))$. En sommant sur $k = 0, \ldots, K-1$, le membre de droite se télescope en $2L\,(f(\mathbf{x}_0) - f(\mathbf{x}_K)) \le 2L\,(f(\mathbf{x}_0) - f_{\mathrm{low}})$. Comme le minimum de $K$ nombres est au plus égal à leur moyenne, la division par $K$ donne la borne annoncée. $\blacksquare$

<!--en:15085452-->
Ainsi, parmi les $K$ premiers itérés, au moins un présente une norme du gradient au carré en $O(1/K)$, sans utiliser autre chose qu'un minorant de $f$ et une constante de régularité. Gardez à l'esprit que ce résultat suppose un $L$ global ; les réseaux à ReLU n'étant pas lisses, cette borne leur sert de modèle idéalisé plutôt que de garantie formelle.

<!--en:80db5be2-->
Un petit gradient ne garantit toutefois pas un minimum. Considérons $f(x, y) = \tfrac12 x^2 + \cos y$, qui est minorée par $-1$ et $1$-lisse (sa hessienne $\mathrm{diag}(1, -\cos y)$ a ses valeurs propres dans $[-1, 1]$). Lancer la descente de gradient avec $\eta = 1$ à partir de $(1, 0)$ amène $x$ en $0$ en un seul pas et ne modifie jamais $y$, puisque $\partial f/\partial y = -\sin y$ s'annule en $y = 0$. L'algorithme s'arrête en $(0, 0)$ avec $f = 1$ : c'est un point selle où $f$ se courbe vers le haut selon $x$ et vers le bas selon $y$, loin de la vraie valeur minimale $-1$ atteinte en $(0, \pi)$. Le théorème reste vrai, car le gradient s'annule au point selle, mais il ne peut pas nous dire quel type de point stationnaire nous avons atteint. Ce blocage est un accident dû au point de départ. Partez plutôt de $(1, y_0)$ avec n'importe quel petit $y_0 \neq 0$, et chaque pas $y \leftarrow y + \eta \sin y$ éloigne davantage $y$ de $0$ jusqu'à ce que l'exécution se stabilise en un minimum. En général, les points de départ à partir desquels la descente de gradient converge vers un point selle possédant une direction de courbure strictement négative forment un ensemble de mesure nulle (:numref:`subsec_opt-intro-saddles`) ; une initialisation aléatoire l'évite donc, même si les itérés peuvent s'attarder longtemps à proximité. Pour des objectifs convexes, la question ne se pose pas : tout point stationnaire est automatiquement un minimum global (:numref:`sec_mdl-convexity`).

<!--en:0e939d12-->
### Recherche linéaire avec rebroussement

<!--en:4462ad16-->
Utiliser $\eta = 1/L$ présuppose que nous connaissions $L$. En pratique, c'est rarement le cas, et même lorsqu'un $L$ global existe, la courbure locale varie à travers le paysage de perte, ce qui rend une constante globale unique excessivement prudente. Une **recherche linéaire** (line search) adapte la taille du pas en cours d'exécution. Étant donné un pas candidat $\eta$, elle ne l'accepte que si la baisse réelle atteint au moins une fraction fixée $c \in (0, 1)$ de la baisse prédite par le modèle du premier ordre : c'est la **condition d'Armijo** (ou condition de décroissance suffisante) :cite:`Armijo.1966` :

<!--en:dc35ef3d-->
Le membre de droite n'est autre que la prédiction linéaire de Taylor dont la pente est réduite d'un facteur $c$. Le **rebroussement** (backtracking) part d'un pas d'essai optimiste $\eta_0$ et divise répétitivement $\eta$ par deux jusqu'à ce que l':eqref:`eq_mdl-opt-armijo` soit satisfaite. D'après le lemme de descente, le test est garanti de réussir dès que $1 - L\eta/2 \ge c$, soit de manière équivalente $\eta \le 2(1-c)/L$. Par conséquent, la boucle se termine toujours en un nombre fini de divisions par deux et renvoie un pas $\eta \ge \min\big(\eta_0,\, (1-c)/L\big)$ – à un facteur deux près du seuil théorique – sans jamais avoir besoin de connaître $L$ à l'avance.

<!--en:f8be104c-->
Mieux encore, cette garantie n'exige l'existence de $L$ que sur la région effectivement visitée par les itérés. Prenons la quartique $f(x) = \tfrac14 x^4$, qui n'admet pas de constante $L$ globale, en partant de $x_0 = 3$ avec $c = \tfrac12$. Comme le rebroussement n'augmente jamais $f$, chaque itéré demeure dans $[-3, 3]$, où $f''(x) = 3x^2 \le 27$. Un pas d'essai vérifiant $\eta \le 1/27$ envoie $x$ sur $x(1 - \eta x^2)$, qui se situe entre $\tfrac23 x$ et $x$, maintenant ainsi tout le segment à l'intérieur de $[-3, 3]$, de sorte que $L = 27$ suffit localement. Puisque la courbure de la quartique est forte loin de l'origine et s'annule près de zéro, aucune taille de pas fixe unique ne convient à toute la trajectoire. Comparons les deux stratégies à partir de $x_0 = 3$ : un pas fixe $\eta = 0.3$ (qui serait tout à fait sûr près de l'origine) et le rebroussement partant de $\eta_0 = 1$.

<!--en:b9516343-->
Le pas fixe explose immédiatement : après six itérations seulement, $|x_6| \approx 6.5 \times 10^{103}$. Comme la mise à jour $x \mapsto x(1 - \eta x^2)$ contracte $|x|$ si et seulement si $\eta x^2 < 2$, un pas fixe issu de $x_0 = 3$ converge pour $\eta < 2/9 \approx 0.22$ et diverge au-dessus. Remarquez que ce seuil de stabilité vaut $2/9$, et non $2/f''(x_0) = 2/27$ ; la règle $2/f''(x_0)$ est propre aux fonctions quadratiques. Un pas dirigé vers l'origine subit la moyenne de $f''$ entre $0$ et $x$ (qui vaut $x^2$) plutôt que sa valeur maximale $3x^2$. Le lemme de descente doit se prémunir contre la courbure du pire cas le long du segment et ne certifie donc qu'un tiers de la véritable plage de stabilité.

<!--en:8bbb6eb0-->
Le rebroussement, en revanche, accepte $0.031$ dès le premier pas. Son essai précédent, $0.0625$, échoue au test d'Armijo, qui sur cette quartique est vérifié si et seulement si $\eta x^2 \le 0.456$ (environ $\eta \le 0.05$ en $x_0 = 3$). À mesure que l'itéré se rapproche de l'origine et que la courbure s'aplatit, les pas acceptés croissent automatiquement ($0.0625, 0.125, 0.25, 0.5, 1.0$, chacun proche de $0.3/x^2$) car la recherche linéaire sonde la courbure locale à la volée. L'entraînement en apprentissage profond recourt rarement au rebroussement, car la perte sur un mini-lot est trop bruitée pour comparer de façon fiable deux pas candidats et chaque essai coûte une passe avant supplémentaire. À la place, l'entraînement fixe généralement la taille du pas à l'avance au moyen d'un programme (:numref:`sec_scheduler`).

<!--en:c2afc66a-->
### Régularité relâchée et écrêtage du gradient

<!--en:74d2d8d9-->
Un programme ne peut pas réagir lorsque l'itéré pénètre dans une région de forte courbure. Le garde-fou utilisé à cet effet lors de l'entraînement est l'écrêtage du gradient (gradient clipping), et la quartique montre pourquoi il fonctionne. La courbure $f''(x) = 3x^2$ n'est pas bornée, mais elle n'est grande que là où le gradient $f'(x) = x^3$ l'est aussi : $3x^2 \le 4 + |x|^3$ pour tout $x$. Une fonction deux fois différentiable est dite **$(L_0, L_1)$-lisse** si sa courbure est ainsi bornée par son gradient :cite:`Zhang.He.Sra.ea.2020` :

<!--en:a264463f-->
où la norme à gauche désigne la plus grande valeur propre en valeur absolue de la hessienne. Poser $L_1 = 0$ redonne la $L$-régularité, et la quartique satisfait cette définition avec $L_0 = 4$ et $L_1 = 1$. Sous cette hypothèse, le pas que le lemme de descente peut certifier n'est plus une constante $1/L$. Il est d'ordre $1/(L_0 + L_1\|\mathbf{g}\|)$ : un pas fixe là où le gradient est petit, et une *distance* fixe $\eta\,\|\mathbf{g}\|$ d'ordre $1/L_1$ là où il est grand. L'écrêtage du gradient, qui remplace $\mathbf{g}$ par $\min(1, c/\|\mathbf{g}\|)\,\mathbf{g}$ pour un seuil $c$, effectue des pas de cette forme sans surcoût de calcul. Sur la quartique avec $c = 1$, le pas $\eta = 0.3$ qui divergeait plus haut déplace désormais $x$ de $0.3$ par itération jusqu'à ce que $|x| \le 1$, puis converge à partir de là (exercice :exref:`ex_mdl-gradient-based-optimization-relaxed-smoothness`).

<!--en:544a7560-->
## Le modèle quadratique et le nombre de conditionnement

<!--en:59dcafc2-->
En ouverture, nous avions promis d'expliquer pourquoi une cuvette demande $69$ pas tandis qu'une autre en exige $6{,}908$. Les deux fonctions objectifs sont quadratiques, et sur une forme quadratique nous pouvons résoudre la descente de gradient sous forme fermée. Fait remarquable, le nombre d'itérations se résume à une seule quantité : le rapport entre la plus grande courbure et la plus petite.

<!--en:0ecb335e-->
### Vallées mal conditionnées

<!--en:17992a6e-->
Avant d'écrire la moindre ligne d'algèbre, observez la :numref:`fig_mdl-opt-gd-bowl-vs-valley`, qui compare la descente de gradient sur deux fonctions quadratiques. Sur une cuvette ronde, les itérés marchent presque en ligne droite vers le minimum. Dans une vallée allongée, les parois sont raides tandis que le fond est plat : tout pas proche du plafond de stabilité imposé par les parois dépasse le fond de la vallée et rebondit d'une paroi à l'autre, tout en progressant à peine le long du fond. Il en résulte la trajectoire en zigzag classique. (La vallée représentée utilise $\mathrm{diag}(1, 20)$ avec $\eta = 0.097$, juste sous son plafond de stabilité $0.1$, ce qui produit les facteurs de contraction indiqués dans la légende.)

<!--en:4d3bf1db-->
![Descente de gradient sur deux formes quadratiques $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$. À gauche : sur une cuvette bien conditionnée, les itérés se dirigent presque en ligne droite vers le minimum. À droite : dans une vallée mal conditionnée, un pas proche du plafond de stabilité fait dépasser et alterner le mode raide (facteur $-0.94$) tandis que l'axe lent ne se contracte que d'un facteur $0.90$ par pas.](../img/mdl-opt-gd-bowl-vs-valley.svg)

<!--en:5aed6a80-->
Les fonctions quadratiques méritent une analyse complète car toute fonction lisse leur ressemble au voisinage d'un minimum strict. Autour d'un minimiseur $\mathbf{x}^\star$ où la hessienne $\mathbf{A}$ est définie positive, le développement de Taylor à l'ordre deux approche $f$ par $f(\mathbf{x}^\star) + \tfrac12 (\mathbf{x}-\mathbf{x}^\star)^\top \mathbf{A}\, (\mathbf{x}-\mathbf{x}^\star)$. En translatant le minimiseur à l'origine et en omettant la constante additive, il reste notre problème modèle :

<!--en:41e611fb-->
Son gradient vaut $\mathbf{A}\mathbf{x}$ et sa hessienne vaut $\mathbf{A}$, de sorte que sa constante de régularité est simplement $L = \lambda_{\max}$. Le rapport de la plus grande courbure à la plus petite,

<!--en:ac051a53-->
est le **nombre de conditionnement** (condition number) du problème. Il vaut $10$ pour notre cuvette initiale $\mathrm{diag}(1, 10)$ et $10^3$ pour le fil conducteur du chapitre. Comme $\mathbf{A}$ est symétrique définie positive, $\kappa$ coïncide avec le rapport des valeurs singulières $\kappa(\mathbf{A})$ introduit dans la :numref:`subsec_mdl-condition-number`.

<!--en:b2a1dc71-->
### Contraction par mode et plafond de stabilité

<!--en:2a04ace3-->
Le mouvement en zigzag de la :numref:`fig_mdl-opt-gd-bowl-vs-valley` provient directement du plafond de pas imposé par la direction la plus raide. Pour cerner ce plafond et voir à quel point il ralentit la direction plate, résolvons exactement la descente de gradient sur une fonction quadratique, en commençant, comme toujours, par une seule variable.

<!--en:d3250905-->
Prenons $f(u) = \tfrac{\lambda}{2} u^2$ avec $\lambda > 0$. Un pas de gradient envoie $u_k$ sur $u_{k+1} = u_k - \eta\lambda u_k$, d'où

<!--en:82e5f3fd-->
Chaque itération multiplie simplement l'erreur par le même facteur scalaire $1 - \eta\lambda$. La convergence a lieu si et seulement si $|1 - \eta\lambda| < 1$, c'est-à-dire $0 < \eta < 2/\lambda$. Au choix idéal $\eta = 1/\lambda$, l'itéré atteint $0$ en un seul pas. Pour $1/\lambda < \eta < 2/\lambda$, le facteur est strictement négatif, si bien que $u_k$ change de signe à chaque pas tout en se contractant vers zéro. Pour $\lambda = 10$, par exemple, $\eta = 0.1$ donne un facteur $0$, $\eta = 0.19$ donne $-0.9$, et $\eta = 0.21$ donne $-1.1$, ce qui diverge.

<!--en:99c3e351-->
La forme quadratique en dimension $d$ conserve exactement la même structure. Comme $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$, la mise à jour de l':eqref:`eq_mdl-opt-gd-step` devient

<!--en:3b20366c-->
Chaque pas applique le même opérateur linéaire, de sorte qu'après $k$ pas $\mathbf{x}_k = (\mathbf{I} - \eta\mathbf{A})^k\mathbf{x}_0$. Comme $\mathbf{A}$ est symétrique, elle admet une base orthonormée de vecteurs propres (:numref:`sec_mdl-eigendecompositions`). Exprimons $\mathbf{x}_k$ dans cette base propre avec les coordonnées $u_i^{(k)}$. La matrice $\mathbf{I} - \eta\mathbf{A}$ partage les mêmes vecteurs propres avec les valeurs propres $1 - \eta\lambda_i$, de sorte que les coordonnées se découplent complètement et évoluent indépendamment :

<!--en:fde67aa1-->
Ainsi, la descente de gradient sur une fonction quadratique en dimension $d$ n'est rien d'autre que $d$ copies indépendantes de la récurrence à une variable, une par valeur propre, ou **mode**. Deux conséquences découlent immédiatement des facteurs $1 - \eta\lambda_i$ :

<!--en:e66e3b1a-->
* **La convergence** exige $|1 - \eta \lambda_i| < 1$ pour chaque mode, ce qui se ramène à $0 < \eta < 2/\lambda_{\max} = 2/L$. Ce seuil est le **plafond de stabilité** (stability ceiling). Sur les fonctions quadratiques, la borne $2/L$ que le lemme de descente garantissait comme suffisante est aussi strictement nécessaire. Si l'on pousse $\eta$ au-delà, le facteur du mode le plus raide descend sous $-1$ : cette coordonnée oscille alors avec une amplitude croissante, même si tous les autres modes décroissent proprement.

<!--en:83bb6276-->
* **La vitesse** est gouvernée par le mode le plus lent. La norme de l'erreur décroît en $\rho(\eta)^k$, où $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ est le **rayon spectral** (spectral radius) de $\mathbf{I} - \eta\mathbf{A}$, c'est-à-dire le plus grand module des valeurs propres.

<!--en:368941cf-->
Sur $\mathbf{A} = \mathrm{diag}(1, 10)$, le plafond de stabilité vaut $\eta = 0.2$. Avant d'exécuter le balayage ci-dessous, prédisez quel pas laisse la plus petite erreur après $60$ itérations à partir de $(1, 1)$ : le choix prudent $0.02$, le favori du lemme de descente $0.1 = 1/L$, ou une valeur plus proche du plafond ?

<!--en:253a9101-->
Le choix prudent $\eta = 0.02$ est sûr mais lent ($\rho = 0.98$, laissant une erreur de $0.3$ après $60$ pas). À $\eta = 0.1$, le mode raide s'annule en un seul pas, mais le mode lent limite encore le taux global à $\rho = 0.9$. Fait intéressant, $\eta = 0.19$ affiche exactement ce même taux $\rho = 0.9$, pour la raison inverse : cette fois, le mode raide oscille avec un facteur $-0.9$. Entre les deux, $\eta = 2/11 \approx 0.182$ équilibre les deux extrêmes et surpasse tous les autres choix de deux ordres de grandeur ($\rho = 0.818$, erreur $8.3 \times 10^{-6}$). Pile au plafond $\eta = 0.2$, le mode raide a un facteur $-1$ et alterne indéfiniment entre $\pm 1$, de sorte que $\|\mathbf{x}_{60}\| = 1.0$. Franchissez légèrement ce seuil à $\eta = 0.21$, et soixante itérations gonflent l'erreur jusqu'à $3 \times 10^{2}$.

<!--en:6d5bee82-->
### Le pas optimal

<!--en:4ae17cd2-->
Dans l'intervalle de stabilité, quel pas fixe $\eta$ converge le plus vite ? Le balayage désigne directement la réponse : équilibrer les deux modes extrêmes. Pour tout $\eta$ fixé, l'application $\lambda \mapsto |1 - \eta\lambda|$ trace un V dont le sommet se situe en $\lambda = 1/\eta$. Sur l'intervalle $[\lambda_{\min}, \lambda_{\max}]$, une fonction en V atteint son maximum à l'une des extrémités, d'où $\rho(\eta) = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$. Une fois que $\eta$ dépasse $1/\lambda_{\max}$, l'augmenter davantage accélère le mode lent en $\lambda_{\min}$ tout en dégradant le mode raide en $\lambda_{\max}$.

<!--en:4f4ad9d4-->
**Proposition (pas fixe optimal sur une forme quadratique).** *Pour $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$, le facteur de convergence $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ est minimisé par*

<!--en:865c33dc-->
**Démonstration.** Pour tout $\eta$, nous avons $\rho(\eta) \ge \max(1 - \eta\lambda_{\min},\, \eta\lambda_{\max} - 1)$, et le maximum de deux nombres est supérieur ou égal à toute combinaison convexe de ceux-ci. Choisir les poids $\lambda_{\max}/(\lambda_{\min}+\lambda_{\max})$ et $\lambda_{\min}/(\lambda_{\min}+\lambda_{\max})$ fait s'annuler exactement les termes en $\eta$ :

<!--en:2b9d00d6-->
L'égalité n'a lieu que lorsque les deux termes coïncident, $1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1$, ce qui donne $\eta = \eta^\star$. En $\eta^\star$, les deux extrémités valent $(\kappa - 1)/(\kappa + 1)$, et la forme en V maintient chaque valeur propre intérieure sous cette hauteur ; la borne est donc atteinte. $\blacksquare$

<!--en:03a7eea2-->
La :numref:`fig_mdl-opt-eta-tent` illustre cette démonstration sur $\mathrm{diag}(1, 10)$ : le V optimal est celui dont les deux extrémités se situent à la même hauteur. Ici $\eta^\star = 2/11$ et $\rho = 9/11 = 0.818$, de sorte que gagner six chiffres significatifs demande $\log 10^6/\log(11/9) \approx 69$ pas. Sur l'exemple fil conducteur du chapitre ($\kappa = 1000$), $\rho = 999/1001$, et ces mêmes six chiffres exigent $6{,}908$ pas.

<!--en:6c436804-->
![Les facteurs de contraction par mode $|1-\eta\lambda|$ forment un V de sommet $\lambda = 1/\eta$, et le facteur de convergence $\rho(\eta)$ est la plus grande de ses valeurs aux valeurs propres extrêmes $\lambda_{\min} = 1$ et $\lambda_{\max} = 10$. Choisir $\eta = 0.1$ élimine immédiatement le mode raide mais laisse le mode lent se contracter à $0.9$ ; le pas optimal $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ égalise les deux extrémités à $(\kappa-1)/(\kappa+1) = 9/11$. Abaisser une extrémité relèverait l'autre.](../img/mdl-opt-eta-tent.svg)

<!--en:65536caa-->
Lorsque $\kappa = 1$ (une cuvette parfaitement ronde), $\rho = 0$ et un seul pas atteint le minimum. Pour $\kappa$ grand, $(\kappa-1)/(\kappa+1) \approx 1 - 2/\kappa$, d'où $\log(1/\rho) \approx 2/\kappa$, et réduire l'erreur d'un facteur $\epsilon$ demande environ $\tfrac{\kappa}{2}\log\tfrac1\epsilon$ itérations : **le nombre d'itérations de la descente de gradient croît linéairement avec le nombre de conditionnement**. Le goulet d'étranglement se résume en une phrase : la stabilité oblige le pas à obéir au mode le plus raide, $\eta \lesssim 2/\lambda_{\max}$, ce qui ne laisse le mode le plus plat progresser que de $\eta\,\lambda_{\min} \approx 2/\kappa$ par itération.

<!--en:31255647-->
En $\eta^\star$, le facteur $\rho$ est même plus fort qu'un taux asymptotique. Sur $\mathrm{diag}(1, 10)$, les deux facteurs par mode valent $+9/11$ et $-9/11$ (la ligne $\eta = 2/11$ du balayage) : le mode lent se contracte de façon monotone tandis que le mode raide alterne en signe. Comme les deux coordonnées diminuent avec la même amplitude, $\|\mathbf{x}_k\|$ se contracte d'un facteur $(\kappa-1)/(\kappa+1)$ à chaque pas individuel, et non pas seulement en moyenne.

<!--en:44b82a2f-->
### Le bord de stabilité

<!--en:2d254bb2-->
Le plafond de stabilité suggère une recette simple pour les réseaux de neurones : calculer l'**acuité** (sharpness), c'est-à-dire la plus grande valeur propre de la hessienne $\lambda_{\max}(\nabla^2 f)$, et fixer $\eta < 2/\lambda_{\max}$. En pratique, l'entraînement d'un réseau de neurones ne coopère pas ainsi, car la hessienne évolue le long de la trajectoire. Sous descente de gradient en lot complet, l'acuité grimpe typiquement jusqu'à atteindre environ $2/\eta$, puis oscille juste autour de ce seuil ; pendant ce temps, la perte diminue sur le long terme bien qu'elle bondisse vers le haut à de nombreux pas individuels :cite:`Cohen.Kaur.Li.ea.2021`. La :numref:`subsec_gd-edge-of-stability` exécute cette expérience sur un petit réseau à activation $\tanh$ et l'examine en détail. Ici, nous posons une question plus ciblée : quelle part de ce comportement notre modèle quadratique explique-t-il ?

<!--en:6f4c89ba-->
Environ la moitié. Dans la base propre de la hessienne, le multiplicateur du mode dominant vaut $1 - \eta\lambda_{\max}$, qui descend sous $-1$ précisément lorsque $\lambda_{\max} > 2/\eta$. Cette coordonnée alterne alors en signe avec une amplitude croissante, ce qui explique comment une perte orientée globalement à la baisse peut présenter des pics lors de pas individuels. Sur une forme quadratique fixe, toutefois, cette croissance s'emballerait jusqu'à l'infini. Ce qui ramène l'acuité vers le bas échappe à l'approximation quadratique : le terme de Taylor d'ordre trois, ignoré par le modèle quadratique, transforme l'oscillation en une dérive graduelle vers des régions plus plates de moindre acuité :cite:`Damian.Nichani.Lee.2023`. L'exercice :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum` montre que l'ajout de momentum déplace ce seuil de stabilité à $(2 + 2\beta)/\eta$.

<!--en:8dcf4f5e-->
### Des formes quadratiques aux fonctions convexes

<!--en:1e769f29-->
Ce qui se généralise au-delà des formes quadratiques est la dépendance linéaire en $\kappa$. Une fonction différentiable est convexe si elle se situe au-dessus de chacun de ses hyperplans tangents, et $\mu$-fortement convexe si elle les domine avec une marge quadratique, $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|^2$ pour tous $\mathbf{x}, \mathbf{y}$ ; la :numref:`sec_mdl-convexity` développe ces deux notions. Si $f$ est $L$-lisse et $\mu$-fortement convexe, alors en chaque point elle est encadrée par deux formes quadratiques de courbures $\mu$ et $L$. Le rapport $\kappa = L/\mu$ remplace $\lambda_{\max}/\lambda_{\min}$, et la descente de gradient avec $\eta = 1/L$ vérifie

<!--en:733f0037-->
ce qui exige de nouveau $O(\kappa\log\tfrac1\epsilon)$ itérations. Si $f$ est lisse et convexe sans être fortement convexe, la descente de gradient converge encore vers l'optimum global, mais au taux sous-linéaire plus lent $O(1/k)$ ; si l'on abandonne complètement la convexité, seule la borne de stationnarité de l':eqref:`eq_mdl-opt-stationarity-rate` subsiste. Les démonstrations s'appuient sur la convexité et sont développées dans la :numref:`subsec_mdl-convergence-rates`, qui compare également ces bornes générales au taux plus fin atteint sur les formes quadratiques.

<!--en:49d722bd-->
## Momentum et accélération

<!--en:a30d1252-->
La descente de gradient requiert $O(\kappa)$ itérations parce qu'un unique pas doit s'adapter simultanément au mode le plus raide et au mode le plus plat. Le momentum conserve une seule évaluation du gradient par pas, mais modifie la règle de mise à jour afin que les deux modes puissent se contracter au même rythme.

<!--en:3d92a1fc-->
### Momentum de la boule lourde

<!--en:5b5bdcfc-->
La géométrie de la vallée suggère aussitôt ce qu'il faut modifier. Le long des parois raides, deux gradients consécutifs pointent dans des sens opposés (le zigzag de la :numref:`fig_mdl-opt-gd-bowl-vs-valley`), si bien que moyenner les gradients récents annule l'oscillation. Le long du fond plat, les gradients consécutifs sont petits mais constamment alignés, de sorte que les accumuler fait gagner de la vitesse. Un mécanisme simple accomplit ces deux effets : doter l'itéré d'une vitesse avec mémoire. Le **momentum de la boule lourde** (heavy-ball momentum) :cite:`Polyak.1964` remplace le pas de gradient ordinaire par

<!--en:c166b355-->
où $\beta \in [0, 1)$ est le paramètre de momentum. La vitesse $\mathbf{v}_k$ est une somme à décroissance exponentielle des gradients passés. Comme $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$, éliminer $\mathbf{v}$ donne la forme équivalente à deux pas

<!--en:a6ffccb9-->
Chaque mise à jour effectue un pas de gradient et ajoute $\beta$ fois le déplacement précédent ; poser $\beta = 0$ redonne la descente de gradient ordinaire.

<!--en:72aeae36-->
Sur une forme quadratique, les modes se découplent une fois encore. Sur un mode unique de gradient $\lambda u_k$, la mise à jour à deux pas s'écrit $u_{k+1} = (1 + \beta - \eta\lambda)\, u_k - \beta\, u_{k-1}$, de sorte que chaque itéré dépend de ses deux prédécesseurs. Une récurrence du second ordre de cette forme est l'analogue discret d'un oscillateur harmonique amorti – une boule lourde roulant dans une cuvette avec un frottement $1 - \beta$ – où $\beta$ règle l'amortissement.

<!--en:3e27f3a6-->
La :numref:`fig_mdl-opt-momentum-damping` présente les trois régimes obtenus sur $\mathrm{diag}(1, 10)$, tous avec le pas optimal de la descente de gradient $\eta = 2/11$. Avec trop peu de momentum, la trajectoire zigzague presque comme la descente de gradient simple. Avec exactement la bonne dose, elle se stabilise en douceur après un unique dépassement. Avec trop de momentum, la boule emporte un excès d'inertie et décrit une spirale autour du minimum. Attachons maintenant des taux de convergence exacts à ces trois régimes, et découvrons qu'atteindre le taux le plus rapide possible exige aussi un pas plus grand.

<!--en:551c4325-->
![Boule lourde sur la vallée $\tfrac12(x^2+10y^2)$ de conditionnement $\kappa=10$, les trois trajectoires utilisant le pas de la descente de gradient $\eta=2/11$. Trop peu de momentum zigzague comme la descente de gradient (le coefficient du mode raide $1+\beta-\eta\lambda_{\max}$ est strictement négatif, ce qui donne une racine réelle strictement négative) ; le choix $\beta$ à amortissement critique pour ce pas est le plus rapide ; trop de momentum tourne en spirale autour du minimum. Atteindre le taux optimal en $\sqrt\kappa$ égal à $0.52$ requiert le pas plus grand $\eta_{\mathrm{HB}}$ de l':eqref:`eq_mdl-opt-hb-tuning`, auquel $\beta=0.05$ divergerait.](../img/mdl-opt-momentum-damping.svg)

<!--en:05b2d0a1-->
### La loi en $\sqrt{\kappa}$

<!--en:dbe43576-->
Nous montrons à présent qu'avec le bon couple $(\eta, \beta)$, chaque mode se contracte au même taux $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. Pour $\kappa = 10$, ce couple optimal vaut $\beta^\star \approx 0.27$ et $\eta_{\mathrm{HB}} \approx 0.23$, abaissant le facteur de contraction de $0.82$ (pour la descente de gradient) à $0.52$, ce qui permet de gagner six chiffres en $27$ pas au lieu de $69$. Fait remarquable, tout le résultat découle d'une unique propriété algébrique portant sur un seul mode.

<!--en:9f2c41b3-->
**Proposition (la boule lourde contracte chaque mode à la vitesse $\sqrt\beta$).** *Soit $0 < \beta < 1$. Sur $f(u) = \tfrac{\lambda}{2}u^2$, les itérés de la boule lourde vérifient $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$. Dès que $(1 - \sqrt\beta)^2 \le \eta\lambda \le (1 + \sqrt\beta)^2$, les deux racines du polynôme caractéristique ont pour module $\sqrt\beta$, et $|u_k| \le C\,k\,\beta^{k/2}$ pour $k \ge 1$ et une constante $C$ dépendant de $u_0$, $u_1$ et $\eta\lambda$. Le facteur linéaire $k$ n'est requis qu'aux deux extrémités, où la racine est double.*

<!--en:85b2d681-->
**Démonstration.** Substituons la solution d'essai $u_k = z^k$ dans la récurrence et divisons par $z^{k-1}$ pour obtenir l'équation caractéristique

<!--en:07bb9106-->
Le produit des deux racines vaut $\beta$. Elles forment un couple complexe conjugué dès que le discriminant $(1 + \beta - \eta\lambda)^2 - 4\beta$ est strictement négatif, c'est-à-dire lorsque $|1 + \beta - \eta\lambda| < 2\sqrt\beta$, ce qui se réécrit $(1 - \sqrt\beta)^2 < \eta\lambda < (1 + \sqrt\beta)^2$. Comme deux complexes conjugués $z, \bar z$ vérifient $|z|^2 = z\bar z = \beta$, les deux racines ont pour module $\sqrt\beta$ indépendamment de $\lambda$, et la solution générale $u_k = a z^k + b \bar z^k$ satisfait $|u_k| \le (|a| + |b|)\beta^{k/2}$. Aux deux extrémités, le discriminant s'annule et nous obtenons une racine réelle double $(1 + \beta - \eta\lambda)/2 = \pm\sqrt\beta$. Une racine double $z$ engendre la solution générale $u_k = (a + bk)z^k$, d'où le facteur supplémentaire $k$. $\blacksquare$

<!--en:035c2353-->
**Corollaire (le réglage).** Plaçons les deux modes extrêmes exactement aux extrémités de l'intervalle à racines complexes : $\eta\lambda_{\min} = (1 - \sqrt\beta)^2$ et $\eta\lambda_{\max} = (1 + \sqrt\beta)^2$. Chaque valeur propre intermédiaire tombe alors dans l'intervalle, de sorte que tous les modes ont des racines de module $\sqrt\beta$. En prenant la racine carrée, il vient $\sqrt{\eta\lambda_{\max}} - \sqrt{\eta\lambda_{\min}} = 2\sqrt\beta$ et $\sqrt{\eta\lambda_{\max}} + \sqrt{\eta\lambda_{\min}} = 2$. Résoudre la seconde équation en $\eta$ puis diviser la première par la seconde donne $\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. Avec le réglage

<!--en:0d2ce7d5-->
la boule lourde contracte chaque mode au taux

<!--en:a3abe1f7-->
Comparez cela avec l':eqref:`eq_mdl-opt-optimal-step` : le momentum remplace $\kappa$ par $\sqrt\kappa$, réduisant la complexité en itérations de $O(\kappa \log \tfrac1\epsilon)$ à $O(\sqrt{\kappa} \log \tfrac1\epsilon)$ :cite:`Polyak.1964`. À $k$ fini, les racines doubles aux deux modes extrêmes ajoutent un léger surcoût logarithmique : l'erreur évolue comme $k\rho^k$, si bien qu'avec $\log(1/\rho) \approx 2/\sqrt\kappa$, atteindre une précision $\epsilon$ revient à résoudre $k \approx \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$, soit la loi asymptotique augmentée d'une correction d'ordre $\sqrt\kappa\log\kappa$.

<!--en:e297c5dc-->
La :numref:`fig_mdl-opt-hb-eigenvalues` rend cette démonstration visuelle pour $\kappa = 10$. À gauche, le module de la racine dominante reste plat à la valeur $\sqrt\beta$ sur tout l'intervalle à racines complexes. À droite, dans le plan complexe, le couple de racines de chaque mode se place exactement sur le cercle de rayon $\sqrt{\beta^\star} = 0.52$, tandis que les multiplicateurs réels de la descente de gradient s'étirent jusqu'à $\pm 0.82$. En permettant aux racines de quitter l'axe réel, le momentum autorise les modes raide et plat à partager un même petit module au lieu de contraindre le mode plat à progresser péniblement à $1 - 2/\kappa$.

<!--en:edabf38e-->
La proposition explique également les taux exacts des trois trajectoires de la :numref:`fig_mdl-opt-momentum-damping`, où $\eta = 2/11$ place les deux modes en $\eta\lambda = 0.18$ et $1.82$. Pour $\beta = 0.85$, les deux modes se trouvent strictement à l'intérieur de l'intervalle : le taux de contraction vaut $\sqrt{0.85} = 0.92$, et les racines complexes produisent le dépassement en spirale. Le plus petit $\beta$ dont l'intervalle capture encore le mode lent, $\beta = (1 - \sqrt{2/11})^2 \approx 0.33$, est le choix le plus rapide pour ce pas, atteignant le taux $0.57$. Pour $\beta = 0.05$, l'intervalle $[0.60, 1.50]$ manque les deux modes : le mode lent obtient une racine réelle $0.81$, tandis que le mode raide reçoit une racine réelle strictement négative qui change de signe à chaque pas, une alternance qu'un oscillateur physique en temps continu ne peut jamais produire.

<!--en:60006109-->
![Boule lourde au réglage de l':eqref:`eq_mdl-opt-hb-tuning` sur l'exemple à $\kappa=10$. (a) Pour $\beta$ fixé, le module de la plus grande racine présente un plateau à $\sqrt\beta$ partout où les racines sont complexes ; le réglage optimal place les deux modes extrêmes aux bornes de cet intervalle. (b) Dans le plan complexe, le couple de racines de chaque mode (étiqueté par sa valeur propre $\lambda$) se trouve sur le cercle de rayon $\sqrt{\beta^\star}=0.52$, tandis que les facteurs de la descente de gradient couvrent $[-0.82,0.82]$ sur l'axe réel. Les modes extrêmes sont des racines doubles, à l'origine du facteur $k$ dans l'erreur.](../img/mdl-opt-hb-eigenvalues.svg)

<!--en:3134804e-->
Gardez toutefois à l'esprit que ce théorème en $\sqrt\kappa$ vaut strictement pour les formes quadratiques. :citet:`Lessard.Recht.Packard.2016` ont construit une fonction unidimensionnelle lisse et fortement convexe sur laquelle la boule lourde munie du réglage de l':eqref:`eq_mdl-opt-hb-tuning` échoue à converger depuis certaines initialisations, piégeant les itérés dans un cycle limite stable (exercice :exref:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`). Ainsi, l'usage répandu du momentum de la boule lourde en apprentissage profond :cite:`Sutskever.Martens.Dahl.ea.2013` repose sur l'approximation quadratique locale et le succès empirique plutôt que sur un théorème de convergence globale.

<!--en:a3c89752-->
### L'anticipation de Nesterov

<!--en:80323b27-->
Une légère modification rétablit une garantie globale : évaluer le gradient non pas à la position courante $\mathbf{x}_k$, mais au point d'anticipation $\mathbf{x}_k + \beta\,\mathbf{v}_k$ où le momentum s'apprête à nous entraîner. Le **gradient accéléré de Nesterov** (Nesterov's accelerated gradient) :cite:`Nesterov.1983` met à jour selon

<!--en:bfc4090c-->
Ce décalage du point d'évaluation est l'unique différence avec la boule lourde. Intuitivement, si le momentum est sur le point d'entraîner l'itéré au-delà du minimum, le gradient au point d'anticipation pointe déjà vers l'amont et freine avant même que le dépassement ne survienne.

<!--en:87987171-->
**Proposition (Nesterov sur les formes quadratiques).** *Soit $\kappa = L/\mu$. Avec $\eta = 1/L$ et $\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$, chaque mode d'une forme quadratique à valeurs propres dans $[\mu, L]$ possède des racines caractéristiques de module au plus $1 - 1/\sqrt\kappa$, avec une racine double sur le mode lent $\lambda = \mu$. En conséquence, l'erreur est bornée par $C\,k\,(1 - 1/\sqrt\kappa)^k$.*

<!--en:2e92f57f-->
**Démonstration.** Sur un seul mode de valeur propre $\lambda$, posons $a = 1 - \eta\lambda \in [0, 1 - 1/\kappa]$. La mise à jour de la vitesse devient $v_{k+1} = a\beta v_k - \eta\lambda u_k$, ce qui donne $u_{k+1} = a u_k + a\beta v_k$. Substituer $v_k = u_k - u_{k-1}$ fournit la récurrence $u_{k+1} = (1 + \beta)a\,u_k - \beta a\,u_{k-1}$, dont le polynôme caractéristique $z^2 - (1 + \beta)a\,z + \beta a$ a pour discriminant $a\,[(1 + \beta)^2 a - 4\beta]$. Pour notre choix de $\beta$, $(1 + \beta)^2 = 4\kappa/(\sqrt\kappa + 1)^2$. Sur le mode lent $a = (\kappa - 1)/\kappa$, le crochet vaut $4(\kappa - 1)/(\sqrt\kappa + 1)^2 - 4\beta = 4\beta - 4\beta = 0$, donnant une racine double en $(1 + \beta)a/2 = (\sqrt\kappa - 1)/\sqrt\kappa = 1 - 1/\sqrt\kappa$. Tout mode plus raide possède un $a$ plus petit, ce qui rend le crochet strictement négatif et produit des racines complexes (ou des racines en $0$ lorsque $a = 0$) de module $\sqrt{\beta a} < \sqrt{\beta(1 - 1/\kappa)} = 1 - 1/\sqrt\kappa$. $\blacksquare$

<!--en:82d7778b-->
Sur les formes quadratiques, le facteur de contraction de Nesterov vaut $0.684$ pour $\kappa = 10$, $0.900$ pour $\kappa = 100$ et $0.968$ pour $\kappa = 1000$, soit un rythme légèrement plus lent que les $0.519$, $0.818$ et $0.939$ de la boule lourde, tout en préservant la même loi d'échelle en $\sqrt\kappa$. Point crucial, contrairement à la boule lourde, la méthode de Nesterov conserve ses garanties au-delà du cas quadratique, que nous énonçons ici sans démonstration :cite:`Nesterov.2018`. Sur toute fonction $\mu$-fortement convexe et $L$-lisse, la mise à jour de Nesterov avec ce même $\beta$ constant vérifie $f(\mathbf{x}_k) - f^\star \le C\,(1 - 1/\sqrt\kappa)^k$. (Attention aux unités : cette inégalité borne l'écart en valeur de fonction $f - f^\star$, qui varie comme le carré de la distance ; son exposant est donc la moitié de celui de la proposition quadratique.) Sur les fonctions convexes lisses sans forte convexité, un programme $\beta_k \to 1$ atteint $f(\mathbf{x}_k) - f^\star = O(1/k^2)$, améliorant le taux $O(1/k)$ de la descente de gradient. De plus, cette vitesse est indépassable en général : aucune méthode construisant ses itérés uniquement à partir des gradients passés ne peut faire mieux que $O(1/k^2)$ ou que la dépendance en $\sqrt\kappa$ dans le pire cas, dès lors que la dimension est grande devant le nombre d'itérations :cite:`Nemirovski.Yudin.1983`. L'exercice :exref:`ex_mdl-gradient-based-optimization-first-order-lower-bound` construit la fonction du pire cas qui établit cette limite.

<!--en:b3f46b77-->
Vérifions maintenant les nombres d'itérations cités au début de la section. Sur $\mathrm{diag}(1, \kappa)$ à partir de $(1, 1)$, gagner six chiffres devrait coûter à la descente de gradient environ $\tfrac{\kappa}{2}\log 10^6 \approx 6.9\,\kappa$ pas, et à la boule lourde un peu plus de $6.9\sqrt\kappa$.

<!--en:e88f2e82-->
Le tableau confirme chaque prédiction. Le nombre de pas de la descente de gradient divisé par $\kappa$ reste fixé à $6.9$, atteignant $6{,}908$ itérations pour $\kappa = 1000$, tandis que la boule lourde termine en seulement $315$ pas. Remarquez que le rapport $k/\sqrt\kappa$ de la boule lourde dérive légèrement vers le haut ($8.5$, $9.3$, $10.0$) car chaque mode extrême possède une racine double : sa matrice d'itération $2\times 2$ forme un bloc de Jordan, une valeur propre répétée associée à un seul vecteur propre (:numref:`subsec_mdl-jordan`), dont la puissance $k$-ième fait apparaître le facteur $k$. La prédiction affinée $k \approx \tfrac{\sqrt\kappa}{2}(\log 10^6 + \log k)$ concorde étroitement ($8.6$, $9.2$, $9.8$), et à $\kappa = 10^4$, la boule lourde effectue $1{,}056$ pas, soit un rapport de $10.6$ (exercice :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`). Les $508$ itérations de Nesterov pour $\kappa = 1000$ s'intercalent nettement entre les deux, exactement comme le prédit son facteur de contraction $0.968$ face au $0.939$ de la boule lourde. Comme les trois méthodes n'évaluent qu'un seul gradient par pas, l'accélération procurée par le momentum ne coûte aucun calcul de gradient supplémentaire. Pourtant, $\sqrt\kappa$ marque aussi la limite de ce que les gradients seuls permettent d'atteindre : d'après la borne inférieure du premier ordre, aucune méthode construite uniquement à partir des gradients passés ne peut la battre en grande dimension. Supprimer complètement la dépendance en $\kappa$ exige un pas qui modélise effectivement la courbure (:numref:`sec_mdl-curvature-methods`).

<!--en:30ac03ff-->
## Résumé

<!--en:f3afa704-->
La régularité plafonne la portée fiable d'un pas de gradient : sur un objectif $L$-lisse, la descente est garantie jusqu'à $\eta = 2/L$. Sur une forme quadratique, le meilleur pas fixe contracte l'erreur d'un facteur $(\kappa - 1)/(\kappa + 1)$ par itération, obligeant le nombre de pas à croître linéairement avec le nombre de conditionnement $\kappa$ car la stabilité est gouvernée par le mode le plus raide tandis que la progression est gouvernée par le mode le plus plat. Le momentum égalise tous les modes au taux de contraction commun $\sqrt\beta$, et son facteur réglé $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ réduit le nombre d'itérations de $O(\kappa)$ à $O(\sqrt\kappa)$ sans coût supplémentaire en évaluations de gradient. Sur les réseaux de neurones, l'acuité monte jusqu'au plafond de stabilité $2/\eta$ du pas choisi, un phénomène que le modèle quadratique n'explique qu'en partie. Trois questions restent ouvertes : ce qu'un optimiseur peut accomplir lorsqu'il modélise directement la courbure (:numref:`sec_mdl-curvature-methods`), à quelles conditions un point stationnaire est assuré d'être un minimum global (:numref:`sec_mdl-convexity`), et ce qui change lorsque les gradients sont bruités (:numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:2294243a-->
## Exercices

<!--en:460959d6-->
1. **Directions de descente préconditionnées.** La proposition de la :numref:`subsec_mdl-descent-directions` mesure la longueur d'une direction à l'aide de la norme euclidienne. Choisir une autre norme conduit à une direction de plus forte pente différente.
    1. Montrez que $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ est une direction de descente pour toute matrice définie positive $\mathbf{P}$.
    1. Mesurez la longueur par $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$. Montrez que le minimiseur de $\nabla f(\mathbf{x})^\top \mathbf{d}$ sous la contrainte $\|\mathbf{d}\|_{\mathbf{P}} = 1$ est proportionnel à $-\mathbf{P}^{-1}\nabla f(\mathbf{x})$, et identifiez la matrice $\mathbf{P}$ qui redonne la direction de Newton $-\big(\nabla^2 f(\mathbf{x})\big)^{-1}\nabla f(\mathbf{x})$, objet de la :numref:`sec_mdl-curvature-methods`. Le changement de variable $\mathbf{u} = \mathbf{P}^{1/2}\mathbf{d}$ ramène le problème au cas euclidien.
   :exlabel:`ex_mdl-gradient-based-optimization-show-that-is-de`

<!--en:3a1f2474-->
1. [code] **Constantes de régularité.** La constante de régularité $L$ de l':eqref:`eq_mdl-opt-smoothness` borne la courbure de $f$, et pour une perte logistique elle peut se calculer directement à partir des données.
    1. Soit $f$ une fonction deux fois continûment différentiable et $L$-lisse. Montrez que $\|\nabla^2 f(\mathbf{x})\,\mathbf{v}\| \le L\,\|\mathbf{v}\|$ pour tous $\mathbf{x}$ et $\mathbf{v}$, et déduisez-en que chaque valeur propre de la hessienne appartient à $[-L, L]$. Cela établit la réciproque de l'équivalence énoncée après l':eqref:`eq_mdl-opt-smoothness`.
    1. Considérez

       $$
       f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\, \mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2
       $$

       avec des étiquettes $y_i = \pm 1$ et $\nu = 0.1$, à savoir la fonction `loss` utilisée dans la cellule de données de la :numref:`subsec_mdl-why-not-newton`, où $\mathbf{x}_i^\top$ est la $i$-ème ligne de $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n = 200$, $d = 5$, à coefficients gaussiens centrés réduits indépendants). Montrez que $L = \lambda_{\max}(\mathbf{X}^\top \mathbf{X})/(4n) + \nu$ est une constante de régularité valide et que la hessienne atteint cette borne en $\mathbf{w} = \mathbf{0}$.
    1. Calculez cette constante $L$ pour une matrice $200 \times 5$ $\mathbf{X}$ à entrées gaussiennes centrées réduites et des étiquettes $y_i \in \{\pm 1\}$ tirées selon $P(y_i = 1) = 1/(1 + \exp(-\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}}))$ pour $\mathbf{w}_{\mathrm{true}} = (1, -2, 1.5, 0, 2)$. Sa valeur ressort proche de $0.4$ à chaque tirage ; expliquez pourquoi à l'aide de l'approximation $\lambda_{\max}(\mathbf{X}^\top\mathbf{X})/n \approx (1 + \sqrt{d/n})^2$ pour des entrées gaussiennes centrées réduites. Comptez combien de pas nécessitent respectivement $\eta = 0.5$ (le pas de référence) et $\eta = 1/L$ à partir de $\mathbf{w} = \mathbf{0}$ pour atteindre $\|\nabla f(\mathbf{w})\| \le 10^{-10}$. Lequel est le plus rapide, et $\eta = 0.5$ reste-t-il inférieur à $2/L$ ?
   :exlabel:`ex_mdl-gradient-based-optimization-smoothness-constants`

<!--en:93c3beac-->
1. [code] **Écrêtage sur la quartique.** Prenez $f(x) = \tfrac14 x^4$ et la mise à jour écrêtée $x \leftarrow x - \eta \min(1, c/|g|)\, g$ avec $g = x^3$.
    1. Montrez que $3x^2 \le 4 + |x|^3$ pour tout $x$, avec égalité en $|x| = 2$, de sorte que $f$ vérifie l':eqref:`eq_mdl-opt-relaxed-smoothness` avec $L_0 = 4$ et $L_1 = 1$. Montrez également qu'aucun $L_0$ ne convient lorsque $L_1 = 0$.
    1. Exécutez la mise à jour écrêtée à partir de $x_0 = 3$ avec $\eta = 0.3$ et $c = 1$, le pas pour lequel l'itération non écrêtée atteignait $6.5 \times 10^{103}$ en six pas. Combien de pas subissent un écrêtage, et de combien chacun d'eux déplace-t-il $x$ ?
    1. Montrez que la mise à jour écrêtée fait décroître $|x|$ à chaque pas, depuis tout point initial $x_0 \neq 0$, dès que $\eta\, c^{2/3} < 2$. Traitez séparément le cas écrêté $|x| > c^{1/3}$ et le cas non écrêté. Pourquoi aucun pas fixe sans écrêtage ne peut-il posséder cette propriété ?
   :exlabel:`ex_mdl-gradient-based-optimization-relaxed-smoothness`

<!--en:b1602e0b-->
1. **Plus forte pente dans d'autres normes.** ● Le problème :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b mesure la longueur par une norme $\|\cdot\|_{\mathbf{P}}$ induite par un produit scalaire. Les normes qui ne proviennent pas d'un produit scalaire produisent des directions de plus forte pente d'une forme très différente.
    1. Trouvez les minimiseurs de $\nabla f(\mathbf{x})^\top \mathbf{d}$ sur $\|\mathbf{d}\|_\infty = 1$ et sur $\|\mathbf{d}\|_1 = 1$, ainsi que leurs pentes minimales, et précisez quand chaque minimiseur est unique.
    1. Supposez que le paramètre soit une matrice dont le gradient $\mathbf{G}$ admet la décomposition en valeurs singulières réduite $\mathbf{G} = \mathbf{U}\, \mathrm{diag}(\sigma_i)\, \mathbf{V}^\top$, que la pente directionnelle de $\mathbf{D}$ soit $\operatorname{tr}(\mathbf{G}^\top \mathbf{D})$, et que la longueur soit mesurée par la norme spectrale $\|\mathbf{D}\|_2$. Montrez que la pente minimale sur $\|\mathbf{D}\|_2 \le 1$ vaut $-\sum_i \sigma_i$, atteinte en $\mathbf{D} = -\mathbf{U} \mathbf{V}^\top$, le facteur polaire que Muon applique à sa matrice de momentum (:numref:`sec_muon`). Écrire $\operatorname{tr}(\mathbf{G}^\top \mathbf{D}) = \sum_i \sigma_i\, \mathbf{u}_i^\top \mathbf{D}\, \mathbf{v}_i$ constitue une première étape utile. Il s'agit du point de vue de plus forte pente développé par :citet:`Bernstein.Newhouse.2024`.
   :exlabel:`ex_mdl-gradient-based-optimization-steepest-other-norms`

<!--en:a6a20331-->
1. [code] **Boule lourde : la racine double et le facteur $k$.** ● Appliquez la boule lourde de l':eqref:`eq_mdl-opt-heavy-ball` à $f(u) = \tfrac{\lambda}{2} u^2$.
    1. Écrivez une itération sous la forme d'une application linéaire sur l'état $(u_k, u_{k-1})$ et montrez que le polynôme caractéristique de sa matrice $2 \times 2$ est donné par l':eqref:`eq_mdl-opt-hb-char-poly`.
    1. Au réglage de l':eqref:`eq_mdl-opt-hb-tuning`, les deux modes extrêmes possèdent les valeurs propres doubles $\sqrt{\beta^\star}$ et $-\sqrt{\beta^\star}$. Montrez que la matrice n'admet alors qu'un seul vecteur propre, et que la puissance $k$-ième du bloc de Jordan $\left(\begin{smallmatrix}\rho&1\\0&\rho\end{smallmatrix}\right)$ a pour coefficient $k\rho^{k-1}$ au-dessus de la diagonale.
    1. Avec $\|\mathbf{e}_k\| \approx k\rho^k$ et $\log(1/\rho) \approx 2/\sqrt\kappa$, résolvez numériquement $k = \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$ pour $\epsilon = 10^{-6}$ et $\kappa \in \{10, 100, 1000\}$, puis comparez $k/\sqrt\kappa$ à la colonne $8.5$, $9.3$, $10.0$ de la cellule consacrée au momentum.
    1. Exécutez la boule lourde de la cellule de momentum pour $\kappa = 10^4$ et comparez son nombre de pas à votre prédiction. Expliquez pourquoi le rapport $k/\sqrt\kappa$ ne se stabilise jamais vers une constante lorsque $\kappa$ croît.
   :exlabel:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`

<!--en:743268cd-->
1. [code] **Boule lourde au-delà des formes quadratiques.** ● :citet:`Lessard.Recht.Packard.2016` définissent une fonction unidimensionnelle par son gradient :

   $$
   \nabla f(x) = \begin{cases} 25x, & x < 1, \\ x + 24, & 1 \le x < 2, \\ 25x - 24, & x \ge 2. \end{cases}
   $$

    1. Montrez que $f$ est $\mu$-fortement convexe avec $\mu = 1$ et $L$-lisse avec $L = 25$.
    1. Exécutez la boule lourde avec le réglage de l':eqref:`eq_mdl-opt-hb-tuning` pendant $300$ pas à partir de $x_0 = 3.3$ avec une vitesse initiale nulle, et exécutez la méthode de Nesterov de l':eqref:`eq_mdl-opt-nesterov` avec $\eta = 1/L$ et $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ depuis le même point initial, où $\kappa = L/\mu$. Tracez $x_k$ en fonction de $k$ pour les deux méthodes.
    1. Les itérés de la boule lourde s'approchent d'un cycle de période trois qui visite deux fois le morceau $x < 1$ et une fois le morceau $x \ge 2$. Exprimez la mise à jour de la boule lourde sur ces morceaux comme un système linéaire portant sur les trois points du cycle, résolvez-le et comparez votre solution à la simulation.
    1. Répétez l'exécution de la boule lourde depuis une grille de points initiaux sur $[-6, 6]$ et indiquez la fraction d'entre eux qui aboutissent sur le cycle. Chaque morceau de $f$ est une fonction quadratique à courbure dans $[\mu, L]$ ; pourquoi l'analyse par mode à l'origine de l':eqref:`eq_mdl-opt-hb-rate` ne s'applique-t-elle pas à $f$ ?
   :exlabel:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`

<!--en:f6efc0e8-->
1. [code] **Une borne inférieure pour les méthodes du premier ordre.** ● Ce problème établit la partie en $O(1/k^2)$ de la borne prouvée par :citet:`Nemirovski.Yudin.1983` et citée dans la :numref:`subsec_mdl-momentum-acceleration` (le cas convexe lisse), en suivant la construction proposée par :citet:`Nesterov.2018`. Ici, une méthode du premier ordre désigne tout algorithme dont les itérés vérifient $\mathbf{x}_k \in \mathbf{x}_0 + \mathrm{span}\{\nabla f(\mathbf{x}_0), \ldots, \nabla f(\mathbf{x}_{k-1})\}$ ; prenez $\mathbf{x}_0 = \mathbf{0}$. Pour $p \le d$, soit $\mathbf{A}_p \in \mathbb{R}^{d \times d}$ la matrice nulle partout sauf sur son bloc principal $p \times p$, qui est tridiagonal avec des $2$ sur la diagonale et des $-1$ sur les deux sous- et sur-diagonales, et définissez

   $$
   f_p(\mathbf{x}) = \frac{L}{4} \left( \tfrac12\, \mathbf{x}^\top \mathbf{A}_p\, \mathbf{x} - x_1 \right).
   $$

    1. Montrez que $f_p$ est convexe et $L$-lisse.
    1. Montrez que si le support de $\mathbf{x}$ est contenu dans les $j$ premières coordonnées, alors le support de $\nabla f_p(\mathbf{x})$ est contenu dans les $j + 1$ premières. Déduisez-en que le $k$-ième itéré de toute méthode du premier ordre a son support contenu dans les $k$ premières coordonnées.
    1. Montrez que le minimiseur de $f_p$ a pour coordonnées $x_i^\star = 1 - i/(p+1)$ pour $i \le p$ et zéro au-delà, que la valeur minimale vaut $-\frac{L}{8}\big(1 - \frac{1}{p+1}\big)$ et que $\|\mathbf{x}^\star\|^2 \le (p+1)/3$.
    1. Soit $2k + 1 \le d$. Les fonctions $f_{2k+1}$ et $f_k$ coïncident sur tous les vecteurs dont le support est porté par les $k$ premières coordonnées. Utilisez ce fait pour montrer que toute méthode du premier ordre appliquée à $f_{2k+1}$ vérifie, en notant $\mathbf{x}^\star$ le minimiseur de $f_{2k+1}$,

       $$
       f_{2k+1}(\mathbf{x}_k) - \min f_{2k+1} \;\ge\; \frac{3L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{32\,(k+1)^2}.
       $$

       Comme la construction impose $d \ge 2k + 1$, la borne régit environ les $d/2$ premières itérations. À dimension fixée, des exécutions très longues peuvent finir par faire mieux asymptotiquement, mais pour des réseaux de neurones dont la dimension $d$ se compte en millions, cette restriction n'est jamais limitante.
    1. Pour $k \in \{5, 10, 25, 50, 100, 200, 400\}$, exécutez $k$ pas de descente de gradient avec $\eta = 1/L$ ainsi que de la mise à jour de Nesterov de l':eqref:`eq_mdl-opt-nesterov` avec $\eta = 1/L$ et $\beta_j = (j-1)/(j+2)$ au pas $j = 1, 2, \ldots$ sur $f_{2k+1}$ avec $d = 2k + 1$, puis divisez chaque écart de sous-optimalité par la borne inférieure. Quel rapport demeure borné lorsque $k$ augmente ?
   :exlabel:`ex_mdl-gradient-based-optimization-first-order-lower-bound`

<!--en:c7a7842b-->
1. [code] **Bord de stabilité avec momentum.** ●● :citet:`Cohen.Kaur.Li.ea.2021` rapportent que lorsqu'on ajoute du momentum, l'acuité se stabilise à un seuil différent de $2/\eta$.
    1. Utilisez la matrice d'itération du problème :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`a pour montrer que la boule lourde de l':eqref:`eq_mdl-opt-heavy-ball` sur $f(x) = \tfrac{\lambda}{2} x^2$ avec $0 \le \beta < 1$ converge si et seulement si $0 < \eta\lambda < 2 + 2\beta$. Établissez l'intervalle de stabilité correspondant pour la mise à jour de Nesterov de l':eqref:`eq_mdl-opt-nesterov`.
    1. Modifiez l'expérience sur le bord de stabilité de la :numref:`subsec_gd-edge-of-stability` afin d'entraîner le modèle avec la boule lourde et avec la mise à jour de Nesterov pour $\beta \in \{0.25, 0.5\}$, en choisissant pour chaque exécution un pas dont le seuil prédit se situe entre $5$ et $12$. Suivez l'évolution de l'acuité par rapport à $2/\eta$ et à votre seuil issu de (a).
    1. Sur quel seuil l'acuité se stabilise-t-elle ? Qu'est-ce que cela implique pour le choix de $\eta$ à partir d'une acuité mesurée à l'initialisation lors d'un entraînement avec momentum ?
   :exlabel:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`

<!--en:5e70b3c6-->
[Discussions](https://d2l.discourse.group/t/36828)

<!--en:5b12aebe-->
Descente de gradient et courbure<br>**plus forte pente · L-régularité · lemme de descente · nombre de conditionnement · momentum de la boule lourde et de Nesterov**

<!--en:8adc0246-->
::: {.slide title="Une direction descendante, trois longueurs de pas"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:9d674010-->
Sur $f(x, y) = \tfrac12(x^2 + 10y^2)$ à partir de $\mathbf{x}_0 = (2, 1)$ ($f = 7, \nabla f = (2, 10)$), $-\nabla f$ fixe la direction tandis que $\eta$ règle la longueur du pas :

<!--en:f335525c-->
- **Trop prudent ($\eta = 0.01$) :** atteint $(1.98, 0.90)$ avec $f = 6.01$, stable mais péniblement lent.

<!--en:54bcab67-->
- **Bien calibré ($\eta = 0.10 = 1/L$) :** élimine le mode raide selon $y$ en un pas ($f = 1.62$), tandis que le mode plat selon $x$ décroît d'un facteur $0.9\times$ par pas.

<!--en:d07795f0-->
- **Trop agressif ($\eta = 0.25 > 2/L$) :** dépasse la paroi raide jusqu'en $(1.50, -1.50)$ ($f = 12.38$) et diverge.

<!--en:785823e8-->
::: {.slide title="Modèle de Taylor du premier ordre et directions de descente"}

<!--en:1558a39d-->
[Plus forte pente]{.kicker}

<!--en:4ad15dd3-->
En développant $f$ autour de $\mathbf{x}$ suivant un vecteur unitaire $\|\mathbf{d}\| = 1$ pour un petit $\eta > 0$ :

<!--en:b83b23ef-->
- **Demi-espace de descente :** toute direction vérifiant $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$ fait diminuer $f$ pour $\eta > 0$ suffisamment petit.

<!--en:0a446eeb-->
- **Optimalité de Cauchy-Schwarz :** $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|$, borne atteinte de manière unique en $\mathbf{d}^\star = -\nabla f(\mathbf{x}) / \|\nabla f(\mathbf{x})\|$.

<!--en:295b0f85-->
::: {.slide title="Comparer les pentes directionnelles sur des pas finis"}

<!--en:1558a39d-2-->
[Plus forte pente]{.kicker}

<!--en:d5a70980-->
Sur $f(x, y) = \tfrac12(x^2 + 10y^2)$ en $(2, 1)$, l'opposé du gradient normalisé vaut $(-0.196, -0.981)$ avec une pente directionnelle $-\|\nabla f\| = -10.198$. Sur un pas court $\eta = 0.01$, les variations réelles de la perte suivent $\eta \nabla f^\top \mathbf{d}$ à moins de $1\%$ près :

<!--en:03f82dcf-->
La différentiabilité seule ne garantit la descente que pour des pas *infinitésimalement* petits. Pour certifier une taille de pas finie $\eta > 0$, il faut borner la rapidité avec laquelle le gradient lui-même peut varier le long du pas.

<!--en:134dbb59-->
::: {.slide title="L-régularité et plafond quadratique global"}

<!--en:b16fe7c7-->
[Régularité]{.kicker}

<!--en:622308cc-->
Une fonction différentiable $f$ est **$L$-lisse** si son gradient est $L$-lipschitzien ($\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$) :

<!--en:65229589-->
- **Critère hessien :** pour les fonctions de classe $C^2$, la $L$-régularité a lieu si et seulement si toutes les valeurs propres de $\nabla^2 f(\mathbf{x})$ appartiennent à $[-L, L]$.

<!--en:fa0b58ec-->
- **Garantie géométrique :** le graphe de $f$ ne s'élève jamais au-dessus de son plan tangent de plus de la parabole isotrope $\tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$.

<!--en:f63f3e6b-->
::: {.slide title="Le lemme de descente et le plafond de pas 2/L"}

<!--en:b16fe7c7-2-->
[Régularité]{.kicker}

<!--en:32fa87b0-->
La substitution de la mise à jour de descente de gradient $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\mathbf{g}_k$ (où $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$) dans le plafond quadratique donne le **lemme de descente** :

<!--en:52f4830a-->
- **Gain linéaire contre pénalité de courbure :** la baisse du premier ordre $-\eta\|\mathbf{g}_k\|^2$ domine pour $\eta$ petit, tandis que la pénalité de courbure du pire cas $+\tfrac{L}{2}\eta^2\|\mathbf{g}_k\|^2$ croît quadratiquement avec $\eta$.

<!--en:d348b669-->
- **Fenêtre de décroissance stricte :** le facteur $\eta(1 - L\eta/2)$ est strictement positif si et seulement si $0 < \eta < 2/L$. En $\eta = 2/L$, le gain linéaire et la pénalité de courbure s'annulent exactement.

<!--en:f670969c-->
- **Pas optimal dans le pire cas :** la minimisation du plafond quadratique sélectionne $\eta = 1/L$, certifiant à chaque pas une baisse d'au moins $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$.

<!--en:3cb4d066-->
::: {.slide title="Visualiser le plafond quadratique le long d'un pas"}

<!--en:b16fe7c7-3-->
[Régularité]{.kicker}

<!--en:9803d732-->
Sur $f(x,y) = \tfrac12(x^2 + 10y^2)$ à partir de $(2, 1)$, on a $L = 10$ et $\|\mathbf{g}_0\|^2 = 104$ :

<!--en:f4683ca5-->
- En $\eta = 1/L = 0.1$, le plafond garantit $f \le 1.8$ et le pas atteint $1.62$.

<!--en:91263d23-->
- Au-delà de $2/L = 0.2$, le plafond dépasse $f(\mathbf{x}_0) = 7$ et, en $\eta = 0.25$, la perte réelle grimpe à $12.375$.

<!--en:d608d0b7-->
::: {.slide title="Trouver des points stationnaires sans convexité"}

<!--en:1f829d82-->
[Garanties non convexes]{.kicker}

<!--en:1b650644-->
Même sur des paysages non convexes, le lemme de descente empêche à lui seul la norme du gradient de rester grande indéfiniment lorsque $f$ est minorée par $f_{\mathrm{low}}$ :

<!--en:f6d74da4-->
- **Télescopage des baisses par pas :** en $\eta = 1/L$, réécrire le lemme de descente sous la forme $\|\mathbf{g}_k\|^2 \le 2L\big(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1})\big)$ et sommer sur $k = 0, \ldots, K-1$ :
  $$\sum_{k=0}^{K-1} \|\nabla f(\mathbf{x}_k)\|^2 \le 2L\big(f(\mathbf{x}_0) - f(\mathbf{x}_K)\big) \le 2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)$$

<!--en:0f81be53-->
- **Vitesse sous-linéaire vers la stationnarité :** comme le minimum sur $K$ pas est inférieur ou égal à la moyenne,
  $$\min_{0 \le k < K} \|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)}{K}$$

<!--en:e7121176-->
Parmi les $K$ premiers itérés, au moins un vérifie $\|\nabla f(\mathbf{x}_k)\| = O(1/\sqrt{K})$, en ne supposant que la $L$-régularité et un minorant de l'objectif.

<!--en:164aba61-->
::: {.slide title="Pourquoi la stationnarité ne garantit pas un minimum"}

<!--en:4585c242-->
[Pièges non convexes]{.kicker}

<!--en:877ea37d-->
Sans convexité, $\nabla f(\mathbf{x}) = \mathbf{0}$ ne permet pas de distinguer un minimum d'un point selle :

<!--en:3287f79a-->
- **Piège du point selle :** $f(x, y) = \tfrac12 x^2 + \cos y$ est minorée par $-1$ et globalement $1$-lisse ($\nabla^2 f = \mathrm{diag}(1, -\cos y)$).

<!--en:da125a4d-->
- **Arrêt en un pas :** à partir de $(1, 0)$ avec $\eta = 1/L = 1$, la descente de gradient atterrit directement en $(0, 0)$, où $\nabla f(0, 0) = \mathbf{0}$.

<!--en:8f60dbb2-->
- **Plateau sous-optimal :** la descente de gradient se fige définitivement au point selle $f(0, 0) = +1$, deux unités au-dessus du minimum global $f(0, \pi) = -1$.

<!--en:0e41449b-->
- **Un accident de mesure nulle :** seuls les départs situés sur la droite $y = 0$ aboutissent ici ; à partir de tout petit $y_0 \neq 0$, la descente de gradient s'échappe vers un minimum.

<!--en:aa97340c-->
::: {.slide title="Recherche linéaire avec rebroussement et règle d'Armijo"}

<!--en:f4b57e7c-->
[Tailles de pas adaptatives]{.kicker}

<!--en:a65dfbd5-->
Lorsque $L$ est inconnu ou varie localement (p. ex. $f(x) = \tfrac14 x^4$), la **recherche linéaire avec rebroussement** divise par deux un pas d'essai $\eta \leftarrow \eta/2$ jusqu'à satisfaction de la condition d'Armijo ($c \in (0, 1)$) :

<!--en:510cf596-->
- **Décroissance suffisante :** accepte $\eta$ dès que la réduction réelle de la perte atteint une fraction $c$ de la baisse linéaire de Taylor.

<!--en:3554e19a-->
- **Terminaison automatique :** réussite garantie dès que $\eta \le 2(1-c)/L_{\mathrm{loc}}$, renvoyant $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ sans connaître $L_{\mathrm{loc}}$.

<!--en:5397076d-->
::: {.slide title="Rebroussement contre pas fixe sur une cuvette quartique"}

<!--en:f4b57e7c-2-->
[Tailles de pas adaptatives]{.kicker}

<!--en:9d711c29-->
Sur $f(x) = \tfrac14 x^4$ à partir de $x_0 = 3$ avec $c = \tfrac12$, la mise à jour $x \mapsto x(1 - \eta x^2)$ contracte $|x|$ si et seulement si $\eta x_0^2 < 2$ ($\eta < 2/9 \approx 0.22$), alors que la courbure locale en $x_0 = 3$ vaut $f''(3) = 27$ :

<!--en:86185a52-->
Un pas fixe $\eta = 0.3$ (sûr près de l'origine) explose jusqu'à $6.5 \times 10^{103}$ en $6$ pas depuis $x_0 = 3$. Le rebroussement démarre à $\eta = 0.031 < 1/27$ et double automatiquement $\eta$ à mesure que l'itéré gagne des régions plus plates près de zéro.

<!--en:46e40197-->
::: {.slide title="Le modèle quadratique et le nombre de conditionnement"}

<!--en:d5f2d7c0-->
[Géométrie quadratique]{.kicker}

<!--en:2ce7919d-->
Au voisinage de tout minimiseur local strict $\mathbf{x}^\star$ de hessienne définie positive $\mathbf{A} = \nabla^2 f(\mathbf{x}^\star) \succ \mathbf{0}$, translater $\mathbf{x}^\star$ à l'origine donne le modèle quadratique canonique :

<!--en:c5c1f4de-->
- **Spectre :** $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max} = L$.

<!--en:5d5cf9bd-->
- **Nombre de conditionnement :** $\kappa = \lambda_{\max} / \lambda_{\min} \ge 1$ mesure le rapport entre la plus forte et la plus faible courbure ($\kappa = 10$ sur la cuvette douce, $\kappa = 1000$ sur l'exemple de référence du chapitre).

<!--en:7a6770fd-->
::: {.slide title="Découplage spectral en récurrences scalaires"}

<!--en:d5f2d7c0-2-->
[Géométrie quadratique]{.kicker}

<!--en:b3282647-->
Comme $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$, la descente de gradient applique l'opérateur linéaire $\mathbf{x}_{k+1} = (\mathbf{I} - \eta\mathbf{A})\mathbf{x}_k$. Décomposer $\mathbf{x}_k$ dans la base propre orthonormée de $\mathbf{A}$ de coordonnées $u_i^{(k)}$ découple entièrement les $d$ variables :

<!--en:655459b9-->
- **Plafond exact de stabilité :** chaque mode se contracte si et seulement si $|1 - \eta\lambda_i| < 1$ pour tout $i$, ce qui impose $0 < \eta < 2/\lambda_{\max} = 2/L$. Le seuil suffisant $2/L$ du lemme de descente est donc aussi *strictement nécessaire* sur les fonctions quadratiques.

<!--en:380f7444-->
- **Le rayon spectral régit la vitesse :** la norme de l'erreur dans le pire cas décroît en $\rho(\eta)^k$, où $\rho(\eta) = \max_i |1 - \eta\lambda_i| = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$ est fixé par les deux valeurs propres extrêmes.

<!--en:c47d427b-->
::: {.slide title="Balayer les pas d'apprentissage autour de la limite de stabilité"}

<!--en:d5f2d7c0-3-->
[Géométrie quadratique]{.kicker}

<!--en:2d4d976f-->
Sur $\mathbf{A} = \mathrm{diag}(1, 10)$ à partir de $\mathbf{x}_0 = (1, 1)$, le plafond de stabilité vaut $2/\lambda_{\max} = 0.20$ :

<!--en:0f2f8d0d-->
- À $\eta = 0.10 = 1/L$, le mode raide s'annule en $1$ pas ($1 - 10\eta = 0$), mais le mode lent se traîne à $1 - \eta = 0.90$.

<!--en:7acf753a-->
- À $\eta = 2/11 \approx 0.182$, les deux modes se contractent d'un facteur $9/11 \approx 0.818$ ($+9/11$ et $-9/11$), réduisant l'erreur à $60$ pas de deux ordres de grandeur.

<!--en:e19e9cb5-->
::: {.slide title="Le pas fixe optimal équilibre les modes extrêmes"}

<!--en:d5f2d7c0-4-->
[Géométrie quadratique]{.kicker}

<!--en:d1d8cfda-->
Comme $\lambda \mapsto |1 - \eta\lambda|$ a une forme en V sur $[\lambda_{\min}, \lambda_{\max}]$, $\rho(\eta)$ est minimisé en égalisant les modules de contraction aux deux extrémités :

<!--en:e2cebd80-->
- **Taux de contraction optimal :**
  $$\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$$

<!--en:2f34e9ee-->
- **Complexité linéaire en itérations :** atteindre $\|\mathbf{x}_k\| \le \epsilon\|\mathbf{x}_0\|$ demande $k \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ pas ($69$ pour $\kappa=10$, $6{,}908$ pour $\kappa=1000$).

<!--en:db51c521-->
::: {.slide title="Entraînement des réseaux de neurones au bord de stabilité"}

<!--en:1977ae3e-->
[Dynamique de l'apprentissage profond]{.kicker}

<!--en:db920d74-->
- **Raidissement progressif :** lors d'une descente de gradient en lot complet sur des réseaux profonds, l'acuité dominante de la hessienne $\lambda_{\max}(\nabla^2 f(\mathbf{x}_k))$ augmente jusqu'à atteindre la limite de stabilité $2/\eta$ et s'y maintient.

<!--en:87430ab3-->
- **Origine des pics de perte :** dès que $\lambda_{\max} > 2/\eta$, le multiplicateur du mode dominant $1 - \eta\lambda_{\max} < -1$ oscille avec une amplitude croissante.

<!--en:995af7ff-->
- **Auto-stabilisation au-delà du quadratique :** les termes de Taylor d'ordre trois couplent l'oscillation aux variations de courbure, guidant l'itéré vers des régions plus plates où $\lambda_{\max} \approx 2/\eta$.

<!--en:d5878e84-->
::: {.slide title="Comment la convexité renforce les garanties de convergence"}

<!--en:612a075e-->
[Hiérarchie des vitesses]{.kicker}

<!--en:94274138-->
Ajouter des hypothèses structurelles sur $f$ fait passer la descente de gradient ($\eta = 1/L$) de la stationnarité locale à l'optimalité globale et à la convergence géométrique :

<!--en:7b13f436-->
| Classe d'objectifs | Hypothèse mathématique | Taux garanti pour $\eta = 1/L$ | Pas pour une précision $\epsilon$ |

<!--en:c1468507-->
| **Non convexe lisse** | $\nabla f$ est $L$-lipschitzien, $f \ge f_{\mathrm{low}}$ | $\min_{k < K}\|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L(f_0 - f_{\mathrm{low}})}{K}$ | $O(1/\epsilon^2)$ pour $\|\nabla f\| \le \epsilon$ |

<!--en:b5cf2347-->
| **Convexe lisse** | $L$-lisse et $\nabla^2 f(\mathbf{x}) \succeq \mathbf{0}$ | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | $O(1/\epsilon)$ pour $f - f^\star \le \epsilon$ |

<!--en:71e414ea-->
| **Fortement convexe** | $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$ ($\kappa = L/\mu$) | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | $O(\kappa \log(1/\epsilon))$ |

<!--en:8e11488b-->
| **Quadratique en $\eta^\star$** | $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $\eta^\star = \frac{2}{\mu + L}$ | $f(\mathbf{x}_k) - f^\star \le \bigl(\frac{\kappa - 1}{\kappa + 1}\bigr)^{2k}(f_0 - f^\star)$ | $\approx \frac{\kappa}{4}\log(1/\epsilon)$ pour $f - f^\star$ |

<!--en:b81f2fe0-->
::: {.slide title="Momentum de la boule lourde : une vitesse avec mémoire"}

<!--en:331a968b-->
[Momentum]{.kicker}

<!--en:e24ed384-->
La descente de gradient demande $O(\kappa)$ pas car une mise à jour sans mémoire ne peut amortir les oscillations raides sans affamer les directions plates. Le **momentum de la boule lourde** de Polyak maintient une vitesse à pondération exponentielle $\mathbf{v}_k$ et met à jour $\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1}$ :

<!--en:faff339e-->
- **Récurrence à deux pas :** éliminer $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$ donne $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla f(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$.

<!--en:48d9cbf3-->
- **Double action :** les gradients opposés le long des parois raides s'annulent ; les gradients alignés le long du fond plat accumulent de la vitesse.

<!--en:87de0bb8-->
::: {.slide title="Polynôme caractéristique d'un mode avec momentum"}

<!--en:e4b5ea71-->
[Analyse du momentum]{.kicker}

<!--en:918df085-->
Dans la base propre d'une forme quadratique $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, chaque mode $u_k$ de valeur propre $\lambda$ obéit à la récurrence linéaire du second ordre $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$. La substitution $u_k = z^k$ conduit à l'équation caractéristique :

<!--en:7c0f438d-->
- **Régime de racines complexes conjuguées :** le discriminant $(1 + \beta - \eta\lambda)^2 - 4\beta$ est négatif ou nul dès que :
  $$(1 - \sqrt{\beta})^2 \le \eta\lambda \le (1 + \sqrt{\beta})^2$$

<!--en:0d95b1e5-->
- **Module égalisé des racines :** lorsque les racines $z, \bar{z}$ sont complexes conjuguées, leur produit vaut le terme constant $z\bar{z} = |z|^2 = \beta$, de sorte que **les deux racines ont pour module $|z| = \sqrt{\beta}$ indépendamment de $\lambda$**.

<!--en:fbc84172-->
- **Racines doubles aux extrémités :** aux deux bornes $\eta\lambda = (1 \pm \sqrt{\beta})^2$, une racine réelle double $z = \pm\sqrt{\beta}$ introduit un préfacteur linéaire $|u_k| \le C\,k\,\beta^{k/2}$.

<!--en:276c8073-->
::: {.slide title="Réglage optimal de la boule lourde et loi en √κ"}

<!--en:e4b5ea71-2-->
[Analyse du momentum]{.kicker}

<!--en:532cab75-->
Placer les valeurs propres extrêmes $\lambda_{\min}$ et $\lambda_{\max}$ exactement aux bornes de l'intervalle à racines complexes, $\eta\lambda_{\min} = (1 - \sqrt{\beta})^2$ et $\eta\lambda_{\max} = (1 + \sqrt{\beta})^2$, place chaque mode sur le cercle de rayon $\sqrt{\beta^\star}$ avec le pas $\eta_{\mathrm{HB}} = 4 / (\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}})^2$ :

<!--en:f57e51b6-->
- **Taux de contraction accéléré :** chaque mode se contracte au taux
  $$\rho_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$$

<!--en:ffa67498-->
- **Gain de vitesse :** la complexité en itérations chute de $O(\kappa\log\tfrac{1}{\epsilon})$ à $O(\sqrt{\kappa}\log\tfrac{1}{\epsilon})$.

<!--en:7b77af16-->
::: {.slide title="Accélération de Nesterov et garanties globales"}

<!--en:fbc4ca8c-->
[Méthodes accélérées]{.kicker}

<!--en:9d86986d-->
Le **gradient accéléré de Nesterov** évalue $\nabla f$ au point d'anticipation $\tilde{\mathbf{x}}_k = \mathbf{x}_k + \beta\mathbf{v}_k$ :

<!--en:52deeb4f-->
- **Freinage anticipé :** si le momentum entraîne l'itéré vers le haut d'une pente, $\nabla f(\tilde{\mathbf{x}}_k)$ pointe vers l'arrière et freine *avant* le dépassement.

<!--en:6fbfbee4-->
- **Taux optimaux au sens minimax :** atteint globalement $O(\sqrt{\kappa}\log(1/\epsilon))$ sur tout objectif $L$-lisse et $\mu$-fortement convexe, et $O(1/k^2)$ sur les objectifs convexes lisses (égalant la borne inférieure de Nemirovski–Yudin).

<!--en:9f8aa561-->
::: {.slide title="Évaluer la croissance du nombre d'itérations selon κ"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:58a88bb3-->
Mesurer le nombre exact d'itérations requis pour atteindre $\|\mathbf{x}_k\| \le 10^{-6}\|\mathbf{x}_0\|$ sur $\mathrm{diag}(1, \kappa)$ depuis $(1, 1)$ confirme les lois d'échelle linéaire en $\kappa$ et en $\sqrt{\kappa}$ :

<!--en:68e0af14-->
- **La descente de gradient** reste ancrée à $k/\kappa \approx 6.9$ ($6{,}908$ pas pour $\kappa = 1000$).

<!--en:349bfd98-->
- **La boule lourde** termine en $315$ pas pour $\kappa = 1000$ ; son rapport $k/\sqrt{\kappa}$ dérive légèrement ($8.5$ $\to$ $10.0$) en raison du préfacteur de racine double du bloc de Jordan $k\rho_{\mathrm{HB}}^k$, en accord avec $k \approx \frac{\sqrt{\kappa}}{2}(\log 10^6 + \log k)$.

<!--en:feabfc93-->
::: {.slide title="Vérification des acquis : pas d'apprentissage et vitesses avec momentum"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:500bb39c-->
Soit l'objectif quadratique $f(x_1, x_2) = \tfrac12(x_1^2 + 100\,x_2^2)$ de valeurs propres $\lambda_{\min} = 1$, $\lambda_{\max} = 100$ ($\kappa = 100$) :

<!--en:afa3b209-->
1. Quels sont le taux d'apprentissage maximal stable pour la descente de gradient, le pas fixe optimal $\eta^\star$ et le facteur de contraction par pas $\rho(\eta^\star)$ ?

<!--en:3abbe8ed-->
2. Environ combien de pas de descente de gradient faut-il pour réduire $\|\mathbf{x}_k\|$ d'un facteur $10^{-6}$ ?

<!--en:78cc9e20-->
3. Quel facteur de contraction $\rho_{\mathrm{HB}}$ atteint le momentum de la boule lourde optimalement réglé, et environ combien de pas lui faut-il (en incluant le terme logarithmique dû à la racine double) ?

<!--en:fa08144f-->
**Réponses :** **(1)** Plafond de stabilité : $2/L = 0.02$. Pas optimal : $\eta^\star = 2/(1 + 100) = 2/101 \approx 0.0198$. Facteur de contraction : $\rho(\eta^\star) = 99/101 \approx 0.9802$. **(2)** $\log(10^6)/\log(101/99) \approx \frac{100}{2}\ln(10^6) \approx 691$ pas. **(3)** Avec $\sqrt{\kappa} = 10$, $\rho_{\mathrm{HB}} = (10 - 1)/(10 + 1) = 9/11 \approx 0.818$. La décroissance géométrique pure prédit $69$ pas, et le facteur de racine double $k\rho_{\mathrm{HB}}^k$ ajoute $\frac{\sqrt{\kappa}}{2}\ln k \approx 24$ pas, ce qui correspond aux $93$ pas mesurés.

<!--en:fdd970e4-->
::: {.slide title="Résumé : méthodes du premier ordre et courbure"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:96a945e3-->
| Méthode / Concept | Règle de pas / Formule | Contraction / Garantie | Idée clé |

<!--en:0a0b4b5e-->
| **Lemme de descente** | $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$, $0 < \eta < 2/L$ | $\Delta f \le -\eta(1 - L\eta/2)\|\mathbf{g}_k\|^2$ | La plus forte courbure $L$ plafonne le pas sûr à $2/L$ |

<!--en:af29671f-->
| **Rebroussement (Armijo)** | Diviser $\eta$ par deux jusqu'à $f(\mathbf{x} - \eta\mathbf{g}) \le f(\mathbf{x}) - c\eta\|\mathbf{g}\|^2$ | Trouve $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ | S'adapte à la courbure locale sans connaître $L$ |

<!--en:afbea15c-->
| **GD à pas fixe optimal** | $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ | $\rho_{\mathrm{GD}} = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$ | Le nombre d'itérations croît linéairement avec $\kappa = L/\mu$ |

<!--en:e05fbbf9-->
| **Momentum de la boule lourde** | $\mathbf{v}_{k+1} = \beta^\star\mathbf{v}_k - \eta_{\mathrm{HB}}\mathbf{g}_k$ | $\rho_{\mathrm{HB}} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$ | Les racines complexes égalisent tous les modes au module $\sqrt{\beta^\star}$ |

<!--en:f12bf86d-->
| **Anticipation de Nesterov** | $\mathbf{v}_{k+1} = \beta\mathbf{v}_k - \frac{1}{L}\nabla f(\mathbf{x}_k + \beta\mathbf{v}_k)$ | $\rho_{\mathrm{NAG}} = 1 - \frac{1}{\sqrt{\kappa}}$ ($O(1/k^2)$ si $\mu=0$) | Atteint globalement le taux optimal $O(\sqrt{\kappa})$ au-delà du quadratique |
