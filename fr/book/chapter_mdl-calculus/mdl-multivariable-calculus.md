<!--en:9042de8d-->
# Calcul différentiel à plusieurs variables

<!--en:d665c952-->
Dans la section précédente, nous avons étudié une perte comme fonction d'un seul poids en maintenant tous les autres poids fixes. L'entraînement réel ne fonctionne jamais ainsi. Chaque pas de descente de gradient déplace légèrement tous les poids à la fois ; nous devons donc savoir comment la perte réagit à un déplacement conjoint, et quel déplacement conjoint la fait diminuer le plus rapidement. Disposer d'un million de pentes distinctes, une par poids, ne suffit pas en soi à répondre à l'une ou l'autre de ces questions.

<!--en:9609d42b-->
Pourtant, sous une hypothèse modeste, ces pentes répondent aux deux. Lorsque la perte est différentiable, le vecteur des pentes, appelé *gradient*, prédit au premier ordre l'effet de tout petit déplacement conjoint et pointe dans la direction de plus forte croissance. Pour aller plus loin et distinguer un minimum local d'un point selle, il nous faut un tableau symétrique de dérivées secondes, la *hessienne*, qui mesure la courbure de la surface. Cette section développe ce que ces deux objets nous apprennent sur une fonction de plusieurs variables. La manière dont un programme calcule effectivement un gradient pour un grand réseau constitue un problème distinct, que la :numref:`sec_mdl-chain-rule-graphs` aborde ensuite.

<!--en:e339dc63-->
La :numref:`sec_calculus` a déjà énoncé les règles de dérivation et mis le gradient en pratique. Ici, nous en posons les fondements, tout comme la :numref:`sec_mdl-single_variable_calculus` l'a fait pour une seule variable : nous démontrons quand l'approximation linéaire est valable et comment les dérivées secondes classent les points critiques. Deux résultats portent l'ensemble de la section : le modèle linéaire à plusieurs variables et le test des dérivées secondes. La courte sous-section sur les plans tangents ainsi que la fin consacrée aux multiplicateurs de Lagrange peuvent être omises sans inconvénient en première lecture. Tout au long de la section, nous mettrons chaque idée à l'épreuve sur un exemple fil rouge : la fonction log-somme-exp à deux variables $f(x, y) = \log(e^x + e^y)$ évaluée en $(0, \log 2)$. Son gradient s'avérera être la fonction softmax bien connue.

<!--en:b50c0c6c-->
## Dérivées partielles et gradient

<!--en:7133f178-->
### Dérivées partielles

<!--en:5dc90f87-->
Si nous figeons tous les poids sauf $w_1$, la perte devient une fonction d'une seule variable. Sa dérivée ordinaire est la *dérivée partielle* $\partial\ell/\partial w_1$ introduite à la :numref:`sec_calculus` : géométriquement, c'est la pente de la tranche unidimensionnelle du graphe de $\ell$ obtenue en ne faisant varier que $w_1$. Tout comme en calcul différentiel à une variable, cette pente prédit l'effet d'une petite variation $\epsilon_1$ portant sur $w_1$ seul,

<!--en:75602cac-->
Calculons les dérivées partielles de notre exemple fil rouge $f(x, y) = \log(e^x + e^y)$. En maintenant $y$ fixe et en dérivant par rapport à $x$, nous obtenons $\partial f/\partial x = e^x/(e^x+e^y)$, et par symétrie $\partial f/\partial y = e^y/(e^x+e^y)$. Au point $(0, \log 2)$, nous avons $e^x = 1$ et $e^y = 2$, d'où $f(0, \log 2) = \log 3 \approx 1.0986$, $\partial f/\partial x = \tfrac13$ et $\partial f/\partial y = \tfrac23$. Autrement dit, une petite variation de $y$ seul fait croître $f$ deux fois plus vite qu'une variation identique de $x$ seul.

<!--en:7a74358f-->
### Différentiabilité et gradient

<!--en:21c17cf5-->
Les dérivées partielles nous donnent la pente le long de chaque axe de coordonnées pris séparément. Elles ne nous disent pas automatiquement ce qui se produit lorsque toutes les coordonnées bougent ensemble, par exemple lorsque nous partons de $(0, \log 2)$ avec un pas $\boldsymbol{\epsilon} = (0.01, -0.03)$. Il est tentant de deviner que les deux variations par coordonnée s'additionnent simplement, donnant $\tfrac13 \cdot 0.01 + \tfrac23 \cdot (-0.03)$. Cette intuition constitue en réalité une affirmation forte sur le comportement de $f$ au voisinage du point, et elle exige une hypothèse.

<!--en:5cf303bd-->
Cette hypothèse est qu'au voisinage de $\mathbf{w}$, la fonction $\ell$ se comporte comme une fonction linéaire à une erreur près qui s'annule plus vite que la taille du pas. Formellement, nous disons que $\ell$ est *différentiable* en $\mathbf{w}$ s'il existe une transformation linéaire $\Lambda$ telle que

<!--en:866dcc0f-->
où $o(\|\boldsymbol{\epsilon}\|)$ désigne tout reste qui, divisé par $\|\boldsymbol{\epsilon}\|$, tend vers zéro lorsque $\boldsymbol{\epsilon} \to \mathbf{0}$.

<!--en:5f3438e4-->
Dès qu'une telle transformation linéaire $\Lambda$ existe, les dérivées partielles la déterminent entièrement. En posant $\boldsymbol{\epsilon} = h\mathbf{e}_i$ dans l':eqref:`eq_mdl-differentiable`, en divisant les deux membres par $h$ et en faisant tendre $h \to 0$, nous obtenons nécessairement $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$. Comme $\Lambda$ est linéaire, son action sur tout déplacement conjoint $\boldsymbol{\epsilon}$ est alors fixée :

<!--en:9f29497a-->
Nous appelons ce vecteur colonne $\nabla_{\mathbf{w}}\ell$ des dérivées partielles le *gradient* de $\ell$. En le reportant dans l':eqref:`eq_mdl-differentiable`, nous obtenons l'approximation linéaire à plusieurs variables

<!--en:036a5e0b-->
Comparons cette expression à l'approximation à une variable $f(x+\epsilon) \approx f(x) + \epsilon f'(x)$ : la structure est identique, la pente scalaire étant remplacée par un vecteur et la multiplication ordinaire par un produit scalaire. Le gradient est l'unique vecteur dont le produit scalaire avec un déplacement donne la variation au premier ordre de $\ell$. De toutes les façons de concevoir un gradient, c'est celle qu'il faut retenir. Dans tout cet ouvrage, nous traitons le gradient comme un vecteur colonne.

<!--en:9064f264-->
En revenant à notre exemple fil rouge en $(0, \log 2)$, nous avons $\nabla f = [\tfrac13, \tfrac23]^\top$. En injectant $\boldsymbol{\epsilon} = (0.01, -0.03)$ dans l':eqref:`eq_mdl-nabla_use`, la prédiction donne $f(0.01, \log 2 - 0.03) \approx \log 3 + \tfrac13 \cdot 0.01 - \tfrac23 \cdot 0.03 \approx 1.081946$. Remarquons qu'en *tout* point $(x, y)$, les deux composantes de $\nabla f$ sont strictement positives et de somme égale à un : le gradient de log-somme-exp est la fonction softmax $\mathbf{p} = \operatorname{softmax}(x, y)$, de composantes $e^x/(e^x+e^y)$ et $e^y/(e^x+e^y)$.

<!--en:95cb5786-->
Il vaut la peine de s'arrêter un instant pour comprendre pourquoi la différentiabilité exige davantage que la simple existence des dérivées partielles. Considérons $f(x, y) = 2xy/(x^2+y^2)$ avec $f(0, 0) = 0$. Le long des deux axes de coordonnées, $f$ est identiquement nulle ; ses deux dérivées partielles à l'origine valent donc $0$, ce qui ne laisse que la fonction constante $0$ comme seul modèle linéaire possible. Pourtant, le long de la diagonale $x = y \neq 0$, nous avons $f(x, x) = 1$ aussi près que nous soyons de l'origine, de sorte qu'aucune approximation linéaire ne peut y être valable. Ici, $f$ n'est même pas continue à l'origine, et l'exercice :exref:`ex_mdl-multivariable-calculus-no-gradient` montre qu'une fonction même continue peut admettre toutes ses dérivées partielles sans pour autant être différentiable.

<!--en:4bb642c6-->
Heureusement, nous avons rarement besoin de vérifier l':eqref:`eq_mdl-differentiable` directement. Une condition suffisante commode est que toutes les dérivées partielles existent dans un voisinage de $\mathbf{w}$ et soient continues en $\mathbf{w}$ :cite:`Rudin.1976`. Comme les dérivées partielles de log-somme-exp sont continues partout, cette fonction est différentiable partout.

<!--en:00caad63-->
La définition de la différentiabilité garantit seulement que l'erreur d'approximation est un $o(\|\boldsymbol{\epsilon}\|)$, c'est-à-dire qu'elle décroît plus vite que $\|\boldsymbol{\epsilon}\|$. À quelle vitesse décroît-elle en pratique ? Avant d'exécuter la cellule suivante, essayez de deviner par quel facteur l'erreur du modèle linéaire diminue lorsque nous divisons par dix le pas $\boldsymbol{\epsilon} = (0.01, -0.03)$. L'expérience ci-dessous le vérifie simplement avec NumPy.

<!--en:e161ad41-->
Pour $\|\boldsymbol{\epsilon}\| \approx 0.03$, le modèle linéaire s'écarte de la vraie valeur de $1.79 \times 10^{-4}$ (seulement à la quatrième décimale), et chaque réduction d'un facteur dix du pas réduit l'écart d'un facteur cent. Cela signifie que l'erreur est du second ordre par rapport au pas, ce qui est nettement plus précis que ce que la seule différentiabilité garantit. Bientôt, la hessienne nous permettra de prédire cet écart avec précision (:numref:`subsec_mdl-second-order-taylor`).

<!--en:f2122ebd-->
### Dérivées directionnelles

<!--en:fab1b612-->
Jusqu'ici, nous avons utilisé le gradient pour prédire l'effet de petits pas. Il donne également la pente instantanée exacte suivant n'importe quelle direction, et non pas uniquement le long des axes de coordonnées. Prenons un vecteur unitaire quelconque $\mathbf{u}$, remplaçons $\boldsymbol{\epsilon} = h\mathbf{u}$ dans l':eqref:`eq_mdl-nabla_use`, divisons par $h$ et faisons tendre $h \to 0$. Le reste en $o(\|h\mathbf{u}\|)$ s'annule, ce qui laisse

<!--en:66f78010-->
La limite à gauche est la *dérivée directionnelle* de $\ell$ suivant $\mathbf{u}$ ; le membre de droite indique qu'il s'agit simplement de la projection du gradient sur $\mathbf{u}$. Un seul vecteur encode ainsi simultanément la pente dans toutes les directions possibles.

<!--en:5d5cd1b1-->
Trois directions pour notre exemple fil rouge en $(0, \log 2)$ illustrent toute l'étendue des comportements possibles. Le long de la diagonale $\mathbf{u} = (1, 1)/\sqrt{2}$, la pente vaut $(\tfrac13 + \tfrac23)/\sqrt{2} = 1/\sqrt{2} \approx 0.707$. En réalité, cette pente est la même en *tout* point, car $f(x+t, y+t) = \log\bigl(e^t(e^x+e^y)\bigr) = f(x, y) + t$ : avancer d'une distance $\sqrt{2}\,t$ le long de la diagonale augmente toujours $f$ de $t$. En pointant directement à l'opposé du gradient, suivant $\mathbf{u} = -(1, 2)/\sqrt{5}$, on obtient la pente $-(\tfrac13 + \tfrac43)/\sqrt{5} = -\sqrt{5}/3 \approx -0.745$. Enfin, suivant $\mathbf{u} = (2, -1)/\sqrt{5}$, la pente vaut $(\tfrac23 - \tfrac23)/\sqrt{5} = 0$, de sorte qu'au premier ordre $f$ ne varie pas du tout dans cette direction.

<!--en:a4ad7a20-->
## La géométrie des gradients

<!--en:500b6622-->
### Plus forte pente descendante

<!--en:d27dcf6d-->
La descente de gradient (:numref:`sec_linear_regression`) déplace légèrement les paramètres dans la direction suivant laquelle la perte diminue le plus vite. D'après l':eqref:`eq_mdl-directional-derivative`, nous cherchons le vecteur unitaire $\mathbf{v}$ dont la projection $\mathbf{v}\cdot\nabla\ell$ est aussi négative que possible. La :numref:`sec_calculus` a identifié cette direction à partir du cosinus de l'angle entre $\mathbf{v}$ et le gradient ; l'inégalité de Cauchy-Schwarz en fournit une démonstration encore plus directe et confirme que cette direction est unique.

<!--en:e8815def-->
**Proposition (plus forte croissance et plus forte descente).** *En tout point où $\nabla \ell \neq \mathbf{0}$, parmi tous les vecteurs unitaires $\mathbf{v}$, la dérivée directionnelle $\mathbf{v}\cdot\nabla \ell$ est maximisée par $\mathbf{v} = \nabla\ell/\|\nabla\ell\|$ et minimisée par $\mathbf{v} = -\nabla\ell/\|\nabla\ell\|$. Ainsi, $+\nabla \ell$ est la direction de plus forte croissance et $-\nabla \ell$ est la direction de plus forte descente.*

<!--en:d5b6b0f0-->
**Démonstration.** L'inégalité de Cauchy-Schwarz (:numref:`sec_mdl-geometry-linear-algebraic-ops`) affirme que $|\mathbf{v}\cdot\mathbf{g}| \le \|\mathbf{v}\|\|\mathbf{g}\|$, avec égalité si et seulement si $\mathbf{v}$ et $\mathbf{g}$ sont colinéaires. Pour un vecteur unitaire $\mathbf{v}$ et $\mathbf{g} = \nabla \ell$, cela s'écrit

<!--en:e1cca1c3-->
Chaque borne est atteinte de manière unique par un vecteur unitaire colinéaire à $\nabla \ell$ : la borne supérieure par $\mathbf{v} = \nabla \ell/\|\nabla \ell\|$ et la borne inférieure par $\mathbf{v} = -\nabla \ell/\|\nabla \ell\|$. $\blacksquare$

<!--en:46f8d59e-->
Dans notre exemple fil rouge en $(0, \log 2)$, la direction de plus forte descente est $-(1, 2)/\sqrt{5}$, de pente $-\|\nabla f\| = -\sqrt{5}/3 \approx -0.745$, soit la plus négative des trois pentes calculées à l'instant. Effectuer un pas suivant $-\nabla_{\mathbf{w}} \ell$ donne la mise à jour habituelle de la descente de gradient

<!--en:20cbf4ef-->
Remarquons que cette mise à jour ne normalise pas le gradient. La longueur de son pas vaut $\eta\|\nabla\ell\|$, ce qui diminue naturellement à mesure que le gradient se réduit à l'approche d'un minimum.

<!--en:5472a183-->
Il est facile d'oublier que le terme « unitaire » dans la proposition désigne une longueur *euclidienne* égale à un, et qu'il s'agit là d'un choix de modélisation plutôt que d'une loi de la nature. Si nous contraignons plutôt chaque coordonnée du pas à avoir une valeur absolue d'au plus un, le pas de plus forte descente devient $-\operatorname{sign}(\nabla \ell)$ appliqué coordonnée par coordonnée. En $(0, \log 2)$, ce pas est $(-1, -1)$, de pente $-(\tfrac13 + \tfrac23) = -1$. Les optimiseurs adaptatifs tels qu'Adam, qui divisent chaque coordonnée de la mise à jour par une estimation glissante de son échelle (:numref:`chap_optimization`), se comportent bien davantage comme ce pas de signe que comme la descente de plus forte pente euclidienne. L'exercice :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` étudie la plus forte descente pour d'autres normes.

<!--en:73afaf3f-->
### Gradients et ensembles de niveau

<!--en:7da5b9ec-->
Nous pouvons également lire le gradient directement sur une carte de lignes de niveau, sans même parler de pas. Un *ensemble de niveau* de $\ell$ est l'ensemble de tous les points où $\ell$ prend une valeur fixée $c$. Comme un déplacement le long d'un ensemble de niveau maintient $\ell$ constante, la dérivée directionnelle suivant toute direction tangente doit s'annuler.

<!--en:dde884f0-->
**Proposition (les gradients sont normaux aux ensembles de niveau).** *Soit $\ell$ différentiable en $\mathbf{x}$. Alors $\nabla \ell(\mathbf{x})$ est orthogonal à toute direction tangente en $\mathbf{x}$ à l'ensemble de niveau $\{\mathbf{x}' : \ell(\mathbf{x}') = c\}$ passant par $\mathbf{x}$.*

<!--en:2e27f53d-->
**Démonstration.** Un vecteur $\mathbf{v}$ est *tangent* à l'ensemble de niveau en $\mathbf{x}$ si $\mathbf{v} = \boldsymbol{\gamma}'(0)$ pour une certaine courbe différentiable $\boldsymbol{\gamma}(t)$ tracée dans l'ensemble de niveau telle que $\boldsymbol{\gamma}(0) = \mathbf{x}$. Le long d'une telle courbe, $\ell(\boldsymbol{\gamma}(t)) = c$ pour tout $t$, de sorte que la dérivée de $t \mapsto \ell(\boldsymbol{\gamma}(t))$ en $t = 0$ doit être nulle. Au premier ordre, $\boldsymbol{\gamma}(t) = \mathbf{x} + t\mathbf{v} + o(t)$, si bien que l':eqref:`eq_mdl-nabla_use` nous indique que cette dérivée vaut $\mathbf{v}\cdot\nabla \ell(\mathbf{x})$. Par conséquent, $\mathbf{v}\cdot\nabla \ell(\mathbf{x}) = 0$. $\blacksquare$

<!--en:5183af45-->
Vérifions-le sur notre exemple fil rouge. L'ensemble de niveau de $f$ passant par $(0, \log 2)$ est la courbe $e^x + e^y = 3$. En dérivant le long de celle-ci, nous obtenons $e^x\,dx + e^y\,dy = 0$, si bien que la direction tangente en $(0, \log 2)$ est $(e^y, -e^x) = (2, -1)$. Le produit scalaire avec le gradient confirme que $(2, -1)\cdot(\tfrac13, \tfrac23) = 0$, ce qui correspond bien à la direction de pente nulle trouvée plus haut.

<!--en:af3ecb54-->
Sur une carte de lignes de niveau, le gradient coupe donc chaque courbe de niveau à angle droit et pointe vers les valeurs croissantes. De plus, si deux courbes de niveau voisines diffèrent de $\Delta c$ et sont séparées d'une distance $d$, la pente transversalement à celles-ci vaut environ $\Delta c/d$ ; le gradient est donc le plus long là où les courbes de niveau sont les plus resserrées (:numref:`fig_mdl-cal-gradient-field`).

<!--en:6bb54c29-->
![Courbes de niveau d'une perte $\ell$ (en gris) accompagnées de $\nabla \ell$ en plusieurs points. Chaque gradient est normal à sa courbe de niveau, pointe vers les valeurs supérieures et atteint sa plus grande norme là où les courbes de niveau sont les plus resserrées.](../img/mdl-cal-gradient-field.svg)

<!--en:52d86457-->
### Plans tangents

<!--en:e52694e6-->
Si nous supprimons le terme d'erreur de l'approximation linéaire de l':eqref:`eq_mdl-nabla_use` et notons $z$ la hauteur prédite, nous obtenons le *plan tangent* au graphe de $f$ en $\mathbf{x}_0$,

<!--en:08cb7848-->
Pour notre exemple fil rouge en $(0, \log 2)$, ce plan a pour équation $z = \log 3 + \tfrac13 x + \tfrac23 (y - \log 2)$. En réécrivant l':eqref:`eq_mdl-tangent_plane` sous la forme $\nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$, on voit immédiatement que le vecteur $[\nabla f(\mathbf{x}_0), -1]^\top$ est normal au plan tangent dans l'espace $(\mathbf{x}, z)$. En omettant sa coordonnée de hauteur, il reste $\nabla f(\mathbf{x}_0)$, qui est la normale à la courbe de niveau dans le plan de base (:numref:`fig_mdl-tangent-plane`).

<!--en:ae25551e-->
![Une surface $z = f(\mathbf{x})$ (en bleu) et son plan tangent en un point (en orange). Le vecteur $[-\nabla f, 1]$, opposé de $[\nabla f, -1]$, est normal au plan (flèche noire). Omettre la coordonnée de hauteur laisse un multiple de $\nabla f$, qui dans le plan de base (flèche orange) est normal à la courbe de niveau passant par ce point (en noir).](../img/mdl-cal-tangent-plane.svg)

<!--en:bba23847-->
### Points critiques

<!--en:786f5445-->
Les pertes de l'apprentissage profond sont bien trop complexes pour être minimisées sous forme fermée, mais le modèle linéaire fournit néanmoins une condition nécessaire à laquelle tout minimum doit obéir, et la descente de gradient s'immobilise précisément là où cette condition est vérifiée. Dans toute cette discussion, supposons $f$ définie sur $\mathbb{R}^n$ tout entier et différentiable en $\mathbf{x}_0$.

<!--en:063e4186-->
Si $\nabla f(\mathbf{x}_0) \neq \mathbf{0}$, nous pouvons avancer en sens opposé en posant $\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x}_0)$ avec $\eta > 0$. D'après l':eqref:`eq_mdl-nabla_use`, la variation correspondante de $f$ vaut $-\eta\|\nabla f(\mathbf{x}_0)\|^2 + o(\eta)$, quantité strictement négative pour tout $\eta$ suffisamment petit. Ainsi, $\mathbf{x}_0$ ne peut être un minimum local ; en répétant le raisonnement avec $+\eta$, nous voyons qu'il ne peut pas non plus être un maximum local. Par conséquent, **en tout minimum ou maximum local, $\nabla f(\mathbf{x}_0) = \mathbf{0}$.** Les points où le gradient s'annule sont appelés *points critiques*. Cette condition du premier ordre est nécessaire mais non suffisante, et l'exemple suivant montre ce qu'il faut de plus pour être certain d'avoir trouvé un extremum global.

<!--en:547e3db0-->
Considérons $\psi(x, y) = x e^{-x^2-y^2}$, une surface présentant une colline strictement positive pour $x > 0$ et un creux symétrique strictement négatif pour $x < 0$. Ses dérivées partielles sont

<!--en:7971326b-->
Annuler la seconde dérivée partielle impose soit $x = 0$, soit $y = 0$. Comme $x = 0$ rend la première dérivée partielle égale à $e^{-y^2} \neq 0$, nous devons avoir $y = 0$, puis $1 - 2x^2 = 0$ donne $x = \pm 1/\sqrt{2}$. Les deux points critiques prennent les valeurs $\psi(\mp 1/\sqrt{2}, 0) = \mp e^{-1/2}/\sqrt{2} \approx \mp 0.4289$.

<!--en:04843eea-->
Pour conclure que $(-1/\sqrt{2}, 0)$ est le minimum *global*, il nous faut toutefois savoir au préalable qu'un minimum global existe. Hors du disque de rayon $R = 2$, la décroissance exponentielle impose $|\psi| \le R e^{-R^2} < 0.04$, tandis qu'à l'intérieur du disque $\psi(-1/\sqrt{2}, 0) \approx -0.43$. Comme $\psi$ est continue, elle atteint son minimum sur le disque fermé ; puisque ce minimum est inférieur à $-0.04$, il ne peut se trouver sur le bord et constitue nécessairement un minimum global de $\psi$ sur $\mathbb{R}^2$ tout entier, donc un point critique. La comparaison de nos deux candidats identifie $(-1/\sqrt{2}, 0)$ comme le minimum global, et le même argument identifie $(+1/\sqrt{2}, 0)$ comme le maximum global. Si l'on omet la vérification d'existence, le raisonnement s'effondre : $x^3$ possède un unique point critique mais n'admet de minimum nulle part.

<!--en:1bd324ae-->
Notons également ce que l'information du premier ordre ne permet pas de faire : le minimum comme le maximum ont un gradient nul, de sorte que le gradient seul ne peut les distinguer. Pour cela, nous nous tournons vers les dérivées secondes (:numref:`subsec_mdl-second-derivative-test`).

<!--en:02e03698-->
## La hessienne

<!--en:2afa2b9f-->
### Symétrie de la hessienne

<!--en:b49b02b8-->
Le modèle linéaire ne capture que le comportement au premier ordre. Qu'un point critique soit un minimum, un maximum ou ni l'un ni l'autre dépend de la façon dont la surface s'incurve par rapport à son plan tangent, et la courbure est mesurée par les dérivées secondes. Une fonction de $n$ variables possède $n^2$ dérivées partielles secondes,

<!--en:0c3bccd8-->
que nous rassemblons dans la matrice *hessienne*

<!--en:82a7531b-->
Le coefficient $(i, j)$ mesure la vitesse de variation de la $j$-e pente lorsque nous nous déplaçons suivant la coordonnée $x_i$. La hessienne se note également $\nabla^2 f$, et lorsque la fonction et le point sont clairs d'après le contexte, nous écrivons simplement $\mathbf{H}$.

<!--en:134409d4-->
Pour la fonction log-somme-exp, posons $(x_1, x_2) = (x, y)$ et dérivons une seconde fois les composantes du softmax $p_i = e^{x_i}/(e^{x_1}+e^{x_2})$. La règle du quotient donne $\partial p_i/\partial x_j = p_i\delta_{ij} - p_ip_j$, où $\delta_{ij}$ vaut $1$ lorsque $i = j$ et $0$ sinon. Sous forme matricielle,

<!--en:75497027-->
Cette matrice $2 \times 2$ admet la valeur propre $0$ suivant $(1, 1)$ et la valeur propre $\tfrac49$ suivant $(1, -1)$. La valeur propre nulle correspond à ce que nous avions déjà observé : le long de la diagonale $(1, 1)$, $f(x+t, y+t) = f(x, y) + t$ est entièrement linéaire et ne présente aucune courbure. Nous retrouverons cette hessienne semi-définie positive et singulière lors du test des dérivées secondes.

<!--en:92ea69bb-->
Les $n^2$ coefficients d'une hessienne ne sont pas indépendants. Dès que $f$ est deux fois continûment différentiable, l'ordre de dérivation n'a aucune importance et la hessienne est symétrique : c'est un résultat classique connu sous le nom de théorème de Clairaut-Schwarz :cite:`Rudin.1976`. Cette symétrie est cruciale : elle garantit des valeurs propres réelles et des vecteurs propres orthogonaux grâce au théorème spectral (:numref:`sec_mdl-eigendecompositions`), ce qui rend possible le test des dérivées secondes.

<!--en:103ee04b-->
**Proposition (symétrie de la hessienne ; Clairaut-Schwarz).** *Supposons que les dérivées partielles premières de $f$ ainsi que les dérivées partielles croisées $\frac{\partial^2 f}{\partial x_i \partial x_j}$ et $\frac{\partial^2 f}{\partial x_j \partial x_i}$ existent au voisinage de $\mathbf{x}$, et que ces dérivées partielles croisées soient continues en $\mathbf{x}$. Alors*

<!--en:ee15da65-->
*Lorsque cette égalité vaut pour tous $i, j$, la hessienne est symétrique : $\mathbf{H}_f = \mathbf{H}_f^\top$.*

<!--en:e3e96e43-->
**Démonstration.** L'idée consiste à exprimer les deux dérivées partielles croisées comme limites d'une *même* quantité, la différence seconde symétrique

<!--en:c6a7b59c-->
qui reste manifestement inchangée lorsque nous échangeons $i$ et $j$. Notre tâche consiste à exprimer $\Delta_h$ comme une dérivée partielle croisée évaluée en un point voisin. Définissons la fonction d'une variable $\varphi(t) = f(\mathbf{x}+t\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+t\mathbf{e}_i)$, de sorte que $h^2\Delta_h = \varphi(h)-\varphi(0)$. En appliquant deux fois le théorème des accroissements finis (:numref:`sec_mdl-mvt`), d'abord à $\varphi$ puis suivant $x_j$ à la différence des dérivées partielles premières figurant dans $\varphi'$, nous obtenons des réels $\tau$ et $\sigma$ compris entre $0$ et $h$ tels que

<!--en:272b6d9c-->
Ainsi, $\Delta_h = \frac{\partial^2 f}{\partial x_j \partial x_i}(\boldsymbol{\xi}_h)$ en un point $\boldsymbol{\xi}_h$ situé à l'intérieur du carré de sommets opposés $\mathbf{x}$ et $\mathbf{x} + h\mathbf{e}_i + h\mathbf{e}_j$, à une distance d'au plus $\sqrt{2}\,|h|$ de $\mathbf{x}$. Échanger les rôles de $i$ et $j$ laisse $\Delta_h$ inchangé et fournit $\Delta_h = \frac{\partial^2 f}{\partial x_i \partial x_j}(\boldsymbol{\xi}'_h)$ en un autre point du même carré. Lorsque $h \to 0$, la continuité des dérivées partielles croisées en $\mathbf{x}$ envoie ces deux expressions vers les deux dérivées partielles croisées en $\mathbf{x}$. Comme elles coïncident pour tout $h$, leurs limites coïncident nécessairement aussi. $\blacksquare$

<!--en:11f2dc33-->
L'hypothèse de continuité est strictement indispensable : il existe des fonctions dont les dérivées partielles croisées existent partout mais cessent d'être continues à l'origine, où elles diffèrent.

<!--en:1dff931d-->
### L'approximation de Taylor d'ordre deux

<!--en:c69bc4fe-->
Tout comme le gradient fournit la meilleure approximation linéaire de $f$, la hessienne en fournit la meilleure approximation *quadratique*. Pour comprendre d'où proviennent les coefficients, il est utile de les lire d'abord sur un polynôme quadratique exact. Prenons $f(x_1, x_2) = a + b_1x_1 + b_2x_2 + c_{11}x_1^{2} + c_{12}x_1x_2 + c_{22}x_2^{2}$. Évaluer sa valeur, son gradient et sa hessienne issue de l':eqref:`eq_mdl-hess_def` à l'origine donne

<!--en:07fb403d-->
et l'assemblage de ces pièces restitue exactement le polynôme : $f(\mathbf{x}) = f(\mathbf{0}) + \nabla f(\mathbf{0}) \cdot \mathbf{x} + \tfrac12\mathbf{x}^\top \mathbf{H}_f(\mathbf{0})\, \mathbf{x}$. Le facteur $\tfrac12$ compense simplement le facteur $2$ produit par la dérivation d'un carré.

<!--en:16751e39-->
Pour une fonction générale $f$, cette expression quadratique n'est plus exacte, mais restreindre $f$ à un segment de droite permet d'en mesurer la précision. Supposons $f$ deux fois continûment différentiable au voisinage du segment reliant $\mathbf{x}_0$ à $\mathbf{x}$. Notons le déplacement $\boldsymbol{\delta} = \mathbf{x} - \mathbf{x}_0$ et considérons la tranche à une variable $\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$. D'après le modèle linéaire de l':eqref:`eq_mdl-nabla_use`, sa dérivée première vaut $\varphi'(t) = \sum_i \frac{\partial f}{\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i$. Comme chaque dérivée partielle de cette somme est elle-même différentiable, appliquer une seconde fois la même étape fournit la dérivée seconde : $\varphi''(t) = \sum_{i,j} \delta_j\frac{\partial^2 f}{\partial x_j\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i = \boldsymbol{\delta}^\top \mathbf{H}_f(\mathbf{x}_0 + t\boldsymbol{\delta})\,\boldsymbol{\delta}$.

<!--en:ef94d952-->
Appliquons maintenant la formule de Taylor à une variable avec reste de Lagrange (:numref:`subsec_mdl-taylor-series`) à l'ordre un à la fonction $\varphi$ entre $0$ et $1$ : il existe un certain $\tau \in (0, 1)$ tel que $\varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(\tau)$. En revenant à $f$, nous obtenons

<!--en:a0630ce3-->
Cette identité est exacte, au prix d'une évaluation de la hessienne en un point intermédiaire inconnu $\boldsymbol{\xi}$ du segment plutôt qu'en $\mathbf{x}_0$. Comme les dérivées partielles secondes sont continues, remplacer $\mathbf{H}_f(\boldsymbol{\xi})$ par $\mathbf{H}_f(\mathbf{x}_0)$ modifie le terme quadratique d'au plus $\tfrac12\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}_f(\mathbf{x}_0)\|\,\|\boldsymbol{\delta}\|^2 = o(\|\boldsymbol{\delta}\|^2)$. Nous obtenons ainsi l'*approximation de Taylor d'ordre deux* :

<!--en:e7499c49-->
Ce modèle quadratique ne s'écarte de $f$ que d'une erreur qui s'annule plus vite que le carré de la taille du pas, et c'est l'unique fonction quadratique possédant cette propriété. Dès que $f$ admet des dérivées troisièmes continues, l'erreur est d'ordre trois par rapport au pas.

<!--en:90c65b03-->
Le long d'une direction quelconque $\mathbf{v}$, un déplacement $t\mathbf{v}$ produit un terme quadratique égal à $\tfrac{t^2}{2}\mathbf{v}^\top\mathbf{H}\mathbf{v}$. Le nombre $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \tfrac{d^2}{dt^2}f(\mathbf{x}_0 + t\mathbf{v})\big|_{t=0}$ est la *dérivée directionnelle seconde* : il mesure la courbure de la tranche de $f$ suivant $\mathbf{v}$.

<!--en:7e6611aa-->
Nous pouvons désormais expliquer l'écart laissé par le modèle linéaire dans notre première cellule de code. Pour le pas $\boldsymbol{\epsilon} = (0.01, -0.03)$ à partir de $(0, \log 2)$, la hessienne de l':eqref:`eq_mdl-lse-hessian` prédit une correction du second ordre égale à $\tfrac12\boldsymbol{\epsilon}^\top\mathbf{H}\boldsymbol{\epsilon} = \tfrac19(\epsilon_1 - \epsilon_2)^2 = \tfrac19 (0.04)^2 \approx 1.78 \times 10^{-4}$, ce qui correspond étroitement à l'écart mesuré de $1.786 \times 10^{-4}$. Vérifions par le code à la fois les valeurs propres de $\mathbf{H}$ et les écarts prédits.

<!--en:8acdc02d-->
La matrice comme ses valeurs propres, $0$ et $\tfrac49$, concordent avec l':eqref:`eq_mdl-lse-hessian`. Les écarts prédits de $1.7778 \times 10^{-4}$ et $1.7778 \times 10^{-6}$ coïncident avec les valeurs mesurées $1.786 \times 10^{-4}$ et $1.779 \times 10^{-6}$ à deux ou trois chiffres significatifs près. Le léger résidu d'environ $10^{-6}$ sur le premier écart provient du terme d'ordre trois, et lorsque le pas est réduit d'un facteur dix, ce résidu est divisé par environ mille, disparaissant au-delà des décimales affichées.

<!--en:bb925f99-->
Dans l'exemple log-somme-exp, une direction était entièrement plate. Examinons à présent une fonction qui s'incurve dans les deux directions : $\psi(x, y) = xe^{-x^2-y^2}$ au point de base $\mathbf{x}_0 = (-1, 0)$. D'après les dérivées partielles calculées plus haut, $\psi(-1, 0) = -e^{-1}$ et $\nabla \psi(-1, 0) = (-e^{-1}, 0)$, et une dérivation supplémentaire donne $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$. En reportant ces expressions dans l':eqref:`eq_mdl-second_taylor`, nous obtenons le modèle quadratique $q(x, y) = e^{-1}\bigl(-1 - (x+1) + (x+1)^2 + y^2\bigr)$. Comme le montre la :numref:`fig_mdl-taylor-quadratic`, la surface et son approximation quadratique sont presque indiscernables au voisinage de $(-1, 0)$ avant de s'écarter plus loin.

<!--en:6b6b4742-->
![La surface $z = xe^{-x^2-y^2}$ (en bleu) et son modèle quadratique de Taylor d'ordre deux au point de base $(-1, 0)$ (en orange). Les deux coïncident en valeur, pente et courbure en ce point ; elles sont donc quasi indiscernables près du point de base avant de se séparer à plus grande distance.](../img/mdl-cal-taylor-quadratic.svg)

<!--en:c8a7b475-->
Si l'erreur de ce modèle quadratique est bien d'ordre trois, doubler la taille du pas devrait multiplier l'écart par huit environ. La cellule suivante évalue $\psi$ et $q$ pour des pas de taille $d$ sur chaque coordonnée à partir de $(-1, 0)$ afin de le vérifier.

<!--en:db07343c-->
Comme prévu, l'écart s'annule au point de base, et doubler le pas de $0.05$ à $0.1$ le multiplie par un facteur juste inférieur à huit (de $0.000119$ à $0.000921$), conformément à un reste du troisième ordre. Ajuster ce modèle quadratique local et sauter directement à *son* minimum à chaque itération constitue la méthode de Newton, que la :numref:`subsec_mdl-newton` a présentée à une variable et que la :numref:`subsec_gd-newton` développe comme optimiseur à plusieurs variables.

<!--en:9c91f467-->
### Le test des dérivées secondes

<!--en:dc9e1acd-->
En un point critique $\mathbf{x}_0$, le terme linéaire de l':eqref:`eq_mdl-second_taylor` disparaît. Au voisinage de $\mathbf{x}_0$, la fonction se comporte donc comme son terme quadratique à une erreur en $o(\|\mathbf{x} - \mathbf{x}_0\|^2)$ près ; ainsi, le fait que $f$ croisse ou décroisse lorsque nous nous éloignons dans une direction $\mathbf{v}$ est gouverné par le signe de la forme quadratique $\mathbf{v}^\top\mathbf{H}\mathbf{v}$, pourvu que cette courbure soit non nulle.

<!--en:c8fc0703-->
Les valeurs propres de $\mathbf{H}$ organisent clairement ces signes. Comme $\mathbf{H}$ est symétrique, le théorème spectral (:numref:`sec_mdl-eigendecompositions`) garantit l'existence d'une base orthonormée de vecteurs propres $\mathbf{q}_i$ associés à des valeurs propres réelles $\lambda_i$. Développée dans cette base, la forme quadratique devient une simple somme pondérée de carrés :

<!--en:17c69ad4-->
Cette formule permet de lire d'un coup d'œil la géométrie locale. Si chaque $\lambda_i > 0$, la courbure est strictement positive dans toutes les directions et vaut au moins $\lambda_{\min}\|\mathbf{v}\|^2$. Si les valeurs propres sont de signes opposés, la surface s'incurve vers le haut suivant certains vecteurs propres et vers le bas suivant d'autres.

<!--en:d90e5c7f-->
**Proposition (conditions du second ordre).** *Soit $f$ deux fois continûment différentiable au voisinage d'un point critique $\mathbf{x}_0$, et notons $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$.*

<!--en:e2a9cbcb-->
1. *Si $\mathbf{x}_0$ est un minimum local, alors $\mathbf{H} \succeq 0$ (toutes les valeurs propres sont $\ge 0$).*

<!--en:cb1fc083-->
2. *Si $\mathbf{H} \succ 0$ (toutes les valeurs propres sont $> 0$), alors $\mathbf{x}_0$ est un minimum local strict.*

<!--en:6bd2b7a4-->
3. *Si $\mathbf{H}$ possède des valeurs propres des deux signes, alors $\mathbf{x}_0$ n'est ni un minimum local ni un maximum local, indépendamment d'éventuelles valeurs propres nulles : c'est un point selle.*

<!--en:c7980fe2-->
*Les énoncés correspondants pour les maximums s'obtiennent en appliquant la proposition à $-f$. Lorsque $\mathbf{H}$ est singulière et semi-définie, ni le cas 2 ni le cas 3 ne s'applique, et le test des dérivées secondes ne permet pas de conclure.*

<!--en:e74fe08c-->
**Démonstration.** (1) Supposons au contraire que $\mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$ pour une certaine direction $\mathbf{v}$. La tranche à une variable $\varphi(t) = f(\mathbf{x}_0 + t\mathbf{v})$ vérifie $\varphi'(0) = \nabla f(\mathbf{x}_0)\cdot\mathbf{v} = 0$ et $\varphi''(0) = \mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$. D'après le test de la dérivée seconde à une variable, $\varphi$ admet un maximum local strict en $t = 0$, si bien que $f$ prend des valeurs strictement inférieures à $f(\mathbf{x}_0)$ arbitrairement près de $\mathbf{x}_0$, ce qui contredit l'hypothèse que $\mathbf{x}_0$ est un minimum local.

<!--en:268cc3ef-->
(2) C'est l'étape qui demande le plus de soin, car il nous faut contrôler le reste uniformément dans toutes les directions à la fois. En utilisant l'identité de Taylor exacte avec $\nabla f(\mathbf{x}_0) = \mathbf{0}$, nous avons $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) = \tfrac12 \boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$ pour un certain $\boldsymbol{\xi}$ appartenant au segment reliant $\mathbf{x}_0$ à $\mathbf{x}_0 + \boldsymbol{\delta}$. Décomposons la hessienne sous la forme $\mathbf{H}_f(\boldsymbol{\xi}) = \mathbf{H} + \bigl(\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\bigr)$. D'après l':eqref:`eq_mdl-quadform-eig`, le terme principal vérifie $\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta} \ge \lambda_{\min}\|\boldsymbol{\delta}\|^2$. Par continuité des dérivées partielles secondes, $\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\| \le \tfrac12\lambda_{\min}$ pour tout $\boldsymbol{\delta}$ suffisamment petit. En combinant ces deux bornes, nous obtenons $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac12\bigl(\lambda_{\min} - \tfrac12\lambda_{\min}\bigr)\|\boldsymbol{\delta}\|^2 = \tfrac14\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$ pour tout $\boldsymbol{\delta} \neq \mathbf{0}$ suffisamment petit.

<!--en:982c362b-->
(3) Suivant un vecteur propre associé à $\lambda > 0$, la tranche $\varphi$ vérifie $\varphi'(0) = 0$ et $\varphi''(0) = \lambda > 0$, de sorte que $f$ prend des valeurs strictement supérieures à $f(\mathbf{x}_0)$ arbitrairement près de $\mathbf{x}_0$. Suivant un vecteur propre associé à $\lambda < 0$, elle prend des valeurs strictement inférieures. $\blacksquare$

<!--en:38887e85-->
Des trois affirmations, la deuxième est celle qu'il faut retenir, et la seule dont la démonstration exige un véritable travail. Notons également que le cas indéterminé n'est pas qu'une curiosité théorique : suivant un vecteur propre associé à la valeur propre zéro, le modèle quadratique est entièrement plat, laissant les termes d'ordre supérieur décider du comportement local. Par exemple, $x^2 + y^4$ et $x^2 - y^4$ partagent la même hessienne $\operatorname{diag}(2, 0)$ à l'origine, alors que la première y admet un minimum strict et la seconde un point selle (l'exercice :exref:`ex_mdl-multivariable-calculus-flat` pousse ce phénomène encore plus loin). La :numref:`fig_mdl-cal-second-derivative-test` illustre les quatre cas sur les modèles quadratiques issus de nos exemples fil rouge.

<!--en:c2d40d5c-->
![Courbes de niveau du modèle quadratique $\tfrac12\mathbf{v}^\top\mathbf{H}\mathbf{v}$ (en gris), directions de ses vecteurs propres avec leurs valeurs propres (en pointillés) et flèches de descente $-\mathbf{H}\mathbf{v}$ (en rouge). (a) $\mathbf{H}\succ 0$ : un minimum, toutes les flèches de descente pointent vers l'intérieur. (b) $\mathbf{H}\prec 0$ : un maximum. (c) Indéfinie : un point selle ; la descente converge suivant un vecteur propre et s'éloigne suivant l'autre. (d) Singulière et semi-définie : le modèle quadratique est plat suivant le vecteur propre associé à zéro, et le second ordre ne permet pas de conclure.](../img/mdl-cal-second-derivative-test.svg)

<!--en:70d2d1a3-->
Dans la :numref:`fig_mdl-cal-second-derivative-test`, le panneau (a) montre la hessienne de $\psi$ en $(-1/\sqrt{2}, 0)$, qui vaut $e^{-1/2}\operatorname{diag}(2\sqrt{2}, \sqrt{2})$, tandis que le panneau (b) montre son opposée en $(+1/\sqrt{2}, 0)$. Le panneau (c) représente l'origine pour $x^4 + y^4 - 4xy$, dont la hessienne est $\left(\begin{smallmatrix} 0 & -4 \\ -4 & 0 \end{smallmatrix}\right)$. Le panneau (d) réutilise la hessienne de log-somme-exp de l':eqref:`eq_mdl-lse-hessian` uniquement à titre d'exemple matriciel : la fonction log-somme-exp elle-même n'admet aucun point critique, car son gradient, la fonction softmax, ne s'annule jamais.

<!--en:668d5c21-->
Que se passe-t-il lorsque nous implémentons numériquement le test des dérivées secondes et l'exécutons en présence d'une direction plate ? Une hessienne construite par différences finies ne produit presque jamais une valeur propre exactement nulle ; nous devons donc choisir une tolérance en deçà de laquelle une valeur propre est traitée comme nulle. Dans la cellule suivante, la différence croisée centrée `fxy` correspond à la différence seconde de l':eqref:`eq_mdl-second-difference` avec un pas $2h$ ancré en $(x-h, y-h)$.

<!--en:b10167e7-->
En $(-1/\sqrt{2}, 0)$, les valeurs propres ressortent à $0.858$ et $1.716$ (ce qui correspond à $\sqrt{2}e^{-1/2}$ et $2\sqrt{2}e^{-1/2}$), confirmant le minimum global trouvé précédemment. En $(+1/\sqrt{2}, 0)$, toutes deux changent de signe, confirmant un maximum. À l'origine de $x^4 + y^4 - 4xy$, les valeurs propres valent $\pm 4$, ce qui donne un point selle dont les directions de montée et de descente, $(1, -1)$ et $(1, 1)$, sont tournées par rapport aux axes de coordonnées. Le quatrième point est le plus instructif. À l'origine de $x^2 + y^4$, les différences finies renvoient $2h^2 = 2 \times 10^{-8}$ suivant la direction plate ; comme cette valeur se situe sous notre seuil de tolérance, le programme signale à juste titre un test « non concluant », bien que l'origine soit un minimum strict. L'information du second ordre est tout simplement aveugle à la croissance d'ordre quatre, et seule la tolérance empêche le test numérique de prétendre le contraire.

<!--en:f99c801e-->
### Les points selles en grande dimension

<!--en:fd6c0cb3-->
En dimension $n$, un minimum local exige que les $n$ valeurs propres de la hessienne soient positives ou nulles, et un minimum non dégénéré exige que toutes les $n$ soient strictement positives. Si les signes des valeurs propres en un point critique aléatoire se comportaient comme des lancers de pièce indépendants, les $n$ valeurs propres tomberaient toutes du côté strictement positif avec une probabilité $2^{-n}$, déjà infime dès que $n$ est grand.

<!--en:f6774257-->
De façon surprenante, cette heuristique du lancer de pièce *surestime* en réalité la probabilité de trouver un minimum. Considérons des matrices symétriques aléatoires issues de l'ensemble orthogonal gaussien, dont les coefficients diagonaux ont une variance double de celle des coefficients hors diagonale. Déjà pour $n = 2$, la probabilité exacte que les deux valeurs propres soient strictement positives vaut $(1 - 1/\sqrt{2})/2 \approx 0.146$ au lieu de $0.25$ (exercice :exref:`ex_mdl-multivariable-calculus-random-hessians`). Pour $n$ grand, cette probabilité décroît bien plus vite qu'exponentiellement, en $\exp\bigl(-\tfrac{\ln 3}{4}n^2\bigr)$ :cite:`Dean.Majumdar.2006`, car les valeurs propres d'une matrice symétrique aléatoire se repoussent mutuellement et ne se regroupent presque jamais d'un même côté de zéro.

<!--en:f3f27090-->
Dans les paysages aléatoires en grande dimension, les points critiques situés à des valeurs typiques (élevées) de la fonction sont donc dans leur immense majorité des points selles. Ce n'est qu'aux basses valeurs de la fonction que le spectre de la hessienne se décale vers des valeurs propres strictement positives, permettant aux minimums de commencer à dominer :cite:`Bray.Dean.2007`. Les réseaux de neurones présentent le même comportement : lorsque la méthode de Newton localise des points critiques sur la surface de perte de petits réseaux, les points critiques de perte élevée sont des points selles :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`. En pratique, lorsqu'un optimiseur stagne à un niveau de perte élevé, un mauvais minimum local constitue l'explication la moins probable. L'optimiseur peut s'attarder près d'un point selle ou, plus souvent encore, traverser une région mal conditionnée dans laquelle le gradient n'est nullement petit.

<!--en:74573f56-->
## Optimisation sous contrainte et multiplicateurs de Lagrange

<!--en:92f59f8e-->
Jusqu'à présent, nos variables étaient libres d'évoluer dans n'importe quelle direction. De nombreux problèmes d'apprentissage automatique restreignent au contraire les paramètres à une surface : des poids normalisés de longueur unité, des probabilités contraintes à avoir une somme égale à un, ou encore le point d'une courbe le plus proche de l'origine. Dans tous ces cas, nous cherchons à minimiser $f(\mathbf{x})$ sous une contrainte $g(\mathbf{x}) = c$. La condition sans contrainte $\nabla f = \mathbf{0}$ n'est plus valable, car au meilleur point réalisable $\nabla f$ n'a aucune raison de s'annuler ; il suffit qu'il ne produise aucune décroissance au premier ordre le long des déplacements qui demeurent sur la surface de contrainte. De façon remarquable, la condition qui remplace $\nabla f = \mathbf{0}$ découle directement de la géométrie des ensembles de niveau, sans recourir à aucune dérivée seconde.

<!--en:20b5305b-->
Supposons $f$ et $g$ différentiables. En un point réalisable, les déplacements infinitésimaux admissibles sont les directions $\mathbf{v}$ tangentes à la surface de contrainte $\{g = c\}$. En un minimiseur local sous contrainte $\mathbf{x}^\star$, aucun déplacement admissible ne peut faire décroître $f$ au premier ordre, de sorte que $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star) \ge 0$ pour toute direction tangente $\mathbf{v}$. Comme $-\mathbf{v}$ est également tangente, l'égalité s'impose : $\nabla f(\mathbf{x}^\star)$ est orthogonal à toute direction tangente. D'après notre proposition sur les ensembles de niveau, $\nabla g(\mathbf{x}^\star)$ est lui aussi orthogonal à toute direction tangente, ce qui force les deux gradients à être colinéaires.

<!--en:af1fec9d-->
**Proposition (condition de Lagrange).** *Soit $\mathbf{x}^\star$ un minimiseur local de $f$ sur $\{\mathbf{x} : g(\mathbf{x}) = c\}$. Supposons que $f$ soit différentiable en $\mathbf{x}^\star$, que $g$ soit continûment différentiable au voisinage de $\mathbf{x}^\star$ et que $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$. Alors il existe un scalaire $\mu$, appelé multiplicateur de Lagrange, tel que*

<!--en:f5ce028e-->
**Démonstration.** La démonstration repose sur une propriété géométrique de l'ensemble de contrainte. Sous les deux dernières hypothèses, $\{g = c\}$ est une surface lisse au voisinage de $\mathbf{x}^\star$, et tout vecteur $\mathbf{v}$ vérifiant $\nabla g(\mathbf{x}^\star)\cdot\mathbf{v} = 0$ est la vitesse $\boldsymbol{\gamma}'(0)$ d'une courbe différentiable $\boldsymbol{\gamma}$ tracée dans $\{g = c\}$ telle que $\boldsymbol{\gamma}(0) = \mathbf{x}^\star$ :cite:`Rudin.1976`. Le long d'une telle courbe, la fonction d'une variable $t \mapsto f(\boldsymbol{\gamma}(t))$ admet un minimum local en $t = 0$, si bien que sa dérivée en ce point doit s'annuler. Exactement comme dans la démonstration sur les ensembles de niveau, cette dérivée vaut $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star)$. Par conséquent, $\nabla f(\mathbf{x}^\star)$ est orthogonal à tout l'hyperplan des vecteurs $\mathbf{v}$ orthogonaux à $\nabla g(\mathbf{x}^\star)$. Les seuls vecteurs orthogonaux à cet hyperplan étant les multiples scalaires de $\nabla g(\mathbf{x}^\star)$, nous avons $\nabla f(\mathbf{x}^\star) = \mu\nabla g(\mathbf{x}^\star)$. $\blacksquare$

<!--en:2568b0a5-->
Géométriquement, en un optimum sous contrainte, les gradients de $f$ et de $g$ sont parallèles, ce qui signifie que l'ensemble de niveau de $f$ passant par $\mathbf{x}^\star$ est tangent à la surface de contrainte. Algébriquement, associer les $n$ équations de l':eqref:`eq_mdl-lagrange-condition` à la contrainte $g(\mathbf{x}) = c$ fournit $n + 1$ équations à $n + 1$ inconnues $\mathbf{x}$ et $\mu$.

<!--en:6f721060-->
À titre d'exemple concret, cherchons les points de l'hyperbole $xy = 1$ les plus proches de l'origine : nous voulons minimiser $f(x, y) = x^2 + y^2$ sous la contrainte $g(x, y) = xy = 1$. Les gradients valent $\nabla f = (2x, 2y)$ et $\nabla g = (y, x)$, et $\nabla g \neq \mathbf{0}$ en tout point de l'hyperbole. La condition de Lagrange donne $2x = \mu y$ et $2y = \mu x$. En reportant la seconde équation dans la première, nous obtenons $4x = \mu^2 x$, soit $x(4 - \mu^2) = 0$. Comme $x = 0$ est impossible sur $xy = 1$, nous devons avoir $\mu = \pm 2$. Le choix $\mu = -2$ impose $y = -x$ et donc $xy = -x^2 = 1$, équation sans solution réelle. Il reste $\mu = 2$ et $x = y$, ce qui donne les deux candidats $(1, 1)$ et $(-1, -1)$, tous deux associés à $f = 2$. Comme $f = x^2 + 1/x^2$ croît sans borne lorsque $x \to 0$ ou $|x| \to \infty$ sur chaque branche, un minimum global existe nécessairement ; ces deux points sont donc bien les plus proches de l'origine. En $(1, 1)$, le cercle $x^2 + y^2 = 2$ épouse tangentiellement l'hyperbole, et $\nabla f = (2, 2) = 2\,\nabla g$ (:numref:`fig_mdl-lagrange-tangency`).

<!--en:4fce73a6-->
![Le point de $xy = 1$ le plus proche de l'origine. En $(1, 1)$, le cercle $x^2+y^2=2$ est tangent à l'hyperbole et $\nabla f = (2,2) = 2\nabla g$, soit $\mu = 2$ ; la solution symétrique $(-1,-1)$ se situe hors du cadre. En un point réalisable non optimal, les deux gradients pointent dans des directions différentes et $\nabla f$ conserve une composante le long de la contrainte.](../img/mdl-cal-lagrange-tangency.svg)

<!--en:a8a6a271-->
L'hyperbole rend la géométrie facile à illustrer, mais le même outil nous ramène directement à notre exemple fil rouge. Considérons la maximisation de $\mathbf{z}\cdot\mathbf{p} - \sum_i p_i\log p_i$ sur les vecteurs de probabilités $\mathbf{p}$ soumis à la contrainte $\sum_i p_i = 1$. Écrire la condition de Lagrange donne $z_i - \log p_i - 1 = \mu$ pour chaque coordonnée $i$, ce qui implique $p_i \propto e^{z_i}$. La distribution de probabilité optimale est donc le softmax, et la valeur maximale atteinte est la fonction log-somme-exp (:numref:`sec_mdl-lagrangian-duality`).

<!--en:d64b21bc-->
L'hypothèse de régularité $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ ne peut être abandonnée : sans elle, un multiplicateur de Lagrange peut tout simplement ne pas exister (l'exercice :exref:`ex_mdl-multivariable-calculus-rayleigh` en fournit un contre-exemple limpide). Plus loin, la :numref:`sec_mdl-constrained-optimization-duality` étend cette condition aux contraintes d'inégalité au moyen des conditions KKT, et la :numref:`sec_mdl-lagrangian-duality` développe le problème dual.

<!--en:f272a6fc-->
Chaque résultat de cette section supposait le gradient déjà connu. Pour une formule à deux variables au tableau noir, le calculer à la main ne demande aucun effort. Pour un réseau de neurones comptant un million de poids, obtenir le gradient efficacement constitue toute la difficulté.

<!--en:30ac03ff-->
## Résumé

<!--en:c5a25a9a-->
Une fonction différentiable varie, au premier ordre, selon le produit scalaire du pas par son gradient ; la simple existence des dérivées partielles ne suffit pas à le garantir. Géométriquement, l'opposé du gradient pointe dans la direction de plus forte descente, et le gradient est normal à tout ensemble de niveau. À l'ordre supérieur, la matrice symétrique hessienne définit l'approximation quadratique locale : en un point critique, les signes de ses valeurs propres distinguent minimums, maximums et points selles, tandis qu'une hessienne singulière semi-définie laisse le test sans conclusion. Lorsque les variables sont restreintes à une surface de contrainte $g(\mathbf{x}) = c$, la géométrie des ensembles de niveau remplace $\nabla f = \mathbf{0}$ par la condition de Lagrange $\nabla f = \mu\nabla g$.

<!--en:2294243a-->
## Exercices

<!--en:9541909e-->
1. **Dérivées directionnelles sans gradient.** Soit $f(x, y) = x^2 y / (x^2 + y^2)$ pour $(x, y) \neq (0, 0)$ et $f(0, 0) = 0$.
    1. Montrez que $f$ est continue à l'origine.
    1. Calculez les deux dérivées partielles de $f$ à l'origine ainsi que sa dérivée directionnelle en ce point suivant tout vecteur unitaire $\mathbf{u} = [\cos\theta, \sin\theta]^\top$.
    1. Montrez qu'aucun vecteur $\mathbf{g}$ ne fournit ces dérivées directionnelles sous la forme du produit scalaire $\mathbf{u}\cdot\mathbf{g}$, de sorte que $f$ n'est pas différentiable à l'origine. Quelle hypothèse de la condition suffisante de différentiabilité de la :numref:`subsec_mdl-gradient` est mise en défaut ? Que montre cette fonction que le contre-exemple $2xy/(x^2+y^2)$ de cette sous-section ne montrait pas ?
   :exlabel:`ex_mdl-multivariable-calculus-no-gradient`

<!--en:472b9572-->
1. **Gradients d'une cuvette allongée.** Soit $f(x, y) = x^2 + \kappa y^2$ avec $\kappa \ge 1$. Son minimiseur est l'origine, et $\kappa$ mesure à quel point $f$ s'incurve plus fortement suivant $y$ que suivant $x$.
    1. Trouvez une direction tangente à la courbe de niveau de $f$ passant par $(1, 1)$, vérifiez qu'elle est orthogonale à $\nabla f(1, 1)$ et calculez l'angle entre $-\nabla f(1, 1)$ et la direction $-[1, 1]^\top$ reliant $(1, 1)$ au minimiseur. En quels points $(x, y) \neq (0, 0)$ l'opposé du gradient pointe-t-il directement vers le minimiseur ?
    1. Trouvez la plus petite valeur du cosinus de cet angle sur l'ensemble des points $(x, y) \neq (0, 0)$, ainsi que les points où elle est atteinte. (Indication : posez $\rho = y/x$ et minimisez par rapport à $\rho$.) Évaluez cette valeur pour $\kappa = 10$. Qu'implique ce résultat pour un pas de descente de gradient sur une telle perte lorsque $\kappa$ augmente ?

<!--en:01af43f9-->
1. **Directions plates.**
    1. Donnez trois fonctions de $(x, y)$ ayant un point critique à l'origine avec pour hessienne $\operatorname{diag}(2, 0)$ en ce point : l'une admettant un minimum local strict, une deuxième un minimum local non strict, et une troisième sans minimum local.
    1. La fonction $f(x, y) = (x - y^2)(x - 2y^2)$ a également pour hessienne $\operatorname{diag}(2, 0)$ à l'origine. Montrez que sa restriction à toute droite passant par l'origine y admet un minimum local strict. Esquissez la région du plan où $f < 0$, et montrez que l'origine n'est pourtant pas un minimum local de $f$. Qu'est-ce que cela implique lorsqu'on teste un point critique en sondant la perte suivant quelques directions seulement ?
    1. La *selle de singe* $f(x, y) = x^3 - 3xy^2$ possède un point critique à l'origine. Calculez sa hessienne en ce point, écrivez $f$ en coordonnées polaires et déterminez les directions suivant lesquelles $f$ décroît. Comment $\|\nabla f\|$ varie-t-elle avec la distance à l'origine, par rapport au point selle $x^2 - y^2$ ? Qu'implique cette différence pour une descente de gradient initialisée près de chacun de ces deux points selles ?
   :exlabel:`ex_mdl-multivariable-calculus-flat`

<!--en:31a5798a-->
1. [code] **Hessiennes aléatoires.** ● Un minimum local exige que les $n$ valeurs propres de la hessienne soient positives ou nulles, et un minimum non dégénéré exige qu'elles soient toutes strictement positives ; l'heuristique du lancer de pièce vue dans la section évalue cette dernière probabilité à $2^{-n}$. Testez cette heuristique sur des matrices symétriques aléatoires $\mathbf{A} = (\mathbf{G} + \mathbf{G}^\top)/\sqrt{2}$, où la matrice $\mathbf{G}$ de taille $n \times n$ possède des coefficients indépendants suivant la loi normale centrée réduite.
    1. Pour $n = 2$, montrez que $s = (a_{11} + a_{22})/2$, $d = (a_{11} - a_{22})/2$ et $a_{12}$ sont des variables indépendantes de loi normale centrée réduite, et que $\mathbf{A} \succ 0$ exactement lorsque $s > \sqrt{d^2 + a_{12}^2}$. Utilisez la symétrie par rotation de la loi normale centrée réduite en dimension trois pour calculer exactement $P(\mathbf{A} \succ 0)$, et comparez le résultat à $2^{-2}$.
    1. Estimez $P(\mathbf{A} \succ 0)$ par simulation de Monte-Carlo pour $n = 1, \ldots, 6$, avec $10^6$ tirages pour $n \le 5$ et $10^7$ tirages, générés par lots, pour $n = 6$. Tracez $\log P$ en fonction de $n$ aux côtés de $\log 2^{-n}$, et ajustez un polynôme du second degré en $n$ à vos estimations. :citet:`Dean.Majumdar.2006` démontrent que $\log P \approx -\tfrac{\ln 3}{4} n^2$ pour $n$ grand. Comparez ce coefficient au coefficient quadratique de votre ajustement. L'heuristique surestime-t-elle ou sous-estime-t-elle la probabilité d'un minimum, et quelle propriété des valeurs propres ignore-t-elle ?
    1. Pour $n$ grand, la plus petite valeur propre de $\mathbf{A}$ est proche de $-2\sqrt{n}$. Pour $n = 5, 10, 20$, déterminez le décalage $\beta$ pour lequel la moitié des matrices $\mathbf{A} + \beta\mathbf{I}$ sont définies positives, et comparez-le à $2\sqrt{n}$. Dans les paysages aléatoires étudiés par :citet:`Bray.Dean.2007`, la hessienne en un point critique se comporte comme une telle matrice décalée, avec un décalage qui augmente à mesure que la valeur de la fonction aléatoire au point critique diminue. Que suggère votre résultat au sujet des points critiques de faible perte ?
   :exlabel:`ex_mdl-multivariable-calculus-random-hessians`

<!--en:c1f37814-->
1. [extended] **Points selles d'un réseau linéaire.** ●● Soit $\mathbf{A}$ une matrice symétrique $n \times n$ de valeurs propres $\lambda_1 > \lambda_2 > \cdots > \lambda_n > 0$ et de vecteurs propres orthonormés $\mathbf{q}_1, \ldots, \mathbf{q}_n$. Un réseau de neurones linéaire à une unité cachée, de poids d'entrée $\mathbf{v}$ et de poids de sortie $\mathbf{u}$, associe à $\mathbf{x}$ le vecteur $\mathbf{u}\mathbf{v}^\top\mathbf{x}$. Entraîné sur des entrées blanchies ($\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{I}$) avec pour cibles $\mathbf{A}\mathbf{x}$, la moitié de son erreur quadratique moyenne vaut

   $$\ell(\mathbf{u}, \mathbf{v}) = \tfrac12 \|\mathbf{A} - \mathbf{u}\mathbf{v}^\top\|_F^2.$$

   :citet:`Baldi.Hornik.1989` ont montré que les minimums locaux de tels réseaux linéaires sont globaux. Ce problème établit l'ensemble complet des points critiques et le compare à la relation entre perte et indice mesurée par :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` pour des réseaux non linéaires ; l'*indice* d'un point critique est la fraction de valeurs propres strictement négatives de sa hessienne.
    1. Calculez $\nabla_{\mathbf{u}} \ell$ et $\nabla_{\mathbf{v}} \ell$. Montrez que les points critiques sont l'origine ainsi que les points $\mathbf{u} = \alpha\mathbf{q}_i$, $\mathbf{v} = (\lambda_i / \alpha)\mathbf{q}_i$ avec $\alpha \neq 0$, et calculez $\ell$ en chacun d'eux.
    1. Calculez les valeurs propres de la hessienne $2n \times 2n$ au point équilibré $\mathbf{u} = \mathbf{v} = \sqrt{\lambda_i}\,\mathbf{q}_i$ ainsi qu'à l'origine. (Dans la base des vecteurs propres, la hessienne se découpe en blocs $2 \times 2$, un pour chaque couple de coordonnées suivant $\mathbf{q}_j$ dans $\mathbf{u}$ et dans $\mathbf{v}$.) Combien de valeurs propres sont strictement négatives en chaque point critique ? Expliquez la valeur propre nulle par une symétrie de $\ell$, et déduisez-en que tout minimum local est global.
    1. Prenez $n = 4$, $(\lambda_1, \ldots, \lambda_4) = (4, 3, 2, 1)$ et une base orthonormée aléatoire de vecteurs propres. Exécutez la méthode de Newton à partir de nombreux points initiaux aléatoires d'échelles variées, et relevez la perte ainsi que l'indice de chaque point critique atteint. La hessienne étant singulière en tout point critique autre que l'origine, calculez chaque pas de Newton au sens des moindres carrés. Tracez la perte en fonction de l'indice, comme dans la figure 1 de l'article publié par :citet:`Dauphin.Pascanu.Gulcehre.ea.2014`. À quelle fréquence la méthode de Newton aboutit-elle à chaque type de point critique, et vers où converge la descente de gradient issue de petites initialisations aléatoires ?
    1. Remplacez $\mathbf{u}\mathbf{v}^\top$ par $\mathbf{U}\mathbf{V}^\top$ avec deux unités cachées, de sorte que $\mathbf{U}$ et $\mathbf{V}$ soient des matrices $4 \times 2$. Prédisez les valeurs de la perte aux points critiques à partir de l'analyse de rang un, et confirmez-les à l'aide de la méthode de Newton. Combien de valeurs propres nulles la hessienne possède-t-elle aux points critiques, et quelle symétrie les explique ? L'indice est-il une fonction monotone de la perte ?

<!--en:477fa8f6-->
1. **Multiplicateurs de Lagrange et quotient de Rayleigh.** Soit $\mathbf{A}$ une matrice symétrique $n \times n$. Maximisez $f(\mathbf{x}) =
   \mathbf{x}^\top\mathbf{A}\mathbf{x}$ sous la contrainte $g(\mathbf{x}) =
   \|\mathbf{x}\|^2 = 1$.
    1. Écrivez la condition de Lagrange et montrez qu'elle s'écrit $\mathbf{A}\mathbf{x} = \mu\mathbf{x}$ : tout point critique sous contrainte est un vecteur propre unitaire, et son multiplicateur est la valeur propre associée.
    1. Montrez que $f(\mathbf{x}) = \mu$ en tout point critique sous contrainte. Pourquoi un maximum sous contrainte existe-t-il ? Déduisez-en que le maximum vaut $\lambda_{\max}(\mathbf{A})$ et le minimum $\lambda_{\min}(\mathbf{A})$.
    1. Pour $\mathbf{A} = \left(\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right)$, déterminez les maximiseurs et les minimiseurs ainsi que les valeurs correspondantes, et vérifiez en un maximiseur que l'ensemble de niveau de $f$ passant par ce point est tangent au cercle unité.
    1. Quelle hypothèse de la proposition de Lagrange la fonction $g(\mathbf{x}) = \|\mathbf{x}\|^2$ vérifie-t-elle en tout point de la sphère unité ? Minimisez à présent la fonction linéaire $\mathbf{c}^\top\mathbf{x}$, avec $\mathbf{c} \neq \mathbf{0}$, sous la contrainte $\|\mathbf{x}\|^2 = 0$. Quel est le minimiseur, et pourquoi aucun multiplicateur $\mu$ n'y vérifie-t-il $\nabla f = \mu\nabla g$ ?
   :exlabel:`ex_mdl-multivariable-calculus-rayleigh`

<!--en:a8c7d176-->
[Discussions](https://d2l.discourse.group/t/413)

<!--en:1ac47d7c-->
[Discussions](https://d2l.discourse.group/t/1090)

<!--en:f7019250-->
[Discussions](https://d2l.discourse.group/t/1091)

<!--en:f7019250-2-->
[Discussions](https://d2l.discourse.group/t/1091)

<!--en:f2a77a06-->
Calcul différentiel à plusieurs variables<br>**dérivées partielles · gradient · dérivées directionnelles · ensembles de niveau · hessienne · points critiques · multiplicateurs de Lagrange**

<!--en:deb05fe5-->
::: {.slide title="Déplacements conjoints des paramètres sur des millions de poids"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:f565375c-->
- **Des tranches aux pas conjoints :** la descente de gradient met à jour simultanément les $N = 10^6$ poids d'un pas $\boldsymbol{\epsilon} \in \mathbb{R}^N$.

<!--en:6b5f5e37-->
- **Un vecteur unique pour les pentes du premier ordre :** le vecteur colonne **gradient** $\nabla_{\mathbf{w}}\ell$ prédit tout petit déplacement conjoint via le produit scalaire $\boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell$ et pointe dans la direction de plus forte croissance.

<!--en:720887e0-->
- **Une matrice unique pour la courbure de la surface :** la matrice symétrique **hessienne** $\mathbf{H}_\ell$ capture la courbure directionnelle et distingue les minimums des points selles.

<!--en:242317d8-->
::: {.slide title="Dérivées partielles et exemple de référence log-somme-exp"}

<!--en:965259cb-->
[Tranches selon les coordonnées]{.kicker}

<!--en:57a9f6f1-->
- **Dérivée le long d'une coordonnée :** figer toutes les coordonnées sauf $w_i$ définit la dérivée partielle $\partial\ell/\partial w_i$.

<!--en:cf40847b-->
- **Log-somme-exp $f(x, y) = \log(e^x + e^y)$ :** $\frac{\partial f}{\partial x} = \frac{e^x}{e^x+e^y}$ et $\frac{\partial f}{\partial y} = \frac{e^y}{e^x+e^y}$ forment le vecteur de probabilités $\mathbf{p} = \operatorname{softmax}(x, y)$.

<!--en:34153e63-->
- **En $(0, \log 2)$ :** $f = \log 3$ et $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$.

<!--en:619a6ab1-->
::: {.slide title="Différentiabilité à plusieurs variables et gradient"}

<!--en:2e3fe40a-->
[Modèle linéaire du premier ordre]{.kicker}

<!--en:e28c9c4b-->
- **Différentiabilité à plusieurs variables :** $\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$.

<!--en:980d5a1e-->
- **Pourquoi les dérivées partielles fixent la transformation linéaire :** sonder suivant $\boldsymbol{\epsilon} = h\mathbf{e}_i$ impose $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$, d'où $\Lambda(\boldsymbol{\epsilon}) = \sum_i \epsilon_i \frac{\partial\ell}{\partial w_i}$.

<!--en:0f527002-->
- **Prédiction conjointe en $(0, \log 2)$ :** le pas $\boldsymbol{\epsilon} = (0.01, -0.03)$ prédit $\Delta f \approx \tfrac{1}{3}(0.01) + \tfrac{2}{3}(-0.03) = -0.01667$.

<!--en:2ed3f7f0-->
::: {.slide title="Pourquoi les dérivées partielles seules ne suffisent pas"}

<!--en:2287b2d2-->
[Piège de différentiabilité]{.kicker}

<!--en:31485fc9-->
- **Crête pathologique $f(x, y) = \frac{2xy}{x^2+y^2}$ ($f(0,0)=0$) :** s'annule identiquement le long des deux axes ($\partial_x f(0,0) = \partial_y f(0,0) = 0$), mais vaut $1$ le long de la diagonale $y = x \neq 0$.

<!--en:9897e685-->
- **Condition suffisante $C^1$ :** si toutes les dérivées partielles existent au voisinage de $\mathbf{w}$ et sont **continues** en $\mathbf{w}$, alors $\ell$ est nécessairement différentiable en $\mathbf{w}$.

<!--en:041912a5-->
::: {.slide title="Vérification empirique : l'erreur linéaire décroît en O(‖ε‖²)"}

<!--en:1b718c47-->
[Vérification numérique]{.kicker}

<!--en:68524fd6-->
La différentiabilité garantit seulement que l'erreur d'approximation linéaire est un $o(\|\boldsymbol{\epsilon}\|)$, mais pour des fonctions lisses telles que log-somme-exp, réduire d'un facteur dix le pas $\boldsymbol{\epsilon} = (0.01, -0.03)$ réduit l'écart d'un facteur cent :

<!--en:6487f384-->
Pour $\|\boldsymbol{\epsilon}\| = 3.2 \times 10^{-2}$, le modèle linéaire commet une erreur de $1.786 \times 10^{-4}$ ; réduire $\|\boldsymbol{\epsilon}\|$ d'un facteur $10\times$ puis $100\times$ ramène l'écart à $1.779 \times 10^{-6}$ puis $1.778 \times 10^{-8}$, mettant en évidence une décroissance quadratique de l'erreur en $O(\|\boldsymbol{\epsilon}\|^2)$.

<!--en:c81fbf5f-->
::: {.slide title="Dérivées directionnelles : pentes suivant toute demi-droite"}

<!--en:4d2b930e-->
[Projections du gradient]{.kicker}

<!--en:3328504c-->
- **Formule de la dérivée directionnelle :** pour tout vecteur unitaire $\mathbf{u}$ ($\|\mathbf{u}\|_2 = 1$), $D_{\mathbf{u}}\ell(\mathbf{w}) = \lim_{h \to 0}\frac{\ell(\mathbf{w}+h\mathbf{u})-\ell(\mathbf{w})}{h} = \mathbf{u}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w})$.

<!--en:47c9c10f-->
- **Trois directions en $(0, \log 2)$ avec $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ :**
  - Direction diagonale $(1, 1)/\sqrt{2}$ : pente $+1/\sqrt{2} \approx +0.707$.
  - Plus forte pente descendante $-(1, 2)/\sqrt{5}$ : pente $-\sqrt{5}/3 \approx -0.745$.
  - Tangente à la courbe de niveau $(2, -1)/\sqrt{5}$ : pente $0$.

<!--en:2b09798f-->
::: {.slide title="Plus forte pente descendante par Cauchy-Schwarz"}

<!--en:106df48d-->
[Optimisation du premier ordre]{.kicker}

<!--en:f33723a9-->
- **Borne de Cauchy-Schwarz sur les pentes directionnelles :** pour tout vecteur unitaire $\mathbf{v}$ ($\|\mathbf{v}\|_2 = 1$),
  $$-\|\nabla \ell\|_2 \le \mathbf{v} \cdot \nabla \ell \le \|\nabla \ell\|_2$$

<!--en:c5c10359-->
- **Directions extrémales uniques :** la borne supérieure est atteinte de manière unique par $\mathbf{v} = +\nabla \ell / \|\nabla \ell\|_2$ (plus forte croissance) et la borne inférieure par $\mathbf{v} = -\nabla \ell / \|\nabla \ell\|_2$ (plus forte descente).

<!--en:650d5635-->
- **Dépendance à la norme (descente de gradient stochastique face à Adam) :** la « plus forte pente » dépend de la norme contraignant le pas ; sous la contrainte en boîte $\ell_\infty$ donnée par $\|\mathbf{v}\|_\infty \le 1$, le pas de plus forte descente est $-\operatorname{sign}(\nabla \ell)$ coordonnée par coordonnée, ce qui s'apparente étroitement aux mises à jour normalisées des optimiseurs adaptatifs tels qu'Adam.

<!--en:180fe76d-->
::: {.slide title="Orthogonalité du gradient aux ensembles de niveau"}

<!--en:33e43f76-->
[Géométrie des lignes de niveau]{.kicker}

<!--en:a4a0c32b-->
- **Démonstration par les courbes de niveau :** pour toute courbe $\boldsymbol{\gamma}(t)$ contenue dans $\{\ell(\mathbf{x}) = c\}$ telle que $\boldsymbol{\gamma}(0) = \mathbf{x}$ et de vitesse $\mathbf{v} = \boldsymbol{\gamma}'(0)$, dériver $\ell(\boldsymbol{\gamma}(t)) = c$ donne $0 = \mathbf{v}\cdot\nabla\ell(\mathbf{x})$.

<!--en:5a4c17df-->
- **Vérification pour log-somme-exp en $(0, \log 2)$ :** la courbe de niveau $e^x + e^y = 3$ a pour vecteur tangent $\mathbf{v} = (e^y, -e^x) = (2, -1)$, orthogonal à $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$.

<!--en:ad11918a-->
::: {.slide title="Plans tangents aux surfaces de perte"}

<!--en:d3267e4f-->
[Linéarisation d'une surface]{.kicker}

<!--en:5c66016f-->
- **Graphe de l'approximation linéaire :** l'omission du reste $o(\|\mathbf{x} - \mathbf{x}_0\|)$ dans le développement du premier ordre définit le **plan tangent** à la surface $z = f(\mathbf{x})$ en $\mathbf{x}_0$ :
  $$z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0)$$

<!--en:7fcb4898-->
- **Normale 3D à la surface et normale 2D aux courbes de niveau :** réécrire l'équation du plan sous la forme $\nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ montre que $[\nabla f(\mathbf{x}_0), -1]^\top$ (ou $[-\nabla f(\mathbf{x}_0), 1]^\top$) est normal au plan tangent dans l'espace $(\mathbf{x}, z)$.

<!--en:fa432f02-->
- **Coupe horizontale :** projeter cette normale 3D sur le plan de base supprime la composante en $z$ et laisse $\nabla f(\mathbf{x}_0)$ normal à la courbe de niveau.

<!--en:b49993f4-->
::: {.slide title="Points critiques et vérification d'existence globale"}

<!--en:1bcd4dc3-->
[Optimalité du premier ordre]{.kicker}

<!--en:753637cc-->
- **Points critiques ($\nabla f(\mathbf{x}_0) = \mathbf{0}$) :** pour $\psi(x, y) = x e^{-x^2 - y^2}$, poser $\nabla\psi = \mathbf{0}$ impose $y = 0$ et $x = \pm 1/\sqrt{2}$ ($\psi \approx \mp 0.4289$).

<!--en:20d50000-->
- **Nécessité d'une vérification globale :** $\nabla f = \mathbf{0}$ ne suffit pas à lui seul à prouver l'existence d'un minimum ($x^3$ en $0$).

<!--en:b841664c-->
- **Borne sur un disque compact :** hors du disque de rayon $R = 2$, $|\psi| \le 2e^{-4} < 0.04$, si bien que le théorème des bornes atteintes certifie $(-1/\sqrt{2}, 0)$ comme minimum global.

<!--en:dad70a1a-->
::: {.slide title="Matrice hessienne et courbure de log-somme-exp"}

<!--en:c0496c30-->
[Dérivées partielles secondes]{.kicker}

<!--en:3e5b35a0-->
- **Coefficients de la hessienne :** $[\mathbf{H}_f(\mathbf{x})]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x})$ mesure la variation de la $j$-e pente le long de l'axe $i$.

<!--en:135dcc7e-->
- **Hessienne de log-somme-exp :** dériver $p_i = e^{x_i}/\sum_k e^{x_k}$ donne $\mathbf{H}_f(\mathbf{x}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$.

<!--en:b190d2df-->
- **Spectre en $(0, \log 2)$ :** valeur propre $0$ suivant $(1, 1)^\top$ (direction diagonale plate) et $\tfrac{4}{9}$ suivant $(1, -1)^\top$.

<!--en:02a899d7-->
::: {.slide title="Symétrie de la hessienne : théorème de Clairaut-Schwarz"}

<!--en:eb70e62e-->
[Dérivées partielles croisées]{.kicker}

<!--en:4f61e472-->
- **Théorème de Clairaut-Schwarz :** lorsque les dérivées partielles croisées $\partial^2_{ij}f$ et $\partial^2_{ji}f$ sont continues en $\mathbf{x}$, elles sont égales, de sorte que $\mathbf{H}_f(\mathbf{x}) = \mathbf{H}_f(\mathbf{x})^\top$.

<!--en:e775a1aa-->
- **Démonstration par différence seconde symétrique :** les deux ordres de dérivation sont des limites du même quotient symétrique à quatre coins $\Delta_h$ invariant par $i \leftrightarrow j$.

<!--en:57e24984-->
- **Apport du théorème spectral :** toute hessienne de classe $C^2$ possède des valeurs propres réelles et une base propre orthonormée.

<!--en:eb0abae3-->
::: {.slide title="Développement de Taylor d'ordre deux à plusieurs variables"}

<!--en:88aa9790-->
[Approximation quadratique]{.kicker}

<!--en:3d4f3430-->
- **Réduction à une tranche 1D ($\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$) :** $\varphi'(t) = \nabla f\cdot\boldsymbol{\delta}$ et $\varphi''(t) = \boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$.

<!--en:82879b0a-->
- **Forme exacte de Lagrange :** $f(\mathbf{x}_0 + \boldsymbol{\delta}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$ pour un point $\boldsymbol{\xi}$ du segment.

<!--en:8fe5c80c-->
- **Cuvette quadratique locale :** remplacer $\mathbf{H}_f(\boldsymbol{\xi})$ par $\mathbf{H}_f(\mathbf{x}_0)$ laisse un reste en $o(\|\boldsymbol{\delta}\|^2)$ ($O(\|\boldsymbol{\delta}\|^3)$ si la fonction est de classe $C^3$).

<!--en:9b515222-->
::: {.slide title="Prédire l'écart du modèle linéaire grâce à la hessienne"}

<!--en:fc917b85-->
[Exactitude au second ordre]{.kicker}

<!--en:63962d6f-->
Pour log-somme-exp en $(0, \log 2)$ avec le pas $\boldsymbol{\epsilon} = (0.01, -0.03)$, le terme quadratique $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon} = \tfrac{1}{9}(\epsilon_1 - \epsilon_2)^2$ $= \tfrac{1}{9}(0.04)^2$ $\approx 1.7778 \times 10^{-4}$ prédit l'écart mesuré $1.786 \times 10^{-4}$ avec deux chiffres significatifs d'exactitude (à moins de 0,5 %) :

<!--en:0c325ce8-->
Le minime résidu ($\approx 8 \times 10^{-7}$) entre l'écart réel et $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon}$ correspond au terme de Taylor du troisième ordre en $O(\|\boldsymbol{\epsilon}\|^3)$, qui est divisé par mille lorsque $\|\boldsymbol{\epsilon}\|$ est réduit d'un facteur dix.

<!--en:a055ef9d-->
::: {.slide title="Visualiser une surface courbe et sa cuvette de Taylor"}

<!--en:a5996e51-->
[Ajustement quadratique 3D]{.kicker}

<!--en:208711af-->
- **Modèle quadratique de $\psi(x, y) = x e^{-x^2 - y^2}$ en $(-1, 0)$ :** avec $\psi(-1, 0) = -e^{-1}$, $\nabla \psi(-1, 0) = (-e^{-1}, 0)^\top$ et $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$, le développement quadratique de Taylor d'ordre deux s'écrit :
  $$q(x, y) = e^{-1}\bigl(-1 - (x + 1) + (x + 1)^2 + y^2\bigr)$$

<!--en:e4142b94-->
- **Accord géométrique :** au voisinage de $(-1, 0)$, la surface $z = \psi(x, y)$ (en bleu) et son paraboloïde de Taylor $z = q(x, y)$ (en orange) coïncident en valeur, en gradient et en courbure.

<!--en:568bfc03-->
::: {.slide title="Vérifier l'échelle cubique du reste de la cuvette de Taylor"}

<!--en:8283c3dc-->
[Reste du troisième ordre]{.kicker}

<!--en:06e1dc4b-->
Évaluer $\psi(x, y)$ et son approximation quadratique du second ordre $q(x, y)$ en des points $(-1 + d, d)$ autour de $(-1, 0)$ confirme que le reste varie en $O(d^3)$ :

<!--en:e8bd4623-->
Doubler le pas par coordonnée $d$ de $0.05$ à $0.10$ multiplie l'écart $|\psi - q|$ par presque $8 = 2^3$ ($0.000119 \to 0.000921$). Sauter directement au minimiseur de ce modèle quadratique local à chaque itération correspond à la méthode de Newton à plusieurs variables.

<!--en:2b9d7c63-->
::: {.slide title="Le test des dérivées secondes par les valeurs propres"}

<!--en:4115ea21-->
[Classification des points critiques]{.kicker}

<!--en:df1d8a8c-->
En un point critique $\nabla f(\mathbf{x}_0) = \mathbf{0}$, développer le vecteur $\mathbf{v}$ dans la base orthonormée de vecteurs propres $\{(\lambda_i, \mathbf{q}_i)\}$ de la matrice symétrique hessienne $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$ diagonalise la forme quadratique :

<!--en:b6fb7f74-->
**Proposition (conditions d'optimalité du second ordre lorsque $\nabla f(\mathbf{x}_0) = \mathbf{0}$) :**

<!--en:f1a17e96-->
1. **Condition nécessaire de minimum local :** si $\mathbf{x}_0$ est un minimum local, alors $\mathbf{H} \succeq 0$ (toutes les valeurs propres vérifient $\lambda_i \ge 0$).

<!--en:5437e4c3-->
2. **Condition suffisante de minimum local strict :** si $\mathbf{H} \succ 0$ (toutes les valeurs propres vérifient $\lambda_i > 0$), alors pour $\boldsymbol{\delta} \ne \mathbf{0}$ petit, $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac{1}{4}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$, de sorte que $\mathbf{x}_0$ est un minimum local strict (et si $\mathbf{H} \prec 0$, un maximum local strict).

<!--en:050c2b4f-->
3. **Point selle :** si $\mathbf{H}$ possède à la fois des valeurs propres strictement positives et strictement négatives, $f$ croît suivant les vecteurs propres positifs et décroît suivant les vecteurs propres négatifs, de sorte que $\mathbf{x}_0$ est un **point selle**.

<!--en:e1914550-->
::: {.slide title="Quatre régimes de courbure aux points critiques"}

<!--en:b8d63b39-->
[Classification géométrique]{.kicker}

<!--en:bf2979a1-->
- **(a) $\mathbf{H} \succ 0$ (minimum local) :** toutes les valeurs propres sont strictement positives ($\psi$ en $(-1/\sqrt{2}, 0)$) ; les courbes de niveau sont des ellipses et $-\mathbf{H}\mathbf{v}$ pointe vers l'intérieur.

<!--en:9688b44b-->
- **(b) $\mathbf{H} \prec 0$ (maximum local) :** toutes les valeurs propres sont strictement négatives ($\psi$ en $(+1/\sqrt{2}, 0)$) ; la surface s'incurve vers le bas dans toutes les directions.

<!--en:cc85f50d-->
- **(c) $\mathbf{H}$ indéfinie (point selle) :** signes opposés ($\lambda = \pm 4$ pour $x^4 + y^4 - 4xy$ en $\mathbf{0}$) ; les courbes de niveau hyperboliques convergent suivant un axe et divergent suivant l'autre.

<!--en:92161b68-->
- **(d) $\mathbf{H}$ singulière semi-définie (cas non concluant) :** une valeur propre nulle laisse les termes d'ordre supérieur gouverner le comportement ($x^2 + y^4$ admet un minimum, $x^2 - y^4$ un point selle, alors que les deux ont $\mathbf{H}(\mathbf{0}) = \operatorname{diag}(2, 0)$).

<!--en:2ab5fd70-->
::: {.slide title="Classification numérique et pièges des directions plates"}

<!--en:de9e7a8c-->
[Hessiennes par différences finies]{.kicker}

<!--en:c3d2a13b-->
Calculer une matrice hessienne $2 \times 2$ par différences secondes centrées et classer les points critiques selon leurs valeurs propres exige un seuil de tolérance strictement positif `tol` afin que l'erreur de troncature le long de directions quartiques plates ne soit pas confondue avec une véritable courbure :

<!--en:27a54583-->
Sur la gouttière $x^2 + y^4$ en $(0, 0)$, la vraie dérivée partielle seconde $\partial_{yy} f(0, 0)$ vaut $0$, mais les différences finies de pas $h = 10^{-4}$ renvoient $2h^2 = 2 \times 10^{-8} > 0$. Fixer `tol=1e-6` signale à juste titre le test du second ordre comme **non concluant**.

<!--en:22b609ce-->
::: {.slide title="Pourquoi les points selles dominent en grande dimension"}

<!--en:35911c1c-->
[Théorie des matrices aléatoires]{.kicker}

<!--en:4684577f-->
- **Répulsion des valeurs propres dans les hessiennes aléatoires :** en dimension $n$, un minimum local exige que les $n$ valeurs propres soient strictement positives. Pour des matrices symétriques aléatoires du GOE, $P(\mathbf{H} \succ 0) \sim \exp(-\frac{\ln 3}{4}n^2) \ll 2^{-n}$.

<!--en:2c53a462-->
- **Perte et indice (Dauphin et al., 2014) :** les points critiques de perte élevée sont dans leur immense majorité des points selles (forte proportion de $\lambda_i$ négatives), tandis que les minimums locaux se concentrent près du plancher de perte minimale globale.

<!--en:4cd049ec-->
::: {.slide title="Optimisation sous contrainte et multiplicateurs de Lagrange"}

<!--en:ef374ef9-->
[Surfaces de contrainte]{.kicker}

<!--en:3dc97455-->
- **Restriction de $\mathbf{x}$ à $\{g(\mathbf{x}) = c\}$ :** en un optimum local sous contrainte $\mathbf{x}^\star$, tout déplacement $\mathbf{v}$ tangent à la surface de contrainte doit produire une variation nulle au premier ordre de $f$, d'où $\mathbf{v} \cdot \nabla f(\mathbf{x}^\star) = 0$.

<!--en:289f71f3-->
- **Alignement des gradients au point de tangence :** comme le vecteur $\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$ est normal à la surface de contrainte, tout vecteur orthogonal à $\nabla g(\mathbf{x}^\star)$ est aussi orthogonal à $\nabla f(\mathbf{x}^\star)$, ce qui impose la **condition de Lagrange** :
  $$\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$$

<!--en:319f81f9-->
- **Exemple résolu ($\min x^2 + y^2$ sur $xy = 1$) :** $(2x, 2y) = \mu(y, x)$ avec $xy = 1$ donne $\mu = 2$ et les points les plus proches $\pm(1, 1)$ à une distance au carré égale à $2$.

<!--en:ba3d41c5-->
::: {.slide title="Vérification des acquis : calcul différentiel à plusieurs variables"}

<!--en:b6d9a92f-->
[Révision et pratique]{.kicker}

<!--en:2102d872-->
Vérification des connaissances sur les dérivées directionnelles, les valeurs propres de la hessienne et les multiplicateurs de Lagrange :

<!--en:f9c4ee5f-->
1. **Dérivée directionnelle et ensembles de niveau :** en $(0, \log 2)$, la fonction log-somme-exp vérifie $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$. Quelle est la plus grande dérivée directionnelle possible $D_{\mathbf{u}}f$ sur l'ensemble des vecteurs unitaires $\mathbf{u}$, et pour quel vecteur unitaire $\mathbf{u}$ est-elle atteinte ?

<!--en:44261c89-->
2. **Classification par la hessienne :** supposons $\nabla f(\mathbf{x}_0) = \mathbf{0}$ et la matrice $\mathbf{H}_f(\mathbf{x}_0) = \begin{bmatrix} 1 & 3 \\ 3 & 1 \end{bmatrix}$. Le point $\mathbf{x}_0$ est-il un minimum local, un maximum local ou un point selle ?

<!--en:37c65462-->
3. **Multiplicateur de Lagrange pour l'entropie maximale :** maximiser le produit scalaire $\mathbf{z} \cdot \mathbf{p} - \sum_i p_i \log p_i$ sous la contrainte $g(\mathbf{p}) = \sum_i p_i = 1$ donne $z_i - \log p_i - 1 = \mu$. Quelle distribution de probabilité $\mathbf{p}^\star$ résout cette équation ?

<!--en:557b98b6-->
**Réponses :**

<!--en:d4e69fb7-->
1. D'après Cauchy-Schwarz, la dérivée directionnelle maximale vaut $\|\nabla f\|_2 = \sqrt{(1/3)^2 + (2/3)^2} = \sqrt{5}/3 \approx 0.745$, atteinte suivant le vecteur $\mathbf{u} = \nabla f / \|\nabla f\|_2 = \frac{1}{\sqrt{5}}(1, 2)^\top$.

<!--en:a0acc007-->
2. La matrice $\mathbf{H}_f(\mathbf{x}_0)$ a pour trace $2$ et pour déterminant $1 - 9 = -8 < 0$ (valeurs propres $\lambda_1 = 4 > 0$ suivant $(1,1)^\top$ et $\lambda_2 = -2 < 0$ suivant $(1,-1)^\top$). Comme les valeurs propres sont de signes opposés, $\mathbf{x}_0$ est un **point selle** malgré des coefficients diagonaux strictement positifs.

<!--en:53acb240-->
3. Résoudre $z_i - \log p_i - 1 = \mu$ donne $p_i = e^{z_i - 1 - \mu} \propto e^{z_i}$ ; en normalisant pour que $\sum_i p_i = 1$, il en résulte la distribution **softmax** $p_i^\star = e^{z_i} / \sum_k e^{z_k}$.

<!--en:7555a790-->
::: {.slide title="Résumé : boîte à outils du calcul à plusieurs variables"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:3eff081a-->
| Objet ou règle mathématique | Formule et condition | Interprétation géométrique et en apprentissage profond |

<!--en:23f07d28-->
| **Modèle linéaire à plusieurs variables** | $\ell(\mathbf{w}+\boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$ | Valable si les dérivées partielles sont continues ($C^1$) ; prédit les déplacements conjoints des poids |

<!--en:1b16d638-->
| **Dérivée directionnelle** | $D_{\mathbf{u}}\ell(\mathbf{w}) = \mathbf{u} \cdot \nabla_{\mathbf{w}}\ell(\mathbf{w})$ ($\|\mathbf{u}\|_2 = 1$) | Pente instantanée suivant le vecteur $\mathbf{u}$ ; bornée dans $[-\|\nabla\ell\|_2, +\|\nabla\ell\|_2]$ |

<!--en:68cf66de-->
| **Plus forte descente et lignes de niveau** | $\mathbf{u}^\star = -\nabla\ell / \|\nabla\ell\|_2$ ; $\mathbf{v}_{\text{tangent}} \cdot \nabla\ell = 0$ | $-\nabla\ell$ pointe vers le bas perpendiculairement aux ensembles de niveau $\{\ell = c\}$ |

<!--en:5ccef131-->
| **Matrice symétrique hessienne $\mathbf{H}_f$** | $[\mathbf{H}_f]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i}$ | Capture la courbure de la surface ; pour log-somme-exp, $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ |

<!--en:d9329394-->
| **Modèle de Taylor d'ordre deux** | $f(\mathbf{x}_0+\boldsymbol{\delta}) \approx f(\mathbf{x}_0) + \nabla f\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$ | Cuvette quadratique locale ; explique l'écart en $O(\|\boldsymbol{\delta}\|^2)$ du plan tangent |

<!--en:0045b466-->
| **Test des dérivées secondes** | $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \sum_i \lambda_i (\mathbf{q}_i^\top\mathbf{v})^2$ en $\nabla f(\mathbf{x}_0)=\mathbf{0}$ | $\lambda_i > 0 \Rightarrow$ min strict ; $\lambda_i < 0 \Rightarrow$ max strict ; signes mixtes $\Rightarrow$ point selle |

<!--en:5a5a07b6-->
| **Multiplicateurs de Lagrange** | $\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$ sur $g(\mathbf{x}) = c$ | L'ensemble de niveau de $f$ est tangent à la surface de contrainte ($\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$) |
