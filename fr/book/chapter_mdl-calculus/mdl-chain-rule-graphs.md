<!--en:79fa9fa0-->
# La règle de la chaîne sur les graphes de calcul

<!--en:9b276d51-->
Chaque pas d'entraînement de ce livre commence par un unique appel, `backward()` ou `grad`, qui renvoie la pente de la perte par rapport à chaque poids du réseau. Dans la :numref:`sec_mdl-multivariable_calculus`, nous avons vu ce que signifient ces pentes : réunies, elles forment le gradient, le vecteur qui prédit la variation de la perte lors de tout petit déplacement conjoint des paramètres. Ce que nous n'avons pas encore expliqué, c'est comment un programme calcule des millions de ces pentes en à peu près le temps nécessaire pour évaluer le réseau quelques fois. L'approche naïve, qui consiste à perturber un poids à la fois et à réexécuter le réseau pour chaque perturbation, exige une passe distincte par poids et devient vite impraticable.

<!--en:1cc5c285-->
La règle de la chaîne fait infiniment mieux, et la raison s'en comprend aisément avant même d'écrire la moindre formule algébrique. Un réseau de neurones est une composition profonde de fonctions simples, si bien que les dérivées par rapport à ses nombreux poids partagent presque tout le travail de calcul : l'influence de chaque poids doit traverser les couches ultérieures pour atteindre la perte. Une unique formule imbriquée masque cette structure partagée, tandis qu'un *graphe de calcul* (computational graph) la met à nu : un nœud par valeur intermédiaire et une arête orientée par dépendance directe. Vue sur un graphe, la règle de la chaîne devient une somme sur les chemins, et tirer parti du travail partagé revient à choisir comment factoriser cette somme. Regrouper les chemins en remontant depuis la sortie livre la dérivée par rapport à chaque entrée en une seule passe. Ce regroupement n'est autre que la rétropropagation.

<!--en:d586f615-->
Pour rendre chaque étape concrète et facile à vérifier à la main, nous travaillerons tout du long sur de petits graphes de variables scalaires à valeurs entières. Tout le développement repose sur un seul résultat de la :numref:`sec_mdl-multivariable_calculus` : au voisinage de tout point où une fonction est différentiable, sa variation est approchée par le produit scalaire du déplacement avec son gradient, c'est-à-dire le modèle linéaire de la :numref:`subsec_mdl-gradient`. L'extension de cette idée aux couches qui transforment des vecteurs en vecteurs, ainsi que la mesure de son coût de calcul sur de vrais réseaux, feront l'objet des deux sections suivantes.

<!--en:c290ea67-->
## La règle de la chaîne comme somme sur les chemins

<!--en:1672aa14-->
### Un graphe de scalaires

<!--en:d0d323f9-->
Commençons par un exemple concret suffisamment petit pour être suivi intégralement à la main. Quatre entrées scalaires $w, x, y, z$ traversent deux couches de variables intermédiaires pour produire une unique sortie scalaire :

<!--en:8e2b508f-->
Ces équations définissent un graphe orienté acyclique (:numref:`fig_mdl-chain-1`), où chaque nœud contient une valeur intermédiaire et chaque flèche indique une dépendance fonctionnelle directe. Les opérations d'élévation au carré n'ont rien de particulier ; nous les choisissons simplement parce qu'elles maintiennent toutes les valeurs intermédiaires et toutes les dérivées sous forme d'entiers exacts. Dans toute cette section, $f$ désigne la sortie scalaire du graphe étudié.

<!--en:77989587-->
![Le graphe de dépendances de l':eqref:`eq_mdl-multi_func_def` : chaque nœud représente une variable et chaque arête orientée représente une dépendance fonctionnelle directe.](../img/mdl-cal-chain-net1.svg)

<!--en:1a33eb2a-->
### Deux chemins à travers une étape

<!--en:e8af79fb-->
Avant d'aborder le graphe complet, considérons uniquement sa dernière étape composée, $f(u(a,b), v(a,b))$, et demandons-nous comment $f$ réagit lorsque nous perturbons $a$ d'une petite quantité $\epsilon$. Les deux nœuds intermédiaires ressentent la perturbation selon leurs dérivées partielles : $u$ se décale en $u + \epsilon\frac{\partial u}{\partial a}$, et $v$ se décale en $v + \epsilon\frac{\partial v}{\partial a}$. En reportant ces deux décalages dans l'approximation linéaire du premier ordre (:numref:`subsec_mdl-gradient`) de $f$, nous obtenons

<!--en:e949353b-->
En relevant le coefficient de $\epsilon$, on obtient la dérivée de la fonction composée par rapport à $a$, qui est la règle de la chaîne à plusieurs variables :

<!--en:50a33455-->
Remarquons les deux symboles distincts employés pour la dérivation ; nous les distinguerons strictement désormais. Le d rond $\partial$ désigne la dérivée de la fonction définissant un nœud donné par rapport à l'un de ses arguments directs, tous ses autres arguments étant maintenus fixes. Le d droit $\mathrm{d}$ désigne la dérivée *totale* $\mathrm{d}f/\mathrm{d}a$, qui laisse réagir toutes les variables situées en aval de $a$. (Pour un nœud d'entrée, la dérivée totale coïncide avec la dérivée partielle ordinaire de $f$ vue comme fonction des seules entrées.) Géométriquement, il existe deux *chemins* orientés par lesquels $a$ influence $f$, à savoir $a \to u \to f$ et $a \to v \to f$. Chaque chemin apporte le produit des dérivées portées par ses arêtes, et la dérivée totale additionne ces contributions sur l'ensemble des chemins.

<!--en:2b3a028d-->
Cet établissement reproduit la démonstration à une variable de la règle de la chaîne (:numref:`sec_mdl-derivative_table`) : nous injectons la variation linéaire des fonctions internes dans le modèle linéaire de la fonction externe. Comme deux variables bougent simultanément, $f$ doit toutefois être *différentiable* en $(u, v)$, et non pas seulement admettre des dérivées partielles. Rappelons le contre-exemple $2xy/(x^2+y^2)$ de la :numref:`subsec_mdl-gradient` : le long de la diagonale $x = y = t$, les deux dérivées partielles s'annulent à l'origine, si bien que la règle de la chaîne prédirait une dérivée égale à $0$ en $t = 0$, alors que la fonction y saute de façon discontinue de $0$ à $1$.

<!--en:c5d798b3-->
### Dérivées d'arête et dérivées totales

<!--en:f322f94e-->
Le même raisonnement s'étend par récurrence à tout graphe orienté acyclique. Définissons la *dérivée d'arête* (edge derivative) d'un nœud par rapport à l'un de ses parents comme la dérivée partielle de la fonction de ce nœud par rapport à ce parent, tous les autres parents étant maintenus fixes. La dérivée totale d'une sortie $f$ par rapport à une entrée $x$ vaut alors

<!--en:61a80f28-->
Autrement dit, chaque chemin orienté reliant $x$ à $f$ multiplie les taux de variation locaux portés par ses arêtes, et la dérivée totale additionne ces produits sur tous les chemins.

<!--en:8dbb8527-->
Un graphe muni d'une connexion résiduelle montre clairement pourquoi il ne faut jamais confondre dérivées d'arête et dérivées totales. Considérons le système à cinq nœuds

<!--en:aef4de5c-->
Ici, $f$ dépend de $r$ et $s$, mais aussi directement de $p$ par une arête directe de contournement (:numref:`fig_mdl-chain-2`). Par conséquent, l'entrée $y$ atteint $f$ suivant trois chemins distincts : $y \to p \to r \to f$, le raccourci $y \to p \to f$ et $y \to q \to s \to f$. Les dérivées locales d'arête valent $\partial f/\partial r = \partial f/\partial p = \partial f/\partial s = 1$, $\partial r/\partial p = 2p$, $\partial s/\partial q = 2q$, $\partial p/\partial y = 1$ et $\partial q/\partial y = -1$. La somme des trois produits de chemins donne

<!--en:fc5cf4d8-->
Nous pouvons le vérifier directement en remplaçant chaque variable dans $f$ : $f = (x+y)^2 + (x+y) + (x-y)^2$, dont la dérivée par rapport à $y$ est bien $1 + 4y$. En $(x, y) = (1, 2)$, nous avons $p = 3$ et $q = -1$, de sorte que les trois chemins apportent $6 + 1 + 2 = 9 = 1 + 4 \cdot 2$. Remarquons la distinction nette au nœud $p$ : la dérivée *d'arête* $\partial f/\partial p$ vaut simplement $1$ ($r$ étant maintenu fixe), tandis que la dérivée *totale* $\mathrm{d}f/\mathrm{d}p$ prend en compte à la fois l'arête directe et la voie indirecte passant par $r$, ce qui donne $2p + 1 = 7$. Confondre ces deux quantités constitue l'erreur la plus fréquente lors de l'application de la règle de la chaîne à plusieurs variables.

<!--en:9d185778-->
![Le graphe de dépendances de l':eqref:`eq_mdl-multi_func_def_2` : l'entrée $y$ atteint $f$ par trois chemins, à savoir $y\to p\to r\to f$, l'arête directe $y\to p\to f$ et $y\to q\to s\to f$.](../img/mdl-cal-chain-net2.svg)

<!--en:1d9f6bb7-->
Ce point de vue en somme sur les chemins explique également comment les gradients circulent à travers les architectures profondes. Les mécanismes qui ouvrent ou ferment des chemins, tels que les portes d'un LSTM (:numref:`sec_lstm`) ou les connexions résiduelles d'un réseau résiduel (:numref:`sec_resnet`), façonnent directement l'apprentissage en contrôlant quels chemins ramènent le signal de gradient jusqu'aux premières couches.

<!--en:c3c9823b-->
## Rétropropagation

<!--en:5cbd0f46-->
En tant qu'identité mathématique, la somme sur les chemins de l':eqref:`eq_mdl-chain-rule-paths` est entièrement générale : elle livre toutes les dérivées de n'importe quel graphe de calcul. Prise au pied de la lettre comme algorithme, elle est toutefois sans espoir, car le nombre de chemins peut croître exponentiellement avec la profondeur. Même une simple chaîne de $m$ étages comportant deux nœuds parallèles par étage contient déjà $2^m$ chemins du début à la fin. Heureusement, ces chemins se chevauchent largement, et tout sous-produit partagé par de nombreux chemins n'a besoin d'être calculé qu'une seule fois. L'ordre dans lequel nous factorisons ces sous-produits partagés détermine le coût de calcul.

<!--en:b052fdcc-->
### Mode direct

<!--en:0d53ea45-->
Comparons deux manières de factoriser cette somme sur notre fonction à quatre entrées de l':eqref:`eq_mdl-multi_func_def` au point $(w, x, y, z) = (1, 1, -2, 1)$. Une *passe avant* évalue les nœuds dans l'ordre topologique : $a = 1^2 = 1$, $b = 3^2 = 9$, $u = 10^2 = 100$, $v = (-8)^2 = 64$ et $f = 164^2 = 26896$. À partir de ces valeurs aux nœuds, nous lisons directement toutes les dérivées locales d'arête :

<!--en:6fe669d2-->
Chaque dérivée d'arête est une quantité locale calculée uniquement à partir d'un nœud et de ses parents immédiats.

<!--en:0de02097-->
Pour déterminer $\mathrm{d}f/\mathrm{d}w$, remarquons que les quatre chemins reliant $w$ à $f$ passent d'abord par $a$ ou $b$, puis par $u$ ou $v$. En factorisant les chemins depuis l'entrée $w$ vers l'aval du graphe, nous obtenons

<!--en:fc39b061-->
Les deux sommes entre parenthèses valent simplement $\mathrm{d}u/\mathrm{d}w = 160$ et $\mathrm{d}v/\mathrm{d}w = 64$, c'est-à-dire les dérivées totales des nœuds intermédiaires par rapport à $w$. Propager ainsi vers l'aval du graphe la sensibilité par rapport à une entrée s'appelle le *mode direct* (forward mode). Nous pouvons vérifier ce calcul en Python pur :

<!--en:01324504-->
Le mode direct renvoie $\mathrm{d}f/\mathrm{d}w = 73472$, mais aucune de ses dérivées intermédiaires ne peut être réutilisée pour $x$, $y$ ou $z$ : tant $\mathrm{d}u/\mathrm{d}w$ que $\mathrm{d}v/\mathrm{d}w$ sont propres à la seule variable $w$. Comme l'entraînement d'un réseau de neurones exige la dérivée d'une unique perte scalaire par rapport à chacun des paramètres, les calculer une entrée à la fois laisse inexploitée la majeure partie de la structure partagée.

<!--en:bdf523ee-->
### Adjoints et passe arrière

<!--en:d99fe186-->
Le remède consiste à inverser la perspective : maintenir la sortie fixe plutôt que l'entrée. Le mode direct fixait une entrée et demandait comment chaque nœud aval y réagit. Nous fixons à présent l'unique sortie $f$ et demandons comment elle réagit à chaque nœud amont. Définissons l'*adjoint* $\bar{n}$ d'un nœud $n$ comme la dérivée totale $\mathrm{d}f/\mathrm{d}n$ de la sortie par rapport à $n$, autrement dit la somme des produits de dérivées d'arête sur tous les chemins orientés reliant $n$ à $f$. Tout chemin de ce type doit quitter $n$ par l'un de ses enfants immédiats $c$, et la somme des chemins restants de $c$ jusqu'à $f$ vaut $\bar{c}$. Regrouper la somme sur les chemins de l':eqref:`eq_mdl-chain-rule-paths` selon cette première arête sortante la transforme en une relation de récurrence élémentaire :

<!--en:d431eb95-->
Seules des dérivées locales d'arête et les adjoints de nœuds situés en aval figurent au membre de droite. En partant de $\bar f = 1$ et en parcourant les nœuds dans l'ordre topologique inverse, l'adjoint de chaque enfant est déjà connu au moment où nous en avons besoin. Sur le graphe à arête directe de l':eqref:`eq_mdl-multi_func_def_2`, par exemple, la récurrence donne $\bar r = 1$ et $\bar p = \bar r \cdot 2p + \bar f \cdot 1 = 7$, retrouvant bien la dérivée totale calculée plus haut. Appliquer le même balayage à notre graphe à quatre entrées donne :

<!--en:058ba842-->
* $\bar{a} = \bar{u}\cdot 20 + \bar{v}\cdot(-16) = 1312$ et
  $\bar{b} = \bar{u}\cdot 20 + \bar{v}\cdot 16 = 11808$ ;

<!--en:febc6148-->
* $\bar{w} = \bar{x} = \bar{a}\cdot 2 + \bar{b}\cdot 6 = 73472$ et
  $\bar{y} = \bar{z} = \bar{a}\cdot 2 - \bar{b}\cdot 6 = -68224$.

<!--en:f6c81987-->
Une seule *passe arrière* produit ainsi d'un seul coup les dérivées partielles par rapport aux quatre entrées (:numref:`fig_mdl-cal-backward-sweep`). Exécutons ce balayage arrière en Python en réutilisant les dérivées d'arête de la cellule précédente.

<!--en:154bbe90-->
![(a) La passe avant enregistre chaque valeur de nœud et chaque dérivée locale d'arête. (b) La passe arrière accumule les adjoints à partir de $\bar f = 1$, donnant $\bar a = 328\cdot 20 + 328\cdot(-16) = 1312$ et $\bar w = 1312\cdot 2 + 11808\cdot 6 = 73472$.](../img/mdl-cal-backward-sweep.svg)

<!--en:91d07a0e-->
Les dérivées par rapport à $w$ et $x$ coïncident, tout comme celles par rapport à $y$ et $z$, car $f$ ne dépend de ses entrées qu'à travers les combinaisons $w + x$ et $y + z$.

<!--en:5f9e192e-->
Un rapide décompte des opérations rend l'avantage concret. Le mode direct exige six multiplications par entrée (deux chacune pour $\mathrm{d}u/\mathrm{d}w$, $\mathrm{d}v/\mathrm{d}w$ et $\mathrm{d}f/\mathrm{d}w$), soit $24$ au total pour les quatre entrées. La passe arrière nécessite quatre multiplications pour calculer $\bar a$ et $\bar b$, puis deux par entrée, soit $12$ au total, parce qu'elle ne parcourt qu'une seule fois la partie supérieure partagée du graphe. Un facteur deux sur un graphe jouet reste modeste, mais l'écart se creuse rapidement avec le nombre d'entrées : chaque entrée supplémentaire coûte au mode direct une traversée complète du graphe, tandis que la passe arrière n'a besoin que de deux multiplications de plus.

<!--en:c4e1ee21-->
### La rétropropagation dans un framework

<!--en:7d234ed0-->
Calculer des dérivées en propageant les adjoints de la sortie vers les entrées constitue la *rétropropagation* (backpropagation) :cite:`Rumelhart.Hinton.Williams.ea.1988`, que la :numref:`sec_backprop` applique aux perceptrons multicouches. Tout moteur moderne de différentiation automatique exécute les deux mêmes passes : il enregistre les valeurs intermédiaires (ou les opérations nécessaires pour former les dérivées d'arête) lors de la passe avant, puis accumule les adjoints lors de la passe arrière. Vérifions notre calcul à la main face à la différentiation automatique du framework sur les quatre mêmes entrées.

<!--en:b511dc74-->
Le framework renvoie $(73472, 73472, -68224, -68224)$, ce qui correspond aux adjoints de notre calcul à la main. L'accord est exact et non approché, car chaque nombre intermédiaire est un entier inférieur à $2^{24}$, que la simple précision représente sans erreur d'arrondi.

<!--en:674d3790-->
Jusqu'ici, chaque nœud de nos graphes était un scalaire, et nous pouvions compter les multiplications au dos d'une enveloppe. Dans un vrai réseau de neurones, chaque couche applique un vecteur sur un vecteur, si bien que les dérivées d'arête deviennent des matrices et que l'ordre dans lequel ces matrices sont multipliées importe bien davantage que l'ordre de multiplications scalaires. Nous franchissons ce pas dans la :numref:`sec_mdl-matrix-calculus`.

<!--en:30ac03ff-->
## Résumé

<!--en:80fc84f9-->
Sur un graphe de calcul, la dérivée totale d'une sortie par rapport à une entrée est égale à la somme, sur tous les chemins orientés qui les relient, des produits des dérivées locales d'arête. L'adjoint d'un nœud, c'est-à-dire la dérivée totale de la sortie par rapport à ce nœud, rassemble tous les chemins qui en partent. Factoriser ces chemins selon leur première arête sortante fournit une relation de récurrence qui, exécutée à rebours depuis la sortie, calcule tous les adjoints en une seule passe. Cette accumulation en mode inverse est la rétropropagation. Propager à l'inverse une entrée vers l'avant ne calcule que la dérivée relative à cette entrée, raison pour laquelle la dérivation d'une perte scalaire par rapport à de nombreux paramètres s'effectue toujours en mode inverse.

<!--en:2294243a-->
## Exercices

<!--en:fd8d1db7-->
1. [code] **Passe arrière pour deux unités tanh.** Un réseau comportant une entrée $x$, deux unités cachées et une sortie calcule, pour une cible $t$,

   $$h_i = \tanh(w_i x + b_i) \quad (i = 1, 2), \qquad f = v_1 h_1 + v_2 h_2, \qquad \ell = \tfrac12 (f - t)^2.$$

    1. Dessinez le graphe de dépendances de $\ell$. En Python pur, écrivez une passe avant qui mémorise chaque valeur intermédiaire et une passe arrière qui renvoie les dérivées partielles de $\ell$ par rapport aux six paramètres $w_1, b_1, w_2, b_2, v_1, v_2$. Vérifiez-les à l'aide de la différentiation automatique en $x = 1.5$, $t = 0.5$ et $(w_1, b_1, w_2, b_2, v_1, v_2) = (0.5, 0, -1, 0.2, 1, -0.5)$. Quelle dérivée intermédiaire chacune des six dérivées partielles réutilise-t-elle ?
    1. Fixez $w_1 = 5$ et $x = 2$ en conservant les autres valeurs. Calculez $\partial \ell / \partial w_1$ avec la passe arrière en Python pur et expliquez son ordre de grandeur à partir du produit des dérivées d'arête le long de son chemin. Comparez ce résultat à la valeur renvoyée par la différentiation automatique en simple précision et expliquez la différence. Qu'est-ce que cela implique pour l'entraînement d'une unité dont la pré-activation est grande ?
    1. Fixez $w_1 = w_2$, $b_1 = b_2$ et $v_1 = v_2$. Montrez à partir de la passe arrière que les deux unités reçoivent des gradients identiques, de sorte que la descente de gradient les maintient identiques à chaque pas. Qu'est-ce que cela implique pour l'initialisation des unités cachées ?

<!--en:f18a9b71-->
1. **Chemins à travers un empilement résiduel.** ● Dans un modèle unidimensionnel des réseaux résiduels de la :numref:`sec_resnet`, des blocs scalaires calculent $x_{l+1} = x_l + g_l(x_l)$ pour $l = 0, \ldots, m-1$ avec des fonctions différentiables $g_l$.
    1. Utilisez la règle de la chaîne pour écrire $\partial x_m / \partial x_0$ sous la forme d'un produit de $m$ facteurs.
    1. Développez ce produit et associez chaque terme à un chemin orienté reliant $x_0$ à $x_m$ dans le graphe de dépendances. Combien y a-t-il de chemins au total, et combien d'entre eux traversent exactement $k$ des fonctions $g_l$ ? Comparez le nombre de chemins au nombre de multiplications dont une passe arrière a besoin pour calculer $\partial x_m / \partial x_0$.
    1. Pour un réseau entraîné de $m = 54$ blocs résiduels, :citet:`Veit.Wilber.Belongie.2016` ont constaté que la quasi-totalité du gradient circule le long des chemins traversant de $5$ à $17$ blocs. Quelle fraction de l'ensemble des chemins cela représente-t-il ? Supposez maintenant que $g_l'(x_l) = c > 0$ pour chaque bloc. Quelle valeur de $c$ fait en sorte que les chemins traversant environ $11$ blocs apportent la plus forte contribution à $\partial x_m / \partial x_0$, et quelle part de la dérivée les chemins traversant de $5$ à $17$ blocs portent-ils alors ?

<!--en:94a5ffd8-->
1. [code] **Contrôles de gradient en simple précision.** ● Un contrôle de gradient compare une passe arrière à la différence centrée $\bigl(f(w + h, x, y, z) - f(w - h, x, y, z)\bigr) / (2h)$. Soit $f$ la fonction de l':eqref:`eq_mdl-multi_func_def`, dont la dérivée partielle exacte en $(w, x, y, z) = (1, 1, -2, 1)$ vaut $\partial f / \partial w = 73472$.
    1. Implémentez $f$ en NumPy et calculez la différence centrée en ce point pour $h = 10^{-1}, 10^{-2}, \ldots, 10^{-12}$, une fois en `float64` et une fois en `float32`. Tracez l'erreur relative en fonction de $h$ sur des axes log-log pour les deux précisions, puis relevez le meilleur $h$ et la plus petite erreur relative dans chaque cas.
    1. L'erreur de la différence centrée se compose d'une partie de troncature d'ordre $h^2$ et d'une partie d'arrondi d'ordre $\varepsilon_{\textrm{mach}} |f| / h$, où l'epsilon machine $\varepsilon_{\textrm{mach}}$ vaut environ $2.2 \times 10^{-16}$ pour `float64` et $1.2 \times 10^{-7}$ pour `float32`. De quels facteurs le meilleur $h$ et la plus petite erreur relative devraient-ils varier lorsqu'on passe de `float64` à `float32` ? Comparez les facteurs prédits à la figure obtenue.
    1. Quelle tolérance sur l'erreur relative un contrôle de gradient en `float32` peut-il employer sans rejeter une passe arrière exacte ? Pourquoi exécute-t-on les contrôles de gradient en double précision ?
    1. Pourquoi l'estimation en `float32` devient-elle exactement nulle pour les plus petites valeurs de $h$ ?
   :exlabel:`ex_mdl-multivariable-calculus-gradient-check`

<!--en:c1136f50-->
[Discussions](https://d2l.discourse.group/t/36877)

<!--en:6517b282-->
La règle de la chaîne sur les graphes de calcul<br>**DAG de dépendances · dérivées d'arête et dérivées totales · somme sur les chemins · mode direct · adjoints et rétropropagation**

<!--en:93948f9f-->
::: {.slide title="Pourquoi une passe arrière remplace un million de perturbations"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:5cfd0b5d-->
- **Goulot d'étranglement des perturbations :** perturber $N = 10^8$ paramètres un par un exige $10^8$ passes avant distinctes.

<!--en:1368ff45-->
- **Sous-chemins aval partagés :** l'effet de chaque paramètre amont traverse exactement les mêmes couches supérieures pour atteindre la perte scalaire $f$.

<!--en:72a78c07-->
- **Rétropropagation par factorisation des chemins :** regrouper la somme sur les chemins de la règle de la chaîne en remontant depuis $f$ réutilise chaque dérivée aval pour toutes les entrées.

<!--en:8eb9ca3e-->
::: {.slide title="Représenter une fonction sous forme de graphe de calcul"}

<!--en:438da543-->
[Graphes orientés acycliques]{.kicker}

<!--en:0932638a-->
- **Banc d'essai entier concret à 4 entrées :** quatre entrées $(w, x, y, z)$ traversent les nœuds de la couche 1 $a = (w + x + y + z)^2$ et $b = (w + x - y - z)^2$, puis ceux de la couche 2 $u = (a + b)^2$ et $v = (a - b)^2$, pour produire la sortie scalaire :
  $$f(u, v) = (u + v)^2$$

<!--en:67869503-->
- **Nœuds et arêtes orientées :** chaque nœud stocke une variable intermédiaire, et une arête orientée $n \to c$ indique que la formule définissant le nœud $c$ prend directement $n$ pour argument.

<!--en:4504860f-->
- **Arithmétique entière exacte :** l'élévation au carré maintient toutes les valeurs de nœuds et toutes les dérivées sous forme d'entiers exacts, permettant de vérifier chaque étape sans arrondi en virgule flottante.

<!--en:7affa82f-->
::: {.slide title="Propager une perturbation à travers des branches parallèles"}

<!--en:27498137-->
[Règle de dérivation en chaîne multivariée]{.kicker}

<!--en:38f697ae-->
- **1. Perturber les enfants intermédiaires :** décaler $a \mapsto a + \epsilon$ déplace $u$ de $\Delta u \approx \epsilon\frac{\partial u}{\partial a}$ et $v$ de $\Delta v \approx \epsilon\frac{\partial v}{\partial a}$.

<!--en:a85ed1ea-->
- **2. Reporter dans le modèle linéaire de $f(u, v)$ :** $\Delta f \approx \frac{\partial f}{\partial u}\Delta u + \frac{\partial f}{\partial v}\Delta v$.

<!--en:d98145bd-->
- **3. Additionner les branches parallèles :** $\frac{\mathrm{d}f}{\mathrm{d}a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}$.

<!--en:e6dae895-->
::: {.slide title="Dérivées d'arête (∂) et dérivées totales (d)"}

<!--en:1fcc4bdb-->
[Notation et sémantique]{.kicker}

<!--en:77a0a0c5-->
- **Dérivée d'arête $\frac{\partial c}{\partial n}$ :** dérivée partielle locale de la formule de l'enfant $c$ par rapport au parent $n$, **tous les autres parents directs de $c$ restant fixes**.

<!--en:5d5ec7d4-->
- **Dérivée totale (adjoint) $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ :** taux de variation total de la sortie finale $f$ lorsque le nœud $n$ est perturbé et que **tous les nœuds aval réagissent** le long de chaque chemin orienté $n \to \cdots \to f$.

<!--en:8e055180-->
::: {.slide title="La règle de la chaîne générale comme somme sur les chemins"}

<!--en:45b0fbda-->
[Formule de somme sur les chemins]{.kicker}

<!--en:9709fb0f-->
- **Règle de la chaîne par somme sur les chemins :** $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to \cdots \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ (multiplier le long des arêtes de chaque chemin, additionner entre chemins parallèles).

<!--en:a9cf7fbd-->
- **Explosion exponentielle de l'énumération naïve :** un graphe à $m$ étages comportant 2 nœuds parallèles par étage compte $2^m$ chemins ; la programmation dynamique (différentiation automatique) factorise les nœuds partagés en temps $O(|\text{Edges}|)$.

<!--en:8a58818e-->
::: {.slide title="Connexions résiduelles et interférence entre chemins multiples"}

<!--en:b02ff776-->
[Exemple détaillé]{.kicker}

<!--en:44e25374-->
- **Un DAG à 5 nœuds avec arête directe :** soit $p = x + y$, $q = x - y$, $r = p^2$, $s = q^2$ et $f(r, p, s) = r + p + s$.

<!--en:c869085c-->
- **Trois chemins de $y$ vers $f$ :** le chemin $y \to p \to r \to f$ apporte $1 \cdot 2p \cdot 1 = 2p$, l'arête directe $y \to p \to f$ apporte $1 \cdot 1 = 1$ et le chemin $y \to q \to s \to f$ apporte $1 \cdot 2q \cdot (-1) = -2q$ :
  $$\frac{\mathrm{d}f}{\mathrm{d}y} = 2p + 1 - 2q = 1 + 4y$$

<!--en:404c69f0-->
- **En $(x, y) = (1, 2)$ ($p = 3, q = -1$) :** les trois chemins apportent $6 + 1 + 2 = 9 = 1 + 4(2)$.

<!--en:0e5cc713-->
- **Dérivée d'arête et dérivée totale au nœud $p$ :** l'arête directe vérifie $\frac{\partial f}{\partial p} = 1$ ($r$ étant maintenu fixe), tandis que la dérivée totale vaut $\frac{\mathrm{d}f}{\mathrm{d}p} = 2p + 1 = 7$.

<!--en:321b69d6-->
::: {.slide title="Leçon architecturale : ResNet et portes façonnent les chemins"}

<!--en:8db841f9-->
[Lien avec l'apprentissage profond]{.kicker}

<!--en:35b09515-->
- **Empilement résiduel ($x_{l+1} = x_l + g_l(x_l)$) :** chaque bloc bifurque en une arête directe identité (pente $1$) et une branche résiduelle (pente $g_l'$), donnant $\frac{\mathrm{d}x_m}{\mathrm{d}x_0} = \prod_{l=0}^{m-1}(1 + g_l'(x_l))$.

<!--en:2b648add-->
- **Ensemble de chemins ($2^m$ chemins) :** développer le produit donne $\binom{m}{k}$ chemins traversant $k$ blocs non linéaires et contournant $m - k$ blocs avec une pente unité (Veit et al., 2016).

<!--en:122b468d-->
::: {.slide title="Passe avant et dérivées locales d'arête"}

<!--en:9b873311-->
[Calcul à la main : étape 1]{.kicker}

<!--en:4945d9ff-->
- **Valeurs de la passe avant en $(1, 1, -2, 1)$ :** la couche 1 donne $a = 1^2 = 1$ et $b = 3^2 = 9$ ; la couche 2 donne $u = 10^2 = 100$ et $v = (-8)^2 = 64$ ; la sortie vaut $f = 164^2 = 26{,}896$.

<!--en:ca63b1e8-->
- **Les 14 pentes d'arête connues immédiatement :** les dérivées partielles locales ($\partial a/\partial w = 2$, $\partial b/\partial w = 6$, $\partial u/\partial a = 20$, $\partial v/\partial a = -16$, $\partial f/\partial u = 328$) ne dépendent que de chaque nœud et de ses parents immédiats.

<!--en:8665f67e-->
::: {.slide title="Mode direct : factoriser les chemins depuis une entrée vers l'aval"}

<!--en:7ce6ceb6-->
[Accumulation directe]{.kicker}

<!--en:e7cd3689-->
- **Propager vers l'avant la sensibilité à une entrée :** à $w$ fixé, on calcule $\mathrm{d}a/\mathrm{d}w = 2, \mathrm{d}b/\mathrm{d}w = 6 \implies \mathrm{d}u/\mathrm{d}w = 160, \mathrm{d}v/\mathrm{d}w = 64 \implies \mathrm{d}f/\mathrm{d}w = 328(160 + 64) = 73{,}472$.

<!--en:860f9882-->
- **Pourquoi le mode direct passe mal à l'échelle avec $N$ :** les dérivées tangentes intermédiaires $\mathrm{d}u/\mathrm{d}w$ et $\mathrm{d}v/\mathrm{d}w$ sont propres à $w$, ce qui exige $N$ balayages distincts ($4 \times 6 = 24$ multiplications) pour $N$ entrées.

<!--en:13504114-->
::: {.slide title="Exécuter le mode direct en Python pur"}

<!--en:f989df99-->
[Vérification par le code]{.kicker}

<!--en:cd26a198-->
Exécuter la passe avant et propager la sensibilité à $w$ vers l'aval en Python confirme $\mathrm{d}f/\mathrm{d}w = 73472$ pour un coût de $6$ multiplications pour cette seule entrée :

<!--en:dcf580d5-->
::: {.slide title="Exécuter le mode direct en Python pur (suite)"}

<!--en:f989df99-2-->
[Vérification par le code]{.kicker}

<!--en:592d05ac-->
Calculer le gradient complet par rapport aux $4$ entrées en mode direct exige $4 \times 6 = 24$ multiplications ($N$ balayages avant distincts pour $N$ entrées).

<!--en:05832826-->
::: {.slide title="Adjoints et factorisation des chemins en mode inverse"}

<!--en:9efce640-->
[Accumulation arrière]{.kicker}

<!--en:8c634445-->
- **Inverser la perspective – fixer la sortie $f$ :** définir l'**adjoint** $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ du nœud $n$ comme la dérivée totale de la sortie finale $f$ par rapport à $n$, initialisée à $\bar{f} = 1$.

<!--en:5e555481-->
- **Regrouper les chemins selon leur première arête sortante :** tout chemin reliant $n$ à $f$ passe d'abord par un enfant immédiat $c$ de $n$, et la somme des chemins restants de $c$ à $f$ vaut $\bar{c}$ :
  $$\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\,\frac{\partial c}{\partial n}$$

<!--en:d5d3e295-->
- **Un seul balayage inverse pour toutes les entrées :** parcourir les nœuds dans l'ordre topologique inverse garantit que chaque adjoint enfant $\bar{c}$ est disponible avant le calcul de $\bar{n}$.

<!--en:c41ef000-->
::: {.slide title="Suivre le balayage arrière sur l'ensemble des nœuds"}

<!--en:ec6dc05e-->
[Calcul à la main : étape 2]{.kicker}

<!--en:2b5a03c6-->
- **Récurrence descendante sur les adjoints ($\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$) :** graine $\bar{f} = 1 \implies \bar{u} = \bar{v} = 328 \implies \bar{a} = 1{,}312, \bar{b} = 11{,}808$.

<!--en:1312de57-->
- **Les 4 entrées en 12 multiplications :** $\bar{w} = \bar{x} = 1312(2) + 11808(6) = 73{,}472$ et $\bar{y} = \bar{z} = 1312(2) - 11808(6) = -68{,}224$.

<!--en:2eb455af-->
::: {.slide title="Exécuter le balayage arrière en Python pur"}

<!--en:f989df99-3-->
[Vérification par le code]{.kicker}

<!--en:1052c74e-->
Comme $\bar{a} = 1312$ et $\bar{b} = 11808$ résument déjà toute la partie supérieure du graphe, chaque entrée supplémentaire ne coûte que $2$ multiplications au niveau de la couche inférieure :

<!--en:d69a416f-->
Contrôle de symétrie : $w$ et $x$ n'interviennent dans $a$ et $b$ qu'à travers $w + x$, d'où $\bar{w} = \bar{x} = 73472$ ; de même, $y$ et $z$ n'interviennent qu'à travers $y + z$ avec un signe moins dans $b$, d'où $\bar{y} = \bar{z} = -68224$.

<!--en:fd1a39e6-->
::: {.slide title="Vérifier les adjoints manuels avec l'autograd du framework"}

<!--en:9964fa76-->
[Exécution dans le framework]{.kicker}

<!--en:63e288a5-->
Tout moteur moderne de différentiation automatique exécute exactement cet algorithme en deux phases : enregistrement des valeurs pendant la passe avant et accumulation des adjoints pendant `backward()` :

<!--en:427a0e63-->
Le framework renvoie `[73472., 73472., -68224., -68224.]`, en accord bit pour bit avec le calcul à la main car chaque entier intermédiaire est inférieur à $2^{24} \approx 1.68 \times 10^7$, limite exacte de représentation des entiers en IEEE 754 `float32`.

<!--en:61726cf6-->
::: {.slide title="Piège pratique : contrôles de gradient en Float32"}

<!--en:1b718c47-->
[Vérification numérique]{.kicker}

<!--en:184a2502-->
- **Erreurs concurrentes dans les différences centrées :** l'erreur de troncature varie en $O(h^2)$ pour $h$ grand, tandis que l'annulation soustractive varie en $O(\varepsilon_{\text{mach}}|f|/h)$ pour $h$ petit, donnant un pas optimal $h^\star \propto \varepsilon_{\text{mach}}^{1/3}$ et une erreur minimale en $O(\varepsilon_{\text{mach}}^{2/3})$.

<!--en:fc0dffbe-->
- **Pourquoi `float64` est indispensable :** `float64` atteint une erreur relative $\sim 10^{-11}$ en $h^\star \approx 10^{-5}$, tandis que `float32` plafonne à $\sim 10^{-4}$ et s'annule par soupassement ($w + h == w$) dès que $h \le 10^{-8}$.

<!--en:56d4b52f-->
::: {.slide title="Vérification des acquis : règle de la chaîne sur graphes de calcul"}

<!--en:b6d9a92f-->
[Révision et pratique]{.kicker}

<!--en:e76c05a1-->
Résoudre ces trois questions sur les graphes de calcul et les adjoints :

<!--en:417a71d1-->
1. **Dérivée d'arête et dérivée totale :** dans le graphe $p = x + y$, $r = p^2$, $f = r + 3p$, que valent la dérivée d'arête $\frac{\partial f}{\partial p}$ et la dérivée totale (adjoint) $\bar{p} = \frac{\mathrm{d}f}{\mathrm{d}p}$ en $p = 4$ ?

<!--en:a47c490d-->
2. **Adjoint intermédiaire partagé :** dans un réseau à deux unités cachées $h_1, h_2$, de prédiction $f = v_1 h_1 + v_2 h_2$ et de perte $\ell = \tfrac{1}{2}(f - t)^2$, quel adjoint est calculé une seule fois puis réutilisé par chaque poids du réseau ?

<!--en:b73da965-->
3. **Piège de symétrie (initialisation des poids) :** si deux unités cachées $h_1 = \tanh(w_1 x + b_1)$ et $h_2 = \tanh(w_2 x + b_2)$ sont initialisées à l'identique ($w_1 = w_2$, $b_1 = b_2$, $v_1 = v_2$), qu'advient-il de leurs adjoints $\bar{w}_1, \bar{w}_2$ lors de la rétropropagation ?

<!--en:557b98b6-->
**Réponses :**

<!--en:5bfb03e0-->
1. La dérivée d'arête directe à $r$ fixé vaut $\frac{\partial f}{\partial p} = 3$. La dérivée totale additionne les deux chemins issus de $p$ : $\bar{p} = \frac{\partial f}{\partial r}\frac{\partial r}{\partial p} + \frac{\partial f}{\partial p} = 1(2p) + 3 = 2(4) + 3 = 11$.

<!--en:29209686-->
2. Tous les chemins reliant les paramètres à $\ell$ passent par $f$, si bien que l'adjoint de prédiction $\bar{f} = \frac{\mathrm{d}\ell}{\mathrm{d}f} = f - t$ est calculé une seule fois et partagé par tous les paramètres.

<!--en:fb20f7c0-->
3. Comme les deux chemins sont symétriques, $\bar{h}_1 = \bar{h}_2$, $\bar{w}_1 = \bar{w}_2$ et $\bar{b}_1 = \bar{b}_2$ à chaque pas, de sorte que la descente de gradient met à jour les deux unités exactement de la même façon à tout jamais. Les unités cachées doivent être initialisées avec une asymétrie aléatoire.

<!--en:ccb5a959-->
::: {.slide title="Résumé : graphes de calcul et rétropropagation"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:6d283e1c-->
| Concept / méthode | Formule mathématique | Rôle algorithmique et architectural |

<!--en:f1f67057-->
| **Dérivée d'arête ($\partial$)** | $\frac{\partial c}{\partial n}$ (autres parents directs de $c$ fixés) | Sensibilité locale d'une opération élémentaire isolée |

<!--en:d4f5c287-->
| **Dérivée totale ($\mathrm{d}$ / $\bar{n}$)** | $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ (tous les nœuds aval réagissent) | Sensibilité complète de la sortie finale $f$ au nœud intermédiaire $n$ |

<!--en:62309da6-->
| **Règle de la chaîne par chemins** | $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ | Explique les autoroutes à gradient des connexions résiduelles ($2^m$ chemins dans ResNet) |

<!--en:dbf5df8e-->
| **Balayage en mode direct** | $\dot{n} = \frac{\mathrm{d}n}{\mathrm{d}x_j} = \sum_{p \in \mathrm{parents}(n)} \frac{\partial n}{\partial p}\dot{p}$ | Propage une graine d'entrée vers l'avant ; exige $N$ balayages pour $N$ paramètres |

<!--en:2b231e80-->
| **Mode inverse (rétroprop.)** | $\bar{f} = 1$, $\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\frac{\partial c}{\partial n}$ | Rétropropage une graine de sortie ; calcule les $N$ gradients en $1$ balayage |

<!--en:326e6598-->
| **Contrôle par différences centrées** | $\frac{f(w+h)-f(w-h)}{2h} = f'(w) + O(h^2) + O(\frac{\varepsilon_{\text{mach}}}{h})$ | Doit s'exécuter en `float64` ($h \approx 10^{-5}$) pour éviter le plancher d'arrondi de `float32` |
