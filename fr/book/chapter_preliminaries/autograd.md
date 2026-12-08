<!--en:321a9f76-->
# Différentiation automatique

<!--en:c6fa9d57-->
À la :numref:`sec_calculus`, établir à la main le gradient $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r}) = (2, 4)$ de notre modèle linéaire à deux paramètres était élémentaire, mais procéder ainsi à travers des dizaines de couches et des milliards de paramètres serait sans espoir. Les frameworks modernes d'apprentissage profond automatisent ce calcul grâce à la *différentiation automatique* (autograd) : pendant qu'un programme évalue une perte scalaire, le framework enregistre les opérations élémentaires dans un *graphe de calcul* puis parcourt ce graphe en sens inverse par *rétropropagation* (backpropagation) afin d'appliquer mécaniquement la règle de la chaîne. Fait remarquable, qu'un modèle possède deux paramètres ou un milliard, un unique balayage inverse calcule le gradient exact par rapport à *chacun* d'entre eux pour un coût égal à un petit multiple constant de celui de la passe avant.

<!--en:cf8ffdd8-->
## Calcul des gradients

<!--en:9a7f0043-->
### La passe avant

<!--en:e1a73137-->
Commençons par mettre en place le modèle linéaire $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ en $\mathbf{w} = (1, 0)$ de la :numref:`sec_calculus` à l'aide des tenseurs du framework, en n'écrivant que la passe avant :

<!--en:24a843c5-->
Comme l'enregistrement des opérations et la conservation des activations intermédiaires consomment de la mémoire, le framework ne suit que les opérations qui dépendent de paramètres explicitement marqués pour le calcul de gradients.

<!--en:85210098-->
Appeler `w.attach_grad()` marque `w` pour le suivi du gradient et alloue son tampon `w.grad` (initialisé à zéro) :

<!--en:4291d98a-->
Appeler `w.requires_grad_(True)` marque `w` sur place afin que PyTorch suive les opérations impliquant `w` et stocke le gradient résultant dans `w.grad` :

<!--en:c7aea1f1-->
Encapsuler `w` dans `tf.Variable` le désigne comme paramètre entraînable automatiquement surveillé par les bandes de gradient :

<!--en:117f3d1f-->
Évaluons maintenant `L = loss(w)` à l'intérieur d'un bloc `with autograd.record():` afin que MXNet enregistre les opérations reliant `w` à `L` :

<!--en:5a5f91b6-->
Évaluons maintenant `L = loss(w)` ; PyTorch enregistre automatiquement la suite d'opérations reliant `w` à `L` :

<!--en:9c74c5e4-->
Évaluons maintenant `L = loss(w)` à l'intérieur d'un bloc `with tf.GradientTape() as t:` afin que TensorFlow enregistre sur la bande `t` les opérations reliant `w` à `L` :

<!--en:26ef09db-->
JAX adopte une approche purement fonctionnelle : les tableaux ne portent aucun tampon mutable de gradient, de sorte qu'évaluer `loss(w)` isolément exécute une arithmétique ordinaire sur tableaux et renvoie `1.0`. C'est `jax.grad(loss)` qui tracera `loss` lorsque nous la différentierons plus bas :

<!--en:5bee0d8c-->
Remarquez l'attribut `grad_fn=<SumBackward0>` sur `L`, qui mémorise la dernière opération du graphe de calcul.

<!--en:1dbba45a-->
La trace enregistrée forme le *graphe de calcul* représenté dans la :numref:`fig_autograd_graph`, qui décompose la perte en quatre opérations élémentaires : $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$, $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$, $\mathbf{s} = \mathbf{r} \odot \mathbf{r}$ et $L = \sum_i s_i$.

<!--en:77e38cac-->
![Le graphe de calcul de $L = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ en $\mathbf{w} = (1, 0)$, avec un nœud pour $\mathbf{w}$ et pour chaque grandeur calculée à partir de lui ; les constantes $\mathbf{X}$ et $\mathbf{y}$ ne sont pas représentées, et $\mathbf{r} \odot \mathbf{r}$ désigne le carré élément par élément. Chaque nœud affiche sa valeur (noir) et le gradient de $L$ par rapport à lui (rouge). La passe avant (bleu) s'exécute de gauche à droite ; la passe arrière (rouge) part de $1$ en $L$ et applique la règle locale de chaque opération, de droite à gauche.](../img/autograd-comp-graph.svg)

<!--en:e2e02f72-->
### La passe arrière

<!--en:cab06b1c-->
Déclencher la passe arrière propage les sensibilités depuis $\partial L/\partial L = 1$ en sortie jusqu'à $\mathbf{w}$ à travers la règle locale de dérivation de chaque nœud,

<!--en:687852ac-->
ce qui redonne bien $(2, 4)$ :

<!--en:1da3ec35-->
`L.backward()` exécute la passe arrière et stocke le gradient dans `w.grad`.

<!--en:d81950c1-->
`t.gradient(L, w)` calcule le gradient de `L` par rapport à `w` à partir de la bande `t`.

<!--en:2e8dce24-->
`jax.grad(loss)(w)` évalue la fonction gradient en `w`.

<!--en:dfdf2445-->
Comme les règles locales de rétropropagation ont besoin des activations intermédiaires issues de la passe avant (telles que $\mathbf{r}$ et $\mathbf{X}$), l'entraînement consomme nettement plus de mémoire que l'inférence (:numref:`fig_autograd_memory`).

<!--en:67689383-->
![Occupation mémoire lors d'une passe avant à travers quatre couches de sorties $\mathbf{h}_1, \ldots, \mathbf{h}_4$. (a) Lorsque les gradients sont suivis, chaque sortie est conservée car la passe arrière (rouge) en aura besoin. (b) Lorsqu'ils ne le sont pas, comme en inférence, une sortie peut être libérée dès que la couche suivante l'a utilisée.](../img/autograd-activation-memory.svg)

<!--en:5bafdc1d-->
### Passes arrière répétées

<!--en:2fe9e585-->
Que se passe-t-il lorsque nous évaluons le gradient une seconde fois au même vecteur de paramètres $\mathbf{w}$ ?

<!--en:3a89e956-->
Comme `jax.grad(loss)(w)` est une fonction pure qui renvoie un nouveau tableau à chaque appel et ne stocke aucun état sur `w`, l'appeler à plusieurs reprises renvoie toujours `(2, 4)` sans effet de bord ; pour accumuler les gradients sur plusieurs micro-lots, il vous suffit d'additionner explicitement les tableaux renvoyés.

<!--en:93959838-->
MXNet écrase `w.grad` par défaut lors de chaque nouvelle passe arrière et renvoie donc à nouveau `(2, 4)`.

<!--en:8515fec6-->
Dans PyTorch, `w.grad` devient `(4, 8)` parce que PyTorch *ajoute* par défaut chaque nouveau gradient dans `w.grad`, ce qui facilite la sommation des gradients sur plusieurs micro-lots ou plusieurs termes de perte. Dans une boucle d'entraînement standard, remettez systématiquement le tampon à zéro avant le pas suivant via `w.grad.zero_()`.

<!--en:1a4fd689-->
`t.gradient(L, w)` renvoie un nouveau tenseur sans stocker d'état sur `w`, redonnant `(2, 4)` ; pour accumuler les gradients sur des micro-lots, additionnez explicitement les tenseurs renvoyés.

<!--en:ea810815-->
### Fonctions à valeurs vectorielles

<!--en:685fbefd-->
Lorsqu'une opération produit un vecteur de $m$ sorties $\mathbf{u} \in \mathbb{R}^m$ à partir de $n$ entrées $\mathbf{x} \in \mathbb{R}^n$ avec une matrice jacobienne $\mathbf{J}$ de taille $m \times n$, une passe arrière amorcée par un vecteur de pondération $\mathbf{v} \in \mathbb{R}^m$ calcule le *produit vecteur-jacobienne* transposé $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{x}}(\mathbf{v}^\top \mathbf{u})$ sans matérialiser $\mathbf{J}$. Passer $\mathbf{v} = \mathbf{1}$ sur les erreurs quadratiques par exemple $(r_1^2, r_2^2, r_3^2)$ dérive leur somme :

<!--en:012c6d66-->
`losses.backward(v)` accepte $\mathbf{v}$ (pris égal à $\mathbf{1}$ par défaut s'il est omis).

<!--en:6202f257-->
Appeler `backward()` sur un tenseur non scalaire impose de fournir explicitement $\mathbf{v}$ via `gradient=torch.ones(3)` (ce qui équivaut à `losses.sum().backward()`).

<!--en:c8b5621d-->
`t.gradient` accepte $\mathbf{v}$ via `output_gradients` (pris égal à $\mathbf{1}$ par défaut s'il est omis).

<!--en:56f63dc5-->
`jax.vjp(losses, w)` renvoie la valeur avant ainsi qu'une fonction associant $(\mathbf{J}^\top\mathbf{v},)$ à $\mathbf{v}$.

<!--en:f5d36c16-->
## Contrôle du graphe

<!--en:5054076c-->
### Détachement de valeurs

<!--en:a12480a2-->
*Détacher* un tenseur crée une vue ou une copie portant les mêmes valeurs numériques mais dépourvue de tout lien avec ses ancêtres dans le graphe de calcul, de sorte que la rétropropagation le traite comme une constante. Considérons $u = x^2$ et $z = u x$ sur $\mathbf{x} = (0, 1, 2, 3)$ (:numref:`fig_autograd_detach`) : lorsque $u$ reste attaché, le gradient emprunte les deux chemins pour donner $\partial z/\partial x = 3x^2$ ; lorsque $u$ est détaché en $c$, dériver $z = c x$ traite $c$ comme une constante et donne $\partial z/\partial x = c = x^2$ (opération essentielle chaque fois qu'un réseau calcule sa propre cible d'amorçage, comme dans le Q-learning profond à la :numref:`sec_dqn`).

<!--en:1fe60a00-->
![Le produit $z = ux$ avec $u = x^2$, (a) attaché et (b) détaché. Les flèches bleues représentent les opérations de la passe avant ; les flèches rouges indiquent la passe arrière, étiquetées par les dérivées locales par lesquelles elle multiplie. Détacher $u$ crée une constante $c$ de même valeur sans connexion avec $x$.](../img/autograd-detach.svg)

<!--en:d370327f-->
`u.detach()` renvoie un tenseur partageant les valeurs de `u` mais dépouillé de son historique.

<!--en:eded9e78-->
`tf.stop_gradient(u)` transmet `u` lors de la passe avant tout en bloquant les gradients à rebours.

<!--en:6537b7d4-->
`jax.lax.stop_gradient(u)` bloque les gradients à l'intérieur d'une fonction différentiée.

<!--en:7d9d00fd-->
À l'inverse, si nous calculons directement `z = u * x` sans détacher `u`, la rétropropagation traverse les deux facteurs de $z = x^3$ et renvoie $\partial z / \partial x = 3x^2 = (0, 3, 12, 27)$ :

<!--en:0b77f7b8-->
### Désactivation du suivi du gradient

<!--en:44c4d108-->
Lors de la validation, de l'inférence ou des mises à jour des paramètres $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$, nous désactivons le suivi du gradient afin que ces opérations ne soient pas enregistrées dans le graphe de la perte :

<!--en:c6ef6e53-->
Le code hors de `autograd.record()` s'exécute sans enregistrement ; `w[:] = ...` met `w` à jour sur place tout en conservant `w.grad`.

<!--en:3e99d3fa-->
`with torch.no_grad():` désactive le suivi (indispensable pour modifier sur place un tenseur feuille doté de `requires_grad=True`).

<!--en:8f5847ed-->
Le code hors de `tf.GradientTape` s'exécute sans enregistrement ; `w.assign_sub(...)` met `w` à jour sur place.

<!--en:fd254edc-->
En dehors de `jax.grad`, l'arithmétique sur tableaux s'exécute sans traçage.

<!--en:9fa8f97b-->
Comme à la :numref:`sec_calculus`, un pas avec $\eta = 0.1$ déplace $\mathbf{w}$ de $(1, 0)$ à $(0.8, -0.4)$ et abaisse la perte de $1$ à $0.4$.

<!--en:cde7bea8-->
## Différentiation de programmes

<!--en:08cc83c2-->
### Flot de contrôle

<!--en:6a4c84b4-->
Comme autograd enregistre la suite d'opérations élémentaires qui se sont *effectivement exécutées* sur une entrée donnée, il différentie directement des fonctions Python comportant des boucles `while` et des branchements `if`/`else` dépendant des données :

<!--en:874ee0de-->
Pour tout scalaire non nul $a$ (en $a = 0$, la boucle `while` ne se terminerait jamais), `f(a)` exécute une suite fixée de multiplications par $2$ (et éventuellement par $100$), de sorte que `f(a) = k * a` est linéaire par morceaux de pente locale $k = f(a)/a$ (:numref:`fig_autograd_dynamic`). Plus précisément, $a = 0.3$ est doublé $12$ fois pour atteindre $0.3 \times 2^{12} = 1228.8 \ge 1000$ et emprunte la branche strictement positive ($k = 2^{12} = 4096$), tandis que $a = -0.75$ est doublé $11$ fois jusqu'à $-1536$ et emprunte la branche `else` ($k = 100 \times 2^{11} = 204{,}800$). Autograd retrouve exactement ces deux pentes :

<!--en:a609f90f-->
![Les graphes enregistrés par `f` pour deux entrées. Pour $a = 0.3$, `f` double $a$ $12$ fois et la première branche s'exécute ; pour $a = -0.75$, elle double $a$ $11$ fois et la seconde branche s'exécute. Chaque graphe est linéaire en $a$, avec sa propre pente.](../img/autograd-dynamic.svg)

<!--en:d983e5f5-->
Gardez à l'esprit qu'autograd différentie la *trace exécutée* plutôt que la fonction mathématique abstraite : en un point de seuil où le nombre d'itérations saute, $f(a)$ est discontinue, mais autograd renvoie malgré tout la pente de la branche qui s'est exécutée.

<!--en:8dcc7309-->
## Modes direct et inverse

<!--en:ec4a3859-->
Pour une application $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$ de matrice jacobienne $\mathbf{J}$ de taille $m \times n$, la règle de la chaîne peut être parcourue dans un sens ou dans l'autre (:numref:`fig_autograd_fwd_rev` ; voir :citet:`Wengert.1964,Linnainmaa.1970` et la :numref:`sec_mdl-matrix-calculus-autodiff`) :

<!--en:2a33f32d-->
* **Mode inverse (produit vecteur-jacobienne, VJP) :** un balayage inverse amorcé en sortie par $\mathbf{v} \in \mathbb{R}^m$ calcule $\mathbf{J}^\top \mathbf{v}$ ; l'amorcer avec le $j^\textrm{th}$ vecteur de la base canonique $\mathbf{v} = \mathbf{e}_j$ extrait la ligne $j$ de $\mathbf{J}$ ($m$ balayages pour la jacobienne complète).

<!--en:66ded8ad-->
* **Mode direct (produit jacobienne-vecteur, JVP) :** un balayage direct amorcé en entrée par une tangente $\mathbf{d} \in \mathbb{R}^n$ propage les dérivées vers l'avant en parallèle des valeurs afin de calculer $\mathbf{J}\mathbf{d}$ ; l'amorcer avec $\mathbf{d} = \mathbf{e}_i$ extrait la colonne $i$ de $\mathbf{J}$ ($n$ balayages pour la jacobienne complète, avec un surcoût mémoire constant de $2\times$).

<!--en:ffb242db-->
![Deux manières de remplir la matrice jacobienne $\mathbf{J}$ de taille $m \times n$ d'une fonction à $n$ entrées et $m$ sorties : (a) le mode direct, en $n$ balayages au total ; (b) le mode inverse, en $m$ balayages au total.](../img/autograd-fwd-vs-rev.svg)

<!--en:0a96d980-->
MXNet n'implémente que la différentiation automatique en mode inverse.

<!--en:2511c0e9-->
PyTorch propose `torch.func.vjp`, `torch.func.jvp`, `torch.func.jacrev` et `torch.func.jacfwd`.

<!--en:34a5499e-->
TensorFlow propose `GradientTape.jacobian` (mode inverse) et `tf.autodiff.ForwardAccumulator` (mode direct).

<!--en:911ee726-->
JAX propose `jax.vjp`, `jax.jvp`, `jax.jacrev` et `jax.jacfwd`.

<!--en:1621c5cb-->
Une fonction de perte scalaire possède $m = 1$ sortie et $n$ paramètres, de sorte que sa matrice jacobienne se réduit à une unique ligne $\nabla_{\mathbf{w}} L^\top$. Le mode inverse, c'est-à-dire la *rétropropagation*, calcule l'ensemble des $n$ composantes du gradient en *un seul balayage*, alors que le mode direct exigerait $n$ balayages, ce qui explique pourquoi le mode inverse est universellement employé pour entraîner les réseaux profonds.

<!--en:30ac03ff-->
## Résumé

<!--en:5af680dd-->
La différentiation automatique consigne les opérations élémentaires d'une passe avant au sein d'un graphe de calcul et applique en sens inverse les règles locales de dérivation pour calculer les gradients exacts, retrouvant $\nabla_{\mathbf{w}} L = (2, 4)$ sur notre modèle linéaire sans écrire à la main le moindre code de dérivée. Détacher une valeur intermédiaire coupe son historique afin que la rétropropagation la traite comme une constante, tandis que désactiver le suivi du gradient maintient les mises à jour des paramètres et les évaluations d'inférence en dehors du graphe et évite de mettre en cache les activations avant. Comme le graphe enregistre les opérations qui se sont réellement exécutées sur une entrée donnée, autograd différentie sans difficulté à travers les boucles et les structures conditionnelles de Python. Enfin, un balayage en mode direct calcule un produit jacobienne-vecteur $\mathbf{J}\mathbf{d}$ (une colonne par vecteur de base) tandis qu'un balayage en mode inverse calcule un produit vecteur-jacobienne $\mathbf{J}^\top\mathbf{v}$ (une ligne par vecteur de base), si bien que pour une perte scalaire ($m = 1$), un unique balayage inverse fournit le gradient complet sur les $n$ paramètres.

<!--en:2294243a-->
## Exercices

<!--en:46543801-->
1. [code] **Valeurs intermédiaires détachées.** Soient `u = x * x` et `c = u.detach()`, et considérons `z = c * c`, `z = u * c` et `z = u * u`. Pour chaque expression de `z`, recalculez `u`, `c` et `z` dans un bloc `autograd.record()` puis appelez `z.backward()`. Avant d'exécuter le moindre code, prédisez le résultat de chaque appel, y compris la valeur obtenue dans `x.grad`. Vérifiez vos prédictions et expliquez le rapport entre les gradients obtenus pour `z = u * c` et pour `z = u * u`.

<!--en:5ee70aef-->
2. [code] **Mises à jour manuelles des paramètres.** Effectuez le pas de gradient de cette section sous la forme `w = w - 0.1 * w.grad` au lieu de `w[:] = w - 0.1 * w.grad`, puis inspectez `w.grad`. Expliquez ce que cette réaffectation a produit sur le tampon alloué par `attach_grad`, prédisez ce que fera une seconde passe avant enregistrée suivie de `backward`, puis vérifiez-le.

<!--en:ba97f06b-->
1. [code] **Valeurs intermédiaires détachées.** Soient `u = x * x` et `c = u.detach()`, et considérons `z = c * c`, `z = u * c` et `z = u * u`. Pour chaque expression de `z`, recalculez `u` et `c`, réinitialisez `x.grad` et appelez `backward` sur la somme des éléments de `z`. Avant d'exécuter le moindre code, prédisez le résultat de chaque appel, y compris la valeur obtenue dans `x.grad`. Vérifiez vos prédictions et expliquez le rapport entre les gradients obtenus pour `z = u * c` et pour `z = u * u`.

<!--en:70f8818c-->
2. [code] **Mises à jour manuelles des paramètres.** Effectuez le pas de gradient de cette section sous la forme `w = w - 0.1 * w.grad`, en dehors de `torch.no_grad()`, et inspectez `w.requires_grad`, `w.grad_fn`, `w.is_leaf` et `w.grad`. Expliquez l'effet de cette mise à jour sur le graphe, prédisez ce qu'une seconde passe avant suivie d'une passe arrière laissera dans `w.grad`, puis vérifiez-le.

<!--en:145bfcd7-->
1. [code] **Valeurs intermédiaires détachées.** Soient `u = x * x` et `c = tf.stop_gradient(u)` à l'intérieur d'une bande persistante `tf.GradientTape` `t`. Avant d'exécuter le moindre code, prédisez `t.gradient(z, x)` pour `z = c * c`, `z = u * c` et `z = u * u`, tous calculés à l'intérieur de `t`. Vérifiez vos prédictions et expliquez le rapport entre les résultats obtenus pour `z = u * c` et pour `z = u * u`.

<!--en:93468bd7-->
2. [code] **Mises à jour manuelles des paramètres.** Effectuez le pas de gradient de cette section sous la forme `w = w - 0.1 * g`, où `g` est le gradient renvoyé par la bande, au lieu d'utiliser `assign_sub`, puis inspectez `type(w)`. Prédisez ce que renvoie `gradient` lors d'une seconde passe avant sous une nouvelle bande, vérifiez-le et expliquez pourquoi une boucle d'entraînement met à jour ses variables avec `assign_sub`.

<!--en:d8691d1d-->
1. [code] **Valeurs intermédiaires détachées.** Écrivez trois fonctions de `x` qui calculent `u = x * x` et `c = jax.lax.stop_gradient(u)` et renvoient respectivement `c * c`, `u * c` et `u * u`. Avant d'exécuter le moindre code, prédisez le gradient de la somme des éléments de chaque résultat par rapport à `x`. Vérifiez vos prédictions avec `jax.grad` et expliquez le rapport entre les résultats obtenus pour `u * c` et pour `u * u`.

<!--en:8f79c6d8-->
2. [code] **Mises à jour manuelles des paramètres.** Soient `w = jnp.arange(4.0)` et `g = lambda x: (w * x).sum()`, qui lit `w` depuis la portée englobante. Prédisez `jax.grad(g)(x)`, vérifiez-le et indiquez par rapport à quel tableau `jax.grad` différentie. Réécrivez ensuite `g` afin que `jax.grad` renvoie le gradient de `(w * x).sum()` par rapport à `w`, utilisez-le pour effectuer une mise à jour de `w` avec un taux d'apprentissage de 0,1 et expliquez ce que cela implique sur la manière dont une boucle d'entraînement JAX doit passer les paramètres à la fonction de perte.

<!--en:48f06460-->
3. [code] **D'une entrée scalaire à une entrée vectorielle.** Remplacez l'entrée scalaire `a` de la fonction `f` définie à la :numref:`subsec_autograd_control_flow` par un vecteur aléatoire de longueur 5, et dérivez la somme des éléments de `fa = f(a)` par rapport à `a`.
    1. Exprimez `f(a)` en fonction de `a`, puis donnez la matrice jacobienne de `f` en `a` ainsi que le gradient de la somme des éléments de `fa`.
    1. Calculez ce gradient par différentiation automatique et vérifiez s'il est toujours égal à `fa / a` élément par élément.
    1. Décrivez l'ensemble des entrées `a` en lesquelles `f` présente un saut. Quelle partie de cet ensemble n'a pas d'équivalent pour une entrée scalaire ?

<!--en:8a45abd7-->
1. [code] **Programmes face aux fonctions.** La différentiation automatique dérive les opérations qu'un programme exécute, et non la fonction mathématique qu'il calcule.
    1. Les fonctions $|x|$ et $\sqrt{x^2}$ sont égales. Calculez la dérivée de chacune en $x = 0$ par différentiation automatique à l'aide des fonctions valeur absolue et racine carrée du framework. Expliquez ces deux résultats à partir des dérivées locales des opérations mises en jeu. Aucune des deux fonctions n'est dérivable en $0$ ; lequel des deux résultats est le plus nuisible lors de l'entraînement, et pourquoi ?
    1. Écrivez un programme qui renvoie $x^2$ pour toute entrée $x$, mais dont la dérivée automatique en $x = 0$ vaut $1$ au lieu de $0$. Expliquez pourquoi la différentiation automatique ne peut pas déceler la différence.

<!--en:7827b2eb-->
1. **Coût des dérivées secondes.** ● L'argument de dénombrement de la :numref:`subsec_autograd_fwd_rev` évalue le coût du gradient d'une perte scalaire à $n$ paramètres à un balayage inverse. Utilisez le même raisonnement pour estimer, en nombre d'évaluations de la fonction, le coût de la hessienne complète (la matrice $n \times n$ des dérivées secondes) ainsi que le coût d'un seul produit hessienne-vecteur. Expliquez l'écart entre ces deux coûts.

<!--en:a0062c88-->
[Discussions](https://d2l.discourse.group/t/34)

<!--en:c6310535-->
[Discussions](https://d2l.discourse.group/t/35)

<!--en:aace7e50-->
[Discussions](https://d2l.discourse.group/t/200)

<!--en:e6d9297e-->
[Discussions](https://d2l.discourse.group/t/17970)

<!--en:882c7fed-->
Différentiation automatique : graphes de calcul, mode inverse et programmes dynamiques<br>**modes direct et inverse · graphes de calcul · produits VJP · détachement et mémoire · flot de contrôle dynamique**

<!--en:e9d67459-->
::: {.slide title="Trois façons de différentier du code : pourquoi l'apprentissage profond requiert autograd"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:402fd5d8-->
- **Calcul formel symbolique :** gonflement exponentiel des expressions ; échoue sur les boucles et branchements Python.

<!--en:33486ca2-->
- **Différences finies numériques :** coûtent $O(n)$ évaluations avant ($10^9$ par pas) et perdent la moitié de la précision `float32` par compensation soustractive.

<!--en:4a5e8037-->
- **Autograd en mode inverse :** applique les règles locales exactes de VJP le long de la trace d'exécution pour calculer $\nabla_{\mathbf{w}} L \in \mathbb{R}^n$ en **un seul balayage arrière**.

<!--en:0932e548-->
::: {.slide title="Mode direct face au mode inverse : l'asymétrie n ≫ m"}

<!--en:3141b480-->
[Jacobiennes et balayages]{.kicker}

<!--en:78720556-->
Pour $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ de matrice jacobienne $\mathbf{J}$ de taille $m \times n$ ($J_{ji} = \partial f_j / \partial x_i$) :

<!--en:b0152040-->
- **Mode direct (JVP, $\mathbf{d} \mapsto \mathbf{J}\mathbf{d}$) :** amorce la tangente d'entrée $\dot{\mathbf{x}} = \mathbf{e}_i$ et propage vers l'avant, calculant **une colonne de $\mathbf{J}$** par balayage ($n$ balayages).

<!--en:5769e42a-->
- **Mode inverse (VJP, $\mathbf{v} \mapsto \mathbf{J}^\top \mathbf{v}$) :** amorce l'adjoint de sortie $\bar{\mathbf{y}} = \mathbf{e}_j$ et propage à rebours, calculant **une ligne de $\mathbf{J}$** par balayage ($m$ balayages).

<!--en:2d5d550d-->
- **Pourquoi la rétropropagation passe à l'échelle :** une perte scalaire vérifie $m = 1 \ll n$, de sorte que le mode inverse calcule les $n$ composantes de $\nabla_{\mathbf{w}} L$ en **une seule passe arrière**.

<!--en:99ec0250-->
::: {.slide title="Définir la passe avant : de la perte mathématique au code"}

<!--en:43bf2c56-->
[Trace avant]{.kicker}

<!--en:f01bea4b-->
- Dans les frameworks d'apprentissage profond, on écrit **uniquement la passe avant** ; aucune formule de dérivée écrite à la main n'apparaît dans le code du modèle.

<!--en:7363c44c-->
- **Exemple fil conducteur (§{sec_calculus}) :** le modèle linéaire $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ de matrice de design $\mathbf{X} \in \mathbb{R}^{3 \times 2}$ et cibles $\mathbf{y} = [1, 1, 0]^\top$, évalué en $\mathbf{w} = [1, 0]^\top$.

<!--en:8b4f3a81-->
- Chaque opérateur primitif dans `loss(w)` (produit matrice-vecteur, soustraction, carré élément par élément et somme) embarque sa propre règle locale arrière de VJP.

<!--en:87558343-->
::: {.slide title="Activer le suivi du gradient et enregistrer la trace avant" except="jax"}

<!--en:f39e2496-->
[Construction du graphe]{.kicker}

<!--en:41f766b6-->
- **L'activation explicite économise la VRAM :** les frameworks n'enregistrent des nœuds du graphe orienté acyclique que pour les paramètres explicitement marqués pour le suivi du gradient.

<!--en:ef715e25-->
::: {.slide title="Différentiation fonctionnelle avec jax.grad : fonctions pures sans état mutable" only="jax"}

<!--en:f39e2496-2-->
[Construction du graphe]{.kicker}

<!--en:d8b1a04f-->
- **Transformation fonctionnelle pure :** les tableaux JAX ne portent aucun état `.grad` ; `jax.grad(loss)` transforme `loss(w)` en une fonction pure renvoyant $\nabla_{\mathbf{w}} L(\mathbf{w}) = [2, 4]^\top$.

<!--en:953fe067-->
::: {.slide title="Au cœur du graphe de calcul : valeurs avant et adjoints arrière"}

<!--en:71b62cf0-->
[Mécanisme de la rétropropagation]{.kicker}

<!--en:905933a9-->
- **Passe avant (bleu, gauche $\to$ droite) :** évalue et met en cache les activations intermédiaires en $\mathbf{w} = (1, 0)$ :
  - Prédictions : $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} = (1,1,1)$ $\to$ $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y} = (0,0,1)$ ;
  - Perte : $\mathbf{s} = \mathbf{r}^{\odot 2} = (0,0,1)$ $\to$ $L = \sum_i s_i = 1$

<!--en:dcc5557b-->
- **Passe arrière (rouge, droite $\to$ gauche) :** amorce $\bar{L} = 1$ et applique la règle locale VJP de chaque nœud :
  - Résidus : $\bar{L}=1$ $\to$ $\bar{\mathbf{s}}=(1,1,1)$ $\to$ $\bar{\mathbf{r}} = 2\mathbf{r} \odot \bar{\mathbf{s}} = (0,0,2)$ ;
  - Poids : $\bar{\hat{\mathbf{y}}} = \bar{\mathbf{r}} = (0,0,2)$ $\to$ $\bar{\mathbf{w}} = \mathbf{X}^\top \bar{\hat{\mathbf{y}}} = (2,4)$

<!--en:93808dc4-->
::: {.slide title="Exécuter la passe arrière et vérifier les gradients analytiques"}

<!--en:fe05ce94-->
[Passe arrière]{.kicker}

<!--en:a5b82d6f-->
- Déclencher la passe arrière parcourt le graphe en ordre topologique inverse et retrouve le gradient analytique exact $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r}) = [2, 4]^\top$.

<!--en:e67a5f1a-->
- **Vérification à la main en $\mathbf{w} = [1, 0]^\top$ :**
  - **Résidus :** $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y} = [1, 1, 1]^\top - [1, 1, 0]^\top = [0, 0, 1]^\top$.
  - **VJP arrière :** $\mathbf{X}^\top(2\mathbf{r}) = \begin{bmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$.

<!--en:71a68ca1-->
::: {.slide title="Accumulation de gradients : pourquoi PyTorch additionne dans .grad par défaut" only="pytorch"}

<!--en:8dbd01f1-->
[Tampons à état]{.kicker}

<!--en:7e78258e-->
- **Accumulation par défaut (`w.grad += g`) :** permet de sommer les gradients sur des micro-lots lorsqu'un lot complet dépasse la mémoire du GPU.

<!--en:c723cd28-->
- **Bogue classique :** oublier `w.grad.zero_()` avant le pas suivant additionne sur d'anciens gradients (`(2, 4) + (2, 4) = (4, 8)`).

<!--en:ecb7d932-->
::: {.slide title="Une seconde passe arrière renvoie un nouveau gradient" only="tensorflow,mxnet"}

<!--en:7d59fdbd-->
[Gradients sans état]{.kicker}

<!--en:7d72253e-->
- **Pas d'accumulation par défaut :** chaque passe arrière fournit le seul gradient de la perte courante, de sorte qu'une seconde passe redonne $(2, 4)$ plutôt que $(4, 8)$.

<!--en:32f3c2d5-->
- **Accumuler sur des micro-lots** consiste donc à additionner explicitement les gradients renvoyés.

<!--en:8431ea91-->
::: {.slide title="Accumulation de gradients face aux gradients fonctionnels purs dans JAX" only="jax"}

<!--en:7d59fdbd-2-->
[Gradients sans état]{.kicker}

<!--en:5375bb6c-->
- **Aucun état de gradient stocké :** `jax.grad(loss)(w)` renvoie un nouveau tableau à chaque appel ; il n'y a donc ni tampon à réinitialiser ni ancien gradient susceptible de fausser le pas suivant.

<!--en:ea5671d2-->
::: {.slide title="Rétropropagation pour sorties non scalaires : produits vecteur-jacobienne (VJP)"}

<!--en:a9ce307a-->
[Sorties vectorielles]{.kicker}

<!--en:705dd6ac-->
- Différentier $\mathbf{u}(\mathbf{w}) \in \mathbb{R}^m$ ne forme jamais une matrice jacobienne $m \times n$ ; une passe arrière amorcée par $\mathbf{v} \in \mathbb{R}^m$ calcule $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{w}}(\mathbf{v}^\top \mathbf{u})$ ($\mathbf{v} = \mathbf{1}$ somme les gradients par exemple).

<!--en:ca293c24-->
::: {.slide title="Détacher des sous-graphes avec detach et stop_gradient"}

<!--en:a5ae4216-->
[Chirurgie du graphe]{.kicker}

<!--en:bbceca6c-->
- Pour $u = x^2$ et $z = u \cdot x = x^3$ :
  - **Attaché (a) :** les gradients traversent les deux chemins $\implies \frac{\partial z}{\partial x} = 2x^2 + x^2 = 3x^2$.
  - **Détaché (b) :** `c = u.detach()` (`stop_gradient(u)`) fige $u$ en la constante $x^2 \implies \frac{\partial z}{\partial x}\big|_c = c = x^2$.

<!--en:2587f097-->
- **Cas d'usage en apprentissage :** réseaux cibles de DQN, branches enseignantes BYOL/SimSiam et mises à jour du discriminateur d'un GAN.

<!--en:e4577fd5-->
::: {.slide title="Détacher en code : comparer les gradients attaché (3x²) et détaché (x²)"}

<!--en:af80e978-->
[Détachement en pratique]{.kicker}

<!--en:45e0b126-->
- **Avec `detach()` / `stop_gradient()` (`z = c * x`) :**
  En $\mathbf{x} = [0, 1, 2, 3]^\top$, $c = \mathbf{x}^2 = [0, 1, 4, 9]^\top$ agit comme une constante, donnant $\nabla_{\mathbf{x}} \sum_i z_i = \mathbf{x}^2 = [0, 1, 4, 9]^\top$ :

<!--en:18959810-->
- **Sans `detach()` (`z = u * x`) :**
  Les deux chemins reliant $\mathbf{x}$ à $\mathbf{z}$ propagent des gradients, donnant la dérivée cubique complète $\nabla_{\mathbf{x}} \sum_i z_i = 3\mathbf{x}^2 = [0, 3, 12, 27]^\top$ :

<!--en:ca039c3c-->
::: {.slide title="Mémoire des activations et désactivation du suivi du gradient"}

<!--en:7d907b49-->
[Mémoire et inférence]{.kicker}

<!--en:eeba108d-->
- **L'entraînement met en cache $O(L)$ activations :** les VJP arrière requièrent les valeurs intermédiaires avant ($\mathbf{r}$ pour $2\mathbf{r}$, $\mathbf{X}$ pour $\mathbf{X}^\top$), immobilisant les activations de chaque couche en mémoire HBM jusqu'à la passe arrière.

<!--en:506fd4e5-->
- **Inférence sans suivi :** libère immédiatement le tampon de chaque couche (mémoire en profondeur $O(1)$) et maintient les pas de SGD hors du graphe.

<!--en:978f2682-->
::: {.slide title="Flot de contrôle dynamique : différentier à travers boucles et branchements Python"}

<!--en:90325ab6-->
[Programmes différentiables]{.kicker}

<!--en:47ac8bfd-->
- **Traçage à l'exécution :** chaque évaluation avant enregistre la suite exacte d'opérations tensorielles primitives qui se sont *réellement exécutées* sur cette entrée concrète.

<!--en:3d6dc927-->
- Considérons `f(a)` :
  1. Double répétitivement `b` dans une boucle `while` dépendant des données jusqu'à $\|\mathbf{b}\|_2 \ge 1000$ ($k$ doublements au total).
  2. Bifurque selon `b.sum() > 0` pour renvoyer soit `b`, soit `100 * b`.

<!--en:a29efbab-->
- Pour toute entrée scalaire $a \neq 0$, la trace exécutée se réduit à une chaîne de multiplications $f(a) = m \cdot 2^k \cdot a$ avec $m \in \{1, 100\}$.

<!--en:43a07bc3-->
::: {.slide title="Chaque trace d'exécution construit son propre graphe et retrouve sa pente exacte"}

<!--en:5f712abd-->
[Trace face à la fonction]{.kicker}

<!--en:745298a1-->
- Comme $f(a) = k \cdot a$ est linéaire par morceaux le long de chaque chemin d'exécution, sa dérivée égale la pente exacte $k = f(a) / a$ :
  - $a = 0.3 > 0$ : $12$ doublements (branche `if`) $\implies k = 2^{12} = 4096$.
  - $a = -0.75 < 0$ : $11$ doublements (branche `else`) $\implies k = 100 \cdot 2^{11} = 204{,}800$.

<!--en:65b26457-->
- **Mise en garde :** autograd différentie la *trace exécutée* ; aux seuils de saut où change le nombre d'itérations de la boucle, il renvoie la pente de la branche empruntée.

<!--en:a215e57b-->
::: {.slide title="Vérification des acquis : mémoire, détachement et bogues d'accumulation" only="pytorch"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:63b829c1-->
Prédire le comportement et le gradient obtenus dans chaque scénario :

<!--en:fc1ad2fb-->
1. **Oubli de remise à zéro :** on évalue 3 micro-lots et l'on appelle `L.backward()` sur chacun sans appeler `w.grad.zero_()`. Que contient `w.grad` ?

<!--en:4d0ad23c-->
2. **Branches détachées :** soient `u = x * x` et `c = u.detach()` (ou `stop_gradient(u)`). Que vaut $\nabla_{\mathbf{x}} \sum_i z_i$ pour (a) `z = u * u`, (b) `z = u * c` et (c) `z = c * c` ?

<!--en:173df157-->
3. **Balayages directs face aux balayages inverses :** un simulateur physique associe $m = 10^6$ pressions de maillage à $n = 3$ paramètres de forme d'aile. Quel mode de différentiation automatique calcule le plus vite la jacobienne complète $10^6 \times 3$, et en combien de balayages ?

<!--en:557b98b6-->
**Réponses :**

<!--en:fac9efca-->
1. **La somme des gradients des 3 micro-lots** ($\sum_{b=1}^3 \nabla_{\mathbf{w}} L_b$). C'est voulu lors d'une accumulation de gradients sur micro-lots, mais c'est un bogue si un pas d'optimiseur a déjà été exécuté après les micro-lots 1 et 2.

<!--en:1c7a1c21-->
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$** ; (b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$** (la moitié de $4\mathbf{x}^3$, puisqu'un des facteurs est figé) ; (c) `z = c * c` n'a aucun chemin actif vers `x` $\implies$ **$0$** (ou aucun `grad_fn`).

<!--en:299ddd4c-->
3. **Le mode direct (JVP)** ne demande que **$n = 3$ balayages** (un par colonne), tandis que le mode inverse exige $m = 10^6$ balayages (un par ligne).

<!--en:3f5bca23-->
::: {.slide title="Vérification des acquis : mémoire, détachement et bogues d'accumulation" except="pytorch"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:63b829c1-2-->
Prédire le comportement et le gradient obtenus dans chaque scénario :

<!--en:8f5912e4-->
1. **Micro-lots :** on exécute la passe arrière sur 3 micro-lots successifs. Que contient le dernier gradient, et comment accumuler les trois ?

<!--en:4d0ad23c-2-->
2. **Branches détachées :** soient `u = x * x` et `c = u.detach()` (ou `stop_gradient(u)`). Que vaut $\nabla_{\mathbf{x}} \sum_i z_i$ pour (a) `z = u * u`, (b) `z = u * c` et (c) `z = c * c` ?

<!--en:173df157-2-->
3. **Balayages directs face aux balayages inverses :** un simulateur physique associe $m = 10^6$ pressions de maillage à $n = 3$ paramètres de forme d'aile. Quel mode de différentiation automatique calcule le plus vite la jacobienne complète $10^6 \times 3$, et en combien de balayages ?

<!--en:557b98b6-2-->
**Réponses :**

<!--en:b0a55fb5-->
1. **Uniquement le gradient du troisième micro-lot** $\nabla_{\mathbf{w}} L_3$ : rien ne s'ajoute aux résultats précédents, il faut donc sommer explicitement les trois gradients renvoyés.

<!--en:1c7a1c21-2-->
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$** ; (b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$** (la moitié de $4\mathbf{x}^3$, puisqu'un des facteurs est figé) ; (c) `z = c * c` n'a aucun chemin actif vers `x` $\implies$ **$0$** (ou aucun `grad_fn`).

<!--en:299ddd4c-2-->
3. **Le mode direct (JVP)** ne demande que **$n = 3$ balayages** (un par colonne), tandis que le mode inverse exige $m = 10^6$ balayages (un par ligne).

<!--en:50e899fb-->
::: {.slide title="Résumé : primitives autograd, effets mémoire et usages en apprentissage" only="pytorch"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:1d2b114b-->
| Opération / concept | API | Comportement du graphe et mémoire | Rôle principal en apprentissage profond |

<!--en:5116f977-->
| **Suivi / traçage** | `w.requires_grad_(True)` | Met en cache les activations avant en VRAM pour les VJP arrière | Entraînement standard des réseaux de neurones ($O(1)$ balayage inverse) |

<!--en:10f45677-->
| **Balayage inverse (VJP)** | `L.backward()` ou `u.backward(v)` | Libère les tampons d'activations après le calcul de $\mathbf{J}^\top \mathbf{v}$ | Rétropropagation d'une perte scalaire ($m = 1$) ou d'un vecteur amont $\mathbf{v}$ |

<!--en:78a1bfc1-->
| **Remise à zéro / cumul** | `w.grad.zero_()` (ajoute `+=` par défaut) | Détermine si un nouveau gradient s'ajoute au précédent ou le remplace | Accumulation sur micro-lots contre pas d'optimiseur frais |

<!--en:9e0f8049-->
| **Détacher un sous-graphe** | `u.detach()` | Vue constante sans copie ; coupe l'arête arrière | Réseaux cibles en RL, branche enseignante BYOL/SimSiam, pas de GAN |

<!--en:666da2dd-->
| **Inférence / sans gradient** | `with torch.no_grad():` | Évite le graphe et le cache d'activations ($3\text{--}10\times$ moins de VRAM) | Boucles de validation, inférence en production, mises à jour des poids |

<!--en:9c45af02-->
::: {.slide title="Résumé : primitives autograd, effets mémoire et usages en apprentissage" only="tensorflow"}

<!--en:c5a222f8-2-->
[Points clés]{.kicker}

<!--en:1d2b114b-2-->
| Opération / concept | API | Comportement du graphe et mémoire | Rôle principal en apprentissage profond |

<!--en:dd331d1c-->
| **Suivi / traçage** | `tf.Variable` + `tf.GradientTape()` | Met en cache les activations avant en VRAM pour les VJP arrière | Entraînement standard des réseaux de neurones ($O(1)$ balayage inverse) |

<!--en:99837903-->
| **Balayage inverse (VJP)** | `t.gradient(L, w)` ou `t.gradient(u, w, output_gradients=v)` | Libère les tampons d'activations après le calcul de $\mathbf{J}^\top \mathbf{v}$ | Rétropropagation d'une perte scalaire ($m = 1$) ou d'un vecteur amont $\mathbf{v}$ |

<!--en:ddaaeaf3-->
| **Remise à zéro / cumul** | Aucune : renvoie un nouveau tenseur à chaque appel | Détermine si un nouveau gradient s'ajoute au précédent ou le remplace | Accumulation sur micro-lots contre pas d'optimiseur frais |

<!--en:e2ffcd7f-->
| **Détacher un sous-graphe** | `tf.stop_gradient(u)` | Vue constante sans copie ; coupe l'arête arrière | Réseaux cibles en RL, branche enseignante BYOL/SimSiam, pas de GAN |

<!--en:523fca08-->
| **Inférence / sans gradient** | Hors de `GradientTape` | Évite le graphe et le cache d'activations ($3\text{--}10\times$ moins de VRAM) | Boucles de validation, inférence en production, mises à jour des poids |

<!--en:fc0d418a-->
::: {.slide title="Résumé : primitives autograd, effets mémoire et usages en apprentissage" only="jax"}

<!--en:c5a222f8-3-->
[Points clés]{.kicker}

<!--en:1d2b114b-3-->
| Opération / concept | API | Comportement du graphe et mémoire | Rôle principal en apprentissage profond |

<!--en:ee184a57-->
| **Suivi / traçage** | `jax.grad(f)` | Met en cache les activations avant en VRAM pour les VJP arrière | Entraînement standard des réseaux de neurones ($O(1)$ balayage inverse) |

<!--en:295715f7-->
| **Balayage inverse (VJP)** | `jax.grad(loss)(w)` ou `jax.vjp(f, w)` | Libère les tampons d'activations après le calcul de $\mathbf{J}^\top \mathbf{v}$ | Rétropropagation d'une perte scalaire ($m = 1$) ou d'un vecteur amont $\mathbf{v}$ |

<!--en:06df609b-->
| **Remise à zéro / cumul** | Aucune : renvoie un nouveau tableau à chaque appel | Détermine si un nouveau gradient s'ajoute au précédent ou le remplace | Accumulation sur micro-lots contre pas d'optimiseur frais |

<!--en:7ae527b9-->
| **Détacher un sous-graphe** | `jax.lax.stop_gradient(u)` | Vue constante sans copie ; coupe l'arête arrière | Réseaux cibles en RL, branche enseignante BYOL/SimSiam, pas de GAN |

<!--en:cfb2ff22-->
| **Inférence / sans gradient** | Hors de `jax.grad` | Évite le graphe et le cache d'activations ($3\text{--}10\times$ moins de VRAM) | Boucles de validation, inférence en production, mises à jour des poids |

<!--en:0768ef12-->
::: {.slide title="Résumé : primitives autograd, effets mémoire et usages en apprentissage" only="mxnet"}

<!--en:c5a222f8-4-->
[Points clés]{.kicker}

<!--en:1d2b114b-4-->
| Opération / concept | API | Comportement du graphe et mémoire | Rôle principal en apprentissage profond |

<!--en:4b2fa311-->
| **Suivi / traçage** | `w.attach_grad()` + `autograd.record()` | Met en cache les activations avant en VRAM pour les VJP arrière | Entraînement standard des réseaux de neurones ($O(1)$ balayage inverse) |

<!--en:10f45677-2-->
| **Balayage inverse (VJP)** | `L.backward()` ou `u.backward(v)` | Libère les tampons d'activations après le calcul de $\mathbf{J}^\top \mathbf{v}$ | Rétropropagation d'une perte scalaire ($m = 1$) ou d'un vecteur amont $\mathbf{v}$ |

<!--en:242c8227-->
| **Remise à zéro / cumul** | Aucune : écrase `w.grad` par défaut | Détermine si un nouveau gradient s'ajoute au précédent ou le remplace | Accumulation sur micro-lots contre pas d'optimiseur frais |

<!--en:9e0f8049-2-->
| **Détacher un sous-graphe** | `u.detach()` | Vue constante sans copie ; coupe l'arête arrière | Réseaux cibles en RL, branche enseignante BYOL/SimSiam, pas de GAN |

<!--en:0bff2f9c-->
| **Inférence / sans gradient** | Hors de `autograd.record()` | Évite le graphe et le cache d'activations ($3\text{--}10\times$ moins de VRAM) | Boucles de validation, inférence en production, mises à jour des poids |
