<!--en:bf55a7a0-->
# Implémentation de la régression linéaire à partir de zéro

<!--en:6c096796-->
Maintenant que nous disposons de la théorie de la régression linéaire (:numref:`sec_linear_regression`) et d'un jeu de données synthétique aux vrais paramètres connus (:numref:`sec_synthetic-regression-data`), nous sommes prêts à traduire l'ensemble en code. Dans cette section, nous construisons à partir de zéro chaque composant du pipeline d'entraînement – initialisation des paramètres, passe avant linéaire, perte quadratique, différentiation automatique, itérateur de mini-lots et boucle de mise à jour par SGD – en ne nous appuyant que sur l'arithmétique élémentaire des tenseurs et la différentiation automatique. Écrire chaque étape à la main met à nu les mécanismes habituellement masqués afin d'observer comment circulent les gradients et comment des hyperparamètres tels que le taux d'apprentissage gouvernent la convergence. Une fois chaque rouage bien compris, la :numref:`sec_oo-design` organisera ces composants en classes réutilisables (`Module`, `DataModule` et `Trainer`), puis la :numref:`sec_linear_concise` réexprimera ce même modèle en quelques lignes à l'aide des couches, fonctions de perte intégrées et optimiseurs des frameworks.

<!--en:1396cf9a-->
## Modèle, perte et gradient

<!--en:ddf0cb95-->
Commençons par engendrer $2{,}000$ exemples synthétiques ($1{,}000$ pour l'entraînement et $1{,}000$ pour la validation) de vrais paramètres $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ et de bruit $\sigma = 0.01$ :

<!--en:4eeafb8a-->
### Les paramètres

<!--en:0c91ca15-->
Notre modèle possède un vecteur de poids $\mathbf{w} \in \mathbb{R}^2$ et un biais scalaire $b \in \mathbb{R}$. Nous initialisons les poids par de petits tirages aléatoires suivant $\mathcal{N}(0, 0.01^2)$ et fixons le biais à $0$ (pour la régression linéaire, partir de zéros partout fonctionne tout aussi bien – voir l'exercice :exref:`ex_linear-regression-scratch-initialization` –, mais briser les symétries par des poids aléatoires deviendra indispensable dès que nous empilerons des couches cachées au :numref:`chap_perceptrons`).

<!--en:18f3ed98-->
Nous activons `requires_grad=True` sur les deux tenseurs afin que le moteur autograd de PyTorch enregistre chaque opération qui les fait intervenir.

<!--en:b9d0e3cc-->
Nous appelons `attach_grad()` sur les deux paramètres afin d'allouer des tampons de gradient et d'indiquer à MXNet de suivre les opérations à l'intérieur de `autograd.record()`.

<!--en:e4c67612-->
Nous encapsulons les deux tenseurs dans `tf.Variable`, que `GradientTape` dans TensorFlow surveille automatiquement.

<!--en:4e829160-->
Les tableaux JAX sont des valeurs immuables ; `jax.grad` dérive directement des fonctions pures par rapport à leurs arguments sans modifier d'indicateurs d'état sur les tableaux.

<!--en:9a7f0043-->
### La passe avant

<!--en:ac1c3252-->
Étant donné la matrice de design d'un mini-lot $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$, les paramètres $\mathbf{w} \in \mathbb{R}^{d \times 1}$ et le biais scalaire $b$, la prédiction linéaire $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ se réduit à un simple produit matrice-vecteur suivi d'une addition par broadcasting :

<!--en:762f27d1-->
### La perte

<!--en:348530b5-->
Nous implémentons ensuite l'erreur quadratique moyenne $L(\mathbf{w}, b) = \frac{1}{2|\mathcal{B}|}\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$. Nous redimensionnons `y` en un vecteur colonne `(-1, 1)` pour correspondre à `y_hat` : si l'un des tenseurs avait la forme `(n, 1)` et l'autre `(n,)`, leur soustraction produirait silencieusement par broadcasting une matrice `(n, n)` contenant toutes les différences deux à deux. Ce qui rend ce bogue particulièrement traître, c'est que l'entraînement ne plante pas. La moyenne sur l'ensemble des $n^2$ écarts quadratiques atteint son minimum lorsque chaque prédiction est égale à l'étiquette moyenne, de sorte que la SGD pousse $\mathbf{w}$ vers $\mathbf{0}$ et $b$ vers $\bar{y}$, faisant descendre régulièrement la perte jusqu'à la moitié de la variance des étiquettes, soit $\frac{1}{2}(2^2 + 3.4^2) \approx 7.8$ sur nos données. Une courbe de perte décroissante ne constitue donc qu'un indice bien fragile de l'exactitude du code. Plus loin dans cette section, nous confronterons la perte à la valeur théorique qu'elle doit atteindre et les paramètres aux vraies valeurs.

<!--en:699278a4-->
### Le gradient

<!--en:7ced92d2-->
Avant de laisser la différentiation automatique prendre le relais, vérifions sur un unique mini-lot de 32 exemples que la différentiation automatique produit les mêmes gradients que nos formules établies à la main à la :numref:`subsec_linear-regression-minibatch-sgd` :

<!--en:a0c1cb57-->
Extrayons les 32 premiers exemples d'entraînement `(Xb, yb)` et comparons les gradients analytiques à ceux fournis par la différentiation automatique :

<!--en:be03f928-->
Le plus grand écart terme à terme est nul (ou d'au plus $\sim 10^{-7}$, la précision d'arrondi en `float32`), confirmant qu'autograd calcule bien le gradient sur mini-lot attendu. Désormais, nous laissons le framework dériver automatiquement notre passe avant et notre fonction de perte.

<!--en:d5d9a066-->
## Entraînement à partir de zéro

<!--en:0a21023b-->
### La mise à jour

<!--en:03d148cf-->
À chaque pas, nous mettons à jour les paramètres dans le sens opposé à leur gradient, $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta\,(\nabla_{\mathbf{w}} L, \nabla_b L)$, en veillant à ne pas enregistrer la mise à jour des paramètres elle-même dans le graphe de calcul.

<!--en:5573628b-->
### Mini-lots

<!--en:6b6d15f0-->
Pour parcourir le jeu de données par mini-lots aléatoires de taille $|\mathcal{B}|$, notre générateur `minibatches` tire une nouvelle permutation aléatoire des indices $0, \ldots, n - 1$ au début de chaque époque et produit des tranches successives de taille `batch_size` (exercice :exref:`ex_linear-regression-scratch-why-reshuffle`) :

<!--en:d3378927-->
Avec $1{,}000$ exemples d'entraînement et `batch_size=32`, une époque produit $\lceil 1000 / 32 \rceil = 32$ mini-lots : $31$ lots complets de $32$ exemples plus un lot restant de $8$. Inspectons un passage sur ce générateur et voyons ce qui se produit si nous itérons par mégarde une seconde fois sur le *même* générateur.

<!--en:99101c97-->
Chaque couple produit `(Xb, yb)` présente les formes `(32, 2)` et `(32, 1)`. Le premier passage (une *époque*) fournit bien les $32$ mini-lots attendus, tandis que le second passage n'en fournit aucun. Un générateur Python est à usage unique et s'épuise silencieusement une fois consommé ; c'est pourquoi notre boucle d'entraînement appelle `minibatches(...)` à neuf au début de chaque époque.

<!--en:b53114de-->
### La boucle d'entraînement

<!--en:002ca26c-->
Nous assemblons à présent la boucle complète d'entraînement dans `train(lr, num_epochs, batch_size)`. À chaque époque, nous parcourons `minibatches(X, y, batch_size)`, calculons la perte sur le mini-lot, la dérivons par rapport à `w` et `b`, puis appliquons le pas de SGD :

<!--en:ce25bb1f-->
La boucle se termine en remettant chaque gradient à zéro, car PyTorch additionne tout nouveau gradient au gradient déjà stocké au lieu de le remplacer (:numref:`sec_autograd`).

<!--en:23eb57f1-->
Remarquez que le cœur de la boucle d'entraînement ne compte qu'une douzaine de lignes de code, et que ces quatre mêmes étapes (passe avant $\rightarrow$ perte $\rightarrow$ passe arrière $\rightarrow$ mise à jour des paramètres, illustrées dans la :numref:`fig_linreg_sgd_cycle`) entraînent tous les réseaux profonds du reste de cet ouvrage.

<!--en:eea94d0a-->
![Un pas de descente de gradient stochastique par mini-lots. La passe avant calcule les prédictions sur un mini-lot, la perte les réduit à un unique nombre, la passe arrière dérive ce nombre par rapport aux paramètres et la mise à jour déplace les paramètres dans le sens opposé au gradient. Le cycle recommence ensuite sur le mini-lot suivant.](../img/mdl-linreg-sgd-cycle.svg)

<!--en:c9217201-->
## Vérification de l'implémentation

<!--en:c974d439-->
### La perte espérée

<!--en:8504ecd2-->
Jusqu'où la perte doit-elle descendre lorsque l'entraînement réussit ? Même aux vrais paramètres $(\mathbf{w}^*, b^*)$, les résidus coïncident avec le bruit gaussien $\hat{y}^{(i)} - y^{(i)} = -\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$, de sorte que la perte espérée correspond au *plancher irréductible de bruit* :

<!--en:bac96f95-->
À l'initialisation ($\mathbf{w} \approx \mathbf{0}, b = 0$), en revanche, le résidu vaut $-y = -(\mathbf{x}^\top\mathbf{w}^* + b^* + \epsilon)$, qui a pour espérance $-b^* = -4.2$ et pour variance $\|\mathbf{w}^*\|_2^2 + \sigma^2 = 2^2 + (-3.4)^2 + 0.01^2 = 15.5601$. La perte initiale espérée vaut donc

<!--en:151e1dda-->
Au fil de l'entraînement, nous nous attendons par conséquent à voir la perte chuter de cinq ordres de grandeur, d'environ $16.6$ jusqu'au plancher de bruit $0.00005$.

<!--en:6b0922c6-->
Ce même calcul prédit également à quelle *vitesse* la perte doit décroître. Pour des paramètres quelconques, le résidu s'écrit $r = \mathbf{x}^\top(\mathbf{w} - \mathbf{w}^*) + (b - b^*) - \epsilon$. Comme les deux caractéristiques suivent indépendamment une loi normale centrée réduite et que le bruit est indépendant des deux, chaque terme croisé est d'espérance nulle, et

<!--en:7de38882-->
Le gradient de cette perte espérée par rapport à $(\mathbf{w}, b)$ est tout simplement l'*erreur sur les paramètres* $(\mathbf{w} - \mathbf{w}^*, b - b^*)$, de sorte qu'un pas de gradient de taille $\eta$ contracte l'erreur sur les paramètres d'un facteur $1 - \eta$ et l'*excès de perte* au-dessus du plancher d'un facteur $(1 - \eta)^2$. Les gradients sur mini-lots ne coïncidant avec le gradient espéré qu'en moyenne, on obtient ainsi une trajectoire approchée plutôt qu'une identité exacte. Pour $\eta = 0.03$, une époque de $32$ mises à jour par mini-lots doit réduire l'excès de perte d'un facteur voisin de $1 / (1 - 0.03)^{64} \approx 7$.

<!--en:cd477beb-->
### L'exécution de l'entraînement

<!--en:b042a525-->
Exécutons `train` pendant 10 époques avec un taux d'apprentissage $\eta = 0.03$ et une taille de mini-lot $|\mathcal{B}| = 32$, en traçant la perte de validation après chaque époque sur une échelle logarithmique :

<!--en:4c17ff8c-->
Effectivement, la perte de validation plonge en ligne droite, diminuant d'un facteur d'environ $7\times$ par époque avant de se stabiliser près du plancher prédit de $5 \times 10^{-5}$ vers l'époque 7 ou 8. Comparons époque par époque l'excès de perte mesuré à notre prédiction analytique sur les sept premières époques.

<!--en:079d514b-->
Les excès de perte mesuré et prédit se suivent étroitement au cours des premières époques avant de s'écarter progressivement, d'un modeste facteur d'au plus 3 ou 4 à l'époque 7. D'où vient ce léger décalage ? Notre prédiction idéalisée supposait que la matrice de covariance empirique $\mathbf{H} = \frac{1}{n}\sum_i \tilde{\mathbf{x}}^{(i)}(\tilde{\mathbf{x}}^{(i)})^\top$ (voir l'exercice :exref:`ex_linear-regression-scratch-stability`) était exactement égale à la matrice identité. Sur un échantillon fini de $1{,}000$ exemples, ses valeurs propres s'écartent de $1$ d'au plus environ $10\%$, et sur plusieurs époques ces petits écarts se cumulent, faisant dériver légèrement l'exécution empirique en avance ou en retard sur la prédiction idéalisée. Tant la vitesse de décroissance que le plancher de bruit concordent avec la théorie.

<!--en:4312a4f3-->
### Paramètres retrouvés

<!--en:f9d55cac-->
Comme notre jeu de données est synthétique, nous pouvons également comparer directement les paramètres appris $(\mathbf{w}, b)$ aux vraies valeurs $\mathbf{w}^* = (2, -3.4)^\top$ et $b^* = 4.2$ :

<!--en:6ec9bfe6-->
Les poids comme le biais sont retrouvés au millième près, rejoignant le plancher d'erreur statistique d'estimation $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ obtenu avec le solveur des moindres carrés à la :numref:`sec_synthetic-regression-data`.

<!--en:f319e23f-->
### Le taux d'apprentissage

<!--en:0236cbb5-->
Que se passe-t-il lorsque le taux d'apprentissage est mal choisi ? Exécutons exactement la même boucle de 10 époques pour quatre taux d'apprentissage couvrant trois ordres de grandeur, $\eta \in \{0.003, 0.03, 0.3, 3\}$, et affichons la perte finale de validation de chaque exécution (exercice :exref:`ex_linear-regression-scratch-stability`) :

<!--en:1ad5d5bb-->
Les résultats confirment en tout point la théorie. Pour $\eta = 0.003$, l'erreur ne se contracte que d'un facteur $0.997$ par pas, laissant la perte autour de $2$ à $3$ au bout de dix époques (tout près de $16.6 \times 0.997^{640} \approx 2.4$). Pour $\eta = 0.3$, le modèle plonge jusqu'au plancher de bruit dès la toute première époque. Enfin, pour $\eta = 3$, chaque mise à jour double approximativement l'erreur en changeant de signe, provoquant rapidement un dépassement de capacité vers `nan`. Gardez à l'esprit que le plafond de stabilité égal à $2$ est une propriété de l'*échelle de nos données*, et non une constante universelle de la SGD : il découle du fait que nos caractéristiques sont de variance unité. Multiplier une caractéristique par $s > 1$ multiplie par $s^2$ la courbure de la perte le long du poids correspondant et abaisse le taux d'apprentissage maximal stable aux environs de $2 / s^2$, raison pratique majeure pour laquelle nous standardisons les caractéristiques d'entrée avant l'entraînement (:numref:`sec_pandas`).

<!--en:d1b55dc8-->
Ensuite, la :numref:`sec_oo-design` regroupera la machinerie d'entraînement que nous venons de construire dans des classes orientées objet réutilisables (`Module`, `DataModule` et `Trainer`), puis la :numref:`sec_linear_concise` montrera comment remplacer nos tenseurs, notre fonction de perte et notre règle de mise à jour écrits à la main par les composants prêts à l'emploi des frameworks.

<!--en:30ac03ff-->
## Résumé

<!--en:b48c5d36-->
Une boucle complète d'entraînement ne requiert que quatre primitives : une passe avant paramétrée $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, une perte scalaire $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$, la différentiation automatique en mode inverse et une mise à jour de descente de gradient stochastique par mini-lots exécutée hors de l'enregistrement des gradients. Comme une courbe de perte décroissante ne suffit pas à prouver l'absence de bogue (une incohérence silencieuse de forme peut malgré tout faire baisser la perte vers la moitié de la variance des étiquettes), nous vérifions quantitativement notre implémentation sur des données synthétiques : la perte de validation décroît exponentiellement au rythme prédit $(1 - \eta)^{64}$ par époque jusqu'au plancher de bruit $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$, et les paramètres appris rejoignent $(\mathbf{w}^*, b^*)$ à $O(\sigma/\sqrt{n})$ près. Selon le taux d'apprentissage choisi, de petits pas progressent lentement, des pas modérés atteignent rapidement le plancher de bruit et des pas dépassant $2/\mu_{\max}$ franchissent la cuvette quadratique et divergent.

<!--en:2294243a-->
## Exercices

<!--en:b8f90efc-->
1. [code] **Initialisation aux extrêmes.** `init_params` tire les poids avec un écart-type `sigma=0.01`. Prédisez si l'entraînement atteint le plancher de bruit lorsque les poids sont initialisés exactement à zéro, puis lorsque `sigma=1000`. Utilisez l':eqref:`eq_linreg-scratch-expected-loss` pour estimer combien d'époques supplémentaires nécessite le second cas au taux d'apprentissage 0,03 avant de vérifiez votre estimation.
   :exlabel:`ex_linear-regression-scratch-initialization`

<!--en:96f68e6e-->
2. [code] **Dérivées secondes.** Calculez à la main la hessienne $3 \times 3$ de la perte sur un mini-lot par rapport à $\boldsymbol{\theta} = (\mathbf{w}, b)$, et précisez de quelles grandeurs elle dépend. Calculez-la ensuite par différentiation automatique au moyen de `torch.func.hessian` (:numref:`sec_autograd`) sur un mini-lot fixé des données synthétiques, une fois à l'initialisation et une fois après l'entraînement. Comparez ces deux résultats à votre formule ainsi qu'à la courbure de l':eqref:`eq_linreg-scratch-expected-loss`.

<!--en:dc815248-->
2. [code] **Dérivées secondes.** Calculez à la main la hessienne $3 \times 3$ de la perte sur un mini-lot par rapport à $\boldsymbol{\theta} = (\mathbf{w}, b)$, et précisez de quelles grandeurs elle dépend. Calculez-la ensuite par différentiation automatique au moyen de `jax.hessian` (ou `jax.jacrev(jax.grad(...))`, :numref:`sec_autograd`) sur un mini-lot fixé des données synthétiques, une fois à l'initialisation et une fois après l'entraînement. Comparez ces deux résultats à votre formule ainsi qu'à la courbure de l':eqref:`eq_linreg-scratch-expected-loss`.

<!--en:aeb9463d-->
2. [code] **Dérivées secondes.** Calculez à la main la hessienne $3 \times 3$ de la perte sur un mini-lot par rapport à $\boldsymbol{\theta} = (\mathbf{w}, b)$, et précisez de quelles grandeurs elle dépend. Calculez-la ensuite par différentiation automatique en enregistrant le gradient à l'intérieur d'un `tf.GradientTape` englobant puis en appelant `jacobian` (:numref:`sec_autograd`) sur un mini-lot fixé des données synthétiques, une fois à l'initialisation et une fois après l'entraînement. Comparez ces deux résultats à votre formule ainsi qu'à la courbure de l':eqref:`eq_linreg-scratch-expected-loss`.

<!--en:fefd91d7-->
2. [code] **Dérivées secondes.** Calculez à la main la hessienne $3 \times 3$ de la perte sur un mini-lot par rapport à $\boldsymbol{\theta} = (\mathbf{w}, b)$, et précisez de quelles grandeurs elle dépend. Comme `autograd` dans MXNet prend en charge la différentiation d'ordre un en mode inverse (:numref:`sec_autograd`), assemblez les trois colonnes de la hessienne par différences centrées du gradient autograd $(\nabla L(\boldsymbol{\theta} + h\mathbf{e}_j) - \nabla L(\boldsymbol{\theta} - h\mathbf{e}_j)) / (2h)$ sur un mini-lot fixé des données synthétiques, une fois à l'initialisation et une fois après l'entraînement. Comparez ces deux résultats à votre formule ainsi qu'à la courbure de l':eqref:`eq_linreg-scratch-expected-loss`.

<!--en:14ab5122-->
1. [code] **Stabilité et taille des mini-lots.** ● La perte espérée prédit que les pas suivant son gradient divergent dès que $\eta > 2$. Soit $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ une entrée complétée par un $1$ pour le biais.
    1. Pour la descente de gradient sur lot complet, montrez que chaque pas multiplie l'écart entre les paramètres et la solution des moindres carrés par la matrice $\mathbf{I} - \eta \mathbf{H}$, où $\mathbf{H}$ désigne la moyenne de $\tilde{\mathbf{x}}\tilde{\mathbf{x}}^\top$ sur le jeu d'entraînement. Calculez les valeurs propres de $\mathbf{H}$ et prédisez le plus grand taux d'apprentissage stable.
    1. Entraînez le modèle avec des mini-lots de 1,000, 32 et 1 exemple, en accordant à chaque exécution le même nombre de mises à jour, disons 320. Pour chaque taille de mini-lot, déterminez sur une grille de votre choix le plus grand taux d'apprentissage pour lequel la perte finale d'entraînement reste inférieure à $10^{-3}$.
    1. Montrez qu'un pas effectué sur un seul exemple multiplie la composante de l'erreur sur les paramètres selon $\tilde{\mathbf{x}}$ par $1 - \eta \|\tilde{\mathbf{x}}\|^2$, et utilisez $\mathbb{E}\|\tilde{\mathbf{x}}\|^2 = 3$ pour expliquer la limite observée pour les mini-lots d'un seul exemple.
   :exlabel:`ex_linear-regression-scratch-stability`

<!--en:74705400-->
1. **Pourquoi remélanger.** `minibatches` tire un nouvel ordre aléatoire à chaque époque. Expliquez quelle propriété du gradient sur mini-lot cela préserve. Construisez ensuite un ordre fixe du jeu d'entraînement, par exemple en triant selon l'étiquette, pour lequel la SGD par mini-lots sans remélange se comporte différemment, et décrivez la trajectoire de $(\mathbf{w}, b)$ au sein d'une époque ainsi que d'une époque à l'autre.
   :exlabel:`ex_linear-regression-scratch-why-reshuffle`

<!--en:7ff3e9e9-->
1. [code] **Pertes robustes.** ● Remplacez `squared_loss` par l'erreur absolue moyenne `d2l.reduce_mean(d2l.abs(y_hat - d2l.reshape(y, (-1, 1))))`.
    1. Entraînez le modèle sur les données synthétiques et comparez les paramètres retrouvés ainsi que la courbe de perte à ceux obtenus avec la perte quadratique.
    1. Fixez une étiquette d'entraînement à $y^{(5)} = 10{,}000$, corruption employée à la :numref:`subsec_linear-regression-loss-function`, et entraînez le modèle avec chacune des deux pertes. Enregistrez $b$ après chaque mise à jour sur mini-lot, tracez son évolution en fonction de l'itération pour les deux exécutions, et expliquez l'allure de la courbe sous perte quadratique, notamment ce qui détermine sa valeur finale.
    1. Sur les données corrompues, remplacez la perte par la moyenne sur le mini-lot de la perte de Huber

        $$l_\delta(y, y') = \begin{cases}\frac{1}{2}(y-y')^2 & \textrm{ if } |y-y'| \leq \delta \\ \delta \left(|y-y'| - \frac{\delta}{2}\right) & \textrm{ otherwise,}\end{cases}$$

        dont la partie quadratique coïncide avec la perte quadratique de cette section. Entraînez le modèle pour $\delta \in \{1, 10, 10^2, 10^3, 10^4\}$, puis tracez la distance $|\hat{b} - b^*|$ entre le biais appris et le biais générateur $b^* = 4.2$ en fonction de $\delta$ en axes logarithmiques. Expliquez la forme de la courbe à partir de la dérivée de $l_\delta$ par rapport à $y'$, et reliez ce résultat aux courbes de pénalité de la :numref:`fig_linreg-loss-menu`.
   :exlabel:`ex_linear-regression-scratch-robust-losses`

<!--en:b47a84f9-->
[Discussions](https://d2l.discourse.group/t/42)

<!--en:a5e79d23-->
[Discussions](https://d2l.discourse.group/t/43)

<!--en:e66727b4-->
[Discussions](https://d2l.discourse.group/t/201)

<!--en:fa843179-->
[Discussions](https://d2l.discourse.group/t/17976)

<!--en:87b5f1cc-->
Implémentation de la régression linéaire à partir de zéro<br>
**paramètres tensoriels · garde-fous de broadcasting · vérification d'autograd · boucle SGD par mini-lots · plancher de convergence**

<!--en:147014b3-->
::: {.slide title="Pourquoi une courbe de perte décroissante ne prouve jamais l'exactitude du code"}

<!--en:49269ae8-->
[Le piège du débogage système]{.kicker}

<!--en:a3e84709-->
- **Bogue silencieux de broadcasting :** soustraire un tenseur d'étiquettes 1D `y` de forme `(32,)` à `y_hat` de forme `(32, 1)` produit par broadcasting une matrice `(32, 32)` contenant les $1{,}024$ différences deux à deux.

<!--en:f92390c6-->
- **Courbe de perte trompeuse :** minimiser la moyenne $32 \times 32$ attire les prédictions vers $\bar{y}$, faisant descendre régulièrement la perte tandis que $\mathbf{w} \to \mathbf{0}$ au lieu de $\mathbf{w}^* = (2, -3.4)^\top$.

<!--en:53c48109-->
- **Double vérification :** toujours contrôler à la fois le plancher de perte de validation ($\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$) et le recouvrement des paramètres ($\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$).

<!--en:8eb89377-->
::: {.slide title="Initialiser les paramètres avec suivi du gradient"}

<!--en:019b723c-->
[Mise en place à partir de zéro]{.kicker}

<!--en:5ace2010-->
- **Suivi du gradient :** les paramètres sont créés de manière à permettre au framework de dériver la perte par rapport à eux.

<!--en:d824ed01-->
::: {.slide title="Passe avant et redimensionnement défensif dans la perte quadratique"}

<!--en:ec3910ed-->
[Primitives de modèle et de perte]{.kicker}

<!--en:9af2bf17-->
- **Alignement défensif des formes :** `squared_loss` appelle `d2l.reshape(y, (-1, 1))` avant la soustraction, garantissant un vecteur de résidus terme à terme de forme `(32, 1)`.

<!--en:05ff6b5e-->
::: {.slide title="Vérifier autograd face au gradient analytique"}

<!--en:f07244df-->
[Vérification du gradient]{.kicker}

<!--en:7754519d-->
- **Concordance exacte :** comparer `autograd` en mode inverse à $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top\mathbf{r}$ et $\partial_b L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{1}^\top\mathbf{r}$ confirme l'accord à l'epsilon machine `float32` près ($\sim 10^{-7}$).

<!--en:4ab5cc17-->
::: {.slide title="Pourquoi remélanger à chaque époque est essentiel pour la SGD"}

<!--en:695c58aa-->
[Invariant d'échantillonnage stochastique]{.kicker}

<!--en:35b439d3-->
- **L'absence de biais exige un tirage aléatoire :** un mini-lot échantillonné uniformément vérifie $\mathbb{E}[\nabla L_{\mathcal{B}}] = \nabla L$, avec une moyenne par lot $\bar{y}_{\mathcal{B}} \approx 4.2 \pm 0.7$ qui fait progresser régulièrement $b$ vers $b^* = 4.2$.

<!--en:4a84ee4c-->
- **Pathologie des données triées :** si les exemples sont triés par étiquette, le lot 1 regroupe les 32 étiquettes les plus négatives ($\bar{y}_{\mathcal{B}} \approx -4.6$), tirant $b$ vers le bas *à l'écart* de $4.2$ et faisant osciller fortement les paramètres à chaque époque.

<!--en:a158ab12-->
::: {.slide title="Le générateur de mini-lots et son épuisement après un passage"}

<!--en:85923e2b-->
[Écueil d'itération sur les données]{.kicker}

<!--en:5f2da984-->
- **Épuisement d'un générateur à usage unique :** un objet générateur Python s'épuise après un premier passage et produit $0$ lot lors d'une seconde boucle `for` ; appeler `minibatches(...)` à neuf à chaque époque.

<!--en:ef71ecd5-->
::: {.slide title="La mise à jour en quatre étapes et la boucle d'entraînement en douze lignes"}

<!--en:d811697c-->
[Boucle complète à partir de zéro]{.kicker}

<!--en:e2ea1656-->
- **Protection d'autograd :** la mise à jour des paramètres s'exécute hors de l'enregistrement des gradients, et chaque pas n'utilise que le gradient du mini-lot courant.

<!--en:55e6850d-->
::: {.slide title="Prédire la vitesse de convergence avant d'exécuter le code"}

<!--en:2139f508-->
[Théorie quantitative de la courbe de perte]{.kicker}

<!--en:6764b800-->
- **Excès de perte initial :** en partant près de $(\mathbf{0}, 0)$, la perte initiale vaut $\frac{1}{2}(2^2 + (-3.4)^2 + 4.2^2) \approx 16.6$, soit plus de $5$ ordres de grandeur au-dessus du plancher $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$.

<!--en:ea4970a5-->
- **Contraction par époque ($32$ pas à $\eta = 0.03$) :** chaque pas multiplie l'erreur sur les paramètres par $(1 - \eta) = 0.97$ et l'excès de perte par $0.97^2$, de sorte qu'une époque contracte l'excès de perte d'un facteur $0.97^{64} \approx 1/7$ (**$7\times$ par époque**).

<!--en:a7de162c-->
::: {.slide title="Exécution de l'entraînement : décroissance exponentielle jusqu'au plancher de bruit"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:b6bfb9ed-->
Exécuter `train(lr=0.03)` sur 10 époques confirme à la fois la pente exponentielle de $7\times$ par époque et le palier au plancher théorique de bruit :

<!--en:8e013550-->
Sur un graphique en échelle logarithmique, la convergence exponentielle $(1 - \eta)^{64k}$ apparaît comme une droite descendante sur les 7 premières époques jusqu'à ce que l'excès de perte passe sous le plancher irréductible de bruit $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:2846cf2d-->
::: {.slide title="Vérifier le recouvrement des paramètres vers (2, −3.4) et 4.2"}

<!--en:086ee197-->
[Contrôle d'exactitude des paramètres]{.kicker}

<!--en:84b2d4bf-->
- **Erreur statistique et erreur numérique :** les poids appris coïncident avec $(\mathbf{w}^*, b^*)$ à $\sim \sigma / \sqrt{n} \approx 3.2 \times 10^{-4}$ près.

<!--en:b6701c45-->
- **Pourquoi la perte seule est aveugle à un écart de $10^{-3}$ :** une dérive de $5 \times 10^{-4}$ sur un paramètre n'augmente la perte de validation que de $\sim 4 \times 10^{-7}$ ($<1\%$ du plancher de bruit $5 \times 10^{-5}$).

<!--en:828fab7c-->
::: {.slide title="Stabilité du taux d'apprentissage : lenteur ou divergence"}

<!--en:3881afee-->
[Limites de taille de pas]{.kicker}

<!--en:b2122e15-->
- **Bord de stabilité ($0 < \eta < 2/\mu_{\max}$) :** $\eta = 0.003$ progresse très lentement (perte $\approx 2$–$3$) ; $\eta \in \{0.03, 0.3\}$ atteint le plancher $5 \times 10^{-5}$ ; $\eta = 3 > 2$ multiplie l'erreur par $1 - 3 = -2$ à chaque pas et diverge vers `nan` par dépassement de capacité.

<!--en:bcbe2478-->
::: {.slide title="Vérification des acquis : gradients, échelle de la perte et stabilité" only="pytorch"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:29e819e3-->
Vérifier sa compréhension du fonctionnement de la boucle d'entraînement sur ces trois scénarios :

<!--en:5e4cecdf-->
1. **Oubli de `zero_grad()` :** en omettant `param.grad.zero_()` dans la boucle d'entraînement, quel vecteur le pas $t$ soustrait-il à `param`, et comment se comportent les itérés dans une cuvette quadratique ?

<!--en:eed58c33-->
2. **Perte sommée ou perte moyenne :** supposons qu'une fonction de perte calcule la *somme* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ sur un mini-lot de taille $|\mathcal{B}| = 32$ sans diviser par $2|\mathcal{B}|$. Quel taux d'apprentissage $\eta$ reproduit le pas à partir de zéro pour $\eta_{\textrm{scratch}} = 0.03$ ?

<!--en:ce98df1a-->
3. **Stabilité après remise à l'échelle :** en multipliant la caractéristique $x_1$ par $10$ (de sorte que sa variance passe à $100$ au lieu de $1$), qu'advient-il du taux d'apprentissage maximal stable $\eta_{\max}$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:9f78f5fc-->
1. Sans remise à zéro, le pas $t$ soustrait $\eta \sum_{s=1}^t \mathbf{g}_s$ (la somme cumulée de tous les gradients passés), agissant comme un momentum non amorti qui dépasse le minimum et oscille sans converger.

<!--en:7e0d5430-->
2. La perte sommée est $2|\mathcal{B}| = 64$ fois plus grande que la perte à partir de zéro, son gradient vaut donc $64\mathbf{g}$ ; il faut diviser le taux d'apprentissage par $64$, soit $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$.

<!--en:0e672b88-->
3. Multiplier $x_1$ par $10$ multiplie la plus grande valeur propre de la hessienne $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ par $10^2 = 100$, réduisant le plafond de stabilité $\eta_{\max} = 2 / \mu_{\max}$ d'un facteur $100\times$ (de $\approx 2$ à $\approx 0.02$).

<!--en:c669f7b8-->
::: {.slide title="Vérification des acquis : gradients, échelle de la perte et stabilité" except="pytorch"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:96ed735b-->
Vérifier sa compréhension du fonctionnement de la boucle d'entraînement sur ces deux scénarios :

<!--en:7dea0389-->
1. **Perte sommée ou perte moyenne :** supposons qu'une fonction de perte calcule la *somme* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ sur un mini-lot de taille $|\mathcal{B}| = 32$ sans diviser par $2|\mathcal{B}|$. Quel taux d'apprentissage $\eta$ reproduit le pas à partir de zéro pour $\eta_{\textrm{scratch}} = 0.03$ ?

<!--en:db60e24c-->
2. **Stabilité après remise à l'échelle :** en multipliant la caractéristique $x_1$ par $10$ (de sorte que sa variance passe à $100$ au lieu de $1$), qu'advient-il du taux d'apprentissage maximal stable $\eta_{\max}$ ?

<!--en:557b98b6-2-->
**Réponses :**

<!--en:d54fb870-->
1. La perte sommée est $2|\mathcal{B}| = 64$ fois plus grande que la perte à partir de zéro, son gradient vaut donc $64\mathbf{g}$ ; il faut diviser le taux d'apprentissage par $64$, soit $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$.

<!--en:0154e750-->
2. Multiplier $x_1$ par $10$ multiplie la plus grande valeur propre de la hessienne $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ par $10^2 = 100$, réduisant le plafond de stabilité $\eta_{\max} = 2 / \mu_{\max}$ d'un facteur $100\times$ (de $\approx 2$ à $\approx 0.02$).

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:737a3372-->
| Étape d'entraînement | Opération mathématique | Garde-fou système / implémentation | Contrôle quantitatif ($\sigma = 0.01, n = 1000$) |

<!--en:215f3976-->
| **1. Passe avant et perte** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, $L_{\mathcal{B}} = \frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | Redimensionner `y` en `(-1, 1)` contre le broadcasting `(B,) - (B, 1) -> (B, B)` | Perte initiale $\mathbb{E}[L(\mathbf{0}, 0)] \approx 16.6$ |

<!--en:eda190b3-->
| **2. Passe arrière** | $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top(\hat{\mathbf{y}} - \mathbf{y})$ | Vérifier `autograd` face à la formule manuelle sur 1 lot | Écart max. $\lesssim 10^{-7}$ (précision `float32`) |

<!--en:617925ae-->
| **3. Mise à jour SGD** | $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$ | Exécuter la mise à jour hors bande autograd avec le seul gradient courant | Stable pour $0 < \eta < 2/\mu_{\max}$ ; $\eta=0.03$ divise la perte par $7\times$/époque |

<!--en:72b424e3-->
| **4. Remélange par époque** | Permutation uniforme de $\{0, \ldots, n-1\}$ | Recréer le générateur à chaque époque pour éviter son épuisement après l'époque 1 | La perte plafonne à $\sigma^2/2 = 5 \times 10^{-5}$ ; $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$ |

<!--en:c7efc539-->
**À suivre (conception orientée objet et implémentation concise) :** cette boucle nue sera d'abord structurée en classes réutilisables `Module`, `DataModule` et `Trainer` (`LinearRegressionScratch`), avant d'être remplacée par les couches, pertes EQM et optimiseurs de haut niveau du framework (`LinearRegression`).
