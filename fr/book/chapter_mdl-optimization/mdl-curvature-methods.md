<!--en:15e3bac5-->
# Méthodes de courbure : Newton, quasi-Newton et régions de confiance

<!--en:01b52458-->
La descente de gradient ne mesure jamais la courbure de la fonction qu'elle minimise ; elle ne fait que la subir. La direction la plus raide plafonne le pas, la direction la plus plate rampe alors, et le nombre d'itérations croît avec le nombre de conditionnement $\kappa$, ou avec $\sqrt\kappa$ une fois le momentum ajouté (:numref:`subsec_mdl-momentum-acceleration`). Sur notre exemple fil conducteur $\tfrac12(x_1^2 + 1000\,x_2^2)$, cela représentait $6{,}908$ pas de descente de gradient, ou $315$ avec momentum. Pourtant, n'importe qui résout ce problème d'un coup d'œil : divisez chaque coordonnée du gradient par sa courbure ($1$ ou $1000$) et un seul pas atterrit directement sur le minimum. Que peut accomplir un optimiseur lorsqu'il exploite la courbure au lieu de simplement y survivre ?

<!--en:151ea6bb-->
La réponse classique est la méthode de Newton, antérieure d'un siècle et demi à la descente de gradient. À chaque itéré, elle ajuste une approximation quadratique de l'objectif et saute directement au minimiseur de cette forme quadratique. Dans cette section, nous étudions la vitesse de convergence de ce pas, son coût de calcul, ses cas de mise en échec et la part d'information de courbure que l'on peut reconstituer à partir des seuls gradients lorsque les dérivées secondes ne sont pas accessibles. Au voisinage d'un minimum, la méthode de Newton est d'une rapidité remarquable ; pour un réseau de neurones, toutefois, former la hessienne est beaucoup trop coûteux, et sur des fonctions non convexes la méthode est attirée par les points selles tout aussi volontiers que par les minimums. Nous nous tournons ensuite vers deux remèdes : les méthodes quasi-Newton, qui reconstruisent la courbure à partir des différences successives de gradients, et les méthodes à région de confiance, qui confinent chaque pas à un voisinage où le modèle quadratique s'accorde effectivement avec la fonction.

<!--en:f655f1b2-->
Pour entraîner des réseaux profonds, ces méthodes classiques sont bien moins employées que les optimiseurs du premier ordre, et il vaut la peine d'en exposer franchement les raisons. Une hessienne complète est trop volumineuse pour être formée, et le bruit de mini-lot dégrade les estimations de courbure fondées sur des différences de gradients. Malgré cela, les idées sous-jacentes réapparaissent partout en apprentissage profond : la mise à l'échelle par coordonnée d'Adam joue le rôle d'un substitut diagonal à l'inverse de la hessienne de Newton (:numref:`sec_mdl-adaptive-stochastic-methods`), et l'amortissement ajouté aux matrices de courbure remplit le même office stabilisateur qu'une région de confiance. Le résultat central à garder en mémoire est la convergence quadratique de la méthode de Newton de l':eqref:`eq_mdl-opt-newton-error` ; la sous-section consacrée aux méthodes quasi-Newton peut être omise en première lecture. De la :numref:`sec_mdl-gradient-based-optimization`, nous reprenons deux ingrédients : la condition d'Armijo pour la recherche linéaire par rebroussement et la fonction test $\tfrac12 x^2 + \cos y$, dont le point selle immobilisait la descente de gradient.

<!--en:5e0e312d-->
## La méthode de Newton

<!--en:d80462f5-->
La descente de gradient construit une approximation affine de $f$ au point courant. Comme une fonction affine n'admet pas de minimum, l'algorithme ne peut pas choisir lui-même la longueur de son pas et dépend d'un taux d'apprentissage externe. Une approximation quadratique, en revanche, possède un unique minimum dès qu'elle est tournée vers le haut, nous offrant un pas dont la longueur est fixée automatiquement par la géométrie locale.

<!--en:7cce7f9c-->
### Le pas de Newton

<!--en:90912a05-->
La méthode de Newton laisse la courbure locale fixer à la fois la direction et la longueur du pas (:numref:`subsec_gd-newton`). En notant $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$, nous approchons $f$ au voisinage de $\mathbf{x}_k$ par son développement de Taylor à l'ordre deux suivant le déplacement $\mathbf{p}$ :

<!--en:d7c7cc92-->
Lorsque la hessienne $\nabla^2 f(\mathbf{x}_k)$ est définie positive, le modèle $m_k$ est une cuvette strictement convexe dotée d'un unique minimiseur, obtenu en posant $\nabla m_k(\mathbf{p}) = \mathbf{g}_k + \nabla^2 f(\mathbf{x}_k)\,\mathbf{p} = \mathbf{0}$. Résoudre en $\mathbf{p}$ et s'y déplacer donne la **méthode de Newton** :

<!--en:fe5c3358-->
![Un pas de Newton sur $f(x) = \tfrac14 x^4 + \tfrac12 x^2$ à partir de $x_k = 1$. Le modèle $m_k$ (en tirets) partage la valeur, la pente et la courbure de $f$ en $x_k$, et le pas $p$ déplace l'itéré au minimiseur du modèle, $x_{k+1} = \tfrac12$. Le minimiseur de $f$ est $x^\star = 0$.](../img/mdl-opt-newton-model.svg)

<!--en:6ac405c8-->
La :numref:`fig_mdl-opt-newton-model` illustre un tel pas en dimension un. Remarquons qu'aucun taux d'apprentissage n'apparaît dans l':eqref:`eq_mdl-opt-newton-step` : l'inverse de la hessienne remet chaque direction à l'échelle de sa propre courbure. Plus généralement, la direction de Newton appartient à la famille des pas préconditionnés $\mathbf{d} = -\mathbf{P}^{-1}\nabla f$ associés à une matrice définie positive $\mathbf{P}$ (ici $\mathbf{P} = \nabla^2 f$). Toute direction de ce type est une direction de descente, puisque $\nabla f^\top \mathbf{d} = -\nabla f^\top \mathbf{P}^{-1}\nabla f < 0$. En fait, la direction de Newton n'est autre que la direction de plus forte descente lorsque la longueur des pas est mesurée dans la norme induite par la hessienne plutôt que dans la norme euclidienne (exercice :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`).

<!--en:d5358fc2-->
Sur une forme quadratique définie positive $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, le modèle de Taylor est exact, de sorte qu'un unique pas de Newton atterrit immédiatement sur le minimiseur : $\mathbf{x}_1 = \mathbf{x}_0 - \mathbf{A}^{-1}\mathbf{A}\mathbf{x}_0 = \mathbf{0}$, quel que soit le nombre de conditionnement $\kappa$. La raison va plus loin qu'une simple simplification matricielle. La méthode de Newton est **invariante par transformation affine**, ce qui signifie que sa trajectoire ne dépend pas du choix de coordonnées. Pour tout changement de variables linéaire inversible $\mathbf{x} = \mathbf{T}\mathbf{y}$, appliquer la méthode de Newton à $f(\mathbf{T}\mathbf{y})$ produit exactement les images réciproques des itérés de Newton pour $f$. La descente de gradient, à l'inverse, change de trajectoire sous toute matrice non orthogonale $\mathbf{T}$, tandis qu'un multiple scalaire d'une matrice orthogonale ne fait que rééchelonner son pas effectif (exercice :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any`). Comme il existe toujours une transformation linéaire ramenant n'importe quelle forme quadratique définie positive à une sphère parfaite, le nombre de conditionnement ne peut exercer aucune influence sur la méthode de Newton. Aux yeux de la méthode de Newton, une longue vallée encaissée n'est qu'une cuvette sphérique dessinée sur une feuille étirée.

<!--en:ba1c9b52-->
### Convergence quadratique

<!--en:33bcb181-->
Pour un objectif non quadratique général, le modèle de Taylor n'est qu'une approximation locale, si bien qu'un seul pas ne suffit plus. Il en subsiste toutefois une vitesse remarquable. Dès que l'itéré pénètre dans un voisinage d'un minimiseur, la méthode de Newton converge beaucoup plus vite que géométriquement, et la démonstration ne requiert guère plus que le théorème fondamental de l'analyse. Notons $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ l'erreur à l'itération $k$.

<!--en:6e300e8f-->
**Proposition (convergence quadratique).** *Supposons que $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ et que, sur une boule centrée en $\mathbf{x}^\star$, la hessienne vérifie $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ et $\|\nabla^2 f(\mathbf{x}) - \nabla^2 f(\mathbf{y})\| \le L_2\|\mathbf{x} - \mathbf{y}\|$. Si $\mathbf{x}_k$ appartient à cette boule, alors*

<!--en:191178d2-->
**Démonstration.** Abrégeons $\nabla^2 f_k = \nabla^2 f(\mathbf{x}_k)$. Comme $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, retrancher $\mathbf{x}^\star$ à la mise à jour de Newton donne $\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\big[\nabla^2 f_k\,\mathbf{e}_k - (\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star))\big]$. Appliquer le théorème fondamental de l'analyse le long du segment joignant $\mathbf{x}^\star$ à $\mathbf{x}_k$ exprime la différence des gradients sous la forme $\int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$, de sorte que le terme entre crochets s'écrit $\int_0^1 \big[\nabla^2 f_k - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$. Comme $\mathbf{x}_k$ et $\mathbf{x}^\star + t\mathbf{e}_k$ sont distants de $(1 - t)\mathbf{e}_k$, la condition de Lipschitz sur la hessienne majore la norme de cette intégrale par $\int_0^1 L_2(1 - t)\|\mathbf{e}_k\|^2\,dt = \tfrac{L_2}{2}\|\mathbf{e}_k\|^2$. Combiner cette estimation avec $\|(\nabla^2 f_k)^{-1}\| \le 1/\mu$ achève la démonstration. $\blacksquare$

<!--en:058a3289-->
Pour lire la portée concrète de l':eqref:`eq_mdl-opt-newton-error`, multiplions ses deux membres par $L_2/(2\mu)$ : $\tfrac{L_2}{2\mu}\|\mathbf{e}_{k+1}\| \le \big(\tfrac{L_2}{2\mu}\|\mathbf{e}_k\|\big)^2$. L'erreur normalisée est élevée au carré à chaque pas. Si elle part strictement au-dessous de $1$, elle décroît monotonement et tous les itérés suivants demeurent dans la boule. Une fois passée sous $0.1$, elle plonge à $10^{-2}$, $10^{-4}$, $10^{-8}$, doublant approximativement le nombre de chiffres exacts à chaque itération. Comparons cela à la descente de gradient sur notre exemple fil conducteur, à qui il faut environ $1{,}150$ pas pour gagner un seul chiffre. La contrepartie est inscrite directement dans les hypothèses : cette vitesse quadratique est strictement locale et ne garantit rien tant que l'itéré n'est pas déjà proche de $\mathbf{x}^\star$.

<!--en:00daebf2-->
Loin de $\mathbf{x}^\star$, le pas de Newton pur peut dépasser la cible même lorsque la hessienne est définie positive. Le garde-fou classique est l'**amortissement** : mettre à jour selon $\mathbf{x}_k + \alpha_k\mathbf{p}_k$ suivant la direction de Newton $\mathbf{p}_k = -(\nabla^2 f(\mathbf{x}_k))^{-1}\mathbf{g}_k$, en choisissant $\alpha_k \le 1$ par rebroussement jusqu'à satisfaire la condition d'Armijo $f(\mathbf{x}_k + \alpha\mathbf{p}_k) \le f(\mathbf{x}_k) + c\,\alpha\,\mathbf{g}_k^\top\mathbf{p}_k$ (forme pour une direction générale de la règle d'Armijo introduite dans la :numref:`sec_mdl-gradient-based-optimization`). Au voisinage d'un minimiseur où la hessienne est définie positive, le pas complet $\alpha = 1$ franchit automatiquement ce test dès que $c < \tfrac12$, si bien que l'amortissement n'entraîne aucun surcoût une fois enclenchée la convergence quadratique.

<!--en:7040e56b-->
Pour tester ces prédictions en code, nous utilisons une régression logistique régularisée en norme $\ell_2$ sur $n = 200$ exemples synthétiques en dimension $d = 5$,

<!--en:bfbfcef0-->
avec des étiquettes binaires $y_i = \pm 1$ tirées d'un modèle logistique (nous notons $\nu$ le coefficient de décroissance des poids afin de réserver $\lambda$ aux valeurs propres). La cellule de préparation ci-dessous calcule également un optimum de référence $\mathbf{w}^\star$ au moyen de $4{,}000$ pas de gradient de taille $\eta = 0.5$, valeur largement inférieure à $2/L$ puisque $L = \lambda_{\max}(\mathbf{X}^\top\mathbf{X})/(4n) + \nu$ vaut ici environ $0.4$ (exercice :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`).

<!--en:8280cebb-->
Nous pouvons désormais vérifier directement les deux prédictions. Sur notre forme quadratique fil conducteur $\mathrm{diag}(1, 1000)$, un seul pas de Newton doit remplacer les $\log 10^6/\log(1001/999) \approx 6{,}908$ pas nécessaires à la descente de gradient réglée à son pas fixe optimal (:numref:`subsec_mdl-momentum-acceleration`). Sur la perte logistique non quadratique, l'exposant de la norme du gradient doit approximativement doubler à chaque itération dès l'entrée en régime local.

<!--en:37274c65-->
Les deux prédictions se vérifient. Sur la forme quadratique, un unique pas de Newton annule l'erreur, alors que la descente de gradient à pas fixe optimal ne contracte que de $0.998$ par pas et exige $6{,}908$ itérations. Sur la perte logistique, la norme du gradient part de quelques dixièmes et tombe sous $10^{-8}$ dès la cinquième itération, son exposant doublant approximativement une fois devenue petite. Au bout de six itérations à peine, l'itéré de Newton coïncide avec l'optimum de référence à environ $10^{-15}$ près, atteignant la précision même de la référence. Six résolutions de systèmes linéaires ont accompli ce qui demandait $4{,}000$ pas de gradient.

<!--en:1313a13d-->
### Le coût d'un pas

<!--en:28ecbc48-->
Malheureusement, comparer uniquement les nombres d'itérations flatte exagérément la méthode de Newton. La hessienne compte $d^2$ éléments, et résoudre le système linéaire de l':eqref:`eq_mdl-opt-newton-step` demande en général $O(d^3)$ opérations par pas. Pour $d = 5$, ce coût est dérisoire, mais pour un réseau de neurones ne comptant ne serait-ce qu'un modeste total de $10^8$ paramètres, la hessienne possède $10^{16}$ éléments, ce qui disqualifie la méthode de Newton exacte avant même le premier pas (:numref:`subsec_gd-newton`). Les solutions pratiques consistent soit à approcher la hessienne à partir des gradients, comme dans les méthodes quasi-Newton ci-dessous, soit à employer des préconditionneurs diagonaux ou structurés peu coûteux (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:fc55be48-->
### Points selles

<!--en:af739f3f-->
Le coût de calcul n'est ni le seul défaut de la méthode de Newton, ni le plus instructif. Comme le pas de Newton résout $\nabla m_k = \mathbf{0}$, il saute au point stationnaire du modèle quadratique, que ce point soit un minimum, un maximum ou un point selle. Revenons à la fonction $f(x, y) = \tfrac12 x^2 + \cos y$ de la :numref:`sec_mdl-gradient-based-optimization`, qui présente un point selle à l'origine et un minimum égal à $-1$ en $(0, \pi)$, et partons de $(0.5, 0.3)$. En ce point, le gradient vaut $(0.5, -\sin 0.3) = (0.5, -0.296)$, et la hessienne $\mathrm{diag}(1, -\cos 0.3) = \mathrm{diag}(1, -0.955)$ est indéfinie : la surface est tournée vers le haut suivant $x$ et vers le bas suivant $y$. Dans quel sens un pas de Newton déplace-t-il $y$ à partir de ce point, comparé à un simple pas de gradient de taille $\eta = 1$ ?

<!--en:22e08fab-->
Le premier pas de Newton envoie $x$ sur $0$ et $y$ sur $0.3 - \tan 0.3 = -0.0093$ ; le deuxième envoie $y$ sur $2.7 \times 10^{-7}$. Nous observons ici la convergence locale fulgurante de Newton (ici même cubique, puisque $y - \tan y \approx -y^3/3$), qui précipite l'itéré droit sur le point selle $(0, 0)$ où $f = 1$. La descente de gradient déplace $y$ en sens opposé, en passant par $0.60$, $1.16$, $2.07$, $2.95$, $3.140$ et $3.1416$, pour atteindre le minimum $(0, \pi)$ où $f = -1$. Le modèle le plus riche a conduit au pire point. Comme la courbure suivant $y$ est négative, le point stationnaire du modèle quadratique est un point selle, et la méthode de Newton est aveugle à la différence entre un point selle et un minimum. Une région de confiance (:numref:`subsec_mdl-trust-region`) corrige ce défaut.

<!--en:600a83e4-->
## Méthodes quasi-Newton

<!--en:ac09dcdb-->
La méthode de Newton requiert des dérivées secondes explicites. Pouvons-nous plutôt inférer la courbure à partir des gradients que nous calculons déjà ? Lorsque le gradient varie fortement le long d'un pas, l'objectif présente nécessairement une forte courbure dans cette direction. Un optimiseur qui enregistre ces variations peut reconstruire progressivement un modèle de la hessienne sans jamais évaluer la moindre dérivée seconde.

<!--en:32d76912-->
### La méthode de la sécante

<!--en:e901e2b9-->
En dimension un, l'idée est immédiate : la pente de la corde reliant les deux derniers gradients estime $f''$,

<!--en:cd360d48-->
C'est la **méthode de la sécante**, qui n'est autre que le pas de Newton où $f''(x_k)$ est remplacée par une différence finie des gradients. Considérons $f(x) = e^x - 2x$, de minimiseur $\log 2 \approx 0.6931$, en partant de $x_0 = 0$ et $x_1 = 1$. La première pente sécante vaut $h_1 = (e - 2) - (1 - 2) = e - 1 \approx 1.718$, ce qui donne $x_2 = 1 - (e - 2)/1.718 \approx 0.582$. À partir de là, les erreurs décroissent selon $1.1 \times 10^{-1}$, $1.6 \times 10^{-2}$, $9.3 \times 10^{-4}$, $7.7 \times 10^{-6}$ et $3.6 \times 10^{-9}$. Chaque erreur vaut environ la moitié du produit des deux précédentes (le facteur un demi provient de $f'''/(2f'')$ au minimiseur), de sorte que le nombre de chiffres exacts est multiplié à chaque pas par un facteur tendant vers $1.6$. C'est légèrement plus lent que le facteur $2$ de Newton, mais chaque itération ne demande qu'une seule évaluation du gradient et aucune dérivée seconde. Sur une forme quadratique unidimensionnelle $\tfrac{\lambda}{2}x^2$, la pente de la sécante est exactement égale à $\lambda$, et le pas issu de $x_1$ atterrit directement sur le minimiseur.

<!--en:41130dd9-->
En dimension $d$, la condition de la sécante analogue est une unique équation portant sur des vecteurs, loin de suffire à déterminer une matrice $d \times d$ : un pas ne révèle la courbure que dans une seule direction. Il nous faut une règle rigoureuse pour compléter les directions restantes.

<!--en:84a54ba0-->
### BFGS

<!--en:84c00ad4-->
Une méthode **quasi-Newton** maintient une approximation $\mathbf{M}_k$ de l'inverse de la hessienne et la met à jour après chaque pas à l'aide de la variation observée du gradient. Après le passage de $\mathbf{x}_k$ à $\mathbf{x}_{k+1}$, nous enregistrons le couple sécant

<!--en:f143abb1-->
Sur une forme quadratique $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, la différence des gradients vérifie $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$, si bien que la véritable inverse de la hessienne envoie $\mathbf{y}_k$ sur $\mathbf{s}_k$. Nous imposons à la nouvelle approximation $\mathbf{M}_{k+1}$ de satisfaire cette même **équation de la sécante** :

<!--en:5d315373-->
Parmi toutes les matrices symétriques vérifiant l':eqref:`eq_mdl-opt-secant`, **BFGS** (du nom de Broyden, Fletcher, Goldfarb et Shanno) choisit la plus proche de l'estimation précédente $\mathbf{M}_k$ pour une norme de Frobenius convenablement pondérée :

<!--en:93da3cbe-->
Même sans établir l':eqref:`eq_mdl-opt-bfgs`, nous pouvons y lire directement son fonctionnement (en omettant l'indice $k$ du couple pour alléger). Le facteur de droite $\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top$ envoie $\mathbf{y}$ sur zéro, puisque $\gamma\,\mathbf{s}^\top\mathbf{y} = 1$, tout en laissant invariant tout vecteur orthogonal à $\mathbf{s}$. Le premier terme efface donc ce que $\mathbf{M}_k$ prédisait auparavant le long de $\mathbf{y}$, et le second terme inscrit la nouvelle observation : $\mathbf{M}_{k+1}\mathbf{y} = \gamma\,\mathbf{s}\,(\mathbf{s}^\top\mathbf{y}) = \mathbf{s}$, satisfaisant ainsi l'équation de la sécante.

<!--en:b0eff1b1-->
Tout aussi crucial, cette mise à jour préserve le caractère défini positif, garantissant que la direction de recherche suivante $-\mathbf{M}_{k+1}\nabla f(\mathbf{x}_{k+1})$ demeure une direction de descente. Pour tout vecteur non nul $\mathbf{z}$, posons $\mathbf{w} = (\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top)\mathbf{z}$, de sorte que $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + \gamma(\mathbf{s}^\top\mathbf{z})^2$. Lorsque $\mathbf{M}_k \succ 0$ et $\gamma > 0$, ces deux termes sont positifs et ne peuvent s'annuler simultanément : $\mathbf{w} = \mathbf{0}$ impose $\mathbf{z} = \gamma(\mathbf{s}^\top\mathbf{z})\,\mathbf{y}$, ce qui exige $\mathbf{s}^\top\mathbf{z} \neq 0$. La condition $\gamma > 0$ est la **condition de courbure** $\mathbf{y}_k^\top\mathbf{s}_k > 0$, signifiant que la pente directionnelle s'est accrue le long du pas. Elle est automatiquement vérifiée sur tout objectif strictement convexe ; sur un objectif général, la recherche linéaire l'impose par un second contrôle appelé condition de Wolfe :cite:`Nocedal.Wright.2006`.

<!--en:96d48c84-->
À quelle vitesse les couples sécants reconstruisent-ils la véritable courbure ? Exécutons BFGS à partir de $(1, 1)$ sur la forme quadratique bidimensionnelle $\mathrm{diag}(1, 10)$, en partant de $\mathbf{M}_0 = \mathbf{I}$ et en utilisant la recherche linéaire exacte $\alpha = -\mathbf{g}^\top\mathbf{p}/(\mathbf{p}^\top\mathbf{A}\mathbf{p})$, puis examinons $\mathbf{x}$ et $\mathbf{M}$ après chaque pas.

<!--en:cd58327d-->
Au bout d'un seul pas, $\mathbf{M}_1 \approx \mathrm{diag}(1.009, 0.100)$ est déjà proche de $\mathbf{A}^{-1}$ suivant la direction raide qu'elle vient de sonder. Après le deuxième pas, $\mathbf{M}_2 = \mathbf{A}^{-1}$ aux erreurs d'arrondi en virgule flottante près et $\mathbf{x}_2 = \mathbf{0}$. Ce comportement bidimensionnel se généralise parfaitement : sur toute forme quadratique définie positive en dimension $d$ avec recherches linéaires exactes, chaque équation de la sécante demeure vérifiée après les mises à jour ultérieures, et les pas sont mutuellement $\mathbf{A}$-conjugués ($\mathbf{s}_i^\top\mathbf{A}\mathbf{s}_j = 0$ pour $i \neq j$). Au bout de $d$ pas, $\mathbf{M}_d\mathbf{A} = \mathbf{I}$ et BFGS atteint le minimiseur exact (exercice :exref:`ex_mdl-gradient-based-optimization-bfgs-quadratic`).

<!--en:ffc8f0b3-->
Cette terminaison en un nombre fini d'étapes est toutefois propre aux formes quadratiques munies de recherches linéaires exactes et ne doit pas être prise pour une garantie générale. Sur des objectifs non quadratiques, les recherches linéaires sont inexactes, la véritable hessienne varie d'un pas à l'autre, et les gradients stochastiques corrompent $\mathbf{y}_k$ : la différence entre deux gradients de mini-lots est souvent dominée par le bruit d'échantillonnage plutôt que par la courbure. De plus, BFGS complet stocke une matrice dense $d \times d$. **L-BFGS** évite ce coût mémoire en ne conservant que les $m$ couples sécants les plus récents et en appliquant l'approximation de l'inverse de la hessienne qui en résulte (un multiple de l'identité augmenté d'une correction de rang au plus $2m$) en temps et mémoire $O(md)$ :cite:`Liu.Nocedal.1989`. Il donne d'excellents résultats sur des problèmes déterministes de taille moyenne, mais demeure délicat d'emploi lorsque le bruit renouvelé des mini-lots rend peu fiables les différences de gradients.

<!--en:7422edf9-->
## Régions de confiance

<!--en:68dacd73-->
La méthode de Newton s'est fourvoyée en $(0.5, 0.3)$ parce qu'elle a accordé foi à son modèle quadratique local sur l'espace tout entier. Or ce modèle, construit à partir des dérivées en un seul point, ne reflète fidèlement $f$ qu'à proximité immédiate. Une méthode à région de confiance prend cette limite au pied de la lettre : elle conserve l'intégralité de l'information de courbure, y compris les directions de courbure négative, et restreint en contrepartie le pas à une région dans laquelle le modèle demeure digne de confiance.

<!--en:241c8585-->
### Le sous-problème

<!--en:1764bdfd-->
En $(0.5, 0.3)$, le modèle quadratique de $\tfrac12 x^2 + \cos y$ présente une courbure de $-0.955$ suivant $y$. Comme il plonge vers le bas sans borne, chercher son minimum sans contrainte n'a aucun sens. Une **méthode à région de confiance** minimise au contraire le modèle quadratique à l'intérieur d'une boule de rayon $\Delta_k$, qui traduit la portée jusqu'à laquelle nous jugeons l'approximation valable :

<!--en:304c8522-->
Ici, $\mathbf{B}_k$ désigne soit la hessienne exacte, soit une approximation symétrique de celle-ci. Restreindre $\mathbf{p}$ à une boule fermée garantit l'existence d'un minimiseur même lorsque $\mathbf{B}_k$ possède des valeurs propres négatives, puisque toute fonction continue atteint un minimum sur un ensemble compact. Mieux encore, les solutions exactes de ce problème sous contrainte admettent une caractérisation limpide.

<!--en:30837a6e-->
**Proposition (solution du sous-problème).** *Un pas $\mathbf{p}$ vérifiant $\|\mathbf{p}\| \le \Delta$ est solution de l':eqref:`eq_mdl-opt-trust-region` si et seulement s'il existe un scalaire $\tau \ge 0$ tel que*

<!--en:ec7fd0da-->
Ce résultat est le théorème 4.1 établi par :citet:`Nocedal.Wright.2006` ; l'exercice :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` démontre le caractère suffisant de ces conditions. Géométriquement, la région de confiance ajoute un décalage uniforme $\tau$ à chaque valeur propre de $\mathbf{B}$, juste suffisant pour rendre convexe la forme quadratique décalée. Deux cas se présentent. Lorsque $\mathbf{B}$ est définie positive et que le pas de Newton sans contrainte appartient déjà à la boule, nous avons $\tau = 0$ et effectuons simplement le pas de Newton. Sinon, la solution se trouve sur la frontière $\|\mathbf{p}\| = \Delta$, et $\tau$ est l'unique racine de l'équation scalaire $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ sur $\tau > -\lambda_{\min}(\mathbf{B})$, intervalle sur lequel le membre de gauche décroît strictement avec $\tau$.

<!--en:004edda7-->
Cette équation scalaire n'est dépourvue de racine que dans le *cas difficile* dégénéré où $\mathbf{g}$ est orthogonal aux vecteurs propres associés à la plus petite valeur propre de $\mathbf{B}$ (étudié à la question d de l'exercice :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle`). Comme nous le verrons dans la :numref:`sec_mdl-constrained-optimization-duality`, le décalage $\tau$ n'est autre que le multiplicateur de Lagrange associé à la contrainte $\tfrac12\|\mathbf{p}\|^2 \le \tfrac12\Delta^2$.

<!--en:4b290ee5-->
D'une itération à la suivante, le rayon $\Delta_k$ s'adapte selon la fidélité avec laquelle le modèle a prédit la baisse réelle de $f$. Après avoir résolu l':eqref:`eq_mdl-opt-trust-region`, nous formons le rapport entre la décroissance réelle et la décroissance prédite :

<!--en:eada3770-->
Un rapport proche de $1$ indique que le modèle quadratique épousait fidèlement l'objectif. Dans l'implémentation ci-dessous, nous acceptons le pas dès que $r_k > 0.1$. Indépendamment, nous réduisons le rayon selon $\Delta \leftarrow \Delta/4$ chaque fois que $r_k < \tfrac14$, et nous le doublons lorsque $r_k > \tfrac34$ et que le pas a atteint le bord $\|\mathbf{p}_k\| = \Delta_k$.

<!--en:0cb55930-->
### Le pas à région de confiance près d'un point selle

<!--en:e8888092-->
Calculons à la main un pas à région de confiance en $(0.5, 0.3)$ avec $\Delta = 0.5$. En ce point, $\mathbf{g} = (0.5, -0.296)$ et $\mathbf{B} = \mathrm{diag}(1, -0.955)$. Rendre $\mathbf{B} + \tau\mathbf{I}$ semi-définie positive exige $\tau \ge 0.955$, de sorte que $\tau = 0$ est exclu et que le pas doit se situer sur la frontière de la boule. Le système d'optimalité donne $(1 + \tau)p_1 = -0.5$ et $(\tau - 0.955)p_2 = 0.296$ sous la contrainte $p_1^2 + p_2^2 = 0.25$, dont la solution est $\tau \approx 1.60$ et $\mathbf{p} \approx (-0.19, 0.46)$. Se déplacer en $(0.31, 0.76)$ abaisse $f$ de $1.080$ à $0.771$. Comme le modèle prédisait une baisse de $0.316$ et que la baisse réelle vaut $0.309$, le rapport atteint $r = 0.98$ : le pas est donc accepté et le rayon est doublé. Point décisif, le pas à région de confiance *s'éloigne* du point selle suivant la direction de courbure négative le long de laquelle le modèle décroît, alors que le pas de Newton sans contrainte $(-0.5, -0.31)$ marchait droit vers lui.

<!--en:c3ed8ad5-->
Pour suivre où conduit la résolution de ce sous-problème sur plusieurs itérations, nous implémentons d'abord `tr_step(g, B, Delta)`, qui renvoie le pas de Newton sans contrainte lorsque $\mathbf{B} \succ \mathbf{0}$ et $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$, et procède sinon par dichotomie sur $\tau$ jusqu'à obtenir $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ :

<!--en:d307f7bd-->
En partant de $\mathbf{x} = (0.5, 0.3)$ avec $\Delta = 0.5$, nous exécutons maintenant six itérations à région de confiance sur $f_s$, en affichant à chaque pas l'itéré, la valeur de l'objectif, la norme du pas $\|\mathbf{p}\|$, le décalage $\tau$, le rapport d'accord $r$ et le rayon $\Delta$ :

<!--en:11ee997e-->
La première ligne retrouve exactement notre calcul à la main. Le rayon double de $0.5$ à $1$ puis à $2$, tandis que le troisième pas (de rapport $0.41$) est accepté sans modifier le rayon. Dès le troisième itéré, $(0.18, 1.75)$, l'algorithme est entré dans le bassin où la hessienne est définie positive. À partir de l'itération suivante, le pas de Newton sans contrainte tient tout entier dans la boule de confiance avec $\tau = 0$, si bien que la méthode se mue sans heurt en méthode de Newton pure et converge quadratiquement vers le minimum $(0, \pi)$ où $f = -1$. Six itérations suffisent ; la :numref:`fig_mdl-opt-trust-region-saddle` met en regard les deux trajectoires.

<!--en:e65c793e-->
![Méthode de Newton et méthode à région de confiance à partir de $(0.5,0.3)$ sur $\tfrac12 x^2 + \cos y$, où la hessienne vaut $\mathrm{diag}(1,-0.96)$. (a) Le modèle quadratique local forme une surface en selle : le pas de Newton se rend en son point stationnaire, tandis que minimiser le modèle sur la boule de rayon $\Delta = 0.5$ suit la direction de courbure négative pour s'éloigner du point selle. (b) La méthode de Newton converge quadratiquement vers le point selle $(0,0)$ où $f = 1$, alors que la méthode à région de confiance (représentée avec son rayon initial) atteint le minimum $(0,\pi)$ où $f = -1$ en six pas à mesure que son rayon s'élargit en passant par $0.5, 1, 2$.](../img/mdl-opt-trust-region-saddle.svg)

<!--en:03fa4ae5-->
Résoudre exactement le sous-problème à région de confiance exige de factoriser $\mathbf{B}_k + \tau\mathbf{I}$ pour chaque valeur d'essai de $\tau$. Les implémentations à grande échelle le résolvent plutôt de manière approchée au moyen de produits hessienne–vecteur, dont chacun coûte environ autant qu'une unique évaluation du gradient (:numref:`sec_mdl-matrix-calculus-autodiff`). Même avec cette accélération, ni BFGS ni les méthodes à région de confiance ne supplantent la descente de gradient stochastique sur les grands objectifs bruités de l'apprentissage profond.

<!--en:9d50f73c-->
Le point selle de $\tfrac12 x^2 + \cos y$ a désormais piégé deux optimiseurs : la descente de gradient s'y est immobilisée en partant de la droite $y = 0$, et la méthode de Newton s'y est précipitée depuis un point initial générique. Une région de confiance parvient à s'en échapper, mais seulement en confrontant chaque modèle local à l'objectif véritable. Il existe pourtant une vaste classe de fonctions pour lesquelles aucune de ces précautions n'est nécessaire : des fonctions dépourvues de points selles et de bassins parasites, où tout point stationnaire est un minimum global. Caractériser ces fonctions est l'objet de la :numref:`sec_mdl-convexity`.

<!--en:30ac03ff-->
## Résumé

<!--en:0300390b-->
La méthode de Newton minimise un modèle quadratique local de $f$ à chaque itéré. Elle résout toute forme quadratique définie positive en un seul pas quel que soit le nombre de conditionnement et, au voisinage d'un minimiseur où la hessienne est définie positive et lipschitzienne, elle élève l'erreur au carré à chaque itération. Cette rapidité se heurte à deux obstacles : chaque pas exige $O(d^2)$ en mémoire et $O(d^3)$ opérations, bien au-delà de ce que peut s'offrir un réseau de neurones, et le pas sans contrainte est attiré par les points selles tout aussi fortement que par les minimums. BFGS se passe de dérivées secondes explicites en reconstruisant l'inverse de la hessienne à partir des différences passées d'itérés et de gradients, la retrouvant intégralement en $d$ pas sur une forme quadratique en dimension $d$. Les méthodes à région de confiance rendent sûr l'emploi de n'importe quel modèle quadratique en confinant chaque pas à une boule, en comparant les baisses prédite et réelle de $f$, puis en élargissant ou en réduisant la boule en conséquence.

<!--en:2294243a-->
## Exercices

<!--en:0cf47e1b-->
1. **Reparamétrisation et préconditionnement.** Soient $\mathbf{T}$ une matrice inversible et $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$, de sorte que $\mathbf{x} = \mathbf{T}\mathbf{y}$ constitue un changement de coordonnées.
    1. Exprimez $\nabla h$ et $\nabla^2 h$ à l'aide des dérivées de $f$. Montrez que les itérés de Newton de l':eqref:`eq_mdl-opt-newton-step` appliqués à $h$, initialisés en $\mathbf{y}_0 = \mathbf{T}^{-1}\mathbf{x}_0$, vérifient $\mathbf{y}_k = \mathbf{T}^{-1}\mathbf{x}_k$, où les $\mathbf{x}_k$ sont les itérés de Newton pour $f$.
    1. Exécutez la descente de gradient de pas $\eta$ sur $h$ et ramenez chaque itéré dans l'espace initial par $\mathbf{x}_k = \mathbf{T}\mathbf{y}_k$. Montrez que les itérés ainsi transformés suivent $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{P}^{-1} \nabla f(\mathbf{x}_k)$ pour une matrice définie positive $\mathbf{P}$, et déterminez $\mathbf{P}$. D'après l'exercice :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b, cette direction est celle de plus forte descente pour la norme $\|\cdot\|_{\mathbf{P}}$. Que vaut $\|\mathbf{x}\|_{\mathbf{P}}$ dans les coordonnées $\mathbf{y}$ ?
    1. Pour $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$ avec $\mathbf{A} = \mathrm{diag}(1, 1000)$, la forme quadratique de nombre de conditionnement $\kappa = 1000$ de la sous-section consacrée à Newton, trouvez une matrice diagonale $\mathbf{T}$ pour laquelle la descente de gradient sur $h$ de pas $\eta = 1$ atteint le minimiseur en un seul pas. Qu'exige la construction d'une telle matrice $\mathbf{T}$ pour une matrice définie positive $\mathbf{A}$ générale ?
   :exlabel:`ex_mdl-gradient-based-optimization-newton-show-that-any`

<!--en:69a8e86d-->
1. [code] **BFGS sur une forme quadratique.** ● Soit $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} - \mathbf{b}^\top\mathbf{x}$ avec $\mathbf{A}$ définie positive, et exécutez BFGS selon l':eqref:`eq_mdl-opt-bfgs` avec des recherches linéaires exactes à partir de $\mathbf{M}_0 = \mathbf{I}$.
    1. Montrez qu'une recherche linéaire exacte suivant $\mathbf{p}_k$ donne $\nabla f(\mathbf{x}_{k+1})^\top\mathbf{p}_k = 0$, et que $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$.
    1. Démontrez la propriété héréditaire : si $\mathbf{M}_k\mathbf{y}_j = \mathbf{s}_j$ pour tout $j < k$ et si les pas $\mathbf{s}_0, \ldots, \mathbf{s}_{k-1}$, $\mathbf{s}_k$ sont $\mathbf{A}$-conjugués, alors $\mathbf{M}_{k+1}\mathbf{y}_j = \mathbf{s}_j$ pour tout $j \le k$. (Indication : $\mathbf{s}_j^\top\mathbf{y}_k = \mathbf{s}_j^\top\mathbf{A}\mathbf{s}_k = 0$ pour $j < k$.) Déduisez-en qu'après $d$ pas linéairement indépendants, $\mathbf{M}_d\mathbf{A} = \mathbf{I}$.
    1. Exécutez la boucle BFGS du texte en dimension $d = 6$, sur une forme quadratique ayant subi une rotation aléatoire et dont les valeurs propres s'échelonnent de $1$ à $1000$. Affichez $\max_{j \le k}\|\mathbf{M}_{k+1}\mathbf{y}_j - \mathbf{s}_j\|$ après chaque pas, et vérifiez que cette quantité demeure au niveau des erreurs d'arrondi et que $\mathbf{M}_6 = \mathbf{A}^{-1}$. À quelle distance du minimiseur se trouve la descente de gradient réglée à son meilleur pas fixe après le calcul des six mêmes gradients ?
    1. La mise à jour symétrique de rang un $\mathbf{M}_{k+1} = \mathbf{M}_k + \frac{(\mathbf{s} - \mathbf{M}_k\mathbf{y})(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top}{(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top\mathbf{y}}$ vérifie elle aussi l'équation de la sécante. Montrez sur un exemple $2 \times 2$ qu'elle ne reste pas nécessairement définie positive même lorsque $\mathbf{y}^\top\mathbf{s} > 0$, et précisez laquelle des deux vérifications du texte tombe en défaut pour elle.
   :exlabel:`ex_mdl-gradient-based-optimization-bfgs-quadratic`

<!--en:d83e27a0-->
1. [code] **Région de confiance en un point selle.** ● Considérez le modèle $m(\mathbf{p}) = \mathbf{g}^\top\mathbf{p} + \tfrac12\mathbf{p}^\top\mathbf{B}\mathbf{p}$ avec $\mathbf{B} = \mathrm{diag}(1, -1)$ et $\mathbf{g} = (\tfrac12, -\tfrac{3}{10})$.
    1. Montrez que $m$ n'est pas minorée sur $\mathbb{R}^2$ et que le point de Newton $-\mathbf{B}^{-1}\mathbf{g} = (-\tfrac12, -\tfrac{3}{10})$ est un point selle de $m$, et non un minimum.
    1. Démontrez que les conditions de la proposition sur le sous-problème sont suffisantes : si $(\mathbf{B} + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}$ avec $\tau \ge 0$, $\mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}$ et $\tau(\Delta - \|\mathbf{p}\|) = 0$, alors tout vecteur vérifiant $\|\mathbf{q}\| \le \Delta$ satisfait $m(\mathbf{q}) \ge m(\mathbf{p}) + \tfrac{\tau}{2}(\|\mathbf{p}\|^2 - \|\mathbf{q}\|^2) \ge m(\mathbf{p})$. (Indication : développez $m(\mathbf{q}) - m(\mathbf{p})$ autour de $\mathbf{p}$ et utilisez $\mathbf{g} = -(\mathbf{B} + \tau\mathbf{I})\mathbf{p}$.)
    1. Pour $\Delta = \tfrac12$, déterminez $\tau \ge 1$ par dichotomie sur $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ (la solution est $\tau \approx 1.65$, $\mathbf{p} \approx (-0.19, 0.46)$), et vérifiez que ce pas augmente la coordonnée de courbure négative alors que le pas de Newton la diminue.
    1. Remplacez $\mathbf{g}$ par $(\tfrac12, 0)$. Montrez que $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \tfrac12/(1 + \tau) \le \tfrac14$ pour tout $\tau > 1$, de sorte que l'équation au bord n'admet aucune solution vérifiant $\tau > 1$. Déterminez directement les minimiseurs sur la boule (ils vérifient $\tau = 1$ et $p_2 = \pm\sqrt{\Delta^2 - p_1^2}$), et expliquez en une phrase ce que fait la boule en présence d'une direction de courbure négative invisible pour le gradient.
   :exlabel:`ex_mdl-gradient-based-optimization-trust-region-saddle`

<!--en:72a34797-->
[Discussions](https://d2l.discourse.group/t/36879)

<!--en:171a968a-->
Méthodes de courbure : Newton, quasi-Newton et régions de confiance<br>**pas de Newton · invariance affine · convergence quadratique · BFGS · sous-problème à région de confiance**

<!--en:3cdc8bb0-->
::: {.slide title="Subir la courbure ou modéliser la courbure"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:2d402d5c-->
Sur $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ en partant de $(1, 1)$, modéliser la courbure transforme le nombre d'itérations :

<!--en:46a3c113-->
- **Descente de gradient ($6{,}908$ pas) :** utilise un unique plafond scalaire $L = 1000$, de sorte que l'axe raide bride $\eta < 2/L$ tandis que l'axe plat rampe.

<!--en:0db2f273-->
- **Momentum de boule lourde ($315$ pas) :** exploite $\mu = 1, L = 1000$ pour ramener la décroissance des modes à $\sqrt{\kappa}$.

<!--en:ead6e19d-->
- **Méthode de Newton ($1$ pas) :** utilise la hessienne complète $\nabla^2 f = \mathrm{diag}(1, 1000)$ pour remettre chaque coordonnée à l'échelle de sa courbure exacte.

<!--en:b06b5fe4-->
::: {.slide title="Modèle de Taylor du second ordre et pas de Newton"}

<!--en:e5b15e13-->
[Méthode de Newton]{.kicker}

<!--en:073b4e08-->
La **méthode de Newton** minimise l'approximation quadratique locale de Taylor $m_k(\mathbf{p})$ autour de $\mathbf{x}_k$ :

<!--en:8e8c69f3-->
- **Minimum unique de la cuvette :** lorsque $\nabla^2 f(\mathbf{x}_k) \succ \mathbf{0}$, annuler $\nabla m_k(\mathbf{p}) = \mathbf{0}$ donne $\mathbf{x}_{k+1} = \mathbf{x}_k - (\nabla^2 f(\mathbf{x}_k))^{-1}\nabla f(\mathbf{x}_k)$.

<!--en:166bbdf5-->
- **Pas unitaire naturel :** l'inverse de la hessienne fixe automatiquement tant la direction que les unités physiques du pas ($\eta = 1$).

<!--en:e55b00e6-->
::: {.slide title="Descente de plus forte pente préconditionnée et géométrie"}

<!--en:e5b15e13-2-->
[Méthode de Newton]{.kicker}

<!--en:0e7a74c4-->
Pour tout préconditionneur symétrique défini positif $\mathbf{P} \succ \mathbf{0}$, le pas $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ réalise la descente de plus forte pente dans la norme de Mahalanobis $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\mathbf{d}}$ :

<!--en:40cefbac-->
- **Unification des familles d'optimiseurs :** $\mathbf{P} = \mathbf{I}$ redonne la descente de gradient ; $\mathbf{P}$ diagonale donne AdaGrad/Adam ; $\mathbf{P} = \nabla^2 f(\mathbf{x}_k)$ donne la méthode de Newton.

<!--en:a8ecd584-->
::: {.slide title="L'invariance affine élimine le nombre de conditionnement"}

<!--en:e5b15e13-3-->
[Méthode de Newton]{.kicker}

<!--en:40d8837e-->
Sous tout changement de coordonnées inversible $\mathbf{x} = \mathbf{T}\mathbf{y}$ avec $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$, le gradient et la hessienne se transforment selon $\nabla h = \mathbf{T}^\top \nabla f$ et $\nabla^2 h = \mathbf{T}^\top \nabla^2 f\,\mathbf{T}$, d'où :

<!--en:92314ebd-->
- **Invariance totale vis-à-vis de $\kappa$ :** comme $\mathbf{T} = \mathbf{A}^{-1/2}$ transforme toute vallée quadratique allongée $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ en une sphère isotrope ($\kappa = 1$), la trajectoire de Newton est totalement insensible au nombre de conditionnement.

<!--en:0fe5252c-->
::: {.slide title="Convergence quadratique locale : décomposition de l'erreur"}

<!--en:92320639-->
[Démonstration de convergence]{.kicker}

<!--en:ff9d50c3-->
Au voisinage d'un minimiseur non quadratique $\mathbf{x}^\star$ où $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, à quelle vitesse l'erreur $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ se contracte-t-elle ?

<!--en:7b2701b3-->
- **Étape 1 : exprimer la nouvelle erreur à l'aide de la hessienne en $\mathbf{x}_k$ :** retrancher $\mathbf{x}^\star$ à la mise à jour de Newton et mettre $(\nabla^2 f_k)^{-1}$ en facteur :
  $$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\Big[\nabla^2 f_k\,\mathbf{e}_k - \big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\Big]$$

<!--en:ea1e47b4-->
- **Étape 2 : appliquer le théorème fondamental de l'analyse :** écrire la différence des gradients comme intégrale de la hessienne le long du segment $\mathbf{x}^\star + t\mathbf{e}_k$ :
  $$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$$

<!--en:0d5d7ed3-->
- **Étape 3 : regrouper sous l'intégrale :** le résidu entre crochets s'écrit $\int_0^1 \big[\nabla^2 f(\mathbf{x}_k) - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$.

<!--en:dd09816c-->
::: {.slide title="Convergence quadratique locale : doublement des chiffres exacts"}

<!--en:92320639-2-->
[Démonstration de convergence]{.kicker}

<!--en:8b88cef0-->
Lorsque $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ et que $\nabla^2 f$ est $L_2$-lipschitzienne près de $\mathbf{x}^\star$, la norme du résidu intégral vaut au plus $\tfrac{L_2}{2}\|\mathbf{e}_k\|^2$ :

<!--en:d82b1cf1-->
- **Doublement des chiffres exacts :** dès que l'erreur normalisée vérifie $\frac{L_2}{2\mu}\|\mathbf{e}_k\| < 10^{-1}$, chaque pas de Newton élève l'erreur au carré ($10^{-1} \to 10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$).

<!--en:6597604e-->
- **Newton amorti :** loin de $\mathbf{x}^\star$, la recherche linéaire d'Armijo par rebroussement le long de $\mathbf{p}_k$ garantit la décroissance et accepte automatiquement $\alpha_k = 1$ au voisinage de $\mathbf{x}^\star$.

<!--en:d6437345-->
::: {.slide title="Méthode de Newton sur vallées quadratiques et perte logistique"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:0451e1a4-->
On teste la méthode de Newton sur la forme quadratique $\mathrm{diag}(1, 1000)$ de conditionnement $\kappa = 1000$ et sur une régression logistique régularisée en norme $\ell_2$ ($n = 200$ exemples, $d = 5$ poids, $\nu = 0.1$) :

<!--en:09fd8e35-->
- Sur la vallée $\kappa = 1000$, $1$ pas de Newton remplace $6{,}908$ pas de descente de gradient.

<!--en:df6d91a3-->
- Sur la perte logistique non quadratique, $\|\nabla f\|$ est élevée au carré à chaque pas ($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-3}$ $\to$ $10^{-6}$ $\to$ $10^{-11}$ $\to$ $10^{-17}$), égalant $4{,}000$ pas de descente de gradient en $6$ résolutions linéaires.

<!--en:9313d397-->
::: {.slide title="Pourquoi Newton exact échoue à l'échelle de l'apprentissage profond"}

<!--en:bd602953-->
[Coût de calcul]{.kicker}

<!--en:fe17f1b1-->
- **Mémoire quadratique et calcul cubique :** stocker $\nabla^2 f(\mathbf{x}_k)$ coûte $O(d^2)$ en mémoire et résoudre $(\nabla^2 f_k)\mathbf{p}_k = -\mathbf{g}_k$ coûte $O(d^3)$ FLOP par pas.

<!--en:99761b6d-->
- **Mur du passage à l'échelle :** gérable pour une couche linéaire de $d = 10^4$ ($400\text{ MB}$), mais un réseau convolutif ou ViT de $d = 10^8$ exigerait $40\text{ PB}$ et un LLM de $d = 10^{11}$ demanderait $10^{33}\text{ FLOPs}$.

<!--en:f41441c1-->
- **Remède :** mises à jour quasi-Newton à mémoire limitée (L-BFGS) et préconditionneurs diagonaux ou de Kronecker.

<!--en:4c7e7f6a-->
::: {.slide title="Attraction par les points selles sur les surfaces non convexes"}

<!--en:4585c242-->
[Pièges non convexes]{.kicker}

<!--en:c1828f25-->
Comme la méthode de Newton saute directement en $\nabla m_k(\mathbf{p}) = \mathbf{0}$, elle est attirée par les points selles et les maximums dès que $\nabla^2 f$ possède des valeurs propres négatives :

<!--en:9852ee79-->
- **Pas à contre-pente :** sur $f(x,y) = \tfrac12 x^2 + \cos y$ en $(0.5, 0.3)$, diviser $-\sin y$ par $f_{yy} = -\cos y < 0$ inverse le signe de la mise à jour et tire Newton en montant vers le point selle $(0, 0)$.

<!--en:89279411-->
::: {.slide title="Méthode de Newton contre descente de gradient près d'un point selle"}

<!--en:4585c242-2-->
[Pièges non convexes]{.kicker}

<!--en:561ee039-->
Faire partir les deux méthodes de $(0.5, 0.3)$ sur $f(x, y) = \tfrac12 x^2 + \cos y$ montre comment un modèle local plus riche peut converger vers un pire point stationnaire :

<!--en:a6534960-->
La méthode de Newton est aspirée vers le point selle $(0, 0)$ où $f = 1$ en trois pas, tandis que la descente de gradient ($\eta = 1$) suit l'opposé du gradient en descendant jusqu'au minimum global $(0, \pi)$ où $f = -1$.

<!--en:96f4d0c5-->
::: {.slide title="Inférer la courbure à partir des gradients : règle de la sécante"}

<!--en:0666593d-->
[Méthodes quasi-Newton]{.kicker}

<!--en:8d95ab26-->
En 1D, la **méthode de la sécante** estime $f''(x_k)$ à partir des deux derniers gradients :

<!--en:5edd0033-->
- **Convergence superlinéaire :** les erreurs obéissent à $e_{k+1} \approx C e_k e_{k-1}$, multipliant le nombre de chiffres exacts par le nombre d'or $\approx 1.618$ à chaque pas à l'aide des seules dérivées premières.

<!--en:cc0e7763-->
::: {.slide title="L'équation de la sécante multidimensionnelle et BFGS"}

<!--en:0666593d-2-->
[Méthodes quasi-Newton]{.kicker}

<!--en:bd38ed44-->
En dimension $d$, une **méthode quasi-Newton** maintient une approximation symétrique définie positive $\mathbf{M}_k \approx (\nabla^2 f(\mathbf{x}_k))^{-1}$ et la met à jour à partir du déplacement et de la différence de gradients observés :

<!--en:d1377c59-->
- **L'équation de la sécante :** sur une forme quadratique $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$ ; on impose donc que $\mathbf{M}_{k+1}$ envoie réciproquement $\mathbf{y}_k$ sur $\mathbf{s}_k$ :
  $$\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k$$

<!--en:b4415e0d-->
- **La mise à jour BFGS :** comme $d$ équations ne suffisent pas à déterminer de façon unique une matrice symétrique $d \times d$, **BFGS** sélectionne la matrice symétrique la plus proche de $\mathbf{M}_k$ (dans une norme de Frobenius pondérée) vérifiant $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ :
  $$\mathbf{M}_{k+1} = \big(\mathbf{I} - \gamma_k\mathbf{s}_k\mathbf{y}_k^\top\big)\,\mathbf{M}_k\,\big(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top\big) + \gamma_k\mathbf{s}_k\mathbf{s}_k^\top, \qquad \gamma_k = \frac{1}{\mathbf{y}_k^\top \mathbf{s}_k}$$

<!--en:03b83d92-->
::: {.slide title="Comment BFGS préserve le caractère défini positif"}

<!--en:0666593d-3-->
[Méthodes quasi-Newton]{.kicker}

<!--en:d7345a7e-->
En posant $\mathbf{w} = (\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)\mathbf{z}$ et $\gamma_k = 1/(\mathbf{y}_k^\top\mathbf{s}_k)$, la forme quadratique de BFGS s'écrit :

<!--en:cd00b45e-->
- **Effacer puis réécrire :** $(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)$ annule $\mathbf{y}_k$, et $+\gamma_k\mathbf{s}_k\mathbf{s}_k^\top$ inscrit la relation $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$.

<!--en:b9af28c9-->
- **Condition de courbure :** dès que $\mathbf{M}_k \succ \mathbf{0}$ et $\mathbf{y}_k^\top\mathbf{s}_k > 0$ (garanti par une recherche linéaire de Wolfe), la propriété $\mathbf{M}_{k+1} \succ \mathbf{0}$ est assurée.

<!--en:fd7c2ef7-->
::: {.slide title="BFGS reconstruit exactement l'inverse de la hessienne en d pas"}

<!--en:0666593d-4-->
[Méthodes quasi-Newton]{.kicker}

<!--en:cc93c9a1-->
Sur $\mathbf{A} = \mathrm{diag}(1, 10)$ à partir de $(1, 1)$ avec $\mathbf{M}_0 = \mathbf{I}$ et recherche linéaire exacte, BFGS sonde la direction raide au pas 1 et reconstruit exactement $\mathbf{A}^{-1} = \mathrm{diag}(1, 0.1)$ au pas $d = 2$ :

<!--en:85c20af9-->
- **L-BFGS en grande dimension $d$ :** stocker une matrice dense $\mathbf{M}_k$ de taille $d \times d$ coûte encore $O(d^2)$ en mémoire. **L-BFGS** ne conserve que les $m$ couples les plus récents $\{(\mathbf{s}_j, \mathbf{y}_j)\}$, appliquant $\mathbf{M}_k\mathbf{g}_k$ en temps et mémoire $O(md)$, ce qui est idéal pour les problèmes déterministes, mais vulnérable au bruit de mini-lot affectant $\mathbf{y}_k$.

<!--en:7ec0f921-->
::: {.slide title="Méthodes à région de confiance : borner le rayon du modèle"}

<!--en:7e615035-->
[Régions de confiance]{.kicker}

<!--en:780aac47-->
La méthode de Newton s'est jetée sur le point selle de $\tfrac12 x^2 + \cos y$ parce qu'elle faisait confiance à son développement de Taylor local sur $\mathbb{R}^d$ tout entier. Une **méthode à région de confiance** conserve le modèle quadratique complet, y compris ses directions de courbure négative, tout en restreignant le pas $\mathbf{p}$ à une boule de rayon $\Delta_k$ :

<!--en:64d48c32-->
- **Toujours bien posé :** comme la boule fermée $\{\mathbf{p} : \|\mathbf{p}\| \le \Delta_k\}$ est compacte et que $m_k$ est continue, le sous-problème admet toujours un minimiseur global, même lorsque $\mathbf{B}_k = \nabla^2 f(\mathbf{x}_k)$ est indéfinie ou définie négative.

<!--en:7321c6b9-->
- **Échappement hors des points selles :** suivant tout vecteur propre de $\mathbf{B}_k$ associé à une valeur propre négative, le modèle quadratique s'incurve vers le bas, de sorte que minimiser $m_k$ dans la boule pousse automatiquement $\mathbf{p}$ jusqu'au bord $\|\mathbf{p}\| = \Delta_k$ en s'éloignant du point selle.

<!--en:1c175282-->
::: {.slide title="Conditions d'optimalité sur la boule de confiance"}

<!--en:7e615035-2-->
[Régions de confiance]{.kicker}

<!--en:f761d83d-->
Un vecteur $\|\mathbf{p}\| \le \Delta$ minimise globalement $m_k(\mathbf{p})$ dans la boule si et seulement s'il existe $\tau \ge 0$ vérifiant :

<!--en:e254b72c-->
- **Intérieur ($\tau = 0$) :** lorsque $\mathbf{B} \succ \mathbf{0}$ et $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$, effectuer le pas de Newton pur.

<!--en:88b4d0f1-->
- **Frontière ($\tau > -\lambda_{\min}(\mathbf{B})$) :** décale toutes les valeurs propres vers le haut jusqu'à ce que $\mathbf{B} + \tau\mathbf{I} \succ \mathbf{0}$ et $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$, inversant les directions de courbure négative pour fuir les points selles.

<!--en:2b44a7b4-->
::: {.slide title="S'échapper d'un point selle par un pas à région de confiance"}

<!--en:7e615035-3-->
[Régions de confiance]{.kicker}

<!--en:8d156676-->
Résolution à la main du sous-problème à région de confiance en $\mathbf{x}_0 = (0.5, 0.3)$ sur $f(x,y) = \tfrac12 x^2 + \cos y$ pour le rayon $\Delta = 0.5$ :

<!--en:d5e5b3dc-->
- **Dérivées locales :** $\mathbf{g} = (0.5, -0.296)$ et $\mathbf{B} = \mathrm{diag}(1, -0.955)$.

<!--en:f8fa9537-->
- **Seuil de positivité :** exiger $\mathbf{B} + \tau\mathbf{I} = \mathrm{diag}(1 + \tau,\, \tau - 0.955) \succeq \mathbf{0}$ impose $\tau \ge 0.955 > 0$, si bien que le pas se trouve nécessairement sur le bord $\|\mathbf{p}\| = 0.5$.

<!--en:80912560-->
- **Système au bord :** résoudre $(1 + \tau)p_1 = -0.5$ et $(\tau - 0.955)p_2 = 0.296$ sous la contrainte $p_1^2 + p_2^2 = 0.25$ :
  $$\tau \approx 1.60, \qquad \mathbf{p} \approx (-0.19,\, +0.46), \qquad \mathbf{x}_1 = \mathbf{x}_0 + \mathbf{p} \approx (0.31,\, 0.76)$$

<!--en:72787237-->
- **Comparaison avec Newton :** Newton sans contrainte sautait en $(-0.5, -0.31)$ *vers* le point selle $(0, 0)$, tandis que la matrice décalée $(\mathbf{B} + \tau\mathbf{I}) \succ \mathbf{0}$ inverse le signe de $p_2$ et *s'éloigne* du point selle, abaissant $f$ de $1.080$ à $0.771$.

<!--en:d23d7de4-->
::: {.slide title="Contrôle adaptatif du rayon par le rapport d'accord"}

<!--en:7e615035-4-->
[Régions de confiance]{.kicker}

<!--en:1124b561-->
Après le calcul du pas candidat $\mathbf{p}_k$, l'algorithme compare la réduction réelle de la perte à la réduction prédite par le modèle quadratique :

<!--en:01c8610b-->
- Lorsque $r_k > 0.75$ sur le bord, $\Delta_k$ double ($0.5 \to 1 \to 2$) ; dès que le pas de Newton tient dans la boule ($k \ge 3$), $\tau = 0$ et la méthode redevient Newton pur, atteignant $(0, \pi)$ en $6$ pas.

<!--en:be2f2547-->
::: {.slide title="Comparer les trajectoires : Newton contre région de confiance"}

<!--en:7e615035-5-->
[Régions de confiance]{.kicker}

<!--en:ce0b7a3d-->
- **Panneau (a) : surface locale en selle :** en $(0.5, 0.3)$, le modèle quadratique $m_0(\mathbf{p})$ est une selle hyperbolique. Newton pur saute en son point stationnaire à l'origine, tandis que minimiser $m_0$ dans la boule $\|\mathbf{p}\| \le 0.5$ suit l'axe des $y$ incurvé vers le bas.

<!--en:fc66f655-->
- **Panneau (b) : trajectoire globale :** la région de confiance s'échappe de la zone indéfinie en deux pas, élargit $\Delta$, effectue des pas de Newton purs ($\tau = 0$) dès le quatrième pas et converge quadratiquement vers le minimum global $(0, \pi)$.

<!--en:a4e42d60-->
::: {.slide title="Vérification des acquis : courbure, coût et amortissement"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:ab3740d8-->
Questions de synthèse sur les méthodes du second ordre et quasi-Newton :

<!--en:e7825b8e-->
1. Lorsque la méthode de Newton est entrée dans son bassin de convergence quadratique avec une erreur normalisée $\frac{L_2}{2\mu}\|\mathbf{e}_k\| = 10^{-1}$. Combien de pas de Newton faut-il pour atteindre $10^{-8}$, comparé à la descente de gradient pour $\kappa = 10^3$ ?

<!--en:2a2faf18-->
2. Dans un sous-problème à région de confiance où $\mathbf{B} = \mathrm{diag}(1, 4)$, $\mathbf{g} = (1, 4)$ et de rayon $\Delta = 2$, quels sont le multiplicateur optimal $\tau$ et le pas $\mathbf{p}$ ?

<!--en:1358f6eb-->
3. Pourquoi BFGS exige-t-il la condition de courbure $\mathbf{y}_k^\top \mathbf{s}_k > 0$ ?

<!--en:a1c61764-->
**Réponses :** **(1) 3 pas de Newton :** l'erreur normalisée est élevée au carré à chaque pas ($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-4}$ $\to$ $10^{-8}$). Pour $\kappa = 10^3$, la descente de gradient demande $\approx 1{,}150$ pas par chiffre, soit environ **$8{,}050$ pas** pour sept chiffres. **(2) $\tau = 0$ et $\mathbf{p} = (-1, -1)$ :** ici $\mathbf{B} \succ \mathbf{0}$ et le pas de Newton sans contrainte $-\mathbf{B}^{-1}\mathbf{g} = (-1, -1)$ est de norme $\sqrt{2} \approx 1.414 < \Delta = 2$, si bien qu'il tient strictement à l'intérieur de la boule. **(3) Pour maintenir $\mathbf{M}_{k+1} \succ \mathbf{0}$ :** dans la forme quadratique $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + (\mathbf{s}_k^\top\mathbf{z})^2 / (\mathbf{y}_k^\top\mathbf{s}_k)$, le caractère défini positif est préservé si et seulement si $\mathbf{y}_k^\top\mathbf{s}_k > 0$.

<!--en:9526d5ca-->
::: {.slide title="Résumé : méthodes du second ordre et de courbure"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:250c6568-->
| Méthode | Pas / sous-problème | Vitesse de convergence | Mémoire et calcul par pas | Rôle et limite en apprentissage profond |

<!--en:92089457-->
| **Newton pur** | $\mathbf{p}_k = -(\nabla^2 f_k)^{-1}\mathbf{g}_k$ | Quadratique ($\|\mathbf{e}_{k+1}\| \le \frac{L_2}{2\mu}\|\mathbf{e}_k\|^2$), invariant affine | Mémoire $O(d^2)$, résolution $O(d^3)$ | Prohibitif en grande dimension $d$ ; attiré par les points selles |

<!--en:18679a90-->
| **Newton amorti** | $\mathbf{x}_k + \alpha_k \mathbf{p}_k$ par recherche d'Armijo | Descente globale si $\nabla^2 f_k \succ \mathbf{0}$ ; quadratique locale ($\alpha_k = 1$) | Mémoire $O(d^2)$, résolution $O(d^3)$ | Évite les dépassements loin de $\mathbf{x}^\star$, exige encore $\nabla^2 f_k \succ \mathbf{0}$ |

<!--en:052258c2-->
| **BFGS / L-BFGS** | Mise à jour de rang 2 vérifiant $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ | Superlinéaire ($d$ pas sur quadratique en dim. $d$) | BFGS : $O(d^2)$ ; L-BFGS : $O(md)$ | Référence pour ajustements déterministes de taille moyenne ; sensible au bruit de mini-lot |

<!--en:f6373c9a-->
| **Région de confiance** | $\min_{\|\mathbf{p}\| \le \Delta_k} m_k(\mathbf{p})$ $\iff$ $(\mathbf{B}_k + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}_k$ | Fuit les selles à courbure négative ; quadratique locale | Résolution du sous-problème à chaque pas | Inspire l'amortissement spectral ($\mathbf{B} + \tau\mathbf{I}$) des préconditionneurs du second ordre |
