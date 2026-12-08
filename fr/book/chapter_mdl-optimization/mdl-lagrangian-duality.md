<!--en:572c847e-->
# Dualité

<!--en:e7119089-->
Lorsqu'un solveur itératif cesse de progresser et annonce la convergence, une question naturelle demeure : le point qu'il a renvoyé est-il réellement optimal ? Pour une fonction convexe sans contraintes, un gradient nul tranche aussitôt la question (:numref:`sec_mdl-convexity`). En présence de contraintes, toutefois, l'optimum se situe généralement sur la frontière avec un gradient non nul (:numref:`sec_mdl-constrained-optimization-duality`), si bien que ce test élémentaire disparaît. Tant les solveurs numériques que les démonstrations mathématiques ont donc besoin d'un autre outil : une borne inférieure fiable sur la valeur optimale. Dans cette section, nous développons une méthode systématique pour construire de telles bornes et mettons au jour ce que mesurent véritablement les multiplicateurs de Lagrange des conditions KKT.

<!--en:52215460-->
Pour saisir concrètement la difficulté, revenons au problème d'écrêtage de la :numref:`subsec_mdl-kkt-conditions`. Nous y minimisions le demi-carré de la distance $\tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ à la cible $\mathbf{x}_0 = (3, 4)$ sur le disque unité $\|\mathbf{x}\| \le 1$, en trouvant l'optimum $\mathbf{x}^\star = (0.6, 0.8)$ de valeur optimale $8$. (Nous écrivons ici $\mathbf{x}_0$ plutôt que $\mathbf{y}$, afin de réserver $\mathbf{y}$ aux étiquettes et, plus loin, à l'argument de la conjuguée convexe.) Imaginons maintenant qu'un solveur itératif s'arrête en $\mathbf{x} = (0.55, 0.835)$. Ce point est réalisable, puisque $\|\mathbf{x}\|^2 = 0.9997 \le 1$, et atteint une valeur d'objectif égale à $8.01$. Comment savoir si $8.01$ est quasi optimal, ou si un autre point du disque descend jusqu'à $7$ ? Le gradient au véritable optimum vaut $(-2.4, -3.2)$, très loin de zéro, et le disque contient une infinité de points : les vérifier un par un est hors de question.

<!--en:777003f0-->
L'idée clé consiste à incorporer la contrainte dans l'objectif. Ajoutons à l'objectif un multiple positif ou nul $\lambda \ge 0$ de la fonction de contrainte $\tfrac12(\|\mathbf{x}\|^2 - 1)$. En tout point réalisable, ce terme ajouté est négatif ou nul ; minimiser l'objectif modifié sur *tout* $\mathbb{R}^2$ fournit donc nécessairement une valeur inférieure ou égale à l'optimum sous contrainte. Chaque choix de $\lambda \ge 0$ produit ainsi une borne inférieure par le biais d'une minimisation sans contrainte, et $\lambda = 4$ donne une borne égale à $8$, prouvant immédiatement que la valeur $8.01$ du solveur se trouve à moins de $0.01$ de l'optimum. Chercher la plus fine de ces bornes définit un problème d'optimisation compagnon, le *problème dual*. Fait remarquable, le problème dual est toujours convexe, même lorsque le problème initial ne l'est pas. Pour un problème convexe admettant un point strictement réalisable, sa valeur optimale coïncide avec l'optimum sous contrainte, et ses multiplicateurs optimaux nous indiquent à quelle vitesse la valeur optimale s'améliore lorsqu'on relâche chaque contrainte.

<!--en:5ccb2b35-->
Dans ce qui suit, nous utilisons d'abord cette idée de minoration pour prouver l'optimalité dans le problème d'écrêtage et énoncer la *dualité faible*, un argument en deux lignes valable pour tout problème d'optimisation. Nous établissons ensuite la *dualité forte* pour les problèmes convexes, dont la démonstration renferme l'unique étape géométrique subtile de la section, et interprétons les multiplicateurs optimaux comme des *prix fictifs*, reliant directement la décroissance des poids aux contraintes de norme. Après avoir introduit la *conjuguée convexe* comme outil commode pour calculer le dual de problèmes à contraintes linéaires (passage qui peut être parcouru rapidement en première lecture), nous étudions trois exemples éclairants : la machine à vecteurs de support, l'allocation de puissance par remplissage d'eau (water-filling), et un problème non convexe dont la meilleure borne duale demeure strictement inférieure à son optimum. Tous les calculs sont assez petits pour NumPy, et `d2l` se charge des tracés.

<!--en:40c031e5-->
## Le problème dual

<!--en:e47938fc-->
Notre premier objectif est de prouver qu'aucun point réalisable du problème d'écrêtage n'atteint une valeur strictement inférieure à $8$, sans examiner les points réalisables un par un. Toutes les bornes inférieures de cette section reposent sur une même observation élémentaire : en tout point réalisable, chaque fonction de contrainte d'inégalité est négative ou nulle.

<!--en:67511456-->
### Une borne inférieure issue d'un seul multiplicateur

<!--en:57d90043-->
Rappelons le problème d'écrêtage : minimiser $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ avec $\mathbf{x}_0 = (3, 4)$, sous la contrainte $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$. Inclure le facteur $\tfrac12$ dans $g$ permet simplement d'avoir un gradient égal à $\mathbf{x}$. D'après les conditions KKT, nous connaissons déjà la solution : $\mathbf{x}^\star = \mathbf{x}_0 / \|\mathbf{x}_0\| = (0.6, 0.8)$ de valeur optimale $p^\star = \tfrac12(5 - 1)^2 = 8$, et de multiplicateur optimal $\lambda^\star = 4$, déterminé par la condition de stationnarité $\nabla f(\mathbf{x}^\star) + \lambda^\star \mathbf{x}^\star = (-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$.

<!--en:0bb19240-->
Choisissons à présent n'importe quel multiplicateur $\lambda \ge 0$ et n'importe quel point réalisable $\mathbf{x}$. Comme $g(\mathbf{x}) \le 0$ et $\lambda \ge 0$, leur produit $\lambda g(\mathbf{x})$ est négatif ou nul, ce qui signifie que $f(\mathbf{x}) + \lambda g(\mathbf{x}) \le f(\mathbf{x})$. Minimiser le membre de gauche sur tout $\mathbb{R}^2$ ne peut que le diminuer davantage, si bien que ce minimum sans contrainte est au plus égal à $f(\mathbf{x})$. Comme cela vaut pour tout $\mathbf{x}$ réalisable, cela vaut aussi pour le meilleur $\mathbf{x}$ réalisable :

<!--en:12379109-->
Évaluons explicitement le membre de gauche. La fonction minimisée est le lagrangien $\mathcal{L}(\mathbf{x}, \lambda) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2 + \tfrac\lambda2(\|\mathbf{x}\|^2 - 1)$. Pour tout $\lambda \ge 0$, il s'agit d'une forme quadratique convexe en $\mathbf{x}$ de hessienne $(1 + \lambda)\mathbf{I}$, dont l'unique minimiseur est atteint là où le gradient $(\mathbf{x} - \mathbf{x}_0) + \lambda \mathbf{x}$ s'annule : $\mathbf{x}(\lambda) = \mathbf{x}_0 / (1 + \lambda)$. Augmenter $\lambda$ contracte plus fortement $\mathbf{x}_0$ vers l'origine. En réinjectant $\mathbf{x}(\lambda)$ dans le lagrangien – à l'aide de $\mathbf{x}(\lambda) - \mathbf{x}_0 = -\lambda\mathbf{x}_0 / (1 + \lambda)$ et de $\|\mathbf{x}_0\|^2 = 25$ – nous obtenons $\tfrac12\|\mathbf{x}(\lambda) - \mathbf{x}_0\|^2 = \tfrac{25}{2}\lambda^2/(1+\lambda)^2$ et $\tfrac\lambda2\|\mathbf{x}(\lambda)\|^2 = \tfrac{25}{2}\lambda/(1+\lambda)^2$. En regroupant ces deux fractions, un facteur $(1 + \lambda)$ se simplifie, laissant la valeur minimale sous la forme d'une fonction simple de $\lambda$ :

<!--en:8ea99047-->
Les deux termes tirent en sens opposés. Lorsque $\lambda$ croît, le premier terme monte vers $12.5$, tandis que le second – issu de la constante $-\tfrac12$ dans $g$ – décroît linéairement sans borne. La borne inférieure la plus serrée se situe à l'équilibre entre ces deux effets.

<!--en:bf076653-->
Quelques valeurs numériques rendent cet équilibre concret : $q(0) = 0$, $q(1) = 5.75$, $q(2) = 7.33$, $q(3) = 7.875$, $q(4) = 8$, $q(5) = 7.92$ et $q(8) = 7.11$. Chacune de ces valeurs constitue une borne inférieure valide sur $p^\star$. En dérivant, il vient $q'(\lambda) = \tfrac{25}{2(1 + \lambda)^2} - \tfrac12$, qui s'annule lorsque $(1 + \lambda)^2 = 25$, soit $\lambda = 4$. Comme $q''(\lambda) = -25/(1 + \lambda)^3 < 0$, $\lambda = 4$ est l'unique maximum, atteignant $q(4) = 10 - 2 = 8 = p^\star$. La meilleure borne inférieure égale le véritable optimum, et le multiplicateur qui l'atteint est le multiplicateur KKT. Cela certifie que la valeur $8.01$ du solveur est à moins de $0.01$ de l'optimum ; même un essai non optimisé tel que $\lambda = 3$ certifie déjà un écart d'au plus $0.135$.

<!--en:f09aa88d-->
Pourquoi $\lambda = 4$ touche-t-il exactement l'optimum ? Examinons la valeur de la contrainte au minimiseur du lagrangien : $g(\mathbf{x}(\lambda)) = \tfrac12\bigl(25/(1 + \lambda)^2 - 1\bigr)$. Lorsque $\lambda < 4$, le multiplicateur est trop faible pour ramener le minimiseur à l'intérieur du disque unité (par exemple, $\mathbf{x}(1) = (1.5, 2)$ est de norme $2.5$), de sorte que $g(\mathbf{x}(\lambda)) > 0$ et que la borne reflète un point non réalisable. Lorsque $\lambda > 4$, le multiplicateur attire le minimiseur trop loin vers l'intérieur (par exemple, $\mathbf{x}(8)$ est de norme $\tfrac59$), si bien que $\lambda g(\mathbf{x}(\lambda)) < 0$ tire la borne vers le bas. Exactement en $\lambda = 4$, le minimiseur $\mathbf{x}(4) = (0.6, 0.8)$ se pose sur le cercle frontière, le terme de pénalité $\lambda g(\mathbf{x}(\lambda))$ s'annule, et la borne coïncide avec l'objectif d'un point réalisable.

<!--en:ff322069-->
Traçons $q(\lambda)$ aux côtés de $p^\star$ sur une grille de valeurs de $\lambda$ pour visualiser le comportement de ces bornes.

<!--en:820973a4-->
La courbe obtenue est concave et demeure partout sous la droite horizontale $p^\star = 8$, qu'elle touche une unique fois en $\lambda = 4$. De manière surprenante, la concavité n'a ici aucun lien avec la géométrie du disque : comme nous allons le montrer, la fonction duale est concave pour *tout* problème d'optimisation.

<!--en:0f078303-->
### La fonction duale de Lagrange

<!--en:dc07b7a5-->
Rien, dans l'argument de minoration ci-dessus, ne dépendait spécifiquement du problème d'écrêtage. Appliquons la même construction au problème général sous contraintes de la :numref:`subsec_mdl-kkt-conditions`,

<!--en:8fc1451c-->
de valeur optimale $p^\star$, définie comme l'infimum de $f$ sur l'ensemble des points réalisables (avec $p^\star = +\infty$ s'il n'existe aucun point réalisable). Ici, $\mathcal{D}$ désigne le domaine sur lequel $f$ et toutes les fonctions de contrainte sont définies ; il s'agit simplement de $\mathbb{R}^n$, sauf si nous conservons un ensemble sous forme de contrainte stricte explicite, comme nous le ferons avec $[0, 1]$ dans l'exemple d'écart de dualité à la fin de cette section. Le lagrangien introduit un multiplicateur par contrainte,

<!--en:593d2a74-->
avec $\lambda_i \ge 0$ pour les inégalités et $\nu_j \in \mathbb{R}$ de signe quelconque pour les égalités. Nous notons $\boldsymbol{\lambda} \succeq 0$ pour signifier $\lambda_i \ge 0$ sur chaque coordonnée $i$.

<!--en:d1c47070-->
Minimiser le lagrangien par rapport à $\mathbf{x}$ à multiplicateurs fixés transforme notre construction de borne inférieure en une fonction de $(\boldsymbol{\lambda}, \boldsymbol{\nu})$. La **fonction duale de Lagrange** est

<!--en:49672262-->
En termes simples, $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ indique jusqu'où $f$ peut descendre lorsqu'on supprime les contraintes strictes pour les remplacer par des pénalités linéaires pondérées par $\boldsymbol{\lambda}$ et $\boldsymbol{\nu}$. Pour le problème d'écrêtage, cela a donné l':eqref:`eq_mdl-opt-ball-dual`. En général, l'infimum n'est pas nécessairement atteint, et il peut même valoir $-\infty$. Supposons par exemple que nous minimisions $x$ sous la contrainte $-x \le 0$ : le lagrangien $(1 - \lambda)x$ n'est pas borné inférieurement sauf si $\lambda = 1$, de sorte que $q(1) = 0$ et $q(\lambda) = -\infty$ pour tout autre $\lambda$. Une borne égale à $-\infty$ est trivialement valide mais inutile. L'ensemble des multiplicateurs tels que $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$ s'appelle le *domaine effectif* de $q$ ; lorsque nous établirons plus loin le dual de la machine à vecteurs de support, cette restriction implicite de domaine réapparaîtra sous la forme d'une contrainte d'égalité explicite.

<!--en:1eca180d-->
Deux propriétés fondamentales de $q$ sont vérifiées sans la moindre hypothèse sur $f$, $g_i$ ou $h_j$, pas même de convexité ni de différentiabilité.

<!--en:f61675fa-->
**Proposition (concavité de la fonction duale).** *Pour tout problème primal, la fonction $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ de l':eqref:`eq_mdl-opt-dual-function` est concave.*

<!--en:a6b2ddff-->
**Démonstration.** Fixons $\mathbf{x} \in \mathcal{D}$. Comme les multiplicateurs interviennent linéairement dans $\mathcal{L}$, l'application $(\boldsymbol{\lambda}, \boldsymbol{\nu}) \mapsto \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ est affine. La fonction duale $q$ est l'infimum ponctuel de cette famille de fonctions affines. Son **hypographe** – l'ensemble des points situés sur ou sous son graphe – est donc l'intersection des demi-espaces situés sous ces fonctions affines. Toute intersection d'ensembles convexes étant convexe, $q$ est concave. $\blacksquare$

<!--en:b449d6fc-->
La :numref:`fig_mdl-opt-dual-envelope` illustre cette construction sur le problème d'écrêtage. Chaque droite en tirets représente le lagrangien d'un $\mathbf{x}$ fixé en fonction de $\lambda$, et $q$ est la courbe qui demeure sous chacune d'elles. L'objectif du problème d'écrêtage se trouve être convexe, mais l'argument ne s'en est jamais servi : une enveloppe inférieure de droites est concave quelle que soit la forme de $f$ et de $g$.

<!--en:8dd7c903-->
![La fonction duale du problème d'écrêtage vue comme enveloppe inférieure. Chaque $\mathbf{x}$ fixé fournit une droite $\lambda \mapsto \mathcal{L}(\mathbf{x}, \lambda)$ (en tirets), et $q(\lambda)$ est la plus petite valeur prise par l'ensemble de ces droites en $\lambda$. Les droites tracées correspondent aux minimiseurs $\mathbf{x}(\lambda) = \mathbf{x}_0/(1+\lambda)$ pour plusieurs valeurs de $\lambda$, et chacune touche $q$ en son propre $\lambda$ (points). La droite associée à $\mathbf{x}^\star = \mathbf{x}(4)$ est horizontale car $g(\mathbf{x}^\star) = 0$ ; elle touche $q$ au maximum $d^\star = q(4) = p^\star = 8$.](../img/mdl-opt-dual-envelope.svg)

<!--en:4cc68c5a-->
**Proposition (dualité faible).** *Si $\mathbf{x}$ est réalisable et $\boldsymbol{\lambda} \succeq 0$, alors $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le f(\mathbf{x})$. Par conséquent,*

<!--en:480fe1c0-->
**Démonstration.** Pour tout $\mathbf{x}$ réalisable et tout $\boldsymbol{\lambda} \succeq 0$, nous avons $\lambda_i g_i(\mathbf{x}) \le 0$ (puisque $\lambda_i \ge 0$ et $g_i(\mathbf{x}) \le 0$) ainsi que $\nu_j h_j(\mathbf{x}) = 0$. Par suite,

<!--en:1bcd02d2-->
Prendre le supremum sur $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ avec $\boldsymbol{\lambda} \succeq 0$ à gauche et l'infimum sur les $\mathbf{x}$ réalisables à droite fournit l':eqref:`eq_mdl-opt-weak-duality`. $\blacksquare$

<!--en:21660043-->
La dualité faible est l'inégalité en deux lignes qui a fait de chaque $q(\lambda)$ du problème d'écrêtage une borne inférieure certifiée. C'est aussi le moteur exact de la suffisance des conditions KKT dans la :numref:`subsec_mdl-kkt-conditions`, où évaluer cette même chaîne d'inégalités aux multiplicateurs KKT rend les deux inégalités exactes grâce à la complémentarité des écarts.

<!--en:569722bc-->
Maximiser $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ sur $\boldsymbol{\lambda} \succeq 0$ et $\boldsymbol{\nu}$ s'appelle le **problème dual**. Comme il consiste à maximiser une fonction concave sur un ensemble convexe, le problème dual est *toujours* un problème d'optimisation convexe, même lorsque le problème primal est fortement non convexe. Sa valeur optimale $d^\star$ est la borne inférieure la plus fine que cette construction puisse offrir, et tout couple dual-réalisable $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ fournit une borne inférieure valide. La différence positive ou nulle $p^\star - d^\star \ge 0$ est l'**écart de dualité**. Pour le problème d'écrêtage, cet écart était nul, tandis que notre dernier exemple traité présentera un écart strictement positif. La question naturelle suivante est de savoir quand nous pouvons garantir à l'avance que cet écart s'annule.

<!--en:8d7df980-->
## Dualité forte

<!--en:3c57ca05-->
Dans le problème d'écrêtage, la meilleure borne duale coïncidait exactement avec l'optimum primal. Pour un problème non convexe, en revanche, la borne duale peut rester strictement en deçà et ne certifier qu'une partie de la réponse. Heureusement, deux ingrédients modestes – la convexité et l'existence d'un unique point strictement réalisable – suffisent à combler l'écart. Une représentation géométrique simple des valeurs atteignables de la contrainte et de l'objectif montre pourquoi tous deux sont nécessaires.

<!--en:9ad8f1db-->
### Condition de Slater

<!--en:ca1f9704-->
**Proposition (la condition de Slater implique la dualité forte).** *Supposons que le problème soit convexe ($f$ et chaque $g_i$ convexes, chaque $h_j$ affine) et vérifie la condition de Slater (:numref:`subsec_mdl-constraint-qualifications`) : il existe un point réalisable $\bar{\mathbf{x}}$ dans l'intérieur relatif de $\mathcal{D}$ tel que $g_i(\bar{\mathbf{x}}) < 0$ pour toute contrainte d'inégalité $g_i$ non affine. Alors $d^\star = p^\star$, et dès que $p^\star$ est fini, l'optimum dual est atteint.*

<!--en:82193ac2-->
Il s'agit de la même qualification de contraintes introduite pour les problèmes convexes dans la :numref:`subsec_mdl-kkt-conditions` : au moins un point doit se situer strictement à l'intérieur de toutes les contraintes d'inégalité courbes. (Voir :citet:`Boyd.Vandenberghe.2004`, section 5.3.2, pour la démonstration complète en plusieurs dimensions.) Le problème d'écrêtage vérifie immédiatement la condition de Slater : tant $f$ que $g$ sont convexes, et l'origine $\mathbf{0}$ vérifie $g(\mathbf{0}) = -\tfrac12 < 0$. L'égalité $q(4) = p^\star$ était donc garantie avant même le moindre calcul de dérivée.

<!--en:5b53975c-->
Pour comprendre *pourquoi* convexité et réalisabilité stricte annulent l'écart, considérons un problème muni d'une seule contrainte d'inégalité $g(\mathbf{x}) \le 0$. Associons à chaque point $\mathbf{x} \in \mathcal{D}$ le couple $(g(\mathbf{x}), f(\mathbf{x}))$ formé de sa valeur de contrainte et de sa valeur d'objectif, puis regroupons tous les points situés au-dessus et à droite de ces couples :

<!--en:13a2b897-->
Dans ce plan $(u, t)$, les points réalisables correspondent à $u \le 0$, de sorte que l'optimum primal $p^\star$ est simplement la plus basse ordonnée $t$ atteinte par $\mathcal{A}$ sur l'axe vertical $u = 0$. Fixons maintenant $\lambda \ge 0$. Parmi tous les couples $(u, t)$ issus d'un même $\mathbf{x}$, la forme linéaire $t + \lambda u$ atteint son minimum en $(g(\mathbf{x}), f(\mathbf{x}))$, si bien que $q(\lambda) = \inf_{(u, t) \in \mathcal{A}} (t + \lambda u)$. Géométriquement, nous prenons une droite $t + \lambda u = c$ de pente $-\lambda$ et la poussons vers le haut par en dessous jusqu'à ce qu'elle vienne tout juste en appui sur $\mathcal{A}$ ; son ordonnée à l'origine sur l'axe vertical $u = 0$ vaut $q(\lambda)$. Comme l'ensemble $\mathcal{A}$ tout entier se trouve sur ou au-dessus de cette droite d'appui, l'ordonnée à l'origine $q(\lambda)$ ne peut jamais dépasser $p^\star$. C'est la dualité faible rendue visible (:numref:`fig_mdl-opt-primal-dual-gap`).

<!--en:63c7230c-->
![Géométrie par droite d'appui de la dualité. Chaque $\mathbf{x}$ s'envoie sur $(g(\mathbf{x}),f(\mathbf{x}))$ ; l'ensemble grisé $\mathcal{A}$ contient ces couples ainsi que tous les points situés au-dessus et à droite d'eux. Évaluer la fonction duale en $\lambda$ revient à pousser vers le haut une droite de pente $-\lambda$ jusqu'à ce qu'elle soutienne $\mathcal{A}$ par en dessous, et son ordonnée à l'origine en $u=0$ vaut $q(\lambda)$. (a) Problème d'écrêtage : $\mathcal{A}$ est convexe et $\mathbf{0}$ est strictement réalisable, de sorte que la droite d'appui optimale touche en $(0,p^\star)$ avec une pente $-4$, donnant $d^\star=p^\star=8$. (b) Minimisation de $-x^2$ sur $[0,1]$ sous la contrainte $x\le\tfrac12$ : $\mathcal{A}$ est non convexe, si bien que la plus haute droite d'appui passe strictement sous $(0,p^\star)$, laissant $d^\star=-\tfrac12<-\tfrac14=p^\star$.](../img/mdl-opt-primal-dual-gap.svg)

<!--en:fd143e5f-->
Une fois ce cadre géométrique posé, la démonstration de la dualité forte pour une contrainte d'inégalité unique devient limpide.

<!--en:84ceb212-->
**Démonstration (une seule contrainte d'inégalité avec $g(\bar{\mathbf{x}}) < 0$, $p^\star$ fini).** Premièrement, $\mathcal{A}$ est convexe. Prenons deux points quelconques $(u_1, t_1)$ et $(u_2, t_2)$ dans $\mathcal{A}$, provenant de $\mathbf{x}_1$ et $\mathbf{x}_2$, ainsi que $\theta \in [0, 1]$. Par convexité de $g$, le point intermédiaire $\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ vérifie $g(\mathbf{x}_\theta) \le \theta g(\mathbf{x}_1) + (1 - \theta) g(\mathbf{x}_2) \le \theta u_1 + (1 - \theta) u_2$, et la même inégalité vaut pour $f$. La combinaison convexe de $(u_1, t_1)$ et $(u_2, t_2)$ appartient donc à $\mathcal{A}$.

<!--en:1b9651b0-->
Deuxièmement, $(0, p^\star)$ appartient à la frontière de $\mathcal{A}$ : c'est une limite de points de $\mathcal{A}$, tandis que $(0, p^\star - \varepsilon) \notin \mathcal{A}$ pour tout $\varepsilon > 0$. Tout point frontière d'un ensemble convexe admet une droite d'appui : il existe un vecteur non nul $(\lambda, \gamma) \neq (0, 0)$ tel que $\gamma t + \lambda u \ge \gamma p^\star$ pour tout $(u, t) \in \mathcal{A}$ (:citet:`Boyd.Vandenberghe.2004`, section 2.5.2 ; c'est ce même fait géométrique qui produit les sous-gradients dans la :numref:`sec_mdl-convexity`). Comme $\mathcal{A}$ s'étend indéfiniment vers le haut et vers la droite, nous avons nécessairement $\gamma \ge 0$ et $\lambda \ge 0$.

<!--en:c053643c-->
Pourrait-on avoir $\gamma = 0$ ? Dans ce cas, la droite d'appui serait verticale et $\lambda > 0$, ce qui imposerait $\lambda u \ge 0$ (et donc $u \ge 0$) sur tout $\mathcal{A}$. Cela contredit l'existence du point strictement réalisable $\bar{\mathbf{x}}$, qui fournit $u = g(\bar{\mathbf{x}}) < 0$. Par conséquent, $\gamma > 0$. En divisant par $\gamma$, il vient $t + (\lambda/\gamma)\,u \ge p^\star$ pour tout $(u, t) \in \mathcal{A}$, ce qui signifie que $q(\lambda/\gamma) \ge p^\star$. Joint à la dualité faible, cela donne $q(\lambda/\gamma) = p^\star$ : l'optimum dual est atteint et coïncide avec $p^\star$. $\blacksquare$

<!--en:50f6400b-->
Remarquez avec quelle netteté les deux hypothèses se séparent dans la démonstration. La convexité sert une seule fois, pour rendre $\mathcal{A}$ convexe afin qu'une droite d'appui existe en $(0, p^\star)$. La condition de Slater sert une seule fois, pour empêcher cette droite d'appui d'être verticale, ce qui correspondrait à un multiplicateur infini. Dans le panneau (a) de la :numref:`fig_mdl-opt-primal-dual-gap`, pour le problème d'écrêtage, un point de norme $\|\mathbf{x}\| = r$ a pour objectif minimal $\tfrac12(5 - r)^2$ et pour valeur de contrainte $u = \tfrac12(r^2 - 1)$, de sorte que la frontière inférieure de $\mathcal{A}$ est la courbe $t = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$. Sa pente en $u = 0$ vaut $-4$, en parfait accord avec la droite d'appui optimale de pente $-\lambda^\star = -4$. Le panneau (b) annonce l'exemple non convexe traité en fin de section : là, $\mathcal{A}$ s'incurve dans le mauvais sens, si bien que toute droite située sous $\mathcal{A}$ passe strictement en dessous de $(0, p^\star)$.

<!--en:fc55be48-->
### Points selles

<!--en:5d43e006-->
La dualité forte peut aussi se reformuler uniquement à l'aide du lagrangien, sans même mentionner la fonction duale. Observons que nous pouvons réécrire le problème primal sous forme de problème min–max : pour tout $\mathbf{x} \in \mathcal{D}$,

<!--en:66d24b5c-->
Si $\mathbf{x}$ viole la moindre contrainte, nous pouvons agrandir le multiplicateur correspondant pour faire tendre $\mathcal{L}$ vers $+\infty$ ; si $\mathbf{x}$ est réalisable, le mieux que puissent faire les multiplicateurs consiste à poser $\lambda_i = 0$ sur chaque contrainte inactive, ce qui laisse $f(\mathbf{x})$. Par conséquent, $p^\star = \inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \mathcal{L}$, tandis que par définition $d^\star = \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L}$. La dualité faible n'est autre que l'inégalité universelle $\sup \inf \le \inf \sup$, valable pour toute fonction de deux variables. La dualité forte affirme que nous pouvons échanger l'ordre de la minimisation et de la maximisation sans modifier la valeur optimale. Lorsque les deux optimums sont atteints, cette commutabilité équivaut à l'existence d'un point selle du lagrangien.

<!--en:165d5173-->
**Proposition (la dualité forte équivaut à un point selle).** *Supposons que la dualité forte ait lieu et que les deux optimums soient atteints, en un optimum primal $\mathbf{x}^\star$ et un optimum dual $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Alors $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ est un* **point selle** *du lagrangien : pour tout $\mathbf{x} \in \mathcal{D}$, tout $\boldsymbol{\lambda} \succeq 0$ et tout $\boldsymbol{\nu}$,*

<!--en:37ec584e-->
*Réciproquement, tout point selle de $\mathcal{L}$ sur $\mathbf{x} \in \mathcal{D}$ et $(\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu})$ annule l'écart de dualité, avec pour valeur selle $p^\star = d^\star$.*

<!--en:b00567e3-->
**Démonstration.** Par définition de $q$ et par dualité faible,

<!--en:c316cfea-->
où la dernière inégalité découle du fait que $\lambda_i^\star \ge 0$ et $g_i(\mathbf{x}^\star) \le 0$ rendent chaque terme de pénalité négatif ou nul. La dualité forte ($d^\star = p^\star$) force chaque inégalité de cette chaîne à être une égalité. L'égalité de gauche signifie que $\mathbf{x}^\star$ minimise $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, ce qui donne l'inégalité de droite de l':eqref:`eq_mdl-opt-saddle-point`. L'égalité de droite impose $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$, qui est la complémentarité des écarts. Ainsi, pour tous $\boldsymbol{\lambda} \succeq 0$ et $\boldsymbol{\nu}$, $\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}^\star) + \sum_i \lambda_i g_i(\mathbf{x}^\star)
\le f(\mathbf{x}^\star)
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, ce qui établit l'inégalité de gauche de l':eqref:`eq_mdl-opt-saddle-point`.

<!--en:22beb46f-->
Réciproquement, si $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ est un point selle, alors

<!--en:8b6455d8-->
ce qui montre que $p^\star \le d^\star$. La dualité faible fournit l'inégalité inverse, d'où $p^\star = d^\star$. $\blacksquare$

<!--en:6b69060b-->
Dans notre exemple d'écrêtage, le point selle est $(\mathbf{x}^\star, \lambda^\star) = ((0.6, 0.8), 4)$ : écarter $\mathbf{x}$ de $\mathbf{x}^\star$ accroît $\mathcal{L}(\cdot, 4)$, tandis que faire varier $\lambda$ laisse $\mathcal{L}(\mathbf{x}^\star, \lambda) = 8$ constant car $g(\mathbf{x}^\star) = 0$.

<!--en:ec0ee7dc-->
La dualité forte procure trois avantages pratiques :

<!--en:a38b5087-->
- *Le dual peut être plus simple ou de plus petite taille que le primal.* Le dual d'une machine à vecteurs de support comporte une variable par point de données avec de simples contraintes de signe et au plus une égalité ; le dual de la régression ridge dans l'exercice :exref:`ex_mdl-lagrangian-duality-ridge-dual` se ramène à un système linéaire de taille égale au nombre d'exemples plutôt qu'à la dimension des caractéristiques.

<!--en:ea7c6fd1-->
- *Chaque point dual fournit un critère d'arrêt.* Pour tout $\mathbf{x}$ primal-réalisable et tout couple dual-réalisable $(\boldsymbol{\lambda}, \boldsymbol{\nu})$, l'écart $f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ majore la distance maximale séparant $f(\mathbf{x})$ de $p^\star$.

<!--en:a84c9e43-->
- *La solution duale aide à reconstruire la solution primale.* D'après l':eqref:`eq_mdl-opt-saddle-point`, $\mathbf{x}^\star$ figure *parmi* les minimiseurs de $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Lorsque ce minimiseur est unique (par exemple lorsque $f$ est strictement convexe), il fournit immédiatement $\mathbf{x}^\star$, comme dans le problème d'écrêtage où $\mathbf{x}(4) = \mathbf{x}_0 / 5 = \mathbf{x}^\star$. Lorsque le minimiseur n'est pas unique, la réalisabilité et la complémentarité des écarts permettent d'isoler $\mathbf{x}^\star$ au sein de l'ensemble des minimiseurs. Dans un programme linéaire, $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star)$ est plat en $\mathbf{x}$ ; dans la SVM avec biais non pénalisé étudiée plus loin, la minimisation du lagrangien laisse le biais indéterminé, et la complémentarité des écarts le fixe.

<!--en:a4c21721-->
La proposition sur le point selle règle également la nécessité des conditions KKT, que la :numref:`subsec_mdl-kkt-conditions` avait établies comme suffisantes pour les problèmes convexes. Supposons qu'un problème convexe à fonctions $f$, $g_i$ et $h_j$ différentiables sur $\mathcal{D} = \mathbb{R}^n$ vérifie la condition de Slater et atteigne son optimum en $\mathbf{x}^\star$. La dualité forte a alors lieu avec un optimum dual atteint $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Comme $\mathbf{x}^\star$ minimise $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ sur tout $\mathbb{R}^n$, son gradient $\nabla_{\mathbf{x}} \mathcal{L}$ s'y annule, et comme nous venons de le voir, la complémentarité des écarts est aussi vérifiée. Jointes à la réalisabilité primale et duale, ce sont exactement les quatre conditions KKT : sous la condition de Slater, elles sont à la fois nécessaires et suffisantes.

<!--en:d4685887-->
Enfin, la structure min–max apparaît même dans des problèmes d'apprentissage profond dépourvus de contraintes explicites. Les réseaux antagonistes génératifs (:numref:`sec_basic_gan`) et l'entraînement antagoniste se formulent directement comme des jeux $\min_{\boldsymbol{\theta}} \max_{\boldsymbol{\phi}}$ :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014,Madry.Makelov.Schmidt.ea.2018`. En l'absence de point selle, un écart peut séparer leurs valeurs $\min\max$ et $\max\min$. Même lorsqu'un point selle existe, effectuer simultanément des pas de descente de gradient sur la variable minimisante et des pas de montée sur la variable maximisante peut échouer à converger : pour le simple objectif bilinéaire $xy$, dont le point selle est l'origine, la descente-montée simultanée s'éloigne en spirale pour tout pas strictement positif (exercice :exref:`ex_mdl-lagrangian-duality-descent-ascent`).

<!--en:d3317854-->
## Les multiplicateurs comme prix

<!--en:235d3159-->
Que vaut une contrainte ? Dans le problème d'écrêtage, si nous agrandissons légèrement le disque unité, de combien pouvons-nous nous rapprocher de $\mathbf{x}_0$ ? Le multiplicateur de Lagrange optimal répond directement à cette question. Mieux encore, ce même argument de sensibilité révèle que, pour une perte convexe, la décroissance des poids et une contrainte de norme sur les poids décrivent exactement la même famille de solutions.

<!--en:1ef82dda-->
### Prix fictifs

<!--en:97163e32-->
Pour mesurer la valeur de chaque contrainte, perturbons son second membre et suivons la variation de l'objectif optimal. Pour des vecteurs de perturbation $\mathbf{u} \in \mathbb{R}^m$ et $\mathbf{v} \in \mathbb{R}^p$, définissons la valeur optimale perturbée

<!--en:bf4ceac2-->
En $(\mathbf{0}, \mathbf{0})$, nous retrouvons l'optimum initial $p^\star(\mathbf{0}, \mathbf{0})$, tandis que choisir $u_i > 0$ relâche la $i$-ème contrainte d'inégalité. Nous avons déjà rencontré cette fonction géométriquement : pour une unique contrainte d'inégalité, $p^\star(u)$ est la plus basse ordonnée $t$ atteinte par l'ensemble $\mathcal{A}$ de la :numref:`fig_mdl-opt-primal-dual-gap` à l'abscisse $u$. La frontière inférieure de $\mathcal{A}$ est le graphe de $p^\star(u)$, et la droite d'appui de pente $-\lambda^\star$ demeure partout en dessous. La proposition suivante étend cette inégalité géométrique à un nombre quelconque de contraintes.

<!--en:c38c6829-->
**Proposition (les multiplicateurs sont des prix fictifs).** *Supposons que la dualité forte ait lieu avec un optimum dual $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Alors, pour tous $\mathbf{u}$ et $\mathbf{v}$,*

<!--en:84e66b9f-->
*et si $p^\star$ est différentiable en $(\mathbf{0}, \mathbf{0})$, alors $\nabla_{\mathbf{u}} p^\star = -\boldsymbol{\lambda}^\star$ et $\nabla_{\mathbf{v}} p^\star = -\boldsymbol{\nu}^\star$ en ce point.*

<!--en:278a6978-->
**Démonstration.** Soit $\mathbf{x}$ un point quelconque réalisable pour le problème perturbé, c'est-à-dire vérifiant $g_i(\mathbf{x}) \le u_i$ et $h_j(\mathbf{x}) = v_j$. En utilisant la dualité forte, la définition de $q$ comme infimum, la positivité $\lambda_i^\star \ge 0$ et les contraintes perturbées, nous obtenons

<!--en:c4a5b3e5-->
Prendre l'infimum sur tous les $\mathbf{x}$ réalisables pour le problème perturbé donne l':eqref:`eq_mdl-opt-shadow-price`. Si $p^\star$ est différentiable à l'origine, la fonction positive ou nulle $p^\star(\mathbf{u}, \mathbf{v}) - p^\star(\mathbf{0}, \mathbf{0}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$ atteint son minimum global $0$ en $(\mathbf{0}, \mathbf{0})$, de sorte que son gradient doit s'y annuler. $\blacksquare$

<!--en:1ef9ea18-->
Le multiplicateur optimal $\lambda_i^\star$ est appelé le **prix fictif** (shadow price) de la contrainte $i$ : il mesure le rythme auquel la valeur optimale s'améliore lorsqu'on relâche cette contrainte. Remarquez que l':eqref:`eq_mdl-opt-shadow-price` est globale et vaut pour des perturbations de *toute* amplitude. Relâcher la contrainte $i$ de $u_i > 0$ peut abaisser la valeur optimale d'au plus $\lambda_i^\star u_i$, tandis que la resserrer de la même quantité relève la valeur optimale d'au moins $\lambda_i^\star u_i$ ; au premier ordre, lorsque $p^\star$ est différentiable, la variation vaut $-\lambda_i^\star u_i$. Une contrainte inactive vérifie $\lambda_i^\star = 0$ par complémentarité des écarts, conformément à l'intuition : desserrer une contrainte qui ne sature pas ne peut pas améliorer l'optimum.

<!--en:92c79868-->
Vérifions cela sur le problème d'écrêtage. Relâcher $g(\mathbf{x}) \le 0$ en $g(\mathbf{x}) \le u$ agrandit le disque au rayon $r = \sqrt{1 + 2u}$, donnant $p^\star(u) = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$ – la frontière inférieure de $\mathcal{A}$ calculée plus haut – dont la dérivée en $u = 0$ vaut bien $-4 = -\lambda^\star$. Si nous relâchons la contrainte de $u = \tfrac12$ (un disque de rayon $\sqrt2$), le nouvel optimum vaut $p^\star(\tfrac12) = \tfrac12(5 - \sqrt2)^2 \approx 6.43$, nettement au-dessus de la borne inférieure globale $8 - 4 \cdot \tfrac12 = 6$ garantie par l':eqref:`eq_mdl-opt-shadow-price`.

<!--en:b2f67a97-->
Une subtilité mérite d'être gardée à l'esprit : un multiplicateur dépend de la mise à l'échelle choisie pour la contrainte. Ici, $\lambda^\star = 4$ tarife $u$, qui représente *la moitié* du carré du rayon, et non le rayon $r$ lui-même. Par unité de rayon, la règle de dérivation en chaîne donne $\mathrm{d}p^\star / \mathrm{d}r = -(5 - r)$, soit $r$ fois la dérivée par rapport à $u$, ce qui ne coïncide avec $-\lambda^\star$ que parce que $r = 1$. Changer l'échelle d'une contrainte modifie son multiplicateur en proportion inverse : écrire $\|\mathbf{x}\|^2 - 1 \le 0$ sans le facteur $\tfrac12$ diviserait le multiplicateur par deux, le ramenant à $2$.

<!--en:3a522141-->
Le problème du point le plus proche de la :numref:`subsec_mdl-closest-point` illustre le cas d'une contrainte d'égalité. Le minimum de $\tfrac12\|\mathbf{x}\|^2$ sur l'hyperplan $\mathbf{a}^\top\mathbf{x} = b$ y vaut $p^\star(b) = b^2 / (2\|\mathbf{a}\|^2)$, et $\partial p^\star / \partial b = -\nu^\star$ n'est autre que l':eqref:`eq_mdl-opt-shadow-price` appliquée à la perturbation $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = v$, qui décale l'hyperplan en $b + v$. Cela explique la hausse de $0.02 = 0.2 \cdot 0.1$ observée numériquement dans cette section-là.

<!--en:cb335928-->
### Décroissance des poids et contraintes de norme

<!--en:7c9c65b7-->
En apprentissage profond, nous contrôlons couramment la complexité d'un modèle soit en ajoutant une décroissance des poids (:numref:`sec_weight_decay`) à une perte d'entraînement $\ell(\mathbf{w})$, soit en imposant une contrainte stricte sur la norme des poids. Avec la convention de l'ouvrage, ces deux problèmes s'écrivent

<!--en:4688b0a2-->
En un point stationnaire du problème pénalisé, $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$. Pour le problème sous contrainte, introduire un multiplicateur $\lambda \ge 0$ associé à $g(\mathbf{w}) = \tfrac12\|\mathbf{w}\|^2 - \tfrac12 r^2$ produit la condition de stationnarité KKT $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ : très exactement la même équation, où le coefficient de décroissance des poids joue le rôle du multiplicateur de Lagrange.

<!--en:450b5476-->
Lorsque la perte $\ell$ est *convexe*, cette équivalence fonctionne dans les deux sens. De la pénalité vers la contrainte, soit $\mathbf{w}_\lambda$ un minimiseur de l'objectif pénalisé et fixons le budget de norme à $r = \|\mathbf{w}_\lambda\|$. Alors $\mathbf{w}_\lambda$ est réalisable, la contrainte est active (ce qui assure la complémentarité des écarts) et la stationnarité KKT est automatiquement vérifiée. Comme les conditions KKT sont suffisantes pour les problèmes convexes (:numref:`subsec_mdl-kkt-conditions`), $\mathbf{w}_\lambda$ résout le problème sous contrainte.

<!--en:bce1c70c-->
De la contrainte vers la pénalité, prenons un budget quelconque $r > 0$. L'origine $\mathbf{w} = \mathbf{0}$ est strictement réalisable, de sorte que la condition de Slater est satisfaite. Si le minimum sous contrainte est atteint en $\mathbf{w}^\star$, la nécessité des conditions KKT fournit un multiplicateur $\lambda^\star(r) \ge 0$, et $\mathbf{w}^\star$ minimise l'objectif pénalisé convexe $\ell(\mathbf{w}) + \tfrac{\lambda^\star}{2}\|\mathbf{w}\|^2$. Dès que $\lambda^\star > 0$, le terme quadratique rend cet objectif strictement convexe, si bien que $\mathbf{w}^\star$ en est l'unique minimiseur ; lorsque le budget est inactif, $\lambda^\star = 0$ et le problème pénalisé se réduit à la minimisation non régularisée. D'après la proposition sur les prix fictifs, $\lambda^\star(r) = -\partial p^\star / \partial(\tfrac12 r^2)$ : le coefficient de décroissance des poids représente la réduction marginale de la perte d'entraînement par unité de demi-carré de la norme.

<!--en:325d14fc-->
En réalité, aucun des deux sens ne dépend spécifiquement de la norme $\ell_2$. Remplaçons $\tfrac12\|\mathbf{w}\|^2$ par n'importe quelle pénalité convexe $\Omega(\mathbf{w})$, telle que la norme $\ell_1$ $\|\mathbf{w}\|_1$ employée dans le lasso (:numref:`subsec_mdl-proximal-operators`). Tout minimiseur $\mathbf{w}_\lambda$ de $\ell + \lambda\Omega$ résout le problème sous contrainte de budget $\Omega(\mathbf{w}) \le \Omega(\mathbf{w}_\lambda)$, puisque tout $\mathbf{w}$ respectant ce budget vérifie $\ell(\mathbf{w}) \ge \ell(\mathbf{w}_\lambda) + \lambda\,(\Omega(\mathbf{w}_\lambda) - \Omega(\mathbf{w})) \ge \ell(\mathbf{w}_\lambda)$. Réciproquement, pour $\ell$ convexe et tout budget strictement supérieur à $\inf \Omega$, la condition de Slater est vérifiée, et la proposition sur le point selle garantit que tout minimiseur sous contrainte minimise également $\ell + \lambda^\star\Omega$.

<!--en:b0e393c0-->
La convexité de $\ell$ demeure toutefois indispensable à l'équivalence complète. Pour une perte non convexe, un point stationnaire du problème pénalisé reste un point KKT du problème sous contrainte associé, mais les ensembles de solutions globales peuvent différer, et certains budgets de norme peuvent n'être atteints pour *aucun* poids de pénalité $\lambda$ (exercice :exref:`ex_mdl-lagrangian-duality-penalty-nonconvex`).

<!--en:96d1aa2c-->
Signalons au passage une troisième interprétation de ce même terme quadratique. Pour une perte quadratique avec variance de bruit $\sigma^2$ et loi a priori gaussienne isotrope $\mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$ sur les poids, la pénalité $\tfrac\lambda2\|\mathbf{w}\|^2$ avec $\lambda = \sigma^2/\tau^2$ correspond à l'opposé de la log-densité a priori, à une constante additive et un facteur d'échelle global près (:numref:`sec_mdl-maximum_likelihood`). Un même nombre $\lambda$ peut ainsi se lire de trois manières : comme coefficient de décroissance des poids, comme multiplicateur de Lagrange d'un budget de norme, et comme rapport entre la variance du bruit et la variance a priori.

<!--en:16d30b1e-->
Vérifions numériquement cette équivalence. Pour la perte des moindres carrés convexe $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2$ sur des données aléatoires, nous résolvons le problème pénalisé sous forme fermée via $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$, posons $r = \|\mathbf{w}_\lambda\|$, puis résolvons le problème sous contrainte par descente de gradient projetée avec le pas $1/\lambda_{\max}(\mathbf{A}^\top\mathbf{A})$, en projetant sur la boule de rayon $r$ par écrêtage. Le solveur sous contrainte retrouve-t-il les mêmes poids, et le multiplicateur calculé à partir de la stationnarité – en prenant le produit scalaire de $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ avec $\mathbf{w}$ pour obtenir $\lambda = -\mathbf{w}^\top\nabla\ell(\mathbf{w}) / r^2$ – coïncide-t-il avec $\lambda$ ?

<!--en:ba5f24c4-->
Sur chaque ligne, la solution sous contrainte coïncide avec la solution pénalisée à la précision machine près, et le multiplicateur reconstruit par stationnarité correspond à $\lambda$ sur les six décimales affichées (les budgets exacts $r$ varient selon le tirage aléatoire). Pénalité et contrainte ne sont que deux paramétrisations du même chemin de solutions, le multiplicateur de Lagrange assurant la traduction de l'une à l'autre.

<!--en:1a6399a9-->
## La conjuguée convexe

<!--en:483b3ac5-->
Évaluer la fonction duale $q$ demande normalement de résoudre une nouvelle minimisation sans contrainte pour chaque choix des multiplicateurs. Lorsque les contraintes sont linéaires, cependant, nous pouvons factoriser le calcul commun et effectuer cette minimisation une fois pour toutes. Pour des contraintes $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$, le lagrangien vaut $f(\mathbf{x}) + \boldsymbol{\lambda}^\top(\mathbf{A}\mathbf{x} - \mathbf{b})$, d'où

<!--en:a119b51f-->
Remarquez que l'infimum ne dépend que de $f$ et de l'unique vecteur $\mathbf{A}^\top\boldsymbol{\lambda}$, et non de $\mathbf{A}$ ou de $\mathbf{b}$ séparément. Si nous calculons, une fois pour chaque objectif usuel $f$, la valeur de $\inf_{\mathbf{x}} [f(\mathbf{x}) - \mathbf{y}^\top\mathbf{x}]$ en fonction de $\mathbf{y}$, alors le dual de *tout* problème à contraintes linéaires ayant $f$ pour objectif se lit directement dans une table de correspondance. Cette table est la conjuguée convexe.

<!--en:9e0ca218-->
### Droites d'appui

<!--en:7ffc00d6-->
Commençons en dimension un avec $f(x) = \tfrac12 x^2$ et choisissons une pente $y = 2$. Quelles droites $t = 2x + c$ de pente $2$ restent partout sur ou sous la parabole ? Il faut $2x + c \le \tfrac12 x^2$ pour tout $x$, soit $c \le \min_x (\tfrac12 x^2 - 2x) = -2$, minimum atteint en $x = 2$. La plus haute de ces droites, $t = 2x - 2$, est tangente à la parabole en $(2, 2)$, où $f'(2) = 2$. Abaisser une droite de pente $2$ jusqu'à ce qu'elle touche le graphe place son ordonnée à l'origine en $-2$, et le nombre $\max_x (2x - \tfrac12 x^2) = 2$ est l'opposé de cette ordonnée à l'origine, comme l'illustre la :numref:`fig_mdl-opt-conjugate-intercept`(a).

<!--en:f906f08d-->
![La conjuguée convexe vue par ses droites d'appui. (a) Pour $f(x)=\tfrac12x^2$ et la pente $2$, abaisser la droite en tirets de pente $2$ jusqu'à toucher le graphe conduit au point de contact $x=2$ d'ordonnée à l'origine $-2$, d'où $f^*(2)=2$. (b) Pour $f(x)=|x|$, une droite de pente $\tfrac12$ soutient le graphe à l'origine avec une ordonnée à l'origine égale à $0$, tandis qu'une droite de pente $2$ monte plus vite que $|x|$ quelle que soit son ordonnée à l'origine, donnant $f^*(\tfrac12)=0$ et $f^*(2)=+\infty$. La conjuguée est donc finie exactement pour les pentes qui admettent une droite d'appui sous le graphe.](../img/mdl-opt-conjugate-intercept.svg)

<!--en:4d2a6fe7-->
La **conjuguée convexe** (aussi appelée transformée de Fenchel–Legendre) d'une fonction $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ consigne cet opposé de l'ordonnée à l'origine pour tout vecteur de pente $\mathbf{y}$ (nous employons l'astérisque $*$ pour les conjuguées et l'étoile $\star$ pour les optimums) :

<!--en:ff5caa31-->
En termes géométriques, $f^*(\mathbf{y})$ est l'opposé de l'ordonnée à l'origine de la plus haute fonction affine de pente $\mathbf{y}$ située partout sous le graphe de $f$. Plutôt que de décrire $f$ par ses valeurs ponctuelles, la conjuguée décrit $f$ par sa famille de droites d'appui. Pour $f(x) = \tfrac12 x^2$ et toute pente $y$, le supremum est atteint en $x = y$, ce qui donne $f^*(y) = \tfrac12 y^2$ : cette forme quadratique est sa propre conjuguée.

<!--en:a533e28a-->
Autoriser $f$ à prendre la valeur $+\infty$ offre un moyen commode d'encoder un domaine restreint : les points où $f(\mathbf{x}) = +\infty$ ne contribuent jamais au supremum, et la convexité d'une telle fonction à valeurs étendues signifie simplement la convexité de son épigraphe.

<!--en:2b703676-->
Le supremum lui-même peut aussi valoir $+\infty$. Prenons $f(x) = |x|$ et la pente $y = 2$. Pour $x > 0$, la quantité $2x - |x| = x$ croît sans borne : aucune droite de pente $2$ ne peut rester sous le graphe en V, si basse que soit son ordonnée à l'origine. Dès que $|y| \le 1$, en revanche, $yx - |x| \le 0$ avec égalité en $x = 0$, de sorte que la droite de pente $y$ passant par l'origine soutient le graphe. Par suite, $f^*(y) = 0$ pour $|y| \le 1$ et $f^*(y) = +\infty$ sinon (:numref:`fig_mdl-opt-conjugate-intercept`(b)). Autrement dit, la conjuguée de la valeur absolue est la *fonction indicatrice* de l'intervalle $[-1, 1]$, c'est-à-dire la fonction égale à $0$ sur l'ensemble et égale à $+\infty$ en dehors.

<!--en:a5ea470b-->
Deux propriétés immédiates découlent directement de l':eqref:`eq_mdl-opt-conjugate`. Premièrement, $f^*$ est *toujours* convexe, que $f$ le soit ou non. Pour chaque $\mathbf{x}$ fixé, l'expression $\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ est affine en $\mathbf{y}$, et le supremum ponctuel de fonctions affines est convexe car son épigraphe est l'intersection des demi-espaces situés au-dessus d'elles (exact reflet de l'argument qui rendait $q$ concave).

<!--en:f61859de-->
Deuxièmement, comme $f^*(\mathbf{y})$ est le supremum pris sur tous les $\mathbf{x}$, nous avons $f^*(\mathbf{y}) \ge \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ pour tous $\mathbf{x}$ et $\mathbf{y}$. En réarrangeant les termes, nous obtenons l'**inégalité de Fenchel–Young**,

<!--en:42eae714-->
L'égalité a lieu si et seulement si $\mathbf{x}$ atteint le supremum dans l':eqref:`eq_mdl-opt-conjugate`. Lorsque $f$ est convexe et différentiable, cela se produit exactement lorsque $\mathbf{y} = \nabla f(\mathbf{x})$, puisque $\mathbf{x} \mapsto \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ est alors concave et atteint son maximum là où son gradient s'annule. La convexité est essentielle ici : le double puits non convexe $\phi_0(x) = (x^2 - 1)^2$ vérifie $\phi_0'(0) = 0$, alors que $\phi_0^*(0) = -\min \phi_0 = 0$ et $\phi_0(0) + \phi_0^*(0) = 1 > 0$, car $x = 0$ est un maximum local plutôt qu'un point où une droite horizontale soutient le graphe par en dessous. Pour la paire autoconjuguée $\tfrac12\|\mathbf{x}\|^2$, Fenchel–Young se réduit à l'inégalité familière $\mathbf{y}^\top\mathbf{x} \le \tfrac12\|\mathbf{x}\|^2 + \tfrac12\|\mathbf{y}\|^2$.

<!--en:acbc5454-->
Le passage à la conjuguée fait-il perdre de l'information ? Pour toute fonction convexe $f$ qui est *propre* (jamais égale à $-\infty$ et non identiquement égale à $+\infty$) et *fermée* (son épigraphe est un ensemble fermé), ses droites d'appui déterminent entièrement son graphe, et prendre une seconde fois la conjuguée restitue $f$ : $f^{**} = f$ :cite:`Rockafellar.1970`. Lorsque $f$ est non convexe (et minorée par au moins une fonction affine), $f^{**}$ est la plus grande fonction convexe fermée située sous $f$, c'est-à-dire son enveloppe convexe (exercice :exref:`ex_mdl-convexity-conjugate-pairs`d).

<!--en:95b3ffb0-->
Voici les quatre paires de conjuguées que nous utilisons dans cette section et ses exercices :

<!--en:b2bb5740-->
- $\tfrac12\|\mathbf{x}\|^2$ et $\tfrac12\|\mathbf{y}\|^2$, la paire autoconjuguée ;

<!--en:81105514-->
- $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ et $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$ pour $\mathbf{A} \succ 0$ (supremum atteint en $\mathbf{x} = \mathbf{A}^{-1}\mathbf{y}$) ;

<!--en:157c6b6b-->
- $e^x$ et $y \log y - y$ pour $y > 0$, prenant la valeur $0$ en $y = 0$ et $+\infty$ pour $y < 0$ (atteint en $x = \log y$, de sorte que par exemple $f^*(1) = -1$ et $f^*(e) = 0$) ;

<!--en:9df6acd0-->
- $\lambda\|\mathbf{x}\|_1$ et l'indicatrice du pavé $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$, version vectorielle de la valeur absolue ci-dessus.

<!--en:59df5aa5-->
### Dual des problèmes à contraintes linéaires

<!--en:5a8221ce-->
Revenons à présent au problème à contraintes linéaires qui a motivé l'introduction de la conjuguée : minimiser $f(\mathbf{x})$ sous $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$. Extraire un signe moins de l'infimum le transforme directement en le supremum définissant $f^*$ :

<!--en:4184aaa8-->
Pour des contraintes d'égalité $\mathbf{A}\mathbf{x} = \mathbf{b}$, exactement les trois mêmes lignes donnent $q(\boldsymbol{\nu}) = -f^*(-\mathbf{A}^\top\boldsymbol{\nu}) - \mathbf{b}^\top\boldsymbol{\nu}$, avec $\boldsymbol{\nu}$ de signe quelconque. Remarquez que cela fournit une seconde explication de la concavité de $q$ : $f^*$ est convexe, son argument est linéaire en $\boldsymbol{\lambda}$, et le signe moins change la convexité en concavité.

<!--en:b2742340-->
Essayons l':eqref:`eq_mdl-opt-dual-conjugate` sur le plus petit exemple possible : trouver le point d'un demi-plan le plus proche de l'origine, $\min_{\mathbf{x}} \tfrac12\|\mathbf{x}\|^2$ sous la contrainte $\mathbf{a}^\top\mathbf{x} \le b$, avec $\mathbf{a} = (1, 2)$ et $b = -1$. Comme l'origine viole la contrainte ($\mathbf{a}^\top\mathbf{0} = 0 > -1$), la contrainte est nécessairement saturée à l'optimum. En injectant $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|^2$ et $\|\mathbf{a}\|^2 = 5$ dans l':eqref:`eq_mdl-opt-dual-conjugate`, la fonction duale s'obtient en une seule étape :

<!--en:53adc8f5-->
Poser $q'(\lambda) = 1 - 5\lambda = 0$ fournit $\lambda^\star = \tfrac15$ et $d^\star = \tfrac15 - \tfrac1{10} = \tfrac1{10}$. Le minimiseur du lagrangien en $\lambda^\star$ est le point qui réalise le supremum de la conjuguée, $\mathbf{x} = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$. On vérifie directement que $\mathbf{a}^\top\mathbf{x} = -1 = b$ et $f(\mathbf{x}) = \tfrac12(0.04 + 0.16) = \tfrac1{10} = d^\star$, de sorte que la dualité faible certifie l'optimalité de $\mathbf{x}$. On retrouve ainsi la formule de projection $(b / \|\mathbf{a}\|^2)\,\mathbf{a}$ de la :numref:`subsec_mdl-closest-point`, obtenue ici pour un autre hyperplan ; et là où le primal comptait deux variables, le dual n'en avait qu'une et s'est résolu en une ligne.

<!--en:28adf05c-->
### Log-somme-exp et entropie

<!--en:f28e32a3-->
Dans tout l'apprentissage profond, le softmax convertit des scores bruts en probabilités en prenant leur exponentielle puis en normalisant. Pourquoi des exponentielles, plutôt qu'une autre fonction strictement positive ? La conjuguée de la fonction log-somme-exp, $\mathrm{lse}(\mathbf{x}) = \log \sum_i e^{x_i}$, apporte une réponse nette. Notons $\Delta = \{\mathbf{p} : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$ le simplexe de probabilité et $H(\mathbf{p}) = -\sum_i p_i \log p_i$ l'entropie de Shannon.

<!--en:9985e750-->
Pour calculer $\mathrm{lse}^*(\mathbf{p}) = \sup_{\mathbf{x}} \bigl(\mathbf{p}^\top\mathbf{x} - \mathrm{lse}(\mathbf{x})\bigr)$, déterminons d'abord quand le supremum peut être fini. Si une coordonnée $p_i$ est strictement négative, faire tendre $x_i \to -\infty$ envoie $\mathbf{p}^\top\mathbf{x}$ vers $+\infty$ tandis que $\mathrm{lse}(\mathbf{x})$ reste borné, si bien que le supremum vaut $+\infty$. Si $\mathbf{1}^\top\mathbf{p} \neq 1$, translater toutes les coordonnées d'une même constante $\mathbf{x} = c\mathbf{1}$ donne $c(\mathbf{1}^\top\mathbf{p} - 1) - \log n$ (puisque $\mathrm{lse}(c\mathbf{1}) = c + \log n$), quantité qui diverge de nouveau lorsque $c \to \pm\infty$. Ainsi, $\mathrm{lse}^*(\mathbf{p})$ n'est finie que sur le simplexe de probabilité $\Delta$.

<!--en:4eea0f23-->
Pour $\mathbf{p}$ à l'intérieur de $\Delta$ (tous les $p_i > 0$), annuler le gradient par rapport à $\mathbf{x}$ donne $\mathrm{softmax}(\mathbf{x}) = \mathbf{p}$, équation résolue par $\mathbf{x} = \log\mathbf{p}$ (à une constante additive près), ce qui conduit à la valeur $\sum_i p_i \log p_i$. Si $\mathbf{p}$ se situe sur la frontière de $\Delta$ avec certains $p_i = 0$, aucun maximiseur fini n'existe car les sorties du softmax sont toujours strictement positives ; néanmoins, faire tendre ces coordonnées $x_i \to -\infty$ approche la même limite, de sorte que la formule se prolonge par continuité à tout $\Delta$ avec la convention usuelle $0 \log 0 = 0$. Comme $\mathrm{lse}$ est convexe et finie partout, $\mathrm{lse}^{**} = \mathrm{lse}$, ce qui donne la paire de conjuguées

<!--en:5a8c8d02-->
Lisons en toutes lettres la seconde ligne de l':eqref:`eq_mdl-opt-lse-entropy` : la fonction log-somme-exp est le maximum, sur toutes les lois de probabilité à $n$ issues, d'un score espéré $\mathbf{p}^\top\mathbf{x}$ augmenté d'un bonus d'entropie $H(\mathbf{p})$. Quelle distribution atteint ce maximum ? D'après le cas d'égalité de Fenchel–Young, c'est $\mathbf{p} = \nabla\mathrm{lse}(\mathbf{x})$, dont la $i$-ème coordonnée vaut $\partial\,\mathrm{lse}/\partial x_i = e^{x_i} / \sum_j e^{x_j}$, soit précisément le softmax (dont nous avons calculé la hessienne dans la :numref:`sec_mdl-convexity`). Autrement dit, parmi toutes les distributions atteignant un même score espéré $\mathbf{p}^\top\mathbf{x}$, le softmax est celle d'entropie maximale, retrouvant la caractérisation par maximum d'entropie de la :numref:`subsec_mdl-max-entropy-derivation` (et l'exercice :exref:`ex_mdl-lagrangian-duality-max-entropy` établit le softmax à partir de cette formulation sous contrainte). Sans le terme d'entropie, maximiser $\mathbf{p}^\top\mathbf{x}$ sur $\Delta$ concentre toute la masse sur $\arg\max_i x_i$ ; l'ajout de l'entropie adoucit cette sélection rigide en une loi de probabilité lisse. Exactement la même construction par conjugaison, appliquée à la fonction génératrice convexe d'une $f$-divergence, fournit les bornes variationnelles employées pour entraîner les $f$-GAN (:numref:`sec_mdl-f-gan-dual`).

<!--en:20a08b01-->
## Exemples traités

<!--en:320f6403-->
Étudions maintenant trois exemples qui mettent en lumière ce que révèle la dualité en pratique. Dans la machine à vecteurs de support, la complémentarité des écarts concentre la solution sur une poignée de points de données, tandis que le dual ne fait intervenir les données qu'à travers des produits scalaires. Dans le remplissage d'eau, le multiplicateur de Lagrange porte des unités physiques tangibles : un débit de communication par unité de puissance. Enfin, un problème non convexe en dimension un illustre l'écart de dualité strict que la convexité interdit.

<!--en:f15cda19-->
### Le dual de la machine à vecteurs de support

<!--en:c216616e-->
Étant donné des données d'entraînement linéairement séparables $(\mathbf{x}_i, y_i)$ d'étiquettes $y_i \in \{\pm 1\}$, la machine à vecteurs de support :cite:`Boser.Guyon.Vapnik.1992` cherche l'hyperplan séparateur $\mathbf{w}^\top\mathbf{x} + b = 0$ ayant la plus grande marge possible. Son problème primal s'écrit

<!--en:d5ee7aa7-->
Comme la distance d'un point $\mathbf{x}$ à l'hyperplan vaut $|\mathbf{w}^\top\mathbf{x} + b| / \|\mathbf{w}\|$ (:numref:`sec_mdl-geometry-linear-algebraic-ops`), les deux hyperplans de marge $\mathbf{w}^\top\mathbf{x} + b = \pm 1$ se situent à distance $1/\|\mathbf{w}\|$ de part et d'autre de la frontière de décision, soit à distance $2/\|\mathbf{w}\|$ l'un de l'autre. Minimiser $\tfrac12\|\mathbf{w}\|^2$ maximise donc la marge. Il s'agit d'un programme quadratique convexe comportant une inégalité affine par point d'entraînement. Les contraintes étant affines, la condition de Slater requiert seulement l'existence d'un point réalisable, que nous obtenons en remettant à l'échelle n'importe quel couple séparateur $(\mathbf{w}, b)$ jusqu'à ce que chaque point ait une marge au moins égale à $1$. La dualité forte est par conséquent garantie.

<!--en:e4ee6636-->
Introduisons un multiplicateur positif ou nul $\alpha_i \ge 0$ pour chaque contrainte et formons le lagrangien,

<!--en:df442b4c-->
Pour calculer la fonction duale $q(\boldsymbol{\alpha}) = \inf_{\mathbf{w}, b} \mathcal{L}$, observons d'abord que $\mathcal{L}$ est affine par rapport au biais non pénalisé $b$, de coefficient $-\sum_i \alpha_i y_i$. Si ce coefficient ne s'annule pas, faire tendre $b \to \pm\infty$ entraîne $\mathcal{L}$ vers $-\infty$, de sorte que $q(\boldsymbol{\alpha}) = -\infty$ dès que $\sum_i \alpha_i y_i \neq 0$. Nous voyons ici à l'œuvre le domaine effectif de l':eqref:`eq_mdl-opt-dual-function` : la condition de finitude $\sum_i \alpha_i y_i = 0$ devient une contrainte d'égalité explicite dans le dual. Sur ce domaine, le terme en $b$ disparaît, laissant une forme quadratique strictement convexe en $\mathbf{w}$ dont l'unique minimum est atteint là où $\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$ :

<!--en:1afe8d33-->
Ainsi, le vecteur de poids optimal est une combinaison linéaire des entrées d'entraînement, pondérée par leurs multiplicateurs. Réinjecter cette expression dans $\mathcal{L}$ fournit le **dual de la SVM** :

<!--en:8653be82-->
Deux conséquences frappantes s'ensuivent avant même de choisir un solveur. Premièrement, la complémentarité des écarts, $\alpha_i (1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)) = 0$, indique que tout point vérifiant $\alpha_i > 0$ satisfait nécessairement $y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$ et repose exactement sur l'un des hyperplans de marge. Ces points sont les **vecteurs de support**. Dans la :numref:`fig_mdl-opt-svm-margin`, ils ne peuvent figurer que parmi les quatre points entourés d'un anneau. Leurs contraintes sont actives et leurs normales équilibrent $\nabla f$, comme dans la :numref:`fig_mdl-opt-kkt-active-set`, tandis que tout point ayant $\alpha_i = 0$ disparaît complètement de $\mathbf{w}$. Deuxièmement, les entrées d'entraînement n'interviennent dans l':eqref:`eq_mdl-opt-svm-dual` qu'à travers les produits scalaires $\mathbf{x}_i^\top\mathbf{x}_j$. Remplacer ces produits scalaires par une fonction noyau $k(\mathbf{x}_i, \mathbf{x}_j)$ produit aussitôt un classifieur non linéaire, une structure que la formulation primale dissimule.

<!--en:191df6e3-->
![Séparation à marge maximale des huit points utilisés par la cellule de code ci-dessous. La droite pleine représente la frontière de décision $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = 0$ avec $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ et $b^\star = -\tfrac37$. Les droites en tirets sont les hyperplans de marge $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = \pm 1$, espacés de $2/\|\mathbf{w}^\star\|$. Seuls les quatre points cerclés, situés sur un hyperplan de marge, peuvent porter un multiplicateur $\alpha_i > 0$.](../img/mdl-opt-svm-margin.svg)

<!--en:8796a539-->
Remarquez que la contrainte d'égalité $\sum_i \alpha_i y_i = 0$ provient uniquement du fait que le biais non pénalisé $b$ laissait le lagrangien affine dans une direction. Pour garder un ensemble réalisable dual aussi simple que l'orthant positif (où la projection se contente de ramener à zéro les coordonnées strictement négatives), nous résolvons dans le code une variante très proche qui incorpore le biais aux poids : complétons chaque entrée par une caractéristique constante $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$, posons $\tilde{\mathbf{w}} = (\mathbf{w}, b)$, et minimisons $\tfrac12\|\tilde{\mathbf{w}}\|^2$ sous les contraintes $y_i \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}_i \ge 1$. Comme cette variante pénalise également $b$, sa frontière de décision peut différer légèrement de celle de l':eqref:`eq_mdl-opt-svm-primal` ; en contrepartie, son lagrangien est strictement convexe par rapport à toutes les variables primales, ce qui élimine la contrainte d'égalité. En posant $\mathbf{Q}_{ij} = y_i y_j \tilde{\mathbf{x}}_i^\top \tilde{\mathbf{x}}_j$, le dual devient

<!--en:b25ab82b-->
une forme quadratique concave sur l'orthant positif. Appliquer la montée de gradient projetée – la mise à jour de la :numref:`subsec_mdl-projected-gd` avec le signe du pas inversé – consiste à itérer $\boldsymbol{\alpha} \leftarrow \max(\mathbf{0},\, \boldsymbol{\alpha} + \eta\,(\mathbf{1} - \mathbf{Q}\boldsymbol{\alpha}))$ avec le pas sûr $\eta = 1/\lambda_{\max}(\mathbf{Q})$. Exécutons cette montée sur huit points du plan et vérifions trois prédictions : l'hyperplan reconstruit sépare-t-il les données, tous les multiplicateurs strictement positifs reposent-ils sur des points de marge $1$, et la valeur duale coïncide-t-elle avec la valeur primale ?

<!--en:9455b74d-->
Les trois prédictions se vérifient. Quatre multiplicateurs sont strictement positifs, et ce sont précisément ces quatre points qui se trouvent à la marge $1$ ; les quatre autres ont des marges comprises entre $1.29$ et $2.43$ avec $\alpha_i = 0$. Les chiffres affichés coïncident avec la solution exacte $\tilde{\mathbf{w}}^\star = (\tfrac47, \tfrac47, -\tfrac37)$ – c'est-à-dire $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ et $b^\star = -\tfrac37$ – avec $p^\star = d^\star = \tfrac{41}{98} \approx 0.418367$ et un écart de dualité proche de $10^{-16}$. (L'égalité des valeurs primale et duale découle aussi directement de l'identité $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ à l'optimum ; voir l'exercice :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`a.)

<!--en:130d0530-->
L'affichage met également en évidence une subtilité dans l'interprétation des solutions duales. Comme l'objectif primal $\tfrac12\|\tilde{\mathbf{w}}\|^2$ est strictement convexe, l'optimum primal $\tilde{\mathbf{w}}^\star$ est unique. L'optimum dual $\boldsymbol{\alpha}^\star$, en revanche, ne l'est *pas*. Ici, $\mathbf{Q} = \mathbf{G}\mathbf{G}^\top$, où $\mathbf{G}$ est la matrice $8 \times 3$ de lignes $y_i\tilde{\mathbf{x}}_i^\top$, de sorte que $\mathbf{Q}$ est de rang au plus $3$. Comme les quatre vecteurs de support correspondent à quatre vecteurs de $\mathbb{R}^3$, ils sont linéairement dépendants : il existe un vecteur non nul $\mathbf{d}$ porté par ces quatre indices tel que $\mathbf{G}^\top\mathbf{d} = \mathbf{0}$. Déplacer $\boldsymbol{\alpha}^\star$ le long de $\mathbf{d}$ laisse le terme quadratique inchangé (puisque $\mathbf{Q}\mathbf{d} = \mathbf{0}$) et ne modifie pas non plus le terme linéaire, car chaque vecteur de support est de marge $1$ : $\mathbf{1}^\top\mathbf{d} = \sum_i d_i\, y_i\tilde{\mathbf{w}}^{\star\top}\tilde{\mathbf{x}}_i = \tilde{\mathbf{w}}^{\star\top}\mathbf{G}^\top\mathbf{d} = 0$. Tout un segment de vecteurs de multiplicateurs est donc optimal, chacun donnant le même $\tilde{\mathbf{w}}^\star$ et la même valeur duale ; la montée projetée issue de $\mathbf{0}$ renvoie simplement un point particulier de ce segment. À chaque extrémité du segment, l'un des quatre points de marge $1$ vérifie même $\alpha_i = 0$ (exercice :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`c). Gardons à l'esprit que la complémentarité des écarts fonctionne dans un seul sens : $\alpha_i > 0$ garantit une marge égale à $1$, mais une marge égale à $1$ n'impose pas $\alpha_i > 0$.

<!--en:c48a714f-->
### Remplissage d'eau

<!--en:5b6754a6-->
Notre deuxième exemple traité possède à la fois une solution sous forme fermée et une interprétation physique mémorable. Supposons qu'un émetteur doive répartir un budget total de puissance $P$ entre $n$ canaux de communication indépendants. Le canal $i$ présente une puissance de bruit de fond $N_i > 0$, et lui allouer une puissance $P_i \ge 0$ procure un débit de transmission de $\log(1 + P_i / N_i)$ nats par utilisation :cite:`Cover.Thomas.1999`. (Cover et Thomas incluent un facteur $\tfrac12$ pour un canal gaussien réel, ce qui remet à l'échelle le multiplicateur de Lagrange ci-dessous sans modifier l'allocation optimale.) Pour maximiser le débit total, nous résolvons

<!--en:70620c6d-->
Maximiser la fonction concave $U$ équivaut à minimiser la fonction convexe $-U$ sous des contraintes affines. Comme il existe une allocation réalisable strictement positive, la condition de Slater est vérifiée, et les conditions KKT sont à la fois nécessaires et suffisantes. En introduisant un multiplicateur $\nu$ pour l'égalité de budget $\sum_i P_i - P = 0$ et des multiplicateurs $\lambda_i \ge 0$ pour les contraintes de positivité $-P_i \le 0$, la stationnarité du lagrangien de $-U$ s'écrit

<!--en:4e29a72a-->
Lisons maintenant les deux cas. Dès que le canal $i$ reçoit une puissance strictement positive ($P_i > 0$), la complémentarité des écarts impose $\lambda_i = 0$, d'où $N_i + P_i = 1/\nu$ : chaque canal actif aboutit exactement au même niveau total $1/\nu$. Dès que le canal $i$ ne reçoit aucune puissance ($P_i = 0$), la réalisabilité duale $\lambda_i = \nu - 1/N_i \ge 0$ exige $N_i \ge 1/\nu$. En notant $\theta = 1/\nu$ ce seuil commun, l'allocation optimale prend la forme compacte

<!--en:b5214aa9-->
C'est la règle classique du **remplissage d'eau**. Imaginez chaque canal comme un bassin dont le fond se situe à la hauteur $N_i$, et versez un volume d'eau $P$ dans cet ensemble de bassins. Comme l'illustre la :numref:`fig_mdl-opt-water-filling`, l'eau s'équilibre à un niveau de surface uniforme $\theta$, versant le plus de puissance dans les canaux les moins bruités et laissant complètement à sec tout bassin dont le fond dépasse $\theta$. Comme $\sum_i \max(\theta - N_i, 0)$ est continue, affine par morceaux, nulle pour $\theta \le \min_i N_i$ et strictement croissante pour $\theta > \min_i N_i$, tout budget $P > 0$ détermine un unique niveau d'eau $\theta$, que la dichotomie trouve sans effort. (La projection sur le simplexe de la :numref:`subsec_mdl-projected-gd` présente la même structure à seuil inversée : retrancher un niveau commun à chaque coordonnée puis écrêter à zéro.)

<!--en:b05e09bd-->
![Remplissage d'eau pour les planchers de bruit et le budget de la cellule de code ci-dessous : verser $P=3$ unités de puissance dans des bassins de fonds $N_i$ remplit les trois canaux les plus silencieux jusqu'au niveau commun $\theta=1/\nu^\star\approx1.43$, allouant $P_i^\star=\theta-N_i$ à chacun, tandis que les deux bassins dont le fond dépasse $\theta$ ne reçoivent rien, comme l'exige la complémentarité des écarts.](../img/mdl-opt-water-filling.svg)

<!--en:f6a6baeb-->
La proposition sur les prix fictifs confère à $\nu^\star$ une signification physique immédiate. Comme maximiser $U$ revient à minimiser $-U$, relâcher le budget de $P$ à $P + v$ fait varier $-U^\star$ au taux $-\nu^\star$, si bien que $\mathrm{d}U^\star / \mathrm{d}P = \nu^\star = 1/\theta$ : le multiplicateur optimal mesure le gain de débit de communication par unité de puissance supplémentaire. Calculons l'allocation par remplissage d'eau pour cinq canaux et confrontons cette prédiction de prix fictif à des différences finies évaluées en $P \pm 10^{-4}$.

<!--en:41b0307d-->
Le budget de puissance est respecté à la précision machine près, les trois canaux actifs atteignent tous le niveau commun $\theta = (3 + 0.1 + 0.4 + 0.8)/3 \approx 1.4333$, et les canaux bruités à $1.6$ et $2.5$ restent à sec, exactement comme l'impose la réalisabilité duale. De plus, le multiplicateur $\nu^\star = 1/\theta = 0.697674$ coïncide avec la sensibilité par différences finies $\mathrm{d}U^\star / \mathrm{d}P$ sur les six chiffres affichés.

<!--en:9e5deb0e-->
### Un écart de dualité explicite

<!--en:9c3ae3c3-->
La dualité faible vaut pour tout problème, mais pas la dualité forte. Un exemple non convexe en dimension un rend cet écart concret. Sur le domaine $\mathcal{D} = [0, 1]$, considérons

<!--en:5b958b5c-->
Comme $f(x) = -x^2$ est concave plutôt que convexe, le problème est non convexe. L'ensemble réalisable est $[0, \tfrac12]$, et le minimum est atteint à l'extrémité droite, $p^\star = f(\tfrac12) = -\tfrac14$. Nous ne dualisons que la contrainte $g(x) \le 0$, en conservant $\mathcal{D} = [0, 1]$ comme contrainte de domaine stricte afin que l'infimum dans l':eqref:`eq_mdl-opt-dual-function` porte sur $[0, 1]$ (la dualité faible s'applique sans changement). Pour tout $\lambda \ge 0$, le lagrangien $\mathcal{L}(x, \lambda) = -x^2 + \lambda(x - \tfrac12)$ est concave en $x$, de sorte que son minimum sur $[0, 1]$ est nécessairement atteint à l'une des deux extrémités : $\mathcal{L}(0, \lambda) = -\lambda/2$ ou $\mathcal{L}(1, \lambda) = \lambda/2 - 1$. Par conséquent,

<!--en:8f787b2a-->
qui est affine par morceaux et concave, comme garanti. Les deux droites se coupent en $\lambda^\star = 1$, où $d^\star = -\tfrac12 < -\tfrac14 = p^\star$ : un écart de dualité strict égal à $\tfrac14$. Traçons $q(\lambda)$ aux côtés de $p^\star$ pour comparer cette courbe duale non convexe au tracé d'écrêtage du début de la section.

<!--en:4f77df99-->
Contrairement à la courbe d'écrêtage, qui montait régulièrement jusqu'à toucher $p^\star$, cette courbe en tente culmine à $-\tfrac12$, un quart entier sous l'optimum primal. Remarquez qu'il existe bel et bien un point strictement réalisable – $x = \tfrac14$ appartient à l'intérieur de $\mathcal{D}$ avec $g(\tfrac14) = -\tfrac14 < 0$ – de sorte que l'écart provient entièrement du défaut de convexité, et non d'une défaillance de la condition de Slater. Si nous revenons au panneau (b) de la :numref:`fig_mdl-opt-primal-dual-gap`, la courbe image $\{(u, -(u + \tfrac12)^2) : u \in [-\tfrac12, \tfrac12]\}$ s'incurve vers le bas, si bien qu'aucune droite d'appui située sous $\mathcal{A}$ ne peut atteindre $(0, p^\star)$ ; la plus haute, de pente $-1$, ne certifie que $-\tfrac12$.

<!--en:95b911ce-->
Deux défis demeurent ouverts. Premièrement, pour un problème non convexe, le dual peut minorer l'optimum sans nécessairement l'atteindre. Deuxièmement, même lorsqu'un point selle existe, mettre à jour simultanément $\mathbf{x}$ et $\boldsymbol{\lambda}$ peut échouer à converger, une difficulté centrale de l'entraînement minimax. Bien que l'entraînement complet d'un réseau profond soit non convexe, nombre de ses briques élémentaires (projections, mises à jour écrêtées, ajustements de dernière couche et sous-problèmes convexes de région de confiance) sont convexes, et tout ce qui a été développé dans cette section s'y applique directement. Jusqu'ici, cependant, chaque calcul du chapitre supposait une arithmétique réelle exacte ; dans la section suivante, nous examinons ce qui se produit lorsque la précision finie en virgule flottante, plutôt que l'algorithme d'optimisation lui-même, dicte la réponse.

<!--en:30ac03ff-->
## Résumé

<!--en:859aafdf-->
Pour tout problème d'optimisation sous contraintes, la fonction duale de Lagrange $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ est concave et vérifie la dualité faible, $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$, de sorte que chaque choix de $\boldsymbol{\lambda} \succeq 0$ certifie une borne inférieure sur l'optimum primal. Lorsque le problème primal est convexe et vérifie la condition de Slater (existence d'un point strictement réalisable pour toutes les inégalités non affines), la dualité forte annule l'écart ($d^\star = p^\star$) et tout couple d'optimums primal-dual atteints forme un point selle du lagrangien. Pour des contraintes linéaires, le dual s'exprime à l'aide de la conjuguée convexe, $q(\boldsymbol{\lambda}) = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$, ce qui traduit directement des paires de conjuguées telles que log-somme-exp et opposé de l'entropie en formulations duales. Sous dualité forte, les multiplicateurs optimaux agissent comme des prix fictifs ($\lambda_i^\star = -\partial p^\star / \partial u_i$ et $\nu_j^\star = -\partial p^\star / \partial v_j$ partout où $p^\star$ est différentiable), ce qui explique pourquoi la décroissance des poids équivaut à une contrainte de norme pour les pertes convexes, pourquoi les multiplicateurs d'une SVM s'annulent hors des vecteurs de support, et pourquoi le multiplicateur $1/\theta$ du remplissage d'eau mesure un débit de communication par unité de puissance. En l'absence de convexité, un écart de dualité strict peut subsister, comme le montre la minimisation de $-x^2$ sur $[0, 1]$ sous la contrainte $x \le \tfrac12$.

<!--en:2294243a-->
## Exercices

<!--en:3cb5eba8-->
1. **Paires de conjuguées.** Calculez chaque conjuguée à partir de l':eqref:`eq_mdl-opt-conjugate`.
    1. $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ avec $\lambda > 0$.
    1. $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$ avec $\mathbf{A} \succ 0$. Qu'énonce l'inégalité de Fenchel–Young de l':eqref:`eq_mdl-opt-fenchel-young` pour cette paire ?
    1. La fonction softplus $f(t) = \log(1 + e^t)$ sur $\mathbb{R}$. L'entropie croisée binaire d'un logit $t$ par rapport à une étiquette souple $p \in [0, 1]$ vaut $\log(1 + e^t) - pt$. Utilisez l'inégalité de Fenchel–Young pour montrer qu'elle est supérieure ou égale à l'entropie binaire $H(p) = -p\log p - (1-p)\log(1-p)$, avec égalité exactement lorsque $p = 1/(1 + e^{-t})$, la sigmoïde de $t$. Écrivez la différence sous la forme d'une divergence KL.
    1. Le double puits $\phi_0(x) = (x^2 - 1)^2$ de la :numref:`subsec_mdl-recognizing-convexity` (la fonction $\phi$ de cette section sans son inclinaison $x/2$) n'est pas convexe. Déterminez son enveloppe convexe $\phi_0^{**}$ ainsi que l'ensemble sur lequel $\phi_0^{**} < \phi_0$.

   *Adapté de Boyd et Vandenberghe, [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/), exemples 3,22 et 3,26.*
   :exlabel:`ex_mdl-convexity-conjugate-pairs`

<!--en:9843fc77-->
1. **Maximum d'entropie et température.** L'entropie d'un vecteur de probabilité $\mathbf{p} \in \mathbb{R}^n$ est $H(\mathbf{p}) = -\sum_i p_i \log p_i$. Cet exercice établit le softmax à partir de la formulation sous contraintes.
    1. Maximisez $H$ sous la contrainte $\sum_i p_i = 1$ à l'aide d'un seul multiplicateur de Lagrange, en ignorant les contraintes de signe $p_i \ge 0$. Montrez que l'unique point stationnaire est la loi uniforme. Pourquoi ignorer les contraintes de signe ne modifie-t-il pas la réponse ?
    1. Fixez des scores $s_1, \ldots, s_n$, non tous égaux, ainsi qu'une cible $\bar s$ strictement comprise entre $\min_i s_i$ et $\max_i s_i$, puis ajoutez la contrainte $\sum_i p_i s_i = \bar s$. Montrez que le maximiseur est $\mathbf{p} = \mathrm{softmax}(\beta\mathbf{s})$ pour un scalaire $\beta$ déterminé par le multiplicateur associé à la contrainte de score. Montrez que le score moyen sous $\mathrm{softmax}(\beta\mathbf{s})$ est strictement croissant en fonction de $\beta$, de sorte qu'un unique $\beta$ atteint la cible.
    1. Soit $H^\star(\bar s)$ l'entropie maximale. Montrez que $\mathrm{d}H^\star / \mathrm{d}\bar s = -\beta$, de sorte que le multiplicateur tarife la contrainte de score tout comme le multiplicateur de la :numref:`subsec_mdl-closest-point` tarife le décalage $b$. Pour quelles cibles $\bar s$ le paramètre $\beta$ est-il strictement négatif ? Que devient la température $1/\beta$ du softmax lorsque $\bar s$ s'approche de $\max_i s_i$ ?
   :exlabel:`ex_mdl-lagrangian-duality-max-entropy`

<!--en:86524813-->
1. **Un certificat dual pour la minimisation $\ell_1$.** La poursuite de base,

   $$\min_{\mathbf{x}}\; \|\mathbf{x}\|_1 \quad \textrm{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b},$$

   avec $\mathbf{A} \in \mathbb{R}^{m \times n}$ et $m < n$, sélectionne une solution parcimonieuse d'un système linéaire sous-déterminé. Ses contraintes étant affines, la condition de Slater ne requiert qu'un point réalisable et assure $d^\star = p^\star$ dès que le système admet une solution. La conjuguée de $\|\cdot\|_1$ est l'indicatrice du pavé $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le 1\}$.
    1. Utilisez la forme avec contraintes d'égalité de l':eqref:`eq_mdl-opt-dual-conjugate` pour montrer qu'après remplacement de $\boldsymbol{\nu}$ par $-\boldsymbol{\nu}$, le problème dual s'écrit $\max_{\boldsymbol{\nu}} \mathbf{b}^\top \boldsymbol{\nu}$ sous la contrainte $\|\mathbf{A}^\top \boldsymbol{\nu}\|_\infty \le 1$.
    1. Résolvez les deux problèmes à la main pour $\mathbf{A} = (1\;\; 2)$ et $b = 2$, et vérifiez que $d^\star = p^\star$.
    1. Soient $\mathbf{x}^\star$ et $\boldsymbol{\nu}^\star$ optimaux. Montrez que $x_i^\star = 0$ partout où $|(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i| < 1$, et que $(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i = \mathrm{sign}(x_i^\star)$ partout où $x_i^\star \neq 0$. On donne un candidat $\mathbf{x}$ vérifiant $\mathbf{A}\mathbf{x} = \mathbf{b}$. Quelles conditions un vecteur $\boldsymbol{\nu}$ doit-il satisfaire pour certifier l'optimalité de $\mathbf{x}$ sans résoudre le problème ?

<!--en:0d13d622-->
1. **Vecteurs de support et valeur duale.** Pour le dual de la SVM à biais incorporé de l':eqref:`eq_mdl-opt-svm-dual-folded`, soient $\boldsymbol{\alpha}^\star$ une solution optimale et $\tilde{\mathbf{w}}^\star = \sum_i \alpha_i^\star y_i \tilde{\mathbf{x}}_i$.
    1. Montrez que $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ en écrivant les conditions KKT du dual sur l'orthant positif. Déduisez-en que la valeur optimale duale égale la valeur primale $\tfrac12 \|\tilde{\mathbf{w}}^\star\|^2$.
    1. Montrez que supprimer un point d'entraînement vérifiant $\alpha_j^\star = 0$ laisse les multiplicateurs restants optimaux pour le problème réduit et ne modifie pas $\tilde{\mathbf{w}}^\star$. En validation croisée à un élément mis de côté, chacun des $n$ points est classé par la SVM entraînée sur les $n - 1$ autres points. Déduisez-en que le taux d'erreur de cette validation est au plus égal à la fraction des points vérifiant $\alpha_i^\star > 0$, et ce pour tout $\boldsymbol{\alpha}^\star$ optimal. Quel $\boldsymbol{\alpha}^\star$ optimal donne la meilleure borne ?
    1. [code] La matrice $\mathbf{Q}$ de la cellule SVM est de rang $3$. Soient $S$ l'ensemble des quatre indices tels que $\alpha_i^\star > 0$ et $\mathbf{G}_S$ les lignes correspondantes de `G`. Trouvez un vecteur non nul $\mathbf{d} \in \mathbb{R}^4$ vérifiant $\mathbf{G}_S^\top\mathbf{d} = \mathbf{0}$ (utilisez `np.linalg.svd` sur $\mathbf{G}_S^\top$), puis déplacez $\boldsymbol{\alpha}^\star_S + t\mathbf{d}$ dans chaque sens jusqu'à ce qu'une coordonnée s'annule. Vérifiez que les deux extrémités sont dual-réalisables, ont pour valeur duale $\tfrac{41}{98}$ et redonnent le même $\tilde{\mathbf{w}}^\star$. Quel point de marge $1$ vérifie $\alpha_i = 0$ à chaque extrémité ? Qu'est-ce que cela révèle sur le fait de lire la notion de « vecteur de support » directement sur les multiplicateurs ? (Vous devriez obtenir les extrémités $(0, 0.204, 0, 0, 0, 0.192, 0, 0.441)$ et $(0.204, 0, 0, 0, 0, 0.273, 0, 0.359)$.)
   :exlabel:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`

<!--en:f06790ef-->
1. [code] **Descente-montée de gradient.** ● Les méthodes primales-duales et l'entraînement des GAN mettent simultanément à jour la variable minimisante par descente de gradient et la variable maximisante par montée de gradient.
    1. Pour le jeu bilinéaire $\min_x \max_y\, xy$, dont le point selle est l'origine, écrivez la descente-montée simultanée, $x \leftarrow x - \eta y$ et $y \leftarrow y + \eta x$, sous forme d'application linéaire. Montrez que tout point initial non nul s'éloigne en spirale du point selle pour tout $\eta > 0$. Montrez que la version alternée, dans laquelle la mise à jour de $y$ utilise le nouveau $x$, est une application linéaire de déterminant $1$. Quel est le comportement de ses itérés pour $\eta < 2$ ?
    1. Exécutez la descente-montée simultanée sur le lagrangien $\mathcal{L}(\mathbf{x}, \nu) = \tfrac12\mathbf{x}^\top \mathbf{x} + \nu(\mathbf{a}^\top \mathbf{x} - b)$ du problème du point le plus proche de la :numref:`subsec_mdl-closest-point`, ici avec $\mathbf{a} = (1, 2)$, $b = 1$ et le point de départ $\mathbf{x} = \mathbf{0}$, $\nu = 0$. Déterminez les pas pour lesquels les itérés convergent vers $(\mathbf{x}^\star, \nu^\star)$. Établissez-les à partir des valeurs propres de la mise à jour agissant sur le couple $(\mathbf{a}^\top \mathbf{x} / \|\mathbf{a}\|, \nu)$ et sur les composantes de $\mathbf{x}$ orthogonales à $\mathbf{a}$.
    1. Ajoutez $\tfrac{\epsilon}{2} x^2$ avec $0 < \epsilon \le 2$ à l'objectif du jeu bilinéaire. Pour quels pas la descente-montée simultanée converge-t-elle désormais ? Quel terme du lagrangien de la question précédente joue le rôle de $\epsilon$ ?
   :exlabel:`ex_mdl-lagrangian-duality-descent-ascent`

<!--en:1194be41-->
1. [code] **Pénalité contre contrainte sans convexité.** ● Pour une perte convexe, la :numref:`subsec_mdl-weight-decay-duality` montre que la décroissance des poids et une contrainte de norme décrivent les mêmes solutions. Considérez à la place la perte unidimensionnelle non convexe $\ell(w) = (w - 1)^2 (w - 3)^2 - w$, dont les minimums locaux se situent près de $w = 1.16$ et $w = 3.11$.
    1. Sur une grille fine en $w$, calculez les minimiseurs pénalisés $w_\lambda = \mathrm{argmin}_w\, \ell(w) + \tfrac\lambda2 w^2$ pour $\lambda$ parcourant une grille logarithmique, ainsi que l'optimum sous contrainte $p^\star(r) = \min \{\ell(w) : w^2 \le r^2\}$ pour $r \in [0, 3.2]$. Superposez les points $(w_\lambda^2, \ell(w_\lambda))$ à la courbe $(r^2, p^\star(r))$. Quels budgets $r$ ne coïncident jamais avec la norme $|w_\lambda|$ d'un minimiseur pénalisé ?
    1. Montrez que $w_\lambda$ minimise $\ell(w) + \tfrac\lambda2 w^2$ si et seulement si la droite de pente $-\tfrac\lambda2$ passant par $(w_\lambda^2, \ell(w_\lambda))$ se situe sous tous les points de l'ensemble $\{(w^2, \ell(w)) : w \in \mathbb{R}\}$. À l'aide de ce résultat et de l'interprétation par droites d'appui de la :numref:`fig_mdl-opt-primal-dual-gap`, expliquez l'existence des budgets manquants.
    1. Choisissez un budget $r$ dans la plage manquante pour lequel la contrainte est active. Calculez le multiplicateur KKT $\lambda$ de la solution sous contrainte, la contrainte étant écrite $\tfrac12 w^2 \le \tfrac12 r^2$ comme dans le texte, et trouvez un point où l'objectif pénalisé associé à ce $\lambda$ prend une valeur strictement inférieure. Calculez l'écart de dualité $p^\star(r) - d^\star(r)$ du problème sous contrainte.
   :exlabel:`ex_mdl-lagrangian-duality-penalty-nonconvex`

<!--en:c7b7aec4-->
1. [extended] **Transport optimal entropique.** ●● Étant donné des vecteurs de probabilité $\mathbf{p} \in \mathbb{R}^n$ et $\mathbf{r} \in \mathbb{R}^m$ ainsi qu'une matrice de coûts $\mathbf{C} \in \mathbb{R}^{n \times m}$, le transport optimal cherche le plan le moins coûteux $\boldsymbol{\Gamma}$ qui déplace la masse $\mathbf{p}$ vers la masse $\mathbf{r}$,

   $$\mathrm{OT} = \min_{\boldsymbol{\Gamma} \ge 0}\; \sum_{i,j} C_{ij} \Gamma_{ij} \quad \textrm{subject to} \quad \boldsymbol{\Gamma} \mathbf{1} = \mathbf{p}, \;\; \boldsymbol{\Gamma}^\top \mathbf{1} = \mathbf{r},$$

   un programme linéaire à $nm$ variables. La régularisation entropique :cite:`Cuturi.2013` ajoute $\varepsilon \sum_{i,j} \Gamma_{ij} (\log \Gamma_{ij} - 1)$ à l'objectif, avec $\varepsilon > 0$ ; soit $\boldsymbol{\Gamma}_\varepsilon$ l'optimum régularisé. Sa résolution par itérations de Sinkhorn sert à comparer des distributions :cite:`Peyre.Cuturi.2019`.
    1. Formez le lagrangien avec les termes $\boldsymbol{\phi}^\top (\mathbf{p} - \boldsymbol{\Gamma} \mathbf{1}) + \boldsymbol{\psi}^\top (\mathbf{r} - \boldsymbol{\Gamma}^\top \mathbf{1})$ pour les contraintes marginales. Montrez que $\boldsymbol{\Gamma}_\varepsilon = \mathrm{diag}(\mathbf{u})\, \mathbf{K}\, \mathrm{diag}(\mathbf{v})$ avec $K_{ij} = e^{-C_{ij} / \varepsilon}$, $u_i = e^{\phi_i / \varepsilon}$ et $v_j = e^{\psi_j / \varepsilon}$. Pourquoi les contraintes de signe $\Gamma_{ij} \ge 0$ peuvent-elles être omises du lagrangien ?
    1. Montrez que la fonction duale vaut

       $$q(\boldsymbol{\phi}, \boldsymbol{\psi}) = \mathbf{p}^\top \boldsymbol{\phi} + \mathbf{r}^\top \boldsymbol{\psi} - \varepsilon \sum_{i,j} e^{(\phi_i + \psi_j - C_{ij}) / \varepsilon},$$

       et que sa maximisation exacte par rapport à $\boldsymbol{\phi}$ à $\boldsymbol{\psi}$ fixé donne la mise à jour de Sinkhorn $\mathbf{u} = \mathbf{p} / (\mathbf{K} \mathbf{v})$, terme à terme. Déduisez-en que l'algorithme de Sinkhorn est une montée par blocs de coordonnées sur une fonction concave et que sa valeur duale ne décroît jamais. Pourquoi chaque valeur duale est-elle une borne inférieure sur $\mathrm{OT}$ ?
    1. Posez $H(\boldsymbol{\Gamma}) = -\sum_{i,j} \Gamma_{ij} \log \Gamma_{ij}$, et admettez que tout plan réalisable vérifie $\max(H(\mathbf{p}), H(\mathbf{r})) \le H(\boldsymbol{\Gamma}) \le H(\mathbf{p}) + H(\mathbf{r})$. Montrez que $0 \le \sum_{i,j} C_{ij} (\boldsymbol{\Gamma}_\varepsilon)_{ij} - \mathrm{OT} \le \varepsilon \min(H(\mathbf{p}), H(\mathbf{r}))$.
    1. Supposez les coûts compris dans $[0, 1]$. En float64, $e^{-x}$ s'arrondit à zéro pour $x$ supérieur à environ $745$. Pour quelles valeurs de $\varepsilon$ certains coefficients de $\mathbf{K}$ peuvent-ils s'annuler, et qu'advient-il alors des mises à jour multiplicatives $\mathbf{u} = \mathbf{p} / (\mathbf{K}\mathbf{v})$ ? Expliquez pourquoi mettre à jour directement $\boldsymbol{\phi}$ et $\boldsymbol{\psi}$, en remplaçant les produits par $\mathbf{K}$ par un calcul de log-somme-exp, évite ce problème.
   :exlabel:`ex_mdl-lagrangian-duality-entropic-ot`

<!--en:35adf513-->
1. [code] **Le dual de la régression ridge.** Réécrivez $\min_{\mathbf{w}}\tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$, avec $\mathbf{A} \in \mathbb{R}^{n \times d}$, sous la forme $\min_{\mathbf{w}, \mathbf{z}}\tfrac12\|\mathbf{z}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$ sous la contrainte $\mathbf{A}\mathbf{w} - \mathbf{b} - \mathbf{z} = \mathbf{0}$, munie du multiplicateur $\boldsymbol{\alpha} \in \mathbb{R}^n$.
    1. Minimisez le lagrangien par rapport à $\mathbf{z}$ et $\mathbf{w}$ pour obtenir $\mathbf{z} = \boldsymbol{\alpha}$, $\mathbf{w} = -\mathbf{A}^\top\boldsymbol{\alpha}/\lambda$ et la fonction duale $q(\boldsymbol{\alpha}) = -\tfrac12\|\boldsymbol{\alpha}\|^2 - \tfrac1{2\lambda}\boldsymbol{\alpha}^\top\mathbf{A}\mathbf{A}^\top\boldsymbol{\alpha} - \mathbf{b}^\top\boldsymbol{\alpha}$. Pourquoi la dualité forte a-t-elle lieu ?
    1. Maximisez $q$ pour obtenir $\boldsymbol{\alpha}^\star = -\lambda(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$ et $\mathbf{w}^\star = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$. Expliquez pourquoi la solution est une combinaison linéaire des lignes de $\mathbf{A}$, tout comme le vecteur de poids d'une SVM est une combinaison des points de données, et pourquoi les données n'interviennent qu'à travers $\mathbf{A}\mathbf{A}^\top$.
    1. Pour $n = 20$ exemples et $d = 50$ caractéristiques, vérifiez numériquement que la résolution primale $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ et la formule duale coïncident à environ $10^{-14}$ près, et que les valeurs primale et duale sont égales. Quelle résolution est la moins coûteuse lorsque $n \ll d$ ? Que donne le remplacement de $\mathbf{A}\mathbf{A}^\top$ par une matrice à noyau ?
   :exlabel:`ex_mdl-lagrangian-duality-ridge-dual`

<!--en:b81ac181-->
[Discussions](https://d2l.discourse.group/t/36860)

<!--en:5c6046df-->
Dualité<br>**Fonction duale de Lagrange · dualité faible et forte · condition de Slater · prix fictifs · conjuguées de Fenchel · SVM et remplissage d'eau**

<!--en:540d09bf-->
::: {.slide title="Certifier l'optimalité lorsque le gradient est non nul"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:0bb3660b-->
Soit un solveur itératif pour $\min_{\|\mathbf{x}\|_2 \le 1}\tfrac12\|\mathbf{x} - \mathbf{x}_0\|_2^2$ ($\mathbf{x}_0 = (3, 4)$) qui s'arrête au point réalisable $\mathbf{x} = (0.55, 0.835)$ avec $f(\mathbf{x}) = 8.01 \ge p^\star$ :

<!--en:f701a7a6-->
- **Échec des tests sans contrainte :** à l'optimum sous contrainte $\mathbf{x}^\star = (0.6, 0.8)$, $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$.

<!--en:3e61db22-->
- **Certificat dual par borne inférieure :** pour tout $\lambda \ge 0$, $\lambda g(\mathbf{x}) \le 0$ sur le disque, de sorte que minimiser $f(\mathbf{x}) + \lambda g(\mathbf{x})$ sur tout $\mathbb{R}^2$ certifie une borne inférieure rigoureuse $q(\lambda) \le p^\star$.

<!--en:f595dfb0-->
::: {.slide title="Incorporer les contraintes dans des bornes inférieures sans contrainte"}

<!--en:1ca48427-->
[Le problème dual]{.kicker}

<!--en:09442e20-->
Pour le problème d'écrêtage ($f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$, $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$, $\|\mathbf{x}_0\|^2 = 25$), soit $\lambda \ge 0$ fixé :

<!--en:b0f4da25-->
- **Minimisation sans contrainte sous forme fermée :** poser $\nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \lambda) = (\mathbf{x} - \mathbf{x}_0) + \lambda\mathbf{x} = \mathbf{0}$ donne l'unique minimiseur $\mathbf{x}(\lambda) = \frac{\mathbf{x}_0}{1 + \lambda}$.

<!--en:a6f7d250-->
- **Évaluation de la borne inférieure $q(\lambda) = \mathcal{L}(\mathbf{x}(\lambda), \lambda)$ :**
  $$q(\lambda) = \frac{25}{2}\frac{\lambda^2}{(1+\lambda)^2} + \frac{\lambda}{2}\left(\frac{25}{(1+\lambda)^2} - 1\right) = \frac{25}{2}\frac{\lambda}{1 + \lambda} - \frac{\lambda}{2}$$

<!--en:396871de-->
- **Borne inférieure la plus serrée :** poser $q'(\lambda) = \frac{25}{2(1+\lambda)^2} - \frac12 = 0$ sélectionne $\lambda^\star = 4$, où $q(4) = 10 - 2 = \mathbf{8 = p^\star}$, prouvant immédiatement que $8.01$ est à moins de $0.01$ de l'optimum.

<!--en:d8f6f97d-->
::: {.slide title="Visualiser la fonction duale sur le disque unité"}

<!--en:1ca48427-2-->
[Le problème dual]{.kicker}

<!--en:ef3dec2e-->
Tout $\lambda \ge 0$ fournit une borne inférieure valide $q(\lambda) \le p^\star = 8$ :

<!--en:b9addcaf-->
- Pour $\lambda < 4$, $\mathbf{x}(\lambda)$ se situe hors du disque ($g > 0$).

<!--en:4a46c5ed-->
- Pour $\lambda > 4$, $\mathbf{x}(\lambda)$ est attiré strictement à l'intérieur ($g < 0$).

<!--en:37b63ff7-->
- En $\lambda^\star = 4$, $\mathbf{x}(4) = (0.6, 0.8)$ tombe exactement sur le cercle frontière ($g = 0$).

<!--en:f521a4e5-->
::: {.slide title="La fonction duale de Lagrange est toujours concave"}

<!--en:1ca48427-3-->
[Le problème dual]{.kicker}

<!--en:0187b497-->
La **fonction duale de Lagrange** est l'infimum sans contrainte de $\mathcal{L}$ sur $\mathbf{x} \in \mathcal{D}$ :

<!--en:a91621ee-->
- **Concavité universelle :** pour chaque $\mathbf{x}$ fixé, $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ est affine en $(\boldsymbol{\lambda}, \boldsymbol{\nu})$. Comme un infimum ponctuel de fonctions affines est toujours concave, **$q$ est concave même lorsque le problème primal est non convexe**.

<!--en:488fad6a-->
::: {.slide title="Dualité faible et écart de dualité"}

<!--en:1ca48427-4-->
[Le problème dual]{.kicker}

<!--en:e15cea5a-->
Maximiser la fonction duale concave sur les multiplicateurs dual-réalisables ($\boldsymbol{\lambda} \succeq \mathbf{0}$) définit le **problème dual** convexe :

<!--en:875372b1-->
- **Démonstration en deux lignes de la dualité faible ($d^\star \le p^\star$) :** pour tout $\mathbf{x}$ primal-réalisable ($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$) et tout couple dual-réalisable $(\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu})$, chaque terme de pénalité vérifie $\lambda_i g_i(\mathbf{x}) \le 0$ et $\nu_j h_j(\mathbf{x}) = 0$ :
  $$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{z} \in \mathcal{D}}\mathcal{L}(\mathbf{z}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j h_j(\mathbf{x}) \le f(\mathbf{x})$$

<!--en:78108cda-->
- **Écart de dualité et certificats d'arrêt :** la différence positive ou nulle $p^\star - d^\star \ge 0$ est l'**écart de dualité**. Tout couple dual-réalisable $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ borne immédiatement la sous-optimalité de tout candidat primal-réalisable $\mathbf{x}$ via $f(\mathbf{x}) - p^\star \le f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$.

<!--en:f79c54ae-->
::: {.slide title="Condition de Slater et dualité forte"}

<!--en:ba03859a-->
[Dualité forte]{.kicker}

<!--en:e4ac947e-->
- **Condition de Slater ($\Rightarrow d^\star = p^\star$) :** si le problème primal est convexe ($f, g_i$ convexes, $h_j$ affines) et qu'il existe un point $\bar{\mathbf{x}} \in \mathrm{relint}(\mathcal{D})$ tel que $g_i(\bar{\mathbf{x}}) < 0$ (pour les $g_i$ non affines), $g_i(\bar{\mathbf{x}}) \le 0$ (pour les $g_i$ affines) et $h_j(\bar{\mathbf{x}}) = 0$, alors **la dualité forte a lieu ($d^\star = p^\star$)** et il existe des multiplicateurs duaux optimaux $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$.

<!--en:7a1b5090-->
- **Cas particulier affine :** lorsque toutes les inégalités sont linéaires ou affines (programmes linéaires, SVM), la simple réalisabilité suffit.

<!--en:142df958-->
::: {.slide title="Géométrie par droite d'appui de la dualité forte"}

<!--en:ba03859a-2-->
[Dualité forte]{.kicker}

<!--en:861c196b-->
Pour une unique inégalité $g(\mathbf{x}) \le 0$, on forme l'ensemble épigraphe des valeurs atteignables de la contrainte et de l'objectif :

<!--en:6a1a37d9-->
- **Visualisation de $p^\star$ et $q(\lambda)$ :** $p^\star$ est la plus basse ordonnée $t$ de $\mathcal{A}$ sur l'axe vertical $u = 0$. Évaluer $q(\lambda) = \inf_{(u,t)\in\mathcal{A}}(t + \lambda u)$ revient à pousser vers le haut, par en dessous, une droite de pente $-\lambda$ jusqu'à ce qu'elle vienne en appui sur $\mathcal{A}$ ; son ordonnée à l'origine en $u = 0$ vaut $q(\lambda)$.

<!--en:40b4247a-->
- **Rôle de la convexité et de Slater :** la convexité rend $\mathcal{A}$ convexe, assurant l'existence d'une droite d'appui en $(0, p^\star)$ ; le point de Slater $u = g(\bar{\mathbf{x}}) < 0$ empêche cette droite d'être verticale.

<!--en:0bc188e7-->
::: {.slide title="Points selles et permutation min–max"}

<!--en:ba03859a-3-->
[Dualité forte]{.kicker}

<!--en:ef6d22c8-->
Les optimums primal et dual correspondent aux deux ordres d'un jeu min–max sur $\mathcal{L}$ :

<!--en:11695b42-->
- **Équivalence au point selle :** $d^\star = p^\star$ avec optimums atteints a lieu si et seulement si $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ est un point selle ($\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$).

<!--en:369a91ec-->
- **Nécessité des conditions KKT :** minimiser par rapport à $\mathbf{x}$ donne $\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{0}$, et $d^\star = p^\star$ impose $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$.

<!--en:ed1deffa-->
::: {.slide title="Jeux min–max en apprentissage profond : GAN et robustesse"}

<!--en:ba03859a-4-->
[Dualité forte]{.kicker}

<!--en:5ccc136e-->
- **Reconstruction primale et réduction de dimension :** lorsque $f$ est strictement convexe, $\mathbf{x}^\star = \mathrm{argmin}_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ reconstruit la solution primale à partir du dual à $n$ variables (par exemple pour les SVM à noyau lorsque $n \ll d$).

<!--en:d5426d44-->
- **Instabilité rotationnelle des GAN et jeux antagonistes :** sur un jeu bilinéaire $\min_x\max_y xy$, la descente-montée de gradient simultanée multiplie le rayon par $\sqrt{1 + \eta^2} > 1$ à chaque pas, divergeant en spirale à moins d'être stabilisée par extragradient ou amortissement.

<!--en:55b6a930-->
::: {.slide title="Les multiplicateurs de Lagrange comme prix fictifs"}

<!--en:cdaeec6a-->
[Sensibilité et prix]{.kicker}

<!--en:50ad3a7f-->
De combien la valeur optimale s'améliore-t-elle si l'on relâche les contraintes en $g_i(\mathbf{x}) \le u_i$ et $h_j(\mathbf{x}) = v_j$ ? Soit $p^\star(\mathbf{u}, \mathbf{v})$ la valeur optimale perturbée :

<!--en:028e0d65-->
- **Borne inférieure globale de sensibilité :** sous dualité forte avec optimum dual $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, tout $\mathbf{x}$ réalisable pour $(\mathbf{u}, \mathbf{v})$ vérifie :
  $$p^\star(\mathbf{0}, \mathbf{0}) = q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) \le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$$
  Prendre l'infimum sur les $\mathbf{x}$ réalisables perturbés donne :
  $$p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$$

<!--en:2ee71d49-->
- **Prix fictif différentiel :** partout où $p^\star(\mathbf{u}, \mathbf{v})$ est différentiable en $(\mathbf{0}, \mathbf{0})$,
  $$\lambda_i^\star = -\frac{\partial p^\star}{\partial u_i}(\mathbf{0}, \mathbf{0}), \qquad \nu_j^\star = -\frac{\partial p^\star}{\partial v_j}(\mathbf{0}, \mathbf{0})$$

<!--en:da50e5fc-->
::: {.slide title="Équivalence entre décroissance des poids et budgets de norme"}

<!--en:cdaeec6a-2-->
[Sensibilité et prix]{.kicker}

<!--en:75e10d57-->
Pour une perte $\ell(\mathbf{w})$ convexe, ajouter une pénalité $\ell_2$ engendre le même chemin de solutions que contraindre les poids à une boule de norme :

<!--en:17c7c1c0-->
- **Stationnarité KKT identique :** les deux problèmes partagent $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$.

<!--en:99d55019-->
- **Correspondance bijective :** le minimiseur pénalisé $\mathbf{w}_\lambda$ résout le problème sur la boule de rayon $r = \|\mathbf{w}_\lambda\|_2$, et le multiplicateur associé à la boule vérifie $\lambda^\star = -\partial p^\star/\partial(\tfrac12 r^2)$.

<!--en:18ad2d61-->
::: {.slide title="Vérification numérique : pénalité et projection sur la boule"}

<!--en:cdaeec6a-3-->
[Sensibilité et prix]{.kicker}

<!--en:754fc022-->
Sur une perte des moindres carrés convexe $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$ ($30 \times 5$), la résolution sous forme fermée du problème ridge pénalisé pour $\lambda \in \{0.1, 1.0, 10.0\}$, suivie du choix $r = \|\mathbf{w}_\lambda\|_2$ et d'une descente de gradient projetée (PGD) sur la boule de rayon $r$, donne :

<!--en:2c96b715-->
- La PGD sur la boule de norme retrouve la solution pénalisée $\mathbf{w}_\lambda$ à la précision machine ($10^{-16}$), et le multiplicateur extrait de $-\mathbf{w}^\top\nabla\ell(\mathbf{w})/r^2$ coïncide avec $\lambda$ sur les six décimales affichées.

<!--en:96041f54-->
::: {.slide title="La conjuguée convexe de Fenchel : droites d'appui"}

<!--en:d2ab5ffe-->
[Conjuguées convexes]{.kicker}

<!--en:65a75c17-->
La **conjuguée convexe** (ou conjuguée de Fenchel) $f^*(\mathbf{y})$ code une fonction $f(\mathbf{x})$ par les ordonnées à l'origine de ses hyperplans d'appui de pente $\mathbf{y}$ :

<!--en:28214bb8-->
- **Toujours convexe et biconjugaison :** $f^*$ est un supremum ponctuel de fonctions affines de $\mathbf{y}$, donc toujours convexe. Si $f$ est propre, fermée et convexe, alors $f^{**} = f$.

<!--en:dd0b2ccc-->
- **Inégalité de Fenchel–Young ($\forall\,\mathbf{x}, \mathbf{y}$) :**
  $$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$$
  Pour $f$ convexe et différentiable, l'égalité a lieu si et seulement si $\mathbf{y} = \nabla f(\mathbf{x})$.

<!--en:6e5df341-->
::: {.slide title="Quatre paires essentielles de conjuguées de Fenchel"}

<!--en:d2ab5ffe-2-->
[Conjuguées convexes]{.kicker}

<!--en:1847b3ff-->
- **Formes quadratiques :** $\tfrac12\|\mathbf{x}\|_2^2$ est autoconjuguée ($\tfrac12\|\mathbf{y}\|_2^2$), et $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ ($\mathbf{A} \succ \mathbf{0}$) a pour conjuguée $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$.

<!--en:7af9ec43-->
- **Exponentielle $\leftrightarrow$ entropie :** $f(x) = e^x$ a pour conjuguée $f^*(y) = y\log y - y$ pour $y > 0$ (atteinte en $x^\star = \log y$).

<!--en:149fc90c-->
- **Pénalité $\ell_1$ $\leftrightarrow$ pavé $\ell_\infty$ :** $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ a pour conjuguée $I_{\{\|\mathbf{y}\|_\infty \le \lambda\}}(\mathbf{y})$.

<!--en:775bb9c9-->
::: {.slide title="Dual en une ligne des problèmes à contraintes linéaires"}

<!--en:d2ab5ffe-3-->
[Conjuguées convexes]{.kicker}

<!--en:61bf9ddb-->
Pour tout problème à contraintes linéaires $\min_{\mathbf{x}} f(\mathbf{x})$ sous $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ (ou $\mathbf{A}\mathbf{x} = \mathbf{b}$), la fonction duale $q(\boldsymbol{\lambda})$ s'exprime directement via la conjuguée de Fenchel $f^*$ :

<!--en:8760bba9-->
- **Exemple traité (point le plus proche dans un demi-plan) :** minimiser $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ sous la contrainte $\mathbf{a}^\top\mathbf{x} \le b$ avec $\mathbf{a} = (1, 2)$ ($\|\mathbf{a}\|^2 = 5$) et $b = -1$.

<!--en:8f97ead0-->
- **Dual en une ligne via $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|_2^2$ :**
  $$q(\lambda) = -f^*(-\lambda\mathbf{a}) - b\lambda = -\tfrac12\lambda^2\|\mathbf{a}\|_2^2 - b\lambda = \lambda - \tfrac52\lambda^2 \quad (\lambda \ge 0)$$

<!--en:742ac6eb-->
- Poser $q'(\lambda) = 1 - 5\lambda = 0$ donne $\lambda^\star = \tfrac15$, $d^\star = p^\star = \tfrac{1}{10}$, et l'optimum primal $\mathbf{x}^\star = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$.

<!--en:f59a4c1d-->
::: {.slide title="Log-somme-exp et opposé de l'entropie de Shannon"}

<!--en:d2ab5ffe-4-->
[Conjuguées convexes]{.kicker}

<!--en:c9be4cad-->
La conjuguée de Fenchel de $\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^n e^{x_i}$ est l'opposé de l'entropie de Shannon sur le simplexe de probabilité $\Delta$ :

<!--en:fd0dbf9d-->
- **Loi variationnelle biconjuguée ($\mathrm{lse}^{**} = \mathrm{lse}$) :** $\mathrm{lse}(\mathbf{x}) = \max_{\mathbf{p} \in \Delta}(\mathbf{p}^\top\mathbf{x} + H(\mathbf{p}))$, atteint de manière unique en $\mathbf{p}^\star = \mathrm{softmax}(\mathbf{x})$.

<!--en:8ef88646-->
::: {.slide title="Établir le dual d'une machine à vecteurs de support (SVM)"}

<!--en:158c57bf-->
[Duaux traités : SVM]{.kicker}

<!--en:f2f8fe4e-->
Pour des données linéairement séparables $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ avec $y_i \in \{\pm 1\}$, la SVM à marge rigide maximise la marge géométrique $2/\|\mathbf{w}\|_2$ en résolvant le programme quadratique convexe :

<!--en:57672f7c-->
- **Formation et minimisation du lagrangien ($\alpha_i \ge 0$) :**
  $$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\mathbf{w}\|_2^2 + \sum_{i=1}^n \alpha_i\big(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)$$
  1. **Minimiser en $b$ :** $\partial_b\mathcal{L} = -\sum_{i=1}^n \alpha_i y_i = 0$ (sans quoi $\inf_b \mathcal{L} = -\infty$).
  2. **Minimiser en $\mathbf{w}$ :** $\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{w} - \sum_{i=1}^n \alpha_i y_i \mathbf{x}_i = \mathbf{0} \implies \mathbf{w}^\star = \sum_{i=1}^n \alpha_i^\star y_i \mathbf{x}_i$.

<!--en:c1d32d3d-->
::: {.slide title="Vecteurs de support et astuce du noyau"}

<!--en:158c57bf-2-->
[Duaux traités : SVM]{.kicker}

<!--en:3b063b7b-->
Injecter $\mathbf{w}^\star = \sum_i \alpha_i^\star y_i \mathbf{x}_i$ et $\sum_i \alpha_i y_i = 0$ dans $\mathcal{L}$ fournit le **dual de la SVM** :

<!--en:3d50d0bf-->
- **Parcimonie des vecteurs de support :** par complémentarité des écarts, $\alpha_i^\star > 0$ uniquement pour les points actifs situés sur la marge $y_i(\mathbf{w}^{\star\top}\mathbf{x}_i + b^\star) = 1$.

<!--en:f780dc02-->
- **Astuce du noyau :** l'entraînement et la prédiction ne dépendent des $\mathbf{x}_i$ qu'à travers les produits scalaires $\mathbf{x}_i^\top\mathbf{x}_j \mapsto k(\mathbf{x}_i, \mathbf{x}_j)$.

<!--en:3207b5fb-->
::: {.slide title="Résoudre le dual de la SVM par montée de gradient projetée"}

<!--en:158c57bf-3-->
[Duaux traités : SVM]{.kicker}

<!--en:0ed65246-->
Incorporer le biais $b$ dans $\tilde{\mathbf{w}} = (\mathbf{w}, b)$ avec $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$ transforme le dual en $\max_{\boldsymbol{\alpha} \succeq \mathbf{0}}\big(\mathbf{1}^\top\boldsymbol{\alpha} - \tfrac12\boldsymbol{\alpha}^\top\mathbf{Q}\boldsymbol{\alpha}\big)$ sur l'orthant positif, résolu par montée de gradient projetée :

<!--en:b00c4e70-->
- Les $4$ multiplicateurs strictement positifs reposent à la marge $1.0000$, et $p^\star = d^\star = 41/98 \approx 0.418367$ avec un écart de $10^{-16}$.

<!--en:c10b61ee-->
::: {.slide title="Allocation de puissance par remplissage d'eau entre canaux"}

<!--en:bc8a5ac0-->
[Duaux traités : remplissage d'eau]{.kicker}

<!--en:c11bcb6d-->
Répartir une puissance totale $P > 0$ entre $n$ canaux de planchers de bruit $N_i > 0$ afin de maximiser la capacité totale de Shannon :

<!--en:c63d1530-->
- **Stationnarité KKT :** avec le multiplicateur $\nu$ sur $\sum_i P_i = P$ et $\lambda_i \ge 0$ sur $-P_i \le 0$ ($\lambda_i P_i = 0$), la stationnarité impose $\frac{1}{N_i + P_i} = \nu - \lambda_i$.

<!--en:d9cce500-->
- **Niveau d'eau uniforme $\theta = 1/\nu^\star$ :** les canaux actifs se remplissent jusqu'à $\theta$ ($P_i^\star = \max(\theta - N_i,\, 0)$), où $\theta$ résout :
  $$\sum_{i=1}^n \max(\theta - N_i,\, 0) = P$$

<!--en:142662f4-->
::: {.slide title="Vérifier le remplissage d'eau et son prix fictif"}

<!--en:bc8a5ac0-2-->
[Duaux traités : remplissage d'eau]{.kicker}

<!--en:325c41bb-->
Avec des planchers de bruit $\mathbf{N} = (0.1, 0.4, 0.8, 1.6, 2.5)$ et un budget total $P = 3.0$, la dichotomie détermine le niveau d'eau $\theta$ et vérifie que le multiplicateur de Lagrange $\nu^\star = 1/\theta$ égale la capacité marginale $\mathrm{d}U^\star / \mathrm{d}P$ :

<!--en:3292990f-->
- Les trois canaux les plus silencieux se remplissent jusqu'à $N_i + P_i^\star = \theta = 1.433333$, les deux canaux bruités ($N_i > \theta$) restent à sec ($P_4^\star = P_5^\star = 0$), et $\nu^\star = 1/\theta = 0.697674$ coïncide avec $\mathrm{d}U^\star/\mathrm{d}P$ à six chiffres.

<!--en:23951907-->
::: {.slide title="Quand la dualité forte échoue : un écart de dualité explicite"}

<!--en:87f9b99b-->
[Dualité non convexe]{.kicker}

<!--en:70c8d4fc-->
Pour voir pourquoi la convexité est indispensable à la dualité forte, on minimise l'objectif *concave* $f(x) = -x^2$ sur $\mathcal{D} = [0, 1]$ sous la contrainte $g(x) = x - \tfrac12 \le 0$ ($p^\star = f(\tfrac12) = -\tfrac14$) :

<!--en:e61145f4-->
- Bien que $x = 1/4$ soit strictement réalisable ($g(1/4) = -1/4 < 0$), la non-convexité laisse subsister un écart de dualité strict $p^\star - d^\star = 1/4$.

<!--en:72a18dda-->
::: {.slide title="Vérification des acquis : bornes duales, prix et niveaux d'eau"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:aad51b96-->
Questions de synthèse sur les certificats duaux, les prix fictifs et le remplissage d'eau :

<!--en:24bd50c0-->
1. Dans le problème d'écrêtage sur le disque ($p^\star = 8$), un solveur s'arrête en un point réalisable avec $f(\mathbf{x}) = 8.01$. Sans chercher $\lambda^\star = 4$, quelle borne de sous-optimalité certifie le multiplicateur non optimisé $\lambda = 3$ ($q(3) = 7.875$) ?

<!--en:fa0e6d78-->
2. L'écrêtage de $(3, 4)$ sur le disque unité ($\tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$) vérifie $p^\star(0) = 8$ avec pour multiplicateur optimal $\lambda^\star = 4$. Si l'on relâche la contrainte de $u = \tfrac12$ (agrandissant le disque au rayon $r = \sqrt{2}$), quelle borne inférieure sur $p^\star(\tfrac12)$ garantit le prix fictif, et comment se compare-t-elle à la vraie valeur $p^\star(\tfrac12)$ ?

<!--en:4a34f4e3-->
3. Dans le remplissage d'eau avec planchers de bruit $(0.1, 0.4, 0.8, 1.6, 2.5)$, comment calcule-t-on à la main le niveau d'eau exact $\theta = 1.433333$ pour $P = 3$ ?

<!--en:e41de942-->
**Réponses :** **(1)** La dualité faible garantit $p^\star \ge q(3) = 7.875$, certifiant immédiatement que $f(\mathbf{x}) - p^\star \le 8.01 - 7.875 = \mathbf{0.135}$. **(2)** La borne globale de sensibilité garantit $p^\star(\tfrac12) \ge p^\star(0) - \lambda^\star u = 8 - 4(\tfrac12) = \mathbf{6.00}$. Le nouvel optimum exact vaut $\tfrac12(5 - \sqrt{2})^2 \approx \mathbf{6.43} > 6.00$. **(3)** En supposant actifs les $3$ canaux les moins bruités, $\sum_{i=1}^3(\theta - N_i) = 3\theta - (0.1 + 0.4 + 0.8) = 3 \implies 3\theta = 4.3 \implies \theta = \mathbf{4.3/3 \approx 1.4333}$, résultat cohérent puisque $0.8 < 1.4333 < 1.6$.

<!--en:2c677b90-->
::: {.slide title="Résumé : dualité lagrangienne et conjuguées"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:ac4e390e-->
| Concept / Théorème | Énoncé mathématique | Hypothèses requises | Portée pratique |

<!--en:3f9e48a0-->
| **Duale de Lagrange $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$** | $\inf_{\mathbf{x} \in \mathcal{D}}\big(f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})\big)$ | Aucune | Toujours concave en $(\boldsymbol{\lambda}, \boldsymbol{\nu})$, même si le primal est non convexe |

<!--en:8503bd9b-->
| **Dualité faible** | $d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$ | Aucune | Tout couple dual-réalisable $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ certifie une borne inférieure sur $p^\star$ |

<!--en:32eadba3-->
| **Dualité forte (Slater)** | $d^\star = p^\star$ et point selle de $\mathcal{L}$ | Primal convexe + point intérieur strict $\bar{\mathbf{x}}$ | Écart de dualité nul ; conditions KKT nécessaires et suffisantes |

<!--en:f2c8c8ba-->
| **Prix fictifs** | $p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$ | Dualité forte ($d^\star = p^\star$) | $\lambda_i^\star = -\partial p^\star/\partial u_i$ ; identifie la décroissance des poids à un budget de norme |

<!--en:25c79312-->
| **Conjuguée de Fenchel $f^*(\mathbf{y})$** | $\sup_{\mathbf{x}}(\mathbf{y}^\top\mathbf{x} - f(\mathbf{x}))$ ; $\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$ | $f^{**} = f$ si propre, fermée et convexe | Le dual à contraintes linéaires vaut $-f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$ ; $\mathrm{lse}^* = -H$ |
