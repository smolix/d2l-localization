<!--en:49cd66f0-->
# Comparaisons fondées sur le score

<!--en:f73ee0d3-->
Une couche softmax transforme dix logits en probabilités en prenant leur exponentielle puis en divisant par leur somme, sans que personne n'accorde la moindre attention à cette somme. Imaginons maintenant qu'un réseau de neurones attribue un score non pas à dix classes, mais à chaque entrée possible. Par convention, le signe est inversé : le réseau produit une énergie $E(\mathbf{x})$ faible pour les entrées plausibles (là où un logit serait élevé) et élevée pour les entrées peu plausibles, définissant ainsi une densité proportionnelle à $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$. La somme sur dix classes devient une intégrale sur toutes les entrées possibles, $Z = \int \tilde{q}(\mathbf{x})\, d\mathbf{x}$, qui est totalement inextricable en grande dimension. Un tel *modèle fondé sur l'énergie* (energy-based model) peut nous dire à quel point une entrée est plausible par rapport à une autre, mais pas sa probabilité exacte.

<!--en:8b06a213-->
Aucune des comparaisons de lois que nous avons développées jusqu'ici ne peut traiter cette situation. Le maximum de vraisemblance exige la densité normalisée $q = \tilde{q}/Z$. Les méthodes fondées sur les échantillons, qu'elles reposent sur un critique (:numref:`sec_mdl-f-gan-dual`), un noyau ou un plan de transport (:numref:`sec_mdl-test-functions-transport`), évitent $Z$, mais elles imposent de tirer des échantillons du modèle, or une fonction d'énergie n'en fournit pas directement. Chaque échantillon doit être engendré par une longue marche aléatoire effectuant de nombreux petits pas bruités vers les basses énergies, chaque pas exigeant un calcul de gradient à travers le réseau (:numref:`sec_mdl-langevin-sampling`).

<!--en:cd2e061c-->
Calculer un seul gradient est en revanche peu coûteux : cela ne demande qu'une passe arrière, et il s'avère que c'est tout ce dont nous avons besoin. Le gradient de $\log \tilde{q}$ par rapport à l'entrée $\mathbf{x}$, qui mesure la pente de la log-densité, élimine complètement $Z$ car une constante a une pente nulle. Ce gradient est appelé le *score*, et dans cette section nous comparons des lois à l'aide de leurs seuls scores. La différence quadratique moyenne entre deux scores fournit l'objectif du *score matching*, sur lequel reposent les modèles de diffusion (:numref:`chap_diffusion`). Comparer des pentes comporte toutefois un angle mort important que toute personne entraînant un modèle fondé sur le score doit comprendre : comme une pente est purement locale, elle ne peut pas indiquer comment la masse de probabilité se répartit entre des modes éloignés les uns des autres. Nous allons mesurer précisément l'ampleur de cet aveuglement.

<!--en:41157235-->
Comme dans les sections précédentes, $P$ désigne la loi des données, que nous n'observons qu'à travers des échantillons, et $Q$ désigne le modèle, que nous ne connaissons désormais qu'à travers son score $s_Q$. Nous posons deux questions centrales : que nous apprend une différence de pentes sur deux lois (et que laisse-t-elle échapper), et comment comparer des pentes alors même que les données, réduites à un ensemble fini de points, n'ont pas de pente ? La :numref:`sec_mdl-score-matching` s'appuie directement sur ces deux réponses. Nous explorons également une troisième question, à savoir comment tester si un échantillon provient d'un modèle dont nous ne savons pas échantillonner, qui peut être omise en première lecture. Enfin, nous rassemblons toutes les comparaisons de ce chapitre dans un tableau récapitulatif des objectifs d'entraînement accompagné de conseils pratiques pour choisir entre eux.

<!--en:3ff466c4-->
Nos exemples fils conducteurs sont des gaussiennes unidimensionnelles et des mélanges de deux gaussiennes. Nous commençons par trois petites fonctions auxiliaires : `log_components` et `log_mix` évaluent de manière stable la log-densité d'un mélange de gaussiennes en mettant en facteur le terme le plus grand afin d'éviter tout soupassement dans les queues (:numref:`subsec_mdl-stable-softmax`), tandis que `kl` calcule la divergence KL entre deux densités sur une grille, exprimée en nats.

<!--en:dce25bcd-->
## Le score et la divergence de Fisher

<!--en:c442c349-->
### Le score

<!--en:c7d0ebac-->
En chaque point de l'espace, le score répond à une question géométrique simple : dans quelle direction la densité croît-elle, et avec quelle raideur ? Formellement, pour une loi $P$ admettant une densité dérivable $p$, le **score** est le gradient de la log-densité *par rapport au point de données* :

<!--en:1d394a27-->
Prenez garde à ne pas confondre cette notion avec celle de la statistique classique, où le « score » désigne le gradient de la log-vraisemblance par rapport aux *paramètres* (:numref:`sec_mdl-maximum_likelihood`) ; ici, nous dérivons par rapport à $\mathbf{x}$. Pour une gaussienne unidimensionnelle $\mathcal{N}(\mu, \sigma^2)$, le score vaut simplement

<!--en:1573d98d-->
ce qui agit comme un ressort ramenant $x$ vers la moyenne $\mu$ avec une raideur $1/\sigma^2$. Pour un mélange $p = \sum_k w_k\, p_k$, la règle de dérivation en chaîne donne $s(x) = \sum_k r_k(x)\, s_k(x)$, où $r_k(x) = w_k p_k(x) / p(x)$ est la probabilité a posteriori, ou *responsabilité*, que $x$ provienne de la composante $k$. Chaque point subit ainsi une combinaison pondérée des ressorts des différentes composantes. Près d'un mode donné, la responsabilité de ce mode est proche de $1$, de sorte que le point ne ressent pratiquement que le ressort de ce mode ; le long de la vallée séparant les modes, les responsabilités transfèrent continûment le contrôle d'un attracteur au suivant, comme l'illustre la :numref:`fig_mdl-score-field`. Nous implémentons cette formule directement ci-dessous, en calculant les responsabilités dans l'espace logarithmique pour garantir la stabilité numérique.

<!--en:9dfb0f56-->
![Champ de score d'un mélange de deux gaussiennes. Les flèches représentent le gradient de la log-densité : au voisinage de chaque mode, le champ agit comme un ressort attirant les points vers la moyenne de ce mode, et le long de la vallée entre les modes, les responsabilités passent le relais d'un attracteur à l'autre. Les courbes de niveau de la densité sont tracées en arrière-plan à titre de repère.](../img/mdl-it-score-field.svg)

<!--en:dc3df66e-->
Ce qui rend le score si précieux pour les modèles fondés sur l'énergie, c'est qu'il ignore toute constante de normalisation. Si $q(\mathbf{x}) = \tilde{q}(\mathbf{x}) / Z$, alors

<!--en:b6ee908d-->
car $Z$ ne dépend pas de $\mathbf{x}$. Par exemple, la densité quartique non normalisée $\tilde{q}(x) = e^{-x^4/4}$ a pour score $-x^3$, et nous pouvons l'évaluer partout sans jamais avoir besoin de savoir que $Z \approx 2.56$.

<!--en:da560fc6-->
### La divergence de Fisher

<!--en:7986d107-->
Comme les scores éliminent $Z$, toute comparaison construite à partir des scores s'applique directement aux modèles non normalisés. Le choix le plus naturel est la différence quadratique moyenne entre les deux champs de score, moyennée selon la loi des données, appelée **divergence de Fisher** :

<!--en:7fd99530-->
Il est immédiat que $D_{\textrm{F}}(P\|Q) \geq 0$, et il s'agit bien d'une véritable divergence, nulle si et seulement si $P = Q$ (:numref:`sec_mdl-what-is-a-divergence`), pourvu que les deux densités soient strictement positives sur un même domaine connexe. Sur un domaine connexe, l'égalité des scores impose que $\log p - \log q$ soit constant, et comme les deux densités doivent s'intégrer à $1$, cette constante est nécessairement nulle.

<!--en:878951da-->
La comparaison de deux gaussiennes met en lumière une différence essentielle entre la divergence de Fisher et la divergence KL. Lorsque les deux lois ont la même variance $\sigma^2$ et que leurs moyennes sont distantes de $\Delta$, leurs scores diffèrent de la constante $\Delta/\sigma^2$ en tout point $x$, d'où

<!--en:66024ad3-->
en utilisant la formule de la divergence KL gaussienne établie à la :numref:`sec_mdl-information_theory`. Lorsque $\sigma = 1$, les deux valeurs coïncident. Changeons maintenant l'échelle de la coordonnée $x$ d'un facteur $2$, ce qui double à la fois $\Delta$ et $\sigma$ : la divergence KL reste inchangée, tandis que la divergence de Fisher est divisée par quatre. Contrairement à la divergence KL, qui est sans dimension (mesurée en nats), la divergence de Fisher a la dimension de $1/x^2$, comme il se doit pour le carré d'une pente. Sa valeur numérique dépend donc de l'échelle des données : une perte de score matching calculée sur un jeu de données ne peut pas être comparée directement à celle obtenue sur un autre, ni interprétée comme un budget de codage en nats. L'exercice :exref:`ex_mdl-divergences-distances-fisher-stein`a traite le cas de variances inégales.

<!--en:2ed2c400-->
### Poids de mélange de modes éloignés

<!--en:042641f7-->
L'espérance figurant dans l':eqref:`eq_mdl-fisher-div-def` calcule la moyenne d'une différence de pentes selon la loi des données $P$. Lorsque les données présentent plusieurs modes bien séparés, ces deux ingrédients se combinent fort mal. Considérons deux mélanges construits à partir des mêmes composantes gaussiennes, mais dont les poids de mélange sont inversés :

<!--en:295c480a-->
En tant que lois de probabilité, ces deux mélanges sont très éloignés. Dès que les modes sont bien séparés, leur divergence KL tend vers celle des vecteurs de poids discrets $(0.7, 0.3)$ et $(0.3, 0.7)$, qui vaut $0.7 \log\tfrac{7}{3} + 0.3 \log\tfrac{3}{7} = 0.339$ nat quelle que soit la grandeur de $m$.

<!--en:d273abe4-->
Leurs scores, en revanche, diffèrent à peine. Au voisinage de chacun des deux modes, la responsabilité de ce mode est proche de $1$ dans *les deux* mélanges, de sorte que les deux champs de score s'y réduisent au ressort de ce mode. Explicitement (comme établi à l'exercice :exref:`ex_mdl-divergences-distances-score-blindness`b), le score de $P_w$ s'écrit

<!--en:a8f5547d-->
Cette expression se comporte comme le ressort $-(x + m)$ loin à gauche, comme le ressort $-(x - m)$ loin à droite, et bascule de l'un à l'autre au voisinage de $x = c_w/m$. Remarquons que le poids de mélange $w$ n'intervient *que* par la position de cette transition. Pour $m = 5$, la transition se situe en $x = 0.085$ lorsque $w = 0.7$ et en $x = -0.085$ lorsque $w = 0.3$, en plein milieu de la vallée déserte séparant les deux modes, là où la densité vaut $e^{-m^2/2}/\sqrt{2\pi} \approx 1.5 \times 10^{-6}$. Les données ne visitent presque jamais le seul endroit où les deux scores sont en désaccord. Calculons les deux divergences par quadrature lorsque $m$ augmente ; nous nous attendons à ce que la divergence KL reste proche de $0.339$ nat tandis que la divergence de Fisher s'effondre approximativement comme $e^{-m^2/2}$.

<!--en:affe2025-->
Comme prévu, la divergence KL se stabilise à $0.339$ nat tandis que la divergence de Fisher chute de plus de quatre ordres de grandeur, passant d'environ $0.1$ à près de $4 \times 10^{-6}$. En $m = 5$, elle est de l'ordre de $e^{-m^2/2} = e^{-12.5} \approx 4 \times 10^{-6}$, exactement comme le laissait prévoir la vallée quasi vide. Une perte construite uniquement à partir des scores est incapable de percevoir comment la masse de probabilité est répartie entre des modes distants. C'est pourquoi nous avons insisté plus haut sur l'hypothèse d'un domaine *connexe* : sur deux domaines disjoints, des scores identiques autorisent $\log p - \log q$ à prendre une constante différente sur chaque composante. Par conséquent, un modèle entraîné en minimisant la divergence de Fisher peut trouver exactement la position et la forme de chaque mode tout en plaçant $30\%$ de sa masse là où les données en placent $70\%$ :cite:`Wenliang.Kanagawa.2020`.

<!--en:49f4f657-->
Heureusement, l'ajout de bruit comble la vallée. Si nous ajoutons aux deux mélanges un bruit gaussien indépendant d'écart-type $2$, la variance de chaque composante passe de $1$ à $5$. Des modes qui étaient séparés de dix écarts-types ne sont plus séparés que de $4.5$ écarts-types, ce qui fait remonter la densité dans la vallée de $1.5 \times 10^{-6}$ à environ $0.015$. Dès lors, les données visitent effectivement la région où les deux scores divergent (l'exercice :exref:`ex_mdl-divergences-distances-score-blindness`c quantifie ce gain). C'est l'une des raisons majeures pour lesquelles les modèles de diffusion perturbent les données par du bruit à de multiples échelles avant d'ajuster les scores ; la :numref:`sec_diffusion-denoising` mesure précisément cet angle mort sur des réseaux de neurones entraînés.

<!--en:bff47777-->
## L'identité de Stein

<!--en:368973b1-->
La divergence de Fisher se heurte à un second obstacle, encore plus immédiat : elle dépend de $s_P$, le score de la loi des données, alors que nous n'observons les données que sous forme d'échantillons. Or un ensemble fini de points n'a pas de pente. Pour voir où intervient $s_P$, développons le carré en dimension un :

<!--en:b9f2fff3-->
Le troisième terme est l'espérance selon les données d'une fonction fournie par le modèle ; nous pouvons donc l'estimer directement à partir d'échantillons. Le premier terme ne dépend aucunement de $Q$ : c'est donc une constante sans incidence lorsqu'il s'agit d'ajuster ou de classer des modèles. Toute la difficulté réside dans le terme croisé central, où le score inconnu des données multiplie le score du modèle. Fait remarquable, une unique identité vérifiée par toute densité lisse élimine complètement ce terme croisé. Nous l'énonçons et la démontrons pour une densité unidimensionnelle, puis nous la mettons à profit à deux reprises : d'abord sur la loi des données afin de supprimer le terme croisé, ensuite sur la loi du modèle afin de tester si un échantillon provient de $Q$.

<!--en:a09f87b1-->
**Proposition (identité de Stein).** *Soit $p > 0$ une densité dérivable sur $\mathbb{R}$ de score $s = (\log p)'$, et soit $g$ une fonction dérivable telle que $g(x)\, p(x) \to 0$ lorsque $x \to \pm\infty$, $\mathbb{E}_p|g'| < \infty$ et $\mathbb{E}_p|g\, s| < \infty$. Alors*

<!--en:6c7530d9-->
**Démonstration.** Par définition, $s = p'/p$, d'où $p' = s\, p$. Une intégration par parties (:numref:`subsec_mdl-integration-by-parts`) donne

<!--en:dc2395f0-->
où le terme de bord s'annule et où les deux intégrales convergent d'après les hypothèses sur $g$. $\blacksquare$

<!--en:d294f4e4-->
Pour la loi normale centrée réduite, $s(x) = -x$, et l'identité de Stein s'écrit $\mathbb{E}[g'(X)] = \mathbb{E}[X g(X)]$. Poser $g(x) = x$, par exemple, donne immédiatement $\mathbb{E}[X^2] = 1$. Ce cas gaussien est le lemme de Stein :cite:`Stein.1981`, tandis que la forme générale est due à :cite:`Stein.1986`. Toute la force de cette identité tient à ce qu'elle convertit la connaissance d'une pente en une équation portant sur des espérances, or ce sont précisément les espérances que des échantillons permettent d'estimer.

<!--en:22b6e53e-->
### Le score matching

<!--en:918639eb-->
Supposons que la loi des données $P$ admette une densité lisse, bien que nous n'en observions que des échantillons. En appliquant l'identité de Stein à $P$ (avec $s = s_P$) et en choisissant le score du modèle comme fonction test ($g = s_Q$), nous obtenons $\mathbb{E}_P[s_Q' + s_Q\, s_P] = 0$. Le terme croisé de l':eqref:`eq_mdl-fisher-expanded` devient par conséquent $-\mathbb{E}_P[s_Q']$, ce qui élimine entièrement $s_P$ :

<!--en:3aa239e1-->
L'intégration par parties a transféré la dérivation depuis les données, qui n'en possèdent pas, vers le modèle. Comme le dernier terme $\tfrac{1}{2}\mathbb{E}_P[s_P^2]$ est le même pour tous les modèles, minimiser la divergence de Fisher équivaut à minimiser la première espérance : une moyenne sur les points de données de quantités fournies par le modèle lui-même, qui ne requiert ni $Z$ ni $s_P$. Cette méthode est appelée *score matching* ; :citet:`Hyvarinen.2005` l'a introduite spécifiquement pour ajuster des modèles non normalisés, en l'illustrant sur des patchs d'images naturelles.

<!--en:1617dc64-->
Notre densité quartique non normalisée de la :numref:`sec_mdl-fisher-divergence` montre avec quelle simplicité cela fonctionne en pratique. Introduisons un paramètre d'échelle $\theta > 0$ via $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$, ce qui donne $s_Q(x) = -\theta x^3$ et $s_Q'(x) = -3\theta x^2$. En notant par une barre la moyenne empirique sur les données, la partie de l':eqref:`eq_mdl-score-matching-line` qui dépend du modèle est estimée par un simple polynôme du second degré en $\theta$ :

<!--en:43290b1d-->
Deux moments empiriques suffisent à ajuster le paramètre, sans jamais intégrer $e^{-\theta x^4/4}$. Le maximum de vraisemblance nécessite $Z(\theta)$ et conduit à un estimateur différent (exercice :exref:`ex_mdl-scores-unnormalized-quartic`), bien que pour un modèle gaussien les deux estimateurs coïncident (exercice :exref:`ex_mdl-scores-gaussian-score-matching`).

<!--en:bbe7e83e-->
En dimension un, $s_Q'$ n'est qu'une simple dérivée supplémentaire. Dans $\mathbb{R}^n$, en revanche, ce terme devient la trace de la jacobienne, soit une somme de $n$ dérivées secondes (une par coordonnée), transformant l'unique passe arrière qui calculait le score en $n$ passes arrière, ce qui est beaucoup trop coûteux pour des images. La :numref:`sec_mdl-score-matching` étend le score matching à $\mathbb{R}^n$, montre comment l'ajout de bruit aux données évite le calcul de ces dérivées secondes et en déduit la perte d'entraînement des modèles de diffusion.

<!--en:614d41d7-->
### Un test d'adéquation pour les échantillons

<!--en:ce40aaaa-->
L'identité de Stein fonctionne également en sens inverse : pour tester si un échantillon donné provient d'un modèle $Q$. Appliquée au modèle lui-même, l'identité affirme que pour toute fonction test valide $g$, la quantité $g' + g\, s_Q$ est de moyenne nulle sous $Q$. L'opérateur linéaire qui associe $g' + g\, s_Q$ à $g$ est appelé l'*opérateur de Stein* de $Q$. Si la moyenne empirique de $g' + g\, s_Q$ est loin de zéro pour une certaine fonction $g$, nous disposons d'un indice montrant que l'échantillon n'a pas été tiré selon $Q$. Remarquez ce que requiert cette vérification : uniquement le score du modèle évalué aux points de l'échantillon, sans constante de normalisation $Z$ et sans aucun échantillon tiré du modèle.

<!--en:081a9594-->
Que peut détecter une fonction test prise isolément ? Prenons pour modèle $Q = \mathcal{N}(0, 1)$, dont le score vaut $-x$, de sorte que l'opérateur de Stein associe à $g$ la fonction $g'(x) - x\, g(x)$. Le choix $g(x) = 1$ donne $-x$, ce qui teste la moyenne empirique ; le choix $g(x) = x$ donne $1 - x^2$, ce qui compare le moment d'ordre deux à $1$. Comme troisième choix dépourvu d'interprétation simple en termes de moments, essayons $g(x) = \sin x$. Ci-dessous, nous tirons $200{,}000$ points à partir de trois sources : le vrai modèle $\mathcal{N}(0, 1)$, une loi décalée $\mathcal{N}(0.5, 1)$ et une loi élargie $\mathcal{N}(0, 4)$, puis nous affichons la moyenne de chaque test accompagnée de son erreur type. Au vu des deux premiers moments, nous attendons $-0.5$ et $1 - 1.25 = -0.25$ sur l'échantillon décalé, ainsi que $0$ et $1 - 4 = -3$ sur l'échantillon élargi.

<!--en:a620ead4-->
Sur l'échantillon issu du modèle lui-même, chaque moyenne tombe à moins de quelques erreurs types de zéro. Les trois fonctions test repèrent aisément l'échantillon décalé, en renvoyant environ $-0.50$, $-0.25$ et $-0.15$. L'échantillon élargi raconte une tout autre histoire : comme sa moyenne reste nulle, $g = 1$ renvoie une valeur proche de zéro (à environ un centième près), passant complètement à côté d'une erreur d'un facteur quatre sur la variance. Seules $g(x) = x$ (près de $-3$) et $g(x) = \sin x$ (près de $-0.4$) signalent le désaccord. Prise isolément, toute fonction test ne sonde qu'un seul aspect de l'échantillon, sur lequel une loi erronée peut très bien s'accorder avec le modèle.

<!--en:ac982d5e-->
Pour comprendre pourquoi $g = 1$ détecte le décalage mais manque la variance, notons que toute loi de données lisse $P$ vérifie sa propre identité de Stein, $\mathbb{E}_P[g'] = -\mathbb{E}_P[g\, s_P]$. En reportant cette relation dans l'espérance de Stein du modèle, il vient

<!--en:191998b9-->
Ainsi, la moyenne du test n'est autre que la différence entre les deux scores, pondérée par $g$. Pour l'échantillon décalé, cet écart de score vaut la constante $-x + (x - 0.5) = -0.5$, que $g = 1$ capte intégralement. Pour l'échantillon élargi, l'écart de score vaut $-x + x/4 = -\tfrac{3}{4}x$, une fonction impaire dont l'intégrale contre toute densité symétrique s'annule lorsqu'elle est pondérée par $g = 1$. Aucune fonction test unique ne peut être corrélée à toutes les différences de scores possibles.

<!--en:1e159305-->
## L'écart de Stein à noyau

<!--en:c89a8cd4-->
Puisqu'une fonction test unique ne vérifie qu'une seule propriété, nous procédons comme à la :numref:`sec_mdl-ipm-mmd` pour l'écart maximal des moyennes (MMD) : nous effectuons le test simultanément sur toute une famille de fonctions, à savoir toutes les fonctions de la boule unité d'un espace de caractéristiques à noyau reproduisant, et nous retenons la plus grande violation. Fait remarquable, ce supremum sur une infinité de fonctions test se ramène une fois encore à une expression explicite construite à partir d'évaluations du noyau sur des paires de points de données.

<!--en:a463be8a-->
Notons $\mathcal{A}_Q$ l'opérateur de Stein de $Q$, défini par $(\mathcal{A}_Q g)(x) = g'(x) + s_Q(x)\, g(x)$. L'identité de Stein affirme que $\mathbb{E}_Q[\mathcal{A}_Q g] = 0$ ; nous mesurons donc à quel point $P$ viole l'identité du modèle au moyen de $\sup_g \mathbb{E}_P[\mathcal{A}_Q g]$.

<!--en:6511f9b5-->
Considérons des fonctions test de la forme $g(x) = \langle \mathbf{w}, \boldsymbol{\varphi}(x) \rangle$, associées à une application de caractéristiques $\boldsymbol{\varphi}$ et vérifiant $\|\mathbf{w}\| \leq 1$. Par linéarité, l'opérateur de Stein agit directement sur les caractéristiques : $(\mathcal{A}_Q g)(x) = \langle \mathbf{w}, \boldsymbol{\psi}(x) \rangle$, où $\boldsymbol{\psi} = \boldsymbol{\varphi}' + s_Q\, \boldsymbol{\varphi}$. D'après l'inégalité de Cauchy-Schwarz, le supremum de $\langle \mathbf{w}, \mathbb{E}_P[\boldsymbol{\psi}] \rangle$ sur la boule unité vaut simplement $\big\| \mathbb{E}_P[\boldsymbol{\psi}] \big\|$. Élever cette norme au carré donne $\mathbb{E}\langle \boldsymbol{\psi}(x), \boldsymbol{\psi}(x') \rangle$ pour deux tirages indépendants $x, x' \sim P$. Le développement du produit scalaire produit quatre termes, chacun s'exprimant en fonction du noyau $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ et de ses dérivées partielles :

<!--en:ce6796b7-->
Le regroupement de ces quatre termes pondérés par les scores définit le **noyau de Stein** de $Q$ :

<!--en:331c1efb-->
Le carré de l'**écart de Stein à noyau** (kernel Stein discrepancy, KSD) est alors l'espérance du noyau de Stein sur deux tirages indépendants issus des données :

<!--en:5ff25df0-->
Comme cette espérance ne dépend que de $P$, un échantillon $x_1, \ldots, x_N$ tiré selon $P$ fournit l'estimateur sans biais

<!--en:188f3662-->
c'est-à-dire la même moyenne hors diagonale par paires que celle utilisée pour la MMD. En statistique, une moyenne de cette forme sur des uplets distincts est appelée une U-statistique, d'où le nom de la fonction `ksd2_ustat` ci-dessous.

<!--en:c96d0938-->
Pour comprendre ce que mesure réellement le KSD, appliquons l':eqref:`eq_mdl-stein-score-diff` à chaque coordonnée de $\boldsymbol{\varphi}$. Nous obtenons $\mathbb{E}_P[\boldsymbol{\psi}] = \mathbb{E}_P[(s_Q - s_P)\, \boldsymbol{\varphi}]$, et en élevant la norme au carré, il vient

<!--en:3d84ef59-->
Le KSD est ainsi un cousin lissé par noyau de la divergence de Fisher $D_{\textrm{F}}(P\|Q)$ : au lieu d'élever au carré l'écart de score en chaque point pris individuellement, il multiplie les écarts de score sur des paires de points de données pondérées par $k(x, x')$. Malheureusement, cela signifie que le KSD hérite de l'angle mort sur les poids des modes, et l'aggrave même. Pour les mélanges séparés de la :numref:`sec_mdl-fisher-divergence`, *les deux* points d'une paire doivent désormais tomber dans la vallée déserte où les scores diffèrent, de sorte que $\mathrm{KSD}^2$ décroît approximativement comme $e^{-m^2}$, soit le carré de la vitesse de décroissance de la divergence de Fisher (exercice :exref:`ex_mdl-divergences-distances-score-blindness`e).

<!--en:34dee076-->
Lorsque les deux scores sont connus, l':eqref:`eq_mdl-ksd-score-diff` nous permet de prédire la valeur exacte dans la population. Prenons pour données $P = \mathcal{N}(0, 1)$ et testons-la face à trois modèles candidats. Face au vrai modèle $\mathcal{N}(0, 1)$, l'écart de score s'annule et $\mathrm{KSD}^2 = 0$. Face au modèle décalé $\mathcal{N}(1, 1)$, l'écart de score vaut $-(x - 1) - (-x) = 1$ partout, de sorte que $\mathrm{KSD}^2 = \mathbb{E}[k(X, X')]$. Pour le noyau RBF $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ d'échelle de longueur $\ell$, on retrouve l'intégrale gaussienne rencontrée à la :numref:`sec_mdl-ipm-mmd` : puisque $X - X' \sim \mathcal{N}(0, 2)$, l'espérance vaut $(1 + 2/\ell^2)^{-1/2}$, ce qui pour $\ell = 1$ donne $\mathrm{KSD}^2 = 1/\sqrt{3} \approx 0.577$.

<!--en:f2600f95-->
Notre troisième candidat est la densité quartique non normalisée $\tilde{q}(x) = e^{-x^4/4}$ de la :numref:`sec_mdl-fisher-divergence`, dont nous n'avons jamais besoin de connaître la constante de normalisation. Son score vaut $-x^3$, ce qui donne un écart de score égal à $x - x^3$ ; l'intégrale double correspondante dans l':eqref:`eq_mdl-ksd-score-diff` n'admet pas de forme élémentaire explicite, si bien que `ksd2_population` ci-dessous l'évalue par quadrature sur une grille (ce que nous ne pouvons faire ici que parce que nous connaissons la vraie densité des données de notre banc d'essai synthétique).

<!--en:b5a7cbf1-->
Pour le noyau RBF unidimensionnel, les dérivées figurant dans l':eqref:`eq_mdl-stein-kernel` s'écrivent $\partial_{x'} k = \frac{x - x'}{\ell^2}\, k$, $\partial_x k = -\frac{x - x'}{\ell^2}\, k$ et $\partial_x \partial_{x'} k = \big(\frac{1}{\ell^2} - \frac{(x - x')^2}{\ell^4}\big)\, k$. Dans le code ci-dessous, `dk_dy` désigne la dérivée par rapport au second argument et `kappa` stocke la matrice des valeurs $k_Q(x_i, x_j)$. Nous testons un unique échantillon de $2{,}000$ points tirés selon $\mathcal{N}(0, 1)$ face aux trois modèles, en ne transmettant à `ksd2_ustat` rien d'autre que la fonction de score de chaque modèle.

<!--en:a1b6bdd1-->
Face au vrai modèle, l'estimation tombe à quelques millièmes de zéro (et peut même être légèrement négative, comme tout estimateur sans biais d'une quantité nulle). Face au modèle décalé, elle atterrit près de la valeur prédite $1/\sqrt{3} \approx 0.58$, typiquement à moins de $0.1$ environ. Face au modèle quartique, elle vaut plusieurs dixièmes, nettement loin de zéro. Ici, la valeur dans la population est de $0.32$, bien qu'un échantillon unique puisse aisément s'en écarter de $0.1$ ou davantage, car le score cubique $-x^3$ croît rapidement dans les queues, laissant une poignée de points extrêmes dominer la moyenne.

<!--en:2c6f510f-->
Remarquons qu'au fil des trois tests, seule la fonction de score a changé. L'échantillon de données est resté fixe, nous n'avons jamais tiré d'échantillons d'aucun modèle et la constante de normalisation $Z \approx 2.56$ du modèle quartique n'est jamais apparue dans le code.

<!--en:5ecc251f-->
Avec le noyau RBF, une valeur nulle dans la population est fiable : pour des densités de données lisses et sous de légères conditions de régularité sur les scores, $\mathrm{KSD}^2(P, Q) = 0$ si et seulement si $P = Q$ :cite:`Liu.Lee.Jordan.2016,Chwialkowski.Strathmann.Gretton.2016`. Notre exemple à deux mélanges incite néanmoins à la prudence : « non nul en théorie » n'empêche nullement la valeur d'être astronomiquement petite pour des lois pourtant très éloignées.

<!--en:b6703a37-->
L'extension du KSD à $\mathbb{R}^n$ ne modifie que les notations : $g$ devient un champ de vecteurs, l'opérateur de Stein s'écrit $s_Q^\top g + \nabla \cdot g$, les produits scalaires de nombres dans l':eqref:`eq_mdl-stein-kernel` deviennent des produits scalaires vectoriels et le dernier terme devient $\sum_i \partial_{x_i} \partial_{x'_i} k$. En pratique, le KSD sert de test d'adéquation pour les modèles non normalisés ainsi que d'outil de diagnostic pour les échantillonneurs MCMC. Appliquer l'opérateur de Stein au noyau lui-même fournit également une direction de mise à jour déterministe qui pousse un nuage de particules vers $Q$, un algorithme connu sous le nom de descente de gradient variationnelle de Stein :cite:`Liu.Wang.2016`. Aucun des objectifs d'entraînement de ce livre n'utilise directement le KSD.

<!--en:5598e5d6-->
## Objectifs d'entraînement et divergences associées

<!--en:0e658cf2-->
Au cours des deux sections précédentes, nous avons construit trois grandes familles de comparaisons de lois, auxquelles la présente section a ajouté deux comparaisons fondées sur le score. La :numref:`fig_mdl-divergence-taxonomy` dresse la carte de ces trois familles et des divergences qu'elles ont en commun. Elle omet la divergence de Fisher, qui se situe en dehors des trois familles, ainsi que le KSD : bien que le KSD prenne la forme d'une métrique de probabilité intégrale (un supremum sur des fonctions test), sa classe de fonctions test dépend du score du modèle et varie donc avec $Q$.

<!--en:4a9da3c7-->
![Les familles fondées sur les rapports, les fonctions test et le transport, ainsi que leurs membres communs. Les f-divergences moyennent une fonction convexe du rapport des densités, les métriques de probabilité intégrales maximisent les différences de moyennes sur une classe de fonctions test, et les distances de transport optimal mesurent le coût minimal de déplacement de la masse. La variation totale appartient aux deux premières familles et la distance de Wasserstein-1 aux deux dernières. (La variation totale est aussi un coût de transport facturant 1 tout déplacement de masse sur une distance non nulle, omis du schéma par souci de clarté.) Les noms encadrés sont des distances ; JS et le carré de la divergence de Hellinger $d_{\mathrm{H}}^2$ sont des carrés de distances.](../img/mdl-it-divergence-taxonomy.svg)

<!--en:e829a530-->
Le :numref:`tab_mdl-divergence-objectives` organise les objectifs d'entraînement construits à partir de ces comparaisons. Pour chaque objectif, le tableau indique ce qu'il requiert du modèle et des données, ainsi que la divergence qu'il minimise dans la limite idéale d'espérances exactes et, pour les objectifs antagonistes, d'un critique optimal (le réseau auxiliaire entraîné à distinguer les échantillons réels des échantillons engendrés à la :numref:`sec_mdl-f-gan-dual`). La quatrième colonne reprend le cas test diagnostique qui ouvrait la :numref:`sec_mdl-divergences-distances` : des données concentrées en un unique point $P = \delta_0$ et des échantillons du modèle en $Q = \delta_d$ à une distance $d$. Toute comparaison qui demeure constante lorsque $d$ varie prive un tel modèle de gradient pointant vers les données.

<!--en:bd444773-->
:Objectifs d'entraînement, classés selon ce qu'ils requièrent, et divergences qu'ils minimisent lorsque les moyennes sont exactes et que le critique est optimal. La colonne consacrée aux masses ponctuelles indique la valeur obtenue pour $\delta_0$ face à $\delta_d$ lorsque $d \neq 0$ ; $f(0)$ et $f'(\infty)$ désignent les limites de $f(u)$ en $0$ et de $f(u)/u$ à l'infini, et la ligne de la MMD utilise le noyau RBF d'échelle de longueur $\ell$.

<!--en:c72b02d4-->
| Ce que requiert l'objectif | Objectif | Divergence | Deux masses ponctuelles distantes de $d$ | Traité dans |

<!--en:3ea906a1-->
| densité du modèle aux points de données | maximum de vraisemblance (modèles autorégressifs, flots normalisants) | KL directe | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:fd75d82f-->
| échantillons des deux, via un critique | GAN original | Jensen-Shannon | $\log 2$, constante | :numref:`sec_mdl-f-gan-dual` |

<!--en:4dfeef84-->
| échantillons des deux, via un critique | f-GAN | la divergence $D_f$ choisie | $f(0) + f'(\infty)$, constante | :numref:`sec_mdl-f-gan-dual` |

<!--en:80bec6d6-->
| échantillons des deux, sans critique pour un noyau fixe | ajustement de moments, tests à deux échantillons | MMD | $\textrm{MMD}^2 = 2 - 2e^{-d^2/(2\ell^2)}$, plate au-delà de quelques $\ell$ | :numref:`sec_mdl-ipm-mmd` |

<!--en:0133a7ce-->
| échantillons des deux, critique 1-lipschitzien | WGAN | $W_1$ | $d$ | :numref:`sec_mdl-optimal-transport` |

<!--en:3fa382fe-->
| échantillons du modèle, densité du modèle en ces points, cible non normalisée | inférence variationnelle, loi a posteriori d'un VAE | KL inverse | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:2f9d9a1f-->
| score du modèle, échantillons des données | score matching, modèles de diffusion | Fisher | non définie (une masse ponctuelle n'a pas de score) | :numref:`sec_mdl-fisher-divergence` |

<!--en:dec8c23b-->
| score du modèle, échantillons des données | tests d'adéquation, qualité d'un échantillonneur | KSD | non définie (une masse ponctuelle n'a pas de score) | :numref:`sec_mdl-ksd` |

<!--en:d8ebabde-->
Lu de haut en bas, ce tableau sert de guide de décision pratique, car ses lignes sont ordonnées selon ce qu'un modèle est en mesure de fournir. Chaque fois que vous pouvez évaluer la densité normalisée du modèle et qu'elle reste strictement positive partout où des données peuvent apparaître, entraînez par maximum de vraisemblance : la divergence KL directe ne nécessite que les données, fournit une estimation empirique sans biais et pénalise tout mode de données laissé à découvert. Lorsqu'un modèle ne peut qu'engendrer des échantillons, trois options s'offrent à vous. Entraîner un critique appris comme dans un GAN (:numref:`sec_basic_gan`) constitue le choix classique pour les modèles à échantillonnage seul portant sur des données complexes telles que les images, où nous ne savons pas à l'avance quelles caractéristiques distinguent les échantillons réels des échantillons engendrés. Aujourd'hui, il s'agit principalement de générateurs en une étape distillés à partir de modèles de diffusion et de décodeurs d'autoencodeurs latents. Les inconvénients d'un critique appris tiennent à ce que la divergence estimée est biaisée vers le bas et s'aplatit lorsque le modèle est loin des données (:numref:`sec_mdl-f-gan-dual`). Le critique 1-lipschitzien optimal ne présente pas un tel plateau, car $W_1$ conserve une pente constante à toute distance. Les critiques entraînés ne se comportent toutefois pas nécessairement comme leurs homologues optimaux : dans l'expérience de la :numref:`subsec_gan_objectives_separated_start`, un critique logistique entraîné conserve une pente non nulle sur des échantillons engendrés éloignés, tandis qu'un critique $W_1$ maintenu près d'une pente unité par la pénalité de gradient bilatérale usuelle entraîne son générateur jusqu'aux données puis au-delà. Un noyau fixe évite complètement d'entraîner un second réseau et atteint une erreur d'estimation en $O(N^{-1/2})$ en toute dimension (:numref:`sec_mdl-ipm-mmd`), ce qui le rend idéal pour les tests à deux échantillons et l'évaluation d'échantillons. On l'applique généralement à des caractéristiques apprises, car la MMD à noyau fixe s'affaiblit à mesure que la dimension des données brutes augmente et son gradient s'évanouit au-delà de quelques échelles de longueur.

<!--en:e753139e-->
Les trois dernières lignes couvrent les situations où une constante de normalisation est inconnue. Lorsque la densité *cible* est non normalisée tandis que le *modèle* fournit à la fois des échantillons et une densité calculable (comme en inférence variationnelle), la divergence KL inverse s'applique, au risque de s'effondrer sur un seul mode. Lorsque le modèle lui-même n'est connu qu'à travers son score, la divergence de Fisher (via le score matching) constitue le choix naturel, à condition d'ajouter du bruit à plusieurs échelles afin qu'elle ne perde pas de vue les poids des modes éloignés, exactement comme le font les modèles de diffusion (:numref:`sec_diffusion-denoising`).

<!--en:1b972753-->
Ce tableau nous indique *quelle* comparaison vise chaque objectif, mais non avec quelle fiabilité nous pouvons l'estimer à partir de données finies. Tous les estimateurs fondés sur des échantillons étudiés au fil des trois dernières sections (la borne par critique, $\textrm{MMD}^2$ et $\mathrm{KSD}^2$) comportent une erreur d'estimation, et la borne par critique est de surcroît biaisée par défaut. Les deux sections suivantes passent de la comparaison de deux lois à la mesure de la dépendance entre deux variables aléatoires : la :numref:`sec_mdl-mutual-information` utilise la divergence KL pour définir la quantité d'information qu'une variable apporte sur une autre, et la :numref:`sec_mdl-mi-estimation` demande quelle quantité de dépendance un échantillon de $n$ paires permet réellement de certifier.

<!--en:30ac03ff-->
## Résumé

<!--en:87f9b38d-->
Même lorsque la constante de normalisation d'un modèle est inextricable, nous pouvons le comparer aux données par l'intermédiaire de son score, c'est-à-dire le gradient de la log-densité par rapport à l'entrée, car la constante disparaît par dérivation. La divergence de Fisher moyenne le carré de l'écart entre le score des données et celui du modèle, et l'identité de Stein élimine le score inconnu des données grâce à une simple intégration par parties, ce qui conduit au score matching. Comme les scores sont purement locaux, ils ne permettent toutefois pas de voir comment la masse de probabilité se répartit entre des modes distants : pour deux mélanges séparés de dix écarts-types, la divergence de Fisher chute à $4 \times 10^{-6}$ alors que la divergence KL reste égale à $0.339$ nat. Appliquer l'identité de Stein au modèle plutôt qu'aux données fournit l'écart de Stein à noyau, qui teste des échantillons à l'aide du seul score du modèle. En définitive, le bon objectif d'entraînement est dicté par ce que votre modèle est capable de fournir : une densité normalisée, des échantillons ou un score.

<!--en:2294243a-->
## Exercices

<!--en:78cbd4ce-->
1. **Divergence de Fisher et moments de Stein.** Rappelons que le score de $\mathcal{N}(\mu, \sigma^2)$ vaut $-(x - \mu)/\sigma^2$.
    1. Calculez la divergence de Fisher de l':eqref:`eq_mdl-fisher-div-def` entre $\mathcal{N}(\mu_1, \sigma_1^2)$ et $\mathcal{N}(\mu_2, \sigma_2^2)$ sous forme explicite, et vérifiez qu'elle se réduit à $(\mu_1 - \mu_2)^2 / (2\sigma^4)$ lorsque les variances sont égales. La divergence de Fisher est-elle symétrique ?
    1. Appliquez l'identité de Stein de l':eqref:`eq_mdl-stein-identity` pour $\mathcal{N}(0, 1)$ à $g(x) = x^k$ afin d'établir la relation de récurrence $\mathbb{E}[X^{k+1}] = k\, \mathbb{E}[X^{k-1}]$, et utilisez-la pour calculer $\mathbb{E}[X^4]$ et $\mathbb{E}[X^6]$. Que donne $g(x) = 1$ pour toute densité vérifiant les hypothèses de l'identité ?
    1. Supposons qu'une loi $P$ sur $\mathbb{R}$ admette des moments finis à tout ordre et vérifie $\mathbb{E}_P[g'(X) - X g(X)] = 0$ pour tout polynôme $g$. En utilisant le fait que la loi normale est déterminée de manière unique par ses moments, expliquez pourquoi $P = \mathcal{N}(0, 1)$. Soit maintenant $P(X = 1) = P(X = -1) = \tfrac{1}{2}$ ; montrez que cette loi vérifie l'identité pour tout polynôme $g$ de degré au plus $2$, mais la met en défaut pour $g(x) = x^3$. Qu'est-ce que cela implique pour un test d'adéquation qui ne vérifie l'identité de Stein que sur les polynômes jusqu'à un degré fixé ?
   :exlabel:`ex_mdl-divergences-distances-fisher-stein`

<!--en:e45da74f-->
1. [code] **Aveuglement du score aux poids de mélange.** ● Soit $P_w = w\, \mathcal{N}(-m, 1) + (1 - w)\, \mathcal{N}(m, 1)$.
    1. Le texte calcule $D_{\textrm{F}}(P_{0.7}\|P_{0.3})$ et $D_{\textrm{KL}}(P_{0.7}\|P_{0.3})$ pour $m \in \{1, 3, 5\}$. Étendez ce calcul à $m \in \{1, \ldots, 6\}$. Montrez que la divergence KL tend vers $0.4 \log\tfrac{7}{3} \approx 0.339$, et déterminez le taux de décroissance de la divergence de Fisher en ajustant $\log D_{\textrm{F}}$ en fonction de $m^2$.
    1. Établissez la formule du score $s_w(x) = -x + m \tanh(m x - c_w)$ à partir des responsabilités des composantes. Montrez que $s_{0.7}$ et $s_{0.3}$ diffèrent le plus en $x = 0$, d'une quantité égale à $0.8\,m$, et effectuez le changement de variable $u = m x$ dans l'intégrale de la divergence de Fisher pour montrer qu'elle varie comme $C\, m\, e^{-m^2/2}$ lorsque $m$ est grand, où $C$ ne dépend que des poids. Comparez ce résultat au taux ajusté en (a). Qu'est-ce que cela implique pour les poids de mélange appris par score matching :cite:`Wenliang.Kanagawa.2020` ?
    1. Ajoutez un bruit indépendant $\mathcal{N}(0, \sigma^2)$ aux échantillons des deux mélanges, transformant chaque composante en $\mathcal{N}(\pm m, 1 + \sigma^2)$. Répétez la question (a) en $m = 5$ pour $\sigma \in \{0, 0.5, 1, 2\}$. Comment l'ajout de bruit affecte-t-il chacune des deux divergences ? Un bruit fort révèle les poids de mélange mais estompe la forme de chaque mode, tandis qu'un bruit faible produit l'effet inverse. Pourquoi un modèle qui ajuste les scores à plusieurs niveaux de bruit peut-il reconstituer à la fois les poids et les formes :cite:`song2019generative` ?
    1. Notons $P_t$ et $Q_t$ deux lois après ajout d'un bruit indépendant $\mathcal{N}(0, t)$ à chacune. Pour deux gaussiennes de même variance $\sigma^2$ (portée à $\sigma^2 + t$ par le bruit), vérifiez à partir des formules explicites du texte que $\frac{d}{dt} D_{\textrm{KL}}(P_t\|Q_t) = -D_{\textrm{F}}(P_t\|Q_t)$. Cette identité vaut pour tout couple de densités lisses. Confirmez-la par différences finies pour les deux mélanges en $m = 5$ et $t \in \{1, 4, 9\}$, et concluez que $D_{\textrm{KL}}(P\|Q) = \int_0^\infty D_{\textrm{F}}(P_t\|Q_t)\, dt$. À quel niveau de bruit la divergence de Fisher est-elle maximale ? Que nous enseigne cette intégrale sur l'ajustement des scores à un seul niveau de bruit par rapport à un ajustement à tous les niveaux de bruit :cite:`Song.Durkan.Murray.ea.2021` ?
    1. L'écart de Stein à noyau partage le même angle mort. Évaluez l':eqref:`eq_mdl-ksd-score-diff` pour les deux mélanges par quadrature sur une grille, à l'aide du noyau RBF avec $\ell = 1$ et $m \in \{1, 3, 5\}$, et comparez les résultats aux divergences de Fisher du texte (en $m = 5$, vous devriez trouver environ $10^{-11}$). Adaptez la fonction `ksd2_population` du texte en remplaçant $\mathcal{N}(0, 1)$ par $P_{0.7}$ comme loi des données. Où les deux points d'une paire doivent-ils tomber pour apporter une contribution, et quelle est la largeur de cette région par rapport à $\ell$ ? Concluez que $\mathrm{KSD}^2$ décroît comme $e^{-m^2}$. Choisir une échelle de longueur plus petite aiderait-il ?
   :exlabel:`ex_mdl-divergences-distances-score-blindness`

<!--en:55369b69-->
1. **Score matching pour un modèle gaussien.** Soit une loi de données $P$ de moyenne $a$ et de variance $v$, prenons pour modèle $Q = \mathcal{N}(\mu, \sigma^2)$ et notons $J = \mathbb{E}_P\big[\tfrac{1}{2} s_Q^2 + s_Q'\big]$ la partie dépendant du modèle dans l':eqref:`eq_mdl-score-matching-line`.
    1. Montrez que $J = \big(v + (a - \mu)^2\big)/(2\sigma^4) - 1/\sigma^2$, et vérifiez que cette quantité atteint son minimum en $\mu = a$ et $\sigma^2 = v$, indépendamment du reste de $P$. Comparez ce résultat à la gaussienne qui minimise la divergence KL directe (:numref:`sec_mdl-fwd-vs-rev-kl`).
    1. Au minimum, $J = -1/(2v)$, de sorte que la divergence de Fisher de $P$ vers sa meilleure approximation gaussienne vaut $\tfrac{1}{2}\big(\mathbb{E}_P[s_P^2] - 1/v\big)$. Appliquez l'identité de Stein pour $P$ à $g(x) = x - a$, puis l'inégalité de Cauchy-Schwarz, afin de démontrer que $\mathbb{E}_P[s_P^2] \geq 1/v$, avec égalité si et seulement si $P$ est gaussienne. Parmi les densités de variance donnée, laquelle possède le plus petit score quadratique moyen ?
    1. Reparamétrez le modèle sous la forme $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp(\theta_1 x + \theta_2 x^2)$. Montrez que $J$ est une fonction quadratique de $\boldsymbol{\theta}$, si bien que le score matching se ramène à résoudre deux équations linéaires faisant intervenir les moments des données. Montrez qu'il en va de même pour tout modèle de famille exponentielle $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(x)\big)$. Que devrait calculer le maximum de vraisemblance à la place ?
   :exlabel:`ex_mdl-scores-gaussian-score-matching`

<!--en:cee36df1-->
1. [code] **Une densité quartique non normalisée.** Soit $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ avec $\theta > 0$.
    1. Calculez le score. Appliquez l'identité de Stein avec $g(x) = x$ puis avec $g(x) = x^3$ pour montrer que, sous le modèle, $\mathbb{E}[X^4] = 1/\theta$ et $\mathbb{E}[X^6] = (3/\theta)\, \mathbb{E}[X^2]$, sans calculer la constante de normalisation. L'identité de Stein appliquée à un polynôme $g$ permet-elle également de déterminer $\mathbb{E}[X^2]$ ?
    1. Le texte établit l'estimateur par score matching $\hat\theta = 3\, \overline{x^2} / \overline{x^6}$, où la barre désigne la moyenne empirique. Montrez que la constante de normalisation se met à l'échelle selon $Z(\theta) = \theta^{-1/4} Z(1)$ et que le maximum de vraisemblance donne $\hat\theta = 1 / \overline{x^4}$. Appuyez-vous sur la question (a) pour justifier que les deux estimateurs convergent vers la vraie valeur de $\theta$ sur un grand échantillon tiré du modèle, bien qu'ils constituent des fonctions différentes des données.
    1. Si $U$ suit une loi Gamma de paramètre de forme $\tfrac{1}{4}$ et d'échelle $1$, alors $(4U/\theta)^{1/4}$ affecté d'un signe aléatoire admet pour densité $\tilde{q}_\theta / Z(\theta)$. Tirez $1{,}000$ points pour $\theta = 1$, calculez les deux estimations et répétez l'opération $2{,}000$ fois. Lequel des deux estimateurs présente le plus petit écart-type, et de quel facteur ? Que sacrifie le score matching en échange de l'élimination de $Z$ ?
    1. Supposons maintenant que les données suivent la loi normale centrée réduite (comme dans l'expérience sur le KSD), de sorte qu'aucun modèle quartique n'est exact. Sur un grand échantillon, les deux estimateurs de la question (b) convergent vers $3\, \mathbb{E}[X^2]/\mathbb{E}[X^6] = \tfrac{1}{5}$ et $1/\mathbb{E}[X^4] = \tfrac{1}{3}$. Évaluez `ksd2_population` pour les scores de ces deux ajustements, puis trouvez la valeur de $\theta$ qui minimise cette quantité. Trois critères ont sélectionné trois lois quartiques différentes. Pourquoi n'y a-t-il là aucune contradiction, et sous quelle condition les trois critères s'accorderaient-ils ?
   :exlabel:`ex_mdl-scores-unnormalized-quartic`

<!--en:d2666521-->
1. [code] **L'échelle de longueur du noyau de Stein.** Prenons pour données $P = \mathcal{N}(0, 1)$, comme dans l'expérience sur le KSD, et utilisons le noyau RBF d'échelle de longueur $\ell$.
    1. Pour le modèle $\mathcal{N}(\mu, 1)$, utilisez l':eqref:`eq_mdl-ksd-score-diff` pour montrer que $\mathrm{KSD}^2 = \mu^2\, (1 + 2/\ell^2)^{-1/2}$. Quelle est sa limite lorsque $\ell \to \infty$ ? Quelle fonction test unique $g$ produit cette même limite comme carré de $\mathbb{E}_P[g' + g\, s_Q]$ ?
    1. Pour le modèle $\mathcal{N}(0, 4)$, dont le score vaut $-x/4$, montrez que $\mathrm{KSD}^2 = \tfrac{9}{16}\, \ell\, (\ell^2 + 2)^{-3/2}$. (Indication : réécrivez $X X'$ en fonction des variables indépendantes $X + X'$ et $X - X'$.) Montrez que cette valeur est maximale en $\ell = 1$, c'est-à-dire l'écart-type des données, et tend vers zéro lorsque $\ell \to \infty$. Expliquez cette limite à l'aide de votre réponse à la question (a).
    1. Vérifiez ces deux formules avec `ksd2_population` pour $\ell \in \{0.25, 1, 4, 16\}$, et calculez les quatre valeurs correspondantes pour le modèle quartique de score $-x^3$. Pourquoi aucune échelle de longueur unique ne peut-elle être optimale face à tous les modèles erronés ?
   :exlabel:`ex_mdl-scores-ksd-length-scale`

<!--en:4932cba9-->
[Discussions](https://d2l.discourse.group/t/36896)

<!--en:7f904fd4-->
Comparaisons fondées sur le score<br>**fonction de score de Stein · divergence de Fisher · aveuglement aux poids des modes · identité de Stein · score matching · KSD**

<!--en:a6c5f840-->
::: {.slide title="La constante de normalisation inextricable des modèles fondés sur l'énergie"}

<!--en:3fdccfb8-->
[Motivation : densités non normalisées]{.kicker}

<!--en:a701fe7c-->
Un **modèle fondé sur l'énergie (EBM)** définit $q_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})} / Z(\boldsymbol{\theta})$ avec l'intégrale de normalisation $Z(\boldsymbol{\theta}) = \int_{\mathbb{R}^n} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$ :

<!--en:f35d9090-->
- **Difficulté du maximum de vraisemblance et des GAN :** le maximum de vraisemblance exige le gradient inextricable $\nabla_{\boldsymbol{\theta}}\log Z(\boldsymbol{\theta})$, tandis que les GAN, la MMD et $W_1$ exigent un échantillonnage MCMC de Langevin coûteux selon $Q_{\boldsymbol{\theta}}$.

<!--en:dbba3c92-->
- **Échappatoire par le score :** dériver par rapport à l'entrée $\mathbf{x}$ élimine $\log Z(\boldsymbol{\theta})$ en une seule passe arrière.

<!--en:23e30755-->
::: {.slide title="La fonction de score élimine la constante de normalisation Z"}

<!--en:794f76ee-->
[Gradients de la log-densité]{.kicker}

<!--en:e6efab76-->
En tout point $\mathbf{x} \in \mathbb{R}^n$, le **score (de Stein)** pointe dans la direction de plus forte croissance de la log-densité :

<!--en:a8626570-->
- **Définition et invariance par rapport à $Z$ :** puisque $\nabla_{\mathbf{x}} \log Z = \mathbf{0}$ :
  $$s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$$

<!--en:7c9c5adf-->
- **Ressort de rappel gaussien :** pour $\mathcal{N}(\mu, \sigma^2)$, $s(x) = -\frac{x - \mu}{\sigma^2}$ ramène $x$ vers $\mu$ avec une raideur $1/\sigma^2$.

<!--en:7a8125e4-->
- **Relais dans un mélange :** pour $p(x) = \sum_k w_k p_k(x)$, la dérivation en chaîne pondère le score de chaque composante par sa responsabilité a posteriori $r_k(x) = \frac{w_k p_k(x)}{p(x)}$ :
  $$s(x) = \sum_k r_k(x)\,s_k(x)$$

<!--en:bbcc9bcd-->
::: {.slide title="Calcul stable des scores d'un mélange en code"}

<!--en:46a9f8d2-->
[Pondération des responsabilités dans le domaine logarithmique]{.kicker}

<!--en:1a7ce87f-->
Soustraire la plus grande log-composante $c_{\max}(x)$ empêche le soupassement des log-densités et des scores du mélange dans les queues :

<!--en:c996815c-->
::: {.slide title="La divergence de Fisher compare les champs de score"}

<!--en:12d20ac4-->
[Écart quadratique moyen entre scores]{.kicker}

<!--en:cf26f38e-->
La **divergence de Fisher** mesure la distance euclidienne quadratique moyenne entre le score des données $s_P(\mathbf{x})$ et le score du modèle $s_Q(\mathbf{x})$, moyennée sous la loi des données $P$ :

<!--en:a7ebf69b-->
- **Identité des indiscernables sur un support connexe :** on a clairement $D_{\textrm{F}}(P \| Q) \ge 0$. Si $p$ et $q$ sont strictement positives et lisses sur un domaine **connexe**, $s_P = s_Q$ $\implies$ $\nabla(\log p - \log q) = \mathbf{0}$ $\implies$ $p(\mathbf{x}) = c\,q(\mathbf{x})$, et $\int p = \int q = 1$ impose $c = 1$ ($P = Q$).

<!--en:bcc4d779-->
- **Dépendance à l'échelle des coordonnées (unités en $1/x^2$ contre nats sans dimension) :**
  Pour deux gaussiennes $\mathcal{N}(\mu_1, \sigma^2)$ et $\mathcal{N}(\mu_2, \sigma^2)$ séparées de $\Delta = |\mu_1 - \mu_2|$, la différence des scores vaut identiquement $\Delta/\sigma^2$, ce qui donne :
  $$D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4} \qquad \text{whereas} \qquad D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$$
  Doubler l'échelle des coordonnées ($x \mapsto 2x$) laisse $D_{\textrm{KL}}$ invariante mais divise $D_{\textrm{F}}$ par $4$.

<!--en:5f8a096b-->
::: {.slide title="L'angle mort des comparaisons par le score sur les poids des modes"}

<!--en:834a24eb-->
[Pourquoi la connexité du support est essentielle]{.kicker}

<!--en:64837436-->
Comparer $P_{0.7}$ et $P_{0.3}$ pour $P_w = w\,\mathcal{N}(-m, 1) + (1 - w)\,\mathcal{N}(m, 1)$ à une séparation $m = 5$ :

<!--en:0fc406f6-->
- **Scores identiques au cœur des deux modes :** près de $x \approx \pm m$, $\tanh(\pm m^2 - c_w) \approx \pm 1$ aussi bien pour $w = 0.7$ que pour $w = 0.3$, de sorte que $s_{0.7}(x) \approx s_{0.3}(x) \approx -(x \mp m)$.

<!--en:b42f2d68-->
- **Le désaccord se cache dans la vallée déserte :** en $x \approx 0$, $p(0) \approx 1.5 \times 10^{-6}$, ce qui fait s'effondrer $D_{\textrm{F}}(P_{0.7} \| P_{0.3}) \approx 4 \times 10^{-6} \approx 0$.

<!--en:d18390ab-->
::: {.slide title="Mesurer l'effondrement exponentiel de la divergence de Fisher"}

<!--en:76c5b72d-->
[Illustration par quadrature]{.kicker}

<!--en:49dbf667-->
Lorsque la séparation des modes $m$ croît de $1$ à $5$, $D_{\textrm{KL}}(P_{0.7} \| P_{0.3})$ converge vers la divergence des poids discrets $0.7\ln\frac{7}{3} + 0.3\ln\frac{3}{7} = 0.339\text{ nats}$, tandis que $D_{\textrm{F}}(P_{0.7} \| P_{0.3})$ s'effondre de quatre ordres de grandeur ($\sim e^{-m^2/2}$) :

<!--en:22456f9d-->
::: {.slide title="Comment le bruit multi-échelle corrige l'aveuglement aux poids des modes"}

<!--en:49a58abf-->
[Pourquoi les modèles de diffusion perturbent les données]{.kicker}

<!--en:f3525c67-->
- **Mélange non bruité ($\sigma_{\textrm{noise}} = 0$) :** les modes en $\pm 5$ sont séparés de $10\sigma$ avec une densité de vallée $p(0) = 1.5 \times 10^{-6}$, rendant $D_{\textrm{F}}$ aveugle aux poids de mélange $w$.

<!--en:18bb4b1b-->
- **Mélange bruité ($\sigma_{\textrm{noise}} = 2$) :** convoluer avec $\mathcal{N}(0, 2^2)$ élargit la variance à $\sigma_{\textrm{tot}}^2 = 5$ (séparation de $4.47\sigma$) et multiplie la densité dans la vallée par $10{,}000\times$ jusqu'à $1.5 \times 10^{-2}$.

<!--en:13b3a340-->
- **Recette de diffusion multi-échelle (Song et Ermon, 2019) :** un bruit fort comble les vallées pour apprendre les poids globaux des modes ; un bruit faible résout les formes locales.

<!--en:d6c0ce53-->
::: {.slide title="Développer la divergence de Fisher : le score inconnu des données"}

<!--en:0e0821cd-->
[L'obstacle de l'estimation sur échantillon]{.kicker}

<!--en:1a5cf760-->
Même sur un seul mode connexe, comment minimiser $D_{\textrm{F}}(P \| Q)$ lorsqu'on n'observe la loi des données $P$ que sous la forme d'un échantillon fini $\{x_i\}_{i=1}^N$ et qu'on ne dispose d'aucune formule pour le score des données $s_P(x)$ ?

<!--en:82924265-->
- **Développer le carré de l'écart de score en 1D :**
  $$D_{\textrm{F}}(P \| Q) = \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_P(x)^2\big]}_{\text{constant independent of } Q} - \underbrace{\mathbb{E}_{x \sim P}\big[s_P(x)\,s_Q(x)\big]}_{\text{cross term containing unknown } s_P} + \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_Q(x)^2\big]}_{\text{direct data average of model score}}$$

<!--en:5ee889cd-->
- **Isoler l'obstacle :** seul le terme croisé central $-\mathbb{E}_P[s_P(x)s_Q(x)]$ fait intervenir simultanément la pente inconnue des données $s_P(x) = p'(x)/p(x)$ et le modèle $Q$.

<!--en:551a115c-->
- **Idée clé :** puisque $p(x) s_P(x) = p'(x)$, le terme croisé s'écrit comme l'intégrale $-\int p'(x) s_Q(x)\,dx$, ce qui invite à intégrer par parties.

<!--en:f9825b70-->
::: {.slide title="Identité de Stein : intégration par parties sur les densités"}

<!--en:2219e63c-->
[Éliminer les dérivées inconnues]{.kicker}

<!--en:07b9091b-->
Pour toute densité lisse $p(x) > 0$ et toute fonction test $g(x)$ telle que $g(x)p(x) \to 0$ en $\pm\infty$ :

<!--en:7d133490-->
- **Démonstration en une ligne par intégration par parties :** comme $p'(x) = p(x)s_p(x)$, $\int g'(x)p(x)\,dx = [gp]_{-\infty}^\infty - \int g(x)p'(x)\,dx = -\mathbb{E}_p[g(x)s_p(x)]$.

<!--en:394d3a32-->
- **Lemme de Stein gaussien ($s_p(x) = -x$) :** $\mathbb{E}[g'(X)] = \mathbb{E}[Xg(X)]$ pour $X \sim \mathcal{N}(0, 1)$.

<!--en:61707000-->
::: {.slide title="Score matching de Hyvärinen via l'identité de Stein"}

<!--en:1e1a7ef0-->
[Entraîner des modèles non normalisés]{.kicker}

<!--en:eb6f7edd-->
Poser $g(x) = s_Q(x)$ dans l'identité de Stein remplace le terme croisé inconnu $-\mathbb{E}_P[s_P s_Q]$ par $+\mathbb{E}_P[s_Q'(x)]$ :

<!--en:c559df1f-->
- **Ni $Z$ ni $s_P$ ne sont requis :** minimiser $J(Q) = D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P\|s_P\|^2$ entraîne des modèles non normalisés directement sur des échantillons de données.

<!--en:e80e6cab-->
- **Géométrie des deux termes :** $\tfrac12\|s_Q\|^2$ ramène la pente vers $\mathbf{0}$ aux points de données, tandis que $\textrm{tr}(\nabla s_Q) < 0$ incurve la log-densité vers le bas pour former un pic.

<!--en:9b5709f3-->
::: {.slide title="Exemple résolu : ajuster une densité quartique non normalisée"}

<!--en:95382f59-->
[Score matching sous forme fermée]{.kicker}

<!--en:c8c3ab2e-->
Ajuster la densité quartique non normalisée $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ ($\theta > 0$) à des données $x_1, \ldots, x_N$ sans jamais calculer $Z(\theta) = \int_{-\infty}^\infty e^{-\theta x^4/4}\,dx$ :

<!--en:5e4bb706-->
- **Étape 1 (calculer le score du modèle et sa dérivée) :**
  $$s_Q(x) = \frac{d}{dx}\!\left(-\frac{\theta x^4}{4}\right) = -\theta x^3, \qquad s_Q'(x) = -3\theta x^2$$

<!--en:3e5a4f59-->
- **Étape 2 (former l'objectif empirique de score matching) :** en notant $\overline{f(x)} = \frac{1}{N}\sum_{i=1}^N f(x_i)$ :
  $$\hat{J}(\theta) = \overline{\frac{1}{2}s_Q(x)^2 + s_Q'(x)} = \frac{1}{2}\theta^2\,\overline{x^6} - 3\theta\,\overline{x^2}$$

<!--en:abdc70bd-->
- **Étape 3 (résoudre le polynôme du second degré en $\theta$) :** poser $\hat{J}'(\theta) = \theta\,\overline{x^6} - 3\overline{x^2} = 0$ fournit l'estimateur explicite $\hat{\theta}_{\textrm{SM}} = \frac{3\overline{x^2}}{\overline{x^6}}$ à partir de deux moments empiriques.
  *(Remarque : dans $\mathbb{R}^n$, le calcul de $\textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x})) = \sum_{i=1}^n \partial_{x_i} s_{Q,i}(\mathbf{x})$ exige $n$ passes arrière, ce qui motive le score matching par tranches et par débruitage au chapitre §{num:chap_diffusion} et dans §{sec_mdl-score-matching-diffusion-flow}.)*

<!--en:9ff97ebe-->
::: {.slide title="L'opérateur de Stein comme diagnostic d'adéquation"}

<!--en:8c16c026-->
[Tester des échantillons face à un score]{.kicker}

<!--en:5aa9da10-->
Que se passe-t-il si l'on inverse les rôles en appliquant l'identité de Stein au *modèle* $Q$ plutôt qu'aux données $P$ ? On définit l'**opérateur de Stein** linéaire $\mathcal{A}_Q$ du modèle $Q$ :

<!--en:a7e7c2ac-->
- **Test d'adéquation sans $Z$ ni échantillons du modèle :** étant donné des échantillons de données $x_1, \ldots, x_N \sim P$, si la moyenne empirique $\frac{1}{N}\sum_{i=1}^N (\mathcal{A}_Q g)(x_i)$ s'écarte significativement de $0$, on peut rejeter $P = Q$ à l'aide des seules valeurs $s_Q(x_i)$.

<!--en:88cc5aac-->
- **Ce que mesure réellement $\mathbb{E}_P[\mathcal{A}_Q g]$ :** puisque $P$ vérifie sa propre identité de Stein $\mathbb{E}_P[g'(x)] = -\mathbb{E}_P[s_P(x)g(x)]$, la substitution dans $\mathbb{E}_P[g' + s_Q g]$ donne :
  $$\mathbb{E}_{x \sim P}\big[(\mathcal{A}_Q g)(x)\big] = \mathbb{E}_{x \sim P}\Big[\big(s_Q(x) - s_P(x)\big)\,g(x)\Big]$$
  Chaque fonction test $g(x)$ sonde la projection de l'écart de score $s_Q - s_P$ sur $g$.

<!--en:19ba9dc6-->
::: {.slide title="Sonder en code des échantillons décalés et élargis"}

<!--en:8f8ff0e8-->
[Une fonction test unique comporte des angles morts]{.kicker}

<!--en:7cfa90f2-->
Tester $Q = \mathcal{N}(0, 1)$ ($s_Q(x) = -x$, soit $(\mathcal{A}_Q g)(x) = g'(x) - x g(x)$) sur $200{,}000$ tirages issus de $\mathcal{N}(0, 1)$, $\mathcal{N}(0.5, 1)$ et $\mathcal{N}(0, 4)$ montre pourquoi aucune fonction test unique $g$ ne suffit :

<!--en:e13f39a5-->
- Comme $P = \mathcal{N}(0, 4)$ présente un écart de score impair $s_Q(x) - s_P(x) = -x - (-x/4) = -\tfrac34 x$, la fonction paire $g(x) = 1$ s'intègre à $0$ et manque complètement une erreur d'un facteur $4\times$ sur la variance.

<!--en:ecb8b7ed-->
::: {.slide title="Écart de Stein à noyau (KSD) et noyau de Stein"}

<!--en:31727af7-->
[Supremum sur une boule d'un RKHS]{.kicker}

<!--en:a525b465-->
Maximiser $\mathbb{E}_P[(\mathcal{A}_Q g)(x)]$ sur la boule unité d'un RKHS $\|\mathbf{w}\|_2 \le 1$ conduit à l'**écart de Stein à noyau** :

<!--en:33c1e85d-->
- **Noyau de Stein $k_Q(x, x')$ :** n'utilise que le score du modèle $s_Q(x)$ et les dérivées de $k(x, x')$, testant ainsi l'adéquation à partir des seuls échantillons de données, sans $Z$ ni échantillonnage selon $Q$.

<!--en:db4ef684-->
::: {.slide title="Évaluer en code la U-statistique sans biais du KSD"}

<!--en:b8a28eb3-->
[Adéquation sans échantillonner selon Q]{.kicker}

<!--en:445d24dd-->
À partir d'un unique échantillon de $N = 2{,}000$ points tirés selon $P = \mathcal{N}(0, 1)$, la U-statistique hors diagonale $\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)}\sum_{i \neq j} k_Q(x_i, x_j)$ sépare nettement le vrai modèle des modèles décalé et quartique en n'utilisant que leurs scores $s_Q$ :

<!--en:ecd99da2-->
::: {.slide title="Taxonomie des familles de comparaisons de lois"}

<!--en:76d0f4d3-->
[Rapport, fonctions test, transport, score]{.kicker}

<!--en:600f94af-->
Dans §§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}, quatre familles de comparaisons de lois ont été construites :

<!--en:d02e6750-->
- **$f$-divergences ($\mathbb{E}_Q[f(p/q)]$) :** KL, KL inverse, $\chi^2$, Hellinger, JS, TV. Invariantes par changement d'échelle, mais figées sur des supports disjoints.

<!--en:d78fcfd3-->
- **Métriques de probabilité intégrales ($\sup_{g \in \mathcal{G}}(\mathbb{E}_P g - \mathbb{E}_Q g)$) :** TV ($|g| \le 1/2$), MMD (boule d'un RKHS), $W_1$ ($\textrm{Lip}_1$). Estimables directement à partir d'échantillons.

<!--en:fa74d0b8-->
- **Transport optimal ($\inf_\gamma \mathbb{E}_\gamma[c(x, y)]$) :** $W_1$, $W_2$ (FID), Sinkhorn. Sensible à la géométrie à toute distance.

<!--en:d214fa49-->
- **Fondées sur le score ($D_{\textrm{F}}, \mathrm{KSD}$) :** comparent $\nabla_{\mathbf{x}} \log q$ sans constante de normalisation $Z$, mais restent aveugles aux poids de modes éloignés.

<!--en:6b738290-->
::: {.slide title="Guide récapitulatif : choisir une perte d'entraînement"}

<!--en:6300d94a-->
[Adapter l'objectif aux capacités du modèle]{.kicker}

<!--en:458d902f-->
- **Densité normalisée explicite $q_{\boldsymbol{\theta}} > 0$ :** le maximum de vraisemblance minimise la **KL directe** (couverture des modes).

<!--en:059e8369-->
- **Densité $q_{\boldsymbol{\theta}}$ calculable + cible non normalisée $\tilde{p}$ :** l'inférence variationnelle (ELBO) minimise la **KL inverse** (recherche de mode).

<!--en:2c1f2751-->
- **Générateur implicite d'échantillons ou EBM :** utiliser la **MMD** (tests explicites à deux échantillons), **WGAN / Sinkhorn $W_1$** (gradients non évanescents loin des données) ou le **score matching / KSD** (sans constante de normalisation $Z$).

<!--en:01cfc43f-->
::: {.slide title="Vérification des acquis : échelle de Fisher, KSD, constantes de normalisation"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:02ff1e8c-->
Vérifier la maîtrise des comparaisons fondées sur le score :

<!--en:5ce00f2a-->
1. **Changement d'échelle des coordonnées ($D_{\textrm{F}}$ face à $D_{\textrm{KL}}$) :** calculer $D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4}$ et $D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$ pour $P = \mathcal{N}(0, 1)$ contre $Q = \mathcal{N}(1, 1)$, puis pour la paire aux coordonnées doublées $P = \mathcal{N}(0, 4)$ contre $Q = \mathcal{N}(2, 4)$. Pourquoi l'une change-t-elle et pas l'autre ?

<!--en:b2084bd1-->
2. **Prédiction explicite du KSD :** à l'aide de $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}[(s_Q - s_P)(x)k(x, x')(s_Q - s_P)(x')]$, calculer la valeur exacte dans la population de $\mathrm{KSD}^2$ entre les données $P = \mathcal{N}(0, 1)$ et le modèle décalé $Q = \mathcal{N}(1, 1)$ pour le noyau RBF $k(x, x') = e^{-(x-x')^2/2}$ ($\ell = 1$).

<!--en:3cf6ba6f-->
3. **Diagnostic d'un modèle fondé sur l'énergie :** étant donné un EBM $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$ de constante $Z$ inextricable et sans échantillonneur MCMC, ainsi qu'un jeu de données $\{\mathbf{x}_i\}_{i=1}^N \sim P$, lesquelles des quantités $D_{\textrm{KL}}(P \| Q)$, $\textrm{JS}$, $\textrm{MMD}$, $W_1$, $D_{\textrm{F}}$ et $\mathrm{KSD}$ peut-on calculer ou optimiser ?

<!--en:d36b3183-->
::: {.slide title="Vérification des acquis : échelle de Fisher, KSD, constantes de normalisation (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:b44fc459-->
1. **Changement d'échelle :** sur $\mathcal{N}(0,1)\|\mathcal{N}(1,1)$ ($\Delta=1, \sigma^2=1$), les deux valent $1/2$. Sur $\mathcal{N}(0,4)\|\mathcal{N}(2,4)$ ($\Delta=2, \sigma^2=4$), $D_{\textrm{KL}} = \frac{4}{2(4)} = 1/2$ reste invariante, tandis que $D_{\textrm{F}} = \frac{4}{2(16)} = 1/8$ diminue d'un facteur $4\times$ car les scores ont la dimension de $1/x$.

<!--en:260a7b6c-->
2. **KSD décalé :** comme $s_P(x) = -x$ et $s_Q(x) = -(x-1)$, l'écart de score vaut $s_Q(x) - s_P(x) = 1$ partout. Ainsi, $\mathrm{KSD}^2 = \mathbb{E}_{X, X' \sim \mathcal{N}(0,1)}[e^{-(X-X')^2/2}] = (1 + 2/1)^{-1/2} = 1/\sqrt{3} \approx 0.577$ (puisque $X - X' \sim \mathcal{N}(0, 2)$).

<!--en:bb3065ee-->
3. **Diagnostic de l'EBM :** $\mathrm{KSD}^2(P, Q)$ se calcule directement, et $D_{\textrm{F}}(P \| Q)$ s'optimise à la constante des données $\tfrac12\mathbb{E}_P[s_P^2]$ près via le score matching de Hyvärinen. La divergence KL directe exige $Z$, tandis que JS, la MMD et $W_1$ exigent des échantillons tirés selon $Q$.

<!--en:00ef99f1-->
::: {.slide title="Résumé : comparaisons et objectifs fondés sur le score"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:5ced5987-->
| Concept / méthode | Formule mathématique | Propriété clé / exigence | Rôle en apprentissage profond et limite |

<!--en:7e2e701f-->
| **Score de Stein** | $s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$ | Élimine la constante de normalisation $Z = \int e^{-E(\mathbf{x})}\,d\mathbf{x}$ | Champ de vecteurs de forces de rappel vers les modes de forte densité |

<!--en:e7db5c7b-->
| **Divergence de Fisher** | $D_{\textrm{F}}(P \| Q) = \tfrac12\mathbb{E}_P[\|s_P(\mathbf{x}) - s_Q(\mathbf{x})\|_2^2]$ | Unités en $1/x^2$ ; $0 \iff P = Q$ sur un support connexe | Décroît en $\sim e^{-m^2/2}$ sur des modes isolés aux poids permutés |

<!--en:7962e9c8-->
| **Identité de Stein** | $\mathbb{E}_{x \sim p}[g'(x) + g(x)s_p(x)] = 0$ | Intégration par parties sous l'hypothèse $g(x)p(x) \to 0$ | Convertit des dérivées de densité inconnues en espérances empiriques |

<!--en:d836eaa3-->
| **Score matching** | $J(Q) = \mathbb{E}_P[\tfrac12\|s_Q(\mathbf{x})\|_2^2 + \textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x}))]$ | Égal à $D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P[\|s_P\|^2]$ | Entraîne les EBM et modèles de diffusion (avec bruit multi-échelle) sans $Z$ |

<!--en:37f7cd04-->
| **Écart de Stein à noyau (KSD)** | $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x,x' \sim P}[k_Q(x, x')]$ | Écart de score lissé par noyau $\mathbb{E}_P[\Delta s(x) k(x,x') \Delta s(x')]$ | Test d'adéquation non paramétrique n'exigeant que $s_Q$ et des échantillons de données |
