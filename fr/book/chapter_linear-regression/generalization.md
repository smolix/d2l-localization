<!--en:7ea9f141-->
# Généralisation

<!--en:b5997d01-->
Imaginons deux étudiantes, Ellie et Irène, qui préparent un examen final de statistique en s'exerçant sur d'anciens sujets. Ellie mémorise mot pour mot chaque question passée et sa réponse numérique exacte ; évaluée sur ces sujets d'entraînement, elle obtient 100 %. Irène cherche au contraire à comprendre les concepts et formules sous-jacents ; elle obtient 92 % sur les questions d'entraînement en raison de quelques étourderies de calcul, mais le jour de l'examen final comportant des exercices inédits, Irène décroche 90 % tandis qu'Ellie perd pied.

<!--en:9313bc46-->
Les modèles d'apprentissage automatique sont confrontés au même clivage. Notre objectif ultime n'est jamais simplement d'obtenir un bon score sur le *jeu d'entraînement* fini dont nous disposons déjà ; il consiste à formuler des prédictions exactes sur des exemples inédits tirés de la population générale, propriété appelée *généralisation*. Dans notre régression linéaire synthétique précédente, nous avons ajusté 3 paramètres sur 1000 exemples, de sorte que toute mémorisation était impossible et que la perte d'entraînement suivait étroitement la perte de validation. Dès qu'une classe de modèles devient assez riche pour épouser individuellement les points de données, toutefois, ramener l'erreur d'entraînement à zéro peut *dégrader* les prédictions sur de nouvelles données. Dans cette section, nous formalisons la distinction entre erreur d'entraînement et erreur de généralisation, illustrons le *sous-apprentissage* et le *surapprentissage* par l'ajustement de courbes polynomiales, explicitons la *décomposition biais-variance*, puis introduisons les *jeux de validation* et la *validation croisée à $K$ plis* pour effectuer une sélection de modèle rigoureuse.

<!--en:cd72bf41-->
## Erreur d'entraînement et erreur de généralisation

<!--en:2c48fcfa-->
En apprentissage supervisé, nous supposons que nos exemples d'entraînement ainsi que les futurs exemples de test rencontrés lors du déploiement sont tirés indépendamment selon une même distribution de probabilité sous-jacente $P(\mathbf{x}, y)$ : c'est l'hypothèse de données *indépendantes et identiquement distribuées* (i.i.d.).

<!--en:1c5db665-->
Étant donné un jeu de données d'entraînement fini $\mathcal{D} = \{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$ composé de $n$ exemples tirés i.i.d. selon $P$, l'*erreur d'entraînement* (ou *risque empirique*) d'un prédicteur $f$ pour la perte $l$ est la moyenne empirique sur $\mathcal{D}$ :

<!--en:4bb91793-->
À l'inverse, l'*erreur de généralisation* (ou *risque réel* / *risque de population*) est l'espérance de la perte sur un nouvel exemple $(\mathbf{x}, y)$ tiré selon $P$ :

<!--en:c430f55b-->
Nous cherchons une fonction $f$ qui minimise le risque réel $R[f]$, mais nous n'avons jamais directement accès à la loi $P$ : nous n'observons que l'échantillon fini $\mathcal{D}$, de sorte que notre algorithme d'entraînement minimise à la place $R_{\textrm{emp}}[f]$ : c'est le principe de *minimisation du risque empirique*.

<!--en:fc0cd05c-->
Pourquoi $R_{\textrm{emp}}[\hat{f}]$ peut-il sous-estimer $R[\hat{f}]$ aussi fortement ? Si nous avions fixé à l'avance une fonction $f$ *déterminée*, avant d'observer $\mathcal{D}$, alors d'après la loi des grands nombres $R_{\textrm{emp}}[f]$ constituerait un estimateur sans biais de $R[f]$ affecté de fluctuations d'ordre $1/\sqrt{n}$. Or notre modèle entraîné $\hat{f}$ n'est *pas* fixé indépendamment de $\mathcal{D}$ : il a été spécifiquement sélectionné au sein de toute une classe de modèles $\mathcal{F}$ afin de minimiser l'erreur sur $\mathcal{D}$. Dès que $\mathcal{F}$ est suffisamment souple pour s'accrocher aux aléas accidentels du bruit présent dans $\mathcal{D}$, l'erreur d'entraînement $R_{\textrm{emp}}[\hat{f}]$ subit un biais optimiste vers le bas par rapport au risque réel $R[\hat{f}]$ (exercice :exref:`ex_generalization-optimism`). Pour mesurer honnêtement $R[\hat{f}]$, nous devons évaluer $\hat{f}$ sur un *jeu de test* (ou *jeu de validation*) indépendant mis de côté, $\mathcal{D}'$, qui n'a joué aucun rôle dans l'ajustement de ses paramètres.

<!--en:4a3f835e-->
## Sous-apprentissage et surapprentissage

<!--en:a1bcfabb-->
Comparer l'erreur d'entraînement à l'erreur de validation permet de diagnostiquer deux modes de défaillance opposés :

<!--en:cd9d45aa-->
- **Sous-apprentissage (biais élevé) :** le modèle est trop rigide pour saisir la tendance réelle sous-jacente aux données, si bien que l'erreur d'entraînement *et* l'erreur de validation demeurent toutes deux élevées et proches l'une de l'autre.

<!--en:634b0b44-->
- **Surapprentissage (variance élevée) :** le modèle est tellement souple relativement à la taille du jeu de données qu'il ajuste le bruit aléatoire des exemples d'entraînement en plus du signal ; l'erreur d'entraînement devient infime tandis que l'erreur de validation grimpe bien plus haut, creusant un large *écart de généralisation* $R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$.

<!--en:086d9497-->
### Ajustement de courbes polynomiales

<!--en:b34799c2-->
Nous pouvons observer à l'œuvre le sous-apprentissage, l'ajustement équilibré et le surapprentissage catastrophique sans quitter la régression linéaire. Supposons qu'une entrée scalaire $x$ soit tirée uniformément sur $[-1, 1]$ et que la vraie étiquette soit engendrée par une courbe lisse augmentée d'un bruit gaussien,

<!--en:91d838d4-->
avec $\sigma = 0.1$. Notons que le plancher irréductible de bruit dans la population pour l'erreur quadratique $(\hat{y} - y)^2$ vaut $\sigma^2 = 0.01$ : même la vraie fonction $f^*(x)$ subit une erreur quadratique espérée de $0.01$ en raison du bruit imprévisible $\epsilon$.

<!--en:c2c23688-->
Pour ajuster une fonction courbe à l'aide de la régression linéaire, nous envoyons l'entrée scalaire $x$ sur un vecteur de *caractéristiques polynomiales* monomiales $(1, x, x^2, \ldots, x^k)^\top \in \mathbb{R}^{k+1}$. Un polynôme de degré $k$

<!--en:c5d98834-->
est non linéaire en $x$, mais **linéaire par rapport aux poids $\mathbf{w} = (w_0, \ldots, w_k)^\top$**. Nous pouvons ainsi ajuster tout polynôme de degré $k$ sur $n$ points d'entraînement en construisant la matrice de Vandermonde $\mathbf{X} \in \mathbb{R}^{n \times (k+1)}$ de coefficients $X_{ij} = (x^{(i)})^j$ et en appelant `lstsq` (exactement comme à la :numref:`subsec_linear-regression-analytic-solution`). Engendrons $n = 20$ points d'entraînement et $1{,}000$ points de test (assez pour estimer fidèlement l'erreur de test), puis comparons trois degrés : $k = 1$ (une droite), $k = 3$ (une cubique) et $k = 19$ (un polynôme de degré 19 comptant $20$ paramètres pour $20$ points) :

<!--en:9b3ff767-->
Ci-dessous, `features(x, d)` construit la matrice de design $[1, x, \ldots, x^d]$, `fit_degree` calcule les poids exacts des moindres carrés et `mse` évalue l'erreur quadratique moyenne ordinaire (en omettant le facteur $\frac{1}{2}$ afin que le plancher de bruit se situe exactement en $\sigma^2 = 0.01$) :

<!--en:9695510b-->
Traçons les ajustements de degrés $1$, $3$ et $19$ face aux $20$ points d'entraînement bruités et à la vraie cubique :

<!--en:1d9b90b0-->
Ces trois panneaux résument à eux seuls les deux grands modes de défaillance classiques de l'apprentissage supervisé :

<!--en:d83a0a22-->
- **Degré $k = 1$ (sous-apprentissage) :** une droite ne peut s'incurver pour épouser la cubique en forme de S ; elle manque aussi bien les points d'entraînement que les points de test.

<!--en:9091c11c-->
- **Degré $k = 3$ (bien adapté) :** une cubique possède exactement la souplesse de $f^*$ ; son ajustement ne se distingue pratiquement pas de la vraie courbe.

<!--en:7c44acf5-->
- **Degré $k = 19$ (surapprentissage) :** avec $k + 1 = 20$ paramètres et $n = 20$ points d'entraînement distincts, le polynôme dispose d'assez de degrés de liberté pour interpoler chacun des points d'entraînement (exercice :exref:`ex_generalization-exact-polynomial`). Entre les points de données, toutefois, la courbe oscille violemment, faisant exploser l'erreur de test de plusieurs ordres de grandeur.

<!--en:7dafdefa-->
Qu'advient-il des poids appris $w_j$ eux-mêmes lorsque le polynôme surapprend ? Affichons l'erreur d'entraînement, l'erreur de test ainsi que la plus grande valeur absolue des poids $\max_j |\hat{w}_j|$ pour chacun des trois degrés :

<!--en:b0f77b78-->
Bien que les valeurs exactes varient légèrement d'un tirage aléatoire à l'autre, le contraste est saisissant. Le degré $1$ subit de fortes erreurs sur les deux sous-ensembles (une erreur quadratique moyenne de test voisine de $2$, soit environ $200\times$ le plancher de bruit $\sigma^2 = 0.01$). Le degré $3$ abaisse à la fois l'erreur d'entraînement et l'erreur de test jusqu'au plancher $\sigma^2 = 0.01$, avec un plus grand poids proche du vrai coefficient dominant $5.6$. Le degré $19$ fait plonger l'erreur d'entraînement bien en dessous du plancher de bruit – essentiellement à zéro – tandis que son erreur de test explose de plusieurs ordres de grandeur. L'examen de ses poids en révèle le mécanisme : le degré $19$ repose sur d'immenses coefficients positifs et négatifs qui se compensent délicatement aux $20$ entrées d'entraînement et divergent partout ailleurs.

<!--en:50796478-->
Balayer tous les degrés de $1$ à $19$ met en évidence la transition complète sur une échelle logarithmique :

<!--en:331518a3-->
Lorsque $k$ croît, l'erreur d'entraînement décroît de façon monotone (puisque l'ajout de $x^{k+1}$ ne fait qu'agrandir le sous-espace de fonctions accessible aux moindres carrés), plongeant bien en dessous de $\sigma^2$ dès $k = 19$. L'erreur de test, à l'inverse, dessine une **courbe en U** classique : elle chute brusquement jusqu'à son minimum en $k = 3$ (ou un degré voisin) à mesure que disparaît le sous-apprentissage, puis remonte de plusieurs ordres de grandeur lorsque les puissances supplémentaires de $x$ ajustent le bruit aléatoire de nos 20 points d'entraînement. Comme $x^{17}$ et $x^{19}$ sont presque indiscernables sur $[-1, 1]$, l'ajustement de haut degré compense d'immenses multiples positifs de l'un par d'immenses multiples négatifs de l'autre pour se faufiler à travers les 20 points bruités, une instabilité que nous corrigerons directement par décroissance des poids à la :numref:`sec_weight_decay`.

<!--en:78261cde-->
### Biais et variance

<!--en:ab554fd4-->
Pourquoi la complexité du modèle engendre-t-elle une courbe de généralisation en U ? Décomposons l'erreur quadratique espérée d'un modèle $\hat{f}_{\mathcal{D}}$ entraîné sur un jeu de données aléatoire $\mathcal{D}$ en un point de test $x$ où $y = f^*(x) + \epsilon$ (avec $\mathbb{E}[\epsilon] = 0$, $\mathrm{Var}(\epsilon) = \sigma^2$ et $\epsilon$ indépendant de $\mathcal{D}$). Notons $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$ le prédicteur moyen sur l'ensemble des jeux d'entraînement possibles de taille $n$. En ajoutant et retranchant $f^*(x)$ et $\bar{f}(x)$ dans $\mathbb{E}_{\mathcal{D}, \epsilon}[(\hat{f}_{\mathcal{D}}(x) - y)^2]$ et en remarquant que les termes croisés s'annulent, on obtient la célèbre *décomposition biais-variance* :

<!--en:35f2b920-->
L'erreur de test espérée de tout modèle est la somme de trois termes positifs ou nuls :

<!--en:79ddc690-->
1. **Biais au carré $(\bar{f}(x) - f^*(x))^2$ :** mesure à quelle distance le modèle ajusté *en moyenne* (même moyenné sur une infinité de jeux de données d'entraînement) demeure de la vraie fonction $f^*(x)$. Les modèles rigides (comme une droite $k = 1$ face à une cubique) présentent un biais élevé.

<!--en:2280d8c0-->
2. **Variance $\mathbb{E}_{\mathcal{D}}[(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x))^2]$ :** mesure la sensibilité avec laquelle le modèle ajusté fluctue d'un échantillon d'entraînement aléatoire $\mathcal{D}$ au suivant. Les modèles trop flexibles ($k = 12$) oscillent fortement à chaque nouveau tirage de 20 points, souffrant d'une variance considérable.

<!--en:0310920f-->
3. **Bruit irréductible $\sigma^2$ :** la variance de l'étiquette $y$ autour de $f^*(x)$ elle-même, qu'aucun prédicteur ne peut jamais battre.

<!--en:37273f6a-->
Dans notre expérience polynomiale, nous pouvons mesurer directement ces trois termes. Gardons fixées les $20$ entrées d'entraînement et ne retirons que le bruit de leurs étiquettes. Comme les poids des moindres carrés dépendent linéairement de $\mathbf{y}$ et que le bruit est d'espérance nulle, l'ajustement moyen $\bar{f}$ coïncide simplement avec l'ajustement sur les étiquettes sans bruit $f^*(x^{(i)})$, ce qui fournit exactement le biais au carré ; réajuster le modèle sur $200$ tirages indépendants du bruit d'entraînement permet d'estimer la variance en chaque point de test :

<!--en:763db1e2-->
Voyez avec quelle netteté ces courbes expliquent la forme en U de l'erreur de test : le biais au carré est élevé aux degrés $1$ et $2$, puis s'effondre à zéro au degré $3$ (première famille assez riche pour contenir la cubique). La variance, quant à elle, croît à chaque degré supplémentaire, débutant autour de $\sigma^2(k+1)/n$ (la variance du bruit multipliée par le nombre de paramètres par exemple ; voir l'exercice :exref:`ex_generalization-optimism`) avant de dépasser le plancher de bruit de plusieurs ordres de grandeur. Le sous-apprentissage est une erreur dominée par le *biais* ; le surapprentissage est une erreur dominée par la *variance*. Le compromis idéalisé représenté dans la :numref:`fig_capacity_vs_error` se retrouve dans toute la statistique classique et l'apprentissage automatique : l'erreur d'entraînement diminue régulièrement avec la complexité, tandis que l'erreur de test atteint son minimum en un point d'équilibre intermédiaire (sans jamais descendre sous $\sigma^2$).

<!--en:4dd70eaf-->
![Erreur d'entraînement et erreur de test en fonction de la complexité du modèle. À gauche de la meilleure complexité, le modèle est en sous-apprentissage et les deux erreurs sont élevées ; à droite, il est en surapprentissage, son erreur d'entraînement passe sous le niveau de bruit et l'écart de généralisation s'élargit.](../img/mdl-gen-capacity-error.svg)

<!--en:c3e400e7-->
### Complexité du modèle

<!--en:affdfaae-->
Comme le résume schématiquement la :numref:`fig_capacity_vs_error`, accroître la complexité (ou capacité) d'un modèle réduit le biais tout en augmentant la variance. La meilleure performance de généralisation se situe au point d'équilibre où la somme du biais au carré et de la variance atteint son minimum. Dans les modèles paramétriques classiques, la complexité est régie par le nombre de paramètres $p$ et la norme des poids $\|\mathbf{w}\|$ ; en apprentissage profond (:numref:`sec_generalization_deep`), nous verrons comment la régularisation, la conception architecturale et l'échelle des jeux de données remodèlent cette courbe.

<!--en:26c55598-->
### Taille du jeu de données

<!--en:496a1fa8-->
Outre la limitation de la complexité du modèle, le moyen le plus direct d'écraser la variance consiste à recueillir *davantage de données d'entraînement*. Pour un degré polynomial fixé $k$, ajuster le modèle sur $n = 1{,}000$ points au lieu de $n = 20$ moyenne le bruit aléatoire et stabilise proprement même les coefficients de haut degré (avec une variance d'estimation qui décroît en $(k + 1)\sigma^2 / n$). Observons la réaction des degrés $1$, $3$ et $19$ lorsque nous faisons croître un nouveau jeu d'entraînement de $n = 20$ à $n = 1{,}000$ exemples :

<!--en:1c35303b-->
Le contraste est frappant. Agrandir le jeu de données sauve spectaculairement le polynôme de degré 19 en surapprentissage : son erreur de test chute de plusieurs ordres de grandeur dès $n = 100$, et pour $n = 1{,}000$ il rejoint la vraie cubique. Pendant ce temps, la droite en sous-apprentissage ne bouge presque pas (son erreur de test reste bloquée autour de $2$) : recueillir davantage de données réduit la *variance*, mais ne peut jamais corriger le *biais*. Un modèle n'est jamais « trop complexe » dans l'absolu ; il n'est trop complexe que *relativement au signal et aux données disponibles pour le contraindre*. Ce principe d'échelle est l'une des grandes raisons de l'essor de l'apprentissage profond dès que les jeux de données numériques massifs se sont généralisés, même si les réseaux profonds apporteront d'importantes nuances à la courbe classique à la :numref:`sec_generalization_deep`.

<!--en:74c55b18-->
## Sélection de modèle

<!--en:c9b2f4f2-->
### Jeux de validation

<!--en:1cc150eb-->
Dans notre expérience synthétique, nous connaissions $f^*(x)$ et pouvions engendrer 1000 points de test à volonté. Dans un problème réel, comment choisir les hyperparamètres tels que le degré polynomial $k$, le taux d'apprentissage $\eta$ ou l'intensité de décroissance des poids $\lambda$ ?

<!--en:07709ba8-->
Nous ne pouvons jamais choisir les hyperparamètres en minimisant l'erreur d'entraînement, car celle-ci favorise systématiquement le modèle le plus complexe et le plus sujet à la mémorisation ($k = 19$). Nous ne devons pas non plus régler les hyperparamètres en consultant à répétition le *jeu de test* final, ce qui ferait fuiter le bruit du jeu de test dans nos choix de conception (:numref:`chap_classification_generalization`). À la place, nous répartissons les données disponibles en trois sous-ensembles disjoints :

<!--en:f7043caa-->
1. **Jeu d'entraînement :** utilisé pour ajuster les paramètres du modèle $(\mathbf{w}, b)$ pour chaque configuration candidate d'hyperparamètres.

<!--en:5236b1b2-->
2. **Jeu de validation :** utilisé pour comparer les configurations candidates d'hyperparamètres et retenir la meilleure lors de la *sélection de modèle*.

<!--en:e184c8d0-->
3. **Jeu de test :** conservé à l'écart et évalué *une seule fois* tout à la fin afin de fournir une estimation sans biais de l'erreur de généralisation du modèle sélectionné.

<!--en:aeef62b2-->
### Validation croisée

<!--en:37bff4b9-->
Lorsqu'un jeu de données est de petite taille (disons $n = 20$ ou $n = 100$ dossiers cliniques), prélever un jeu de validation fixe de 20 % laisse trop peu d'exemples pour entraîner et trop peu pour valider de manière fiable. La *validation croisée à $K$ plis* (:numref:`fig_kfold_cv`) confie un double rôle à chaque exemple. Nous partitionnons aléatoirement le jeu de données en $K$ sous-ensembles disjoints de même taille, appelés *plis*, $\mathcal{D}_1, \ldots, \mathcal{D}_K$ (typiquement $K = 5$ ou $K = 10$). Au tour $i \in \{1, \ldots, K\}$, nous entraînons le modèle à partir de zéro sur les $K - 1$ plis $\mathcal{D} \setminus \mathcal{D}_i$ et évaluons sa perte de validation sur le pli mis de côté $\mathcal{D}_i$. La moyenne des $K$ pertes hors échantillon donne le score de validation croisée à $K$ plis, et une fois le meilleur hyperparamètre retenu, nous réentraînons le modèle sur la totalité des $n$ exemples. (Dans le cas extrême $K = n$, appelé *validation croisée à un élément mis de côté* (leave-one-out), chaque pli se réduit à un unique point de données ; pour les moindres carrés linéaires, une remarquable identité algébrique calcule les $n$ résidus correspondants à partir d'un *seul* ajustement sans réentraîner $n$ fois : voir l'exercice :exref:`ex_generalization-leave-one-out-shortcut`.)

<!--en:c6002132-->
![Dans la validation croisée à $K$ plis ($K = 5$ illustré ici), le jeu de données est partitionné en $K$ plis ; chaque tour met un pli de côté pour la validation (en orange) et entraîne le modèle sur les $K - 1$ plis restants.](../img/mdl-mlp-kfold.svg)

<!--en:61f923f5-->
Les plis doivent provenir d'une permutation *aléatoire*, car les jeux de données réels arrivent souvent triés, et avec des plis de seulement quatre points un découpage unique reste bruité. Aussi `kfold_splits` ci-dessous tire-t-elle dix partitions aléatoires indépendantes en $K = 5$ plis (validation croisée *répétée*), tandis que `cv_error` moyenne l'erreur de validation d'un ajustement polynomial sur l'ensemble de leurs plis :

<!--en:81726eba-->
Sélectionnons le degré polynomial en n'utilisant strictement que les $20$ exemples d'entraînement, en évaluant chaque degré sur les mêmes plis pour garantir une comparaison équitable, et vérifions à quel point ce choix s'approche du véritable optimum sur le jeu de test (que la validation croisée ne voit jamais) :

<!--en:74e4b441-->
Traçons la courbe de validation croisée à 5 plis juste à côté de la courbe d'erreur de test sur l'ensemble des 19 degrés :

<!--en:77649078-->
Sans jamais jeter le moindre coup d'œil au jeu de test, la validation croisée répétée à 5 plis localise de façon fiable le fond de la cuvette de l'erreur de test, sélectionnant le plus souvent le degré $3$ ou parfois un degré voisin dont l'erreur de test est pratiquement indiscernable. Près du minimum, les deux courbes restent proches à un petit facteur près, la validation croisée étant naturellement un peu plus bruitée puisqu'elle moyenne sur $20$ points au lieu de $1{,}000$. Aux degrés élevés, les deux courbes s'envolent de plusieurs ordres de grandeur. La validation croisée a même une raison de remonter plus tôt que l'erreur de test : chaque pli ne s'entraîne que sur $16$ points au lieu de $20$, de sorte que le degré $15$ interpole déjà les $16$ points d'entraînement, et tout point de validation proche des bords de $[-1, 1]$ tombe hors de la plage ajustée où les polynômes de haut degré explosent. Sur un unique tirage de $20$ points, toutefois, l'une ou l'autre courbe peut remonter la première.

<!--en:6198c14f-->
Comment choisir $K$ ? Comme chaque pli ne s'entraîne que sur une fraction $(K - 1) / K$ du jeu de données, le modèle ajusté y est légèrement moins bon qu'un modèle entraîné sur la totalité des $n$ exemples, ce qui confère à la validation croisée à $K$ plis un léger biais pessimiste (l'exercice :exref:`ex_generalization-fold-cross-validation` le calcule exactement). Pousser jusqu'à $K = n$ (validation croisée à un élément mis de côté) élimine presque entièrement ce biais. Pour un algorithme d'apprentissage général, cela exige cependant $n$ ajustements distincts par candidat. De plus, pour un apprenant instable tel qu'un arbre de décision, où retirer un seul exemple peut modifier tout le modèle, ses $n$ jeux d'entraînement quasi identiques peuvent rendre l'estimation plus bruitée que celle d'un découpage plus grossier. C'est pourquoi $K = 5$ ou $K = 10$ constitue le choix habituel lorsque chaque ajustement est coûteux :cite:`Kohavi.1995`. Les moindres carrés ne sont ni coûteux ni instables : un seul ajustement fournit les $n$ résidus à un élément mis de côté, et la solution varie continûment avec les données.

<!--en:8ae8eea5-->
Mesurons le biais et la dispersion pour notre cubique. Sur chacun de 500 nouveaux jeux d'entraînement de 20 points, nous ajustons la cubique sur la totalité des 20 points et relevons son erreur de test, ainsi que trois estimations de cette erreur n'utilisant que ces 20 points : la validation à un élément mis de côté ($K = 20$, un point par pli), la validation à 5 plis sur un seul découpage aléatoire, et la validation à 5 plis répétée sur dix découpages :

<!--en:cab2d4c8-->
En moyenne, l'estimation à un élément mis de côté tombe tout près de l'erreur de test, à moins d'un dixième environ. Les deux estimations à 5 plis se situent au-dessus de l'estimation à un élément mis de côté, traduisant le biais pessimiste d'un entraînement sur 16 points au lieu de 19. Parmi les trois estimations par validation croisée, la méthode à un élément mis de côté présente également le plus faible écart-type sur les 500 tirages, de sorte que l'idée reçue selon laquelle elle serait plus bruitée ne se vérifie pas ici. Répéter dix fois le découpage à 5 plis resserre sa dispersion, sans toutefois rejoindre celle de la validation à un élément mis de côté : l'essentiel de la variabilité provient de l'aléa sur les 20 points tirés, et non de la manière de les découper. Pour les moindres carrés, la validation à un élément mis de côté est donc à la fois économique et la plus précise des trois ; pour les réseaux des chapitres suivants, où un seul entraînement prend des minutes ou des heures, un découpage en quelques plis demeure le choix pratique.

<!--en:0e4d0f3f-->
Sélectionner un degré polynomial discret a fonctionné ici parce que nos caractéristiques suivaient une hiérarchie naturelle $1, x, x^2, \ldots, x^k$. Que faire lorsqu'un jeu de données comporte des centaines de caractéristiques non ordonnées sans manière évidente d'écarter les colonnes une par une ? À la :numref:`sec_weight_decay`, nous remplacerons la sélection discrète de caractéristiques par une pénalité continue sur la norme des poids.

<!--en:30ac03ff-->
## Résumé

<!--en:3be107a9-->
L'apprentissage supervisé minimise le risque empirique $R_{\textrm{emp}}[f]$ sur un échantillon d'entraînement fini tout en visant un faible risque de population $R[f] = \mathbb{E}[l(f(\mathbf{x}), y)]$ sur des données inédites. Comme l'optimisation choisit $\hat{f}$ spécifiquement pour s'ajuster au jeu d'entraînement, $R_{\textrm{emp}}[\hat{f}]$ subit un biais optimiste vers le bas dès que la classe de modèles est assez flexible pour absorber le bruit des étiquettes. L'erreur quadratique de test espérée se décompose en biais au carré, variance d'estimation et bruit irréductible $\sigma^2$ : les modèles rigides sont en sous-apprentissage avec un biais élevé, les modèles trop flexibles sur de petits échantillons sont en surapprentissage avec une variance élevée, et collecter davantage de données d'entraînement réduit la variance en $1/n$ sans diminuer le biais. Comme l'erreur d'entraînement favorise toujours la mémorisation et que des consultations répétées contaminent le jeu de test final, les hyperparamètres doivent être choisis sur un jeu de validation mis de côté ou par validation croisée à $K$ plis.

<!--en:2294243a-->
## Exercices

<!--en:f38db785-->
1. **Quand l'hypothèse i.i.d. échoue.** Donnez trois exemples dans lesquels des observations dépendantes rendent déconseillé de traiter un jeu de données comme i.i.d. Pour chacun d'eux, indiquez si un découpage aléatoire entraînement/validation surestime ou sous-estime l'erreur de généralisation, et décrivez un découpage qui évite ce problème.

<!--en:84574531-->
1. **Régression polynomiale exacte.** Montrez que lorsque les $n$ entrées d'entraînement $x^{(1)}, \ldots, x^{(n)}$ sont distinctes, un polynôme de degré $n-1$ ajuste exactement les $n$ étiquettes, et précisez où intervient le caractère distinct des entrées. Que renvoient les moindres carrés lorsque deux entrées coïncident mais que leurs étiquettes diffèrent ?
   :exlabel:`ex_generalization-exact-polynomial`

<!--en:81da4550-->
1. [code] **Une meilleure base pour le degré 19.** Les puissances élevées $x^{17}$ et $x^{19}$ diffèrent de moins de 0,05 partout sur $[-1, 1]$, si bien que les colonnes de `features(x, 19)` sont presque colinéaires. Les polynômes de Tchebychev $T_0, \ldots, T_{19}$ engendrent le même espace de fonctions tout en restant compris entre $-1$ et $1$ sur l'intervalle.
    1. Prédisez d'abord : si nous ajustons un polynôme de degré 19 aux 20 points d'entraînement dans la base de Tchebychev, lesquelles parmi l'erreur d'entraînement, l'erreur de test et la plus grande valeur absolue des poids changeront, et dans quelle proportion ?
    1. Vérifiez votre prédiction sur plusieurs exécutions : remplacez `features(x, 19)` par `np.polynomial.chebyshev.chebvander(x, 19)` aussi bien pour les entrées d'entraînement que de test, puis comparez les nombres de conditionnement (`np.linalg.cond`) des deux matrices de design, les erreurs d'entraînement et de test ainsi que les plus grands poids.
    1. Expliquez pourquoi les deux ajustements définissent le même polynôme en arithmétique exacte, et quelles valeurs diffèrent en float64 et pourquoi. Cette meilleure base sauve-t-elle le degré 19 sur 20 points ? Qu'indique votre réponse quant à l'amplitude des poids comme mesure de complexité ?
   :exlabel:`ex_generalization-chebyshev-basis`

<!--en:dd082c3f-->
1. **Optimisme de l'erreur d'entraînement.** ● Considérez les moindres carrés avec une matrice de design fixée $\mathbf{X}$ de taille $n \times p$ de plein rang colonne et des étiquettes $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$, dont les termes de bruit sont indépendants, d'espérance nulle et de variance $\sigma^2$. Les prédictions ajustées s'écrivent $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$ avec $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$.
    1. Montrez que l'erreur d'entraînement espérée vaut $\mathbb{E}[\|\mathbf{y} - \hat{\mathbf{y}}\|^2]/n = \sigma^2 (n - p)/n$. Indication : $\mathbf{y} - \hat{\mathbf{y}} = (\mathbf{I} - \mathbf{H})\boldsymbol{\epsilon}$, et la trace de $\mathbf{I} - \mathbf{H}$ vaut $n - p$.
    1. Tirez de nouvelles étiquettes $\mathbf{y}' = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}'$ aux mêmes entrées. Montrez que l'erreur espérée de $\hat{\mathbf{y}}$ sur celles-ci vaut $\sigma^2 (n + p)/n$, de sorte que l'erreur d'entraînement la sous-estime de $2\sigma^2 p/n$. Montrez que $\sigma^2 p/n$ représente la variance des prédictions, moyennée sur les $n$ entrées.
    1. Évaluez ces deux expressions pour l'ajustement cubique de la :numref:`subsec_polynomial-curve-fitting` ($n = 20$, $p = 4$, $\sigma = 0.1$) et comparez-les aux erreurs d'entraînement et de test du degré 3 sur plusieurs répétitions de l'expérience. Expliquez les écarts : de combien l'erreur d'entraînement d'une exécution unique se disperse-t-elle autour de son espérance, et pourquoi la formule de la question précédente, établie aux entrées d'entraînement, ne s'applique-t-elle pas exactement aux entrées de test ?
   :exlabel:`ex_generalization-optimism`

<!--en:ba8184ec-->
1. **Validation croisée à $K$ plis.**
    1. Supposons qu'un modèle entraîné sur $m$ exemples ait une erreur de généralisation espérée $R(m) = R_\infty + c/m$ avec $c > 0$. Le modèle de chaque pli s'entraîne sur $(K-1)n/K$ exemples. Calculez le biais de l'estimateur à $K$ plis par rapport à $R(n)$, l'erreur du modèle entraîné sur l'ensemble des $n$ exemples. Exprimez ce biais comme une fraction de $R(n) - R_\infty$ et évaluez cette fraction pour $K = 2$, $5$, $10$ et $n$.
    1. Après la sélection d'un hyperparamètre par validation croisée, le modèle final est réentraîné sur les $n$ exemples. Expliquez pourquoi un hyperparamètre dont la valeur optimale dépend de la taille du jeu d'entraînement complique cette étape, et donnez-en un exemple.
   :exlabel:`ex_generalization-fold-cross-validation`

<!--en:47c9e25c-->
1. **Raccourci pour un élément mis de côté.** ● La validation croisée à un élément mis de côté requiert $n$ ajustements de modèle pour un apprenant général. Considérez les moindres carrés avec la matrice de design $\mathbf{X}$, dont les lignes sont $\mathbf{x}^{(i)\top}$. Posons $\mathbf{A} = \mathbf{X}^\top\mathbf{X}$ et supposons que cette matrice demeure inversible lorsqu'on retire n'importe quelle ligne de $\mathbf{X}$. Notons $\hat{y}^{(i)}$ la prédiction en $\mathbf{x}^{(i)}$ de l'ajustement sur les $n$ exemples, $\hat{y}^{(-i)}$ la prédiction en $\mathbf{x}^{(i)}$ de l'ajustement omettant l'exemple $i$, et $h_i = \mathbf{x}^{(i)\top}\mathbf{A}^{-1}\mathbf{x}^{(i)}$. Utilisez l'identité de Sherman-Morrison (:numref:`sec_mdl-linear-maps`)

   $$(\mathbf{A} - \mathbf{u}\mathbf{u}^\top)^{-1} = \mathbf{A}^{-1} + \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}^\top\mathbf{A}^{-1}}{1 - \mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}}$$

   avec $\mathbf{u} = \mathbf{x}^{(i)}$ pour démontrer que

   $$y^{(i)} - \hat{y}^{(-i)} = \frac{y^{(i)} - \hat{y}^{(i)}}{1 - h_i}.$$

   Indiquez alors le coût de la validation croisée à un élément mis de côté pour les moindres carrés par rapport à un ajustement unique.
   :exlabel:`ex_generalization-leave-one-out-shortcut`

<!--en:28d26529-->
[Discussions](https://d2l.discourse.group/t/96)

<!--en:23a46fe2-->
[Discussions](https://d2l.discourse.group/t/97)

<!--en:95269eaa-->
[Discussions](https://d2l.discourse.group/t/234)

<!--en:05accb8d-->
[Discussions](https://d2l.discourse.group/t/17978)

<!--en:f767027c-->
Généralisation, compromis biais-variance et sélection de modèle<br>
**risque empirique et risque de population · sous-apprentissage et surapprentissage · décomposition biais-variance · validation croisée**

<!--en:a80eaca0-->
::: {.slide title="Mémoriser des échantillons ou apprendre les régularités de la population"}

<!--en:a3151f50-->
[Le problème central de l'apprentissage supervisé]{.kicker}

<!--en:c5ee794c-->
Ajuster 20 poids polynomiaux sur 20 points bruités issus d'une courbe cubique annule la perte d'entraînement tout en échouant dramatiquement sur de nouvelles entrées :

<!--en:56b52286-->
- **Degré 1 (à gauche, sous-apprentissage) :** trop rigide pour s'incurver ; manque à la fois les points et la vraie courbe.

<!--en:6e1b0671-->
- **Degré 3 (au milieu, équilibré) :** correspond à la famille cubique et suit la vraie courbe en pointillés.

<!--en:e4f6d8c4-->
- **Degré 19 (à droite, surapprentissage) :** $20$ paramètres interpolent les $20$ points bruités en oscillant violemment entre eux.

<!--en:08a2e3c6-->
::: {.slide title="Risque empirique (erreur d'entraînement) et risque de population"}

<!--en:0db3be39-->
[Fondements statistiques]{.kicker}

<!--en:ecd5e67a-->
- **Risque empirique ($R_{\textrm{emp}}[f]$) :** perte moyenne sur les $n$ exemples d'entraînement $\mathcal{D}$ ; minimisé pendant l'entraînement.

<!--en:0a0d1324-->
- **Risque de population ($R[f]$) :** perte espérée sur des exemples inédits tirés de $P(\mathbf{x}, y)$ ; régit l'exactitude en déploiement.

<!--en:0bef1c71-->
- **Écart de généralisation ($R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$) :** mesure à quel point $\hat{f}$ se comporte moins bien sur de nouvelles données que sur $\mathcal{D}$.

<!--en:2873800f-->
::: {.slide title="Pourquoi l'erreur d'entraînement subit un biais optimiste vers le bas"}

<!--en:8b8cb0a6-->
[L'optimisme de la minimisation du risque empirique]{.kicker}

<!--en:06a07257-->
- **Biais de sélection de l'optimisation :** comme $\hat{f}$ est choisi pour minimiser la perte *sur $\mathcal{D}$*, chaque paramètre ajusté absorbe $\sigma^2/n$ du bruit d'entraînement.

<!--en:b05015f8-->
- **Interpolation exacte pour $p = n = 20$ :** l'EQM d'entraînement espérée s'annule ($\sigma^2(1 - 20/20) = 0$) même lorsqu'on ajuste un pur bruit.

<!--en:55125c69-->
::: {.slide title="Régression polynomiale : ajustement linéaire sur des monômes"}

<!--en:fc98be7a-->
[Banc d'essai à capacité contrôlée]{.kicker}

<!--en:96923815-->
- **Linéaire par rapport aux poids $\mathbf{w}$ :** envoyer $x \in [-1, 1]$ sur $[1, x, x^2, \ldots, x^d]$ ramène l'ajustement polynomial de degré $d$ aux moindres carrés linéaires $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ sur $n = 20$ points tirés de $f^*(x) = 5 + 1.2x - 3.4x^2 + 5.6x^3$ ($\sigma = 0.1$).

<!--en:af1359d9-->
::: {.slide title="Degrés 1, 3 et 19 : erreurs et explosion des poids"}

<!--en:d089375c-->
[Diagnostic quantitatif]{.kicker}

<!--en:8606e48a-->
- **Pourquoi les poids explosent au degré 19 :** les puissances élevées $x^{17}$ et $x^{19}$ sont quasi colinéaires sur $[-1, 1]$, si bien que les moindres carrés compensent d'immenses coefficients alternés ($|\hat{w}_j| > 10^6$) pour interpoler les 20 points.

<!--en:557b6dcf-->
::: {.slide title="La courbe d'erreur de test en U des degrés 1 à 19"}

<!--en:9cdfe102-->
[Trajectoire d'entraînement et de généralisation]{.kicker}

<!--en:4ea7dcf9-->
Balayer le degré polynomial $d$ de $1$ à $19$ oppose la baisse monotone de l'erreur d'entraînement à la trajectoire en U de l'erreur de test :

<!--en:3fa20c0f-->
- **Erreur d'entraînement monotone :** comme le degré $d+1$ contient strictement le degré $d$ (en posant $w_{d+1} = 0$), ajouter des monômes ne peut *jamais* accroître l'erreur d'entraînement des moindres carrés.

<!--en:d07b767c-->
- **Point d'équilibre de l'erreur de test ($d = 3$) :** l'EQM de test chute de deux ordres de grandeur de $d = 1$ à $d = 3$, puis remonte inexorablement à mesure que les paramètres superflus ajustent le bruit.

<!--en:c839f5b2-->
- **Règle de diagnostic :** une erreur d'entraînement élevée signale un **sous-apprentissage** ; une faible erreur d'entraînement associée à un grand écart de généralisation signale un **surapprentissage**.

<!--en:4a8bec10-->
::: {.slide title="La décomposition biais-variance de l'erreur de test espérée"}

<!--en:e0f68c0c-->
[Décomposition théorique]{.kicker}

<!--en:d4eefabf-->
- **Biais au carré :** erreur systématique d'approximation de la famille de modèles même avec une quantité infinie de données (domine dans les modèles rigides $d = 1, 2$).

<!--en:1ba9fa50-->
- **Variance et bruit $\sigma^2$ :** sensibilité de $\hat{f}_{\mathcal{D}}$ au bruit aléatoire de l'échantillon d'entraînement (domine dans les modèles flexibles $d \gg 3$), au-dessus du plancher irréductible $\sigma^2$.

<!--en:0a3b1f63-->
::: {.slide title="Biais² et variance empiriques selon le degré polynomial"}

<!--en:e27703c7-->
[Mesurer la décomposition]{.kicker}

<!--en:6990fe85-->
En retirant $200$ fois le bruit d'entraînement sur les 20 points à entrées fixes, on calcule $\textrm{bias}^2$ (à partir de l'ajustement moyen sans bruit) et $\textrm{variance}$ (à partir de la dispersion sur les 200 ajustements) à chaque degré :

<!--en:33ffb342-->
- **Le biais au carré s'annule en $d = 3$ :** massif en $d = 1, 2$ (où droites et paraboles ne peuvent épouser une cubique), il tombe à zéro pour tout $d \geq 3$ car toute famille $d \geq 3$ contient $f^*(x)$.

<!--en:d9dd2c86-->
- **La variance croît de façon monotone :** varie en $\approx \sigma^2 (d + 1) / n$ aux bas degrés avant d'exploser lorsque la matrice de Vandermonde devient quasi singulière près de $d = 19$.

<!--en:e9f91d15-->
- **Compromis optimal :** la somme $\textrm{bias}^2 + \textrm{variance} + \sigma^2$ atteint son minimum en $d = 3$.

<!--en:6d170059-->
::: {.slide title="Complexité du modèle et courbe classique de capacité"}

<!--en:7c95bcd5-->
[Compromis biais-variance]{.kicker}

<!--en:c22b41aa-->
Dans les familles classiques de modèles paramétriques, accroître la capacité déplace l'erreur du biais vers la variance :

<!--en:4c00590a-->
- **À gauche de l'optimum (sous-apprentissage) :** la capacité du modèle est trop faible ; un biais élevé maintient à un haut niveau tant le risque d'entraînement que le risque de population.

<!--en:7f907292-->
- **À droite de l'optimum (surapprentissage) :** la capacité excède l'information contenue dans $n$ exemples ; l'erreur d'entraînement passe sous le plancher de bruit $\sigma^2$ tandis que la variance fait grimper le risque de test.

<!--en:624a6044-->
- **Norme des poids comme capacité continue :** même au degré 19, des fonctions de petits coefficients $\|\mathbf{w}\|_2$ ne peuvent osciller violemment, ce qui motive la décroissance des poids étudiée à la section suivante.

<!--en:4096a239-->
::: {.slide title="Échelle du jeu de données : plus de données corrige la variance, jamais le biais"}

<!--en:9c5b6a25-->
[Complexité d'échantillonnage]{.kicker}

<!--en:12a23c24-->
- **La variance décroît en $O(p / n)$ :** faire passer $n$ de $20$ à $1{,}000$ ramène l'EQM de test du degré 19 au plancher $\sigma^2 = 0.01$, tandis que la droite de degré 1 en sous-apprentissage reste bloquée près de $2$.

<!--en:eb53ea68-->
::: {.slide title="Sélection de modèle rigoureuse : le découpage tripartite des données"}

<!--en:87009fb6-->
[Prévenir toute fuite du jeu de test]{.kicker}

<!--en:debdfbc8-->
- **Ne jamais sélectionner sur l'erreur d'entraînement :** l'erreur d'entraînement favorise toujours le modèle le plus complexe et le plus enclin à mémoriser ($d = 19$).

<!--en:12ce1a69-->
- **Ne jamais régler sur le jeu de test :** interroger de façon répétée le jeu de test ajuste les hyperparamètres au bruit du jeu de test.

<!--en:0b6b670c-->
- **Partition en trois ensembles :** ajuster $(\mathbf{w}, b)$ sur le **jeu d'entraînement**, choisir les hyperparamètres $(d, \eta, \lambda)$ sur le **jeu de validation**, puis évaluer le lauréat **une seule fois** sur le **jeu de test**.

<!--en:ff85cd75-->
::: {.slide title="Validation croisée à K plis lorsque les données sont rares"}

<!--en:2d8e0a6f-->
[Validation économe en échantillons]{.kicker}

<!--en:ac7601b1-->
Lorsque les données totales sont rares ($n = 20$), isoler un jeu de validation séparé gaspille de précieux exemples d'entraînement. La **validation croisée à $K$ plis** partitionne les $n$ exemples en $K$ plis égaux :

<!--en:30ab67d3-->
- **Rotation du pli mis de côté :** au tour $k \in \{1, \ldots, K\}$, entraîner à partir de zéro sur $K - 1$ plis ($\frac{K-1}{K}n$ exemples) et valider sur le pli $k$ mis de côté ; moyenner les $K$ scores de validation.

<!--en:2512e619-->
- **Réajustement du modèle retenu :** une fois le meilleur hyperparamètre $d^*$ sélectionné, réentraîner le modèle final sur l'ensemble des $n$ exemples.

<!--en:c6067596-->
- **Choix de $K$ ($5$ ou $10$ contre $K = n$) :** un $K$ plus petit entraîne sur moins d'exemples par pli (léger biais pessimiste) ; la validation à un élément mis de côté ($K = n$) est quasi sans biais mais coûte $n$ ajustements pour un apprenant général (un seul pour les moindres carrés).

<!--en:f204b35d-->
::: {.slide title="Sélectionner le degré par validation croisée à 5 plis"}

<!--en:9cdd0844-->
[Validation croisée en code]{.kicker}

<!--en:9844a1b9-->
En n'utilisant strictement que les $n = 20$ exemples d'entraînement ($K = 5$, chaque pli s'entraînant sur $16$ points et validant sur $4$), la validation croisée à 5 plis localise le minimum de la courbe d'erreur de test sans jamais observer le jeu de test :

<!--en:8eebeba5-->
- **Sélection de modèle fidèle :** la validation croisée retient régulièrement le degré $3$ (ou un degré voisin dont l'EQM de test est très proche de l'optimum).

<!--en:044aed6b-->
- **Pourquoi la validation croisée peut remonter plus tôt aux hauts degrés :** chaque pli s'entraîne sur $16$ points au lieu de $20$, si bien que le degré $15$ interpole déjà le pli et explose sur les points de bord mis de côté.

<!--en:9c510e18-->
::: {.slide title="Vérification des acquis : écarts de risque, taille d'échantillon et coût de la VC"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:68409f50-->
Appliquer les principes de généralisation et de sélection de modèle à ces trois problèmes :

<!--en:4cf64398-->
1. **Significativité statistique d'un écart :** un modèle obtient une perte d'entraînement de $0.020$ et une perte de validation de $0.030$ sur $n' = 400$ exemples mis de côté, où la perte par exemple a pour écart-type $\sigma_l = 0.04$. Cet écart de $0.010$ peut-il résulter d'une simple fluctuation aléatoire du jeu de validation ?

<!--en:4ae045cc-->
2. **Quand recueillir davantage de données :** le modèle A présente une erreur d'entraînement de $1.9$ et une erreur de validation de $2.0$. Le modèle B présente une erreur d'entraînement de $10^{-14}$ et une erreur de validation de $10^4$. Pour quel modèle le fait de collecter $10\times$ plus d'exemples d'entraînement améliorera-t-il les performances de validation ?

<!--en:a221614a-->
3. **Raccourci pour un élément mis de côté :** une validation croisée naïve à un élément mis de côté sur $19$ degrés polynomiaux et $n = 20$ points exige $19 \times 20 = 380$ ajustements. Grâce à l'identité $y^{(i)} - \hat{y}^{(-i)} = (y^{(i)} - \hat{y}^{(i)}) / (1 - H_{ii})$, $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$, combien d'ajustements suffisent ?

<!--en:557b98b6-->
**Réponses :**

<!--en:c66f09e5-->
1. L'erreur type vaut $\sigma_l / \sqrt{n'} = 0.04 / 20 = 0.002$, de sorte que l'écart de $0.010$ représente $5$ erreurs types : il s'agit d'un écart réel.

<!--en:a866d94e-->
2. **Le modèle B** (surapprentissage, variance élevée ; plus de données écrase la variance). Le modèle A est en sous-apprentissage (biais élevé) : davantage de données le laisse près de $2.0$, il lui faut donc une classe de modèles plus riche.

<!--en:cef60fdd-->
3. Seulement **$19$ ajustements** (un par degré) : les résidus d'un seul ajustement et la diagonale $H_{ii}$ fournissent exactement les résidus à un élément mis de côté en $O(n)$ opérations arithmétiques.

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:e2056880-->
| Concept / phénomène | Expression mathématique | Loi d'échelle / comportement | Action pratique / remède |

<!--en:5bb08370-->
| **Risque empirique et réel** | $R_{\textrm{emp}}[f] = \frac{1}{n}\sum_i l_i$ contre $R[f] = \mathbb{E}[l]$ | $\mathbb{E}[R_{\textrm{emp}}] = \sigma^2(1 - p/n) < \mathbb{E}[R]$ | Ne jamais évaluer ni sélectionner un modèle sur l'erreur d'entraînement |

<!--en:918aa186-->
| **Sous-apprentissage (biais élevé)** | $\textrm{bias}^2(x) = (\bar{f}(x) - f^*(x))^2 \gg \sigma^2$ | Erreurs d'entraînement et de val. élevées ($d=1$) | Accroître la capacité / ajouter des caractéristiques (plus de données n'aide pas) |

<!--en:ccb0de51-->
| **Surapprentissage (variance élevée)** | $\operatorname{Var}(\hat{f}_{\mathcal{D}}(x)) \approx \sigma^2 p / n \gg \sigma^2$ | Erreur d'entraînement $\to 0$, erreur de val. explose ($d=19$) | Ajouter des données ($n \uparrow$), réduire $p$ ou appliquer la décroissance des poids (§{sec_weight_decay}) |

<!--en:d7bdba68-->
| **Identité biais-variance** | $\mathbb{E}[(y - \hat{f}(x))^2] = \textrm{bias}^2 + \operatorname{Var} + \sigma^2$ | Risque de test en U minimal en un degré intermédiaire $d^*$ | Équilibrer capacité d'approximation et taille d'échantillon $n$ |

<!--en:4ad79e5a-->
| **Validation et VC à $K$ plis** | Perte moyenne sur $K$ plis mis de côté $\mathcal{D}_k$ | Entraîne sur $\frac{K-1}{K}n$ points par pli ($K=5$ ou $10$) | Régler tous les hyperparamètres en val./VC ; ne toucher au jeu de test qu'une fois |
