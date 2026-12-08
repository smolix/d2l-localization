<!--en:ebe0b943-->
# Paysages et descente de gradient

<!--en:c74a46d7-->
Sous leurs différences en matière de momentum, de préconditionnement adaptatif ou de calendriers de taux d'apprentissage, tous les optimiseurs usuels de l'apprentissage profond répètent la même opération fondamentale : évaluer le gradient de la perte et effectuer un pas dans la direction opposée. Pourquoi ce pas progresse-t-il rapidement sur certaines fonctions objectif tout en se traînant sur d'autres, et pourquoi l'augmentation du taux d'apprentissage au-delà d'un certain seuil provoque-t-elle une divergence soudaine ?

<!--en:8d6f7d34-->
Un réseau comportant $d$ paramètres définit un risque empirique $f: \mathbb{R}^d \to \mathbb{R}$ sur un vecteur de paramètres $\mathbf{x}$ de dimension $d$. Bien que la généralisation dépende en dernier ressort du risque espéré sur des données inédites (:numref:`subsec_empirical-risk-and-risk`), la tâche première d'un algorithme d'optimisation consiste à réduire l'objectif empirique $f(\mathbf{x})$ de manière aussi rapide et fiable que possible. Les présentations traditionnelles de l'optimisation non convexe insistent souvent sur le risque de rester piégé dans de mauvais minimums locaux. Dans les réseaux de neurones de grande dimension, deux autres propriétés géométriques dominent toutefois la dynamique d'entraînement : le **mauvais conditionnement** (de forts écarts de courbure selon les directions) et les **points selles**.

<!--en:134ffc29-->
Dans cette section, nous analysons tout d'abord la descente de gradient dans une vallée quadratique bidimensionnelle mal conditionnée afin d'établir la relation exacte entre la courbure, le taux d'apprentissage maximal stable et le nombre d'itérations. Nous examinons ensuite les points critiques, les points selles et les plateaux des paysages de perte en grande dimension, démontrons la garantie générale de descente pour les fonctions régulières, montrons comment le taux d'apprentissage sélectionne les minimums locaux selon leur acuité (conduisant au *bord de stabilité* lors de l'entraînement des réseaux de neurones) et introduisons le *préconditionnement* comme remède au mauvais conditionnement.

<!--en:c523e94a-->
## Paysages d'optimisation et nombre de conditionnement

<!--en:85c9be8f-->
Pour isoler l'effet d'une courbure inégale, considérons la fonction objectif quadratique bidimensionnelle

<!--en:83fb3963-->
dont l'unique minimum se situe à l'origine. La dérivée seconde (courbure) vaut $\lambda_1 = 0.2$ le long de l'axe plat $x_1$ et $\lambda_2 = 4$ le long de l'axe raide $x_2$, dessinant des lignes de niveau elliptiques allongées qui forment une vallée étroite.

<!--en:2efd081f-->
La descente de gradient de taux d'apprentissage $\eta > 0$ met l'itéré à jour selon $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$. Comme $\nabla f(\mathbf{x}) = (0.2 x_1, 4 x_2)$, les deux coordonnées se découplent et évoluent de manière multiplicative à chaque pas :

<!--en:4f80d4cf-->
Chaque coordonnée impose à $\eta$ une contrainte antagoniste :

<!--en:d505b673-->
* **Plafond de stabilité (direction raide) :** la coordonnée raide $x_2$ se contracte si et seulement si $|1 - 4\eta| < 1$, ce qui impose le plafond strict de stabilité $\eta < 0.5$.

<!--en:140eeafb-->
* **Allure de convergence (direction plate) :** pour toute taille de pas stable $\eta < 0.5$, le facteur de contraction le long de l'axe plat vérifie $1 - 0.2\eta > 0.9$, ce qui signifie que chaque pas élimine moins de $10\%$ de l'erreur résiduelle selon $x_1$.

<!--en:949b3a7e-->
Nous enregistrons dans `d2l` l'objectif de vallée `f_valley`, son gradient `valley_grad`, une fonction de suivi de trajectoire bidimensionnelle `train_2d` partant de $(-5, -2)$ ainsi que le pas de descente de gradient ordinaire `gd_2d`, afin que les sections suivantes puissent évaluer chaque optimiseur exactement sur la même surface.

<!--en:d2765e7d-->
Pour $\eta = 0.45$, juste sous le plafond de stabilité, le multiplicateur raide vaut $1 - 4(0.45) = -0.8$, si bien que $x_2$ dépasse le fond de la vallée et change de signe à chaque pas tout en diminuant de $20\%$ en valeur absolue. Pendant ce temps, le multiplicateur plat vaut $1 - 0.2(0.45) = 0.91$ : après $30$ pas depuis $(-5, -2)$, la coordonnée plate demeure encore au voisinage de $-5 \times 0.91^{30} \approx -0.3$.

<!--en:dd2480cb-->
Balayer $\eta$ sur $(0, 0.5]$ montre comment le temps global de convergence (mesuré par le nombre de pas nécessaires pour ramener les deux coordonnées à moins de $1\%$ de leur distance initiale à l'origine) dépend de l'équilibre entre ces deux facteurs :

<!--en:03ac74cf-->
La taille de pas optimale égalise les valeurs absolues des multiplicateurs plat et raide, $1 - 0.2\eta = -(1 - 4\eta)$, ce qui donne $\eta^\star = 2 / 4.2 \approx 0.476$, valeur pour laquelle les deux facteurs ont pour module $0.905$ et la convergence à $1\%$ s'effectue en $47$ pas. Remarquez la forte asymétrie au voisinage du seuil de stabilité : descendre légèrement sous $\eta^\star$ à $\eta = 0.45$ ne coûte que deux pas supplémentaires ($49$), tandis que monter légèrement au-dessus à $\eta = 0.49$ fait plus que doubler le nombre de pas ($113$).

<!--en:33000aa0-->
Cette analyse s'étend immédiatement à toute forme quadratique définie positive en dimension $d$, $f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x}$, de hessienne symétrique $\mathbf{H} \succ \mathbf{0}$. En décomposant $\mathbf{x} = \sum_{i=1}^d c_i \mathbf{v}_i$ dans la base propre orthonormée de $\mathbf{H}$ (où $\mathbf{H}\mathbf{v}_i = \lambda_i \mathbf{v}_i$ et $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}$), le pas de descente de gradient se découple le long de chaque vecteur propre :

<!--en:0f957214-->
La stabilité exige $|1 - \eta\lambda_i| < 1$ pour tout $i$, condition gouvernée par la plus grande valeur propre :

<!--en:15c7183b-->
Sous ce plafond, la progression le long du vecteur propre le plus plat $\mathbf{v}_1$ ne dépend que du **nombre de conditionnement**

<!--en:521a64a5-->
Multiplier l'objectif $f$ par une constante $c > 0$ multiplie toutes les valeurs propres par $c$ et divise le taux d'apprentissage stable par $c$, laissant la trajectoire invariante ; le rapport sans dimension $\kappa$ résume la difficulté géométrique intrinsèque de la surface. Égaliser les facteurs de contraction extrêmes $1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})$ fournit le taux d'apprentissage constant optimal $\eta^\star = 2 / (\lambda_{\min} + \lambda_{\max})$ ainsi que le facteur de contraction au pire cas par pas $(\kappa - 1)/(\kappa + 1) \approx 1 - 2/\kappa$ (:numref:`subsec_mdl-quadratic-model`). Réduire l'erreur d'un facteur $\epsilon$ demande dès lors

<!--en:ee1ae004-->
pas. Dans notre vallée ($\kappa = 4 / 0.2 = 20$, $\epsilon = 0.01$), cette formule prédit $10 \log 100 \approx 46$ pas, en accord avec les $47$ pas observés plus haut. Comme $t$ croît linéairement avec $\kappa$, aucun taux d'apprentissage scalaire ne peut surmonter le mauvais conditionnement ; accélérer la convergence exige de modifier la direction même de mise à jour.

<!--en:7515d192-->
## Points critiques, points selles et plateaux

<!--en:47e4b056-->
Contrairement à une cuvette quadratique convexe, la surface de perte d'un réseau de neurones est non convexe et possède de nombreux **points critiques** où $\nabla f(\mathbf{x}) = \mathbf{0}$, ainsi que des **plateaux** où $\|\nabla f(\mathbf{x})\|$ est infime. En tout point critique d'une fonction deux fois différentiable $f: \mathbb{R}^d \to \mathbb{R}$, les valeurs propres de la hessienne $\mathbf{H} = \nabla^2 f(\mathbf{x})$ caractérisent la géométrie locale :

<!--en:5c047447-->
* **Minimum local :** les $d$ valeurs propres sont toutes strictement positives ($\mathbf{H} \succ \mathbf{0}$).

<!--en:10bfbbf9-->
* **Maximum local :** les $d$ valeurs propres sont toutes strictement négatives ($\mathbf{H} \prec \mathbf{0}$).

<!--en:c852b5d9-->
* **Point selle :** $\mathbf{H}$ possède à la fois des valeurs propres strictement positives et strictement négatives, se courbant vers le haut selon certains vecteurs propres et vers le bas selon d'autres, comme l'illustre $f(x, y) = x^2 - y^2$ à l'origine (:numref:`fig_mdl-opt-saddle`).

<!--en:4f246c5d-->
* **Point critique dégénéré :** $\mathbf{H}$ présente des valeurs propres nulles sans valeurs propres de signes opposés, de sorte que les dérivées d'ordre supérieur déterminent s'il s'agit d'un extremum (comme $x^4$) ou d'un point d'inflexion (comme $x^3$).

<!--en:7b36a4b4-->
![La surface en selle $z=x^2-y^2$ présente un minimum selon $x$ et un maximum selon $y$ (à gauche), comme le montrent les deux coupes passant par l'origine (à droite).](../img/mdl-opt-saddle.svg)

<!--en:a7df9d17-->
En grande dimension, les points selles sont infiniment plus nombreux que les minimums locaux. Pour qu'un point critique soit un minimum local, chacune des $d$ valeurs propres de la hessienne doit être strictement positive ; selon une heuristique simple de signes équiprobables, les $d$ valeurs propres sont simultanément positives avec probabilité $2^{-d}$ (et la théorie des matrices aléatoires confirme que les valeurs propres des matrices aléatoires symétriques se répartissent équitablement de part et d'autre de zéro tant que la perte de référence n'est pas très basse ; voir l'exercice :exref:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`). Les mesures empiriques de la hessienne sur des réseaux de neurones confirment qu'à perte élevée les points critiques sont dans leur écrasante majorité des points selles présentant de nombreuses valeurs propres négatives, la fraction de valeurs propres négatives ne tendant vers zéro qu'aux faibles niveaux de perte :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`.

<!--en:7a9b13c5-->
Point essentiel, les **points selles stricts** (points critiques possédant au moins une valeur propre strictement négative $\lambda < 0$) ne piègent pas la descente de gradient. Le long d'un vecteur propre courbé vers le bas de courbure $-\mu < 0$, chaque pas de gradient amplifie l'écart d'un facteur $(1 + \eta\mu) > 1$. La variété stable des initialisations qui convergent vers un point selle strict est de mesure nulle, si bien que la descente de gradient issue d'une initialisation aléatoire s'en échappe avec probabilité un :cite:`Lee.Simchowitz.Jordan.ea.2016`. En partant à une distance $\delta$ de la crête, atteindre une distance $1$ le long de la direction instable demande $\log(1/\delta)/\log(1 + \eta\mu) \approx \log(1/\delta)/(\eta\mu)$ pas : une durée logarithmique en $\delta$, bien qu'inversement proportionnelle à la courbure négative $\mu$. De surcroît, le bruit des gradients de mini-lot écarte activement les itérés de la crête même lorsque $\delta = 0$ (exercice :exref:`ex_optimization-intro-saddle-escape-time`).

<!--en:663c7e0f-->
![La minimisation de $f(x)=\tanh x$ à partir de $x=4$ s'enlise sur un plateau d'activation où $f'(4) \approx 0.0013$, malgré l'absence de tout point critique.](../img/mdl-opt-tanh-flat.svg)

<!--en:88102d7b-->
À l'inverse, des **plateaux** apparaissent en l'absence de tout point critique lorsque les dérivées des fonctions d'activation saturent, comme pour $f(x) = \tanh(x)$ en $x = 4$ (:numref:`fig_mdl-opt-tanh-flat`), où $f'(4) = 1 - \tanh^2(4) \approx 0.0013$ contraint la descente de gradient avec $\eta = 1$ à consacrer $370$ pas pour ramper de $x = 4$ jusqu'à $x = 2$. Dans les réseaux profonds, une telle disparition du gradient (:numref:`sec_numerical_stability`) est principalement éliminée par la conception architecturale : activations non saturantes (:numref:`subsec_activation-functions`), couches de normalisation (:numref:`sec_batch_norm`) et connexions résiduelles (:numref:`sec_resnet`), laissant le mauvais conditionnement comme défi central pour l'optimiseur.

<!--en:756fffb4-->
Même si la perte d'un réseau de neurones est globalement non convexe (par exemple, permuter les $d$ unités cachées d'une couche produit $d!$ vecteurs de paramètres distincts de même perte dont la moyenne dégénère en un réseau à une seule unité de perte plus élevée ; exercice :exref:`ex_optimization-intro-permutation-symmetric-minima`), sa géométrie locale autour de tout itéré est gouvernée par le spectre de sa hessienne. Les spectres empiriques des réseaux profonds présentent un vaste amas de valeurs propres proches de zéro accompagné de quelques grandes valeurs propres aberrantes strictement positives :cite:`Ghorbani.Krishnan.Xiao.2019`. La plus grande valeur propre, appelée **acuité** $\lambda_{\max}$, plafonne le taux d'apprentissage stable, tandis que l'amas plat progresse au rythme $\eta\lambda_i \ll 1$, reproduisant en grande dimension le goulot d'étranglement de la vallée étroite.

<!--en:9c9f1231-->
## Garantie de descente et stabilité des minimums

<!--en:0e58b42f-->
Sur un objectif non quadratique, la courbure varie d'un point à l'autre. Pourquoi la règle en $2/\lambda_{\max}$ gouverne-t-elle malgré tout la stabilité de la taille du pas ?

<!--en:70f552e9-->
D'après un développement de Taylor à l'ordre un $f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x})$ et l'inégalité de Cauchy-Schwarz, l'opposé du gradient $-\nabla f(\mathbf{x})$ indique la direction locale de plus forte pente descendante. Pour garantir qu'un pas fini $\mathbf{x} - \eta \nabla f(\mathbf{x})$ fasse effectivement diminuer $f$, supposons $f$ **$L$-régulière**, c'est-à-dire que son gradient est $L$-lipschitzien (en une variable, $|f'(y) - f'(x)| \le L|y - x|$, ou $|f''(x)| \le L$). L'intégration de l'écart de pente le long d'un pas $\epsilon$ majore $f$ par une parabole tangente de courbure $L$ :

<!--en:c89c9e7f-->
En substituant le pas de gradient $\epsilon = -\eta f'(x)$ (ou $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$ en dimension $d$, lorsque $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ ; :numref:`subsec_mdl-gd-smoothness`), nous obtenons le **lemme de descente** :

<!--en:19f11827-->
Dès que $0 < \eta < 2/L$, chaque pas de gradient fait strictement décroître $f$ en tout point non critique, la plus forte diminution garantie en un pas $\|\nabla f(\mathbf{x})\|^2 / (2L)$ étant obtenue pour $\eta = 1/L$.

<!--en:7e01987e-->
Inversons maintenant ce point de vue : fixons le taux d'apprentissage $\eta$ sur une surface de perte présentant plusieurs minimums locaux de courbures différentes. Au voisinage de tout minimum local $x^\star$ de courbure $\lambda = f''(x^\star) > 0$, un pas de gradient multiplie un petit écart $x - x^\star$ par $1 - \eta\lambda$. Par conséquent :

<!--en:71382c94-->
* Si $\lambda < 2/\eta$, alors $|1 - \eta\lambda| < 1$ et le minimum est **linéairement stable** (il attire les itérés voisins).

<!--en:1720bba9-->
* Si $\lambda > 2/\eta$, alors $1 - \eta\lambda < -1$ et le minimum est **instable** (il repousse tout itéré qui ne tombe pas exactement sur $x^\star$).

<!--en:c2b5109c-->
Ainsi, le taux d'apprentissage $\eta$ filtre les minimums locaux selon leur **acuité** plutôt que selon leur profondeur : la descente de gradient ne peut converger que vers des minimums dont l'acuité vérifie $\lambda_{\max} \le 2/\eta$. Nous pouvons observer directement cette sélection sur $f(x) = x\cos(0.15\pi x)$, qui possède un minimum profond et plus étroit près de $x = 7.27$ ($f'' \approx 1.81$) ainsi qu'un minimum moins profond et plus plat près de $x = -1.83$ ($f'' \approx 0.98$), comme le résume le :numref:`tab_gd-minima-factors`.

<!--en:83c657aa-->
:Courbure locale $f''$ et multiplicateur de déplacement par pas $1 - \eta f''$ aux deux minimums de $f(x) = x \cos(0.15\pi x)$.

<!--en:ead7e82f-->
| Minimum | Courbure $f''$ | Multiplicateur à $\eta = 0.5$ | Multiplicateur à $\eta = 2$ |

<!--en:3b521c87-->
| Profond ($x = 7.27$) | $1.81$ | $0.09$ (stable) | $-2.62$ (instable) |

<!--en:2bedc04a-->
| Peu profond ($x = -1.83$) | $0.98$ | $0.51$ (stable) | $-0.96$ (stable) |

<!--en:e8267423-->
Nous définissons tout d'abord la fonction d'exécution 1D de descente de gradient `gd` et la fonction de tracé de trajectoire `show_trace` :

<!--en:23790a13-->
Nous définissons ensuite $f(x) = x\cos(0.15\pi x)$ ainsi que sa dérivée première `f_cos_grad` et sa dérivée seconde `f_cos_hess` :

<!--en:daa4da53-->
Évaluer `f_cos_hess` aux deux minimums locaux et exécuter `gd` à partir de $x = 10$ pour $\eta \in \{0.5, 2\}$ illustre comment le plafond de stabilité $2/\eta$ choisit entre le minimum profond et étroit et le minimum peu profond et plat :

<!--en:65595e50-->
En partant de $x = 10$, l'exécution à $\eta = 0.5$ ($2/\eta = 4 > 1.81$) converge rapidement vers le minimum profond en $x = 7.269$. Pour $\eta = 2$ ($2/\eta = 1 < 1.81$), ce minimum profond est instable ($1 - \eta f'' = -2.62$), et l'itéré se stabilise à la place dans le minimum plus plat situé près de $x = -1.83$, où $f'' = 0.98 < 2/\eta$.

<!--en:bcc1ee4c-->
## Le bord de stabilité

<!--en:6f3a90a7-->
Lors de l'entraînement des réseaux de neurones, la relation entre l'acuité $\lambda_{\max}$ et la limite de stabilité $2/\eta$ devient dynamique. :citet:`Cohen.Kaur.Li.ea.2021` ont démontré que, sous la descente de gradient en lot complet, l'acuité de la hessienne $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ augmente régulièrement à mesure que la perte diminue (**raidissement progressif**) jusqu'à atteindre le seuil de stabilité $2/\eta$. Au lieu de diverger, l'acuité oscille ensuite au voisinage de $2/\eta$ pendant tout le reste de l'entraînement tandis que la perte continue de décroître de manière non monotone. Ce régime de fonctionnement est appelé **bord de stabilité** (edge of stability).

<!--en:98db8fe3-->
Nous pouvons mesurer directement ce phénomène sur un réseau $\tanh$ à une couche cachée comptant 25 paramètres, ajusté sur $16$ points de $y = \sin(3x)$ sur $[-2, 2]$. Comme $d = 25$, nous pouvons calculer la hessienne exacte $25 \times 25$ et sa plus grande valeur propre $\lambda_{\max}$ tous les $500$ pas sur $10$ initialisations aléatoires pour $\eta = 0.4$ ($2/\eta = 5$) et $\eta = 0.25$ ($2/\eta = 8$).

<!--en:0dbea375-->
L'exécution de `gd_sharpness` à partir des dix initialisations partagées `P0` pour $\eta = 0.4$ ($2/\eta = 5$) et $\eta = 0.25$ ($2/\eta = 8$) récapitule l'acuité initiale et finale, la perte finale ainsi que la proportion de pas tardifs au cours desquels la perte a augmenté :

<!--en:476ad81c-->
Tracer l'acuité normalisée par le seuil de stabilité, $\lambda_{\max} / (2/\eta)$, sur l'ensemble des $20{,}000$ pas montre la montée de l'acuité vers le bord de stabilité situé en $1$ pour les deux taux d'apprentissage :

<!--en:3e5078ba-->
À partir d'initialisations strictement identiques, l'acuité normalisée $\lambda_{\max} / (2/\eta)$ grimpe jusqu'à $1$ et s'y stabilise : les exécutions à $\eta = 0.4$ plafonnent à une acuité $\lambda_{\max} \approx 5.0$, tandis que la plupart des exécutions à $\eta = 0.25$ montent jusqu'à $\lambda_{\max} \approx 8.0$. Toutes les exécutions n'atteignent pas ce plafond : à $\eta = 0.25$, quelques points de départ ajustent les données avant que l'acuité n'atteigne $8$, restent juste sous le seuil et descendent sans pratiquement aucun pas ascendant. Pour les exécutions parvenues au seuil $2/\eta$, la perte remonte typiquement sur près de $50\%$ des pas à mesure que l'itéré oscille selon le vecteur propre le plus raide ($1 - \eta\lambda_{\max} \approx -1$) tout en poursuivant sa descente le long des $24$ autres directions plus plates. Chaque fois que $\lambda_{\max}$ dépasse momentanément $2/\eta$, l'oscillation croissante selon le vecteur propre le plus raide se couple aux dérivées d'ordre trois de la perte pour induire une dérive de rappel vers des régions plus plates, stabilisant ainsi $\lambda_{\max}$ en $2/\eta$ :cite:`Damian.Nichani.Lee.2023`. Cette autostabilisation explique également pourquoi augmenter progressivement $\eta$ au début de l'entraînement (*échauffement du taux d'apprentissage*, :numref:`sec_scheduler`) oriente le réseau vers une région assez plate pour tolérer le taux d'apprentissage maximal :cite:`Kalra.Barkeshli.2024`.

<!--en:d08779fa-->
Cette expérience utilisait la descente de gradient en lot complet, alors que la suite du chapitre entraîne les modèles avec du momentum, Adam et des mini-lots. Le bord de stabilité subsiste dans ces trois cadres, avec un seuil propre à chacun. Le momentum de la boule lourde de coefficient $\beta$ (:numref:`sec_momentum`) relève la limite de stabilité de $\eta\lambda_{\max} < 2$ à $\eta\lambda_{\max} < 2(1 + \beta)$, et l'acuité s'établit en conséquence autour de $2(1 + \beta)/\eta$ :cite:`Cohen.Kaur.Li.ea.2021`. Adam (:numref:`sec_adam`) divise chaque coordonnée du pas par l'échelle de son propre gradient, de sorte que la grandeur qui se stabilise est l'acuité de la hessienne après cette même remise à l'échelle, appelée *acuité préconditionnée*. Avec le coefficient de momentum usuel d'Adam $\beta_1 = 0.9$, son seuil se situe autour de $38/\eta$ :cite:`Cohen.Ghorbani.Krishnan.ea.2022`. Avec des gradients de mini-lot, l'acuité cesse de monter avant d'atteindre $2/\eta$, et ce d'autant plus tôt que le lot est petit. Dans tous les cas, un taux d'apprentissage plus élevé impose un plafond plus bas à l'acuité, si bien que l'argument justifiant l'échauffement se transpose aux optimiseurs utilisés dans la suite.

<!--en:e8d4eee5-->
## Méthode de Newton et préconditionnement

<!--en:ec1d3e77-->
### Pas du second ordre et méthode de Newton

<!--en:f517e9d9-->
Pourquoi la descente de gradient peine-t-elle dans la vallée de l':eqref:`eq_opt-intro-valley` ? En $(-5, -2)$, l'opposé du gradient $(1, 8)$ pointe presque directement en travers de la paroi raide au lieu de viser l'origine $(0, 0)$. La coordonnée raide $x_2$ exige $\eta = 1/4 = 0.25$ pour rejoindre le fond de la vallée en un pas, tandis que la coordonnée plate $x_1$ exige $\eta = 1/0.2 = 5$.

<!--en:1e595d30-->
La **méthode de Newton** attribue à chaque direction l'inverse de sa propre courbure locale en minimisant l'approximation de Taylor d'ordre deux autour de $\mathbf{x}$ :

<!--en:d6c8fd3b-->
Annuler le gradient par rapport à $\boldsymbol{\epsilon}$ fournit la mise à jour de Newton :

<!--en:cd95b0ad-->
Sur toute forme quadratique définie positive, le développement d'ordre deux est exact et un seul pas de Newton atteint le minimum quel que soit le nombre de conditionnement $\kappa$. Au voisinage d'un minimum local régulier d'une fonction lisse générale, la méthode de Newton atteint une *convergence quadratique*, doublant le nombre de chiffres exacts à chaque pas (:numref:`sec_mdl-curvature-methods`).

<!--en:3d9d55e9-->
Malgré cette convergence locale fulgurante, les pas de Newton exacts sont impraticables pour les réseaux de neurones profonds pour trois raisons :

<!--en:938d161e-->
1. **Coût de calcul :** même en recourant à des produits hessienne-vecteur (:numref:`subsec_mdl-hvp`) pour éviter de stocker la hessienne $d \times d$ ($10^{18}$ éléments pour $d = 10^9$), résoudre itérativement $\mathbf{H}\boldsymbol{\epsilon} = -\nabla f(\mathbf{x})$ demande des dizaines de passes de rétropropagation par mise à jour des paramètres.

<!--en:cde0ae3e-->
2. **Courbure négative :** comme $\mathbf{H}$ agit symétriquement en tout point critique, les valeurs propres négatives inversent la direction du pas et poussent les itérés en montée vers des points selles ou des maximums locaux, à moins d'être corrigées par amortissement ou projection sur le spectre en valeur absolue (:numref:`subsec_mdl-why-not-newton`).

<!--en:328b7123-->
3. **Sensibilité au bruit de mini-lot :** inverser des estimations bruitées de courbure proches de zéro amplifie de manière catastrophique le bruit d'échantillonnage.

<!--en:f2476681-->
### Préconditionnement diagonal

<!--en:7ade00dd-->
Au lieu d'inverser la hessienne complète, les optimiseurs employés en apprentissage profond conservent le cœur abordable des méthodes du second ordre : remettre à l'échelle chaque coordonnée (ou matrice de couche) à l'aide d'une estimation peu coûteuse de sa courbure. De manière générale, toute mise à jour de la forme $\mathbf{x} \leftarrow \mathbf{x} - \eta \mathbf{P}^{-1} \nabla f(\mathbf{x})$ est appelée **descente de gradient préconditionnée**, où le **préconditionneur** $\mathbf{P}$ réduit le nombre de conditionnement effectif de $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$.

<!--en:024afb21-->
Le choix le plus simple est le **préconditionneur diagonal** $\mathbf{P} = \operatorname{diag}(\mathbf{H})$, qui divise chaque coordonnée du gradient par sa propre dérivée seconde :

<!--en:cecab97c-->
Dans la vallée alignée sur les axes où $\operatorname{diag}(\mathbf{H}) = (0.2, 4)$, l':eqref:`eq_gd-diag-precond` contracte les deux coordonnées du même facteur identique $1 - \eta$ à chaque pas, ramenant le nombre de conditionnement effectif de $\kappa = 20$ à $1$. Pour $\eta = 0.5$, les deux coordonnées passent sous $1\%$ de leur valeur initiale en seulement $7$ pas ($0.5^7 \approx 0.0078$) au lieu de $47$ :

<!--en:1cc82bdf-->
Dans les réseaux profonds, $\operatorname{diag}(\mathbf{H})$ ne nous est pas donné directement et les directions principales de courbure ne sont pas alignées avec les axes de coordonnées (faire pivoter la vallée de $45^\circ$ rend égaux les éléments diagonaux de $\mathbf{H}$ et prive le préconditionnement diagonal de toute efficacité ; exercice :exref:`ex_gd-diagonal-preconditioning`). Les sections ultérieures répondent à ces deux limites : Adam (:numref:`sec_adam`) estime en ligne les échelles par coordonnée à partir des carrés des gradients, tandis que le momentum (:numref:`sec_momentum`) et Muon (:numref:`sec_muon`) accélèrent la progression le long de directions non alignées sur les axes. Examinons toutefois auparavant ce qui se produit lorsque les gradients exacts sont remplacés par des estimations bruitées sur mini-lots (:numref:`sec_sgd`).

<!--en:30ac03ff-->
## Résumé

<!--en:ec32a070-->
Sur une forme quadratique définie positive dont la hessienne a pour valeurs propres $\lambda_{\min} \le \cdots \le \lambda_{\max}$, la descente de gradient est stable si et seulement si $\eta < 2/\lambda_{\max}$, et atteindre une exactitude relative $\epsilon$ à la taille de pas constante optimale $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ demande $t \approx (\kappa/2)\log(1/\epsilon)$ pas, où $\kappa = \lambda_{\max}/\lambda_{\min}$ est le nombre de conditionnement. Dans les paysages non convexes de grande dimension, les points critiques à perte élevée sont majoritairement des points selles stricts dont la descente de gradient s'échappe le long des vecteurs propres de courbure négative, tandis que les plateaux d'activation sont largement évités grâce aux activations modernes, aux couches de normalisation et aux connexions résiduelles. Pour tout objectif $L$-régulier, le lemme de descente garantit une décroissance monotone dès que $0 < \eta < 2/L$ ; réciproquement, un taux d'apprentissage fixe $\eta$ déstabilise tout minimum d'acuité supérieure à $2/\eta$, et l'entraînement en lot complet des réseaux de neurones subit un raidissement progressif jusqu'à ce que $\lambda_{\max}$ oscille au voisinage de ce *bord de stabilité* $2/\eta$. Remettre le gradient à l'échelle par un préconditionneur de courbure abaisse le nombre de conditionnement effectif, et le préconditionnement diagonal élimine en mémoire $O(d)$ le mauvais conditionnement aligné sur les axes, motivant les méthodes adaptatives par coordonnée de la :numref:`sec_adam`.

<!--en:2294243a-->
## Exercices

<!--en:66808e51-->
1. [code] **Temps d'échappement d'un point selle.** Considérez la surface en selle $f(x, y) = x^2 - \mu y^2$ avec $\mu > 0$ (courbure descendante $2\mu$), et lancez la descente de gradient de taux d'apprentissage $\eta$ à partir de $(1, \delta)$.
    1. Montrez que le nombre de pas nécessaires pour atteindre $|y| \geq 1$ vaut approximativement $\log(1/\delta)/(2\eta\mu)$ lorsque $\eta\mu$ est petit. Vérifiez numériquement cette estimation pour $\mu \in \{1, 0.01\}$ avec $\delta = 10^{-2}$ et $\eta = 0.1$, puis comparez-la au nombre de pas requis pour contracter d'un facteur $\delta$ une coordonnée de courbure positive $2\mu$.
    1. Posez $\mu = 1$ et $\delta = 0$, ajoutez un bruit gaussien centré d'écart-type $\sigma \in \{10^{-3}, 10^{-1}\}$ à chaque évaluation du gradient et mesurez le temps d'échappement. Conciliez vos observations avec le résultat de variété stable de mesure nulle établi dans la :numref:`subsec_opt-intro-saddles`.
   :exlabel:`ex_optimization-intro-saddle-escape-time`

<!--en:c64c26be-->
1. [code] **Taux d'apprentissage et acuité.** Un réseau linéaire scalaire à deux couches prédit $ab$ sur l'entrée $1$ avec la perte quadratique $\ell(a, b) = \frac{1}{2}(ab - 1)^2$, de sorte que tout point de l'hyperbole $ab = 1$ est un minimiseur global.
    1. Montrez que la hessienne en un minimiseur $(a, b)$ situé sur $ab = 1$ a pour plus grande valeur propre $\lambda_{\max} = a^2 + b^2$. Quels sont les minimiseurs les plus plats ?
    1. Exécutez $200$ pas de descente de gradient à partir de $(a, b) = (4, 0.1)$ pour $\eta \in \{0.05, 0.1, 0.15, 0.2\}$, et comparez l'acuité finale $\lambda_{\max}$ au seuil de stabilité $2/\eta$.
   :exlabel:`ex_optimization-intro-learning-rate-sharpness`

<!--en:c83dc797-->
1. **Minimums symétriques par permutation et non-convexité.** ● Soit $\boldsymbol{\theta}^\star$ un minimum local d'un MLP à une couche cachée comportant $d \ge 2$ unités cachées pour lequel deux unités cachées ne partagent jamais des poids entrants identiques.
    1. Montrez que permuter les unités cachées engendre $d!$ vecteurs de paramètres distincts ayant exactement la même perte, et démontrez que si la perte était convexe, leur moyenne serait elle aussi un minimiseur global équivalent à un réseau doté d'une seule unité cachée.
    1. Pour une activation $\tanh$, identifiez la symétrie d'inversion de signe propre à chaque unité cachée et déduisez-en le nombre total de minimums équivalents.
   :exlabel:`ex_optimization-intro-permutation-symmetric-minima`

<!--en:6a1d80b4-->
1. **Valeurs propres des matrices aléatoires symétriques.** ● Soit $\mathbf{M}$ une matrice aléatoire symétrique $k \times k$ dont les éléments indépendants $M_{ij} = M_{ji}$ ($i \le j$) sont tirés selon des lois symétriques $p_{ij}(x) = p_{ij}(-x)$ :cite:`Wigner.1958`.
    1. Démontrez qu'une valeur propre $\lambda$ choisie uniformément parmi celles de $\mathbf{M}$ vérifie $P(\lambda > 0) = P(\lambda < 0)$, puis utilisez la loi du demi-cercle de Wigner sur $[-2\sigma, 2\sigma]$ pour indiquer la proportion limite de valeurs propres négatives dans une grande réalisation unique de $\mathbf{M}/\sqrt{k}$.
    1. Pour $k = 2$ avec $M_{ii} \sim \mathcal{N}(0, 1)$ et $M_{12} \sim \mathcal{N}(0, 1/2)$, calculez la probabilité exacte que les deux valeurs propres soient strictement positives et comparez-la à l'estimation par tirages indépendants $2^{-2}$.
   :exlabel:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`

<!--en:aa3677ed-->
1. **La garantie de descente sur de nombreux pas.** Soit $f$ une fonction $L$-régulière minorée par $f^\star$, sur laquelle on exécute la descente de gradient à $\eta = 1/L$ à partir de $\mathbf{x}_0$.
    1. Sommez l':eqref:`gd-guarantee` sur $T$ pas pour montrer que $\min_{0 \le t < T} \|\nabla f(\mathbf{x}_t)\|^2 \le 2L\,(f(\mathbf{x}_0) - f^\star)/T$. Cette borne exige-t-elle la convexité ?
    1. Dans la vallée à partir de $(-5, -2)$ pour $T = 100$, comparez ce majorant à la norme au carré effective du gradient atteinte par l'itéré.
   :exlabel:`ex_gd-guarantee-long-run`

<!--en:12e58a20-->
1. [code] **Minimums accessibles et fonctionnement sous le bord de stabilité.**
    1. Localisez les quatre minimums locaux de $f(x) = x\cos(0.15\pi x)$ sur $(-20, 30)$, calculez $f''$ ainsi que le seuil de stabilité $2/f''$ en chacun d'eux, puis testez la descente de gradient initialisée à une distance de $0.01$ de chaque minimum à $0.9\times$ et $1.1\times$ son seuil.
       :exlabel:`ex_gd-minima-within-reach`
    1. Sur le réseau à 25 paramètres de la :numref:`subsec_gd-edge-of-stability`, prédisez l'acuité finale de `gd_sharpness(0.5, P0)` avant de l'exécuter, puis testez $\eta = 0.1$ pendant $50{,}000$ pas ($2/\eta = 20$) et expliquez pourquoi les exécutions qui ajustent les données avant d'atteindre $2/\eta$ restent monotones (`rising = 0%`).
       :exlabel:`ex_gd-below-the-edge`

<!--en:aca2846c-->
1. [code] **Préconditionnement diagonal après rotation et ordre de convergence de Newton.** ●
    1. Faites pivoter la vallée d'un angle $\theta$ via $\mathbf{H}_\theta = \mathbf{R}_\theta \operatorname{diag}(0.2, 4)\mathbf{R}_\theta^\top$. Calculez le nombre de conditionnement de la hessienne préconditionnée diagonalement $\mathbf{D}^{-1/2}\mathbf{H}_\theta\mathbf{D}^{-1/2}$ (où $\mathbf{D} = \operatorname{diag}(\mathbf{H}_\theta)$) en fonction de $\theta$, et vérifiez numériquement en $\theta = 45^\circ$ que le préconditionnement diagonal se réduit à un changement scalaire du taux d'apprentissage avec $\kappa = 20$.
       :exlabel:`ex_gd-diagonal-preconditioning`
    1. Exécutez la méthode de Newton 1D $x_{t+1} = x_t - f'(x_t)/f''(x_t)$ sur $f(x) = \cosh(0.5x)$ à partir de $x_0 = 10$, estimez l'ordre local de convergence $p$ dans $|x_{t+1}| \approx C|x_t|^p$ près de $0$ et établissez $p = 3$ à partir du développement de Taylor de $x - 2\tanh(0.5x)$.
       :exlabel:`ex_gd-newton-order`

<!--en:29170301-->
[Discussions](https://d2l.discourse.group/t/351)

<!--en:4001df12-->
Paysages et descente de gradient<br>**vallées mal conditionnées · nombre de conditionnement κ · points selles et plateaux · lemme de descente · bord de stabilité · préconditionnement**

<!--en:95a80165-->
::: {.slide title="Pourquoi la descente de gradient rampe ou diverge soudainement"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:b528e02e-->
- **Minimisation du risque empirique :** la mise à jour $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ en grande dimension ($d \gg 10^6$) est gouvernée non par de mauvais minimums locaux, mais par trois propriétés géométriques :

<!--en:173f3909-->
- **1. Mauvais conditionnement ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$) :** de forts rapports de courbure plafonnent les pas stables $\eta < 2/\lambda_{\max}$ et freinent les directions plates.

<!--en:47e0f47f-->
- **2. Points selles en grande dimension et raidissement progressif :** les points critiques à perte élevée sont essentiellement des points selles, et l'acuité $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ croît dynamiquement avant de se stabiliser en $2/\eta$.

<!--en:79117233-->
::: {.slide title="La vallée quadratique : courbures 0,2 et 4,0"}

<!--en:805524a0-->
[Le modèle quadratique]{.kicker}

<!--en:0c66987e-->
Considérons la vallée alignée sur les axes $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$, de gradient $\nabla f(\mathbf{x}) = (0.2x_1, 4x_2)$ et de courbures $\lambda_1 = 0.2, \lambda_2 = 4.0$ :

<!--en:91bab1ba-->
- **Mises à jour multiplicatives découplées :**
  $$x_i \leftarrow (1 - \lambda_i \eta)\, x_i$$

<!--en:35a21bd3-->
- **Plafond de stabilité ($x_2$, $\lambda_2 = 4$) :** la contraction $|1 - 4\eta| < 1$ exige **$\eta < 0.5$**.

<!--en:ce115c2a-->
- **Allure de convergence ($x_1$, $\lambda_1 = 0.2$) :** pour tout $\eta < 0.5$ stable, le multiplicateur plat vérifie $1 - 0.2\eta > 0.9$, éliminant $<10\%$ de l'erreur selon $x_1$ par pas.

<!--en:bec8f0c0-->
::: {.slide title="Dynamique à η = 0,45 : oscillation raide et reptation plate"}

<!--en:06892055-->
[Trajectoire dans la vallée]{.kicker}

<!--en:3558836f-->
- Pour $\eta = 0.45$ (juste sous le plafond de stabilité $2/\lambda_2 = 0.5$), les deux coordonnées évoluent à des rythmes très différents depuis $(-5, -2)$ :
  - **Paroi raide ($x_2$) :** le multiplicateur $1 - 4(0.45) = -0.80$ change de signe à chaque pas, dépassant le fond de la vallée tout en se réduisant de $20\%$ par pas.
  - **Fond plat ($x_1$) :** le multiplicateur $1 - 0.2(0.45) = 0.91$ rampe de façon monotone sans changer de signe ; après $30$ pas, $x_1 \approx -5 \times 0.91^{30} \approx -0.30$.

<!--en:231a1261-->
- L'opposé du gradient $(1, 8)$ en $(-5, -2)$ pointe presque perpendiculairement à travers la paroi raide, et non vers l'origine.

<!--en:cddce95a-->
::: {.slide title="Équilibrer les deux axes : taille de pas optimale η* = 0,476"}

<!--en:9a07be39-->
[Balayage de la taille du pas]{.kicker}

<!--en:e9e5fc20-->
- La convergence exige que *les deux* coordonnées passent sous $1\%$ de leur distance initiale :
  $$1 - \lambda_1 \eta^\star = -(1 - \lambda_2 \eta^\star)$$

<!--en:9dcbfe02-->
- La résolution donne $\eta^\star = \frac{2}{\lambda_1 + \lambda_2} = \frac{2}{4.2} \approx 0.476$, où les deux multiplicateurs ont pour module $0.905$ et atteignent $1\%$ en **$47$ pas**.

<!--en:520e0613-->
- **Paroi abrupte au-dessus de $\eta^\star$ :** descendre légèrement à $\eta = 0.45$ ne coûte que $2$ pas de plus ($49$), tandis que monter légèrement à $\eta = 0.49$ fait plus que doubler la durée ($113$ pas).

<!--en:9c5f5f8e-->
::: {.slide title="Formes quadratiques générales et nombre de conditionnement κ"}

<!--en:369fb24d-->
[Analyse dans la base propre]{.kicker}

<!--en:018a23dd-->
- **Modes propres découplés :** pour $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{H}\mathbf{x}$ de valeurs propres $0 < \lambda_{\min} \le \cdots \le \lambda_{\max}$, chaque vecteur propre $\mathbf{v}_i$ se contracte indépendamment d'un facteur $(1 - \eta\lambda_i)^t$.

<!--en:64bd6682-->
- **Plafond global de stabilité :** contracter tous les modes exige $|1 - \eta\lambda_i| < 1$, limité par le mode le plus raide : **$\eta < 2/\lambda_{\max}$**.

<!--en:b546660e-->
- **Nombre de conditionnement $\kappa = \lambda_{\max}/\lambda_{\min}$ :** en $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$, la contraction au pire cas vaut $\frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$, ce qui requiert **$t \approx \frac{\kappa}{2}\ln\frac{1}{\epsilon}$** pas.

<!--en:3ba3d9ca-->
::: {.slide title="Points critiques : pourquoi les points selles dominent à grand d"}

<!--en:a864f85b-->
[Géométrie non convexe]{.kicker}

<!--en:de5f0258-->
En tout point critique ($\nabla f(\mathbf{x}) = \mathbf{0}$), les valeurs propres de la hessienne $\mathbf{H} = \nabla^2 f(\mathbf{x})$ classent la géométrie locale :

<!--en:7cd7cdfc-->
- **Minimum local ($\mathbf{H} \succ \mathbf{0}$) :** les $d$ valeurs propres sont toutes strictement positives.

<!--en:bbb81a1a-->
- **Maximum local ($\mathbf{H} \prec \mathbf{0}$) :** les $d$ valeurs propres sont toutes strictement négatives.

<!--en:99b4182e-->
- **Point selle :** présence simultanée de valeurs propres strictement positives et négatives (p. ex. $z = x^2 - y^2$).

<!--en:694c6396-->
- **Rareté combinatoire des minimums à perte élevée :** si les signes des valeurs propres à perte élevée se répartissent à peu près symétriquement autour de zéro, les $d$ valeurs propres ne sont simultanément positives qu'avec probabilité $\sim 2^{-d}$, si bien que les points critiques à perte élevée sont presque tous des **points selles**.

<!--en:7d69cbdc-->
::: {.slide title="Pourquoi les points selles stricts ne piègent pas la descente de gradient"}

<!--en:2254ea91-->
[Échappement hors des points selles]{.kicker}

<!--en:51809a55-->
- **Répulsion exponentielle selon les modes instables :** en un point selle strict de valeur propre négative $\lambda = -\mu < 0$, chaque pas de gradient amplifie tout écart $c_t$ :
  $$c_{t+1} = (1 + \eta\mu)\, c_t$$

<!--en:f614500b-->
- **Variété stable de mesure nulle :** les initialisations aléatoires possèdent une projection instable non nulle avec probabilité $1$ (Lee et al., 2016).

<!--en:70cc3e66-->
- **Temps d'échappement logarithmique :** passer d'un écart initial $\delta > 0$ à une distance $1$ ne prend que $t \approx \frac{\ln(1/\delta)}{\eta\mu}$ pas, et le bruit des mini-lots écarte les itérés de la crête même lorsque $\delta = 0$.

<!--en:600960cb-->
::: {.slide title="Plateaux d'activation et spectres hessiens à valeurs aberrantes"}

<!--en:74fc93cd-->
[Plateaux et spectres neuronaux]{.kicker}

<!--en:53449900-->
- **Plateaux d'activation :** même sans point critique, les non-linéarités saturantes créent de vastes zones plates ; sur $f(x) = \tanh(x)$ en $x = 4$, $f'(4) = 1 - \tanh^2(4) \approx 0.0013$, si bien que la descente de gradient à $\eta = 1$ met $370$ pas rien que pour aller de $x = 4$ à $x = 2$.

<!--en:a5a6c253-->
- **Remède architectural :** les réseaux modernes éliminent les plateaux de saturation grâce aux activations ReLU/GELU, à LayerNorm/BatchNorm et aux connexions résiduelles.

<!--en:b5f2df5e-->
- **Spectre empirique de la hessienne :** subsiste un **mauvais conditionnement** sévère, mêlant un amas massif de valeurs propres proches de zéro et quelques grandes valeurs aberrantes positives dont le maximum (l'**acuité** $\lambda_{\max}$) plafonne $\eta < 2/\lambda_{\max}$.

<!--en:2567003f-->
::: {.slide title="L-régularité et lemme de descente"}

<!--en:93d69e5c-->
[Garanties non quadratiques]{.kicker}

<!--en:b83f2c8f-->
- **Majoration quadratique ($L$-régularité) :** si $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ partout, $f(\mathbf{x}+\boldsymbol{\epsilon}) \le f(\mathbf{x}) + \boldsymbol{\epsilon}^\top\nabla f(\mathbf{x}) + \frac{L}{2}\|\boldsymbol{\epsilon}\|^2$.

<!--en:47ef1e19-->
- **Le lemme de descente ($\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x})$) :**
  $$f(\mathbf{x} - \eta\nabla f(\mathbf{x})) \le f(\mathbf{x}) - \eta\Big(1 - \frac{\eta L}{2}\Big)\|\nabla f(\mathbf{x})\|^2$$

<!--en:f6b484df-->
- **Diminution garantie :** tout $0 < \eta < 2/L$ abaisse strictement $f$, le plus grand gain garanti en un pas $\frac{\|\nabla f\|^2}{2L}$ étant atteint en $\eta = 1/L$.

<!--en:086e89cd-->
::: {.slide title="Comment le taux d'apprentissage sélectionne les minimums selon l'acuité"}

<!--en:787edb90-->
[Stabilité linéaire des minimums]{.kicker}

<!--en:7cc06f81-->
- **Filtre de courbure :** au voisinage d'un minimum $x^\star$ de courbure $\lambda = f''(x^\star) > 0$, un pas multiplie l'écart $x - x^\star$ par $1 - \eta\lambda$ :
  - **Stable ($\lambda < 2/\eta$) :** $|1 - \eta\lambda| < 1$ attire les itérés vers $x^\star$.
  - **Instable ($\lambda > 2/\eta$) :** $1 - \eta\lambda < -1$ éjecte les itérés hors du bassin.

<!--en:b20f8be8-->
- **Sur $f(x) = x\cos(0.15\pi x)$ :** pour $\eta = 0.5$ ($2/\eta = 4$), le minimum profond et étroit ($f'' = 1.81$) comme le minimum peu profond et plat ($f'' = 0.98$) sont stables ; porter le taux à $\eta = 2.0$ ($2/\eta = 1$) déstabilise le minimum profond ($-2.62$) et impose la convergence vers le minimum plat.

<!--en:5230d79b-->
::: {.slide title="Sélection par l'acuité en action : η = 0,5 face à η = 2,0"}

<!--en:acde40e1-->
[Démonstration empirique]{.kicker}

<!--en:d7a6b308-->
- En partant de $x_0 = 10$ sur $f(x) = x\cos(0.15\pi x)$ :
  - **$\eta = 0.5$ ($2/\eta = 4 > 1.81$) :** converge rapidement vers le minimum profond et plus étroit en $x = 7.269$.
  - **$\eta = 2.0$ ($2/\eta = 1 < 1.81$) :** le minimum profond est instable ($1 - \eta f'' = -2.62$), si bien que l'itéré est catapulté hors du bassin profond et s'établit dans le minimum moins profond et plus plat près de $x = -1.83$ ($f'' = 0.98 < 1$).

<!--en:998dde88-->
- **Principe clé :** le taux d'apprentissage $\eta$ filtre les solutions selon leur **courbure ($\lambda_{\max} \le 2/\eta$)**, et non selon la profondeur de leur perte.

<!--en:a8e66899-->
::: {.slide title="Raidissement progressif et bord de stabilité"}

<!--en:da8a976d-->
[Dynamique des réseaux de neurones]{.kicker}

<!--en:f98549cb-->
- Dans les réseaux de neurones entraînés par descente de gradient en lot complet, l'acuité de la hessienne $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ n'est pas statique : elle **augmente régulièrement** à mesure que la perte baisse (**raidissement progressif**, Cohen et al., 2021).

<!--en:e5230551-->
- Sur un MLP $\tanh$ à 25 paramètres ajustant $y = \sin(3x)$, le calcul de la hessienne exacte $25 \times 25$ tous les $500$ pas sur $10$ initialisations aléatoires montre que :
  - L'acuité normalisée $\frac{\lambda_{\max}}{2/\eta}$ grimpe jusqu'à atteindre **$1.0$** ($\lambda_{\max} \approx 2/\eta$) et s'y stabilise jusqu'à la fin de l'entraînement.

<!--en:2c875903-->
::: {.slide title="Au bord de stabilité : descente non monotone" layout="tall-output"}

<!--en:b892d649-->
[Autostabilisation en 2/η]{.kicker}

<!--en:621b785e-->
- **Sur les $10$ initialisations aléatoires :** les exécutions à $\eta = 0.4$ s'arrêtent à l'acuité $\lambda_{\max} \approx 5.0 = 2/0.4$ ; la plupart des exécutions à $\eta = 0.25$ montent plus haut, jusqu'à $\lambda_{\max} \approx 8.0 = 2/0.25$ (quelques-unes ajustent d'abord les données et restent juste en dessous, avec une hausse sur $\approx 0\%$ des pas).

<!--en:61634499-->
- **Pourquoi l'entraînement ne diverge-t-il pas ?** Dès que $\lambda_{\max}$ dépasse momentanément $2/\eta$, l'oscillation croissante le long du vecteur propre le plus raide ($1 - \eta\lambda_{\max} \approx -1$, faisant monter la perte sur $\sim 50\%$ des pas) se couple aux dérivées troisièmes de la perte pour repousser l'itéré vers des régions plus plates (Damian et al., 2023).

<!--en:f1709aa0-->
::: {.slide title="Méthode de Newton et échec de l'inversion exacte de la hessienne"}

<!--en:f20fdef3-->
[Optimisation du second ordre]{.kicker}

<!--en:2102cae4-->
- **Pas de Newton ($\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1}\nabla f(\mathbf{x})$) :** remet chaque direction propre à l'échelle d'un facteur $1/\lambda_i$, ramenant $\kappa \to 1$ et résolvant toute forme quadratique définie positive en $1$ seul pas.

<!--en:e2201d53-->
- **Pourquoi le pas de Newton exact échoue en apprentissage profond :**
  1. **Stockage en $O(d^2)$ et inversion en $O(d^3)$ :** $\mathbf{H}$ compte $10^{18}$ éléments pour $d = 10^9$.
  2. **Attraction par les points selles :** les valeurs propres négatives $\lambda_i < 0$ inversent le signe du pas et poussent les itérés *en montée* vers les points selles ou les maximums.
  3. **Amplification du bruit :** inverser de minuscules estimations bruitées de courbure fait exploser la variance de mini-lot.

<!--en:6c1d068c-->
::: {.slide title="Préconditionnement diagonal : remettre chaque coordonnée à l'échelle"}

<!--en:5e0396e7-->
[Mise à l'échelle abordable par la courbure]{.kicker}

<!--en:bf70c3dc-->
- **La descente de gradient préconditionnée** $\mathbf{x} \leftarrow \mathbf{x} - \eta\mathbf{P}^{-1}\nabla f(\mathbf{x})$ remplace $\mathbf{H}$ par une approximation économique $\mathbf{P}$ en $O(d)$ qui abaisse le nombre de conditionnement effectif de $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$.

<!--en:1312c5d0-->
- **Préconditionnement diagonal ($\mathbf{P} = \operatorname{diag}(\mathbf{H})$) :**
  $$x_i \leftarrow x_i - \eta\,\frac{\partial_i f(\mathbf{x})}{H_{ii}}$$

<!--en:8248b32e-->
- Dans la vallée alignée sur les axes ($\operatorname{diag}(\mathbf{H}) = (0.2, 4)$), les deux coordonnées se contractent d'un facteur $1 - \eta$, ramenant $\kappa = 20 \to 1$ et atteignant une erreur de $1\%$ en **$7$ pas** pour $\eta = 0.5$ ($0.5^7 \approx 0.0078$) au lieu de $47$.

<!--en:e97a3476-->
::: {.slide title="Vérification des acquis : conditionnement, stabilité et acuité"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:14696181-->
Déterminez la réponse numérique exacte pour chaque scénario :

<!--en:e48c33c7-->
1. **Nombre de conditionnement et nombre de pas :** un objectif quadratique possède des valeurs propres comprises entre $\lambda_{\min} = 0.05$ et $\lambda_{\max} = 10$. Que valent le taux d'apprentissage maximal stable $\eta_{\max}$, le nombre de conditionnement $\kappa$ et le nombre approximatif de pas $t \approx \frac{\kappa}{2}\ln(1/\epsilon)$ pour atteindre une erreur $\epsilon = e^{-4} \approx 1.8\%$ au taux $\eta^\star$ ?

<!--en:f64231bc-->
2. **Prédiction du bord de stabilité :** sur le réseau $\tanh$ à 25 paramètres, si l'on exécute la descente de gradient en lot complet à $\eta = 0.5$, à quelle acuité de la hessienne $\lambda_{\max}$ le raidissement progressif va-t-il plafonner ?

<!--en:351a2bed-->
3. **Piège de la vallée pivotée :** si l'on fait pivoter $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ de $45^\circ$, que valent les éléments diagonaux $H_{11}, H_{22}$ de la hessienne pivotée, et quel est le nombre de conditionnement après préconditionnement diagonal ?

<!--en:557b98b6-->
**Réponses :**

<!--en:babefb6b-->
1. **$\eta_{\max} = 2/\lambda_{\max} = 0.2$** ; **$\kappa = 10 / 0.05 = 200$** ; et **$t \approx \frac{200}{2} \times 4 = 400$ pas**.

<!--en:03562ec1-->
2. L'acuité s'arrête au plafond de stabilité **$\lambda_{\max} \approx 2/\eta = 2/0.5 = 4.0$**.

<!--en:a57d0640-->
3. À $45^\circ$, $H_{11} = H_{22} = \frac{0.2 + 4.0}{2} = 2.1$ sont identiques. Diviser par $\operatorname{diag}(\mathbf{H})$ ne fait que multiplier $\eta$ par $1/2.1$, laissant **$\kappa = 20$ inchangé**, ce qui motive le momentum (§{sec_momentum}) et le préconditionnement matriciel complet (§{sec_muon}).

<!--en:780920cf-->
::: {.slide title="Résumé : paysages, conditionnement et descente de gradient"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:75261ab7-->
| Concept / phénomène | Formule mathématique | Comportement d'échelle et de stabilité | Implication pratique |

<!--en:ace98ed6-->
| **Plafond de stabilité quadratique** | $\eta < \frac{2}{\lambda_{\max}}$ | Le vecteur propre le plus raide change de signe et diverge si $\eta\lambda_{\max} \ge 2$ | La valeur propre aberrante de la hessienne plafonne le taux d'apprentissage global |

<!--en:74069387-->
| **Nombre de conditionnement $\kappa$** | $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1$ | Le nombre de pas vers l'exactitude $\epsilon$ croît en $t \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ en $\eta^\star = \frac{2}{\lambda_{\min}+\lambda_{\max}}$ | Aucun $\eta$ scalaire n'accélère les vallées mal conditionnées ($\kappa \gg 1$) |

<!--en:e241f550-->
| **Échappement des points selles stricts** | $c_{t+1} = (1 + \eta\mu)c_t$ ($\lambda = -\mu < 0$) | S'échappe en $O(\frac{1}{\eta\mu}\log\frac{1}{\delta})$ pas depuis une init. aléatoire | Les points selles en grande dimension ne piègent pas la descente de gradient |

<!--en:7fa69be4-->
| **Lemme de descente $L$-régulier** | $\Delta f \le -\eta(1 - \frac{\eta L}{2})\|\nabla f\|^2$ | Décroissance stricte pour $0 < \eta < 2/L$ ; meilleur pas garanti $\eta = 1/L$ | Minore le gain par pas lorsque $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ |

<!--en:8fdf881b-->
| **Bord de stabilité** | $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t)) \to \frac{2}{\eta}$ | Le raidissement progressif s'arrête en $2/\eta$ avec des pas non monotones | Un grand $\eta$ sélectionne des bassins plats ; l'échauffement y conduit |

<!--en:4e0e3516-->
| **Préconditionnement diagonal** | $\mathbf{x} \leftarrow \mathbf{x} - \eta\,\operatorname{diag}(\mathbf{H})^{-1}\nabla f(\mathbf{x})$ | Ramène $\kappa \to 1$ sur axes alignés en mémoire $O(d)$ ($47 \to 7$ pas) | Motive la mise à l'échelle en ligne dans AdaGrad, RMSProp et Adam |
