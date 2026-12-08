<!--en:f28333bc-->
# Méthodes adaptatives

<!--en:b4d32036-->
Les transformeurs de cet ouvrage, comme la plupart des grands réseaux de neurones, sont entraînés avec Adam ou sa variante AdamW (:numref:`sec_adamw`) plutôt qu'avec la simple descente de gradient stochastique. Une raison essentielle tient au pas d'apprentissage. Les méthodes de la :numref:`sec_mdl-stochastic-gradient-methods` appliquent un unique pas à chaque coordonnée, en ne l'ajustant qu'au fil du temps. Or un réseau moderne compte de $10^7$ à $10^{11}$ paramètres dont les courbures diffèrent de plusieurs ordres de grandeur et sont inconnues à l'avance. Lorsque toutes les coordonnées partagent un même pas, la direction la plus raide plafonne ce pas et les directions plates progressent à peine. Cette section demande comment un optimiseur peut choisir un pas distinct pour chaque coordonnée à partir des seuls gradients, et où cette stratégie atteint ses limites.

<!--en:6cd120e1-->
Notre fil conducteur illustre l'ampleur de l'enjeu. Considérons la vallée étroite $f(\mathbf{x}) = \tfrac12\bigl(x_1^2 + 1000\, x_2^2\bigr)$ en partant de $(1, 1)$. La descente de gradient munie du meilleur pas unique, $\eta = 2/1001$, a besoin de 6160 pas pour faire descendre $f$ sous $10^{-8}$, car un pas assez petit pour garder $x_2$ stable est mille fois trop petit pour $x_1$. La méthode de la boule lourde (heavy-ball) de la :numref:`sec_mdl-gradient-based-optimization`, qui ajoute une fraction du pas précédent à chaque nouveau pas, ramène ce compte à 296 pas. (Ces deux nombres sont légèrement inférieurs aux $6{,}908$ et $315$ pas cités là-bas, car cette section-là s'arrêtait sur la distance au minimiseur tandis que celle-ci s'arrête sur la valeur de $f$.) Un optimiseur qui attribue à chaque coordonnée son propre pas, estimé uniquement à partir des gradients observés, n'en demande que quelques dizaines. Plus frappant encore est ce dont ce nombre ne dépend pas : rendez la vallée cent fois plus étroite encore, et le nombre d'itérations n'augmente que de six pas.

<!--en:3879fea3-->
De tels chiffres spectaculaires sont faciles à produire et faciles à mal interpréter ; une grande partie de cette section vise donc à rendre la comparaison équitable. Nous exécuterons la méthode de la boule lourde à ses réglages théoriquement optimaux, soumettrons Adam à un simple balayage de pas et ferons également pivoter la vallée de $45^\circ$. Lors de ce test plus équitable, l'avantage d'Adam apparaît bien différent de ce que suggère le premier décompte.

<!--en:bf050975-->
Le mécanisme sous-jacent est simple : diviser le pas de chaque coordonnée par la moyenne quadratique de ses gradients passés, comme le font AdaGrad, RMSProp et Adam. Nous démontrons d'abord que cette normalisation rend Adam insensible à l'échelle de chaque coordonnée, puis nous suivons cette symétrie jusqu'aux frontières où elle se brise : une rotation de la vallée, une suite périodique de pertes convexes, la décroissance des poids (weight decay), les premiers pas de l'entraînement et la structure matricielle d'une couche. Deux résultats jouent le rôle principal : la proposition d'invariance d'échelle et l'analyse des points fixes d'AdamW. Les bornes de regret d'AdaGrad ainsi que les préconditionneurs structurés à la fin peuvent être omis en première lecture. Dans toute la section, $t$ indexe les pas de l'optimiseur, $h_i$ désigne la courbure de la coordonnée $i$ et $\lambda$ est le coefficient de décroissance des poids.

<!--en:b8cb0084-->
## Pas par coordonnée

<!--en:048b9652-->
### Une forme quadratique diagonale

<!--en:9f17ce41-->
Sur une forme quadratique, la descente de gradient exige un nombre de pas proportionnel au nombre de conditionnement $\kappa = h_{\max}/h_{\min}$, car son pas unique doit rester inférieur à $2/h_{\max}$ (:numref:`sec_mdl-gradient-based-optimization`). Le cadre le plus simple où un remède apparaît clairement est la forme quadratique diagonale à deux variables,

<!--en:40c33980-->
Comme chaque dérivée partielle ne dépend que de sa propre coordonnée, rien n'oblige les deux coordonnées à partager le même pas. Avec un pas distinct $\eta_i$ pour chaque coordonnée, $x_i$ est mis à jour en $x_i - \eta_i h_i x_i = (1 - \eta_i h_i)\, x_i$, et le choix $\eta_i = 1/h_i$ envoie chaque coordonnée à zéro en un seul pas. Pour $h = (1, 1000)$, les pas idéaux valent $1$ et $10^{-3}$. C'est la méthode de Newton pour une hessienne diagonale, et le nombre de conditionnement disparaît du nombre d'itérations.

<!--en:9c090f49-->
Deux obstacles séparent cet idéal d'un optimiseur utilisable en pratique : les courbures $h_i$ sont inconnues et évoluent au fil de l'entraînement, et les gradients observés sont des estimations bruitées sur mini-lots. Nous devons donc inférer le pas de chaque coordonnée à partir des seuls gradients, en utilisant l'amplitude du gradient comme substitut. Sur la forme quadratique diagonale, l'élément de gradient $g_i = h_i x_i$ a pour module $h_i |x_i|$. Tant que les coordonnées sont d'ordres de grandeur comparables, une coordonnée aux grands gradients présente aussi une forte courbure, de sorte que diviser par l'amplitude de son gradient revient en pratique à diviser par sa courbure. En revanche, lorsque les coordonnées diffèrent fortement d'échelle, $g_i/|g_i|$ reste de module unité : la normalisation fixe la distance parcourue à chaque pas à $\eta$, au lieu d'effectuer le véritable pas de Newton $x_i$.

<!--en:6bfb8f01-->
### AdaGrad

<!--en:e90d9fc2-->
La variabilité de la courbure est une première raison d'attribuer à chaque coordonnée son propre pas. Une seconde raison, indépendante, est que les coordonnées sont mises à jour à des fréquences très différentes. Un pas global décroissant tel que $\eta/\sqrt{t}$, choix classique en optimisation convexe en ligne et non lisse, traite toutes les coordonnées de manière identique. Supposons que la coordonnée 1 reçoive un gradient de $\pm 1$ à chaque pas tandis que la coordonnée 2 n'en reçoit un qu'une fois tous les $10^4$ pas, comme c'est le cas du poids d'un mot rare dans un modèle en sac de mots. À $t = 10^4$, un programme global réduit les deux pas à $\eta/100$, de sorte que l'unique observation concernant la coordonnée rare ne la déplace que d'un centième de $\eta$. Si au contraire chaque coordonnée accumule ses propres gradients au carré, les sommes cumulées valent $10^4$ et $1$, et diviser $\eta$ par leur racine carrée attribue $\eta/100$ à la coordonnée fréquente tout en laissant la coordonnée rare à $\eta$.

<!--en:521c1141-->
Tel est le principe d'**AdaGrad** :cite:`Duchi.Hazan.Singer.2011`. Notons $\mathbf{g}_t \odot \mathbf{g}_t$ le vecteur des éléments du gradient élevés au carré (abrégé en $\mathbf{g}_t^2$ dans la suite), les racines carrées et les divisions de vecteurs s'appliquant de même élément par élément. AdaGrad maintient la somme cumulée $\mathbf{s}_t$ des carrés des gradients et divise le pas par sa racine carrée :

<!--en:04ee4944-->
en partant de $\mathbf{s}_0 = \mathbf{0}$, où une petite constante $\epsilon$ évite la division par zéro (la :numref:`sec_adam` du texte principal place $\epsilon$ sous la racine carrée, ce qui ne change rien qualitativement ici). Le pas de chaque coordonnée décroît désormais selon son propre historique de gradients plutôt que selon le nombre global de pas.

<!--en:a5e0521d-->
*Le point de vue métrique.* La direction de plus forte pente dépend de la façon dont nous mesurons la longueur d'un pas. Pour la norme pondérée $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$ associée à une matrice définie positive $\mathbf{P}$, la direction de plus forte descente est $-\mathbf{P}^{-1}\nabla f$ (exercice :exref:`ex_mdl-gradient-based-optimization-show-that-is-de` de la :numref:`sec_mdl-gradient-based-optimization`). AdaGrad réalise la descente de plus forte pente dans la métrique diagonale $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$ : tout déplacement le long de la coordonnée $i$ est pénalisé proportionnellement à l'indice cumulé $\sqrt{\sum_{\tau \le t} g_{\tau,i}^2}$ attestant que son gradient a été grand. Une matrice telle que $\mathbf{P}_t$, qui remet le gradient à l'échelle avant d'effectuer un pas, est appelée **préconditionneur**. Là où la méthode de Newton emploie la courbure exacte $\mathrm{diag}(h_i)$, AdaGrad lui substitue l'historique des gradients (exercice :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`).

<!--en:4309c785-->
*Le point de vue du regret.* AdaGrad a été conçu à l'origine pour l'**optimisation convexe en ligne**, dans laquelle des pertes convexes $f_1, f_2, \ldots$ arrivent l'une après l'autre et l'apprenant doit choisir $\mathbf{x}_t$ avant d'observer $f_t$. La performance sur $T$ tours est mesurée par le **regret**, $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$ : l'excès cumulé de perte par rapport au meilleur point fixe choisi rétrospectivement. Dans ce cadre, un algorithme apprend lorsque son regret moyen (le regret divisé par $T$) tend vers zéro.

<!--en:69eba129-->
Sur un ensemble convexe de diamètre euclidien $D_2$ avec des gradients bornés $\|\mathbf{g}_t\| \le G$, la descente de gradient en ligne dotée d'un pas global bien réglé atteint un regret d'ordre $D_2 G \sqrt{T}$ (démontré à l'exercice :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`). AdaGrad, en revanche, atteint un regret d'ordre :cite:`Duchi.Hazan.Singer.2011`

<!--en:500e447f-->
où $D_\infty$ est le diamètre de l'ensemble en norme $\ell_\infty$. Chacune des $d$ coordonnées ne paie que pour son propre historique de gradients plutôt que pour la norme du gradient dans le pire cas sur l'ensemble des coordonnées.

<!--en:d259a5e5-->
Sur le pavé $[-1, 1]^d$, nous avons $D_2 = \sqrt{d}\, D_\infty$. Lorsque la masse des gradients se concentre sur un petit sous-ensemble de coordonnées, la borne d'AdaGrad est jusqu'à un facteur $\sqrt{d}$ plus petite ; lorsque la masse est répartie uniformément entre les coordonnées, les deux bornes coïncident. Pour des gradients à un seul élément non nul (one-hot) qui touchent la coordonnée $i$ avec probabilité $p_i$, le rapport espéré des deux bornes vaut au plus $\sum_i \sqrt{p_i}/\sqrt{d}$ (exercice :exref:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`). Pour des $p_i$ uniformes, ce rapport vaut $1.00$ bien que chaque gradient individuel soit creux, tandis que pour des fréquences de mots suivant la loi de Zipf d'exposant $1$ en dimension $d = 10^4$, il descend à $0.63$. L'avantage d'AdaGrad provient donc de la *concentration* de la masse des gradients sur certaines coordonnées, et non de la parcimonie à elle seule.

<!--en:150aae49-->
La racine carrée dans l':eqref:`eq_mdl-opt-adagrad` n'a rien d'arbitraire : c'est l'exposant exact qui équilibre les deux termes antagonistes dans la démonstration de la borne de regret (exercice :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`c).

<!--en:3820097b-->
Hors de l'optimisation convexe en ligne, toutefois, cette accumulation non bornée devient la principale faiblesse d'AdaGrad. En présence d'un bruit de gradient persistant de variance $\sigma^2$, la somme croît comme $s_{t,i} \approx \sigma^2 t$, de sorte que le pas effectif diminue comme $\eta/(\sigma\sqrt{t})$. AdaGrad comporte ainsi un programme de décroissance intégré, lié au nombre de pas plutôt qu'à l'avancement de l'optimisation. Cette vitesse en $1/\sqrt{t}$ est optimale pour le regret convexe, mais lors de longs entraînements non convexes elle fait décroître le pas inexorablement, que la perte continue ou non de diminuer, ne laissant presque plus aucun pas au moment où l'optimiseur atteint un plateau tardif.

<!--en:edc5ebc3-->
### RMSProp

<!--en:5ed10ad8-->
**RMSProp** :cite:`Tieleman.Hinton.2012` corrige cette décroissance en remplaçant la somme cumulée depuis l'origine par une moyenne mobile exponentielle, ce qui maintient l'estimation d'échelle sensible aux gradients récents :

<!--en:b940d53b-->
En déroulant la récurrence, on constate que $\mathbf{v}_t$ attribue au carré du gradient vieux de $k$ pas le poids $(1 - \beta_2)\beta_2^k$, si bien que le poids des anciens gradients est divisé par deux environ tous les $\log 2/(1 - \beta_2)$ pas : tous les 7 pas pour la valeur usuelle $\beta_2 = 0.9$ de RMSProp, et tous les 693 pas pour $\beta_2 = 0.999$. Les pas ne tendent plus vers zéro par construction. En contrepartie, tout grand gradient isolé est oublié à cette même échelle de temps, une vulnérabilité que nous exploiterons plus loin dans un contre-exemple.

<!--en:2f22123d-->
### Adam et sa correction de biais

<!--en:7c73fcf4-->
**Adam** :cite:`Kingma.Ba.2014` associe l'estimation du moment d'ordre deux de RMSProp à une moyenne mobile exponentielle du gradient lui-même, et corrige le biais dû à l'initialisation à zéro de ces deux moyennes. Avec les notations de la :numref:`sec_adam`, la mise à jour s'écrit

<!--en:533062a7-->
avec $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$ et les valeurs par défaut usuelles $\beta_1 = 0.9$, $\beta_2 = 0.999$ et $\epsilon = 10^{-8}$. Le moment d'ordre un $\mathbf{m}_t$ n'est autre que la vitesse de la boule lourde de la :numref:`subsec_mdl-momentum-acceleration` multipliée par $1 - \beta_1$, ce qui transforme une somme cumulée en moyenne pondérée et lisse le bruit de mini-lot que RMSProp seul suit directement.

<!--en:37466fe4-->
La division par $1 - \beta_2^t$ compense le départ en $\mathbf{v}_0 = \mathbf{0}$. En déroulant la récurrence, nous obtenons $\mathbf{v}_t = (1 - \beta_2) \sum_{\tau \le t} \beta_2^{\,t-\tau}\, \mathbf{g}_\tau^2$. Si l'échelle des carrés de gradients est stationnaire, avec $\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$ pour tout $\tau$, la sommation de la série géométrique donne

<!--en:7dfcc360-->
Ainsi, $\hat{\mathbf{v}}_t$ est un estimateur sans biais de $\overline{\mathbf{g}^2}$ à chaque pas $t$ sous l'hypothèse de stationnarité, et le même calcul avec $\beta_1$ montre que $\hat{\mathbf{m}}_t$ est sans biais pour le gradient moyen.

<!--en:7e2584b3-->
Sans cette correction, le déficit d'initialisation est à la fois important et persistant : à la valeur par défaut $\beta_2 = 0.999$, $\mathbf{v}_{10}$ ne capte qu'environ $1\%$ de sa cible stationnaire, et même à $t = 1000$ il n'en atteint encore que $63\%$ (:numref:`sec_adam`). Plus frappante encore est l'évolution de l'erreur au cours du temps. Omettre les deux corrections de biais fausse l'échelle de la mise à jour $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ d'un facteur $(1 - \beta_1^t)/\sqrt{1 - \beta_2^t}$, qui part de $3.16$ en $t = 1$ et, de façon peut-être surprenante, grimpe jusqu'à un pic de $6.6$ en $t = 12$. La moyenne du premier moment se remplit en une dizaine de pas, alors que celle du second moment en exige environ un millier. La :numref:`fig_mdl-opt-bias-correction` trace à la fois ce déficit et l'amplification du pas qui en résulte.

<!--en:fcba4800-->
![Correction de biais dans Adam. À gauche : en partant de zéro, la moyenne mobile $\mathbf{v}_t$ ne capte que la fraction $1-\beta_2^t$ de l'échelle des carrés de gradients ($63\%$ en $t=1000$ pour $\beta_2=0.999$) ; diviser par $1-\beta_2^t$ rétablit la pleine échelle à chaque pas. À droite : sans correction de biais, la mise à jour $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ est amplifiée par $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$, partant de $3.16$ en $t=1$, culminant à $6.6$ en $t=12$ car le numérateur se remplit en dix pas tandis que le dénominateur en prend mille, et ne revenant à $1$ qu'à l'échelle de temps $1/(1-\beta_2)$. Sans correction, Adam effectue ainsi ses plus grands pas au moment où son préconditionneur repose sur le moins de gradients.](../img/mdl-opt-bias-correction.svg)

<!--en:c1db5e82-->
Même un estimateur sans biais $\hat{\mathbf{v}}_t$ ne rend pas le pas lui-même sans biais. Comme Adam divise par $\sqrt{\hat{\mathbf{v}}_t}$ plutôt que par $\hat{\mathbf{v}}_t$, la concavité de la racine carrée biaise le dénominateur vers le bas : d'après l'inégalité de Jensen, $\mathbb{E}\sqrt{\hat{v}_t} < \sqrt{\mathbb{E}[\hat{v}_t]}$ sauf si $\hat{v}_t$ est constant. Le premier pas constitue le cas extrême. En $t = 1$, $\hat{m}_1 = g_1$ et $\sqrt{\hat{v}_1} = |g_1|$, de sorte que le rapport vaut $\mathrm{sign}(g_1)$ et que le pas a une amplitude $\eta$ sur chaque coordonnée, quel que soit le gradient, au lieu de $\eta\,|g_1|/\sigma$ pour un gradient d'échelle $\sigma$. Nous examinerons l'importance pratique de ce phénomène dans la :numref:`subsec_mdl-schedules-warmup`.

<!--en:b651f2b7-->
### Invariance d'échelle

<!--en:a4db9f9c-->
Dans notre exemple introductif, $h_2 = 1000\, h_1$, et pourtant Adam traverse la vallée comme si ce rapport de un à mille n'existait pas. La raison tient à une symétrie exacte de la mise à jour, qui constitue le résultat central de cette section.

<!--en:cc559ffa-->
**Proposition (Adam ignore l'échelle de chaque coordonnée).** *Soient $\epsilon = 0$ et $\mathbf{C} = \mathrm{diag}(c_1, \ldots, c_d)$ avec tous les $c_i > 0$. Supposons que deux problèmes aient des gradients liés par $\nabla \tilde{f}(\mathbf{x}) = \mathbf{C}\, \nabla f(\mathbf{x})$ en tout $\mathbf{x}$. Alors Adam, muni des mêmes paramètres $\beta_1$ et $\beta_2$, du même programme de pas et du même point initial, produit des itérés identiques sur les deux problèmes tant que les mises à jour restent définies.*

<!--en:2fc71354-->
Autrement dit, le second problème s'obtient à partir du premier en multipliant le gradient de la coordonnée $i$ par une constante strictement positive $c_i$. Nous notons ses grandeurs à l'aide d'un tilde.

<!--en:e02a93e7-->
**Démonstration.** Nous procédons par récurrence sur $t$. Supposons que les itérés coïncident jusqu'à $\mathbf{x}_t$. Alors $\tilde{\mathbf{g}}_\tau = \mathbf{C}\mathbf{g}_\tau$ pour tout $\tau \le t$. Comme les relations de récurrence définissant $\mathbf{m}$ et $\mathbf{v}$ sont linéaires en $\mathbf{g}_\tau$ et $\mathbf{g}_\tau^2$, nous obtenons $\tilde{m}_{t,i} = c_i m_{t,i}$ et $\tilde{v}_{t,i} = c_i^2 v_{t,i}$. Les dénominateurs de correction de biais étant les mêmes scalaires dans les deux problèmes, le rapport corrigé $\hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$ du second problème vaut $c_i \hat{m}_{t,i}/(c_i \sqrt{\hat{v}_{t,i}}) = \hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$. Les mises à jour coïncident donc, ce qui donne $\tilde{\mathbf{x}}_{t+1} = \mathbf{x}_{t+1}$. $\blacksquare$

<!--en:8b8b3462-->
Sur la forme quadratique diagonale, $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ n'est autre que le gradient de la cuvette sphérique $\tfrac12\|\mathbf{x}\|^2$ multiplié par $\mathbf{C} = \mathrm{diag}(h)$. Par conséquent, sur la vallée de rapport $1000{:}1$, Adam suit, pas après pas, exactement la même trajectoire que sur la cuvette sphérique ; or, sur cette cuvette, deux coordonnées initialisées à la même valeur restent égales à tout instant. Chaque coordonnée suit la même itération unidimensionnelle sur $\tfrac12 x^2$,

<!--en:b56dc9eb-->
où $\hat{v}_t$ réalise une moyenne des carrés passés $x_\tau^2$ pour $\tau \le t$. Comme les itérés antérieurs étaient plus grands, $\sqrt{\hat{v}_t}$ dépasse $|x_t|$ dès le deuxième pas, si bien que chaque mise à jour se déplace de moins de $\eta$ et se contracte géométriquement du facteur $1 - \eta/\sqrt{\hat{v}_t}$. Pour $\eta = 0.1$, ce facteur se resserre de $0.9$ en $t = 1$ à $0.67$ en $t = 48$ à mesure que $\hat{v}_t$ rattrape la diminution des itérés. Les itérés eux-mêmes sont totalement indépendants de $h_2/h_1$. Seul le critère d'arrêt dépend du rapport de courbure, car $f(\mathbf{x}_t) = \tfrac12(h_1 + h_2)\, x_t^2$ pondère l'itéré commun par les courbures. Rendre la vallée beaucoup plus étroite ne devrait donc ajouter qu'une poignée de pas de contraction géométrique, jamais un facteur $\kappa$.

<!--en:1e4bfbe8-->
Ce dont le nombre de pas dépend *effectivement*, en revanche, c'est la distance initiale mesurée en unités de $\eta$, puisque les premiers pas ont une longueur d'environ $\eta$ sur chaque coordonnée indépendamment de la courbure. Une expérience présentée dans la sous-section suivante vérifie directement ces deux prédictions.

<!--en:b77b3ded-->
En résumé, Adam mesure chaque coordonnée à l'aune de l'amplitude de son propre gradient, ce qui rend invisible tout changement d'échelle coordonnée par coordonnée. Trois réserves délimitent toutefois cette invariance. Premièrement, $\epsilon > 0$ brise la symétrie dès que les gradients d'une coordonnée diminuent jusqu'à l'ordre de $\epsilon$. Deuxièmement, la proposition ne dit rien d'un changement de base qui mélange les coordonnées, ce que nous testons ci-après sur la vallée pivotée. Troisièmement, Adam n'est pas en général une descente par le signe : sa mise à jour ne se réduit au **pas de signe** $\eta\,\mathrm{sign}(\mathbf{g}_t)$ que dans trois cas particuliers : en $t = 1$ ; lorsque $\beta_1 = \beta_2 = 0$ (exercice :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d) ; et, pour $\beta_1 = 0$, chaque fois que le module du gradient de chaque coordonnée demeure constant sur la fenêtre de mémoire de $\hat{\mathbf{v}}$.

<!--en:599b401d-->
## Mise à l'échelle des coordonnées et ses limites

<!--en:19e92af2-->
### Vallées alignées et pivotées

<!--en:5b375ea8-->
Quelle part des 6160 pas de la descente de gradient la seule mise à l'échelle des coordonnées élimine-t-elle, et ce gain subsiste-t-il lorsque la vallée subit une rotation ? Pour séparer la mise à l'échelle par coordonnée du momentum, nous comparons quatre méthodes : la descente de gradient à son pas unique optimal ; la méthode de la boule lourde à ses pas et momentum optimaux ; Adam avec $\beta_1 = 0$, qui ne fait que remettre à l'échelle ; et Adam avec son momentum par défaut $\beta_1 = 0.9$. Pour faire pivoter le problème d'un angle $\theta$, nous remplaçons $\mathrm{diag}(h)$ par $\mathbf{A}_\theta = \mathbf{R}_\theta\, \mathrm{diag}(h)\, \mathbf{R}_\theta^\top$, où $\mathbf{R}_\theta$ est la matrice de rotation $2 \times 2$, et nous faisons pivoter le point initial de concert, $\mathbf{x}_0 = \mathbf{R}_\theta (1, 1)^\top$, afin que le point de départ conserve les mêmes composantes le long des deux axes de courbure. En $\theta = \pi/4$, cela donne $\mathbf{A} = \left(\begin{smallmatrix}500.5 & -499.5\\ -499.5 & 500.5\end{smallmatrix}\right)$. Le code ci-dessous définit la vallée, une boucle comptant les pas nécessaires pour atteindre la tolérance cible et les trois mises à jour d'optimiseurs.

<!--en:4908b919-->
Avant de lire les nombres de pas, remarquez de quelles informations dispose chaque méthode. La descente de gradient et la boule lourde tournent à leurs réglages théoriquement optimaux, calculés sous forme explicite à partir des vraies courbures $1$ et $1000$. C'est un avantage généreux, puisqu'en pratique personne ne connaît les courbures extrêmes d'un réseau de neurones. Adam ne disposant d'aucune formule fermée, nous lui accordons ce qu'utiliserait un praticien : un balayage logarithmique de sept pas allant de $0.002$ à $2$ (espacés d'un facteur trois environ), en relevant pour chaque ligne sa meilleure entrée. La grille omet délibérément $\eta = 1$ : comme le premier pas d'Adam est de longueur $\eta$ sur chaque coordonnée (:numref:`subsec_mdl-schedules-warmup`), partir de $(1, 1)$ avec $\eta = 1$ atterrirait directement sur l'origine en un seul pas. Ce serait une coïncidence liée au point initial, et non une mesure équitable de la vitesse de l'optimiseur.

<!--en:3e6314ec-->
Examinons d'abord la vallée alignée. La mise à l'échelle par coordonnée seule ($\beta_1 = 0$) n'a besoin que de 22 pas à son meilleur réglage, contre 6160 pour la descente de gradient et 296 pour la boule lourde : treize fois moins de pas qu'une méthode de boule lourde informée des deux vraies courbures, de la part d'un optimiseur qui n'en connaît aucune. Cette ligne éclaire aussi ce que règle réellement le choix du pas dans Adam. Le nombre d'itérations varie approximativement en $1/\eta$, car les premiers pas ont une longueur proche de $\eta$ et le décompte total reflète surtout la distance au minimiseur mesurée en longueurs de pas. Aux deux plus grands pas, cependant, la mise à l'échelle seule ne converge jamais : l'itéré dépasse le minimum et s'installe dans un cycle faisant osciller chaque coordonnée entre $+\eta/2$ et $-\eta/2$. Adam a ainsi échangé une inconnue (la courbure) contre une autre : la distance au minimiseur en unités de $\eta$.

<!--en:65d8a2e1-->
L'ajout du momentum par défaut d'Adam ($\beta_1 = 0.9$) amène le décompte entre 165 et 205 pas sur toute la plage de pas allant de $0.02$ à $2$. Deux traits ressortent. Le premier est la robustesse : faire varier $\eta$ d'un facteur cent ne modifie le nombre d'itérations que d'un quart, et les deux plus grands pas qui oscillaient indéfiniment sans momentum convergent désormais proprement, car la moyenne de momentum amortit l'alternance des signes. La méthode de la boule lourde ne jouit d'aucune marge semblable : son pas optimal se situe à moins de $0.1\%$ de sa limite de stabilité $(2 + 2\beta)/\lambda_{\max}$ (exercice :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a de la :numref:`sec_mdl-gradient-based-optimization`), de sorte que son score de 296 pas présuppose une connaissance quasi exacte de la plus grande courbure. Le second trait est le prix de cette robustesse : le momentum rend Adam environ sept fois plus lent que la seule mise à l'échelle. La cause en est la limite de contraction en $\sqrt\beta$ établie dans la :numref:`subsec_mdl-momentum-acceleration` : une itération de momentum $\beta$ contracte tout mode à racines complexes au taux $\sqrt\beta$ par pas, et jamais plus vite. Après remise à l'échelle par coordonnée, les deux coordonnées évoluent en pratique sur une cuvette sphérique de nombre de conditionnement égal à un, où le momentum optimal est nul. Avec $\beta_1 = 0.9$, le facteur de contraction vaut $\sqrt{0.9} \approx 0.95$ par pas, ce qui prédit environ 230 pas pour atteindre la tolérance, en étroit accord avec les décomptes observés. Le momentum qui accélère la progression le long d'une vallée mal conditionnée agit comme un frein sur une cuvette sphérique, mais le réglage par défaut d'Adam l'applique sans condition.

<!--en:7bd57a4e-->
Passons maintenant à la vallée pivotée. La descente de gradient et la boule lourde demandent exactement le même nombre de pas qu'auparavant, car leurs mises à jour sont invariantes par rotation et pivotent simplement avec le problème. Celles d'Adam ne le sont pas. La mise à l'échelle seule échoue à atteindre la tolérance pour chacun des pas de la grille. Adam avec momentum converge, mais seulement vers le haut de la grille : son meilleur score est de 559 pas en $\eta = 2$, soit près du double des 296 pas de la boule lourde, et au plus petit pas il lui faut 12 862 pas, deux fois plus que la simple descente de gradient. Sa robustesse vis-à-vis du pas disparaît elle aussi, les décomptes s'étalant désormais sur un facteur supérieur à vingt d'un bout à l'autre de la grille.

<!--en:6ef861f0-->
Le verdict équitable comporte donc deux volets. Lorsque les axes de coordonnées s'alignent avec les directions principales de courbure, la mise à l'échelle par coordonnée bat d'un ordre de grandeur une boule lourde parfaitement réglée tout en exigeant bien moins d'informations préalables. Lorsque la vallée est pivotée, le bénéfice de la mise à l'échelle diagonale disparaît totalement ; le peu de convergence qui subsiste provient du momentum, et une boule lourde bien réglée accomplit cette tâche deux fois plus vite. Examinons ces deux volets de plus près.

<!--en:acd76d3c-->
Sur la vallée alignée, notre proposition d'invariance d'échelle prédit que les deux coordonnées suivent des itérés identiques tandis que la coordonnée raide reçoit un pas effectif mille fois plus petit. Ci-dessous, nous affichons les itérés et les pas effectifs $\eta/\sqrt{\hat{\mathbf{v}}_t}$ d'Adam réduit à la mise à l'échelle ($\epsilon = 0$, $\eta = 0.1$). Les deux dernières lignes testent ensuite ce qui gouverne réellement le nombre d'itérations en faisant varier le rapport de courbure sur cinq ordres de grandeur et en éloignant cent fois plus le point de départ de l'origine.

<!--en:99fcdd29-->
Dès le tout premier pas, les pas effectifs se trouvent dans le rapport exact $1000{:}1$ : le véritable rapport de courbure est retrouvé à partir des seules amplitudes de gradient, sans jamais former de hessienne. Les deux coordonnées coïncident à la précision en virgule flottante tout au long du calcul, et le pas effectif sur la coordonnée plate croît de $0.1$ à $0.33$ à mesure que $\hat{v}_t$ s'adapte à la diminution des gradients. Faire passer le rapport de courbure de $1$ à $10^3$ puis à $10^5$ n'augmente le nombre de pas que de 40 à 48 puis à 54 : une dégradation du conditionnement d'un facteur cent mille ne coûte que quatorze pas supplémentaires. Éloigner cent fois plus le point de départ, en revanche, porte ce nombre à 4145. Le nombre d'itérations mesure la distance initiale en unités de $\eta$, et ne ressent presque pas la courbure.

<!--en:41e7682b-->
Pourquoi une rotation de $45^\circ$ ruine-t-elle tout cela ? La matrice pivotée possède des éléments diagonaux proches de $500$, et sa direction raide $(-1, 1)/\sqrt{2}$ se projette à parts égales sur les deux axes de coordonnées. Le gradient de chaque coordonnée est donc dominé par le mode raide, si bien que les deux coordonnées accumulent des estimations d'échelle quasi identiques (sur l'ensemble des exécutions, leurs valeurs de $\hat{v}$ coïncident à un pour cent près). Comme un préconditionneur par coordonnée n'attribue qu'un seul scalaire à chaque coordonnée, il ne peut réduire la composante raide du gradient d'une coordonnée sans réduire d'autant sa composante plate. Avec des échelles égales sur les deux coordonnées, le préconditionneur se réduit à un multiple scalaire de l'identité. Adam sans momentum ($\beta_1 = 0$) retombe ainsi sur une descente de gradient dont le pas est dicté par le mode raide, condamnant le mode plat à ramper. Adam avec $\beta_1 = 0.9$ retombe sur la boule lourde : son momentum est proche de la valeur optimale $0.88$, mais son pas effectif $\eta/\sqrt{\hat{v}_t}$ est gouverné par l'historique des gradients plutôt que par la courbure, ce qui laisse même le meilleur point de la grille deux fois plus lent qu'une boule lourde réglée.

<!--en:311747ef-->
Sans momentum, l'exécution sur la vallée pivotée s'achève en oscillation. À mesure que la composante raide diminue initialement, $\hat{\mathbf{v}}$ décroît et le pas effectif grandit jusqu'à franchir la limite de stabilité $2/h_{\max}$ du mode raide. En $\eta = 0.2$, pas optimal pour la vallée alignée, la perte descend jusqu'à environ $10^{-3}$ vers $t = 1{,}700$, moment où le mode raide se met à osciller. Cette oscillation entretenue fige l'amplitude du gradient, entraînant $\hat{\mathbf{v}}_t \to \mathbf{g}_t^2$ de sorte que la mise à jour dégénère en un pas de signe $\eta\,\mathrm{sign}(\mathbf{g}_t)$ de longueur $\eta\sqrt{2}$ en travers de la vallée. L'itéré reste piégé indéfiniment dans un cycle d'ordre deux d'amplitude $\eta/\sqrt{2}$ et de perte $f = 250\,\eta^2 = 10$ (l'exercice :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity` vérifie cette formule sur toute la grille de pas). Le momentum moyennera ces pas alternés, raison pour laquelle les exécutions avec $\beta_1 = 0.9$ finissent par atteindre la tolérance cible. La :numref:`fig_mdl-opt-per-coordinate` illustre ces trois comportements sur une vallée assez peu encaissée pour être tracée lisiblement.

<!--en:2ce1db85-->
![Comparaison sur une vallée bidimensionnelle ($\kappa=20$ ; les expériences du texte utilisent $\kappa=10^3$, dont les lignes de niveau sont trop serrées pour être tracées) à partir du même point initial. (a) La descente de gradient à pas unique proche de la limite de stabilité oscille en travers de la direction raide tout en rampant le long de la direction plate. (b) La normalisation par coordonnée (Adam avec $\beta_1=0$) déplace les deux coordonnées à la même vitesse et s'incurve régulièrement vers le minimum. (c) Faire pivoter la vallée et le point de départ de $45^\circ$ désaligne les axes de coordonnées par rapport aux directions de courbure, laissant l'itéré ramper le long du fond de la vallée ($f=0.19$ après 40 pas, contre $4\times10^{-7}$ en (b)).](../img/mdl-opt-per-coordinate.svg)

<!--en:310c0576-->
**La mise à l'échelle par coordonnée élimine le mauvais conditionnement si et seulement si les axes de coordonnées s'alignent avec les vecteurs propres de la courbure.** Cette mise à l'échelle modifie la métrique par une matrice diagonale, et aucune matrice diagonale ne peut saisir une courbure le long de directions qui mélangent les coordonnées. Une matrice pleine construite à partir des produits dyadiques $\mathbf{g}_\tau\mathbf{g}_\tau^\top$ pivote avec le problème et évite ce défaut, mais la stocker et l'inverser est beaucoup trop coûteux pour les grands réseaux de neurones. Les préconditionneurs structurés étudiés à la fin de cette section lèvent cette limitation pour les matrices de poids en recourant à des facteurs compacts qui mélangent les coordonnées.

<!--en:2a362872-->
### Un contre-exemple convexe pour Adam

<!--en:26a8ad8c-->
RMSProp et Adam oublient les gradients passés, alors qu'AdaGrad s'en souvient indéfiniment. Cet oubli peut-il rendre insoluble même un problème convexe simple ? :citet:`Reddi.Kale.Kumar.2019` ont montré que oui, à l'aide d'une suite périodique unidimensionnelle de pertes convexes.

<!--en:7ab5b8c6-->
**Proposition (Adam peut ne pas converger).** *Soit $C > 2$ et considérons l'optimisation en ligne sur $x \in [-1, 1]$ pour les pertes périodiques*

<!--en:218e7b84-->
*Exécutons Adam sans correction de biais, avec $\beta_1 = 0$, $\beta_2 = 1/(1 + C^2)$, des pas $\eta_t = \eta/\sqrt{t}$ vérifiant $\eta < \sqrt{1 - \beta_2}$ et une projection de chaque itéré sur $[-1, 1]$, en partant de $x_1 = 1$. Alors $x_t > 0$ pour tout $t$ et $x_{3k+1} = 1$ pour tout $k \ge 0$. Chaque période de trois pas ajoute au moins $2C - 4 > 0$ au regret, de sorte que le regret moyen ne tend jamais vers zéro.* :cite:`Reddi.Kale.Kumar.2019`

<!--en:0e799958-->
Ici, la projection sur $[-1, 1]$ se réduit à un écrêtage (la :numref:`sec_mdl-constrained-optimization-duality` traite la projection dans le cas général). Comme la somme des gradients sur chaque période de trois pas vaut $C - 2 > 0$, le meilleur point fixe rétrospectif est $x^\star = -1$. Pourtant, Adam revient en $x = +1$, le pire point de l'intervalle, au début de chaque période. Chaque période coûte au moins $C - 2$ à Adam (il subit $C$ au premier pas en $x = 1$, et au moins $-1$ à chacun des deux autres), tandis que $x^\star = -1$ subit $-(C - 2)$, ce qui produit un accroissement de regret d'au moins $2C - 4$ par période. La démonstration procède par récurrence sur les périodes ; l'exercice :exref:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand` détaille l'étape clé, où $\eta < \sqrt{1 - \beta_2}$ garantit que le pas descendant reste dans $(0, 1]$. Cet échec n'est pas non plus un artefact du choix $\beta_1 = 0$ : le même article construit, pour tout couple fixé tel que $\beta_1 < \sqrt{\beta_2}$, à la fois une suite convexe en ligne et un problème convexe stochastique sur lesquels Adam échoue à converger.

<!--en:cfeb61e0-->
Nous pouvons observer directement ce mécanisme sur une seule période avec $C = 4$ et $\beta_2 = 1/17$, une fois que $v$ s'est stabilisé sur son cycle périodique stationnaire. À la suite des gradients $+4, -1, -1$, l'estimation du second moment $v$ prend les valeurs $15.12$, $1.83$ et $1.05$, de sorte que $\sqrt{v}$ vaut $3.89$, $1.35$ et $1.02$. Les trois déplacements résultants $-\eta g_t/\sqrt{v_t}$ valent

<!--en:e2f22645-->
ce qui produit une dérive nette de $+0.69\,\eta$ par période en direction de $+1$. La normalisation plafonne le grand gradient rare $+C$ à un déplacement d'environ $\eta$, à peine supérieur à celui produit par un gradient de taille $1$, et $v$ oublie le pic en $C^2$ en deux pas. Ensemble, les deux gradients $-1$ poussent donc $x$ plus loin vers le haut que l'unique gradient $+C$ ne le tire vers le bas. En comparaison, la SGD ordinaire de pas $\eta g_t/C$ se déplace de $-\eta$, $+0.25\,\eta$ et $+0.25\,\eta$, soit un bilan net de $-0.5\,\eta$ vers l'optimum. Contrairement au plancher de bruit de la SGD à pas constant (:numref:`sec_mdl-stochastic-gradient-methods`), la dérive d'Adam dans le mauvais sens ne disparaît pas lorsque le pas diminue : elle pointe vers $+1$ pour toute taille de pas.

<!--en:c89fcc42-->
Pour corriger ce défaut, :citet:`Reddi.Kale.Kumar.2019` ont proposé **AMSGrad**, qui remplace $\mathbf{v}_t$ au dénominateur par le maximum cumulé $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$ de la moyenne non corrigée. Le pas effectif $\eta_t/\sqrt{\tilde{v}_t}$ est alors décroissant, de sorte qu'un grand gradient n'est jamais oublié. Dans notre exemple périodique, $\tilde{v}$ demeure fixé à $15.12$ tout du long, ramenant les trois déplacements à $-1.03\,\eta$, $+0.26\,\eta$ et $+0.26\,\eta$, soit un bilan net de $-0.51\,\eta$ vers l'optimum. Adam devrait donc converger vers $+1$, tandis qu'AMSGrad et la SGD convergent vers $-1$. La cellule ci-dessous teste les trois méthodes avec la même décroissance en $1/\sqrt{t}$ en partant de $x = 0$, milieu de l'intervalle, afin qu'Adam ne soit même pas initialisé à la mauvaise extrémité.

<!--en:9b327bb1-->
Ici, `alpha` joue le rôle de $\eta$ dans la proposition, et $\eta = 0.5 < \sqrt{16/17}$, de sorte que l'hypothèse sur le pas est vérifiée. Même en partant du milieu de l'intervalle, Adam marche droit vers $+1$ : à partir de $t \approx 300$, il revient en $+1$ à chaque période et ne redescend jamais sous $0.97$. Pendant ce temps, AMSGrad et la SGD se rapprochent régulièrement de l'optimum $-1$ et s'accordent jusqu'à la deuxième décimale. Ce contre-exemple prouve qu'Adam ne dispose d'aucune garantie générale de convergence convexe, même s'il faut le lire comme un résultat d'existence plutôt que comme une prédiction d'échec sur les problèmes courants d'apprentissage profond.

<!--en:23148934-->
## Décroissance découplée des poids

<!--en:b3edf4e9-->
### Décroissance couplée et découplée

<!--en:724c667f-->
Presque toute recette d'entraînement moderne inclut une décroissance des poids, ce qui impose à un optimiseur adaptatif un choix de conception : le terme de décroissance doit-il traverser le préconditionneur ? Pour la SGD, la distinction n'existe pas. Ajouter une pénalité $\ell_2$ égale à $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ à la perte ajoute $\lambda \mathbf{w}$ au gradient, et la mise à jour résultante $\mathbf{w}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{w}_t) = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\, \mathbf{g}_t$ est simultanément un pas de gradient sur la perte et une contraction uniforme des poids (:numref:`sec_adamw`, qui note $\mathbf{x}$ les poids). Au sein d'Adam, toutefois, ces deux mécanismes divergent. En injectant le gradient pénalisé dans l':eqref:`eq_mdl-opt-adam` et en isolant le terme de décroissance (en fixant $\beta_1 = 0$ pour plus de clarté, de sorte que la mise à jour vaut $-\eta\,(\mathbf{g}_t + \lambda\mathbf{w}_t)/(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$), la contraction par pas de la coordonnée $i$ devient

<!--en:de0b11f2-->
Dans Adam couplé, le préconditionneur divise à la fois le gradient de la perte et celui de la pénalité, si bien que le taux de contraction d'une coordonnée est inversement proportionnel à l'échelle de son gradient : les poids ayant de grands gradients décroissent à peine, tandis que les poids peu actifs sont fortement réduits. **AdamW** :cite:`Loshchilov.Hutter.2019` découple les deux opérations afin que seul le gradient de la perte traverse le préconditionneur, tandis que la décroissance des poids agit directement sur les paramètres :

<!--en:302a6c6f-->
Chaque coordonnée se contracte désormais du même facteur $1 - \eta\lambda$ à chaque pas, exactement comme pour la SGD, et les moyennes de moments ne suivent que le gradient de la perte.

<!--en:56064a30-->
`torch.optim.Adam(weight_decay=...)` ajoute $\lambda\mathbf{w}$ au gradient : il implémente la règle couplée. `torch.optim.AdamW` implémente la règle découplée de l':eqref:`eq_mdl-opt-adamw-decoupled`.

<!--en:12fe1b77-->
`mx.optimizer.Adam(wd=...)` ajoute $\lambda\mathbf{w}$ au gradient : il implémente la règle couplée. `mx.optimizer.AdamW` applique la décroissance des poids hors du préconditionneur.

<!--en:dcfaee23-->
Dans Keras, `weight_decay` est un argument commun à tous les optimiseurs et s'applique aux poids hors du préconditionneur ; `keras.optimizers.Adam(weight_decay=...)` et `keras.optimizers.AdamW` implémentent donc tous deux la règle découplée. La règle couplée exige d'ajouter explicitement une pénalité $\ell_2$ à la perte.

<!--en:b8ef462e-->
`optax.adam` ne possède pas d'argument de décroissance des poids ; `optax.adamw` implémente la règle découplée. La règle couplée exige une pénalité explicite dans la perte, ou bien `optax.chain(optax.add_decayed_weights(lam), optax.adam(eta))`, qui ajoute $\lambda\mathbf{w}$ au gradient avant qu'Adam ne le reçoive.

<!--en:20363763-->
Le test le plus net de l':eqref:`eq_mdl-opt-adamw` porte sur un poids dont le gradient de perte se réduit à un pur bruit centré, ne laissant que la décroissance des poids comme dérive systématique. Si le bruit a pour écart-type $\sigma$, alors $\sqrt{\hat{v}} \approx \sigma$ ; nous nous attendons donc à ce qu'Adam couplé contracte le poids jusqu'à environ $e^{-\eta\lambda T/\sigma}$ après $T$ pas, tandis qu'AdamW devrait contracter chaque poids jusqu'à $(1 - \eta\lambda)^T$ quel que soit $\sigma$. Ci-dessous, nous initialisons $10^4$ poids soumis à une échelle de bruit $\sigma = 10$ et $10^4$ poids soumis à $\sigma = 0.1$, tous en $w = 1$, exécutons 4000 pas de chaque méthode avec $\eta = 10^{-3}$ et $\lambda = 0.1$, puis comparons les moyennes de chaque groupe à ces prédictions.

<!--en:d367a808-->
Une même valeur de $\lambda$ confère aux deux groupes des taux de décroissance couplée de $10^{-5}$ et $10^{-3}$ par pas, soit un rapport de un à cent. Les poids bruités conservent $0.96$ de leur amplitude initiale comme prédit, tandis que les poids calmes tombent à environ $0.03$, légèrement au-dessus de l'estimation $0.018$. Ce léger écart s'explique aisément : au voisinage de $w = 1$, le gradient de pénalité $\lambda w = 0.1$ d'un poids calme est d'ordre comparable à son bruit et gonfle son propre $\hat{v}$, ce qui freine sa décroissance initiale. Sous AdamW, en revanche, les deux groupes terminent exactement à $0.67 = (1 - \eta\lambda)^{4000}$. Pour AdamW, cette prédiction est exacte en espérance, car les pas de bruit normalisés sont centrés et la décroissance multiplicative est identique à chaque pas.

<!--en:fffcc2e8-->
### Points fixes

<!--en:31a51a35-->
L'expérience de bruit pur ne possède pas de point stationnaire parce que ses gradients ne se stabilisent jamais. Avec des gradients exacts, en revanche, un optimiseur peut s'immobiliser, et en un point fixe $\lambda$ revêt une signification étonnamment différente.

<!--en:a83d47ae-->
**Proposition (points fixes des décroissances couplée et découplée).** *Supposons que le gradient $\mathbf{g}(\mathbf{w}) = \nabla\ell(\mathbf{w})$ d'une perte $\ell$ soit exact (sans bruit), soit $\epsilon > 0$, et appelons $\mathbf{w}$ un point fixe d'une mise à jour si celle-ci s'y annule une fois les estimations de moments stabilisées. (a) Adam appliqué à $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ admet un point fixe en $\mathbf{w}$ si et seulement si $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$, soit le même point stationnaire que la SGD sur la perte pénalisée. (b) AdamW admet un point fixe en $\mathbf{w}$ si et seulement si, pour chaque coordonnée $i$,*

<!--en:b4d018d0-->
*Tout point fixe d'AdamW se situe donc strictement à l'intérieur du pavé $|w_i| < 1/\lambda$, et lorsque $\epsilon \to 0$ la condition se réduit à une dichotomie : ou bien $g_i = 0$, ou bien $|w_i| = 1/\lambda$ avec $w_i$ de signe opposé à $g_i$.*

<!--en:0dbecf85-->
**Démonstration.** En un point fixe, le vecteur $\mathbf{u}$ injecté dans les moyennes de moments est constant, de sorte que $\hat{\mathbf{m}}_t \to \mathbf{u}$ et $\hat{\mathbf{v}}_t \to \mathbf{u}^2$. (a) Pour Adam couplé, $\mathbf{u} = \mathbf{g} + \lambda\mathbf{w}$, et la mise à jour de la coordonnée $i$ tend vers $-\eta\, u_i/(|u_i| + \epsilon)$, qui s'annule si et seulement si $u_i = 0$. (b) Pour AdamW, $\mathbf{u} = \mathbf{g}$, si bien que la mise à jour de la coordonnée $i$ tend vers $-\eta\lambda w_i - \eta\, g_i/(|g_i| + \epsilon)$ ; en l'égalant à zéro et en multipliant par $(|g_i| + \epsilon)/\eta$, nous obtenons l':eqref:`eq_mdl-opt-adamw-fixed-point`. Le passage aux valeurs absolues donne $|w_i| = |g_i|/\bigl(\lambda(|g_i| + \epsilon)\bigr) < 1/\lambda$. En faisant tendre $\epsilon \to 0$, la condition devient $\lambda w_i |g_i| = -g_i$, ce qui a lieu précisément lorsque $g_i = 0$ ou $\lambda w_i = -\mathrm{sign}(g_i)$. $\blacksquare$

<!--en:05dcd101-->
Cette proposition caractérise les points fixes ; elle n'affirme ni qu'il en existe un, ni que les itérés y convergent. Cette dichotomie n'a d'ailleurs rien d'une simple curiosité asymptotique : comme $1 - \lambda|w_i| = \epsilon/(|g_i| + \epsilon)$, pour $\epsilon = 10^{-8}$ chaque coordonnée ou bien se trouve à une fraction $\epsilon/|g_i|$ du bord du pavé, ou bien présente un gradient d'ordre $\epsilon$.

<!--en:f4d7c4be-->
Un exemple unidimensionnel rend le contraste concret. Considérons $\ell(w) = \tfrac12 (w - 3)^2$, dont le minimiseur sans contrainte est $w = 3$. Pour $\lambda = \tfrac14$, Adam couplé s'arrête au minimiseur pénalisé $3/(1 + \lambda) = 2.4$, tandis qu'AdamW s'arrête en $3.0$ : le pavé $|w| \le 4$ n'est pas actif, de sorte que la décroissance découplée laisse le minimiseur intact. Pour $\lambda = 1$, Adam couplé s'arrête en $1.5$, tandis qu'AdamW est bloqué en $1.0$, pile sur le bord du pavé.

<!--en:097017df-->
Les deux interprétations de $\lambda$ sont ainsi radicalement distinctes. Dans le régime d'entraînement dominé par le bruit, AdamW applique une contraction uniforme par pas sur toutes les coordonnées tandis qu'Adam couplé la déforme selon l'échelle des gradients. Aux points fixes à gradients exacts, les rôles s'inversent : Adam couplé préserve la solution du maximum a posteriori (MAP) associée à une loi a priori gaussienne sur les poids (:numref:`sec_mdl-maximum_likelihood`), tandis qu'AdamW transforme $\lambda$ en le rayon $1/\lambda$ d'un pavé de contrainte $\ell_\infty$ :cite:`Xie.Li.2024`. L'exercice :exref:`ex_mdl-adaptive-stochastic-methods-adamw-linf` relie directement ce pavé à l'optimisation sous contraintes.

<!--en:8ba51c39-->
## Échauffement

<!--en:662df56c-->
Au pas $t = 1$, les moments corrigés du biais d'Adam valent $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ et $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, de sorte que la mise à jour se réduit à $\eta\,\mathrm{sign}(\mathbf{g}_1)$ : un pas de pleine amplitude $\eta$ sur chaque coordonnée. Une coordonnée dont le gradient vaut $10^{-6}$ se déplace tout autant qu'une autre dont le gradient vaut $10^3$, sur la foi d'un seul mini-lot. L'**échauffement** (warmup) fait croître progressivement le pas depuis une valeur proche de zéro au cours des premiers pas de l'entraînement :cite:`Goyal.Dollar.Girshick.ea.2017`, maintenant ces premières mises à jour à faible amplitude. Il est tentant d'attribuer cette instabilité initiale au préconditionneur $\hat{\mathbf{v}}_t$, qui en $t = 1$ ne repose que sur un unique échantillon. Une expérience simple montre qu'un autre mécanisme est à l'œuvre.

<!--en:91368d6f-->
Un pas d'amplitude $\eta$ est-il réellement excessif ? Pas pour une coordonnée dotée d'un gradient cohérent, dont le pas en régime stationnaire vaut également $\eta$. Pour une coordonnée dont le gradient n'est que pur bruit, en revanche, il s'agit d'un déplacement parasite. Pour mesurer l'ampleur de ce mouvement inutile, nous tirons à chaque pas $2 \times 10^4$ coordonnées de gradient indépendantes suivant $\mathcal{N}(0, 1)$, exécutons Adam avec ses paramètres par défaut et suivons la moyenne quadratique de la mise à jour en unités de $\eta$. Nous comparons quatre courbes : Adam standard ; Adam où $\hat{\mathbf{v}}_t$ est remplacé par la variance exacte $\sigma^2 = 1$ (éliminant entièrement l'erreur d'estimation du préconditionneur) ; Adam privé de ses deux corrections de biais ; et Adam multiplié par un échauffement linéaire sur les $20$ premiers pas.

<!--en:8f93d401-->
Adam standard démarre avec une mise à jour quadratique moyenne de $1.00\,\eta$, redescend à $0.33\,\eta$ dès $t = 10$ et se stabilise en une cinquantaine de pas à $\sqrt{(1 - \beta_1)/(1 + \beta_1)}\,\eta = 0.23\,\eta$, qui est l'amplitude stationnaire d'une moyenne mobile exponentielle d'un bruit blanc unitaire indépendant. Sur une coordonnée de bruit pur, les premiers pas d'Adam sont donc environ quatre fois plus grands que leur taille stationnaire, et ce régime transitoire dure une dizaine de pas.

<!--en:1f64076c-->
Le préconditionneur bruité est-il responsable ? La deuxième courbe répond par la négative. Remplacer $\hat{\mathbf{v}}_t$ par la variance exacte laisse la mise à jour quadratique moyenne inchangée à $0.01$ près à chaque pas (le bruit d'échantillonnage sur $2 \times 10^4$ coordonnées). Ce gonflement d'un facteur quatre provient de la moyenne de *momentum*, qui a besoin d'environ $1/(1 - \beta_1) = 10$ pas pour moyenner un bruit indépendant. Ce que fait réellement le préconditionneur en $t = 1$, c'est égaliser des coordonnées d'échelles différentes, un effet masqué lorsque toutes les coordonnées partagent $\sigma = 1$.

<!--en:0a3d43a1-->
La correction de biais importe bien davantage. Sans elle, la première mise à jour bondit à $3.16\,\eta$, conformément au facteur $(1 - \beta_1)/\sqrt{1 - \beta_2}$ de la :numref:`fig_mdl-opt-bias-correction`, et le transitoire s'étire d'une dizaine à plusieurs centaines de pas : la mise à jour vaut encore environ $0.75\,\eta$ en $t = 100$ et $0.29\,\eta$ en $t = 1000$, car $\mathbf{v}_t$ non corrigé se remplit à l'échelle de temps lente $1/(1 - \beta_2) = 1000$. Un optimiseur non corrigé aurait besoin d'un échauffement de mille pas uniquement pour compenser sa propre initialisation à zéro. Une fois la correction de biais en place, une rampe linéaire sur seulement $20$ pas maîtrise ce qu'il reste, maintenant la courbe avec échauffement sous $0.26\,\eta$ de bout en bout.

<!--en:03533d22-->
Cela explique des échauffements de quelques dizaines de pas, mais non les milliers de pas souvent employés lors des entraînements à grande échelle. Des échauffements plus longs répondent à un second mécanisme absent de ce modèle de bruit : la courbure. Un pas n'est stable qu'au-dessous du plafond $2/\lambda_{\max}$ imposé par la direction de plus forte courbure (:numref:`subsec_mdl-quadratic-model`). Juste après une initialisation aléatoire, cette courbure peut être inhabituellement élevée et évoluer rapidement, de sorte qu'un pas sans danger plus tard dans l'entraînement peut se révéler instable au départ. La :numref:`subsec_scheduler-warmup` réexamine ces deux mécanismes sur un véritable réseau de neurones et mesure directement les tailles de pas initiales.

<!--en:88072fff-->
## Préconditionneurs structurés

<!--en:60b912af-->
### Facteurs de Kronecker

<!--en:ddb91a09-->
Notre vallée pivotée a mis en échec tous les préconditionneurs diagonaux. Toutes les méthodes de cette section partagent la forme préconditionnée $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \mathbf{P}_t^{-1} \mathbf{g}_t$ pour une matrice définie positive $\mathbf{P}_t$ : la descente de gradient utilise $\mathbf{P} = \mathbf{I}$, la méthode de Newton emploie la hessienne $\nabla^2 f$, et Adam se sert d'une matrice diagonale estimée à partir des gradients passés. Une matrice de courbure pleine capte la raideur dans n'importe quelle direction, alignée ou non avec les axes, mais elle est beaucoup trop volumineuse pour être stockée. Une seule matrice de poids de taille $4096 \times 4096$ compte déjà $1.7 \times 10^7$ paramètres ; sa matrice de courbure pleine contiendrait $2.8 \times 10^{14}$ éléments, exigeant environ deux pétaoctets en double précision.

<!--en:5459c0b2-->
Ce qui rend un compromis possible, c'est que les paramètres d'un réseau de neurones sont organisés en matrices. Considérons une couche linéaire $\mathbf{y} = \mathbf{W}\mathbf{a}$ de matrice de poids $\mathbf{W} \in \mathbb{R}^{m \times n}$, d'entrée $\mathbf{a} \in \mathbb{R}^n$ et de gradient en sortie $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$. Le gradient par rapport à $\mathbf{W}$ est le produit dyadique de rang un $\boldsymbol{\delta}\mathbf{a}^\top$. En notant $\mathrm{vec}(\mathbf{V})$ le vecteur obtenu en empilant les colonnes d'une matrice $\mathbf{V}$, nous avons $\mathrm{vec}(\boldsymbol{\delta}\mathbf{a}^\top) = \mathbf{a} \otimes \boldsymbol{\delta}$, où le **produit de Kronecker** $\mathbf{B} \otimes \mathbf{D}$ est la matrice par blocs dont le bloc $(i, j)$ vaut $b_{ij}\mathbf{D}$.

<!--en:142468bc-->
La courbure par produit dyadique de cette couche, c'est-à-dire le bloc de la matrice d'information de Fisher $\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$ (que nous étudierons dans la :numref:`sec_mdl-maximum_likelihood`) associé à $\mathbf{W}$, s'écrit donc $\mathbb{E}\bigl[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)\bigr]$. **K-FAC** :cite:`Martens.Grosse.2015` approche cette espérance par le produit de Kronecker $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$, où $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top]$ est de taille $n \times n$ et $\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top]$ est de taille $m \times m$. Cette factorisation serait exacte si les entrées et les gradients de sortie étaient statistiquement indépendants ; personne ne s'attend à ce qu'il en soit ainsi dans un réseau entraîné, mais l'approximation est retenue parce qu'elle s'inverse à moindre coût.

<!--en:886d89a0-->
Plus précisément, l'inverse d'un produit de Kronecker agit directement sur la matrice de gradient non empilée. Pour des facteurs symétriques inversibles,

<!--en:bdd447e3-->
Pour vérifier cette identité, écrivons la colonne $j$ du produit $\mathbf{D}\mathbf{V}\mathbf{B}$ sous la forme $\sum_k b_{kj}\, \mathbf{D}\mathbf{v}_k$, où $\mathbf{v}_k$ désigne la colonne $k$ de $\mathbf{V}$. Empiler ces colonnes produit le produit par blocs $(\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$, d'où $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$. En combinant $(\mathbf{B} \otimes \mathbf{D})^{-1} = \mathbf{B}^{-1} \otimes \mathbf{D}^{-1}$ avec la symétrie des facteurs, le choix $\mathbf{B} = \mathbf{S}_{\mathrm{in}}^{-1}$ et $\mathbf{D} = \mathbf{S}_{\mathrm{out}}^{-1}$ fournit l':eqref:`eq_mdl-opt-kronecker`. De cette manière, une matrice de courbure comptant $(mn)^2$ éléments est inversée et appliquée par l'intermédiaire de deux inverses de tailles modestes $n$ et $m$. La cellule ci-dessous compare l'espace mémoire et le nombre d'opérations pour notre couche $4096 \times 4096$.

<!--en:65faa8c8-->
La factorisation réduit le stockage de $2.8 \times 10^{14}$ éléments à $3.4 \times 10^7$, et abaisse le coût d'inversion de $4.7 \times 10^{21}$ opérations à environ $1.4 \times 10^{11}$.

<!--en:fa8c223c-->
### K-FAC, Shampoo et Muon

<!--en:39747b8b-->
L'identité de Kronecker laisse deux choix ouverts : quelles matrices factoriser, et quel exposant leur appliquer. Les optimiseurs structurés modernes partagent la forme de préconditionnement bilatéral $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-a}$ appliquée à la matrice de gradient $\mathbf{G}$ d'une couche (notée en gras pour la distinguer de la borne scalaire $G$ de l'analyse du regret). Ensemble, ils forment une progression naturelle depuis la mise à l'échelle diagonale d'Adam jusqu'à la normalisation à l'échelle matricielle.

<!--en:0d6c4c71-->
K-FAC construit ses facteurs à partir des moments d'ordre deux des entrées et des gradients de sortie de la couche avec l'exposant $a = 1$. Il approche le préconditionnement par la matrice d'information de Fisher, c'est-à-dire le **gradient naturel** :cite:`Amari.1998`, qui correspond à l'interprétation métrique d'AdaGrad prenant la matrice de Fisher pour métrique. Pour l'entropie croisée avec softmax et la perte quadratique, la matrice de Fisher (avec des étiquettes échantillonnées selon le modèle) coïncide avec la matrice de Gauss–Newton, une approximation semi-définie positive de la hessienne qui omet le terme faisant intervenir les dérivées secondes du réseau. Pour ces fonctions de perte, K-FAC approche donc la courbure véritable.

<!--en:0cf51a1e-->
**Shampoo** :cite:`Gupta.Koren.Singer.2018` construit au contraire ses facteurs gauche et droit directement à partir des matrices de gradient accumulées dans l'esprit d'AdaGrad, en posant $\mathbf{P}_{\mathrm{l}} = \sum_t \mathbf{G}_t\mathbf{G}_t^\top$ et $\mathbf{P}_{\mathrm{r}} = \sum_t \mathbf{G}_t^\top\mathbf{G}_t$ avec $a = \tfrac14$. **Muon** :cite:`Jordan.Jin.Boza.ea.2024` peut être vu comme un Shampoo sans mémoire : à partir de la seule matrice courante $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ (supposée carrée et inversible),

<!--en:5f530062-->
qui est le facteur polaire de $\mathbf{G}$. Il conserve les vecteurs singuliers de $\mathbf{G}$ tout en ramenant chaque valeur singulière à un. Là où Adam égalise les coordonnées de la mise à jour, Muon égalise ses directions singulières ; et contrairement à la normalisation par coordonnée, cette transformation commute avec les rotations orthogonales des lignes et des colonnes (exercice :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d). Muon en tant qu'optimiseur pratique, qui applique cette orthogonalisation à la matrice de momentum, est présenté dans le texte principal (:numref:`sec_muon`), tandis que l'itération de Newton–Schulz permettant de calculer le facteur polaire à l'aide des seules multiplications matricielles est analysée dans la :numref:`subsec_mdl-orthogonalized-updates`.

<!--en:3bb1f9b7-->
Aucune de ces trois méthodes ne reproduit intégralement la méthode de Newton. Muon ne stocke aucune matrice de second moment et ne requiert qu'une poignée de produits matriciels par pas, tandis que K-FAC et Shampoo inversent leurs deux facteurs ou en extraient des racines matricielles, en amortissant généralement ce coût sur plusieurs pas. De plus, chaque résultat positif établi dans cette section suppose que la courbure s'aligne soit avec les axes de coordonnées, soit avec la structure de Kronecker des couches individuelles. Comme la courbure réelle d'un réseau de neurones profond n'est ni diagonale ni fixe, expliquer pourquoi ces méthodes adaptatives fonctionnent aussi bien en pratique demeure une question ouverte très active.

<!--en:30ac03ff-->
## Résumé

<!--en:ab35c525-->
Diviser la mise à jour de chaque coordonnée par la moyenne quadratique de ses gradients passés, fil conducteur reliant AdaGrad, RMSProp et Adam, élimine le nombre de conditionnement dès que la courbure s'aligne avec les axes de coordonnées. Pour $\epsilon = 0$, les itérés d'Adam sont strictement invariants par changement d'échelle coordonnée par coordonnée, ce qui permet à la seule mise à l'échelle de battre d'un ordre de grandeur une méthode de la boule lourde réglée à l'optimum sur une vallée alignée. Faites toutefois pivoter la vallée de $45^\circ$, et cet avantage s'évanouit : la mise à l'échelle seule ne converge jamais, et Adam avec momentum demande environ deux fois plus de pas que la boule lourde.

<!--en:ca71d1bd-->
L'oubli des gradients passés introduit d'autres subtilités. Sur une suite périodique de pertes convexes, la mémoire courte du second moment d'Adam peut le conduire vers le pire point du domaine, un défaut corrigé par le maximum cumulé d'AMSGrad. En présence de décroissance des poids, faire passer une pénalité $\ell_2$ à travers Adam divise la contraction de chaque coordonnée par l'amplitude de son gradient tout en préservant le point fixe MAP ; AdamW découple cette décroissance afin que chaque coordonnée se contracte uniformément à chaque pas, transformant $\lambda$ en le rayon $1/\lambda$ d'un pavé $\ell_\infty$ aux points fixes à gradients exacts.

<!--en:9896e968-->
Enfin, les premières mises à jour d'Adam sur des coordonnées de bruit pur sont environ quatre fois plus grandes que leur taille en régime stationnaire à cause de la moyenne de momentum plutôt que du préconditionneur, et omettre la correction de biais les amplifie bien davantage pendant des centaines de pas ; les échauffements plus longs utilisés en pratique répondent quant à eux à la courbure initiale. Au-delà de la mise à l'échelle diagonale, les préconditionneurs factorisés de Kronecker tels que K-FAC, Shampoo et Muon captent la structure croisée entre coordonnées au sein des matrices de poids à l'aide de deux facteurs compacts, Muon égalisant les directions singulières de la mise à jour d'une couche.

<!--en:2294243a-->
## Exercices

<!--en:915d4364-->
1. **AdaGrad du point de vue métrique.** L'exercice :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b de la :numref:`sec_mdl-gradient-based-optimization` a montré que la direction de plus forte descente pour la norme $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P} \mathbf{d}}$ est proportionnelle à $-\mathbf{P}^{-1}\nabla f$.
    1. Posez $\mathbf{P}_t = \mathrm{diag}\bigl(\sqrt{\mathbf{s}_t}\bigr) + \epsilon \mathbf{I}$ avec $\mathbf{s}_t = \sum_{\tau \le t} \mathbf{g}_\tau^2$ et retrouvez l':eqref:`eq_mdl-opt-adagrad`.
    1. Remplacez l'objectif $f$ par $cf$ pour une constante $c > 0$ et posez $\epsilon = 0$. Comment change la mise à jour d'AdaGrad ? Comment changerait-elle si $\mathbf{P}_t$ était construite à partir de $\mathbf{s}_t$ au lieu de $\sqrt{\mathbf{s}_t}$ ? Comparez ces deux cas avec la descente de gradient et avec la méthode de Newton.
    1. Supposez que les gradients d'une coordonnée soient i.i.d. avec $\mathbb{E}[g_{t,i}^2] = \sigma^2$. À quelle vitesse le pas effectif de cette coordonnée décroît-il en fonction de $t$ sous chacun des deux choix, et comment dépend-il de $\sigma$ ?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`

<!--en:ddefe05e-->
1. **Gradients concentrés et borne d'AdaGrad.** À des facteurs constants près, la descente de gradient projetée en ligne dotée d'un pas global bien réglé présente un regret en $D_2 G \sqrt{T}$ sur un ensemble convexe de diamètre euclidien $D_2$ lorsque $\|\mathbf{g}_t\| \le G$ (exercice :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`). AdaGrad diagonal a pour regret $D_\infty \sum_{i=1}^{d} \sqrt{\sum_{t=1}^{T} g_{t,i}^2}$, où $D_\infty$ est le diamètre de l'ensemble en norme $\ell_\infty$ :cite:`Duchi.Hazan.Singer.2011`. Prenez le pavé $[-1, 1]^d$ et des gradients à un seul élément non nul : à chaque pas, une coordonnée $i$, tirée indépendamment avec probabilité $p_i$, reçoit le gradient $+1$ ou $-1$, et toutes les autres coordonnées reçoivent $0$.
    1. Calculez les deux bornes. Pour AdaGrad, majorez l'espérance de chaque racine carrée à l'aide de l'inégalité de Jensen, et montrez que le rapport entre la borne d'AdaGrad et celle de la descente de gradient vaut au plus $\sum_i \sqrt{p_i}/\sqrt{d}$.
    1. Évaluez ce rapport pour des $p_i$ uniformes et pour des fréquences de Zipf $p_i \propto i^{-\alpha}$ avec $d = 10^4$ et $\alpha \in \{1, 2, 3\}$.
    1. Dans les textes naturels, la fréquence des mots suit la loi de Zipf avec $\alpha \approx 1$, pour laquelle votre rapport vaut environ $0.63$. Quelle part du facteur $\sqrt{d}$ de la :numref:`subsec_mdl-per-coordinate` un modèle en sac de mots obtient-il ? Quelle répartition de la masse des gradients permettrait d'obtenir la totalité de ce facteur ?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`

<!--en:d7f40a1b-->
1. **L'exemple de Reddi à la main.** Prenez $C = 4$, $\beta_1 = 0$, la valeur $\beta_2 = 1/(1 + C^2) = 1/17$ de la proposition, et aucune correction de biais, comme dans `online`.
    1. Supposez un pas fixe $\eta$, un itéré situé à l'intérieur de $[-1, 1]$ et $v_t$ stabilisé sur son cycle périodique. Notez $v_a$ la valeur de $v$ après le pas de gradient $+C$, résolvez sous forme explicite la récurrence à trois pas vérifiée par $v_a$, et établissez les valeurs périodiques $15.12$, $1.83$ et $1.05$ ainsi que les trois déplacements indiqués dans le texte. Calculez les trois pas $\eta g_t/C$ de la SGD. Quels pas Adam amplifie-t-il par rapport à la SGD, et pourquoi ?
    1. AMSGrad remplace $v_t$ par $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$. Montrez que son pas effectif $\eta_t/\sqrt{\tilde{v}_t}$ est décroissant en $t$ dès que $\eta_t$ l'est. Calculez ses trois déplacements en régime périodique et montrez que le déplacement net vaut $-0.51\,\eta$.
    1. La proposition exige $\eta < \sqrt{1 - \beta_2}$ pour les pas $\eta_t = \eta/\sqrt{t}$. Montrez où intervient cette hypothèse : en démarrant une période en $x = 1$, utilisez $v \ge (1-\beta_2)C^2$ après le gradient $+C$ pour prouver que le premier pas de la période atterrit dans $(0, 1)$, de sorte que la projection n'agit pas sur lui.
   :exlabel:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand`

<!--en:2e9f42d0-->
1. **Regret de la descente de gradient en ligne.** ● La descente de gradient projetée en ligne joue $\mathbf{x}_{t+1} = \Pi_{\mathcal{C}}(\mathbf{x}_t - \eta_t \mathbf{g}_t)$ avec $\mathbf{g}_t = \nabla f_t(\mathbf{x}_t)$, où $\Pi_{\mathcal{C}}$ désigne la projection euclidienne sur un convexe fermé $\mathcal{C}$ de diamètre $D$, $\|\mathbf{g}_t\| \le G$, et les pas $\eta_t$ sont décroissants :cite:`Zinkevich.2003`.
    1. Démontrez que le regret vérifie

       $$\sum_{t=1}^{T} f_t(\mathbf{x}_t) - \min_{\mathbf{x} \in \mathcal{C}} \sum_{t=1}^{T} f_t(\mathbf{x}) \;\le\; \frac{D^2}{2\eta_T} + \frac{G^2}{2} \sum_{t=1}^{T} \eta_t.$$

       Partez de $f_t(\mathbf{x}_t) - f_t(\mathbf{x}) \le \mathbf{g}_t^\top(\mathbf{x}_t - \mathbf{x})$ et utilisez le fait que la projection n'augmente pas les distances aux points de $\mathcal{C}$.
    1. Montrez que $\eta_t = D/(G\sqrt{t})$ donne un regret d'au plus $\tfrac32 DG\sqrt{T}$, et que pour $\eta_t = c/t$ la borne croît linéairement en $T$ pour tout $c > 0$.
    1. Combinez ces deux bornes avec les vitesses de décroissance obtenues à l'exercice :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`c pour expliquer pourquoi AdaGrad divise par $\sqrt{\mathbf{s}_t}$ plutôt que par $\mathbf{s}_t$.
   :exlabel:`ex_mdl-adaptive-stochastic-methods-regret-ogd`

<!--en:235dcc95-->
1. [code] **Sensibilité aux rotations.** ● Utilisez `rotated`, `run` et les fabriques de mises à jour de la cellule `#adaptive-stochastic-methods-adam-vs-gd`.
    1. Montrez que les itérés de la descente de gradient et de la boule lourde sur $\mathbf{A}_\theta$ à partir de $\mathbf{R}_\theta(1, 1)^\top$ sont égaux à $\mathbf{R}_\theta$ fois leurs itérés sur la vallée alignée, de sorte que leur nombre de pas ne dépend pas de $\theta$.
    1. Pour $\beta_1 = 0$ en $\theta = \pi/4$, affichez $f$ après $40{,}000$ pas pour chaque $\eta$ de la grille du tableau et comparez le résultat à la valeur $250\,\eta^2$ du texte. Quelle composante d'Adam fournit ce qui subsiste de son avantage sur la descente de gradient ?
    1. Affichez les pas effectifs par coordonnée d'Adam en $\theta = \pi/16$. Pourquoi même cette faible rotation détruit-elle l'essentiel du rapport de pas qu'Adam établit sur la vallée alignée ?
    1. L'exercice :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` de la :numref:`sec_mdl-gradient-based-optimization` identifie $-\mathrm{sign}(\mathbf{g})$ comme la direction de plus forte pente pour la norme $\ell_\infty$ et $-\mathbf{U}\mathbf{V}^\top$ comme celle associée à la norme spectrale, où $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. Montrez qu'Adam avec $\beta_1 = \beta_2 = 0$ et $\epsilon = 0$ effectue un pas suivant $-\mathrm{sign}(\mathbf{g}_t)$. Soient ensuite $\mathbf{Q}_1$ et $\mathbf{Q}_2$ orthogonales ; montrez que l'application $\mathbf{G} \mapsto \mathbf{U}\mathbf{V}^\top$ commute avec $\mathbf{G} \mapsto \mathbf{Q}_1 \mathbf{G} \mathbf{Q}_2$, et donnez un exemple $2 \times 2$ où l'application signe ne commute pas. Qu'est-ce que cela suggère quant à la sensibilité aux rotations de Muon par rapport à Adam ?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`

<!--en:990611fd-->
1. [extended] **Contrainte $\ell_\infty$ implicite d'AdamW.** ●● La proposition de la :numref:`subsec_mdl-decoupled-weight-decay` a établi que les points fixes d'AdamW appartiennent au pavé $|w_i| < 1/\lambda$ et, lorsque $\epsilon \to 0$, à sa frontière partout où le gradient ne s'annule pas. :citet:`Xie.Li.2024` démontrent que si AdamW sur lot complet, avec $\beta_1 \le \beta_2$ et un programme de pas décroissant de somme divergente, converge, alors sa limite est un point KKT de $\min_{\mathbf{w}} \ell(\mathbf{w})$ sous la contrainte $\|\mathbf{w}\|_\infty \le 1/\lambda$.
    1. Un point réalisable $\mathbf{w}$ est un point KKT de ce problème (la :numref:`sec_mdl-constrained-optimization-duality` établit ces conditions dans le cas général) lorsque chaque coordonnée vérifie $\partial_i \ell(\mathbf{w}) = 0$ si $|w_i| < 1/\lambda$ et $w_i\, \partial_i \ell(\mathbf{w}) \le 0$ si $|w_i| = 1/\lambda$. Montrez qu'en un tel point aucune direction réalisable ne fait décroître $\ell$ au premier ordre.
    1. Posez $\epsilon = 0$, cadre du théorème, dans la condition d'AdamW de l':eqref:`eq_mdl-opt-adamw-fixed-point`. Montrez qu'une coordonnée telle que $\partial_i \ell \ne 0$ vérifie les conditions KKT. Pourquoi cette condition ne suffit-elle pas à elle seule à prouver $|w_i| \le 1/\lambda$ pour une coordonnée dont le gradient s'annule ?
    1. Générez des données de régression logistique linéairement séparables avec $n = 100$, $d = 5$, des caractéristiques suivant une loi normale centrée réduite et des étiquettes $y_i = \mathrm{sign}(\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}})$, de sorte que la perte non régularisée n'admette aucun minimiseur fini. Exécutez AdamW sur lot complet avec $\epsilon = 10^{-16}$ pendant $5 \times 10^4$ pas, avec $\eta$ décroissant de $10^{-2}$ à $0$ suivant un programme en cosinus, pour $\lambda \in \{0.05, 0.1, 0.2\}$. Comparez le résultat à la solution du problème sous contrainte de pavé calculée par descente de gradient projetée, qui écrête ici chaque coordonnée sur $[-1/\lambda, 1/\lambda]$ après chaque pas de gradient, ainsi qu'à Adam appliqué à $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$.
    1. Répétez les exécutions d'AdamW avec des gradients sur mini-lots de taille $10$ et $50$. Où aboutit l'itéré par rapport au pavé, et pourquoi ?
    1. Que contrôle $\lambda$ dans AdamW d'après ces résultats, et en quoi cela diffère-t-il de l'interprétation de $\lambda$ par une loi a priori gaussienne dans la :numref:`sec_mdl-maximum_likelihood` ?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adamw-linf`

<!--en:a60e1f77-->
1. **L'identité de Kronecker et son coût.** Utilisez l'empilement par colonnes pour $\mathrm{vec}$.
    1. Démontrez que $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$ en explicitant la colonne $j$ du produit, puis démontrez que $(\mathbf{B} \otimes \mathbf{D})(\mathbf{B}' \otimes \mathbf{D}') = (\mathbf{B}\mathbf{B}') \otimes (\mathbf{D}\mathbf{D}')$.
    1. Déduisez-en l':eqref:`eq_mdl-opt-kronecker` pour des facteurs symétriques inversibles. Quelle formule la remplace lorsque les facteurs ne sont pas symétriques, et laquelle lorsqu'on empile par lignes ?
    1. Pour une couche de taille $m \times n$, comptez le nombre d'opérations nécessaires pour inverser la matrice pleine $mn \times mn$ et l'appliquer, par rapport à l'inversion des deux facteurs et leur application au moyen de l':eqref:`eq_mdl-opt-kronecker` ($O(m^3 + n^3 + mn(m + n))$). Évaluez ces deux décomptes pour $m = n = 4096$ et pour $m = 4096$, $n = 16384$.
    1. Pour un unique gradient $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, posez $\mathbf{P}_{\mathrm{l}} = \mathbf{G}\mathbf{G}^\top$ et $\mathbf{P}_{\mathrm{r}} = \mathbf{G}^\top\mathbf{G}$. Montrez que le pas de Shampoo $\mathbf{P}_{\mathrm{l}}^{-1/4}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-1/4}$ est égal à $\mathbf{U}\mathbf{V}^\top$. Quel sens faut-il donner à la racine quatrième inverse lorsque $\mathbf{G}$ n'est pas carrée, et quels vecteurs singuliers le résultat conserve-t-il ?

<!--en:f53f2a34-->
[Discussions](https://d2l.discourse.group/t/36829)

<!--en:b694fbe2-->
Méthodes adaptatives<br>**AdaGrad · RMSProp · Adam et correction de biais · invariance d'échelle · sensibilité aux rotations · AdamW · échauffement · K-FAC et Muon**

<!--en:9654e43b-->
::: {.slide title="Pourquoi un taux d'apprentissage global unique freine les réseaux"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:25d8c212-->
Les réseaux de neurones modernes comptent de $10^7$ à $10^{11}$ paramètres dont les courbures diffèrent de plusieurs ordres de grandeur selon les couches et les coordonnées. Sur $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ de $(1, 1)$ jusqu'à $f(\mathbf{x}) < 10^{-8}$ :

<!--en:250c7aad-->
- **Descente de gradient à pas unique optimal ($\eta = 2/1001$) :** $6{,}160$ pas.

<!--en:c790cd3d-->
- **Momentum de boule lourde réglé :** $296$ pas.

<!--en:2382bcd5-->
- **Mise à l'échelle quadratique moyenne par coordonnée (alignée) :** **$22$ pas**, et faire passer $\kappa$ de $10^3$ à $10^5$ n'ajoute que $6$ pas.

<!--en:dfb2be84-->
- **Après rotation de $45^\circ$ :** la mise à l'échelle seule n'atteint **jamais** $10^{-8}$.

<!--en:1b295193-->
::: {.slide title="Préconditionnement diagonal idéal face aux substituts fondés sur le gradient"}

<!--en:a292733c-->
[Mise à l'échelle par coordonnée]{.kicker}

<!--en:c764f46d-->
Sur une cuvette diagonale $f(\mathbf{x}) = \tfrac12\sum_i h_i x_i^2$, chaque coordonnée se met à jour selon $x_{t+1,i} = (1 - \eta_i h_i)x_{t,i}$ :

<!--en:65f5dfc6-->
- **Idéal de Newton diagonal :** choisir $\eta_i = 1/h_i$ atteint zéro en 1 pas et élimine $\kappa = h_{\max}/h_{\min}$.

<!--en:19092a99-->
- **Courbures inconnues et bruitées :** en apprentissage profond, $h_i$ est inconnue et masquée par le bruit de mini-lot.

<!--en:090e1d6e-->
- **Substitut par moyenne quadratique du gradient :** comme $|g_i| = h_i|x_i|$, diviser chaque pas par une moyenne quadratique mobile des gradients passés $\sqrt{v_{t,i}}$ attribue automatiquement des pas plus petits aux axes les plus raides.

<!--en:b1927b21-->
::: {.slide title="AdaGrad : normalisation cumulée par coordonnée"}

<!--en:260a9800-->
[AdaGrad]{.kicker}

<!--en:25a4f19e-->
**AdaGrad** accumule la somme des carrés des gradients $\mathbf{s}_t$ élément par élément et divise chaque pas par $\sqrt{s_{t,i}}$ :

<!--en:a57928d1-->
- **Caractéristiques rares face aux fréquentes :** après $10^4$ pas, une caractéristique fréquente ($g_{t,1} = \pm 1$) reçoit le pas $\eta/100$, tandis qu'un plongement de jeton rare activé une seule fois reçoit un pas complet $\eta$.

<!--en:46b4d4ab-->
- **Métrique diagonale :** descente de plus forte pente pour $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$.

<!--en:fa9992cb-->
::: {.slide title="Regret convexe en ligne et décroissance intégrée d'AdaGrad"}

<!--en:260a9800-2-->
[AdaGrad]{.kicker}

<!--en:20310b10-->
AdaGrad a été conçu pour l'**optimisation convexe en ligne**, afin de minimiser le regret cumulé $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$ :

<!--en:b5ac5605-->
- **Borne de regret adaptée aux coordonnées :** sur un pavé de diamètre $\ell_\infty$ égal à $D_\infty$ ($D_2 = \sqrt{d}\,D_\infty$), la descente de gradient en ligne atteint un regret en $O(D_2 G\sqrt{T})$, tandis qu'AdaGrad atteint :
  $$\text{Regret}_T(\text{AdaGrad}) = O\!\left(D_\infty \sum_{i=1}^d \sqrt{\sum_{t=1}^T g_{t,i}^2}\right)$$
  Lorsque la masse des gradients se concentre sur un petit sous-ensemble de coordonnées (p. ex. fréquences de mots suivant la loi de Zipf), la borne d'AdaGrad est jusqu'à $\sqrt{d}$ fois plus petite.

<!--en:97e879f1-->
- **Pourquoi AdaGrad stagne sur les réseaux profonds :** sous un bruit de mini-lot persistant de variance $\sigma^2$, la somme cumulée croît linéairement ($s_{t,i} \approx \sigma^2 t$), forçant le pas effectif $\eta/(\sigma\sqrt{t})$ à décroître inexorablement vers zéro même lorsque l'optimiseur est encore loin d'un minimum.

<!--en:92b46ebf-->
::: {.slide title="RMSProp : moyenne mobile exponentielle des carrés"}

<!--en:574f0b23-->
[RMSProp]{.kicker}

<!--en:347d2c90-->
**RMSProp** remplace la somme cumulée depuis l'origine d'AdaGrad par une moyenne mobile exponentielle (EMA) des carrés des gradients :

<!--en:226fb179-->
- **Fenêtre de mémoire finie :** le poids des anciens gradients au carré est divisé par deux tous les $k_{1/2} = \frac{\log 2}{1 - \beta_2}$ pas ($\approx 7$ pas pour $\beta_2 = 0.9$, $\approx 693$ pas pour $\beta_2 = 0.999$).

<!--en:e128daba-->
- **Pas ne s'annulant pas :** les pas effectifs restent minorés loin de zéro sous un bruit stationnaire et suivent l'évolution de la courbure.

<!--en:b7ef2396-->
::: {.slide title="Adam : combiner le momentum et la normalisation quadratique moyenne"}

<!--en:4fdf6ec1-->
[Adam]{.kicker}

<!--en:fc28ac09-->
**Adam** associe l'EMA du second moment $\mathbf{v}_t$ de RMSProp à une EMA de momentum du premier moment $\mathbf{m}_t$, en corrigeant toutes deux de leur initialisation à zéro :

<!--en:e75da66f-->
- **Valeurs par défaut usuelles :** $\beta_1 = 0.9$ (demi-vie $\approx 7$ pas), $\beta_2 = 0.999$ (demi-vie $\approx 693$ pas), $\epsilon = 10^{-8}$.

<!--en:31d19444-->
- **Double action :** $\hat{\mathbf{m}}_t$ lisse les oscillations de haute fréquence avant la remise à l'échelle par $\sqrt{\hat{\mathbf{v}}_t}$.

<!--en:e318e5f1-->
::: {.slide title="Pourquoi l'initialisation à zéro exige une correction de biais"}

<!--en:4fdf6ec1-2-->
[Adam]{.kicker}

<!--en:d0e9eca6-->
Si l'échelle des carrés de gradients est stationnaire ($\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$), la somme de la série géométrique donne :

<!--en:b13cf763-->
- Pour $\beta_2 = 0.999$, $\mathbf{v}_{10}$ ne contient que $1\%$ de $\overline{\mathbf{g}^2}$, et $\mathbf{v}_{1000}$ n'en contient que $63\%$.

<!--en:8fdff086-->
- **Amplification du pas sans correction :** omettre les deux corrections multiplie la mise à jour par $\frac{1 - \beta_1^t}{\sqrt{1 - \beta_2^t}}$, qui part de $3.16\times$ ($t=1$) et culmine à **$6.6\times$** ($t=12$) parce que $\mathbf{m}_t$ se remplit $100\times$ plus vite que $\mathbf{v}_t$.

<!--en:4cada730-->
::: {.slide title="Invariance exacte d'Adam par changement d'échelle des coordonnées"}

<!--en:3142969a-->
[Invariance d'échelle]{.kicker}

<!--en:02aab5fa-->
Lorsque $\epsilon = 0$ et $\nabla\tilde{f}(\mathbf{x}) = \mathrm{diag}(c_1, \ldots, c_d)\nabla f(\mathbf{x})$ ($c_i > 0$), la linéarité des EMA donne $\tilde{m}_{t,i} = c_i m_{t,i}$ et $\tilde{v}_{t,i} = c_i^2 v_{t,i}$ :

<!--en:1a77bd6b-->
- **Trajectoires identiques :** sur $\tfrac12(x_1^2 + 1000\,x_2^2)$ à partir de $(1, 1)$, Adam suit exactement le même chemin $x_{t,1} = x_{t,2}$ que sur la sphère isotrope $\tfrac12(x_1^2 + x_2^2)$.

<!--en:54c5cecd-->
::: {.slide title="Conséquences et limites de l'invariance d'échelle"}

<!--en:3142969a-2-->
[Invariance d'échelle]{.kicker}

<!--en:7a7a8004-->
Appliquer le théorème d'invariance d'échelle à $f(\mathbf{x}) = \tfrac12\sum_{i=1}^d h_i x_i^2$ explique à la fois la force d'Adam sur les vallées alignées et ses limites structurelles :

<!--en:cb22dd60-->
- **Toute vallée alignée devient une cuvette sphérique :** comme $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ est le gradient de la sphère isotrope $\tfrac12\|\mathbf{x}\|^2$ remis à l'échelle par $c_i = h_i$, Adam sur $\tfrac12(x_1^2 + 1000\,x_2^2)$ depuis $(1, 1)$ suit *exactement la même trajectoire* $x_{t,1} = x_{t,2}$ que sur $\tfrac12(x_1^2 + x_2^2)$.

<!--en:c0ace18b-->
- **La distance remplace la courbure :** comme les premiers pas déplacent chaque coordonnée d'environ $\pm\eta$ indépendamment de $h_i$, le nombre d'itérations croît avec la distance initiale $\|\mathbf{x}_0\|_\infty / \eta$ plutôt qu'avec $\kappa = h_{\max}/h_{\min}$.

<!--en:a5b0c075-->
- **Trois frontières de l'invariance :**
  1. $\epsilon > 0$ brise l'invariance dès que $|g_{t,i}| \lesssim \epsilon$.
  2. Adam n'est *pas* une descente par le signe en général : il ne se réduit à $-\eta\,\mathrm{sign}(\mathbf{g}_t)$ qu'en $t=1$, lorsque $\beta_1 = \beta_2 = 0$, ou lorsque $|g_{t,i}|$ est constant sur la mémoire de $\hat{v}_t$.
  3. L'invariance ne vaut que pour des changements d'échelle *diagonaux* des coordonnées et échoue sous les rotations orthogonales.

<!--en:d49581f7-->
::: {.slide title="Banc d'essai équitable : vallée alignée contre vallée pivotée de 45°"}

<!--en:61096002-->
[Sensibilité aux rotations]{.kicker}

<!--en:069f4ab7-->
Comparaison entre la descente de gradient et la boule lourde réglées de façon optimale (informées des valeurs propres exactes $\mu = 1, L = 1000$) et un balayage sur 7 taux d'apprentissage pour Adam ($\beta_1 = 0$ sans momentum contre $\beta_1 = 0.9$), sur la vallée alignée et sur la vallée pivotée de $\theta = 45^\circ$ :

<!--en:3e8670ce-->
::: {.slide title="Analyse du banc d'essai : robustesse contre rotation"}

<!--en:61096002-2-->
[Sensibilité aux rotations]{.kicker}

<!--en:d4c5362d-->
- **Vallée alignée ($\theta = 0^\circ$) :** Adam réduit à la mise à l'échelle ($\beta_1 = 0$) termine en **$22$ pas**, et Adam par défaut ($\beta_1 = 0.9$) termine en $165$ à $205$ pas sur une plage de $\eta$ couvrant un facteur $100\times$.

<!--en:e5f02348-->
- **Vallée pivotée ($\theta = 45^\circ$) :** la descente de gradient ($6{,}160$ pas) et la boule lourde ($296$ pas) sont invariantes par rotation, tandis qu'Adam sans momentum s'enferme dans un cycle de période 2 et qu'Adam par défaut ralentit à $559$–$12{,}862$ pas.

<!--en:2264e929-->
- **Pourquoi $45^\circ$ brise la mise à l'échelle diagonale :** le mode raide $(-1, 1)/\sqrt{2}$ se projette également sur les deux axes, ce qui rend $\hat{v}_{t,1} \approx \hat{v}_{t,2}$ et réduit le préconditionneur diagonal à un scalaire.

<!--en:0440115c-->
::: {.slide title="Pas effectifs selon le rapport de courbure"}

<!--en:61096002-3-->
[Sensibilité aux rotations]{.kicker}

<!--en:0107200e-->
Sur la vallée alignée ($\beta_1 = 0, \eta = 0.1, \epsilon = 0$), Adam découvre le rapport de courbure $1000{:}1$ dès le pas 1 à partir des seules amplitudes de gradient :

<!--en:eac28b69-->
- Augmenter $\kappa$ d'un facteur $10^5\times$ ($1$ $\to$ $10^3$ $\to$ $10^5$) n'ajoute que $14$ pas ($40$ $\to$ $48$ $\to$ $54$), alors qu'éloigner $\mathbf{x}_0$ d'un facteur $100\times$ ($1$ $\to$ $100$) multiplie le nombre de pas par $\approx 86\times$ ($48$ $\to$ $4{,}145$).

<!--en:31d4da85-->
::: {.slide title="Contre-exemple convexe de Reddi : quand Adam diverge"}

<!--en:b72f7060-->
[Limites de convergence]{.kicker}

<!--en:5e7d86f7-->
Sur $x \in [-1, 1]$, on considère les pertes convexes 3-périodiques $(+4x, -x, -x)$, dont la somme des pentes vaut $+2$ sur chaque période, avec pour unique optimum $x^\star = -1$ :

<!--en:a75ecaf2-->
- **Mémoire courte de l'EMA ($\beta_2 = 1/17, \beta_1 = 0$) :** le long de $(+4, -1, -1)$, $\sqrt{v_t}$ se stabilise sur $(3.89, 1.35, 1.02)$, produisant les pas normalisés $-1.03\eta, +0.74\eta, +0.98\eta$ (dérive nette **$+0.69\eta > 0$** vers le pire point $x = +1$).

<!--en:57a5cb31-->
- **Correctif AMSGrad :** le maximum cumulé $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$ fige $\sqrt{\tilde{v}_t} = 3.89$, rétablissant une dérive nette de $-0.51\eta$ vers $x^\star = -1$.

<!--en:43db8fef-->
::: {.slide title="AMSGrad rétablit la convergence grâce au maximum cumulé"}

<!--en:b72f7060-2-->
[Limites de convergence]{.kicker}

<!--en:de40e535-->
**AMSGrad** corrige le contre-exemple de Reddi en remplaçant $\mathbf{v}_t$ au dénominateur par son maximum cumulé $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$, ce qui garantit des pas effectifs décroissants $\eta_t / \sqrt{\tilde{\mathbf{v}}_t}$ :

<!--en:0fa73d66-->
- Avec $\tilde{v}_t$ figé à $15.12$, les trois pas deviennent $-1.03\eta, +0.26\eta, +0.26\eta$ (dérive nette de $-0.51\eta$ vers $x^\star = -1$), rejoignant la SGD tandis qu'Adam standard se verrouille sur $x = +1$.

<!--en:1cb52370-->
::: {.slide title="Décroissance des poids dans les méthodes adaptatives : forme couplée contre AdamW"}

<!--en:1fdef517-->
[Décroissance découplée des poids]{.kicker}

<!--en:de06a05d-->
Dans la SGD ordinaire, ajouter une pénalité $\ell_2$ égale à $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ à la perte ($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{w}_t$) revient exactement à multiplier les poids par $(1 - \eta\lambda)$ à chaque pas. Dans Adam, faire passer $\lambda\mathbf{w}_t$ à travers le préconditionneur $\sqrt{\hat{\mathbf{v}}_t}$ couple la décroissance à l'échelle des gradients :

<!--en:8073ff85-->
- **Le défaut de la décroissance $\ell_2$ couplée :** les coordonnées aux grands gradients historiques ($\sqrt{\hat{v}_{t,i}} \gg 1$) ne subissent presque aucune décroissance des poids, tandis que les coordonnées calmes ($\sqrt{\hat{v}_{t,i}} \ll 1$) sont fortement contractées.

<!--en:c0526a26-->
- **La mise à jour AdamW (Loshchilov et Hutter, 2019) :**
  $$\mathbf{w}_{t+1} = (1 - \eta\lambda)\,\mathbf{w}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
  Seul le gradient de la perte sur les données entre dans $\mathbf{m}_t$ et $\mathbf{v}_t$, tandis que la contraction multiplicative $(1 - \eta\lambda)$ agit uniformément sur tous les paramètres.

<!--en:339f1e6f-->
::: {.slide title="Comment la décroissance couplée fausse la contraction en présence de bruit"}

<!--en:1fdef517-2-->
[Décroissance découplée des poids]{.kicker}

<!--en:096e57bb-->
Simuler deux groupes de $10^4$ poids initialisés en $w_0 = 1$ recevant un pur bruit de gradient gaussien centré d'échelles $\sigma_1 = 10$ et $\sigma_2 = 0.1$ pendant $T = 4{,}000$ pas ($\eta = 10^{-3}, \lambda = 0.1$) :

<!--en:c86a3eec-->
- Adam couplé fait décroître les poids calmes $100\times$ plus vite ($10^{-3}$ contre $10^{-5}$ par pas, terminant vers $0.03$ contre $0.96$), alors qu'AdamW contracte uniformément les deux groupes jusqu'à $(1 - \eta\lambda)^T \approx \exp(-0.4) \approx 0.670$.

<!--en:b5ab4f4f-->
::: {.slide title="Points fixes à gradients exacts : MAP contre pavé ℓ∞"}

<!--en:1fdef517-3-->
[Décroissance découplée des poids]{.kicker}

<!--en:fed116f0-->
Lorsque les gradients exacts se stabilisent ($\hat{\mathbf{m}}_t \to \mathbf{u}, \hat{\mathbf{v}}_t \to \mathbf{u}^2$), Adam couplé et AdamW convergent vers des points stationnaires distincts :

<!--en:2b28feef-->
- **Adam couplé :** s'annule si et seulement si $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ (MAP gaussien).

<!--en:01558ae1-->
- **AdamW découplé ($\epsilon \to 0$) :** impose les conditions KKT d'une contrainte implicite de pavé $\ell_\infty$ de la forme $\min_{\|\mathbf{w}\|_\infty \le 1/\lambda} \ell(\mathbf{w})$.

<!--en:050a06db-->
::: {.slide title="Anatomie des premiers pas et échauffement du taux d'apprentissage"}

<!--en:88464b8d-->
[Dynamique d'échauffement]{.kicker}

<!--en:fae3482b-->
Au pas $t = 1$, la correction de biais donne $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ et $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, de sorte que la toute première mise à jour d'Adam est un pas de signe complet sur chaque coordonnée :

<!--en:ba615cc3-->
- **Pourquoi les coordonnées de bruit pur sautent $4\times$ plus loin en $t = 1$ :** sur une coordonnée dont le gradient est un bruit indépendant centré $g_t \sim \mathcal{N}(0, \sigma^2)$, le pas en $t = 1$ a une amplitude quadratique moyenne de $1.00\,\eta$.

<!--en:b389e874-->
- **Variance stationnaire de l'EMA de momentum :** une fois que $\mathbf{m}_t = (1 - \beta_1)\sum_{\tau \le t}\beta_1^{t-\tau}g_\tau$ a moyenné $\sim \frac{1}{1-\beta_1} = 10$ échantillons indépendants, sa variance tombe à $\frac{1 - \beta_1}{1 + \beta_1}\sigma^2$, de sorte que l'amplitude quadratique moyenne stationnaire de la mise à jour n'est plus que de :
  $$\text{RMS}\!\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}}\right) \to \sqrt{\frac{1 - \beta_1}{1 + \beta_1}} = \sqrt{\frac{0.1}{1.9}} \approx 0.23$$

<!--en:0f7f8b3e-->
::: {.slide title="Décomposer l'instabilité initiale : momentum contre biais"}

<!--en:88464b8d-2-->
[Dynamique d'échauffement]{.kicker}

<!--en:aca4ddae-->
Suivre l'amplitude quadratique moyenne de la mise à jour (en unités de $\eta$) sur $20{,}000$ coordonnées de bruit indépendantes permet d'isoler le rôle de la fenêtre de momentum, de la correction de biais et de l'échauffement linéaire :

<!--en:e787d57a-->
::: {.slide title="Décomposer l'instabilité initiale : momentum contre biais (suite)"}

<!--en:88464b8d-3-->
[Dynamique d'échauffement]{.kicker}

<!--en:dbfd61e5-->
- Remplacer $\hat{\mathbf{v}}_t$ par la variance exacte $\sigma^2 = 1$ laisse la courbe $1.00 \to 0.23$ inchangée : l'amplification initiale du pas sur les coordonnées bruitées provient de la fenêtre de momentum de $10$ pas (maîtrisée par un échauffement de $20$ pas), tandis que les échauffements plus longs dans les réseaux profonds protègent contre une forte courbure initiale $\lambda_{\max}$ de la hessienne.

<!--en:e154f377-->
::: {.slide title="Au-delà de l'échelle diagonale : métriques factorisées de Kronecker"}

<!--en:03593d93-->
[Préconditionneurs structurés]{.kicker}

<!--en:603ac64b-->
Pour traiter les vallées pivotées où la courbure mélange les coordonnées sans payer un stockage en $O(d^2)$ pour un préconditionneur plein $d \times d$, les méthodes structurées exploitent la **forme matricielle** des couches des réseaux de neurones :

<!--en:78c115b8-->
- **Gradients de couche de rang un :** pour une couche linéaire $\mathbf{y} = \mathbf{W}\mathbf{a}$ avec $\mathbf{W} \in \mathbb{R}^{m \times n}$, une entrée $\mathbf{a} \in \mathbb{R}^n$ et un gradient de sortie $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$, le gradient des poids vaut $\mathbf{G} = \boldsymbol{\delta}\mathbf{a}^\top$, soit sous forme de vecteur empilé $\mathrm{vec}(\mathbf{G}) = \mathbf{a} \otimes \boldsymbol{\delta}$.

<!--en:27c59ab3-->
- **Factorisation de Kronecker :** approcher la courbure par produit dyadique de taille $(mn) \times (mn)$, $\mathbb{E}[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)]$, par $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$ (où $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top] \in \mathbb{R}^{n \times n}$ et $\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top] \in \mathbb{R}^{m \times m}$) permet d'inverser et d'appliquer le préconditionneur au moyen de deux petits produits matriciels :
  $$\big(\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}\big)^{-1}\mathrm{vec}(\mathbf{V}) = \mathrm{vec}\big(\mathbf{S}_{\mathrm{out}}^{-1}\,\mathbf{V}\,\mathbf{S}_{\mathrm{in}}^{-1}\big)$$

<!--en:d1ed3954-->
::: {.slide title="Gains en mémoire et en FLOP de la factorisation de Kronecker"}

<!--en:03593d93-2-->
[Préconditionneurs structurés]{.kicker}

<!--en:9822a076-->
Pour une seule matrice de poids $4096 \times 4096$ d'un transformeur ($d = mn \approx 1.68 \times 10^7$ paramètres), on compare une matrice de courbure pleine $(mn) \times (mn)$ à deux facteurs de Kronecker $4096 \times 4096$ :

<!--en:6514b2d5-->
- La factorisation de Kronecker réduit le stockage d'un facteur **$8.4 \times 10^6\times$** (de $2.8 \times 10^{14}$ éléments à $3.4 \times 10^7$) et le coût d'inversion d'un facteur **$3.4 \times 10^{10}\times$** (de $4.7 \times 10^{21}$ FLOP à $1.4 \times 10^{11}$ FLOP).

<!--en:9548be14-->
::: {.slide title="L'échelle du préconditionnement : K-FAC, Shampoo, Muon"}

<!--en:03593d93-3-->
[Préconditionneurs structurés]{.kicker}

<!--en:c4bc3293-->
Les optimiseurs matriciels modernes appliquent un préconditionnement bilatéral $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$ à une matrice de gradient ou de momentum $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ de taille $m \times n$ :

<!--en:79e6fe78-->
- **K-FAC ($a = 1$) et Shampoo ($a = 1/4$) :** approchent les facteurs de Fisher ou d'AdaGrad matriciel à l'aide des covariances de lignes et de colonnes.

<!--en:14ca6977-->
- **Muon (facteur polaire $\mathbf{U}\mathbf{V}^\top$) :** égalise toutes les valeurs singulières à $1$ grâce à des itérations rapides de Newton–Schulz et commute avec toute rotation orthogonale.

<!--en:c798e3a3-->
::: {.slide title="Vérification des acquis : invariance d'échelle, AdamW et Muon"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:d5f3fdb4-->
Questions de synthèse sur les optimiseurs adaptatifs et à préconditionnement matriciel :

<!--en:7e3f3b1c-->
1. Au pas $t = 1$, de combien Adam avec correction de biais ($\epsilon = 10^{-8}$) déplace-t-il une coordonnée de gradient $g_{1,i} = 10^{-6}$, et au bout de combien de pas $\beta_2 = 0.999$ divise-t-il par deux le poids d'un ancien gradient au carré ?

<!--en:3b6989ab-->
2. Sur la perte 1D $\ell(w) = \tfrac12(w - 3)^2$ à gradients exacts avec $\lambda = 1$, quel est le point fixe stationnaire d'Adam couplé (pénalité $\ell_2$) par rapport à AdamW découplé ($\epsilon \to 0$) ?

<!--en:6fce0983-->
3. Pourquoi une rotation de $45^\circ$ de la vallée $1000{:}1$ met-elle en échec la mise à l'échelle diagonale d'Adam tout en laissant équivariant le facteur polaire $\mathbf{U}\mathbf{V}^\top$ de Muon ?

<!--en:399b9ffa-->
**Réponses :** **(1)** En $t = 1$, $\hat{m}_{1,i}/\sqrt{\hat{v}_{1,i}} = \mathrm{sign}(g_{1,i})$, de sorte que l'amplitude du pas vaut $\eta \frac{10^{-6}}{10^{-6} + 10^{-8}} \approx \mathbf{0.99\,\eta}$. La demi-vie pour $\beta_2 = 0.999$ est $\frac{\log 2}{1 - 0.999} \approx \mathbf{693\text{ steps}}$. **(2) Adam couplé** résout $(w - 3) + \lambda w = 0 \implies w^\star = \frac{3}{1+1} = \mathbf{1.5}$. **AdamW** écrête le minimiseur sans contrainte $w = 3$ sur le pavé $\ell_\infty$ défini par $|w| \le 1/\lambda = 1$, s'arrêtant en $w^\star = \mathbf{1.0}$. **(3)** Une rotation de $45^\circ$ mélange les coordonnées de sorte que les deux axes perçoivent le mode raide ($\hat{v}_1 \approx \hat{v}_2$), réduisant le préconditionneur diagonal d'Adam à un multiple scalaire de l'identité. En revanche, sous des rotations orthogonales $\mathbf{Q}_1\mathbf{G}\mathbf{Q}_2^\top = (\mathbf{Q}_1\mathbf{U})\boldsymbol{\Sigma}(\mathbf{Q}_2\mathbf{V})^\top$, le facteur polaire devient $\mathbf{Q}_1(\mathbf{U}\mathbf{V}^\top)\mathbf{Q}_2^\top$ et pivote proprement avec la base.

<!--en:912429bf-->
::: {.slide title="Résumé : préconditionneurs adaptatifs et structurés"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:b5b0979a-->
| Optimiseur | Préconditionneur / forme de mise à jour | Propriété d'invariance | Surcoût mémoire | Atout principal et limite |

<!--en:96274ca8-->
| **AdaGrad** | $\mathbf{s}_t = \sum_{\tau \le t}\mathbf{g}_\tau^2$, pas $\propto \mathbf{s}_t^{-1/2}\mathbf{g}_t$ | Échelle diagonale des coordonnées | $1$ vecteur ($d$) | Regret convexe creux optimal ; la décroissance en $1/\sqrt{t}$ stagne sur les réseaux profonds |

<!--en:b5b66ecb-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | Échelle diagonale des coordonnées | $1$ vecteur ($d$) | Pas ne s'annulant pas ; bruité sans lissage par momentum |

<!--en:d7397442-->
| **Adam / AMSGrad** | $\hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ corrigé du biais | Échelle diagonale exacte ($\epsilon=0$) | $2$ vecteurs ($2d$) | Rapide et robuste sur vallées alignées avec les axes ; échoue sous rotation de $45^\circ$ |

<!--en:a17d0641-->
| **AdamW** | Découplé $(1-\eta\lambda)\mathbf{w}_t - \eta\hat{\mathbf{m}}_t/\sqrt{\hat{\mathbf{v}}_t}$ | Décroissance uniforme à toutes les échelles | $2$ vecteurs ($2d$) | Choix par défaut pour les transformeurs ; points fixes dans le pavé $\ell_\infty$ $\|\mathbf{w}\|_\infty \le 1/\lambda$ |

<!--en:1a64a295-->
| **K-FAC / Shampoo** | Bilatéral $\mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$ (couche $m \times n$) | Transformations des lignes et colonnes | $m^2 + n^2$ par couche | Capte les corrélations entre coordonnées ; racines et inverses matriciels périodiques |

<!--en:6fe15f13-->
| **Muon** | Facteur polaire orthogonal $\mathbf{U}\mathbf{V}^\top$ de $\mathbf{M}_t$ | Rotations orthogonales lignes/colonnes | $1$ matrice ($mn$) | Égalise les valeurs singulières par produits matriciels rapides de Newton–Schulz |
