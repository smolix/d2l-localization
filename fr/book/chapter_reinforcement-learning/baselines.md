<!--en:6ae91db4-->
# Lignes de base et réduction de variance

<!--en:33079fe0-->
Dans la section précédente, nous avons entraîné une politique en augmentant la log-probabilité de chaque action échantillonnée proportionnellement au retour de sa trajectoire,

<!--en:b28bd62a-->
En moyenne, cette estimation coïncide avec le gradient du retour espéré $J(\theta)$. Sur un tirage isolé, il n'en est rien : à raison de quatre épisodes par mise à jour, une estimation unique évaluée en une politique partiellement entraînée s'écartait typiquement de plus de trois fois la norme du gradient, et un lot sans aucun succès ne produisait aucune mise à jour. Les poids expliquent en grande partie ce comportement. Sur le lac calme, tout retour vaut soit zéro, soit $\gamma^{T-1}$, de sorte qu'une action est soit ignorée, soit récompensée. Un détour au cours d'un épisode réussi est renforcé, tandis que le pas fatal dans un trou lors d'un épisode raté n'est jamais pénalisé.

<!--en:a3678510-->
Williams a cerné cette difficulté dès l'article de 1992 qui introduisait REINFORCE et y a proposé un remède : retrancher du retour un niveau de référence, une *ligne de base* (baseline), avant la pondération :cite:`Williams.1992`. En statistique, on parle de variable de contrôle. Si l'on retranche une quantité dont on connaît l'espérance, l'estimateur conserve sa moyenne tandis que sa variance peut diminuer. À partir d'un seul fait, à savoir que le score de l'action tirée selon la politique elle-même est de moyenne nulle, cette section détermine quelles quantités peuvent être retranchées et quelle part de variance chacune élimine, mesurée par rapport aux gradients exacts. Les méthodes acteur-critique du chapitre suivant ainsi que les mises à jour par groupes employées lors du post-entraînement des modèles de langage reposent sur ce même estimateur muni d'autres lignes de base.

<!--en:b04bfb8d-->
Nous conservons le lac calme, $\gamma = 0.95$ et la table softmax de la :numref:`sec_policygradient`. Sur le lac calme, chaque action influe visiblement sur le retour ; sur la glace glissante, la réussite relève surtout du hasard et le retour renseigne peu sur une action donnée (au départ uniforme, comme l'a établi la :numref:`sec_policygradient`, il y faut un lot environ neuf fois plus grand pour atteindre la même précision). Chaque mise à jour utilise quatre épisodes, assez peu pour que les écarts de variance ressortent nettement, et chaque comparaison d'entraînement s'exécute sur vingt graines aléatoires, cent pour la plus grande taille de pas. Les épisodes sont tronqués au bout de 200 pas. Seule une politique enfermée dans une boucle marche aussi longtemps, et sa valeur est proche de zéro, si bien que cette coupure ne modifie aucun poids de façon mesurable ; sans elle, les grandes tailles de pas étudiées plus loin produiraient des épisodes de plusieurs milliers de pas.

<!--en:61f302bc-->
## L'identité de moyenne nulle

<!--en:7ac04572-->
Toutes les méthodes de cette section modifient le poids attribué à un score et doivent laisser l'espérance inchangée. Une identité, déjà utilisée dans la démonstration du théorème du gradient de politique (:numref:`sec_policygradient`), le garantit ; nous l'énonçons ici pour toute politique différentiable.

<!--en:e462f16d-->
### Le lemme de moyenne nulle

<!--en:28bca877-->
Pour la table softmax, le score de l'action $a$ à l'état $s$ ne possède qu'un seul bloc non nul, correspondant aux préférences de l'état $s$ :

<!--en:c3f18593-->
En moyenne sur l'action tirée par la politique elle-même en $s$, l'indicatrice a pour espérance $\pi_\theta(a' \mid s)$ et annule le second terme. Cette annulation vaut pour toute politique différentiable.

<!--en:9e9cc77a-->
**Lemme.** Pour tout état $s$, $\ \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\ \nabla_\theta \log \pi_\theta(a \mid s) = 0$.

<!--en:be95708e-->
**Démonstration.** $\sum_a \pi_\theta(a \mid s) \nabla_\theta \log \pi_\theta(a \mid s) = \sum_a \nabla_\theta\, \pi_\theta(a \mid s) = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta 1 = 0.$ $\blacksquare$

<!--en:74eaf309-->
Autrement dit : en tout état, le score de l'action échantillonnée est d'espérance nulle. La masse de probabilité gagnée par une action est perdue par les autres.

<!--en:384e71b5-->
### L'identité conditionnelle

<!--en:8ce32343-->
La conséquence utile est légèrement plus forte. Supposons que $c$ soit une quantité quelconque déjà déterminée au moment où l'agent se trouve dans l'état $s_t$ : une récompense recueillie plus tôt le long de la trajectoire, une constante ou une fonction de $s_t$ lui-même. Conditionnellement au préfixe de trajectoire $(s_0, a_0, r_0, \ldots, s_t)$, la valeur $c$ est fixée tandis que l'action $a_t$ demeure aléatoire, et comme la politique ne consulte que $s_t$, l'espérance intérieure est précisément celle que couvre le lemme :

<!--en:4d785fac-->
Nous pouvons par conséquent multiplier n'importe quel score de l'estimateur REINFORCE par une telle quantité, ou la retrancher de son poids, sans déplacer l'espérance. La condition porte sur le préfixe : une quantité qui dépend de $a_t$ ou de quoi que ce soit qui survient après elle n'est pas couverte.

<!--en:ef33d8d7-->
## Récompense future cumulée, lignes de base et variables de contrôle

<!--en:659ba126-->
Cette identité autorise deux opérations sur le poids au pas $t$ : supprimer des termes fixés avant $a_t$ et retrancher une quantité fixée avant $a_t$. Ni l'une ni l'autre ne déplace la moyenne. Savoir si l'une ou l'autre réduit la variance est une question distincte.

<!--en:331c31a1-->
### Récompense future cumulée et causalité

<!--en:7413758e-->
Dans l'estimateur REINFORCE, le score au pas $t$ est multiplié par le retour $R(\tau_i)$ de toute la trajectoire, y compris les récompenses recueillies avant le tirage de l'action $a_t^i$. Ces récompenses étant fixées par le préfixe, l'identité conditionnelle assure que leur produit avec le score au pas $t$ est de moyenne nulle. Les supprimer laisse

<!--en:3e798be9-->
C'est le principe de *causalité* : une action peut agir sur le futur, non sur le passé. La somme intérieure vaut $\gamma^t \hat{G}_t$, où

<!--en:60db3d61-->
désigne la *récompense future cumulée* (reward-to-go) à partir du pas $t$, c'est-à-dire le retour actualisé du reste de l'épisode. L'estimateur brut multiplie une somme de $T$ scores par un retour qui est lui-même une somme sur $T$ pas, si bien que sa variance croît rapidement avec la longueur de l'épisode lorsque des récompenses arrivent à chaque pas ; retirer les récompenses antérieures raccourcit la somme qui multiplie chaque score. Supprimer un terme de moyenne nulle ne suffit toutefois pas en soi à abaisser la variance, car le terme retiré peut être corrélé à ce qui reste ; les mesures ci-dessous illustrent les deux cas de figure.

<!--en:633fae28-->
Les implémentations, la nôtre comprise, omettent également le facteur $\gamma^t$ et pondèrent le score au pas $t$ par le seul terme $\hat{G}_t$ :

<!--en:fe1073e8-->
L'omission de $\gamma^t$ n'est pas autorisée par l'identité. Elle accorde autant de poids à une visite tardive d'un état qu'à une visite précoce, de sorte que pour $\gamma < 1$, l'espérance de l':eqref:`eq_rtg` dévie par rapport à $\nabla_\theta J$. :citet:`Thomas.2014` a mis en évidence ce biais dans les algorithmes acteur-critique, et :citet:`Nota.Thomas.2020` ont montré que cette mise à jour n'est le gradient d'aucun objectif. En la politique étudiée ci-dessous, l'inclinaison est d'environ huit degrés (soit un cosinus de $0.991$) et la moyenne est environ $1.4$ fois plus longue (exercice :exref:`ex_baselines-reward-to-go-taken-apart`). Nous conservons cette convention, partagée par les méthodes construites sur cet estimateur, et mesurons les deux versions.

<!--en:f78f8c78-->
La récompense future cumulée à chaque pas s'obtient en une seule passe arrière par épisode, $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$, en partant de zéro après le dernier pas. `backward_scan` exécute cette récurrence pour n'importe quel vecteur et facteur (les sections suivantes balaient d'autres quantités avec d'autres facteurs) sur chaque épisode signalé par `Batch.episodes` de la :numref:`sec_policygradient`, et `reward_to_go` l'applique aux récompenses avec le facteur $\gamma$ :

<!--en:f1e0afa7-->
### Lignes de base

<!--en:7c5f1810-->
La seconde opération est la soustraction. Toute quantité $b$ déterminée par le préfixe de trajectoire jusqu'à $s_t$, qu'il s'agisse d'une constante ou d'une fonction $b(s_t)$ de l'état courant, peut être retranchée de la récompense future cumulée :

<!--en:aac9fe65-->
Une telle quantité $b$ est appelée *ligne de base*. Le terme supplémentaire vaut $b(s_t)$ fois le score, dont l'espérance est nulle d'après l'identité conditionnelle ; l':eqref:`eq_pg_baseline` et l':eqref:`eq_rtg` ont donc exactement la même espérance.

<!--en:0e435392-->
Sur le lac, aucune récompense future cumulée n'est strictement négative, si bien qu'en l'absence de ligne de base aucune action échantillonnée n'est jamais découragée. Retrancher une valeur proche de la récompense future cumulée typique attribue des poids strictement positifs aux suites qui font mieux que la tendance et des poids strictement négatifs à celles qui font moins bien. Si l'espérance reste inchangée, comment l'apprentissage peut-il changer ? Par l'intermédiaire de la variance, que calcule la sous-section suivante. Et pourquoi ne pas retrancher une estimation de $Q(s_t, a_t)$, le meilleur prédicteur du poids ? Parce qu'elle dépend de $a_t$, de sorte que l'identité cesse de s'appliquer et que la moyenne se déplace (exercice :exref:`ex_baselines-admissible`).

<!--en:50a04b06-->
### Variables de contrôle

<!--en:f39b095f-->
La soustraction d'une ligne de base est un cas particulier d'une méthode générale d'estimation de Monte-Carlo. Supposons que nous cherchions $\mathbb{E}[X]$ et que chaque échantillon fournisse également une quantité corrélée $Y$ d'espérance connue. Pour tout scalaire $c$, définissons

<!--en:2c3d53da-->
Comme $\mathbb{E}[Y-\mathbb{E}[Y]]=0$, l'estimateur $X_c$ possède la même espérance que $X$ pour tout $c$. Sa variance vaut

<!--en:b6bae1d5-->
un trinôme du second degré en $c$, minimal en

<!--en:d5203bfa-->
En réinjectant $c^*$, la variance résiduelle vaut $(1 - \mathrm{corr}^2)\, \textrm{Var}(X)$, où $\mathrm{corr}$ désigne la corrélation entre $X$ et $Y$. Une forte corrélation permet une réduction considérable : pour $\mathrm{corr}=0.9$, la variance est divisée par environ cinq, tandis que pour $\mathrm{corr}=0$ elle demeure inchangée. La quantité $Y$ est appelée *variable de contrôle* pour $X$.

<!--en:60c07ccb-->
Dans le cas d'un gradient de politique, prenons $X = \hat{G}_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ et $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$. D'après le lemme, $\mathbb{E}[Y\mid s_t]=0$, et poser $c=b(s_t)$ redonne l':eqref:`eq_pg_baseline` : une ligne de base est une variable de contrôle construite à partir du score. Le meilleur coefficient est $c^*$, calculé séparément en chaque état ; lorsque le score est vectoriel, des produits scalaires remplacent les produits ordinaires et donnent la ligne de base optimale $b^*$ de l'exercice :exref:`ex_baselines-optimal-constant-baseline`. :citet:`Greensmith.Bartlett.Baxter.2004` développent cette analyse pour les gradients de politique.

<!--en:31c62bf6-->
Le cas le plus élémentaire illustre l'ampleur de l'effet. Reprenons le problème à un pas de la :numref:`fig_rl_score_ascent` : une action $a$ tirée selon la loi normale $\mathcal{N}(a; \mu, 1)$ en $\mu = 0$, et la récompense $R(a)=0.4+2e^{-(a-2)^2/2}$. La récompense espérée vaut $J = \mathbb{E}[R] = 0.92$, le score par rapport à $\mu$ vaut $a - \mu = a$, et le gradient exact est $\mathrm{d}J/\mathrm{d}\mu = 0.52$. Une estimation sur un seul échantillon $R(a)\,a$ possède bien cette moyenne mais affiche un écart-type de $1.34$, soit plus de deux fois et demie la grandeur estimée. Retrancher la récompense moyenne, $(R(a) - 0.92)\,a$, abaisse l'écart-type à $0.69$. La meilleure constante est $b^* = \mathbb{E}[R(a)\,a^2] / \mathbb{E}[a^2] = 1.18$, supérieure à la récompense moyenne parce que les actions éloignées de zéro présentent à la fois de grands scores et, ici, de fortes récompenses ; elle ne laisse subsister que $1-\mathrm{corr}^2 = 0.23$ de la variance obtenue sans ligne de base (:numref:`fig_rl_variance_reduction`).

<!--en:95b9a87d-->
![Deux façons d'apaiser l'estimateur par fonction de score. (a) Au cours d'un épisode à plusieurs pas, les récompenses recueillies avant une action ont un produit d'espérance nulle avec son score, de sorte que seule subsiste la récompense future cumulée $\hat G_3$. (b) Sur le problème à un pas de la :numref:`fig_rl_score_ascent`, retrancher la récompense moyenne ramène l'écart-type d'une estimation à un échantillon de $1.34$ à $0.69$ ; les deux histogrammes sont écrêtés à leurs 1er et 95e centiles. (c) La variance en fonction d'une ligne de base constante $b$ décrit une parabole, minimale en $b^* = 1.18$, où il ne reste plus que $0.23$ de la variance en $b = 0$.](../img/mdl-rl-variance-reduction.svg)

<!--en:5d30aca9-->
### L'avantage et la ligne de base apprise

<!--en:eb3c70c4-->
Sur le lac, une même constante ne saurait convenir à tous les états : une case voisine du but possède une récompense future cumulée espérée bien plus élevée que la case de départ. La ligne de base naturelle dépendant de l'état est la valeur de cet état. D'après la :numref:`sec_valueiter`, $V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$, soit la moyenne selon la politique des valeurs de ses actions. L'*avantage* d'une action mesure de combien elle surpasse cette moyenne,

<!--en:eb12b62b-->
Sa moyenne est nulle en vertu de la relation précédente. Un avantage strictement positif signale une action qui surpasse la moyenne de la politique en $s$. Comme $\mathbb{E}[\hat{G}_t \mid s_t, a_t] = Q^{\pi_\theta}(s_t, a_t)$, le poids $\hat G_t - V^{\pi_\theta}(s_t)$ constitue un échantillon de l'avantage de l'action exécutée, de sorte que la mise à jour renforce les actions meilleures que la moyenne de l'état et abaisse les autres.

<!--en:1b488bcc-->
Nous ne connaissons pas $V^{\pi_\theta}$, mais nous pouvons l'estimer à partir des mêmes lots. Conservons une table $\hat{V}(s)$ et, après chaque lot, rapprochons l'entrée de chaque état visité de la récompense future cumulée qui y a été observée,

<!--en:5d2afa11-->
avec une taille de pas $\eta_V$. C'est l'algorithme REINFORCE avec ligne de base :cite:`Williams.1992`. La table est ajustée par régression sur les retours de Monte-Carlo, à savoir les récompenses futures cumulées d'épisodes complets. Des cibles construites à partir des propres prédictions de $\hat{V}$ un pas plus loin conduisent aux méthodes acteur-critique du :numref:`chap_deep_rl`, dont l'estimation de l'avantage se réduit à $\hat{G}_t - \hat{V}(s_t)$ en l'absence totale de bootstrapping.

<!--en:381d306c-->
## Centrage, mise à l'échelle et normalisation

<!--en:33986c4a-->
En pratique, il est courant de centrer-réduire les poids de chaque lot ou de comparer entre eux les échantillons d'un même groupe, et toute implémentation doit choisir par quoi diviser une perte sommée. Chacun de ces choix modifie soit l'estimateur lui-même, soit uniquement son échelle, et il est aisé de confondre les deux effets. Pour les départager, il faut travailler en une politique fixée dont le gradient exact est connu.

<!--en:4cbf63b6-->
Nous reconstruisons `probe` exactement comme à la :numref:`sec_policygradient`, à l'aide de `d2l.train_reinforce_tabular` et des mêmes seize mises à jour de seize épisodes. Sa valeur $J(\theta)=V^{\pi_\theta}(s_0)$ est la première composante de la solution du système linéaire $V = r_\pi + \gamma P_\pi V$ de la :numref:`sec_valueiter`, où $P_\pi(s' \mid s) = \sum_a \pi_\theta(a \mid s)\, P(s' \mid s, a)$ et $r_\pi(s) = \sum_a \pi_\theta(a \mid s)\, r(s, a)$. `probe.probs` lit $\pi_\theta$ sur la sonde, tandis que `mdp.policy_value(pi_np)` résout ce système dans NumPy et renvoie $V^{\pi_\theta}$ en chaque état, soit la ligne de base d'état exacte :

<!--en:5151054a-->
`exact_gradient` différentie `d2l.policy_objective` de la :numref:`sec_policygradient`, c'est-à-dire ce même système écrit avec les tableaux du framework, au point correspondant à la table de préférences de la sonde. Comme elle reçoit la table de récompenses `r` en argument, elle servira également plus loin pour une récompense modifiée :

<!--en:568cf6bb-->
La valeur affichée $J(\theta) = 0.313$, à comparer au maximum théorique $\gamma^5 \approx 0.77$, correspond à la valeur de la sonde obtenue à la :numref:`sec_policygradient`. Son gradient exact sert de référence à toutes les mesures ci-dessous.

<!--en:81cb41df-->
### Centrage sur le lot face à la mise à l'échelle par la variance

<!--en:4971e47a-->
Une variante répandue centre et réduit les récompenses futures cumulées au sein de chaque lot. Rassemblons tous les $\hat{G}_t^i$ du lot courant, calculons leur moyenne $\bar{R}$ et leur écart-type $\sigma$, puis utilisons

<!--en:d9cb34ed-->
à la place de $\hat{G}_t^i$, où la constante $10^{-8}$ évite toute division par zéro. Retrancher $\bar{R}$ joue le rôle d'une ligne de base : cela modifie les poids relatifs des échantillons et peut infléchir la direction de l'estimation. Comme $\bar{R}$ est calculée sur le lot même, elle dépend faiblement des actions échantillonnées ; la sous-section suivante calcule le biais qui en résulte pour des poids par trajectoire, et l'exercice :exref:`ex_baselines-batch-centering` traite le cas des poids par pas employés ici.

<!--en:cdc80d56-->
Diviser par $\sigma + 10^{-8}$ multiplie toute l'estimation du lot par un même nombre strictement positif : au sein d'un lot, cette opération agit donc comme une taille de pas adaptée à la dispersion des récompenses, et non comme une ligne de base. D'un lot à l'autre, ce facteur est aléatoire et corrélé au lot, ce qui incline également la mise à jour espérée ; l'exercice :exref:`ex_baselines-sigma-objective` analyse l'effet apparenté d'un $\sigma$ variable selon les instructions (prompt). Sur le lac, $0\leq\hat{G}_t\leq1$ entraîne $\sigma\leq1/2$, si bien qu'à taille de pas fixée la normalisation effectue des pas au moins deux fois plus longs que le simple centrage ; ci-dessous, nous mesurons un rapport proche de trois. `standardize` implémente l':eqref:`eq_pg_normalized` :

<!--en:4e24b8a9-->
### La ligne de base par exclusion

<!--en:2aab77ce-->
La moyenne du lot inclut l'échantillon même dont on la retranche. Le centrage par exclusion (leave-one-out) supprime cette autodépendance en attribuant pour ligne de base à chaque trajectoire la moyenne des *autres* trajectoires,

<!--en:6c517835-->
Les trajectoires étant tirées indépendamment, $b_i$ est indépendante de la trajectoire $i$, et l'identité conditionnelle de moyenne nulle s'applique sans aucune correction : l'estimateur est sans biais quelle que soit la taille du lot. Ses poids sont ceux du centrage par $\bar{R}$ à un facteur d'échelle près,

<!--en:ae166cad-->
de sorte que le centrage ordinaire avec poids par trajectoire multiplie l'espérance de l'estimateur par $(n-1)/n$, soit un demi pour $n = 2$. Nous vérifions ces deux affirmations sur un problème assez petit pour être énuméré exhaustivement : deux états visités successivement, deux actions possibles en chacun, et des récompenses lues dans une table. `leave_one_out` calcule les poids $R_i - b_i$ d'un lot :

<!--en:122a056d-->
La cellule suivante calcule le gradient exact `g` à partir des quatre trajectoires possibles ainsi que l'espérance exacte des deux estimateurs sur l'ensemble des seize lots ordonnés de taille deux :

<!--en:6f85c8c0-->
Les deux identités sont vérifiées à la précision machine. :citet:`Kool.Hoof.Welling.2019` ont proposé cette ligne de base par exclusion pour REINFORCE avec plusieurs échantillons par entrée, et sous l'acronyme RLOO elle est employée pour le post-entraînement des modèles de langage :cite:`Ahmadian.Cremer.Galle.ea.2024` : on échantillonne $n$ réponses à une instruction et l'on pondère chacune par sa récompense diminuée de la récompense moyenne des $n-1$ autres.

<!--en:2adc7917-->
### Le groupe en guise de lot

<!--en:33ec5a6e-->
Sur le lac, tous les épisodes partent de la même case, si bien qu'une seule moyenne par lot convient à tous. La tâche du vérificateur de la :numref:`sec_mdp` est tout autre : quatre instructions arithmétiques, neuf réponses candidates partagées et un vérificateur qui attribue un gain de un à la bonne réponse ; la politique de référence réussit avec une probabilité de $0.062$, et aucune politique ne peut dépasser $0.5$ car deux instructions ne possèdent aucune candidate exacte. Chaque instruction constitue son propre état initial doté de son propre taux de réussite : la ligne de base doit donc être calculée par instruction. `verifier_step` de la :numref:`sec_policygradient` échantillonne $K$ réponses pour chaque instruction et pondère le score $\mathbf{e}_y - \pi(\cdot \mid x)$ de chaque réponse $y$ par une fonction des $K$ récompenses. Ces $K$ réponses à une même instruction, appelées le *groupe*, fournissent la ligne de base.

<!--en:248bd1dc-->
Avec des récompenses valant zéro ou un, le centrage par la moyenne du groupe prend une forme très simple. Si $k$ des $K$ réponses sont exactes, la moyenne du groupe vaut $k/K$, de sorte qu'une réponse exacte reçoit le poids $1 - k/K$ et une réponse fausse le poids $-k/K$. Sans ligne de base, une réponse fausse recevait un poids nul ; elle est désormais poussée à la baisse, et d'autant plus fortement que la politique réussit déjà souvent sur cette instruction. En divisant par l'écart-type du groupe $\sqrt{\hat p(1 - \hat p)}$, où $\hat p = k/K$, les deux poids deviennent

<!--en:c8732a52-->
Pour $K = 16$ et deux bonnes réponses, chaque réponse exacte reçoit environ $+2.65$ et chaque réponse fausse environ $-0.38$ : une réussite rare sur une instruction difficile bénéficie d'une forte impulsion. Un groupe au sein duquel toutes les réponses obtiennent le même score, toutes fausses ou toutes justes, n'offre aucun point de comparaison et attribue à chaque réponse un poids nul ; la :numref:`sec_exploration` a dénombré la fréquence de cet événement.

<!--en:ef73bc8a-->
Le poids centré-réduit de la réponse $j$ au sein de son groupe s'écrit

<!--en:146bad4f-->
où $\bar{R}$ et $\sigma$ désignent la moyenne et l'écart-type des $K$ récompenses du groupe. C'est la forme par trajectoire de l':eqref:`eq_pg_normalized`, où l'instruction joue le rôle d'état initial et le groupe celui de lot : on normalise une récompense par réponse, et non une récompense future cumulée par pas. Il s'agit de la pondération de l'optimisation de politique relative au groupe (GRPO) :cite:`Shao.Wang.Zhu.ea.2024`, et `group_step` n'est autre que `verifier_step` muni de `standardize` comme pondération :

<!--en:cfff1b19-->
Comme la moyenne du groupe inclut la propre récompense de la réponse, le calcul par exclusion montre que la mise à jour espérée centrée sur le groupe vaut $(K-1)/K$ fois le gradient. Nous le vérifions exactement pour des groupes de taille deux, sans la division par $\sigma$. La cellule calcule le score de chaque réponse (`Sv`), le gradient exact du taux de succès sur chaque instruction sous la forme de la somme à neuf termes $\sum_y \pi(y \mid x)\, r(x, y)\, (\mathbf{e}_y - \pi(\cdot \mid x))$ (`gv`), ainsi que la moyenne exacte de la mise à jour centrée sur toutes les paires ordonnées de réponses (`u`) :

<!--en:f134a051-->
Quelle est l'incidence réelle de ce biais ? Pour $K=1$, le facteur est nul : la moyenne du groupe coïncide avec la récompense de l'unique réponse, tous les poids sont nuls et la politique reste figée bien que son gradient soit non nul. Dès $K \geq 2$, le facteur se contente de contracter le pas. Le balayage ci-dessous fixe le budget à $6{,}400$ réponses évaluées par instruction, de sorte que les petits groupes effectuent davantage de mises à jour ($3{,}200$ pour $K = 2$, $200$ pour $K = 32$) :

<!--en:617dbd61-->
Pour $K=1$, la politique conserve le score de référence $0.062$, conformément à la théorie, tandis que tout $K\geq2$ atteint le plafond de $0.5$ dans le même budget, et ce pour chacune des dix graines aléatoires testées. Le groupe fournit la comparaison par instruction qu'assurerait autrement une table de valeurs apprise. Diviser par $\sigma$ instruction par instruction produit un effet supplémentaire que cet exemple ne met pas en évidence : cela modifie les instructions privilégiées par la mise à jour (exercice :exref:`ex_baselines-sigma-objective`).

<!--en:b9ec0747-->
### Le diviseur de la perte

<!--en:627987d4-->
La double somme de l':eqref:`eq_rtg` porte sur les épisodes et sur les pas, et toute implémentation doit choisir par quoi la diviser. Diviser par le nombre d'épisodes $n$ redonne exactement cette équation. Diviser par le nombre total de pas remet chaque lot à l'échelle par l'inverse de la longueur moyenne de ses épisodes, laquelle évolue à mesure que la politique progresse. Diviser chaque épisode par sa propre longueur repondère les épisodes entre eux et peut faire tourner la direction du gradient. Une constante fixe ne change que l'échelle. Nous calculons ces quatre variantes sur un même lot de quatre épisodes de longueurs différentes ; `agg` somme les scores du lot `b` sous la politique `pi` au moyen de `d2l.tabular_score` de la :numref:`sec_policygradient`, chacun pondéré par sa récompense future cumulée multipliée par un facteur par pas `scale` :

<!--en:fe4b6958-->
Trois des quatre gradients sont colinéaires, avec des normes qui diffèrent d'un ordre de grandeur ; la variante divisée par la longueur propre de chaque épisode dévie quant à elle par rapport aux autres. La fonction `policy_step` de la :numref:`sec_imitation` divise par le nombre total de pas, soit le troisième choix ; la boucle d'entraînement ci-dessous remet donc ses poids à l'échelle pour retrouver le premier. L'entraînement des modèles de langage rencontre exactement la même alternative, les réponses tenant lieu d'épisodes et les jetons de pas : GRPO divise chaque réponse par sa propre longueur, DAPO divise par le nombre total de jetons :cite:`Yu.Zhang.Zhu.ea.2025`, et Dr. GRPO divise par une constante, le seul choix qui applique le même facteur d'échelle à tous les lots :cite:`Liu.Chen.Li.ea.2025`.

<!--en:9a39e3c4-->
## Comparaison de cinq estimateurs

<!--en:c9bad0fa-->
Nous disposons maintenant de cinq pondérations du score au pas $t$. Lesquelles réduisent la variance, et dans quelle proportion ? Nous répondons d'abord en une politique figée, où le gradient exact est connu, puis au cours de l'entraînement.

<!--en:192ed29b-->
### Estimateurs en une politique figée

<!--en:c4f6a8b2-->
Les cinq pondérations sont les suivantes :

<!--en:001b7aaf-->
1. **Retour de la trajectoire** $R(\tau)$, l'estimateur REINFORCE sans biais présenté au début de cette section.

<!--en:9e6eb192-->
2. **Récompense future cumulée** $\hat{G}_t$ telle que définie dans l':eqref:`eq_rtg`, sans le facteur $\gamma^t$.

<!--en:08296160-->
3. Récompense future cumulée **centrée** $\hat{G}_t - \bar{R}$, où $\bar{R}$ est la moyenne calculée sur l'ensemble des pas du lot.

<!--en:f8ae4c0d-->
4. Récompense future cumulée **normalisée** de l':eqref:`eq_pg_normalized`.

<!--en:f77174ec-->
5. **Ligne de base de valeur** $\hat{G}_t - V(s_t)$ : en la politique figée, la valeur exacte $V^{\pi_\theta}$ issue de la résolution linéaire, que nous pouvons calculer ici ; à l'entraînement, la table apprise $\hat{V}$ de l':eqref:`eq_value_baseline`.

<!--en:fd2fd487-->
Une sixième ligne, **causale**, pondère le score au pas $t$ par $\gamma^t \hat{G}_t$, l'estimateur sans biais issu de l'argument de causalité ; elle permet d'isoler l'abandon des récompenses passées de l'abandon du facteur $\gamma^t$.

<!--en:e2aef09a-->
En maintenant la sonde figée, nous tirons $2{,}000$ lots de quatre épisodes et évaluons chaque estimateur sur chacun d'eux. `estimate` somme les scores pondérés d'un lot avec `d2l.tabular_score` et divise par le nombre d'épisodes, conformément à l':eqref:`eq_rtg` ; `discounted` multiplie chaque récompense future cumulée par $\gamma^t$, en comptant $t$ depuis le début de son épisode ; `weightings` associe à chaque nom une fonction du lot, de sa récompense future cumulée et d'une table de valeurs (`per_step` répète le retour de chaque épisode sur chacun de ses pas). `stats` calcule les trois colonnes affichées. `|mean|/|grad J|` et `cos` indiquent l'échelle et la direction de la moyenne de l'estimateur : la norme de la moyenne des tirages rapportée à celle de $\nabla_\theta J$, et le cosinus de l'angle qu'elles forment. La colonne `noise` donne la variance relative, à savoir la trace de la matrice de covariance des tirages divisée par le carré de la norme de leur propre moyenne. Elle est rapportée à la moyenne propre de chaque estimateur parce que les poids normalisés ne sont que les poids centrés divisés par $\sigma$, et qu'un estimateur remis à l'échelle ne saurait être pénalisé pour son échelle.

<!--en:0b15246c-->
Le lac ne comporte qu'une seule récompense, située au but, de sorte qu'il n'y a aucune récompense passée à éliminer. Pour observer la causalité à l'œuvre, la cellule répète la mesure en facturant un coût de $0.1$ à chaque déplacement depuis une case active. Tout pas enregistré étant un tel déplacement, retrancher $0.1$ à chaque récompense d'un lot produit exactement les mêmes épisodes sous la nouvelle récompense ; `costly` désigne le processus de décision markovien doté du même noyau de transition et de cette récompense pénalisée, qui fournit le gradient exact ainsi que $V^\pi$ :

<!--en:bfb65ef8-->
Sur le lac, les lignes du retour et de l'estimateur causal coïncident tirage pour tirage : lorsqu'une unique récompense intervient au terme d'un épisode réussi, $\gamma^t \hat{G}_t = \gamma^{T-1}$ est égal au retour lui-même à chaque pas. La récompense future cumulée ne s'en distingue que par l'abandon de $\gamma^t$, avec une moyenne environ $1.4$ fois plus longue et un cosinus légèrement inférieur. Moyenné sur $2{,}000$ tirages, un estimateur sans biais affiche un cosinus voisin de $0.997$, si bien que cette colonne reflète essentiellement cette inclinaison. La colonne de bruit établit un classement qui persiste lorsqu'on répète les tirages avec d'autres graines aléatoires : la ligne de base de valeur est la moins bruitée, suivie des variantes centrée et normalisée qui coïncident entre elles, tandis que le retour brut et la récompense future cumulée sont les plus bruités. Le centrage élimine environ 40 pour cent du bruit de la récompense future cumulée, et la ligne de base de valeur environ la moitié. Le centrage raccourcit également la moyenne à environ 0,8 fois celle de la récompense future cumulée, valeur proche du facteur $(n-1)/n = 3/4$ du centrage par trajectoire. La division par $\sigma$ multiplie la norme de la moyenne par environ trois tout en laissant le bruit relatif au niveau atteint par le centrage, comme le ferait une taille de pas.

<!--en:9ce86b21-->
Avec un coût par déplacement, l'élimination des récompenses passées divise ici par environ trois le bruit du retour. Ce n'est pas automatique. Les termes supprimés sont de moyenne nulle mais corrélés au reste, et $\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y)$ peut être inférieure à $\textrm{Var}(X)$ : avec un coût de $0.01$ par déplacement, leur suppression accroît le bruit d'environ un sixième (exercice :exref:`ex_baselines-reward-to-go-taken-apart`). Le classement des autres lignes est lui aussi propre à cette politique ; en la politique uniforme, le centrage n'apporte aucun gain (exercice :exref:`ex_baselines-variance-ordering`).

<!--en:6359d511-->
### Taille de pas et variance au cours de l'entraînement

<!--en:be00a4c2-->
L'entraînement enchaîne de nombreux pas, et la taille de pas entre alors en jeu. Les variantes comparées ci-dessous utilisent les mêmes graines aléatoires et ne diffèrent que par la pondération passée à `policy_step`. Elles effectuent leurs mises à jour par SGD ordinaire de taille de pas $\eta$, car Adam remet chaque coordonnée à l'échelle et gommerait en partie les écarts d'échelle que nous étudions. Chaque exécution met à jour $\hat{V}$ selon l':eqref:`eq_value_baseline`, bien que seule la variante à ligne de base de valeur s'en serve. `entropy` calcule la moyenne de l'entropie $-\sum_a \pi(a \mid s) \log \pi(a \mid s)$, exprimée en nats, sur les états d'un lot, afin que chaque état pèse proportionnellement à la fréquence à laquelle l'agent le visite :

<!--en:91564d7a-->
`train` exécute REINFORCE par SGD ordinaire avec l'une des pondérations de `weightings` et une taille de pas `eta`. Ses autres arguments sont l'environnement et les réglages fixés au début de la section. `policy_step` fait la moyenne sur les $N$ pas d'un lot, alors que le tableau en politique figée moyennait sur ses $n$ épisodes ; multiplier chaque poids par $N/n$ ramène la première moyenne à la seconde, de sorte que chaque variante exécute exactement l'estimateur mesuré dans le tableau. Sans ce facteur, le pas effectif vaudrait $\eta\, n/N$, lequel augmente à mesure que les épisodes raccourcissent. Lorsqu'on lui passe le MDP via `exact`, `train` remplace la table apprise par la valeur exacte $V^{\pi_\theta}$ de la politique sur le point d'être mise à jour, recalculée avant chaque étape comme en politique figée ; nous appelons cette variante la *ligne de base exacte*. Chaque mise à jour enregistre le taux de réussite du lot, la norme du pas sur les paramètres et l'entropie le long du lot.

<!--en:a86b3202-->
`table` extrait une copie de la table de préférences de la politique, `d2l.plain_sgd` (:numref:`sec_utils`) remplace l'optimiseur Adam de la politique par la SGD ordinaire, et `d2l.run_seeds` (:numref:`sec_utils`) appelle `train` une fois par graine aléatoire avant d'empiler les résultats :

<!--en:de5ef1c3-->
`train` exécute toutes les graines simultanément. Chaque graine conserve son propre générateur pseudo-aléatoire, son environnement et sa table de valeurs, et les déroulements d'épisodes bouclent sur les graines car l'environnement avance état par état en Python. La mise à jour forme quant à elle un unique calcul JAX : `sgd_step` applique `policy_step` par SGD ordinaire sur une table de préférences, et `jax.vmap` vectorise cet appel le long d'un premier axe indexant les graines, si bien qu'un seul appel compilé met à jour toutes les tables. Chaque graine tire exactement les mêmes nombres aléatoires que si elle s'exécutait isolément :

<!--en:e3b70bbe-->
Ces fonctions auxiliaires étant en place, `train` exécute la boucle REINFORCE par SGD ordinaire sur `num_updates` lots, en multipliant chaque poids par pas issu de `weighting(batch, G, V)` par `len(batch) / batch_episodes`, en mettant à jour la table de valeurs `V` selon l':eqref:`eq_value_baseline` (ou en résolvant exactement $V^\pi$ lorsque `exact` est fourni), et en enregistrant le retour moyen, la norme du pas de paramètres ainsi que l'entropie de la politique :

<!--en:e477fe1e-->
Comme les pondérations n'ont pas la même échelle, un même $\eta$ leur confère des pas de longueurs différentes, or la seule longueur de pas modifie déjà la vitesse d'apprentissage. Égaliser la longueur moyenne des pas ne suffit pas à lever cette ambiguïté. La norme d'un pas inclut en effet son bruit, et les pas d'une variante munie d'une ligne de base rétrécissent dès que sa politique réussit, tandis qu'une variante sans ligne de base continue de renforcer les actions qu'elle choisit déjà ; deux variantes ajustées pour avoir la même longueur de pas en moyenne n'en effectuent donc pas moins des pas de longueurs différentes pendant l'apprentissage. Le test rigoureux consiste plutôt à maintenir fixe la mise à jour espérée. La valeur exacte $V^{\pi_\theta}$ est fixée avant le tirage du lot, tout comme la table apprise $\hat{V}$, ajustée uniquement sur les lots antérieurs. En vertu de l'identité conditionnelle, la récompense future cumulée, la ligne de base de valeur et la ligne de base exacte possèdent donc la même mise à jour espérée en tout $\theta$, et pour un même $\eta$ elles ne diffèrent que par leur bruit. Nous exécutons les six variantes à $\eta = 2$ (`shared`), puis à nouveau ces trois-là à $\eta = 16$ sur `num_seeds_large` graines (`large`). `setup` rassemble les réglages communs à toutes les exécutions, et les trajectoires d'entraînement de chaque variante sont empilées dans un tableau de forme (graines, mises à jour, 3) :

<!--en:c789bd0c-->
Voici le taux de réussite des trois variantes de même espérance à $\eta = 16$, lissé sur une fenêtre de dix mises à jour, chaque bande couvrant l'écart interquartile des graines autour de leur médiane :

<!--en:165ba123-->
`to90` repère la première mise à jour à partir de laquelle le taux de réussite sur les dix dernières mises à jour atteint 90 pour cent ; la tolérance absorbe l'arrondi de neuf sur dix. La cellule affiche, pour les deux tailles de pas, la médiane sur les graines accompagnée de la graine la plus rapide et de la plus lente, le nombre d'exécutions qui n'atteignent jamais 90 pour cent au cours des 150 mises à jour, ainsi que la longueur moyenne de pas sur les mises à jour précédant l'atteinte de 90 pour cent :

<!--en:06a92d0c-->
À la petite taille de pas commune, le classement reflète avant tout un effet de taille de pas. La normalisation requiert le moins de mises à jour, environ 30 contre 50 à 70, mais avant d'atteindre 90 pour cent ses pas sont environ trois fois plus longs que ceux du centrage et plus d'une fois et demie plus longs que ceux de la récompense future cumulée. Le centrage va à peu près aussi vite que le retour brut et plus lentement que la récompense future cumulée qu'il centre, parce qu'il raccourcit le pas. Les trois variantes partageant la même espérance sont indiscernables à cette taille de pas : chacune demande environ 50 mises à jour.

<!--en:3c7d0e5d-->
À $\eta = 16$, elles se séparent nettement. Toutes trois apprennent plus vite qu'à $\eta = 2$, mais c'est la ligne de base exacte qui progresse le plus : sa médiane descend de 50 à environ 20 mises à jour, contre un passage de 51 à environ 35 pour la récompense future cumulée. L'écart le plus marquant concerne les échecs. Environ une exécution sur sept de la récompense future cumulée n'atteint jamais 90 pour cent, contre aucune pour la ligne de base exacte. Presque toutes ces exécutions défaillantes se sont figées : de grands pas dans des directions bruitées ont rendu la politique quasi déterministe le long d'un chemin qui boucle jusqu'à la limite de temps ou tombe dans un trou ; tous les épisodes suivants rapportent alors zéro, tous les poids tombent à zéro et la politique ne bouge plus jamais. La table apprise se situe entre les deux (une médiane de 26 mises à jour, et une exécution sur vingt n'atteint jamais 90 pour cent), car à cette taille de pas la politique évolue plus vite que $\hat{V}$ ne parvient à la suivre. La colonne de longueur de pas confirme que le gain ne provient pas de pas plus longs : avant d'atteindre 90 pour cent, la ligne de base exacte avance d'au plus un sixième de plus par mise à jour que la récompense future cumulée. Réduire la variance n'améliore pas un petit pas, puisque l'accumulation de nombreux petits pas moyenne déjà le bruit ; cela rend exploitable un grand pas (exercice :exref:`ex_baselines-step-size-confound-quantified`).

<!--en:01cfce7b-->
À $\eta = 2$, la graine la plus lente de chaque variante exige deux à six fois plus de mises à jour que la plus rapide, et à $\eta = 16$ les exécutions dépourvues de ligne de base exacte se dispersent davantage encore. Vingt graines peuvent donc inverser l'ordre de médianes voisines. Dans une expérience distincte menée sur 200 graines par variante dont on tire vingt au hasard, les médianes de la récompense future cumulée et de la ligne de base exacte à $\eta = 2$ s'écartent de plus de six mises à jour environ une fois sur sept ; à $\eta = 16$, la ligne de base exacte présente une médiane inférieure dans environ 49 tirages sur 50, mais il suffit qu'une seule graine de récompense future cumulée change d'issue pour déplacer de plus de quinze mises à jour la médiane de vingt exécutions. C'est pourquoi les variantes à $\eta = 16$ sont évaluées sur 100 graines. Nous indiquons systématiquement médianes et étendues, et vérifions toute affirmation sur davantage de graines avant de nous y fier :cite:`Henderson.Islam.Bachman.ea.2018,Agarwal.Schwarzer.Castro.ea.2021`.

<!--en:0c01badf-->
À quel point la politique devient-elle déterministe sur les états visités par l'agent ?

<!--en:9674362e-->
À $\eta = 16$, l'entropie médiane des deux variantes chute de $\ln 4 \approx 1.39$ nats (politique uniforme) à moins de $0.1$ nat le long du lot au cours des 20 à 40 premières mises à jour, généralement plus tôt pour la récompense future cumulée. Une exécution bloquée est tout aussi déterministe qu'une exécution réussie, proche de zéro nat sur le chemin qu'elle répète. Une moyenne calculée sur l'ensemble des seize états resterait quant à elle supérieure à $0.4$ nat, car aucune action n'est jamais prise dans les quatre trous ni au but, qui conservent $\ln 4$.

<!--en:724f49a6-->
Nous savons désormais quelles pondérations sont admissibles, quelle part de variance chacune élimine, et comment distinguer un meilleur estimateur d'un simple allongement du pas. Jusqu'ici, chaque estimateur indexait une table : seize lignes de préférences et seize entrées de $\hat{V}$. Un chariot sur un rail est décrit par quatre nombres réels et ne repasse jamais deux fois par le même état ; la :numref:`sec_deeprl` remplace ces deux tables par des réseaux.

<!--en:30ac03ff-->
## Résumé

<!--en:ca4c1c48-->
Le score de l'action choisie par une politique est d'espérance nulle, tout comme son produit avec toute grandeur fixée avant cette action. Cela nous autorise à supprimer les récompenses antérieures et à retrancher une ligne de base sans modifier le gradient espéré. Une ligne de base est une variable de contrôle ; la valeur d'état $V^\pi$, qui transforme le poids en un avantage échantillonné, a éliminé environ la moitié du bruit en la politique que nous avons mesurée. Centrer le retour de chaque trajectoire par la moyenne du lot ou du groupe multiplie le gradient espéré par $(n-1)/n$, biais que supprime l'exclusion d'un élément ; le centrage pas par pas le contracte d'un facteur différent. Diviser par la dispersion modifie la taille de pas et, avec des récompenses binaires, la pondération normalisée par groupe de GRPO pénalise les échecs, tandis qu'un groupe réduit à un seul élément ne peut rien apprendre. Une taille de pas commune favorise la pondération qui effectue les pas les plus longs. Comparées à même taille de pas et à même espérance, la ligne de base de valeur exacte et la récompense future cumulée apprennent aussi vite l'une que l'autre à petit pas, alors qu'à grand pas la ligne de base apprend plus rapidement et ne se bloque pas.

<!--en:2294243a-->
## Exercices

<!--en:112c73aa-->
1. **Lignes de base admissibles.** L'identité conditionnelle de moyenne nulle permet de retrancher de $\hat{G}_t$ toute quantité déjà déterminée lorsque l'agent se trouve en $s_t$. Pour chacune des propositions ci-dessous, indiquez si sa soustraction dans l':eqref:`eq_pg_baseline` laisse le gradient espéré inchangé, et justifiez votre réponse à l'aide de cette condition :
    1. l'indice temporel $t$ ;
    1. la somme $r_0 + \cdots + r_{t-1}$ des récompenses recueillies avant le pas $t$ ;
    1. le nombre $T - t$ de pas restant dans l'épisode ;
    1. une fonction de l'état suivant $s_{t+1}$ ;
    1. une estimation de valeur état-action $\hat{Q}(s_t, a_t)$.

   Pour cette dernière proposition avec $\hat{Q} = Q^{\pi_\theta}$, calculez la contribution espérée du pas $t$ après soustraction. Qu'indique ce résultat quant aux lignes de base qui dépendent de l'action ?
   :exlabel:`ex_baselines-admissible`

<!--en:c1989873-->
1. **Ligne de base constante optimale.** Fixez un état $s$, notez $\boldsymbol{\psi} = \nabla_\theta \log \pi_\theta(a \mid s)$ le score de l'action échantillonnée et considérez l'estimateur à un pas $(\hat{G} - b)\, \boldsymbol{\psi}$ muni d'une constante $b$. Sa moyenne ne dépendant pas de $b$, nous mesurons son bruit par la trace de sa matrice de covariance,

   $$\mathbb{E}\big[\|(\hat{G} - b)\, \boldsymbol{\psi}\|^2\big] - \big\|\mathbb{E}[\hat{G}\, \boldsymbol{\psi}]\big\|^2.$$

    1. Minimisez cette trace par rapport à $b$ et montrez que le point de minimum s'écrit

       $$b^* = \frac{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\, \hat{G}\big]}{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]}.$$

       Montrez que tout autre choix $b$ ajoute exactement $\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]\, (b - b^*)^2$ à la trace, et que $b^*$ coïncide avec le coefficient $c^*$ de l':eqref:`eq_control_variate` pour $X = \hat{G}\, \boldsymbol{\psi}$ et $Y = \boldsymbol{\psi}$, en remplaçant les produits par des produits scalaires.
    1. Dans le problème à un pas de la :numref:`fig_rl_variance_reduction`, l'action suit $a \sim \mathcal{N}(\mu, 1)$ en $\mu = 0$, de sorte que le score par rapport à $\mu$ vaut $a$. Calculez $b^*$ pour $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ et vérifiez la valeur $b^* = 1.18$. Le produit de la densité de la loi normale centrée réduite par $e^{-(a-2)^2/2}$ est proportionnel à une autre densité normale. Pourquoi $b^*$ dépasse-t-il $\mathbb{E}[R] = 0.92$ ?
   :exlabel:`ex_baselines-optimal-constant-baseline`

<!--en:3da7fceb-->
1. [code] **Biais du centrage sur le lot.** ● La :numref:`subsec_leave_one_out` obtient le facteur $(n-1)/n$ par lequel le centrage sur le lot par trajectoire contracte le gradient espéré à partir de l'identité d'exclusion $R_i - b_i = \frac{n}{n-1}(R_i - \bar{R})$. Cet argument ne s'applique qu'aux poids par trajectoire.
    1. Établissez directement ce facteur, sans passer par la ligne de base par exclusion. Écrivez l'estimation centrée sous la forme $\frac{1}{n}\sum_{i=1}^n \big(R(\tau_i) - \bar{R}\big)\, \mathbf{S}_i$, où $\mathbf{S}_i$ est le score sommé de la trajectoire $i$ et $\bar{R}$ le retour moyen du lot, développez $\mathbb{E}[\bar{R}\, \mathbf{S}_i]$ en ses $n$ termes et exploitez l'indépendance des trajectoires. Lesquels de ces termes ont une espérance non nulle ?
    1. La variante centrée de `train` retranche plutôt, pas par pas, la moyenne de toutes les récompenses futures cumulées du lot. Étendez l'énumération exhaustive à cette pondération. Chaque trajectoire du problème à deux états vérifie $\hat{G}_0 = r_0 + r_1$ et $\hat{G}_1 = r_1$, puisque l'énumération n'applique pas d'actualisation, et la ligne $s$ de `S[i]` contient le score du pas effectué en l'état $s$. Calculez l'estimation espérée pour $n \in \{2, 4, 8\}$ et comparez-la à `g` au moyen du rapport des normes et du cosinus.
    1. Expliquez cette comparaison. Pour chacun des deux pas, quelles récompenses futures cumulées figurant dans la moyenne du lot ont un produit d'espérance non nulle avec le score de ce pas ?
   :exlabel:`ex_baselines-batch-centering`

<!--en:9f9c3ceb-->
1. **L'objectif normalisé par $\sigma$.** ● GRPO divise les récompenses centrées de chaque groupe par leur écart-type $\sigma$, un choix analysé par :citet:`Liu.Chen.Li.ea.2025`. Considérez une instruction $x$ à récompense binaire, $r = 1$ pour une réponse exacte et $r = 0$ sinon, sur laquelle la politique courante réussit avec probabilité $p_x$. Supposons le groupe assez grand pour que $\bar{R}$ et $\sigma$ coïncident avec leurs valeurs théoriques $p_x$ et $\sqrt{p_x (1 - p_x)}$.
    1. Calculez $\sigma$ pour $p_x = 0.5$ et pour $p_x = 0.9$. Par quel facteur cette division amplifie-t-elle la mise à jour de la seconde instruction par rapport à la première ?
    1. Notons $y$ la réponse échantillonnée. Montrez que

       $$\mathbb{E}\big[(r - p_x)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] = \nabla_\theta\, p_x.$$

       Déduisez-en que la mise à jour normalisée par $\sigma$ effectue une montée de gradient sur $\sum_x h(p_x)$ pour une fonction $h$ vérifiant $h'(p) = 1/\sqrt{p(1-p)}$, et déterminez $h$.
    1. Comparez $h$ à l'objectif $\sum_x p_x$ de la mise à jour non normalisée. Quelles instructions gagnent du poids relativement à cet objectif ? Est-ce la pondération souhaitée en pratique lorsque la plupart des instructions d'un jeu d'entraînement sont soit presque toujours résolues, soit presque jamais résolues ?
    1. Avec un groupe fini de $K$ réponses, une instruction ne fournit aucun gradient lorsque les $K$ récompenses sont toutes égales. Calculez la probabilité de cet événement pour $p_x = 0.9$ et $K = 8$, et expliquez comment il limite l'amplification des instructions à faible $\sigma$.
   :exlabel:`ex_baselines-sigma-objective`

<!--en:078414eb-->
1. [code] **Classement des variances selon la politique.** ● La comparaison en politique figée de la :numref:`subsec_five_estimators` sonde une seule politique, `probe` après seize mises à jour, où $J(\theta) = 0.313$. Répétez-la pour les politiques atteintes après $k \in \{0, 8, 32, 64\}$ mises à jour de la sonde : modifiez le nombre d'itérations de la boucle qui entraîne `probe`, puis recalculez `theta_probe`, `pi_np`, `g_exact` et `V_pi` avant de tirer les $2{,}000$ lots.
    1. Dressez le tableau du bruit des cinq estimateurs en fonction de $k$. Le classement observé après seize mises à jour est-il conservé en toute politique ? En quelle politique le centrage cesse-t-il d'être utile, et pourquoi ?
    1. Comment se comportent les deux estimateurs sans ligne de base lorsque $J(\theta)$ approche de son maximum $\gamma^5 \approx 0.77$, et pourquoi ?
    1. En $k = 0$, comptez combien de lots ne contiennent aucun succès et expliquez la contribution d'un tel lot à chacun des cinq estimateurs.
   :exlabel:`ex_baselines-variance-ordering`

<!--en:c3fb6458-->
1. [code] **Le facteur de confusion de la taille de pas.** ● À la taille de pas commune, la variante normalisée de `train` a atteint 90 % de réussite en un nombre minimal de mises à jour, mais elle effectuait également les pas les plus longs. Sur un lot vérifiant $\sigma > 0$, les poids normalisés de l':eqref:`eq_pg_normalized` produisent la mise à jour de SGD des poids centrés évaluée à la taille de pas $\eta / (\sigma + 10^{-8})$.
    1. Enregistrez $\sigma$ à chaque lot dans la variante normalisée et tracez la médiane sur les graines de $1/(\sigma + 10^{-8})$ en fonction de l'indice de mise à jour, en omettant les lots sans aucun succès. Comment ce multiplicateur de taille de pas évolue-t-il à mesure que la politique progresse ? Qu'est-ce que cela implique si l'on tente d'égaliser les deux variantes en exécutant la variante normalisée à un pas $\eta$ divisé par la moyenne de $1/(\sigma + 10^{-8})$ sur toute l'exécution ?
    1. Répétez la comparaison de la récompense future cumulée, de la ligne de base de valeur et de la ligne de base exacte pour $\eta \in \{4, 8, 32\}$, et tracez pour chaque variante, en fonction de $\eta$, le nombre médian de mises à jour nécessaires pour atteindre 90 % ainsi que la fraction d'exécutions qui n'y parviennent jamais. Quelle taille de pas est optimale pour chaque variante ? Expliquez pourquoi la meilleure taille de pas augmente lorsque le bruit de l'estimateur diminue.
    1. Égaliser plutôt les longueurs de pas attribue un plus petit $\eta$ à une variante plus bruitée. Choisissez pour chacune des cinq variantes de `shared` une taille de pas telle que sa longueur moyenne de pas sur les 40 premières mises à jour avoisine $0.6$, et enregistrez séparément la longueur moyenne de pas avant et après le franchissement de 90 % par chaque exécution. Quelles variantes effectuent des pas plus longs pendant qu'elles apprennent, et pourquoi une comparaison à longueur moyenne de pas égale continue-t-elle de mêler variance et taille de pas ?
   :exlabel:`ex_baselines-step-size-confound-quantified`

<!--en:6bc444ef-->
1. [code] **Ligne de base d'état optimale.** ●● L'exercice :exref:`ex_baselines-optimal-constant-baseline` a établi la ligne de base constante de variance minimale en un état donné. Appliquée état par état, elle fournit la fonction de ligne de base optimale proposée par :citet:`Greensmith.Bartlett.Baxter.2004`, qui minimise la variance du terme associé à un pas isolé. Cet exercice l'explicite pour la politique softmax tabulaire et examine à quelle condition elle est également optimale pour l'estimateur épisodique `estimate`.
    1. Montrez à partir du score du softmax que

       $$\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2 = 1 - 2\pi_\theta(a \mid s) + \sum_{a'} \pi_\theta(a' \mid s)^2.$$

       À l'aide de $\mathbb{E}[\hat{G}_t \mid s_t = s, a_t = a] = Q^{\pi_\theta}(s, a)$, exprimez la ligne de base optimale $b^*(s)$ en fonction de $\pi_\theta(\cdot \mid s)$ et de $Q^{\pi_\theta}(s, \cdot)$.
    1. L'estimation sur un épisode somme les scores pondérés de tous ses pas. Montrez que dans la paramétrisation tabulaire, les scores de deux pas effectués dans des états différents sont orthogonaux, de sorte que la norme au carré de l'estimation se décompose en un terme par pas augmenté de termes croisés entre visites successives d'un même état. Sous quelle condition portant sur les épisodes $b^*(s)$ minimise-t-elle exactement la trace de la matrice de covariance de `estimate` ? FrozenLake remplit-il cette condition ?
    1. Calculez $b^*(s)$ en `probe`, avec $Q^{\pi_\theta}$ fourni par `mdp.backup(V_pi)`, et ajoutez la pondération `G - b_star[b.obs]` à `weightings` dans la :numref:`subsec_five_estimators` sous la forme `lambda b, G, V: G - b_star[b.obs]`. Comparez son bruit à celui de la ligne de base exacte, en `probe` puis en la politique obtenue après 64 mises à jour de la sonde.
    1. En quels états $b^*(s)$ s'écarte-t-elle le plus de $V^{\pi_\theta}(s)$ ? Expliquez à l'aide des poids $\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2$ pourquoi un état quasi déterministe attire $b^*(s)$ vers les valeurs des actions rarement choisies, et reliez l'écart entre les deux lignes de base au surcroît de variance établi à la question :exref:`ex_baselines-optimal-constant-baseline`a.
   :exlabel:`ex_baselines-optimal-state-baseline`

<!--en:ad2110f7-->
1. [code] **Anatomie de la récompense future cumulée.** ● La pondération par récompense future cumulée de l':eqref:`eq_rtg` apporte deux modifications au retour de trajectoire : elle supprime les récompenses recueillies avant chaque action, ce qu'autorise l'identité conditionnelle, et elle supprime le facteur $\gamma^t$, ce qu'elle n'autorise pas.
    1. Soit $\rho(s) = \mathbb{E}\big[\sum_t \mathbf{1}(s_t = s)\big]$ le nombre espéré de visites de l'état $s$ au cours d'un épisode. Comme à la question :exref:`ex_policy-gradient-discount-that-implementations-drop`a, l'espérance de l':eqref:`eq_rtg` s'écrit $\sum_s \rho(s) \sum_a \nabla_\theta \pi_\theta(a \mid s)\,
       Q^{\pi_\theta}(s, a)$, tandis que le gradient de politique pondère les états par $\sum_t \gamma^t \Pr(s_t = s)$. Pour quelle valeur de $\gamma$ ces deux expressions coïncident-elles ?
    1. En `probe`, calculez $\rho$ en résolvant $\rho = \mathbf{e}_{s_0} + P_\pi^\top \rho$ sur les onze cases qui ne sont ni des trous ni le but, obtenez $Q^{\pi_\theta}$ via `mdp.backup(V_pi)` et évaluez exactement l'espérance de l':eqref:`eq_rtg`. Comparez son cosinus avec `g_exact` et sa norme rapportée à celle de `g_exact` aux valeurs de la ligne de la récompense future cumulée du tableau en politique figée.
    1. Supprimer les récompenses antérieures retire un terme $Y$ d'espérance nulle d'une estimation $X + Y$. Montrez que $\textrm{Var}(X) < \textrm{Var}(X + Y)$ si et seulement si $\textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y) > 0$. Répétez la comparaison entre les lignes du retour et de l'estimateur causal avec un coût de $0.01$ par déplacement au lieu de $0.1$, ainsi qu'en la politique atteinte après 64 mises à jour de la sonde. La causalité réduit-elle toujours le bruit ? Expliquez chaque cas par le signe de la covariance entre les récompenses passées et la récompense future cumulée.
   :exlabel:`ex_baselines-reward-to-go-taken-apart`

<!--en:ebf297c4-->
[Discussions](https://d2l.discourse.group/t/36799)

<!--en:dffe2f88-->
Lignes de base et réduction de variance<br>**identité du score de moyenne nulle · récompense future cumulée · lignes de base par variable de contrôle · avantage et V appris · normalisation par groupe RLOO et GRPO**

<!--en:533ae521-->
::: {.slide title="Pourquoi la pondération par le retour brut est trop bruitée"}

<!--en:b0445376-->
[Motivation et modèle mental]{.kicker}

<!--en:745d5632-->
- **Poids en tout ou rien :** des retours positifs ou nuls $R(\tau) \in \{0, \gamma^{T-1}\}$ poussent *à la hausse* les boucles inutiles au sein des épisodes gagnants, tandis que les pas fatals dans des trous reçoivent un poids $0$ et ne sont jamais poussés *à la baisse*.

<!--en:e4bc493e-->
- **Solution par variable de contrôle :** retrancher $b(s_t)$ renforce les actions supérieures à la moyenne et pénalise celles inférieures à la moyenne sans modifier $\mathbb{E}[\hat{u}]$.

<!--en:97f9f7a7-->
::: {.slide title="Lemme du score de moyenne nulle et identité sur le préfixe"}

<!--en:389cf276-->
[Pourquoi retrancher une ligne de base est sans biais]{.kicker}

<!--en:d9be8a31-->
- **Identité conditionnelle sur le préfixe :** pour toute quantité $c(s_{0:t}, a_{0:t-1})$ déterminée avant l'échantillonnage de $a_t$, $\mathbb{E}[c\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$.

<!--en:5cff622d-->
- **Règle d'admissibilité :** toute quantité fonction du préfixe peut être retranchée sans biais ; toute quantité dépendant de $a_t$ ou de $s_{t+1}$ biaise l'espérance.

<!--en:b704994c-->
::: {.slide title="Causalité et récompense future cumulée"}

<!--en:644fd8f5-->
[Éliminer les récompenses passées par balayage arrière]{.kicker}

<!--en:23971d1c-->
Supprimer le préfixe $\sum_{t'<t} \gamma^{t'} r_{t'}$ de $R(\tau)$ (dont le produit avec le score du pas $t$ est d'espérance nulle) ne laisse que la **récompense future cumulée** :

<!--en:238141df-->
- **Convention pratique face au terme exact $\gamma^t\hat{G}_t$ :** la plupart des implémentations pondèrent le pas $t$ par $\hat{G}_t$ plutôt que par $\gamma^t\hat{G}_t$ (accordant autant d'importance aux visites tardives qu'aux visites précoces, ce qui incline la moyenne d'environ $\approx 8^\circ$ sur la sonde figée).

<!--en:d58103e5-->
::: {.slide title="Les lignes de base comme variables de contrôle statistiques"}

<!--en:9dcf8809-->
[Minimiser la variance de l'estimateur]{.kicker}

<!--en:ee75705f-->
Lors de l'estimation de Monte-Carlo de $\mathbb{E}[X]$, retrancher une variable corrélée centrée $c\,(Y - \mathbb{E}[Y])$ laisse la moyenne inchangée tout en ramenant la variance à une parabole en $c$ :

<!--en:0ded1da5-->
- **Coefficient optimal $c^* = \textrm{Cov}(X, Y)/\textrm{Var}(Y)$ :** réduit la variance à $(1 - \textrm{corr}^2)\,\textrm{Var}(X)$ (une réduction d'un facteur $5\times$ lorsque $\textrm{corr} = 0.9$).

<!--en:88f8c300-->
- **Spécialisation au gradient de politique :** poser $X = \hat{G}_t\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ et $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ (où $\mathbb{E}[Y \mid s_t] = \mathbf{0}$) fournit l'estimateur à ligne de base dépendant de l'état :
  $$\hat{u} = \frac{1}{n}\sum_{i=1}^n \sum_{t=0}^{T_i-1} \big(\hat{G}_t^i - b(s_t^i)\big)\,\nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$$

<!--en:67492c16-->
::: {.slide title="Visualiser la réduction de variance sur une tâche à 1 pas"}

<!--en:4e7c7a19-->
[Causalité et parabole de variance]{.kicker}

<!--en:675ba320-->
Sur le problème gaussien à 1 pas $a \sim \mathcal{N}(\mu, 1)$ en $\mu = 0$ avec récompense $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ ($\mathbb{E}[R] = 0.92$, gradient exact $0.52$), retrancher une ligne de base constante $b$ resserre spectaculairement la dispersion de l'estimateur :

<!--en:22c29961-->
- **Réduction de variance supérieure à $4\times$ :** l'estimateur brut $R(a)\,a$ présente un écart-type de $1.34$ ; retrancher la récompense moyenne $b = 0.92$ réduit la dispersion de moitié à $0.69$, et l'optimum pondéré par le score $b^* = \mathbb{E}[R(a)a^2]/\mathbb{E}[a^2] = 1.18$ ne laisse que $23\%$ de la variance initiale.

<!--en:deb2152a-->
::: {.slide title="Valeurs d'état et fonction d'avantage"}

<!--en:766c7fa8-->
[Apprendre une ligne de base dépendant de l'état]{.kicker}

<!--en:0d30e2f8-->
- **Avantage échantillonné $\hat{G}_t - V^{\pi_\theta}(s_t)$ :** retrancher $V^{\pi_\theta}(s_t)$ centre chaque état autour de zéro, renforçant les actions vérifiant $Q^\pi(s_t, a_t) > V^\pi(s_t)$ et abaissant les moins bonnes.

<!--en:2269b0a4-->
- **Ligne de base tabulaire apprise en ligne :** maintenir une table $\hat{V}(s)$ mise à jour après chaque lot selon $\hat{V}(s_t) \leftarrow \hat{V}(s_t) + \eta_V(\hat{G}_t - \hat{V}(s_t))$.

<!--en:be258995-->
::: {.slide title="Centrage sur le lot face à la réduction par l'écart-type"}

<!--en:4ce1d0b2-->
[Distinguer la ligne de base du rééchelonnement du pas]{.kicker}

<!--en:6b61fcc6-->
En pratique, on centre et réduit fréquemment l'ensemble des poids de récompense future cumulée d'un lot via $\tilde{G}_t^i = (\hat{G}_t^i - \bar{R})/(\sigma + 10^{-8})$ :

<!--en:8c5d4127-->
- **Retrancher $\bar{R}$ est une ligne de base :** décale les poids relatifs afin que les trajectoires inférieures à la moyenne reçoivent un poids négatif (au prix d'une légère contraction d'auto-inclusion en $(n-1)/n$).

<!--en:722de56f-->
- **Diviser par $\sigma$ est un multiplicateur adaptatif de taille de pas :** multiplie tout le gradient du lot par $1/\sigma$ ; sur FrozenLake où $\hat{G}_t \in [0, 1]$, on a $\sigma \leq 0.5$, de sorte que diviser par $\sigma$ allonge les pas de SGD d'un facteur $\approx 3\times$.

<!--en:806f5f6d-->
::: {.slide title="L'exclusion d'un élément (RLOO) élimine le biais de centrage"}

<!--en:a3d299be-->
[Centrage exact sans biais sur le lot]{.kicker}

<!--en:0b38c952-->
Comme la moyenne du lot $\bar{R} = \frac{1}{n}\sum_{j=1}^n R_j$ inclut le propre retour $R_i$ de la trajectoire $i$, le centrage ordinaire contracte le gradient espéré d'un facteur $(n-1)/n$ ; la méthode **RLOO** (Kool et al., 2019 ; Ahmadian et al., 2024) prend pour ligne de base la moyenne des $n-1$ *autres* trajectoires :

<!--en:b629872c-->
- **Absence exacte de biais pour tout $n \geq 2$ :** les trajectoires indépendantes $j \neq i$ ne dépendant pas des actions de $\tau_i$, l'identité $\mathbb{E}[b_i \nabla_\theta \log P(\tau_i; \theta)] = \mathbf{0}$ est vérifiée exactement.

<!--en:c95604af-->
::: {.slide title="Optimisation de politique relative au groupe (GRPO)"}

<!--en:9ac9a8b7-->
[Lignes de base sans critique pour les modèles de langage]{.kicker}

<!--en:ad635d2f-->
En post-entraînement des LLM, chaque instruction $x$ possède sa propre difficulté $p_x$ ; **GRPO** (Shao et al., 2024) échantillonne donc un groupe de $K$ réponses à l'instruction $x$ et utilise la moyenne et la dispersion du groupe comme ligne de base :

<!--en:d1035abb-->
- **Pourquoi $K = 1$ n'apprend jamais tandis que $K \geq 2$ atteint le plafond :** pour $K = 1$, $r_1 - \bar{R}_x = 0$ identiquement ; pour tout $K \geq 2$, le centrage par groupe pousse les mauvaises réponses vers le bas ($-k/K$) et les bonnes vers le haut ($1 - k/K$), atteignant le plafond de $0.500$ sans réseau de valeur.

<!--en:e808deff-->
::: {.slide title="Effet du diviseur de la perte sur la direction et l'échelle"}

<!--en:f90d4612-->
[Épisodes, total des pas ou longueur par épisode]{.kicker}

<!--en:ce0bf540-->
Lorsqu'on somme les scores pondérés sur des épisodes de longueurs variables $T_i$ ($N = \sum_{i=1}^n T_i$ pas au total), quatre diviseurs courants se comportent différemment :

<!--en:27adba86-->
- **Trois gradients colinéaires, un incliné :** diviser par le nombre d'épisodes $n$, le nombre total de pas $N$ (DAPO) ou une constante fixe (Dr. GRPO) produit des gradients colinéaires (`cos = 1.000`) qui ne diffèrent que par l'échelle, tandis que diviser chaque épisode par sa propre longueur $T_i$ (GRPO) repondère épisodes courts et longs et incline la direction (`cos = 0.937`).

<!--en:195ffe22-->
::: {.slide title="Évaluer six estimateurs en une politique figée" layout="tall-output"}

<!--en:e9bf0272-->
[Échelle, direction et variance relative]{.kicker}

<!--en:3f11e499-->
Évaluer $2{,}000$ lots de 4 épisodes sur la sonde figée ($J = 0.313$, où $\nabla_\theta J$ et $V^{\pi_\theta}$ exacts sont connus par résolution linéaire) permet de comparer biais et bruit relatif $\textrm{tr}(\textrm{Cov})/\|\textrm{mean}\|^2$ :

<!--en:a0224a51-->
::: {.slide title="Interpréter le tableau de variance en politique figée"}

<!--en:be19ce8b-->
[Ce qui réduit le bruit et quand la causalité aide]{.kicker}

<!--en:597cdbfe-->
- **La ligne de base de valeur d'état est la plus silencieuse :** retrancher $V^{\pi_\theta}(s_t)$ réduit de plus de moitié le bruit relatif (d'environ $12$ à moins de $6$) tout en préservant l'échelle de la moyenne ($1.38$) et sa direction (`cos = 0.990`).

<!--en:84b2f4b0-->
- **Centrage face à la normalisation :** le centrage sur le lot réduit le bruit d'environ $\approx 40\%$ avec une contraction en $(n-1)/n$ ; diviser par $\sigma$ laisse le bruit relatif inchangé ($7.5$) tout en triplant la longueur de pas ($3.28$).

<!--en:dbf80a07-->
- **Élimination des récompenses passées :** avec une pénalité de $-0.1$ par pas, la causalité divise le bruit par plus de **$3\times$** ($19.5 \to 5.8$).

<!--en:18f18cd3-->
::: {.slide title="Démêler taille de pas et variance à l'entraînement" layout="tall-output"}

<!--en:81050056-->
[Petite taille de pas commune face à une grande taille de pas]{.kicker}

<!--en:4cdab83a-->
Comparer les six estimateurs sous SGD ordinaire à $\eta = 2$ (20 graines) aux trois estimateurs de même espérance à $\eta = 16$ (100 graines) met à nu le facteur de confusion lié à la taille de pas :

<!--en:b5fe7f6d-->
- **À $\eta = 2$, la normalisation l'emporte uniquement en faisant des pas $3\times$ plus grands :** la normalisation atteint $90\%$ de réussite en une médiane de $32.0$ mises à jour parce que sa norme de pas vaut $0.93$, contre $0.32$ pour la variante centrée et $0.53$ pour la récompense future cumulée.

<!--en:2d24c3d6-->
::: {.slide title="Une variance réduite autorise des pas plus grands et stables"}

<!--en:bc10bc9c-->
[Pourquoi la ligne de base de valeur gagne à eta = 16]{.kicker}

<!--en:707cae07-->
Maintenir identique le vecteur de mise à jour espéré entre `reward-to-go`, `value baseline` ($\hat{V}$ appris) et `exact baseline` ($V^{\pi_\theta}$) à $\eta = 16$ révèle ce qu'apporte réellement la réduction de variance :

<!--en:e9247ab1-->
- **Convergence accélérée sans blocage :** à $\eta = 16$, `exact baseline` atteint $90\%$ de réussite en une médiane d'**environ $20$ mises à jour avec $0/100$ exécutions bloquées**.

<!--en:b53ca352-->
- **Blocage catastrophique sans ligne de base :** `reward-to-go` échoue à atteindre $90\%$ dans **environ une exécution sur sept** parce qu'un grand pas bruité fige la politique sur une boucle à retour nul où tous les poids ultérieurs valent $0$.

<!--en:d1c04235-->
::: {.slide title="Effondrement de l'entropie de la politique à grand pas"}

<!--en:3c2cabd2-->
[Diagnostiquer les blocages par l'entropie sur le lot]{.kicker}

<!--en:a228dc04-->
Suivre l'entropie de Shannon $\mathcal{H}(\pi_\theta(\cdot \mid s)) = -\sum_a \pi_\theta(a \mid s)\log\pi_\theta(a \mid s)$ moyennée sur les états visités montre avec quelle rapidité de grands pas rendent la politique déterministe :

<!--en:eab0e9de-->
- **De la loi uniforme ($\ln 4 \approx 1.39$ nats) au déterminisme ($< 0.1$ nat) :** en 20 à 40 mises à jour à $\eta = 16$, les deux variantes s'effondrent sur une trajectoire quasi déterministe.

<!--en:014739af-->
- **Pourquoi les exécutions bloquées ne récupèrent jamais :** une exécution bloquée de `reward-to-go` est tout aussi déterministe ($\approx 0$ nat) qu'une exécution gagnante, répétant une boucle vers un trou avec une entropie nulle et un gradient nul.

<!--en:f4fdc111-->
::: {.slide title="Vérification des acquis : lignes de base et réduction de variance"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:90f1de82-->
Évaluer la maîtrise des lignes de base admissibles, de RLOO et des facteurs de confusion liés à la taille de pas :

<!--en:44a4199d-->
1. **Lignes de base admissibles :** laquelle des quantités suivantes peut être retranchée de $\hat{G}_t$ au pas $t$ sans biaiser le gradient espéré : (a) l'indice temporel $t$, (b) la longueur restante de l'épisode $T - t$ ou (c) une estimation de valeur état-action $\hat{Q}(s_t, a_t)$ ?

<!--en:c4007f8b-->
2. **Centrage face à RLOO :** dans un lot de $n = 4$ épisodes où un seul atteint le but ($R_1 = 0.77$) et trois tombent dans des trous ($R_2 = R_3 = R_4 = 0$), quels poids le centrage sur le lot ($R_i - \bar{R}$) et RLOO ($R_i - b_i$) attribuent-ils à l'épisode gagnant et aux épisodes perdants ?

<!--en:8f12cea0-->
3. **Évaluer la normalisation :** à $\eta = 2$, pourquoi est-il erroné de conclure que `normalized` est un estimateur de gradient de plus faible variance que `value baseline` au seul motif qu'il atteint $90\%$ de réussite en moins de mises à jour ?

<!--en:557b98b6-->
**Réponses :**

<!--en:13d43b8e-->
1. Seul **(a) l'indice temporel $t$** est admissible car il est déterminé avant le tirage de $a_t$ ; tant $T - t$ que $\hat{Q}(s_t, a_t)$ dépendent de l'action échantillonnée $a_t$ et biaisent l'espérance.

<!--en:ae3a026b-->
2. Avec $\bar{R} = 0.77/4 = 0.1925$, le centrage sur le lot attribue $+0.5775$ au succès et $-0.1925$ à chaque échec ; RLOO multiplie ces poids par $\frac{n}{n-1} = \frac{4}{3}$, attribuant $0.77 - 0 = +0.77$ au succès et $0 - 0.77/3 = -0.2567$ à chaque échec.

<!--en:3122838b-->
3. Diviser par $\sigma \leq 0.5$ multiplie le taux d'apprentissage effectif de la SGD par $\approx 3\times$ ; sur la sonde figée, `normalized` présente en réalité un bruit relatif plus élevé ($7.5$) que `value baseline` ($5.7$).

<!--en:ccb1ad59-->
::: {.slide title="Résumé : réduction de variance du gradient de politique"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:cc748a01-->
| Estimateur / technique | Formule de pondération $w_t^i$ | Propriétés d'espérance et de variance |

<!--en:4b0e8845-->
| **Retour de trajectoire** | $R(\tau_i) = \sum_{t'=0}^{T_i-1} \gamma^{t'} r_{t'}^i$ | Sans biais ($\nabla_\theta J$) ; variance maximale sur la trajectoire entière |

<!--en:d3fdac4b-->
| **Récompense future cumulée causale** | $\gamma^t \hat{G}_t^i$ avec $\hat{G}_t^i = \sum_{t' \geq t} \gamma^{t'-t} r_{t'}^i$ | Sans biais ($\nabla_\theta J$) ; élimine les récompenses passées $r_{<t}$ via le lemme de moyenne nulle |

<!--en:84727a94-->
| **Ligne de base de valeur d'état** | $\hat{G}_t^i - V(s_t^i)$ (avantage échantillonné $A_t^i$) | Préserve l'espérance ; réduit la variance relative d'environ $\approx 50\%$ sur le lac |

<!--en:6a318c33-->
| **Exclusion d'un élément (RLOO)** | $R(\tau_i) - \frac{1}{n-1}\sum_{j \neq i} R(\tau_j) = \frac{n}{n-1}(R_i - \bar{R})$ | Centrage par lot ou groupe sans biais, exempt du facteur de contraction $(n-1)/n$ |

<!--en:bf628a1e-->
| **Poids de groupe GRPO** | $(r(x, y_j) - \bar{R}_x)/(\sigma_x + \varepsilon)$ sur $K \geq 2$ tirages | Ligne de base par instruction sans critique + échelle adaptative de pas en $\sigma_x^{-1}$ |
