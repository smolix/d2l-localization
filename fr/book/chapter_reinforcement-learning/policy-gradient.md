<!--en:765ae55e-->
# Gradient de politique

<!--en:18a2f980-->
Dans la :numref:`sec_imitation`, une politique apprenait auprès d'un expert en effectuant un pas de montée sur la log-probabilité de chaque action démontrée, avec un poids égal à un pour chaque action. Dans la :numref:`sec_optimal_control`, un planificateur différentiait des équations de transition connues $f(\mathbf{x}_t, \mathbf{u}_t)$ pour calculer des gains de Riccati rétrogrades. Supposons maintenant qu'il n'existe ni expert ni modèle différentiable connu de l'environnement : seules sont disponibles les propres tentatives de l'agent et la récompense obtenue par chacune. Une idée naturelle consiste à conserver la mise à jour du clonage tout en modifiant les poids : augmenter la log-probabilité de chaque action prise par l'agent, pondérée par le retour de l'épisode auquel elle appartient, afin de rendre plus probables les actions issues d'épisodes fructueux. Cette intuition repose-t-elle sur un fondement théorique solide ? Comment varie le retour espéré lorsque les paramètres $\theta$ de la politique se déplacent ?

<!--en:9ac3789b-->
Ronald Williams a répondu à cette question en 1992 :cite:`Williams.1992`. En moyenne, cette mise à jour intuitive coïncide avec le gradient du retour espéré : il s'agit donc d'une montée de gradient stochastique, et il a baptisé l'algorithme REINFORCE. Bien que le retour d'un épisode dépende des probabilités de transition de l'environnement, que l'agent ignore, l'estimation ne requiert que des épisodes échantillonnés et les propres log-probabilités de la politique. Écrire explicitement la politique comme une fonction $\pi_\theta(a \mid s)$ lève en outre une limitation des tables de valeurs de la :numref:`sec_qlearning` : agir de manière gloutonne sur une table exige de calculer un maximum sur une liste finie d'actions, tandis qu'une politique paramétrée peut produire directement un couple moteur continu ou une distribution sur tout un vocabulaire de *jetons* (token). Cette même identité, appliquée à la distribution du jeton suivant d'un modèle de langage, permet d'entraîner des modèles de raisonnement à partir d'une unique récompense attribuée à la réponse finale.

<!--en:5fee8714-->
Nous établissons cet estimateur à partir du plus petit problème admettant un gradient de politique, puis nous l'exécutons sur la tâche du vérificateur de la :numref:`sec_mdp`, où chaque gradient se calcule exactement, ainsi que sur le lac. L'estimateur est exact en moyenne, mais il exige de nouveaux épisodes après chaque mise à jour, et un petit lot laisse subsister un bruit considérable.

<!--en:1e5b5377-->
## Paramétrisation de la politique

<!--en:3d1e860b-->
Une montée de gradient requiert une politique qui varie continûment et régulièrement en fonction de ses paramètres. Une politique déterministe exprimée par un argmax est constante par morceaux : une petite modification des paramètres ou bien ne change rien, ou bien fait basculer brusquement l'action choisie. Les probabilités d'une politique stochastique peuvent quant à elles varier d'aussi peu que l'on veut.

<!--en:a84cd6be-->
### Préférences softmax

<!--en:ad4dd53f-->
La méthode `Policy.tabular` de la :numref:`sec_imitation` stocke un paramètre $\theta_{s,a}$, appelé *préférence*, pour chaque paire état-action. Un softmax sur les actions transforme les préférences à l'état $s$ en probabilités :

<!--en:62e0dc01-->
Il s'agit de la régression softmax de la :numref:`sec_softmax` prenant pour entrée l'indice d'un état, soit exactement la même famille de politiques qu'ajustait le clonage de comportement. La table nulle engendre la politique uniforme. Contrairement à $Q(s,a)$, une préférence n'est pas une estimation du retour ; ajouter une même constante à toutes les préférences d'un état laisse la politique inchangée.

<!--en:32c59112-->
### La fonction de score

<!--en:a2491da0-->
Le softmax se différentie aisément. Comme $\log \pi_\theta(a \mid s) = \theta_{s,a} - \log \sum_{a''} e^{\theta_{s,a''}}$, sa dérivée par rapport à la préférence $\theta_{s,a'}$ d'une action quelconque $a'$ au même état vaut

<!--en:ba65204a-->
et sa dérivée par rapport aux préférences de tout autre état est nulle. Le vecteur $\nabla_\theta\log\pi_\theta(a\mid s)$ s'appelle la *fonction de score* (score function). En termes simples, accroître la log-probabilité de $a$ revient à relever sa propre préférence et à abaisser toutes les préférences en $s$ proportionnellement à leur probabilité courante. En notant $e_a$ le vecteur indicateur de l'action $a$, la ligne du score associée à l'état $s$ s'écrit $e_a - \pi_\theta(\cdot \mid s)$. La somme de ses composantes est nulle, si bien que le score n'a aucune composante le long de l'unique direction qui laisse la politique inchangée, à savoir l'ajout d'une constante à toutes les préférences en $s$. Nous vérifions cette formule par confrontation avec la différentiation automatique de `Policy.log_prob` sur une table aléatoire :

<!--en:868aa8cb-->
Dans JAX, on différentie une fonction et non un module sur place ; la vérification repasse donc le réseau de politique en argument de `log_prob` et calcule `nnx.grad` par rapport à celui-ci, tout comme le fait `policy_step`.

<!--en:dd27cf6c-->
Le gradient de `log_prob` fourni par la bibliothèque à l'état 6 et pour l'action 2 coïncide avec l':eqref:`eq_softmax_score`, et s'annule sur toutes les autres lignes de la table.

<!--en:d6236e11-->
## Le gradient de politique

<!--en:dcef83f6-->
Quel est le gradient du retour espéré, et peut-on l'estimer à partir des seuls épisodes vécus par l'agent ? La réponse apparaît de la façon la plus limpide lorsqu'il n'y a qu'un seul état, et elle conserve exactement la même forme pour des trajectoires complètes.

<!--en:c392d439-->
### Le cas minimal

<!--en:74e9b017-->
Prenons un unique état et deux actions de préférences $\theta_1$ et $\theta_2$. L'action 1 rapporte une récompense de $1$ et l'action 2 rapporte $0$. Posons $p = \pi_\theta(1)$. La récompense espérée vaut $J(\theta) = p$ et, d'après l':eqref:`eq_softmax_score`, sa dérivée par rapport à $\theta_1$ vaut $p(1 - p)$. Supposons que nous ne sachions pas calculer directement $p$, mais seulement essayer des actions. Cette dérivée peut néanmoins s'écrire comme une moyenne sur les propres actions de la politique. Il suffit de multiplier et de diviser chaque terme par $\pi_\theta(a)$ :

<!--en:e1f13b10-->
Ainsi, une seule action échantillonnée, dont la récompense multiplie le score, fournit une estimation de la dérivée. Avec probabilité $p$, l'échantillon tombe sur l'action 1, dont la récompense vaut $1$ et le score $1 - p$ ; avec probabilité $1 - p$, la récompense est nulle et l'estimation l'est aussi. La moyenne vaut $p(1 - p)$, soit la dérivée exacte. Le moment d'ordre deux vaut $p(1-p)^2$, de sorte que l'écart-type vaut $(1-p)\sqrt{p(1-p)}$, c'est-à-dire

<!--en:778347fc-->
fois la moyenne. Lorsque l'action rémunératrice est rare, l'estimateur est juste en moyenne mais inexploitable sur presque chaque tirage individuel : il vaut le plus souvent zéro, et prend occasionnellement une valeur environ $1/p$ fois trop grande. Faire la moyenne de $n$ tirages indépendants divise ce rapport par $\sqrt n$.

<!--en:0522dfdd-->
Le lac présente exactement cette structure au début de l'apprentissage. La politique uniforme n'atteint le but que dans environ $1.4\%$ des épisodes (:numref:`sec_valueiter`), sur glace calme comme sur glace glissante, car une commande choisie uniformément au hasard engendre dans les deux cas un déplacement uniformément aléatoire. Un épisode qui manque le but ne rapporte rien. Pour $p = 0.014$, le rapport bruit sur signal atteint $8.4$, et un lot de 16 épisodes ne comporte aucune réussite avec probabilité $(1 - 0.014)^{16} \approx 0.80$. Quatre lots sur cinq fournissent alors une estimation nulle. La suite de cette section transpose exactement le même calcul en remplaçant les deux actions par des trajectoires complètes.

<!--en:1fe0f284-->
### Un problème d'optimisation sur les trajectoires

<!--en:3dbf5358-->
Sur le lac, un épisode est une trajectoire $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots, s_T)$ qui s'achève au premier état terminal $s_T$, de sorte que sa longueur $T$ est aléatoire. L'agent choisit chaque action et l'environnement tire chaque état suivant ; la probabilité d'une trajectoire s'écrit donc comme le produit des facteurs de la politique, des facteurs du noyau de transition et de la distribution initiale $\mu_0$ de la :numref:`sec_mdp` :

<!--en:ace8c561-->
Seuls les facteurs liés à la politique dépendent de $\theta$. L'objectif est le retour espéré sur ces trajectoires, avec $R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t$ :

<!--en:e285f867-->
Le lac ayant un état initial fixe, on a $J(\theta) = V^{\pi_\theta}(s_0)$ dans les notations de la :numref:`sec_valueiter`. Sur la tâche du vérificateur, $\mu_0$ est la loi uniforme sur les quatre instructions.

<!--en:32c1454d-->
### L'astuce de la dérivée logarithmique

<!--en:ae8d4541-->
La manipulation algébrique du cas minimal s'applique sans changement. Le retour $R(\tau)$ d'une trajectoire fixée ne dépend pas de $\theta$ ; seule sa probabilité en dépend. Faire passer le gradient sous le signe somme, puis multiplier et diviser par $P(\tau;\theta)$, donne

<!--en:5647e274-->
c'est-à-dire

<!--en:8b503aba-->
L'identité $\nabla \log P = \nabla P / P$ est appelée l'*astuce de la dérivée logarithmique* (log-derivative trick). Elle ramène le gradient à une espérance sur les trajectoires engendrées par la politique courante, que nous savons échantillonner. La somme sur les trajectoires comporte une infinité de termes, puisqu'un épisode peut durer un nombre quelconque de pas. Permuter gradient et sommation n'en reste pas moins licite : sous une politique softmax, chaque état possède une probabilité strictement positive d'atteindre un état terminal en quelques pas, si bien que les épisodes longs sont exponentiellement rares, tandis que chaque pas ajoute un vecteur de score de norme bornée.

<!--en:168894b0-->
### Élimination des probabilités de transition

<!--en:aaab4077-->
Cette expression du gradient fait encore intervenir $\log P(\tau;\theta)$, or $P(\tau;\theta)$ contient le noyau de transition, que l'agent ne connaît pas. Toutefois, le logarithme du produit de l':eqref:`eq_traj_prob` se transforme en somme, et seuls les termes issus de la politique survivent à la différentiation :

<!--en:44af7ec5-->
La :numref:`fig_rl_trajectory_chain` illustre cette chaîne de facteurs. Comme ni la distribution initiale ni le noyau ne dépendent de $\theta$, leurs logarithmes ont un gradient identiquement nul. Le noyau détermine toujours quelles trajectoires sont échantillonnées, mais l'estimateur n'a jamais besoin de l'évaluer. C'est précisément ce qui rend la méthode *sans modèle*, et cela met en évidence l'hypothèse indispensable au calcul : la dynamique de l'environnement ne doit pas dépendre des paramètres de la politique (l'exercice :exref:`ex_policy-gradient-parameter-dependent-dynamics` lève cette hypothèse).

<!--en:4a3306a9-->
![La probabilité d'une trajectoire vue comme une chaîne de facteurs, $P(\tau;\theta) = \mu_0(s_0)\prod_t \pi_\theta(a_t \mid s_t)\,P(s_{t+1} \mid s_t, a_t)$. Seuls les facteurs de la politique (en bleu, au-dessus de la chaîne) dépendent de $\theta$. La distribution initiale et le noyau de transition (en gris, au-dessous) n'en dépendent pas : leurs logarithmes ont un gradient nul, et le score d'une trajectoire se réduit à la somme des scores de la politique, calculable sans connaître $P$.](../img/mdl-rl-trajectory-chain.svg)

<!--en:a0ec3c86-->
### L'estimateur REINFORCE

<!--en:3095db29-->
En reportant la somme des scores dans l':eqref:`eq_pg_gradient` et en remplaçant l'espérance par une moyenne empirique sur $n$ trajectoires $\tau_1, \ldots, \tau_n$ échantillonnées selon la politique courante, on obtient

<!--en:707b56f1-->
Chaque trajectoire pousse à la hausse la log-probabilité de chacune des actions qu'elle a empruntées, proportionnellement à son retour. Nous retrouvons exactement l'intuition formulée en ouverture, et comme chaque terme a pour espérance $\nabla_\theta J(\theta)$, $\hat u$ constitue un estimateur sans biais du gradient. L'algorithme REINFORCE :cite:`Williams.1992` effectue le pas de montée $\theta \leftarrow \theta + \eta\, \hat u$ avec une taille du pas $\eta$, puis échantillonne un nouveau lot à partir de la politique mise à jour. Sur le lac, chaque retour est positif ou nul, si bien que toute action échantillonnée dans un épisode réussi voit sa préférence poussée vers le haut. Les actions non échantillonnées perdent en probabilité via le terme $-\pi_\theta(\cdot\mid s)$ du score, tandis qu'un épisode de retour nul ne modifie rien.

<!--en:25cd73a9-->
La :numref:`fig_rl_score_ascent` représente un pas de mise à jour sur un problème à un seul pas doté d'une action continue, ce qu'un softmax sur quatre actions discrètes ne permettrait pas de visualiser sous forme de courbe. La politique est une loi gaussienne $\mathcal{N}(a; \mu, 1)$, dont le score par rapport à la moyenne vaut $a - \mu$. Un épisode se résume à une unique action $a$, son retour $R(a)$ est la récompense de cette action, et la mise à jour s'écrit $\mu \leftarrow \mu + \eta\, \frac{1}{n}\sum_i R(a_i)(a_i - \mu)$ : la moyenne se déplace vers les actions échantillonnées qui ont le mieux rapporté. Douze échantillons la déplacent à $0.32$, là où le gradient exact donnerait $0.52$.

<!--en:0668dbbe-->
![Un pas de REINFORCE sur un problème à un seul pas. La politique est $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$ avec $\mu = 0$, et la récompense est $R(a) = 0.4 + 2e^{-(a-2)^2/2}$, de sorte que la récompense espérée vaut $J = 0.92$ et le gradient exact $\mathrm{d}J/\mathrm{d}\mu = 0.52$. (a) Douze actions échantillonnées poussent chacune leur propre log-probabilité vers le haut, pondérée par leur récompense ; toutes les récompenses étant strictement positives, chaque flèche pointe vers le haut. (b) La mise à jour $\mu \leftarrow \mu + \eta\,\frac{1}{12}\sum_i R(a_i)(a_i - \mu)$ avec $\eta = 1$ déplace la moyenne de $0$ à $0.32$, en direction des actions les mieux récompensées ; le gradient exact l'aurait amenée en $0.52$.](../img/mdl-rl-score-ascent.svg)

<!--en:7130dbbc-->
## REINFORCE sur les exemples fil rouge

<!--en:27b4451a-->
La tâche du vérificateur ne comporte qu'un seul pas par épisode et aucune transition d'état, de sorte que toutes les quantités s'y calculent exactement. Le lac comporte quant à lui des épisodes de plusieurs pas ainsi qu'un noyau de transition que la mise à jour ne consulte jamais.

<!--en:b5194d2b-->
### La tâche du vérificateur

<!--en:42eabb80-->
La tâche du vérificateur de la :numref:`sec_mdp` met en jeu quatre *instructions* (prompt) arithmétiques $x$ et neuf réponses candidates $y$ communes aux quatre. La politique est une table $\theta$ comptant une ligne de préférences par instruction, $\pi_\theta(y \mid x)$ est le softmax de la ligne $x$, et le vérificateur verse $r(x, y) = 1$ pour la bonne réponse et $0$ sinon. Une trajectoire se réduit à une unique réponse associée à une instruction, de probabilité $\mu_0(x)\,\pi_\theta(y \mid x)$ et sans aucun noyau de transition. La ligne $x$ de $\theta$ n'affecte que le score espéré de l'instruction $x$, $J_x(\theta) = \sum_y \pi_\theta(y \mid x)\, r(x, y)$, et d'après l':eqref:`eq_softmax_score`, en remplaçant l'état par l'instruction, son gradient exact est une somme de neuf termes :

<!--en:47445218-->
REINFORCE remplace cette somme par une moyenne sur $K$ réponses échantillonnées. La fonction `verifier_step` échantillonne $K$ réponses pour chaque instruction, transforme leurs récompenses en poids à l'aide de la fonction `weighting`, puis déplace la ligne correspondante de $\theta$ de `lr` $= \eta$ fois la moyenne pondérée des $K$ scores. Avec `weighting = lambda r: r`, les poids coïncident avec les récompenses et le pas implémente l':eqref:`eq_reinforce` ; la :numref:`sec_baselines` lui passera d'autres schémas de pondération. Le vérificateur étant transmis via l'argument `reward`, la même fonction permet d'entraîner contre un autre vérificateur.

<!--en:4237cb5f-->
Le vérificateur par correspondance exacte ne rémunère que l'unique bonne réponse $y^*$, de sorte que l'estimation pour l'instruction $x$ vaut $\frac{c}{K}\big(e_{y^*} - \pi_\theta(\cdot \mid x)\big)$, où $c$ dénombre les réponses exactes parmi les $K$ tirages. Ce compte $c$ suit une loi binomiale de probabilité de succès $p = \pi_\theta(y^* \mid x)$ ; l'estimateur a donc pour moyenne $p\,(e_{y^*} - \pi_\theta(\cdot\mid x))$, soit le gradient exact, et pour écart-type relatif $\sqrt{(1-p)/(Kp)}$, à savoir le rapport du cas minimal divisé par $\sqrt K$. À la table de référence, $p \approx 1/8$ sur les deux instructions résolubles, si bien qu'un groupe de $K = 16$ doit présenter un écart relatif d'environ $0.66$ fois la norme du gradient.

<!--en:22a2b4d7-->
La cellule suivante vérifie cette prédiction. Elle tire 10 000 estimations à la table de référence (avec `lr=1.0`, le pas diminué de $\theta$ donne directement l'estimation) et effectue un pas de mise à jour avec $\eta = 2$ :

<!--en:80aadcfb-->
Une estimation isolée s'écarte bien de $0.66$ fois la norme du gradient, conformément à la prédiction. L'erreur de la moyenne de $M$ estimations continue de décroître lorsque $M$ augmente, en moyenne comme $0.66/\sqrt M$, sans présenter aucun plancher : l'estimateur est sans biais. Chaque estimation revenant à un tirage binomial par instruction résoluble, une moyenne empirique donnée peut se situer nettement en dessous de ce taux ou jusqu'à environ deux fois au-dessus. Sur chaque instruction résoluble, environ $12\%$ des groupes ne contiennent aucune bonne réponse, $(7/8)^{16} \approx 0.12$, et n'apportent aucune contribution. Sur `8*8` et `9*9`, où aucune candidate ne franchit le vérificateur, tous les groupes restent muets : aucun volume d'échantillonnage ne peut engendrer de gradient pour une instruction qu'aucune réponse ne résout. Un pas exact avec $\eta = 2$ fait passer le taux de réussite de $0.062$ à $0.077$, et un pas échantillonné fait à peu près aussi bien en médiane. Sur cette tâche, un pas échantillonné n'abaisse jamais le taux de réussite, car le seul score affecté d'un poids non nul est celui de la bonne réponse.

<!--en:453924d2-->
### Le lac

<!--en:4e0afc88-->
Sur le lac, un épisode comporte plusieurs pas et le noyau de transition entre en scène. Nous utilisons le lac calme, où chaque commande déplace l'agent dans la direction voulue, plutôt que la glace glissante des sections précédentes. La raison tient à la quantité d'information qu'apporte un épisode sur une action donnée. Au départ uniforme, les deux cartes produisent la même marche aléatoire et la même probabilité de réussite d'environ $1.4\%$. Mais sur la glace glissante, une commande déplace l'agent dans sa direction ou dans l'une des deux directions perpendiculaires avec probabilité $1/3$ chacune, si bien que la seule chose qu'elle contrôle réellement est d'empêcher l'agent de reculer dans la direction opposée. Au départ uniforme, cela réduit d'un facteur trois la norme du gradient exact sur glace glissante par rapport à la glace calme, tandis que le bruit d'une estimation sur un épisode reste comparable : il faut donc un lot neuf fois plus grand pour atteindre la même précision (l'exercice :exref:`ex_policy-gradient-theorem-table` établit ce facteur).

<!--en:f8eaf0dd-->
À mesure que la politique s'améliore, cet écart se creuse encore : sur glace glissante, les épisodes réussis durent plusieurs dizaines de pas au lieu de six, de sorte que chaque réussite se répartit entre beaucoup plus d'actions et subit l'actualisation $\gamma^{T-1}$. REINFORCE parvient malgré tout à apprendre sur glace glissante, mais lentement (exercice :exref:`ex_policy-gradient-softmax-plateaus`).

<!--en:f45789b7-->
Nous supprimons la limite par défaut de 100 pas imposée par Gymnasium sur cette carte. L'objectif de l':eqref:`eq_pg_objective` est en effet défini sur des épisodes complets, et la somme des récompenses d'un épisode tronqué ne coïncide pas avec son retour (:numref:`sec_mdp`). Une politique softmax attribuant une probabilité strictement positive à chaque action, tout épisode sur cette carte se termine avec probabilité un, et le plafond de 10 000 pas ne sert que de garde-fou très au-delà de la durée de tous les épisodes rencontrés ici :

<!--en:acee10d6-->
La structure `Batch` stocke les transitions de plusieurs épisodes dans des tableaux plats, accompagnés de l'indice situé juste après le dernier pas de chaque épisode. La méthode `episode_returns` calcule $R(\tau)$ pour chaque épisode, et `per_step` répète une valeur par épisode sur tous les pas de celui-ci, transformant ainsi un retour en poids appliqué à chacune de ses actions. Le conteneur enregistre également l'état suivant ainsi qu'un indicateur `term` marquant uniquement les épisodes *terminés*, jamais *tronqués* : conformément à la règle de la :numref:`sec_mdp`, un épisode coupé par l'horloge n'a pas atteint un état terminal. Ici, tous les épisodes sur le lac se terminent naturellement, de sorte que cet indicateur n'entrera véritablement en jeu que lorsque des épisodes seront coupés.

<!--en:5ac47bc4-->
La fonction `rollout` remplit un lot. Elle joue des épisodes complets avec n'importe quelle politique écrite sous la forme `policy(obs, rng) -> action`, selon le protocole d'action utilisé par `evaluate` dans la :numref:`sec_valueiter`, et enregistre à chaque pas l'état, l'action, la récompense, l'état suivant et l'indicateur de terminaison. Tout l'aléa de l'agent provient du générateur NumPy `rng`, si bien que la graine fige entièrement chaque épisode échantillonné.

<!--en:90526c54-->
La boucle d'entraînement réutilise `policy_step` de la :numref:`sec_imitation`, qui effectue un pas d'optimiseur sur $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ à travers les $N$ pas d'un lot. Le clonage de comportement passait $w_t = 1$ ; REINFORCE passe le retour de l'épisode auquel appartient le pas $t$. En interne, `policy_step` minimise l'opposé de cette somme, une *perte de substitution* (surrogate loss) dont la valeur numérique ne dit rien de la performance de la politique : seul importe son gradient au point $\theta$ courant, qui fournit l'estimation voulue.

<!--en:7d7ef581-->
Deux détails diffèrent de l':eqref:`eq_reinforce`. Premièrement, `policy_step` divise par le nombre total de pas $N$ plutôt que par le nombre d'épisodes $n$, ce qui divise l'estimation par la longueur moyenne des épisodes du lot, un facteur variable d'un lot à l'autre. Deuxièmement, l'optimiseur est Adam avec le taux d'apprentissage de $0.1$ défini dans `Policy.tabular`, et non le pas élémentaire $\theta \leftarrow \theta + \eta\hat u$. Une montée de gradient ordinaire progresse à pas microscopiques dès qu'une action a une faible probabilité, car d'après l':eqref:`eq_softmax_score` le gradient par rapport à sa préférence contient cette probabilité en facteur, tandis qu'Adam déplace chaque coordonnée d'un pas de l'ordre de son taux d'apprentissage (l'exercice :exref:`ex_policy-gradient-softmax-plateaus` compare les deux). La boucle collecte un nouveau lot, pondère chaque pas par le retour de son épisode, effectue une mise à jour et renvoie le retour moyen du lot ainsi que son nombre de pas :

<!--en:41092905-->
Nous entraînons douze agents à partir de la politique uniforme, chacun muni de sa propre graine, et traçons le retour moyen de chaque lot d'entraînement, qui estime $J(\theta)$, par rapport au plafond $\gamma^5 \approx 0.774$ d'un chemin en six pas :

<!--en:10013f4a-->
Le graphique affiche la médiane des douze exécutions, entourée d'une bande allant de la plus lente à la plus rapide. La médiane demeure d'abord plate car, comme le prédisait le cas minimal, la plupart des premiers lots ne comportent aucune réussite et produisent un gradient estimé nul. Dès qu'un lot réussit, ses actions deviennent plus probables, les réussites se multiplient et le retour moyen grimpe rapidement. Chaque exécution s'approche du plafond en tirets en quelques dizaines de mises à jour et se stabilise légèrement en dessous, la politique restant stochastique et s'écartant parfois du plus court chemin. La cellule suivante affiche la politique apprise par le premier agent, en indiquant sur chaque case l'action la plus probable et sa probabilité :

<!--en:d00085a8-->
La politique se concentre sur l'un des trois plus courts chemins menant au but, sélectionné par les tout premiers épisodes qui ont réussi par hasard. Les trous et le but demeurent uniformes, car aucune action n'y est jamais exécutée. Les cases situées hors du chemin retenu conservent l'essentiel des préférences acquises lors des premiers épisodes réussis qui les avaient traversées. Elles ne bougent plus que lorsqu'un épisode s'y égare, ce qui devient rare à mesure que le chemin principal se consolide ; entre deux visites, le momentum d'Adam prolonge le dernier déplacement pendant quelques dizaines de mises à jour avant qu'elles ne se figent. Rien dans cette boucle n'a évalué le noyau de transition : `rollout` s'est contenté d'enregistrer les états suivants tirés par le simulateur, et la mise à jour n'a lu que des états, des actions et des retours. C'est l'élimination établie à la :numref:`subsec_pg-cancellation` qui opère ici, un phénomène que la tâche du vérificateur, dépourvue de noyau, ne pouvait pas illustrer.

<!--en:33fb9e4b-->
## Le théorème du gradient de politique

<!--en:c978f12f-->
REINFORCE pondère le score de chaque action par le retour de la trajectoire entière, y compris les récompenses perçues avant même que cette action n'ait été choisie. Or une action ne saurait influer sur des récompenses déjà acquises : en moyenne, celles-ci ne devraient donc apporter aucune contribution. Le théorème du gradient de politique :cite:`Sutton.McAllester.Singh.ea.2000` formalise cette intuition et réécrit le gradient comme une espérance sur les états visités par la politique plutôt que sur des trajectoires entières. Pour l'énoncer, convenons que la chaîne demeure dans son état terminal une fois l'épisode achevé, avec une récompense nulle, de sorte que $s_t$ soit défini pour tout $t$. Notons $d^{\pi_\theta}_t(s) = \Pr(s_t = s)$ la distribution de $s_t$ sous $\pi_\theta$, et

<!--en:22311afe-->
sa moyenne temporelle actualisée, appelée *distribution actualisée d'occupation des états*. Le facteur $1-\gamma$ normalise la somme des poids $\gamma^t$ à un, si bien que $d^{\pi_\theta}_\gamma$ est une distribution de probabilité sur les états.

<!--en:fa871d2e-->
### Énoncé et démonstration

<!--en:25143585-->
**Proposition (théorème du gradient de politique).** *Pour l'objectif $J(\theta) = \mathbb{E}_{s_0 \sim \mu_0} [V^{\pi_\theta}(s_0)]$,*

<!--en:8d37cafc-->
**Démonstration.** D'après l':eqref:`eq_pg_gradient` et l'élimination du noyau, $\nabla_\theta J = \mathbb{E}\big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(\tau)\big]$. À chaque instant $t$, séparons le retour entre les récompenses antérieures à $t$ et celles perçues à partir de $t$. Les récompenses antérieures à $t$ sont fixées dès que l'agent se trouve en $s_t$, alors que $a_t$ reste encore à tirer, et le score de $a_t$ est d'espérance nulle sachant $s_t$ : $\sum_a \pi_\theta(a \mid s)\nabla_\theta \log\pi_\theta(a\mid s) = \sum_a \nabla_\theta \pi_\theta(a\mid s) = \nabla_\theta 1 = 0$. Les récompenses antérieures ont donc une contribution moyenne nulle. Pour les récompenses à partir de $t$, conditionnons par rapport à $(s_t, a_t)$ : par la propriété de Markov, l'espérance de leur somme actualisée vaut $\gamma^t Q^{\pi_\theta}(s_t, a_t)$. Cela établit la première forme. Pour la seconde, regroupons la somme sur $t$ selon l'état visité : pour toute fonction $f$, $\mathbb{E}\big[\sum_t \gamma^t f(s_t, a_t)\big] = \sum_s \sum_t \gamma^t d^{\pi_\theta}_t(s)\ \mathbb{E}_{a \sim \pi_\theta(\cdot\mid s)} f(s, a)$, puis substituons la définition de $d^{\pi_\theta}_\gamma$. Aux états terminaux, $Q^{\pi_\theta} = 0$, de sorte que les pas postérieurs à la fin d'un épisode n'apportent aucune contribution. $\blacksquare$

<!--en:a089e776-->
### Conséquences

<!--en:ab46ed47-->
Ce théorème entraîne trois conséquences. Premièrement, le score à l'instant $t$ n'a besoin d'être pondéré que par les récompenses reçues à partir de $t$, puisque la démonstration a éliminé les récompenses antérieures comme un bruit centré : un estimateur qui les supprime conserve la même espérance tout en présentant généralement moins de variance. Deuxièmement, le gradient s'exprime comme une moyenne sur les états visités par la politique, pondérés par la fréquence et la précocité de ces visites ; un état rarement atteint reçoit donc un gradient très faible, et un lot qui ne le visite pas attribue à sa ligne une estimation exactement nulle, ce qui explique pourquoi les cases situées hors du chemin appris plus haut n'évoluent presque plus. Troisièmement, de nombreuses implémentations omettent le facteur $\gamma^t$ dans la première forme. Cela remplace $d^{\pi_\theta}_\gamma$ par la fréquence de visite non actualisée des états, modifie le poids relatif des états visités tardivement et conduit en général à une mise à jour qui n'est le gradient d'aucun objectif :cite:`Nota.Thomas.2020`. L'exercice :exref:`ex_policy-gradient-discount-that-implementations-drop` étudie cet écart.

<!--en:7ccd180d-->
## Coûts et limites

<!--en:b0b86ca3-->
### L'exigence de données sous la politique courante

<!--en:ab017358-->
L'estimateur de l':eqref:`eq_reinforce` fait la moyenne sur des trajectoires tirées selon la politique *courante*. Dès qu'une mise à jour a modifié les paramètres, les trajectoires déjà collectées ne suivent plus la loi $P(\tau;\theta)$. Les méthodes soumises à cette contrainte sont dites *sous la politique courante* (on-policy) et doivent collecter un nouveau lot à chaque mise à jour. Le Q-learning est au contraire *hors politique* : sa mise à jour apprend au sujet de la politique gloutonne à partir de transitions générées par n'importe quelle politique de comportement (:numref:`sec_qlearning`). Comptons en pas d'environnement le volume de données consommé par REINFORCE :

<!--en:c49c7657-->
Le retour moyen d'un lot atteint pour la première fois $0.7$, soit environ $90\%$ du plafond, au bout de 25 à 50 mises à jour, ce qui représente 3000 à 7000 pas d'environnement. L'exécution complète de 256 mises à jour consomme environ 27 000 pas, car chaque mise à jour continue de collecter un nouveau lot bien après que la politique a cessé de progresser. Sur la même carte, le Q-learning tabulaire avec $\alpha = 0.9$ trouvait, dans presque chaque exécution, une table gloutonne atteignant le but en environ 3500 pas au total (:numref:`sec_qlearning`). Réutiliser un même lot pendant plusieurs mises à jour successives semble être le remède évident, mais cette pratique est biaisée sans correction appropriée (exercice :exref:`ex_policy-gradient-breaking-policy-rule-purpose`).

<!--en:f19bfe1b-->
### Absence de biais et variance

<!--en:47ab1d45-->
Tout comme la tâche du vérificateur, le lac permet une confrontation directe avec le gradient exact, puisque son modèle est connu. Dans la :numref:`sec_valueiter`, la fonction de valeur d'une politique résolvait le système linéaire $V^\pi = r_\pi + \gamma P_\pi V^\pi$, où $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ et $r_\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$. L'objectif s'écrit par conséquent

<!--en:996939ee-->
Chaque élément de $P_{\pi_\theta}$ et de $r_{\pi_\theta}$ étant une fonction régulière de $\theta$, la différentiation automatique à travers la résolution du système linéaire fournit la valeur exacte de $\nabla_\theta J$. Comme les trous et le but sont représentés par des états absorbants de récompense nulle dans `TabularMDP.from_gym`, cette résolution linéaire tient exactement compte de la terminaison. Nous figeons une politique témoin `probe` après 16 mises à jour de l'exécution portant la graine 3, qui a déjà amorcé son ascension à ce stade :

<!--en:4c00875a-->
La fonction `policy_objective` calcule $J(\theta)$ au moyen de l':eqref:`eq_pg_exact_objective` à partir d'une table de préférences, d'un noyau `P[s, a, s']` et de récompenses `r[s, a]`, puis la primitive `grad` du framework la différentie à travers la résolution linéaire. Nous évaluons $J$ et son gradient exact en cette politique témoin :

<!--en:05409cb8-->
La politique témoin se situe à mi-chemin entre la politique uniforme et le plafond. Maintenons à présent $\theta$ fixe et tirons l'estimateur un grand nombre de fois. La fonction `tabular_score` additionne les scores pondérés $w_t\,(e_{a_t} - \pi_\theta(\cdot \mid s_t))$ d'un lot, chacun dans la ligne correspondant à son état, selon l':eqref:`eq_softmax_score`. La fonction `reinforce_estimate` s'en sert pour calculer une réalisation de l':eqref:`eq_reinforce`, à la manière de `verifier_step` : chaque pas est pondéré par le retour de son épisode, et la somme totale est divisée par $n$. Pour chaque taille du lot $n$, nous tirons cinquante estimations et affichons trois quantités rapportées à $\|\nabla_\theta J\|$ : la moyenne quadratique de l'erreur d'un tirage isolé, l'erreur commise par la moyenne des cinquante tirages et l'erreur théorique qu'un estimateur sans biais laisserait subsister sur cette moyenne, égale au premier nombre divisé par $\sqrt{50}$ :

<!--en:df10ab1e-->
Pour $n = 4$, un tirage unique s'écarte de plus de trois fois la norme du gradient qu'il cherche à estimer, et certains tirages peuvent même s'annuler lorsqu'aucun épisode du lot n'a atteint le but. L'erreur est divisée par deux chaque fois que $n$ quadruple, conformément à la loi en $1/\sqrt n$ observée dans le cas minimal. Pour chaque valeur de $n$, la moyenne de cinquante tirages s'écarte d'environ autant que le prévoit un estimateur sans biais, si bien que le test ne décèle aucun biais ; l'exercice :exref:`ex_policy-gradient-testing-unbiasedness` pousse la vérification sur un nombre bien plus élevé de tirages, où le moindre biais deviendrait visible.

<!--en:f82d046d-->
### Plateaux et convergence

<!--en:6430a96e-->
L'objectif n'est pas concave en $\theta$. Dès le cas minimal, $J = p$ est une fonction logistique de $\theta_1 - \theta_2$, plate à ses deux extrémités. Sur une fonction non concave, une montée de gradient peut en général s'immobiliser en un mauvais point stationnaire. Pour une politique softmax tabulaire, il n'en est rien : il n'existe aucun point stationnaire sous-optimal, et la montée de gradient exacte avec un pas suffisamment petit converge vers une politique optimale dès lors que la distribution initiale attribue une probabilité strictement positive à chaque état :cite:`Agarwal.Kakade.Lee.ea.2021,Mei.Xiao.Szepesvari.ea.2020`. La convergence peut néanmoins se révéler très lente. Là où la meilleure action en un état possède une faible probabilité, le gradient par rapport à sa préférence comporte cette probabilité en facteur : la montée rampe alors le long d'un plateau, et il existe des MDP sur lesquels la montée de gradient exacte en paramétrage softmax requiert un nombre d'itérations exponentiel en le nombre d'états :cite:`Li.Wei.Chi.ea.2021`.

<!--en:ad72a7f9-->
Des mises à jour échantillonnées à taille du pas fixe ajoutent un second risque. Quelques lots chanceux peuvent rendre la politique quasi déterministe sur une action médiocre dans un état donné ; le gradient susceptible de corriger ce choix devient alors minuscule, et l'exécution reste bloquée sur cette décision pendant très longtemps :cite:`Mei.Dai.Xiao.ea.2021`. Sur le lac calme, nos douze exécutions ont toutes terminé à quelques centièmes du plafond ; sur la glace glissante, la même recette se stabilise à des niveaux très variables d'une graine à l'autre, parfois loin sous l'optimum, et l'exercice :exref:`ex_policy-gradient-softmax-plateaus` en analyse la cause.

<!--en:d8e2142c-->
Nous savons désormais améliorer une politique à partir de ses seuls épisodes et de leurs récompenses, sans modèle de transition, sans expert et sans table de valeurs ; et sur la tâche du vérificateur, cette même mise à jour épouse déjà la forme du post-entraînement d'un modèle de langage : une réponse complète constitue une trajectoire dont la récompense tombe à la fin. L'estimation est juste en moyenne, mais au niveau de la politique témoin, avec quatre épisodes par lot, un tirage isolé présente une erreur supérieure à trois fois la norme du gradient, tandis que chaque épisode échoué n'apporte aucune information. La :numref:`sec_baselines` examine quelle part de ce bruit peut être éliminée sans déplacer la moyenne.

<!--en:30ac03ff-->
## Résumé

<!--en:9ebc28cf-->
Les méthodes de gradient de politique améliorent directement une politique paramétrée $\pi_\theta$ par montée de gradient sur son retour espéré $J(\theta)$. L'astuce de la dérivée logarithmique exprime $\nabla_\theta J$ comme la moyenne, sur les propres trajectoires de la politique, du produit entre le retour et le score de la trajectoire ; le noyau de transition s'éliminant du score, le gradient peut être estimé à partir d'épisodes échantillonnés sans aucun modèle de l'environnement. REINFORCE pondère le score de chaque action par le retour de son épisode, ce qui revient à la mise à jour du clonage de comportement où les retours remplacent les poids unitaires. Sur la tâche du vérificateur comme sur le lac calme, cette estimation coïncide en moyenne avec le gradient exact, mais sur le lac un petit lot s'écarte de plusieurs fois la norme du gradient, et l'erreur ne décroît qu'en $1/\sqrt n$. Le théorème du gradient de politique montre que les récompenses perçues avant une action n'ajoutent que du bruit ; chaque mise à jour requiert un nouveau lot tiré selon la politique courante.

<!--en:2294243a-->
## Exercices

<!--en:87bbf6a5-->
1. **Dynamique dépendant des paramètres.** Le calcul de la
   :numref:`subsec_pg-cancellation` suppose que les probabilités de
   transition ne dépendent pas de $\theta$. Un système de recommandation viole cette
   hypothèse lorsque les utilisateurs à qui un article est présenté plus souvent cliquent moins dessus.
    1. Supposons que la dynamique soit $P_\theta(s_{t+1} \mid s_t, a_t)$. Reprenez
       le calcul de $\nabla_\theta \log P(\tau; \theta)$ et explicitez le
       terme qui ne s'annule plus. Que devrait connaître l'agent pour
       pouvoir le calculer ?
    1. Dans un modèle à un seul pas, le système de recommandation affiche l'article 1 avec probabilité
       $\pi_\theta(1) = \sigma(\theta)$ et l'article 0 sinon, où $\sigma$
       désigne la fonction logistique. Lorsque l'article 1 est affiché, l'utilisateur clique avec probabilité
       $1 - \sigma(\theta)$, l'article 0 ne reçoit jamais de clic et un clic rapporte une
       récompense de $1$. Calculez $J(\theta)$ et $\mathrm{d}J/\mathrm{d}\theta$.
       Comparez cette dérivée à l'espérance de l'estimateur REINFORCE de
       l':eqref:`eq_reinforce`, qui omet ce terme supplémentaire. Vers quelle valeur converge la
       montée de gradient ordinaire avec chacune de ces deux expressions ?
   :exlabel:`ex_policy-gradient-parameter-dependent-dynamics`

<!--en:a1353787-->
1. [code] **Récompenses éparses.** Le cas minimal étudié dans le texte comporte un état,
   deux actions, une récompense de $1$ pour l'action 1 et de $0$ pour l'action 2, avec
   $p = \pi_\theta(1)$ ; un estimateur fondé sur un unique échantillon possède un écart-type égal à
   $\sqrt{(1-p)/p}$ fois sa moyenne. Sur le lac, la quantité analogue est la
   probabilité $p_0 \approx 0.014$ qu'un épisode sous la politique uniforme
   atteigne le but, que la :numref:`subsec_vi_slippery_ice` calcule par
   évaluation de politique pour $\gamma = 1$.
    1. Un lot sans aucune réussite fournit une estimation nulle, et `policy_step`
       laisse alors la table nulle inchangée, de sorte que la politique demeure uniforme
       jusqu'à la première réussite. Quelle loi de probabilité suit le nombre de
       mises à jour effectuées jusqu'à la première estimation non nulle incluse, et
       quelle est sa moyenne pour des lots de 16 épisodes ? Relevez ce nombre sur
       chacune des douze exécutions d'entraînement et comparez-le à la prédiction théorique
       ainsi qu'au départ plat de la courbe d'entraînement.
    1. Montrez que la moyenne de $n$ estimations indépendantes à un échantillon a pour
       écart-type $\sqrt{(1-p)/(np)}$ fois sa moyenne. Combien
       d'épisodes par lot rendraient l'écart-type égal à la
       moyenne en $p = p_0$ ? Comment évolue cette réponse à mesure que l'entraînement accroît la
       probabilité de réussite ?
   :exlabel:`ex_policy-gradient-sparse-rewards`

<!--en:294f3897-->
1. [code] **Le théorème sous forme tabulaire.** ● Pour une politique softmax tabulaire,
   notons $\rho_\gamma(s) = \sum_{t \geq 0} \gamma^t d^{\pi_\theta}_t(s)$
   le nombre actualisé de visites en $s$, de sorte que
   $d^{\pi_\theta}_\gamma = (1 - \gamma)\rho_\gamma$ dans l':eqref:`eq_pg_theorem`.
    1. Combinez la forme en occupation d'états de l':eqref:`eq_pg_theorem` avec
       l':eqref:`eq_softmax_score` pour montrer que
       $$\frac{\partial J}{\partial \theta_{s,a'}} = \rho_\gamma(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big).$$
    1. D'après la question b de l'exercice :exref:`ex_value-iter-linear-system` de la
       :numref:`sec_valueiter`, $\rho_\gamma^\top$ est la ligne de
       $(I - \gamma P_{\pi_\theta})^{-1}$ correspondant à $s_0$. Calculez
       $\rho_\gamma$, $V^{\pi_\theta}$ et $Q^{\pi_\theta}$ aux paramètres
       de `probe` par résolutions de systèmes linéaires à partir de `mdp.P` et `mdp.r`, assemblez la
       formule ci-dessus et comparez le résultat obtenu à `g_exact`.
    1. Sur glace glissante, une commande $a$ déplace l'agent dans la direction $a$ ou dans
       l'une des deux directions perpendiculaires avec probabilité $1/3$ chacune. Montrez
       que, sous la politique uniforme, les deux cartes induisent la même chaîne de Markov, donc
       les mêmes vecteurs $\rho_\gamma$ et $V$, et que la table $Q(s, a)$ du cas glissant
       vérifie $Q_\textrm{slip}(s,a) - V(s) =
       -\tfrac{1}{3}\big(Q_\textrm{calm}(s, \bar a) - V(s)\big)$, où
       $\bar a$ désigne la commande opposée à $a$. Déduisez-en que la norme du gradient
       exact en $\theta = 0$ est trois fois plus petite sur glace glissante, et
       vérifiez-le à l'aide de `policy_objective` sur les deux tables de transition.
   :exlabel:`ex_policy-gradient-theorem-table`

<!--en:695b3000-->
1. [code] **Réutiliser un même lot.** ● Modifiez `train_reinforce_tabular` afin d'appeler
   `policy_step` $k$ fois de suite sur chaque lot sans aucune correction, pour
   $k \in \{1, 2, 5, 20\}$. Notons $\theta_\textrm{old}$ les paramètres
   ayant servi à collecter le lot.
    1. Sur le lac calme, enregistrez le retour moyen du lot ainsi que, après le
       $k$-ième pas, la moyenne et le maximum sur le lot du rapport
       $\pi_\theta(a_t \mid s_t) / \pi_{\theta_\textrm{old}}(a_t \mid s_t)$ ;
       `log_prob_np` permet d'évaluer les deux politiques. Combien de pas d'environnement
       faut-il pour chaque valeur de $k$ avant que le retour moyen par lot n'atteigne $0.7$, et
       jusqu'à quelle valeur croît ce rapport ?
    1. Lorsque $k$ augmente, les itérations s'approchent d'un maximiseur de l'objectif de substitution
       $\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ sur le lot fixé, où
       $w_t$ est le retour de l'épisode contenant le pas $t$. Déterminez sous forme de
       solution analytique la politique tabulaire qui maximise cet objectif, et utilisez-la pour expliquer le
       résultat de la partie a.
    1. Comparez $k = 1$ et $k = 20$ sur la carte glissante
       (`is_slippery=True`) au moyen de la valeur finale $J(\theta)$, calculée par
       l':eqref:`eq_pg_exact_objective` à partir de la table de transition glissante.
       Chaque exécution ne prend que quelques secondes. Expliquez la différence par rapport au
       lac calme à l'aide de la solution analytique obtenue à la partie b.
   :exlabel:`ex_policy-gradient-breaking-policy-rule-purpose`

<!--en:1c0a1669-->
1. [code] **Tester l'absence de biais.** ● Le test sur cinquante tirages présenté dans le texte
   ne peut déceler un biais inférieur au bruit d'échantillonnage de cinquante tirages. Un test plus fin
   fait la moyenne de $M$ estimations : pour un estimateur sans biais, l'erreur de cette
   moyenne continue de décroître indéfiniment lorsque $M$ augmente, tandis que pour un estimateur biaisé elle se stabilise
   au niveau du biais.
    1. Aux paramètres de `probe`, tirez $M = 25{,}600$ estimations avec
       `reinforce_estimate` pour $n = 1$. Tracez l'erreur de la moyenne
       cumulée rapportée à $\|$`g_exact`$\|$ en fonction de $M$ en échelle
       logarithmique sur les deux axes. Expliquez la pente de la courbe obtenue.
    1. Répétez la mesure avec un environnement reconstruit en abaissant
       `max_episode_steps` à $20$ puis à $10$, transmis à
       `reinforce_estimate`, de sorte que `rollout` interrompe certains épisodes par
       troncature. À quel palier se stabilise chacune des courbes ? De quel objectif
       ces estimations tronquées constituent-elles des estimateurs sans biais du gradient ?
   :exlabel:`ex_policy-gradient-testing-unbiasedness`

<!--en:3ea06591-->
1. **Plateaux du softmax.** ● Considérons un unique état muni de deux actions,
   de récompenses respectives $1$ et $0$, et de préférences initiales $\theta = (0, L)$ avec
   $L > 0$, de sorte que la meilleure action démarre avec probabilité
   $1/(1 + e^L)$. C'est le plateau décrit dans la :numref:`subsec_pg-nonconcavity`
   sous sa forme la plus élémentaire.
    1. Montrez que $J$ ne dépend de $\theta$ qu'à travers la différence
       $x = \theta_1 - \theta_2$, selon $J = \sigma(x)$ où $\sigma$ désigne la fonction
       logistique. Déduisez-en que $J$ n'est pas concave.
    1. Montrez qu'un pas de montée de gradient ordinaire de taille du pas $\eta$
       accroît $x$ de $2\eta\, \sigma(x)(1 - \sigma(x))$. En approchant cette récurrence par
       une équation différentielle, montrez qu'atteindre
       $\pi_\theta(1) = 1/2$ depuis $x = -L$ demande environ $e^L / (2\eta)$
       pas lorsque $L$ est grand.
    1. Alimenté par ces mêmes gradients exacts, Adam déplace chaque coordonnée d'environ
       son taux d'apprentissage $\eta$ par pas tant que le signe du gradient
       reste constant. Estimez le nombre de pas dont il a besoin et comparez-le
       au résultat de la partie b pour $L = 10$ et $\eta = 0.1$. Que suggère
       cette comparaison quant au choix d'Adam dans `Policy.tabular` ?
    1. [code] Exécutez `train_reinforce_tabular` pendant 1024 mises à jour sur la
       carte glissante avec plusieurs graines et calculez le score final $J(\theta)$
       au moyen de l':eqref:`eq_pg_exact_objective`. Dans quels états la politique
       finale d'une exécution restée nettement sous $V^*(s_0)$ est-elle quasi
       déterministe, et sur quelles actions ? Calculez $\|\nabla_\theta J\|$
       en ce point final ainsi qu'au départ uniforme. Le paramètre final $\theta$ est-il un point
       stationnaire ? Lancez une montée de gradient exacte depuis ce point et depuis $\theta = 0$, puis
       reliez vos observations aux parties b et c.
   :exlabel:`ex_policy-gradient-softmax-plateaus`

<!--en:04ec64f2-->
1. [code] **Le facteur d'actualisation omis.** ●● De nombreuses implémentations omettent le
   facteur $\gamma^t$ dans la forme par trajectoires de l':eqref:`eq_pg_theorem`,
   ce qui conduit au champ de mise à jour

   $$F(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big].$$

   :citet:`Nota.Thomas.2020` démontrent que $F$ n'est pas nécessairement le gradient d'une
   fonction quelconque, et construisent un MDP sur lequel des mises à jour exactes suivant $F$
   conduisent vers la pire politique possible. Les questions ci-dessous vérifient
   le premier constat sur FrozenLake, puis construisent un petit MDP dans lequel
   un pas suivant $F$ fait diminuer $J$, point de départ du second résultat.
    1. En suivant la question a de l'exercice :exref:`ex_policy-gradient-theorem-table`, montrez
       que

       $$F_{s,a'}(\theta) = \rho_1(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big),$$

       où $\rho_1(s) = \sum_{t \geq 0} \Pr(s_t = s,\ t < T)$ désigne le
       nombre espéré de visites en $s$ avant la fin de l'épisode. Calculez
       $\rho_1$ par résolution d'un système linéaire dans lequel les lignes de la matrice de
       transition de la politique associées aux états terminaux sont mises à zéro.
    1. La matrice jacobienne d'un champ de gradient continûment différentiable est une
       hessienne et est par conséquent symétrique. Calculez la matrice jacobienne $DF$ en la
       table nulle et aux paramètres de `probe` par différentiation
       automatique, puis indiquez $\|DF - DF^\top\| / \|DF\|$ en norme de
       Frobenius. Effectuez la même vérification sur $\nabla_\theta J$ à titre de témoin.
    1. Mesurez le cosinus de l'angle entre $F$ et $\nabla_\theta J$ en ces deux mêmes
       points. Donnez une raison pratique expliquant pourquoi tant d'implémentations se contentent malgré tout
       de $F$.
    1. Montrez que $F(\theta)^\top \nabla_\theta J(\theta) \geq 0$ pour la
       politique softmax tabulaire en tout $\theta$, de sorte qu'un petit pas le long de
       $F$ ne fait jamais décroître $J$ sur FrozenLake. Construisez ensuite un petit MDP
       épisodique dans lequel un unique paramètre régit la politique en deux états
       visités successivement, ainsi qu'une valeur de $\theta$ en laquelle
       $F(\theta)\, \mathrm{d}J/\mathrm{d}\theta < 0$.
   :exlabel:`ex_policy-gradient-discount-that-implementations-drop`

<!--en:d3d8dcd9-->
[Discussions](https://d2l.discourse.group/t/36798)

<!--en:64a6a941-->
Gradient de politique et REINFORCE<br>**préférences softmax et fonction de score · astuce de la dérivée logarithmique · élimination du noyau · REINFORCE · théorème du gradient de politique · variance sous la politique courante**

<!--en:2e41d95c-->
::: {.slide title="Apprendre une politique directement à partir des retours d'épisodes"}

<!--en:b0445376-->
[Motivation et modèle mental]{.kicker}

<!--en:423fc5cc-->
- **Des poids du clonage aux poids de retour :** le clonage de comportement maximisait $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ avec $w_t = 1$ sur des données d'expert ; REINFORCE déroule $\pi_\theta$ elle-même et pose $w_t = R(\tau)$.

<!--en:74d22bcc-->
- **Le résultat de Williams (1992) :** pondérer le score $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ de chaque action échantillonnée par $R(\tau)$ fournit un gradient stochastique sans biais de $J(\theta) = \mathbb{E}[R(\tau)]$.

<!--en:81b6237c-->
::: {.slide title="Préférences softmax et fonction de score"}

<!--en:8507060c-->
[Différentier une politique stochastique]{.kicker}

<!--en:e2aebfbd-->
Comme une politique déterministe en $\mathrm{argmax}$ a un gradient nul presque partout et saute de façon discontinue, les méthodes de gradient de politique paramètrent une politique stochastique régulière $\pi_\theta(a \mid s)$ :

<!--en:99fa7700-->
- **Le vecteur de score $\nabla_\theta \log \pi_\theta(a \mid s)$ :** à l'état $s$, le gradient vaut $\mathbf{e}_a - \pi_\theta(\cdot \mid s)$, augmentant la préférence de l'action choisie de $1 - \pi_\theta(a \mid s)$ et diminuant celle de chaque autre action proportionnellement à sa probabilité courante.

<!--en:5be8ce5e-->
- **Somme par ligne nulle :** comme $\sum_{a'} (\mathbf{1}(a' = a) - \pi_\theta(a' \mid s)) = 0$, le score est orthogonal aux translations constantes d'une ligne.

<!--en:fd7a3d0e-->
::: {.slide title="Le cas minimal : des récompenses rares entraînent une forte variance"}

<!--en:627804ee-->
[Biais et variance d'un estimateur à un seul état]{.kicker}

<!--en:d061d047-->
- **Sans biais mais très dispersé :** avec probabilité $p$, l'action $1$ renvoie l'estimation $1 - p$ ; avec probabilité $1 - p$, l'action $2$ renvoie $0$.

<!--en:944a00b9-->
- **Écart-type relatif $\sqrt{(1 - p)/p}$ :** pour $p \approx 0.014$ sur FrozenLake, le bruit sur un seul épisode atteint $8.4\times$ le vrai gradient.

<!--en:b8602f4a-->
::: {.slide title="Probabilités de trajectoires et astuce de la dérivée logarithmique"}

<!--en:deb34594-->
[Différentier à travers une espérance]{.kicker}

<!--en:385fdd82-->
- **Astuce de la dérivée logarithmique ($\nabla_\theta P = P\,\nabla_\theta \log P$) :** multiplier et diviser par $P(\tau; \theta)$ transforme $\nabla_\theta \sum_\tau P(\tau; \theta)R(\tau)$ en une espérance échantillonnable $\mathbb{E}_{\tau \sim P}[R(\tau)\,\nabla_\theta \log P(\tau; \theta)]$.

<!--en:fe8778b4-->
::: {.slide title="Pourquoi le noyau de transition inconnu s'élimine"}

<!--en:e351748a-->
[Élimination sans modèle]{.kicker}

<!--en:b242f332-->
Prendre le logarithme du produit de trajectoire $P(\tau; \theta)$ le transforme en une somme où seuls les termes de la politique dépendent de $\theta$ :

<!--en:de9d12e3-->
- **Estimation du gradient sans modèle :** la dynamique de l'environnement $P(s_{t+1} \mid s_t, a_t)$ régit quelles trajectoires sont échantillonnées, mais ses dérivées par rapport à $\theta$ sont identiquement nulles.

<!--en:2024699c-->
::: {.slide title="L'estimateur REINFORCE et son intuition géométrique"}

<!--en:d8cf329d-->
[Gradient de politique de Monte-Carlo]{.kicker}

<!--en:c44ab3eb-->
Faire la moyenne de $R(\tau)\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ sur $n$ trajectoires échantillonnées $\tau_1, \ldots, \tau_n$ donne l'estimateur **REINFORCE** de Williams :

<!--en:f69a7b68-->
- **Illustration gaussienne en 1 pas :** pour $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$, la fonction de score vaut $\partial_\mu \log \pi_\theta(a) = a - \mu$.

<!--en:088f8b7c-->
- **Attraction pondérée par la récompense :** chaque action échantillonnée $a_i$ attire $\mu$ vers $a_i$ proportionnellement à $R(a_i)$, déplaçant $\mu$ de $0$ à $0.32$ en 12 échantillons (gradient exact : $0.52$).

<!--en:15c2166b-->
::: {.slide title="REINFORCE sur la tâche du vérificateur"}

<!--en:140a50c6-->
[Post-entraînement en un pas d'un modèle de langage]{.kicker}

<!--en:e34f39a5-->
Sur `VerifierTask` (4 instructions, 9 réponses), une trajectoire est une unique réponse $y \sim \pi_\theta(\cdot \mid x)$, et `verifier_step` fait la moyenne de $K$ scores pondérés par la récompense $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$ par instruction :

<!--en:5c9eac0b-->
- **Point d'ancrage de pondération flexible :** passer `weighting = lambda r: r` exécute REINFORCE standard ; dans §{sec_baselines}, passer des récompenses standardisées par groupe transforme exactement cette même fonction en GRPO.

<!--en:7c97a577-->
::: {.slide title="Vérifier l'absence de biais sur la tâche du vérificateur"}

<!--en:b8503742-->
[Estimations échantillonnées face au gradient exact à neuf termes]{.kicker}

<!--en:d781f7f7-->
Comparer $10{,}000$ estimations indépendantes par groupes de taille $K = 16$ au gradient exact à 9 termes $\nabla_{\theta_x} J_x = \sum_y \pi_\theta(y \mid x)r(x, y)(\mathbf{e}_y - \pi_\theta(\cdot \mid x))$ confirme la formule théorique de la variance :

<!--en:a1a57a15-->
- **Accord exact avec $\sqrt{(1-p)/(Kp)}$ :** pour $p \approx 1/8$ et $K = 16$, l'estimation d'un groupe présente une erreur relative en moyenne quadratique de $\sqrt{7 / 16} = 0.66$, et moyenner $M$ groupes réduit l'erreur environ comme $0.66/\sqrt{M}$ (une moyenne isolée pouvant monter jusqu'au double environ), sans plancher de biais.

<!--en:a534dee4-->
- **Gradient nul sur les instructions insolubles :** sur `8*8` et `9*9` ($r = 0$ pour toutes les candidates), $100\%$ des groupes produisent $\hat{u} = \mathbf{0}$.

<!--en:44ba988c-->
::: {.slide title="Implémenter REINFORCE épisodique sur FrozenLake"}

<!--en:deaa8662-->
[Traitement par lots des trajectoires et perte de substitution]{.kicker}

<!--en:a86d8671-->
`train_reinforce_tabular` collecte $n = 16$ épisodes complets dans un `Batch` plat, répète le retour $R(\tau_i)$ de chaque épisode sur ses pas via `batch.per_step(R)` et appelle `d2l.policy_step` :

<!--en:4ba31ea3-->
- **Pourquoi commencer sur glace calme :** au départ uniforme, la glace glissante atténue d'un facteur $1/3$ le contrôle directionnel de chaque action, réduisant $\|\nabla_\theta J\|$ d'un tiers et exigeant des lots $9\times$ plus grands à rapport signal sur bruit égal.

<!--en:127fa4ff-->
::: {.slide title="Courbes d'entraînement et grille de la politique apprise" layout="tight"}

<!--en:b47186a7-->
[D'une exploration plate à un plus court chemin déterministe]{.kicker}

<!--en:4408ef86-->
L'entraînement sur 12 graines de `Policy.tabular(16, 4)` pendant 256 mises à jour sur FrozenLake calme fait apparaître la courbe en S caractéristique de l'apprentissage par gradient de politique :

<!--en:bab91dd8-->
- **Sortie du plateau initial :** les premiers lots échouent presque tous ($\hat{u} = \mathbf{0}$) ; dès qu'un lot atteint le but, Adam renforce ces 6 actions et verrouille la politique sur l'un des plus courts chemins en 6 coups ($\gamma^5 \approx 0.774$).

<!--en:148f264f-->
::: {.slide title="Le théorème du gradient de politique"}

<!--en:854a8a69-->
[Causalité et occupation d'états actualisée]{.kicker}

<!--en:e6c17e94-->
- **Annulation par causalité :** les récompenses passées $r_{<t}$ sont figées en $s_t$ tandis que $\mathbb{E}_{a_t}[\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$.

<!--en:343ca8de-->
- **Pondération par occupation d'états :** pondère les mises à jour en $s$ par $d_\gamma^{\pi_\theta}(s) = (1-\gamma)\sum_{t \geq 0} \gamma^t \Pr(s_t = s)$.

<!--en:c1e56a51-->
::: {.slide title="Coût en échantillons de la collecte sous la politique courante"}

<!--en:ffe7c45f-->
[Pourquoi REINFORCE exige de nouveaux épisodes à chaque pas]{.kicker}

<!--en:c64ff3a7-->
Comme l'espérance $\mathbb{E}_{\tau \sim P(\cdot; \theta)}$ est prise sous les paramètres *courants* $\theta$, les anciennes trajectoires deviennent caduques dès la première mise à jour des paramètres :

<!--en:61eb1b37-->
- **Surcoût d'échantillonnage sous la politique courante :** atteindre un retour de lot de $0.70$ demande une médiane de $32$ mises à jour ($4{,}313$ pas), et 256 mises à jour consomment $\approx 27{,}000$ pas, contre $\approx 3{,}500$ pas pour le Q-learning hors politique sur le même lac calme.

<!--en:6476c0b5-->
::: {.slide title="Gradient de politique exact par résolution linéaire différentiable"}

<!--en:69cbf500-->
[Référence de vérité terrain sur FrozenLake]{.kicker}

<!--en:581a899e-->
Comme $J(\theta) = V^{\pi_\theta}(s_0) = [(I - \gamma P_{\pi_\theta})^{-1}r_{\pi_\theta}]_{s_0}$ est une fonction rationnelle régulière de $\theta$, il est possible de différentier à travers `linalg.solve` pour obtenir le gradient exact $\nabla_\theta J(\theta)$ :

<!--en:0a770f6d-->
- **Politique témoin figée :** après 16 mises à jour de la graine 3, la politique témoin atteint $J(\theta) = 0.313$ (environ à mi-chemin entre $0.008$ pour la politique uniforme et le plafond de $0.774$), offrant un point de référence pour mesurer le bruit de l'estimateur.

<!--en:d8a526b8-->
::: {.slide title="Mesurer la variance de REINFORCE face au gradient exact"}

<!--en:0d4983c6-->
[La loi d'échelle en 1/sqrt(n)]{.kicker}

<!--en:b436f8f8-->
Tirer 50 estimations indépendantes par lots REINFORCE autour de la politique témoin figée pour des tailles du lot $n \in \{4, 16, 64\}$ quantifie le bruit élevé de la pondération par le retour brut :

<!--en:da96fc11-->
- **Près de quatre longueurs de gradient de bruit pour $n = 4$ :** un tirage isolé de 4 épisodes manque $\nabla_\theta J$ de **$3.85\times$ la norme du gradient** (et $3/50$ lots sont identiquement nuls) ; quadrupler $n$ divise environ l'erreur par deux ($3.85 \to 1.78 \to 0.96$), tandis que la moyenne sur 50 tirages suit la loi en $\textrm{one}/\sqrt{50}$, confirmant l'absence de biais.

<!--en:98fdb748-->
::: {.slide title="Non-concavité, plateaux du softmax et verrouillage prématuré"}

<!--en:7507dbc1-->
[Paysage d'optimisation des gradients de politique]{.kicker}

<!--en:6671bdc4-->
Bien que $J(\theta)$ ne soit pas concave en $\theta$ (dès 1 état et 2 actions, $J(\theta) = \sigma(\theta_1 - \theta_2)$ présente des queues de sigmoïde plates), le gradient de politique softmax tabulaire jouit d'une géométrie globale favorable assortie de réserves pratiques :

<!--en:52c16c49-->
- **Absence de points stationnaires sous-optimaux (Agarwal et al., 2021 ; Mei et al., 2020) :** lorsque $\mu_0(s) > 0$ partout, la montée de gradient softmax tabulaire exacte converge globalement vers $\pi^*$.

<!--en:c9dd684f-->
- **Disparition du gradient sur les actions optimales rares (Li et al., 2021) :** comme $\partial_{\theta_{s,a}} J \propto \pi_\theta(a \mid s)$, si l'action optimale $a^*$ a une probabilité infime $\pi_\theta(a^* \mid s) \ll 1$, la SGD ordinaire rampe sur un plateau exponentiel (ce qu'atténue la normalisation par le moment d'ordre deux d'Adam).

<!--en:4f000344-->
- **Verrouillage prématuré sous le bruit (Mei et al., 2021) :** de grands pas bruités peuvent rendre $\pi_\theta(\cdot \mid s)$ quasi déterministe sur une action sous-optimale avant que suffisamment d'échantillons n'arrivent pour inverser la tendance.

<!--en:120a0d51-->
::: {.slide title="Vérification des acquis : gradients de politique et REINFORCE"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:bd583f31-->
Vérifier la maîtrise de la fonction de score, de l'élimination par dérivée logarithmique et de la réduction d'échelle de la variance :

<!--en:8e494dc7-->
1. **Une unique trajectoire gagnante :** sous la politique uniforme ($\pi_\theta(a \mid s) = 1/4$) avec une taille du lot $n = 16$, supposons que 15 épisodes tombent dans un trou ($R = 0$) et que 1 épisode atteigne le but en 6 pas ($R = \gamma^5 \approx 0.774$). Quel est le vecteur de mise à jour REINFORCE $\hat{u}$ en chacun des 6 états visités ?

<!--en:021e2b8c-->
2. **Propriété sans modèle :** par où les probabilités de transition $P(s_{t+1} \mid s_t, a_t)$ interviennent-elles dans $\nabla_\theta J(\theta)$ si elles disparaissent de $\nabla_\theta \log P(\tau; \theta)$ ?

<!--en:2741072b-->
3. **Passage à l'échelle de la taille du lot :** sur la politique témoin figée, un lot de $n = 4$ épisodes présente une erreur relative en moyenne quadratique de $3.85$. Combien d'épisodes par lot environ faut-il pour abaisser l'erreur relative d'un lot isolé sous $0.50$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:d09d7faa-->
1. Seul l'unique épisode réussi contribue : en chacun de ses 6 états visités, $\hat{u}_s = \frac{\gamma^5}{16}(\mathbf{e}_{a_t} - \frac{1}{4}\mathbf{1})$, soit $+0.0363$ sur l'action choisie et $-0.0121$ sur chacune des trois autres actions.

<!--en:e14650cc-->
2. $P(s_{t+1} \mid s_t, a_t)$ détermine la distribution d'échantillonnage $P(\tau; \theta)$ sous laquelle est prise l'espérance $\mathbb{E}_{\tau \sim P(\cdot; \theta)}[\cdots]$, échantillonnage qu'exécute directement le simulateur de l'environnement.

<!--en:e3fd949f-->
3. Comme l'erreur en moyenne quadratique décroît en $1/\sqrt{n}$, il faut $n \approx 4 \times (3.85 / 0.50)^2 \approx 4 \times 59.3 \approx 237$ épisodes par lot, ce qui motive la réduction de variance par lignes de base dans §{sec_baselines}.

<!--en:42735f67-->
::: {.slide title="Résumé : fondements du gradient de politique"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:207d291d-->
| Concept | Formule mathématique | Rôle et enseignement pratique |

<!--en:79184098-->
| **Fonction de score softmax** | $\nabla_{\theta_s} \log \pi_\theta(a \mid s) = \mathbf{e}_a - \pi_\theta(\cdot \mid s)$ | Vecteur de somme nulle qui renforce l'action choisie $a$ et réduit les autres |

<!--en:966f2914-->
| **Astuce de la dérivée logarithmique** | $\nabla_\theta P(\tau; \theta) = P(\tau; \theta)\,\nabla_\theta \log P(\tau; \theta)$ | Transforme le gradient d'une espérance en l'espérance d'un score |

<!--en:dabb4fd1-->
| **Élimination du noyau** | $\nabla_\theta \log P(\tau; \theta) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ | Élimine de l'estimateur du gradient la dynamique inconnue $P(s' \mid s, a)$ |

<!--en:c2aae91d-->
| **Estimateur REINFORCE** | $\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i)\sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$ | Gradient de Monte-Carlo sans biais sous la politique courante ; forte variance ($O(1/\sqrt{n})$) |

<!--en:1222f89c-->
| **Théorème du gradient de politique** | $\nabla_\theta J = \mathbb{E}_\tau[\sum_{t \geq 0} \gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t) Q^{\pi_\theta}(s_t, a_t)]$ | Démontre que les récompenses passées $r_{<t}$ ont un produit espéré nul avec le score au pas $t$ |
