<!--en:d448a3cd-->
# Exploration

<!--en:0fc3f14f-->
Retourner dans un restaurant apprécié garantit un bon repas ; en essayer un nouveau peut réserver une meilleure surprise comme une déception, mais s'en tenir indéfiniment à son adresse favorite interdit à jamais de le savoir. La même question se pose chaque fois que nous devons choisir de façon répétée entre plusieurs options dont la valeur ne se révèle qu'à l'usage : à quelle fréquence faut-il tenter la nouveauté, et à quel moment peut-on s'arrêter ?

<!--en:24e1ffeb-->
William Thompson a formulé ce problème dès 1933 en médecine : lequel de deux traitements administrer au patient suivant au vu des résultats observés chez les patients précédents :cite:`Thompson.1933` ? Herbert Robbins l'a reformulé en 1952 comme un problème d'échantillonnage répété dans deux populations en choisissant à chaque étape laquelle sonder :cite:`Robbins.1952`. Le problème a bientôt pris le nom de *bandit à deux bras*, par allusion à la machine à sous appelée bandit manchot ; au-delà de deux options, on parle de *bandit manchot* (multi-armed bandit) à plusieurs bras. En 1985, Tze Leung Lai et Robbins ont démontré que le coût de cet apprentissage croît nécessairement avec le nombre d'essais, mais qu'il peut être maintenu aussi bas que le logarithme de ce nombre :cite:`Lai.Robbins.1985`.

<!--en:3150b4cd-->
Le Q-learning de la :numref:`sec_qlearning` s'est heurté à la même question et y a répondu de manière rudimentaire. Comme il n'apprenait que les entrées de sa table qu'il essayait effectivement, pour continuer de tester des commandes mal notées par sa table, il agissait au hasard avec probabilité $\epsilon$. Cette règle a un coût manifeste : contrainte d'agir aléatoirement un pas sur vingt, la politique optimale sur le lac glissant ne réussit plus qu'environ 54 % du temps au lieu de 73 %. Est-ce le bon dosage d'essais ? Une autre règle pourrait-elle apprendre autant tout en perdant moins ?

<!--en:44da0725-->
La question ressurgit pour les modèles de langage entraînés à l'aide d'un vérificateur. Le modèle échantillonne plusieurs réponses à une instruction (prompt), un vérificateur les note, et le modèle évolue vers les réponses les mieux notées. Si toutes les réponses obtiennent le même score, aucune direction d'amélioration ne se dégage, et l'aléa propre au modèle demeure sa seule chance de découvrir une meilleure réponse.

<!--en:46c260f0-->
Nous étudions d'abord ce compromis sur un problème à un seul état, le bandit, où son coût se mesure exactement. Nous revenons ensuite aux processus de décision markoviens, où l'essai d'une paire inexplorée peut exiger tout un enchaînement d'actions, avant de conclure sur la tâche du vérificateur de la :numref:`sec_mdp`.

<!--en:ea434966-->
## Le bandit manchot

<!--en:9892452c-->
Un bandit est un processus de décision markovien réduit à un seul état. À chaque tour, l'agent actionne l'un des bras disponibles et reçoit une récompense aléatoire. Rien de ce qu'il fait ne modifie la suite et aucune récompense n'est différée, si bien qu'une seule question subsiste : quel est le meilleur bras ? L'agent ne peut y répondre qu'en tirant des bras, et chaque tirage d'un bras sous-optimal est un tirage qui n'a pas été consacré au meilleur.

<!--en:1c89abee-->
### Bras et regret

<!--en:a18a1bb2-->
Nous considérons dix bras à récompenses de Bernoulli : le bras $a$ rapporte $1$ avec probabilité $\mu_a$ et $0$ sinon. Le meilleur bras, le troisième, vérifie $\mu^* = \max_a \mu_a = 0.90$ ; le deuxième meilleur est à $0.60$. L'agent ignore les $\mu_a$. Après $n(a)$ tirages du bras $a$, il connaît sa moyenne empirique $\hat\mu(a)$, c'est-à-dire la fraction de ces tirages ayant rapporté $1$. Une *règle de bandit* associe à ces décomptes le prochain bras à tirer. La fonction `bandit_run` exécute une règle pendant `num_pulls` tours en tirant tout l'aléa du générateur `rng` ; elle tient à jour les compteurs `wins` et `count` de chaque bras et les transmet à la règle :

<!--en:33d84b8f-->
La fonction enregistre le manque à gagner de chaque tirage plutôt que sa récompense brute. Un taux de réussite indique la qualité d'une politique ; pour un algorithme d'apprentissage, nous voulons mesurer ce qu'a coûté l'apprentissage. Le tirage du bras $a_u$ au tour $u$ accuse en espérance un déficit de $\mu^* - \mu_{a_u}$ par rapport au meilleur bras, et le *regret* après $t$ tirages cumule ces écarts :

<!--en:d67387d9-->
La seconde écriture regroupe les tirages par bras : l'écart $\Delta_a$ de chaque bras multiplié par son nombre de tirages $n_t(a)$. Le regret mesure ce que perd l'agent face à un oracle qui aurait connu le meilleur bras dès le départ. Une règle qui s'en tiendrait définitivement à un bras de moyenne $0.50$ perdrait $0.40$ par tirage, soit $800$ après $2000$ tirages, avec un regret croissant linéairement en $t$. Si le regret d'une règle croît plus lentement que $t$, cela signifie qu'elle tire les bras sous-optimaux de plus en plus rarement et que son regret moyen par tirage tend vers zéro.

<!--en:534e3c3d-->
### Règles gloutonne et epsilon-gloutonne

<!--en:a4b29c7a-->
La règle de la :numref:`sec_qlearning` s'applique ici sans changement. `d2l.epsilon_greedy(q, epsilon, rng)` reçoit une ligne d'estimations de valeur, ici les dix moyennes empiriques. Avec probabilité $\epsilon$, elle choisit un bras uniformément au hasard ; sinon, elle retient le bras présentant la plus grande estimation en départageant les ex æquo au hasard. Un bras qui n'a jamais été tiré a pour moyenne empirique $0$. Lorsque $\epsilon = 0$, la règle est *gloutonne*. Un $\epsilon$ fixe continue d'explorer indéfiniment au même rythme, tandis qu'une règle *recuite* abaisse $\epsilon$ au fil du temps. Nous utilisons $\epsilon_t = \min(1, 20/t)$ au tour $t$, ce qui tire au hasard lors des vingt premiers tours puis de plus en plus rarement. Ce calendrier ne dépend que du numéro de tour, et nullement de ce que l'agent a appris.

<!--en:d8c8135c-->
Chacune de ces règles transforme une ligne d'estimations de valeur en une loi de probabilité sur les actions, comme le montre la :numref:`fig_rl_exploration` sur une ligne de quatre valeurs d'action correspondant aux quatre déplacements sur le lac. La règle gloutonne concentre toute la masse de probabilité sur la plus grande estimation, tandis que la règle $\epsilon$-gloutonne en répartit uniformément une fraction $\epsilon$ sur toutes les actions. Une troisième règle, l'*exploration de Boltzmann*, rend la probabilité de chaque action proportionnelle à $\exp(\hat Q(s, a)/\beta)$. On reconnaît le softmax de la :numref:`sec_softmax` muni d'une température $\beta$ : un grand $\beta$ se rapproche de la loi uniforme, une faible valeur de la règle gloutonne. Contrairement à la règle $\epsilon$-gloutonne, elle essaie bien plus souvent une action presque optimale qu'une action manifestement mauvaise.

<!--en:5d84e9ee-->
![Trois règles d'exploration appliquées à une même ligne de valeurs d'action, $\hat Q(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$ pour les quatre déplacements sur le lac. La règle gloutonne place toute la probabilité sur la plus grande valeur. La règle $\epsilon$-gloutonne avec $\epsilon = 0.3$ attribue $0.075$ à chaque action et le reste à la plus grande valeur. Le softmax de température $0.3$ hiérarchise les actions selon leurs valeurs.](../img/mdl-rl-exploration.svg)

<!--en:19abab2e-->
La fonction `eps_rule` convertit un calendrier $t \mapsto \epsilon_t$ en une règle de bandit qui applique `d2l.epsilon_greedy` aux moyennes empiriques. La fonction `regret_runs` exécute une règle sur vingt trajectoires indépendantes et renvoie leurs courbes de regret ; chaque exécution initialise son propre générateur à partir du numéro de flux et de l'indice d'exécution, afin que différentes règles disposent de tirages indépendants. La fonction `report` affiche la médiane et les quartiles du regret final sur l'ensemble des exécutions. Nous privilégions les médianes car quelques trajectoires atypiques suffisent à dominer une moyenne :

<!--en:7645e53f-->
La règle gloutonne obtient le pire résultat, pour une raison que l'on peut analyser exactement. Toutes les moyennes empiriques partent de $0$, de sorte que le premier tirage porte sur un bras aléatoire. S'il rapporte $0$, la moyenne de ce bras demeure à $0$ et les dix bras restent ex æquo. S'il rapporte $1$, sa moyenne devient strictement positive et le reste à jamais : un seul succès maintient la proportion de gains au-dessus de zéro tandis que tous les autres bras affichent encore $0$. La règle gloutonne tire donc des bras au hasard jusqu'à ce que l'un d'eux rapporte une récompense, puis ne tire plus jamais aucun autre bras. Lors de chacun de ces tirages aléatoires, le bras $a$ est choisi avec probabilité $1/10$ et rapporte $1$ avec probabilité $\mu_a$, si bien que la règle se fige sur le bras $a$ avec probabilité $\mu_a / \sum_b \mu_b$. Le meilleur bras ne remporte cette loterie qu'avec probabilité $0.90/4.87$, soit environ une exécution sur cinq. Une exécution qui se fige sur le bras $a$ perd $\Delta_a$ à presque chaque tirage, soit environ $2000\,\Delta_a$ au total ; le regret espéré vaut donc

<!--en:e0386834-->
Une exécution donnée subit l'une des pertes $2000\,\Delta_a$, allant de $0$ (environ une fois sur cinq) jusqu'à $1300$ ; la médiane, située autour de $800$, correspond aux exécutions figées sur un bras de moyenne $0.50$.

<!--en:5f9e3b6d-->
La règle fixe avec $\epsilon = 0.1$ identifie le meilleur bras dans presque toutes les exécutions, mais ne cesse jamais d'explorer. Un tirage aléatoire perd en moyenne l'écart moyen au meilleur bras, $0.90 - 0.487 = 0.41$, où $0.487$ est la moyenne des dix $\mu_a$. La seule exploration coûte par conséquent $0.1 \times 0.41 \approx 0.04$ par tirage, soit environ $83$ sur un regret médian de $106$, et ce coût ne s'atténue pas : le regret à $\epsilon$ fixe croît linéairement en $t$.

<!--en:bd4bcfd1-->
La règle recuite effectue environ $112$ tirages aléatoires en $2000$ tours : vingt au départ, puis environ $20 \ln(2000/20) \approx 92$ par la suite. À raison de $0.41$ chacun, ils coûtent $46$, ce qui coïncide avec son regret médian de $46$. La quasi-totalité de son regret provient de l'exploration, les tirages gloutons intermédiaires allant au meilleur bras. Comme le nombre de tirages aléatoires jusqu'au tour $t$ croît comme $20 \ln t$, il en va de même du regret : un taux $\epsilon_t$ proportionnel à $1/t$ assure un regret logarithmique. La constante multiplicative est toutefois cruciale. Si elle est trop petite, la règle cesse d'explorer avant d'avoir distingué le meilleur bras du deuxième meilleur. L'analyse menée par :citet:`Auer.CesaBianchi.Fischer.2002` garantit un regret logarithmique sur tout bandit à $m$ bras dont le plus petit écart est $\Delta_{\min}$, pour $\epsilon_t = \min(1, c\,m/(\Delta_{\min}^2 t))$ et tout $c > 5$. Sur nos dix bras où $\Delta_{\min} = 0.30$, cela représente près de trente fois notre terme $20/t$. Notre constante a été calibrée pour ces bras particuliers et n'est pas couverte par cette garantie universelle.

<!--en:ab4824c9-->
## Optimisme et échantillonnage a posteriori

<!--en:c7b5c804-->
Les règles $\epsilon$-gloutonnes explorent à l'aveugle. Un tirage aléatoire a autant de chances d'échoir au pire bras qu'au deuxième meilleur, et un bras déjà actionné cent fois a autant de chances d'être réessayé qu'un bras tiré deux fois. Une meilleure règle oriente l'exploration vers les bras dont la moyenne demeure incertaine et reste susceptible d'être la meilleure, car seuls ces tirages peuvent infléchir la décision.

<!--en:d18f73a0-->
### Bornes supérieures de confiance

<!--en:cd9d65c3-->
Une première approche repose sur l'optimisme : traiter chaque bras comme s'il était aussi bon que les données le permettent encore. Un bras jamais testé pouvant valoir n'importe quoi, il est aussitôt essayé. Un bras tiré maintes fois dispose d'une estimation précise et n'est sollicité de nouveau que si cette estimation est élevée. La règle de *borne supérieure de confiance* (UCB) ajoute à chaque moyenne empirique un bonus mesurant son incertitude, puis actionne le bras qui maximise cette somme :cite:`Auer.CesaBianchi.Fischer.2002` :

<!--en:fa4ee9b1-->
Ce bonus d'exploration décroît en $1/\sqrt{n(a)}$, vitesse à laquelle diminue l'erreur d'estimation d'une moyenne de $n(a)$ récompenses, et croît lentement avec $t$ tant que le bras $a$ reste délaissé, de sorte qu'aucun bras n'est jamais abandonné définitivement. Un bras est donc choisi soit parce que sa moyenne estimée est haute, soit parce qu'elle est incertaine. Chaque bras est tiré une première fois avant l'application de la règle, puisque le bonus n'est pas défini en $n(a) = 0$. La :numref:`fig_rl_ucb` illustre l'évolution du bonus et des indices sur une exécution.

<!--en:73edbb30-->
![L'optimisme face à l'incertitude, avec $\kappa = 0.5$. (a) Le bonus $\kappa\sqrt{\log t/n(a)}$ diminue avec le nombre de tirages $n(a)$ d'un bras et augmente lentement avec le temps $t$. (b) Une exécution de la règle UCB sur les dix bras après 2000 tirages : chaque barre représente l'estimation $\hat\mu(a)$ d'un bras surmontée de son bonus et annotée par son nombre de tirages, tandis que les repères noirs indiquent les vraies moyennes. Presque tous les tirages sont allés au meilleur bras, dont l'indice domine ; les bras rarement essayés conservent un indice proche du sien et seront donc réessayés à mesure que $\log t$ croît.](../img/mdl-rl-ucb.svg)

<!--en:355b5341-->
L'amplitude de ce bonus découle de l'inégalité de Hoeffding :cite:`Hoeffding.1963` : la moyenne $\hat\mu_n$ de $n$ récompenses indépendantes à valeurs dans $[0, 1]$ dépasse la vraie moyenne $\mu$ de plus de $h$ avec une probabilité d'au plus $e^{-2 n h^2}$, et la même borne vaut par symétrie pour l'écart par défaut. En posant $h = \kappa \sqrt{\log t / n}$, la vraie moyenne ne surpasse l'indice qu'avec probabilité au plus $t^{-2\kappa^2}$, à nombre de tirages $n$ fixé. Un $\kappa$ plus élevé rend ces sous-estimations plus rares au prix d'un plus grand nombre de tirages dépensés sur les mauvais bras. Pour $\kappa = \sqrt{2}$, la règle correspond à UCB1, proposée par :citet:`Auer.CesaBianchi.Fischer.2002`, dont le regret croît logarithmiquement en $t$ sur tout bandit à récompenses dans $[0, 1]$ ; la même garantie s'étend à tout $\kappa > 1$ :cite:`Bubeck.CesaBianchi.2012`, et l'exercice :exref:`ex_qlearning-ucb-logarithmic-regret` en établit la borne.

<!--en:23ea66f3-->
### Échantillonnage de Thompson

<!--en:81ec2e95-->
La règle proposée par Thompson en 1933 remplace le bonus déterministe par une loi de croyance. Elle maintient pour chaque bras une loi a posteriori sur sa moyenne, tire un échantillon selon chacune de ces lois a posteriori, puis actionne le bras ayant obtenu le plus grand tirage. Pour des récompenses dans $\{0, 1\}$ et une loi a priori uniforme sur $[0, 1]$, la loi a posteriori après $w$ succès en $n$ tirages est la loi bêta $\mathrm{Beta}(1 + w, 1 + n - w)$. Un bras comptant $3$ succès en $4$ tirages suit ainsi $\mathrm{Beta}(4, 2)$, de moyenne $2/3$ mais encore très étalée. Un bras jamais essayé suit la loi uniforme $\mathrm{Beta}(1, 1)$, et son tirage surpasse celui d'une loi $\mathrm{Beta}(4, 2)$ avec probabilité $1/3$. La :numref:`fig_rl_thompson` illustre un tel tour, au cours duquel le bras inédit bat même un bras ayant remporté $18$ tirages sur $20$. À mesure que les tirages s'accumulent, les lois a posteriori se resserrent et chaque bras est sélectionné selon la probabilité a posteriori qu'il soit le meilleur. L'échantillonnage de Thompson jouit lui aussi d'un regret logarithmique :cite:`Agrawal.Goyal.2012`, sans aucune constante à régler.

<!--en:2d6e704e-->
![Un tour d'échantillonnage de Thompson à trois bras : un bras jamais essayé, le bras comptant $3$ succès en $4$ tirages et un bras comptant $18$ succès en $20$ tirages. Les courbes représentent les lois a posteriori bêta des moyennes des bras, d'autant plus étroites que le bras a été souvent tiré. La règle tire une valeur sous chaque loi a posteriori (triangles) et actionne le bras présentant le tirage maximal, ici le bras inédit.](../img/mdl-rl-thompson.svg)

<!--en:2b5ebcf5-->
### Comparaison entre UCB et l'échantillonnage de Thompson

<!--en:5a0fa5ad-->
La fonction `ucb(kappa)` renvoie la règle UCB de coefficient $\kappa$, tandis que `thompson` échantillonne selon les lois a posteriori bêta. Nous exécutons UCB avec $\kappa = 0.5$, valeur adaptée à ces bras que nous analysons ci-après, ainsi que l'échantillonnage de Thompson, puis traçons l'ensemble des cinq règles. `d2l.plot_curves` représente la médiane sur les exécutions entourée de la bande interquartile, évaluée ici en 100 nombres de tirages régulièrement espacés en échelle logarithmique :

<!--en:aedd031f-->
Les deux règles terminent avec un regret médian d'environ $30$ à $40$, soit près du tiers du regret à $\epsilon$ fixe et en deçà de la règle recuite. Elles sont très proches l'une de l'autre : leur écart mutuel est inférieur à la dispersion entre exécutions. En coordonnées doublement logarithmiques, un regret à croissance linéaire apparaît comme une droite de pente un. La règle gloutonne et le taux $\epsilon$ fixe épousent cette pente, tandis qu'UCB, l'échantillonnage de Thompson et la règle recuite s'en infléchissent nettement. Certes, $2000$ tirages ne suffisent pas à prouver un régime asymptotique, mais cette courbure est la signature typique d'une croissance logarithmique.

<!--en:f974cbf7-->
### Le coefficient d'UCB

<!--en:a3216fb1-->
La valeur $\kappa = 0.5$ se situe sous le domaine $\kappa > 1$ couvert par la théorie. Quelle est l'influence réelle de ce coefficient ? La cellule suivante réalise quarante exécutions pour chacun de trois coefficients et affiche la médiane ainsi que les valeurs extrêmes du regret :

<!--en:3a813b45-->
Au bout de $2000$ tirages, le coefficient dicte entièrement le résultat. UCB1 ($\kappa = \sqrt{2}$) termine au voisinage de $200$, soit cinq à six fois le regret obtenu pour $\kappa = 0.5$. Avec $\kappa = 0.15$, la médiane est la plus basse, autour de dix, mais le maximum explose : avec un bonus aussi étroit, une exécution où le meilleur bras essuie quelques revers initiaux peut se figer sur un bras inférieur et perdre durablement $0.3$ ou davantage par tirage. Cela survient dans environ une exécution sur dix ; la médiane masque ces échecs, contrairement à la moyenne.

<!--en:be9bba45-->
On pourrait s'attendre à ce que le $\kappa$ théorique reprenne l'avantage à horizon suffisamment long. Sur ces bras, il n'en est rien : lors d'exécutions poussées à $10^5$ tirages et au-delà, que reproduit l'exercice :exref:`ex_exploration-long-horizons`, $\kappa = \sqrt{2}$ conserve un regret six à huit fois supérieur à celui de $\kappa = 0.5$, tous deux croissant comme $\log t$. La formule du bonus explique directement ce rapport. UCB continue de tirer un bras sous-optimal $a$ jusqu'à ce que son bonus $\kappa\sqrt{\log t / n(a)}$ soit descendu au niveau de $\Delta_a$, soit pendant environ $\kappa^2 \log t / \Delta_a^2$ tirages ; à long terme, le rapport des deux regrets tend donc vers $(\sqrt{2}/0.5)^2 = 8$. Ce que garantit la théorie est d'une autre nature : $\kappa = \sqrt{2}$ assure un regret logarithmique sur *n'importe quel* bandit à récompenses dans $[0, 1]$, garantie dont $\kappa = 0.5$ est dépourvu. L'inégalité de Hoeffding doit en effet couvrir le pire cas, celui d'un bras de variance $1/4$. Or notre meilleur bras a ici pour variance $0.9 \times 0.1 = 0.09$ : sa moyenne empirique est bien plus précise que ne le suppose l'inégalité, de sorte qu'un bonus réduit suffit sur cette instance. L'échantillonnage de Thompson égale quant à lui la règle UCB réglée au mieux sans nécessiter le moindre réglage de constante.

<!--en:9c8a0c7f-->
### Une borne inférieure sur le regret

<!--en:869a08a0-->
Jusqu'où le regret peut-il descendre ? Lai et Robbins ont démontré que toute règle performante sur l'ensemble des bandits d'une famille donnée doit, en $t$ tirages, actionner chaque bras sous-optimal $a$ au moins environ $\ln t / D(\mu_a \,\|\, \mu^*)$ fois :cite:`Lai.Robbins.1985`, où

<!--en:51e34157-->
désigne l'entropie relative entre deux lois de Bernoulli de moyennes $p$ et $q$. Elle est faible lorsque les deux moyennes sont proches, de sorte qu'un bras presque aussi bon que le meilleur est difficile à départager et doit être tiré plus souvent. Pour le bras de moyenne $0.60$, on a $D(0.60 \,\|\, 0.90) = 0.31$, ce qui impose au moins environ $\ln 2000 / 0.31 \approx 24$ tirages à l'horizon du tour $2000$. Combiné à l':eqref:`eq_regret`, ce résultat montre que le regret de toute règle cohérente croît au moins comme $\ln t$. UCB et l'échantillonnage de Thompson croissent à cette vitesse exacte : à long terme, aucune règle ne peut donc faire mieux à plus d'un facteur constant près, tandis qu'un $\epsilon$ fixe, au regret linéaire, n'atteint pas ce régime.

<!--en:f0d81958-->
## Exploration dans les processus de décision markoviens

<!--en:a0a27bdb-->
Dans un bandit, n'importe quel bras peut être actionné à chaque tour. Dans un processus de décision markovien (MDP), une paire état-action ne peut être essayée qu'à partir de son état, et atteindre cet état peut exiger un enchaînement bien précis d'actions. Des actions tirées au hasard ne produisent une séquence donnée qu'avec une probabilité qui décroît géométriquement avec sa longueur : à deux actions, une séquence particulière de $k$ actions n'apparaît qu'avec probabilité $2^{-k}$.

<!--en:149c9ac2-->
### Une chaîne d'états

<!--en:e0b943ec-->
Une chaîne rend ce phénomène parfaitement explicite. Elle aligne $N$ états consécutifs et démarre à l'état $0$. L'action $1$ fait avancer d'un état, l'action $0$ ramène tout au début, et l'entrée dans le dernier état rapporte une récompense de $1$ tout en mettant fin à l'épisode, lequel est par ailleurs tronqué au bout de $2N$ pas. Pour réussir, l'agent doit choisir l'action $1$ lors de $N - 1$ pas consécutifs, puisqu'une seule action $0$ le renvoie au point de départ (:numref:`fig_rl_chain`).

<!--en:a95581ab-->
![La chaîne à $N$ états. L'action $1$ (en bleu) fait avancer d'un état, l'action $0$ (en orange) ramène à l'état $0$ depuis n'importe quelle position, et l'unique récompense vaut $1$ lors de l'entrée dans le dernier état, ce qui clôt l'épisode.](../img/mdl-rl-chain.svg)

<!--en:7114e044-->
La fonction `chain` construit ce MDP sous la forme d'un objet `d2l.TabularMDP(P, r, gamma)` utilisant les tableaux de la :numref:`sec_mdp` : `P[s, a]` donne la loi de l'état suivant et `r[s, a]` la récompense espérée. La fonction `success_random` calcule la probabilité exacte que des actions uniformément aléatoires atteignent l'extrémité de la chaîne en au plus `horizon` pas. Elle moyenne le noyau de transition sur les deux actions, $P_\pi(s' \mid s) = \frac12 \sum_a P(s' \mid s, a)$, puis propage pas à pas la distribution d'état à partir de l'état $0$ par multiplication par $P_\pi$. Le dernier état étant absorbant, sa probabilité après `horizon` pas est exactement la probabilité d'être arrivé au but :

<!--en:646f3dcb-->
`d2l.q_learning(seed, Q, visits, env, num_episodes, gamma, alpha, epsilon)` de la :numref:`sec_qlearning` met à jour sur place la table `Q` à partir de transitions recueillies par sélection $\epsilon$-gloutonne, comptabilise les visites dans `visits` et produit le retour de chaque épisode. Elle n'interagit avec l'environnement qu'à travers `env.reset` et `env.step`, deux méthodes que la classe `ModelEnv` fournit à un `TabularMDP` : `reset` place l'agent dans l'état $0$, et `step` tire l'état suivant selon `P[s, a]` en signalant une terminaison dans un état terminal et une troncature après `max_steps` pas.

<!--en:bfe6f10d-->
L'apprenant ci-dessous reprend le Q-learning de la :numref:`sec_qlearning` à un seul détail près : chaque entrée de la table est initialisée à $1$, majorant de tout retour possible, et l'agent agit de manière purement gloutonne ($\epsilon = 0$). C'est l'*initialisation optimiste*, transposition tabulaire de l'idée d'UCB : toute paire jamais essayée paraît aussi prometteuse que le maximum théorique. À titre de comparaison, la cellule affiche le nombre espéré d'épisodes nécessaires avant qu'une marche aléatoire ne réussisse pour la première fois, égal à l'inverse de la probabilité fournie par `success_random`. Un Q-learning partant d'une table nulle se comporte exactement comme cette marche aléatoire jusqu'à son premier succès, quel que soit son $\epsilon$, puisque chaque ligne présente une égalité parfaite tranchée au hasard (exercice :exref:`ex_qlearning-exploration-schedule`) :

<!--en:3e88f275-->
Des actions aléatoires exigent environ deux fois plus d'épisodes à chaque état supplémentaire : $23$ pour $N = 8$, environ $3{,}400$ pour $N = 16$ et près de $46{,}000$ pour $N = 20$. L'apprenant optimiste n'en demande qu'une poignée, environ huit pour $N = 20$, soit un nombre qui croît grossièrement de façon proportionnelle à $N$. L'optimisme fonctionne parce qu'une paire essayée porte aussitôt la trace de cet essai. Dès la première tentative sur une paire qui ne rapporte rien, son entrée se rapproche d'une cible $r + \gamma \max_{a'} Q(s', a')$ majorée par $\gamma < 1$, passant ainsi sous toutes les entrées non testées qui affichent encore $1$. La règle gloutonne privilégie donc systématiquement une paire inexplorée, et l'apprenant parcourt la chaîne méthodiquement plutôt qu'au gré du hasard. Le nombre d'épisodes croît alors polynomialement en $N$ au lieu d'exploser exponentiellement.

<!--en:80cb99f6-->
### Bonus fondés sur les comptages

<!--en:24add65a-->
L'initialisation optimiste explore une paire jusqu'à ce que son premier essai abaisse sa valeur estimée. Dans un MDP stochastique, un seul essai renseigne peu, et une paire doit être visitée à maintes reprises avant que sa valeur soit connue. Les *bonus fondés sur les comptages* transposent la règle UCB aux MDP. Ils ajoutent à la récompense de chaque paire un bonus d'exploration décroissant en $1/\sqrt{n(s, a)}$ avec son nombre de visites, et laissent les mises à jour de valeur propager ce bonus vers les états qui y mènent, de sorte que l'agent planifie activement sa route vers les paires qu'il connaît mal. L'estimation par intervalles fondée sur un modèle procède ainsi à l'aide d'un modèle appris :cite:`Strehl.Littman.2008`, et le Q-learning muni de tels bonus atteint un regret croissant comme la racine carrée du nombre de pas, à des facteurs polynomiaux en la taille du MDP près :cite:`Jin.AllenZhu.Bubeck.ea.2018`. Lorsqu'un réseau remplace la table, un même état est rarement visité deux fois, et les agents pratiques substituent au comptage une mesure apprise de nouveauté, telle que l'erreur de prédiction d'un réseau entraîné à reproduire une fonction aléatoire fixée de l'état :cite:`Burda.Edwards.Storkey.ea.2019`.

<!--en:8a841493-->
### Couverture sur le lac

<!--en:cc862339-->
Le lac a-t-il besoin d'un tel arsenal ? Dans la :numref:`sec_qlearning`, le Q-learning sur le lac calme, où chaque déplacement aboutit dans la direction commandée, utilisait une taille de pas $\alpha = 0.9$ pendant $512$ épisodes, et sa table gloutonne résolvait le problème. Répétons cette expérience sur $256$ épisodes selon trois calendriers : glouton ($\epsilon = 0$), purement aléatoire ($\epsilon = 1$) et le réglage par défaut de `q_learning`, `d2l.linear_schedule(1.0, 0.05, 128)`, qui abaisse linéairement $\epsilon$ de $1$ à $0.05$ sur la première moitié de l'entraînement. Sur chacune de vingt exécutions, la cellule relève après chaque épisode la fraction des $44$ paires essayées au moins une fois ($11$ cases actives fois quatre actions). Elle relève également la fraction d'épisodes d'entraînement atteignant le but, ainsi que la réussite éventuelle de la politique gloutonne issue de la table finale, que `d2l.evaluate` de la :numref:`sec_valueiter` vérifie en un seul épisode sur ce lac déterministe :

<!--en:5db5942b-->
Sur le lac calme, le simple départage aléatoire des ex æquo suffit à faire explorer la règle gloutonne : elle essaie environ neuf paires sur dix, et sa table gloutonne finale résout le lac dans presque toutes les exécutions, tout comme celles des deux autres calendriers. Avec $\epsilon = 1$, l'agent essaie toutes les paires mais n'atteint pratiquement jamais le but au cours de ses épisodes d'entraînement. Apprendre une bonne table et récolter des récompenses tout en apprenant sont deux objectifs distincts, entre lesquels $\epsilon$ arbitre. Ce qui limite les trois calendriers est le premier succès. Jusque-là, toutes les entrées valent zéro et tous les calendriers agissent uniformément au hasard, si bien que pour une graine donnée le premier succès survient exactement au même épisode sous les trois régimes. Or le but ne se trouve qu'à six déplacements du départ, et une marche aléatoire le découvre en quelques dizaines d'épisodes. Le lac est trop petit pour manifester la difficulté de la chaîne. Sur la glace glissante, le lac évoqué en ouverture de cette section, une visite unique d'une paire renseigne très peu sur elle, et essayer chaque paire une seule fois ne suffit plus (exercice :exref:`ex_qlearning-exploration-schedule`).

<!--en:d23d09a6-->
## Exploration sur la tâche du vérificateur

<!--en:3ef78366-->
La tâche du vérificateur de la :numref:`sec_mdp` comporte quatre instructions arithmétiques $x$, neuf réponses candidates $y$ communes à toutes les instructions, et un vérificateur qui attribue $r(x, y) = 1$ si $y$ est la réponse exacte à l'instruction et $0$ sinon. La politique de référence $\pi_{\textrm{ref}}$, définie par un softmax sur une ligne de préférences par instruction, répartit uniformément sa masse de probabilité sur les huit candidates ordinaires. Elle n'accorde presque rien à la neuvième, une réponse passe-partout qui énumère toutes les valeurs possibles et que le vérificateur par correspondance exacte refuse systématiquement. Deux instructions, $2+2$ et $3 \times 4$, possèdent leur bonne réponse parmi les candidates ; pour $8 \times 8$ et $9 \times 9$, aucune candidate ne convient. En moyenne sur les quatre instructions, une réponse échantillonnée est exacte avec probabilité $0.062$.

<!--en:de6710df-->
À chaque tour, une instruction arrive, une réponse unique est évaluée et l'épisode s'achève. L'instruction constitue un contexte que l'agent observe sans pouvoir l'influencer, et la réponse joue le rôle de bras. Un bandit dont le meilleur bras dépend d'un contexte observé s'appelle un *bandit contextuel* : l'agent affronte un bandit distinct par instruction et, lorsqu'il s'appuie sur un modèle paramétré, peut mutualiser ce qu'il apprend d'une instruction à l'autre.

<!--en:af335427-->
Un modèle de langage explore une telle tâche tout autrement que les règles étudiées plus haut. Une méthode d'entraînement répandue, établie à la :numref:`sec_baselines`, échantillonne selon la politique courante un groupe de $K$ réponses à une même instruction, les fait noter, puis relève la probabilité des réponses ayant obtenu un score supérieur à la moyenne du groupe tout en abaissant celles situées en dessous. Un groupe au sein duquel toutes les réponses reçoivent le même score ne comporte aucun élément au-dessus ni au-dessous de sa moyenne et ne produit aucune mise à jour. Si la politique répond correctement à une instruction avec probabilité $p = \pi(\textrm{correct} \mid x)$, un groupe de $K$ réponses indépendantes est uniforme avec probabilité

<!--en:d2ae0d50-->
soit la probabilité que les $K$ réponses soient toutes fausses augmentée de la probabilité qu'elles soient toutes justes. La cellule suivante échantillonne $1{,}000$ groupes par instruction et confronte la fraction empirique de groupes uniformes à cette formule. Elle effectue la comparaison en la politique de référence ainsi qu'en une politique ayant presque résolu les deux instructions solubles, construite manuellement en relevant de $5$ la préférence de chaque bonne réponse (et non issue d'un entraînement). Le tableau `R[x, y]` stocke le score attribué par le vérificateur à chaque paire :

<!--en:eb69ac0a-->
Les fractions échantillonnées coïncident avec la formule théorique. Quel que soit $K$, la moitié de l'ensemble des groupes est uniforme : sur les deux instructions dépourvues de candidate exacte, toutes les réponses échouent, et aucun volume d'échantillonnage ne saurait faire émerger une réponse que la politique est incapable de produire. Sur les deux instructions solubles, la politique de référence trouve juste avec probabilité $p \approx 0.125$, de sorte que les groupes plus larges sont plus fréquemment mixtes : environ $78\%$ des groupes de taille deux sont uniformes, contre un tiers des groupes de huit et presque aucun des groupes de $32$. Dès qu'une instruction est presque résolue, les groupes redeviennent uniformes, pour environ deux tiers d'entre eux à $K = 8$, cette fois parce que presque toutes les réponses sont justes, ce qui ralentit l'apprentissage sur cette instruction.

<!--en:44ba2cbb-->
L'apprenant n'explore qu'à travers son propre échantillonnage. La probabilité qu'un groupe renferme au moins une réponse exacte, $1 - (1 - p)^K$, correspond au score *pass@$K$* couramment utilisé pour évaluer les modèles de génération de code et de raisonnement :cite:`Chen.Tworek.Jun.ea.2021`. Sur une instruction où la politique échoue la plupart du temps, cette quantité coïncide pratiquement avec la probabilité qu'un groupe fournisse le moindre signal d'apprentissage. Échantillonner à température plus élevée étale la masse de probabilité sur davantage de réponses et diversifie les groupes sur une instruction presque maîtrisée, au prix d'un plus grand nombre de mauvaises réponses. Cela demeure impuissant lorsqu'aucune candidate n'est exacte.

<!--en:4b9e6986-->
Toutes les règles étudiées dans cette section découvrent les bonnes actions en les essayant, et ces essais se paient en tirages de bras inférieurs, en épisodes de marche aléatoire ou en groupes stériles qui n'apprennent rien. Sur la chaîne, une paire inexplorée est difficile à atteindre ; sur la tâche du vérificateur, une réponse exacte que la politique ne génère jamais ne sera jamais découverte. Un expert capable de montrer directement de bonnes actions épargnerait tous ces détours à l'agent : la :numref:`sec_imitation` apprend précisément à partir de telles démonstrations.

<!--en:30ac03ff-->
## Résumé

<!--en:b8ed2967-->
Un agent qui apprend de ses propres actions doit essayer des actions en apparence moins bonnes pour vérifier si elles le sont réellement, et le regret mesure ce qu'il en coûte par rapport à un agent qui connaîtrait la meilleure action dès le départ. Sur un bandit à dix bras, la règle gloutonne se fige sur le premier bras qui rapporte un gain, tandis qu'un taux $\epsilon$ fixe perd indéfiniment le même montant moyen par tirage. Un taux $\epsilon$ décroissant en $1/t$, la règle UCB et l'échantillonnage de Thompson limitent tous trois la croissance du regret au logarithme du nombre de tirages, vitesse optimale comme l'ont établi Lai et Robbins. Sur un problème donné, le coefficient d'UCB détermine son regret : la valeur garantie par la théorie est sûre sur n'importe quel bandit mais plus lente sur cette instance particulière. Dans un processus de décision markovien, des actions aléatoires ne trouvent un enchaînement requis d'actions qu'avec une probabilité décroissant géométriquement avec sa longueur, alors que des valeurs initiales optimistes poussent l'agent à rechercher activement les paires inexplorées. Enfin, lorsqu'un vérificateur évalue des groupes de réponses échantillonnées, les groupes au score uniforme ne transmettent aucun signal, et le propre échantillonnage de la politique constitue son unique mécanisme d'exploration.

<!--en:2294243a-->
## Exercices

<!--en:0256cad4-->
1. [code] **Le calendrier d'exploration.** ●● Sur une table initialisée à zéro, `epsilon_greedy` départage chaque égalité uniformément au hasard, et toute récompense de FrozenLake est positive ou nulle.
    1. Montrez que toutes les entrées de la table restent exactement nulles jusqu'au premier épisode réussi, et que jusque-là toute valeur de $\epsilon$ produit exactement le même comportement. Qu'est-ce que cela implique quant à l'utilisation du numéro d'épisode du premier succès comme critère de choix de $\epsilon$ ?
    1. Après le premier succès, quelles entrées deviennent strictement positives ? Montrez qu'une entrée devenue strictement positive le demeure, et que la règle gloutonne ($\epsilon = 0$) ne réessaie plus jamais les entrées nulles d'une ligne qui possède au moins une entrée strictement positive. L'expérience de couverture menée dans cette section montre que cette règle essaie environ neuf paires sur dix sur le lac calme et parvient à y réussir. Prédisez si elle apprend également une bonne politique sur la glace glissante.
    1. L'argument optionnel `epsilon` de `q_learning` est une fonction associant à l'indice d'épisode le taux d'exploration, à l'image de celles renvoyées par `linear_schedule`. Sur le lac glissant, avec les $4000$ épisodes de la :numref:`sec_qlearning`, exécutez cinq graines aléatoires pour chacune des valeurs constantes $\epsilon$ fixées à $0$, $0.1$, $0.5$ et $1$, ainsi qu'avec le calendrier `linear_schedule(1.0, 0.05, num_episodes // 2)` qu'emploie `q_learning` dans la :numref:`sec_qlearning`. Pour chaque réglage, indiquez le retour moyen d'entraînement, le taux de réussite de la politique gloutonne finale évaluée par `d2l.evaluate` sur $1000$ épisodes, la fraction de paires essayées et $\max_s |\max_a \hat{Q}(s, a) - V^*(s)|$. Votre prédiction était-elle juste ?
    1. Classez ces réglages d'une part selon le retour d'entraînement et d'autre part selon le taux de réussite glouton. Où ces deux classements divergent-ils, et comment s'explique ce désaccord ?
   :exlabel:`ex_qlearning-exploration-schedule`

<!--en:673c4d4b-->
1. **Regret logarithmique d'UCB.** ●● Pour $\kappa = \sqrt{2}$, la règle de l':eqref:`eq_ucb` correspond à l'algorithme UCB1 proposé par :citet:`Auer.CesaBianchi.Fischer.2002`, dont le théorème 1 majore le regret espéré après $t$ tirages de bras à récompenses dans $[0, 1]$ par
   $$\sum_{a:\, \Delta_a > 0} \frac{8 \ln t}{\Delta_a} + \Big(1 + \frac{\pi^2}{3}\Big) \sum_a \Delta_a, \qquad \Delta_a = \mu^* - \mu_a.$$
   Établissez cette borne. L'outil central est l'inégalité de Hoeffding : la moyenne $\hat{\mu}_n$ de $n$ récompenses indépendantes dans $[0, 1]$ d'espérance $\mu$ vérifie
   $$P(\hat{\mu}_n \geq \mu + h) \leq e^{-2 n h^2},$$
   et de même pour la queue inférieure.
    1. Fixez un bras sous-optimal $a$ et posez $n_0 = \lceil 8 \ln t / \Delta_a^2 \rceil$. Montrez que si le bras $a$ est tiré à un tour $u \leq t$ alors que $n(a) \geq n_0$, alors ou bien l'indice du meilleur bras est inférieur ou égal à $\mu^*$, ou bien la moyenne empirique du bras $a$ dépasse $\mu_a$ de plus que son bonus.
    1. À nombres de tirages fixés pour les deux bras, majorez la probabilité de chacun de ces deux événements au tour $u$ par $u^{-4}$. Appliquez une borne de l'union sur les nombres de tirages possibles puis sommez sur $u$ afin d'établir $\mathbb{E}[n(a)] \leq n_0 + \pi^2/3$ après $t$ tirages.
    1. Combinez la partie (b) avec la décomposition du regret de l':eqref:`eq_regret` pour obtenir le théorème. Évaluez numériquement cette borne sur `arms` en $t = 2000$ et comparez-la au regret médian voisin de $200$ affiché lors du balayage de coefficient de cette section pour $\kappa = \sqrt{2}$. Quelle étape de la démonstration est la moins serrée ?
    1. Reprenez le raisonnement pour un coefficient général $\kappa$. Pour quelles valeurs de $\kappa$ la somme sur les tours de la partie (b) converge-t-elle encore, et qu'indique cette condition quant au choix $\kappa = 0.5$ retenu dans la section ? (La borne de l'union uniforme sur les comptages est lâche ; un argument de découpage par tranches de :cite:`Bubeck.CesaBianchi.2012` permet d'atteindre tout $\kappa > 1$.)
   :exlabel:`ex_qlearning-ucb-logarithmic-regret`

<!--en:dd8fd72b-->
1. **Loi a posteriori de Thompson.** ● L'échantillonnage de Thompson tire la moyenne de chaque bras selon $\mathrm{Beta}(1 + w, 1 + n - w)$ après $w$ succès en $n$ tirages.
    1. Montrez qu'il s'agit bien de la loi a posteriori de la moyenne d'une loi de Bernoulli sous la loi a priori uniforme sur $[0, 1]$.
    1. Le bras A compte $3$ succès en $4$ tirages et le bras B n'a jamais été essayé. Montrez que l'échantillonnage de Thompson choisit B avec probabilité $1/3$. Plus généralement, montrez que face à un bras inédit, il choisit ce bras inédit avec une probabilité égale à un moins la moyenne a posteriori de l'autre bras.
    1. Montrez que, conditionnellement aux observations recueillies, l'échantillonnage de Thompson sélectionne chaque bras avec la probabilité a posteriori que ce bras possède la plus grande moyenne.
    1. [code] Remplacez la loi a priori uniforme par $\mathrm{Beta}(1, 9)$, qui s'attend à de mauvais bras, puis par $\mathrm{Beta}(9, 1)$, qui s'attend à de bons bras. Comment évolue le regret médian après $2000$ tirages ? Laquelle de ces deux lois a priori agit comme une initialisation optimiste, et pourquoi ?
   :exlabel:`ex_exploration-thompson-posterior`

<!--en:ddd2933e-->
1. [code] **Horizons longs.** ●● `bandit_run` exécute une seule trajectoire à la fois.
    1. Écrivez une version vectorisée qui exécute de nombreuses trajectoires simultanément : conservez `wins` et `count` sous forme de tableaux de forme (exécutions, bras) et sélectionnez les bras de toutes les exécutions en une seule opération, tant pour UCB que pour l'échantillonnage de Thompson. Vérifiez que ses médianes à $2000$ tirages s'accordent avec celles de cette section à la dispersion d'échantillonnage près.
    1. Lancez $200$ exécutions d'UCB pour $\kappa \in \{0.15, 0.3, 0.5, \sqrt{2}\}$ ainsi que de l'échantillonnage de Thompson jusqu'à $10^5$ tirages, et tracez le regret médian sur des axes logarithmiques. Le réglage $\kappa = \sqrt{2}$ finit-il par rattraper $\kappa = 0.5$ ?
    1. Pour $\kappa = 0.15$, tracez le regret moyen en sus de la médiane. Pourquoi ces deux courbes croissent-elles à des vitesses différentes, et laquelle décrit le mieux le risque encouru par un utilisateur qui n'exécute la règle qu'une seule fois ?
   :exlabel:`ex_exploration-long-horizons`

<!--en:cba4edf5-->
1. [extended] **Exploration profonde.** ●● Reprenez la chaîne étudiée dans cette section : états $0, \ldots, N-1$, départ en l'état $0$, l'action $0$ renvoie à l'état $0$, l'action $1$ fait avancer d'un état, l'atteinte de l'état $N-1$ rapporte une récompense de $1$ et termine l'épisode, et tout épisode est tronqué après $2N$ pas.
    1. Montrez que la politique uniformément aléatoire réussit au cours d'un épisode avec probabilité d'au plus $2N \cdot 2^{-(N-1)}$, de sorte que le nombre espéré d'épisodes avant le premier succès est d'au moins $2^{N-2}/N$, puis comparez cette borne aux valeurs exactes affichées par la cellule de la chaîne. D'après la partie (a) de l'exercice :exref:`ex_qlearning-exploration-schedule`, un Q-learning $\epsilon$-glouton partant d'une table nulle agit uniformément au hasard jusqu'à son premier succès : cette borne s'y applique donc quelle que soit la valeur de $\epsilon$.
    1. Déroulez à la main les premiers épisodes de l'apprenant glouton optimiste sur la chaîne pour $N = 4$ : quelles entrées chaque épisode abaisse-t-il ? Appuyez-vous sur la régularité observée pour justifier que le nombre d'épisodes requis croît au plus polynomialement en $N$.
    1. Transférez ces deux apprenants sur `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=True)`, qui tronque les épisodes à $100$ pas. Comparez l'apprenant glouton optimiste à l'apprenant initialisé à zéro muni du calendrier `linear_schedule(1.0, 0.05, num_episodes // 2)` à $4000$ et à $20000$ épisodes, sur cinq graines chacun. Indiquez le taux de réussite de la politique gloutonne évalué via `d2l.evaluate`, le nombre de pas d'environnement consommés et, à titre de repère, le taux de réussite de la politique optimale calculée par itération sur les valeurs. L'optimisme conserve-t-il son avantage sur une grille stochastique, et à quel prix ?

   Ce mini-projet demande quelques minutes de temps CPU.
   :exlabel:`ex_exploration-deep-exploration`

<!--en:86533589-->
1. **Groupes stériles.** ● Sur une instruction à laquelle la politique répond correctement avec probabilité $p$, un groupe de $K$ réponses indépendantes a un score uniforme avec probabilité $(1 - p)^K + p^K$.
    1. Pour un entier $K \geq 2$ fixé, quelle valeur de $p$ maximise la probabilité d'obtenir un groupe mixte, et que vaut alors cette probabilité ?
    1. Pour $p$ petit, montrez que le plus petit entier $K$ assurant un groupe mixte avec probabilité au moins $1/2$ vaut approximativement $\ln 2 / p$. Évaluez cette expression pour la politique de référence de la tâche du vérificateur ($p \approx 0.125$) ainsi que pour $p = 0.01$.
    1. Supposons que les instructions d'un jeu d'entraînement aient des probabilités de succès $p$ réparties uniformément sur $[0, 1]$. Quelle fraction des groupes de taille $K = 8$ est uniforme, et quelles instructions engendrent ces groupes ?
    1. Sur les deux instructions de `VerifierTask` dépourvues de candidate exacte, tout groupe est uniforme quels que soient $K$ et la température d'échantillonnage. Citez deux modifications, portant sur la tâche ou sur l'apprenant, qui permettraient d'apprendre sur ces instructions, en précisant ce que chacune requiert au-delà du seul vérificateur binaire.
   :exlabel:`ex_exploration-identical-groups`

<!--en:ed056592-->
[Discussions](https://d2l.discourse.group/t/36871)

<!--en:fa846604-->
Bandits manchots et exploration<br>**regret cumulé · règles gloutonne et epsilon-gloutonne · UCB et optimisme · échantillonnage de Thompson · borne de Lai-Robbins · exploration profonde dans les MDP · pass@K**

<!--en:38345d19-->
::: {.slide title="Le coût de l'exploration : 19 points perdus par les pas aléatoires"}

<!--en:b0445376-->
[Motivation et modèle mental]{.kicker}

<!--en:6e9852ad-->
- **Coût de l'exploration aveugle sur FrozenLake :** forcer la politique optimale $\pi^*$ à agir aléatoirement avec probabilité $\epsilon = 0.05$ fait chuter son taux de réussite à 100 pas de **$73.0\%$ à $53.7\%$**.

<!--en:7543c642-->
- **Exploration aveugle face à l'exploration dirigée :** la règle $\epsilon$-gloutonne gaspille autant d'essais sur des actions déjà reconnues désastreuses que sur des pistes prometteuses.

<!--en:e87c7a20-->
- **Exploration en post-entraînement des LLM :** lorsque les $K$ réponses échantillonnées pour une instruction reçoivent toutes le même score du vérificateur, la mise à jour relative par groupe s'annule.

<!--en:0b47547c-->
::: {.slide title="Bandits manchots et regret cumulé"}

<!--en:9db6bd9d-->
[Isoler l'exploration dans un état unique]{.kicker}

<!--en:81dd77af-->
- **Banc d'essai à 10 bras :** meilleur bras $\mu^* = \mu_3 = 0.90$ et plus petit écart $\Delta_{\min} = 0.90 - 0.60 = 0.30$ (bras 7).

<!--en:f7cbfcc9-->
- **Regret linéaire face au regret sous-linéaire :** tirer indéfiniment un bras à $0.50$ fait perdre $\Delta_a = 0.40$ par tirage ; un regret sous-linéaire ($\textrm{Regret}(t)/t \to 0$) exige d'espacer de plus en plus le tirage des bras sous-optimaux.

<!--en:75fb1ffc-->
::: {.slide title="Le banc de simulation des bandits"}

<!--en:d3104e8d-->
[Suivre gains empiriques, comptages et manques à gagner]{.kicker}

<!--en:89d1cf2a-->
`bandit_run` maintient par bras les compteurs `wins` et `count` (de sorte que la moyenne empirique vaut $\hat{\mu}(a) = \textrm{wins}[a]/\textrm{count}[a]$) et cumule à chaque tour le déficit espéré $\mu^* - \mu_{a_t}$ :

<!--en:10daa253-->
Enregistrer l'écart espéré `arms.max() - arms[a]` plutôt que les récompenses binaires bruitées élimine la variance de tirage de la métrique d'évaluation tout en laissant l'apprenant aveugle à `arms`.

<!--en:b36372b6-->
::: {.slide title="Sélection gloutonne, epsilon-gloutonne et de Boltzmann"}

<!--en:d6146688-->
[Convertir des estimations de valeur en probabilités d'action]{.kicker}

<!--en:66c3a2f0-->
Pour une ligne de valeurs estimées $\hat{Q}(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$, trois règles heuristiques répartissent différemment la probabilité d'exploration :

<!--en:4b88bd16-->
- **Gloutonne ($\epsilon = 0$) :** concentre $100\%$ de la masse sur le maximum empirique courant $\mathrm{argmax}_a \hat{\mu}(a)$.

<!--en:ced89ed4-->
- **$\epsilon$-gloutonne :** réserve une probabilité $\epsilon/m$ ($0.3/4 = 0.075$) à chaque action, aussi médiocres qu'aient été ses performances passées.

<!--en:5adafb8a-->
- **Boltzmann (softmax) $\propto \exp(\hat{Q}/\beta)$ :** hiérarchise continûment les actions par valeur estimée, essayant plus volontiers les actions quasi optimales que les très mauvaises.

<!--en:d4237843-->
::: {.slide title="Pourquoi la règle purement gloutonne se fige dès le premier gain"}

<!--en:7053aee4-->
[Mode de défaillance en l'absence d'exploration]{.kicker}

<!--en:073d6e4e-->
- **La loterie du premier succès :** en partant de $\hat{\mu}_0(a) = 0$, dès qu'un bras quelconque $a$ rapporte $1$, sa moyenne empirique $\hat{\mu}(a) > 0$ surpasse définitivement tous les bras non testés ($0$).

<!--en:9d8e4c4f-->
- **Probabilité de gain à la loterie :** le meilleur bras $\mu_3 = 0.90$ ne l'emporte au tirage initial que dans $0.90 / 4.87 \approx 18.5\%$ des exécutions.

<!--en:20e1e6e4-->
::: {.slide title="Regret epsilon-glouton à taux fixe face au taux recuit"}

<!--en:82da6b08-->
[Surcoût linéaire face à la décroissance logarithmique]{.kicker}

<!--en:2293d588-->
Comparer sur 20 exécutions de $2{,}000$ tirages la règle gloutonne pure, le taux constant $\epsilon = 0.1$ et le recuit harmonique $\epsilon_t = \min(1, 20/(t+1))$ met en évidence le coût de l'exploration non dirigée :

<!--en:a4a5e0df-->
- **Un $\epsilon = 0.1$ constant paie une taxe linéaire :** un tirage aléatoire perd l'écart moyen $0.90 - 0.487 = 0.413$, coûtant indéfiniment $0.1 \times 0.413 \approx 0.041$ par tirage ($\approx 83$ sur un regret médian de $106$).

<!--en:aeb130de-->
- **Le recuit harmonique $\epsilon_t = 20/t$ atteint un regret en $O(\ln t)$ :** n'effectue au total que $20 + 20\ln(2000/20) \approx 112$ tirages aléatoires (coût d'exploration $\approx 46$, regret médian $46$), mais sa constante $20$ doit être adaptée à $\Delta_{\min}^{-2}$.

<!--en:29d94d1d-->
::: {.slide title="L'optimisme face à l'incertitude : bornes supérieures de confiance"}

<!--en:6749b4d5-->
[Diriger l'exploration par des bonus de Hoeffding]{.kicker}

<!--en:78ffe537-->
Au lieu d'explorer à l'aveugle, la règle de **borne supérieure de confiance** (UCB) ajoute un bonus d'incertitude à chaque moyenne empirique et tire de manière déterministe le plus grand indice optimiste (Auer et al., 2002) :

<!--en:332329d4-->
- **Fondement par concentration de Hoeffding :** pour $n$ récompenses indépendantes dans $[0, 1]$, $\Pr(\mu_a > \hat{\mu}_n(a) + h) \leq e^{-2nh^2}$ ; poser $h = \kappa\sqrt{\log t / n(a)}$ borne par $t^{-2\kappa^2}$ la probabilité de sous-estimer le bras $a$.

<!--en:cb544925-->
- **Deux motifs pour tirer un bras :** soit sa moyenne empirique $\hat{\mu}(a)$ est élevée (exploitation), soit son nombre de tirages $n(a)$ est faible devant $\log t$ (exploration dirigée).

<!--en:23eda293-->
::: {.slide title="Visualiser les indices UCB et la répartition des tirages"}

<!--en:5a3f919e-->
[Comment l'optimisme écarte les mauvais bras]{.kicker}

<!--en:6bdd8e5c-->
Après avoir tiré chaque bras une première fois pour initialiser $n(a) \geq 1$, UCB concentre la quasi-totalité des tirages sur le bras optimal tout en maintenant les indices sous-optimaux juste sous $\mu^*$ :

<!--en:8acdfd00-->
- **Rétrécissement des barres d'incertitude :** dans le panneau (a), le bonus $\kappa\sqrt{\log t / n(a)}$ décroît en $n(a)^{-1/2}$ au fil des tirages et ne croît qu'en $\sqrt{\log t}$ tant que le bras reste au repos.

<!--en:f157df7e-->
- **Auto-équilibrage des indices :** dans le panneau (b), après $2{,}000$ tirages avec $\kappa = 0.5$, le bras 3 ($\mu^* = 0.90$) cumule $1{,}951$ tirages, tandis que les mauvais bras s'arrêtent dès que leur borne supérieure de confiance passe sous $0.90$.

<!--en:173d6491-->
::: {.slide title="Échantillonnage a posteriori (échantillonnage de Thompson)"}

<!--en:6be462a9-->
[Appariement bayésien des probabilités]{.kicker}

<!--en:67f72f52-->
- **Mise à jour conjuguée Beta-Bernoulli :** une loi a priori uniforme $\mathrm{Beta}(1, 1)$ mise à jour par $w_a$ succès et $n_a - w_a$ échecs donne la loi a posteriori $\mathrm{Beta}(1 + w_a, 1 + n_a - w_a)$.

<!--en:5e8d521d-->
- **Appariement de probabilités sans réglage :** tirer un échantillon $\tilde{\mu}_a$ par bras et actionner $\mathrm{argmax}_a \tilde{\mu}_a$, ce qui sélectionne chaque bras selon sa probabilité a posteriori d'être optimal.

<!--en:fa54714e-->
::: {.slide title="Comparer les cinq règles de bandit en échelle log-log" layout="tight"}

<!--en:c9aa3a51-->
[Courbes empiriques de regret]{.kicker}

<!--en:c7c2f414-->
Tracer le regret cumulé sur des axes logarithmiques sépare les règles à regret linéaire (pente $1$) des règles à regret logarithmique (qui s'infléchissent) :

<!--en:8f7e7f8c-->
- **Gain d'un facteur trois :** UCB ($\kappa = 0.5$) et l'échantillonnage de Thompson terminent avec un regret médian de $30$ – $38$, soit environ un tiers du taux fixe $\epsilon = 0.1$ ($106$) et en dessous du recuit $\epsilon_t = 20/t$ ($46$).

<!--en:b109740f-->
::: {.slide title="Sensibilité au coefficient d'exploration d'UCB"}

<!--en:e01a0543-->
[Garanties dans le pire cas face à la variance empirique]{.kicker}

<!--en:92eeecce-->
Balayer $\kappa \in \{0.15, 0.50, \sqrt{2}\}$ sur 40 exécutions explique pourquoi UCB1 théorique ($\kappa = \sqrt{2}$) accuse un retard sur $\kappa = 0.5$ dans ce banc d'essai :

<!--en:0a121051-->
- **Pourquoi UCB1 ($\kappa = \sqrt{2}$) coûte ici $5\times$ plus cher :** UCB tire le bras $a$ jusqu'à ce que $\kappa\sqrt{\log t / n(a)} \approx \Delta_a$, soit $n(a) \propto \kappa^2 \log t / \Delta_a^2$ ; Hoeffding borne la pire variance de Bernoulli $1/4$, alors que le meilleur bras a ici une variance de $0.9 \times 0.1 = 0.09$.

<!--en:fe95726e-->
- **Pourquoi $\kappa = 0.15$ est risqué :** malgré un regret médian de $8$, un début malchanceux piège certaines exécutions sur un bras sous-optimal (regret maximal de $709$) ; l'échantillonnage de Thompson s'adapte automatiquement sans régler $\kappa$.

<!--en:f7126a50-->
::: {.slide title="Borne inférieure de théorie de l'information de Lai-Robbins"}

<!--en:89bbdc51-->
[Pourquoi aucun algorithme ne bat un regret logarithmique]{.kicker}

<!--en:86cd5bd4-->
Lai et Robbins (1985) ont établi que tout algorithme de bandit cohérent doit tirer chaque bras sous-optimal $a$ un nombre de fois au moins proportionnel à $\ln t$ divisé par la divergence KL $D(\mu_a \,\|\, \mu^*)$ :

<!--en:ba4859cf-->
- **Départager les bras quasi optimaux :** pour le deuxième meilleur bras ($\mu_7 = 0.60$ contre $\mu^* = 0.90$), $D(0.60 \,\|\, 0.90) = 0.311$, ce qui exige au moins $\ln(2000)/0.311 \approx 24.4$ tirages (soit un regret $\approx 7.3$) à $t = 2000$.

<!--en:630a2ada-->
- **Optimalité de vitesse :** sommer $\Delta_a n_t(a)$ montre que $\textrm{Regret}(t) = \Omega(\ln t)$ est indépassable ; UCB et l'échantillonnage de Thompson atteignent tous deux cette vitesse optimale $\Theta(\ln t)$.

<!--en:3ec6843f-->
::: {.slide title="Exploration profonde dans les MDP : la chaîne à N états"}

<!--en:6022f919-->
[Quand atteindre un état inconnu exige k pas]{.kicker}

<!--en:c521a9b8-->
- **Décroissance géométrique des marches aléatoires :** lorsque l'action $1$ fait avancer d'un cran et que l'action $0$ renvoie à l'état $0$, atteindre l'état $N-1$ exige $N - 1$ pas consécutifs vers la droite (probabilité $2^{-(N-1)}$ par marche aléatoire).

<!--en:25bc10c4-->
- **Q-learning initialisé à zéro :** tant que la première récompense finale n'a pas été atteinte, toutes les entrées valent $0$ et la règle $\epsilon$-gloutonne erre selon une marche purement aléatoire.

<!--en:c92ffa15-->
::: {.slide title="Initialisation optimiste face à la marche aléatoire"}

<!--en:d056bd1d-->
[Exploration polynomiale face à l'explosion exponentielle]{.kicker}

<!--en:f82a0ff9-->
Initialiser de façon optimiste toutes les entrées de la table à $Q_0(s, a) = 1.0$ (majorant du retour) avec une sélection purement gloutonne ($\epsilon = 0$) supprime le goulet d'étranglement exponentiel de la marche aléatoire :

<!--en:f4bdcad1-->
- **Pourquoi l'optimisme progresse méthodiquement :** une visite d'une paire sans récompense abaisse $Q(s, a)$ vers $\gamma \max_{a'} Q(s', a') = \gamma < 1$, la faisant passer sous toutes les paires non essayées ($1.0$), de sorte que la sélection gloutonne balaye systématiquement la chaîne ($8$ épisodes pour $N = 20$, contre $46{,}000$ au hasard).

<!--en:d096741b-->
::: {.slide title="Bonus de comptage et couverture sur FrozenLake" layout="tight"}

<!--en:ffdb399d-->
[Des chaînes déterministes aux grilles stochastiques]{.kicker}

<!--en:6d787e45-->
Dans les MDP stochastiques, une visite unique ne suffit pas à identifier $P(\cdot \mid s, a)$, tandis que sur de petites grilles déterministes le simple départage aléatoire couvre l'essentiel des paires :

<!--en:2d72f2bc-->
- **Bonus UCB fondés sur les comptages :** ajouter $c / \sqrt{n(s, a)}$ aux récompenses lors des mises à jour de Bellman attire l'agent vers les paires peu visitées, assurant un regret en $\tilde{O}(\sqrt{T})$ (Jin et al., 2018).

<!--en:299f7116-->
- **Couverture sur FrozenLake calme :** le but n'étant qu'à 6 déplacements, le départage glouton essaie $93\%$ des paires actives et résout le lac calme sur $19/20$ graines tout en remportant $60\%$ des épisodes d'entraînement.

<!--en:973857ef-->
::: {.slide title="Exploration par groupes sur la tâche du vérificateur"}

<!--en:adf76019-->
[Bandits contextuels et pass@K en post-entraînement des LLM]{.kicker}

<!--en:49184dd7-->
Dans l'optimisation de politique par groupes (telle que GRPO à la §{sec_baselines}), l'apprenant échantillonne $K$ réponses par instruction $x$ selon $\pi_\theta(\cdot \mid x)$ et renforce celles qui battent la moyenne du groupe :

<!--en:739d9774-->
- **Groupes sans signal :** lorsque les $K$ réponses échouent toutes ($(1-p)^K$) ou que les $K$ réussissent toutes ($p^K$), tous les avantages sont nuls ; la politique explore uniquement par sa propre probabilité d'échantillonnage $\text{pass@}K = 1 - (1 - p)^K$.

<!--en:d2383643-->
::: {.slide title="Vérification des acquis : bornes de regret et exploration"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:94f0b26a-->
Résoudre ces trois problèmes quantitatifs sur l'exploration :

<!--en:81b4334f-->
1. **Bras sous-optimaux proches ou éloignés :** sous la borne de Lai-Robbins à $t = 2000$ ($\ln 2000 \approx 7.6$), le bras à $0.60$ ($D = 0.31$) exige $\approx 24$ tirages. Le bras à $0.25$ vérifie $D(0.25 \,\|\, 0.90) \approx 1.19$ ; combien de tirages exige-t-il, et lequel des deux bras engendre le plus grand regret cumulé ?

<!--en:aa307142-->
2. **Probabilité sous échantillonnage de Thompson :** le bras A compte $3$ succès en $4$ tirages ($\mathrm{Beta}(4, 2)$) et le bras B n'a jamais été essayé ($\mathrm{Beta}(1, 1)$). Avec quelle probabilité l'échantillonnage de Thompson tire-t-il le bras inédit B ?

<!--en:94400018-->
3. **Taille de groupe pour l'exploration d'un LLM :** sur une instruction soluble où $p = 0.125$, quelle est la plus petite taille de groupe $K$ telle qu'un groupe de $K$ réponses présente un score mixte (non uniforme) au moins $50\%$ du temps ?

<!--en:557b98b6-->
**Réponses :**

<!--en:4c1eb88f-->
1. Le bras à $0.25$ requiert $\approx 7.6 / 1.19 \approx 6.4$ tirages. Son regret vaut $6.4 \times 0.65 \approx 4.2$, tandis que le bras à $0.60$ coûte $24.4 \times 0.30 \approx 7.3$ : les bras quasi optimaux coûtent davantage de regret total car ils demandent plus d'essais avant d'être écartés.

<!--en:3558396f-->
2. Pour $X \sim \mathrm{Beta}(4, 2)$ et $U \sim \mathrm{Uniform}(0, 1)$, $\Pr(U > X) = \mathbb{E}[1 - X] = 1 - \frac{4}{4+2} = 1/3$.

<!--en:a58dc43a-->
3. Il faut $1 - (0.875^K + 0.125^K) \geq 0.5$ : pour $K = 5$, $1 - 0.513 = 0.487 < 0.5$ ; pour $K = 6$, $1 - 0.449 = 0.551 \geq 0.5$, d'où $K = 6$ (ou par l'approximation $\ln 2 / p \approx 5.5$).

<!--en:b33f2fbb-->
::: {.slide title="Résumé : bandits manchots et exploration"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:2470f2a1-->
| Stratégie | Règle de sélection d'action | Régime de regret et compromis pratique |

<!--en:b5f12cee-->
| **Gloutonne pure** | $\mathrm{argmax}_a \hat{\mu}(a)$ | Regret linéaire $\Theta(t)$ ; se bloque sur le premier bras payant |

<!--en:1de451d9-->
| **$\epsilon$-gloutonne fixe** | Aléatoire avec prob. $\epsilon$, sinon $\mathrm{argmax}_a \hat{\mu}(a)$ | Regret linéaire $\Theta(\epsilon t)$ ; gaspille indéfiniment des tirages sur de mauvais bras connus |

<!--en:e48bfc29-->
| **Recuite $\epsilon_t \propto 1/t$** | Aléatoire avec prob. $\min(1, c/t)$ | $O(\ln t)$ si $c \gtrsim m/\Delta_{\min}^2$, mais suppose connu $\Delta_{\min}$ |

<!--en:351516df-->
| **UCB** | $\mathrm{argmax}_a [\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}]$ | $O(\ln t)$ atteignant la borne de Lai-Robbins ; sensible au réglage de $\kappa$ |

<!--en:85dee438-->
| **Échantillonnage de Thompson** | Tirer $\tilde{\mu}_a \sim \mathrm{Beta}(1+w_a, 1+n_a-w_a)$, jouer le max | Vitesse optimale $O(\ln t)$ sans aucun hyperparamètre à régler |

<!--en:1a309ed1-->
| **Init. optimiste / bonus** | $Q_0(s, a) = R_{\max}$ ou $r + c/\sqrt{n(s, a)}$ | Remplace le temps exponentiel $\Theta(2^N)$ sur une chaîne par des balayages dirigés en $O(N)$ |
