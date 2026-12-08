<!--en:0984934b-->
# Méthodes acteur-critique et retours multi-étapes

<!--en:e10976f8-->
L'agent de la :numref:`sec_deeprl` apprend à maintenir le pendule en équilibre, mais il apprend tardivement. Chacune de ses mises à jour attend la fin de huit épisodes complets, soit jusqu'à 4000 pas d'équilibre, et ne demande qu'alors à chaque action si la suite de son épisode s'est déroulée mieux que prévu. L'agent de Q-learning de la :numref:`sec_qlearning` n'avait nul besoin d'une telle patience : il modifiait une case de sa table après chaque transition, en remplaçant la fin de l'épisode par sa propre estimation de la suite. Un agent à gradient de politique peut-il apprendre de la même manière ?

<!--en:4943fe0b-->
Oui, et la pièce nécessaire est déjà entre nos mains. La ligne de base apprise $\hat{V}$ de la :numref:`sec_deeprl` est entraînée à prédire la récompense future cumulée, c'est-à-dire la somme actualisée des récompenses qui suivent un état. Si elle prédit le reste de l'épisode, l'agent n'a plus besoin d'attendre que celui-ci s'achève : une récompense augmentée de la prédiction à l'état suivant peut tenir lieu de la queue échantillonnée. La politique devient alors l'*acteur* et l'estimation de valeur son *critique*. :citet:`Barto.Sutton.Anderson.1983` ont construit le tout premier couple de ce type précisément pour ce problème du chariot-pendule, et l'« élément critique adaptatif » de leur article a donné son nom au critique.

<!--en:5053891f-->
Cette substitution échange l'aléa du futur contre l'erreur du critique. La présente section analyse en détail cet arbitrage : ce qu'une unique transition peut enseigner à l'acteur, quelle part de la queue échantillonnée conserver, et comment ce compromis se traduit sur CartPole, où l'erreur du critique s'avère peser davantage que la variance qu'il élimine. La plupart des méthodes de la suite de ce chapitre embarquent un critique sous une forme ou une autre, et l'estimateur construit ici, mélange géométrique de cibles à une étape et à plusieurs étapes, est précisément celui qu'emploie PPO.

<!--en:1561e3e6-->
Nous conservons la tâche et l'agent de la :numref:`sec_deeprl`. L'état de CartPole comporte quatre nombres : la position et la vitesse du chariot ainsi que l'angle et la vitesse angulaire du pendule ; ses deux actions poussent le chariot vers la gauche ou vers la droite ; chaque pas où le pendule reste dressé rapporte $1$ ; et un épisode est interrompu au bout de 500 pas, de sorte que le retour maximal possible vaut 500. Le facteur d'actualisation est $\gamma = 0.99$. L'agent est `ActorCritic.mlp`, composé d'un réseau de politique et d'un réseau de valeur dotés chacun d'une couche cachée de 64 unités et de leur propre optimiseur Adam. Les entraînements principaux ci-dessous effectuent 150 mises à jour de huit épisodes chacune, soit jusqu'à 600 000 pas d'environnement. Le nouvel hyperparamètre `critic_steps` fixe le nombre de passes de régression effectuées par le critique sur chaque lot, tandis que `grad_clip` plafonne la norme du gradient de l'acteur ; tous deux sont détaillés avec la boucle d'entraînement.

<!--en:43e6495a-->
## L'avantage par différence temporelle

<!--en:747d6f24-->
### Bootstrapping de la récompense future cumulée

<!--en:ab8eec65-->
Pour voir ce que le critique peut remplacer, développons d'un pas la récompense future cumulée :

<!--en:019d352c-->
La ligne de base apprise est ajustée par régression vers la récompense future cumulée, de sorte que $\hat{V}(s_{t+1})$ prédit très exactement la grandeur dont $\hat{G}_{t+1}$ est un échantillon. Au lieu d'attendre cet échantillon, nous lui substituons la prédiction, $\hat{G}_t \approx r_t + \gamma \hat{V}(s_{t+1})$. Le poids appliqué au score au pas $t$ était $\hat{G}_t - \hat{V}(s_t)$ ; après substitution, il devient

<!--en:9d170512-->
avec $\hat{V}(s_{t+1}) = 0$ lorsque $s_{t+1}$ est terminal. Cette *erreur de différence temporelle (TD)* compare deux prédictions d'un même retour : l'une formulée en $s_t$, et l'autre un pas plus tard, une vraie récompense en main.

<!--en:2901c000-->
L'erreur TD de la :numref:`sec_qlearning` présentait la même forme, à une différence près. Le Q-learning procède par bootstrapping sur la meilleure suite possible, $\max_{a'} \hat{Q}(s', a')$, parce qu'il estime les valeurs optimales ; ici, le bootstrapping porte sur la valeur de continuation propre à la politique courante, comme dans la cible SARSA de cette même section. Le masque terminal suit `terminated`, et non `truncated` : une limite de temps interrompt l'observation sans mettre fin à la tâche, si bien que la valeur de l'état au point de coupure n'est pas nulle (:numref:`sec_mdp`). La méthode `td_target` calcule la cible $r_t + \gamma \hat{V}(s_{t+1})$ pour chaque transition d'un `Batch`, l'enregistrement à plat des transitions et des frontières d'épisodes rempli par `d2l.rollout` (:numref:`sec_policygradient`), à partir de toute fonction associant des valeurs aux états. Elle renvoie un tableau NumPy, de sorte que le gradient du critique ne se propage pas à travers la cible.

<!--en:d864a1b0-->
Comme dans l'estimateur à récompense future cumulée de la :numref:`sec_baselines`, la mise à jour de l'acteur omet le facteur $\gamma^t$ qui sous-pondérerait les pas tardifs d'un épisode par rapport aux premiers.

<!--en:8cc3e9a3-->
### Une transition calculée à la main

<!--en:4f71f245-->
Trois valeurs suffisent à illustrer ce qu'exprime ce nouveau poids. Supposons que le critique prédise $100$ en tout état, soit la valeur $1/(1-\gamma)$ d'un équilibre maintenu indéfiniment pour $\gamma = 0.99$. Lors d'un pas où le pendule reste debout, $\delta_t = 1 + 0.99 \cdot 100 - 100 = 0$ : l'étape s'est déroulée comme prévu, et l'action choisie n'est ni encouragée ni pénalisée. Lors du pas où le pendule chute, l'épisode se termine, le bootstrapping est masqué et $\delta_t = 1 - 100 = -99$ : l'action ayant mis fin à l'épisode est fortement réprimée.

<!--en:0fd3af25-->
Un critique fraîchement initialisé prédit partout des valeurs proches de $0$. Chaque pas donne alors $\delta_t \approx 1$, que l'action ait maintenu le pendule en équilibre ou provoqué sa chute. Toutes les actions exécutées sont renforcées de la même quantité, et l'acteur n'apprend presque rien tant que le critique ne sait pas distinguer les deux issues.

<!--en:9f08753e-->
### Un critique exact fournit l'avantage

<!--en:27fec17d-->
Avec un critique parfait, l'erreur TD estime la même grandeur que le poids de Monte-Carlo. Supposons un instant que $\hat{V} = V^\pi$. La valeur d'action vérifie $Q^\pi(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s')$, qui est l'équation de Bellman de la :numref:`sec_valueiter` écrite avec $V^\pi$. Prendre l'espérance de l':eqref:`eq_td_error_v` sur l'état suivant donne par conséquent

<!--en:ec8ef3cc-->
Le membre de droite est l'avantage $A^\pi(s_t, a_t)$, qui mesure de combien l'action exécutée surpasse la moyenne de la politique en cet état. La ligne de base apprise de la :numref:`sec_baselines` l'estimait par $\hat{G}_t - \hat{V}(s_t)$. Une unique transition, à l'aide d'une récompense et de deux évaluations du critique, fournit un échantillon sans biais de l'avantage, là où le poids de Monte-Carlo exigeait l'intégralité du reste de l'épisode.

<!--en:c7d73386-->
En cours d'entraînement, $\hat{V}$ n'est pas égal à $V^\pi$, et $\delta_t$ constitue alors une estimation biaisée de l'avantage. L'identité de moyenne nulle de la :numref:`sec_baselines` indique que toute quantité fixée avant l'action peut être retranchée du poids sans déplacer l'espérance du gradient. Cela couvre $\hat{V}(s_t)$, qui ne dépend que de l'état courant. En revanche, cela ne couvre pas $\hat{V}(s_{t+1})$, qui dépend de l'action par l'intermédiaire de l'état suivant : l'erreur du critique sur les états auxquels conduisent les actions s'introduit donc dans la mise à jour sous forme de biais (exercice :exref:`ex_actor-critic-why-baseline-argument-does`). Ce biais s'ajoute à la distorsion qu'introduit déjà l'omission de $\gamma^t$ (:numref:`sec_baselines`).

<!--en:96072dab-->
La mise à jour propre du critique est une évaluation de politique échantillonnée. Dans la :numref:`sec_valueiter`, l'évaluation de politique appliquait l'opérateur d'espérance de Bellman, dont le point fixe est $V^\pi$. Ajuster par régression $\hat{V}(s_t)$ vers $r_t + \gamma \hat{V}(s_{t+1})$ remplace cette espérance par une transition échantillonnée, tout comme le Q-learning remplaçait la mise à jour d'optimalité par un échantillon. Le critique estime la valeur de la politique courante et l'acteur améliore la politique au regard de cette estimation : l'architecture acteur-critique constitue ainsi une forme approchée de l'itération généralisée sur les politiques de la :numref:`sec_valueiter`. Comme la cible de régression contient $\hat{V}$ lui-même, le gradient est pris à travers la prédiction $\hat{V}(s_t)$ et non à travers la cible. Une telle mise à jour est appelée pas de *semi-gradient* : sa mise à jour en espérance n'est le gradient d'aucune fonction objectif fixe.

<!--en:99f26d2f-->
### L'exemple de la chaîne

<!--en:31745466-->
Quelle part de variance le bootstrapping supprime-t-il, et quel biais ajoute-t-il ? Une petite chaîne permet de répondre aux deux questions sous forme fermée. Considérons dix états $0, 1, \ldots, 9$. Depuis l'état $s$, l'agent passe toujours en $s+1$, et la transition issue de l'état $9$ met fin à l'épisode et rapporte $1$. Chaque récompense est entachée d'un bruit gaussien indépendant d'écart-type $\sigma = 0.15$, et $\gamma = 0.97$. Le critique commet l'erreur $e(s) = 0.5\,(1 - s/9)^2$ : forte au départ, nulle à la fin. L'apprentissage TD à partir d'une initialisation nulle tend naturellement à produire des erreurs de cette allure, car la récompense finale atteint d'abord les derniers états.

<!--en:92c5f040-->
Une cible qui échantillonne $n$ récompenses puis s'appuie par bootstrapping sur le critique à l'état $n$ hérite de l'erreur actualisée du critique en cet état ainsi que du bruit de $n$ récompenses. Son biais et sa variance valent

<!--en:ab8a113b-->
pour $n \leq 9$ ; la cible de Monte-Carlo, $n = 10$, est sans biais. Pour $n = 1$, le biais vaut $0.38$ et la variance $0.02$ ; pour $n = 10$, le biais est nul et la variance vaut $0.17$. L'erreur quadratique moyenne, somme du carré du biais et de la variance, descend de $0.17$ en $n = 1$ à $0.10$ en $n = 4$, avant de remonter à $0.17$ en $n = 10$.

<!--en:122b1dfc-->
La profondeur optimale se situe à l'intérieur de l'intervalle parce que des cibles plus profondes s'appuient sur des états mieux connus. Un critique commettant la même erreur de $0.5$ en chaque état rendrait l'erreur monotone sur l'ensemble des profondeurs utilisant le bootstrapping (exercice :exref:`ex_actor-critic-optimal-bootstrap-depth`). La :numref:`fig_rl_td_mc_spectrum` représente cette famille de cibles ainsi que les courbes mesurées.

<!--en:604231de-->
![La famille des cibles par bootstrapping. À gauche : diagrammes de mise à jour de profondeur un, deux, $n$ et jusqu'à la terminaison, où le nœud vert marque l'état auquel la cible cesse d'échantillonner pour se fier au critique, accompagnés des poids $(1-\lambda)\lambda^{n-1}$ que leur attribue le $\lambda$-retour de cette section pour $\lambda = 0.9$ ; à droite : biais, variance et erreur quadratique moyenne de la cible de profondeur $n$ sur la chaîne à dix états du texte, mesurés sur $20{,}000$ trajectoires, avec l'erreur minimale atteinte en $n = 4$.](../img/mdl-rl-td-mc-spectrum.svg)

<!--en:20898e9e-->
## La mise à jour acteur-critique

<!--en:ddede46d-->
### Deux mises à jour à partir d'un seul nombre

<!--en:cc5eb809-->
Les deux apprenants se mettent désormais à jour à partir du même scalaire. Notons $w$ les paramètres du critique et $\hat{V}_w$ sa fonction de valeur. Après la transition $(s_t, a_t, r_t, s_{t+1})$, les deux mises à jour s'écrivent

<!--en:ff5bbda5-->
avec une taille du pas $\alpha$ pour le critique, comme pour l'apprentissage TD à la :numref:`sec_qlearning`, et $\eta$ pour l'acteur, comme pour le gradient de politique à la :numref:`sec_policygradient`. La mise à jour du critique est le pas de semi-gradient vers la cible à une étape. Celle de l'acteur est le pas de gradient de politique de la :numref:`sec_baselines` pondéré par $\delta_t$. Un seul nombre remplit ces deux fonctions : $\delta_t$ indique au critique de combien sa prédiction s'est trompée, et indique à l'acteur si l'action qui vient d'être prise s'est avérée meilleure ou moins bonne que ne l'attendait le critique (:numref:`fig_rl_actor_critic_loop`). Comme $\delta_t$ ne requiert qu'une unique transition, l':eqref:`eq_actor_critic` peut être appliquée à chaque pas pendant que l'agent agit, exactement comme le Q-learning mettait à jour sa table, sans attendre la fin d'un épisode pour commencer à apprendre.

<!--en:f4b5f9c3-->
![La boucle acteur-critique : une transition produit une erreur TD, qui corrige la prédiction du critique et pondère le pas de l'acteur.](../img/mdl-rl-actor-critic-loop.svg)

<!--en:e8e0fe5e-->
La cible du critique se déplace avec les deux réseaux. Un pas de l'acteur modifie les valeurs que le critique doit prédire, et un pas du critique modifie ses propres cibles. Si l'acteur évolue plus vite que le critique ne peut le suivre, l'acteur se trouve pondéré par les erreurs d'un critique obsolète. :citet:`Konda.Tsitsiklis.2000` ont démontré que l'algorithme acteur-critique converge, pour des critiques linéaires et des tailles de pas décroissantes, lorsque les tailles de pas du critique décroissent plus lentement que celles de l'acteur, de sorte que le critique reste calé sur la politique courante. La boucle ci-dessous produit le même effet en accordant au critique plusieurs passes de régression par lot.

<!--en:7c44dbb7-->
### La boucle par lots

<!--en:b092719b-->
Le code n'applique pas l':eqref:`eq_actor_critic` après chaque transition. Il conserve les lots de huit épisodes de la :numref:`sec_deeprl` et modifie le traitement appliqué à chaque lot. Le critique effectue d'abord `critic_steps` passes de régression vers les cibles à une étape du lot, en recalculant ces cibles à partir du critique courant avant chaque passe. Ajuster une régression sur des cibles contenant les propres prédictions du régresseur s'appelle du *TD ajusté* (fitted TD), et recalculer les cibles en fait une cible mouvante. L'acteur effectue ensuite un unique pas pondéré par les erreurs TD du critique réajusté. Nous appelons cette boucle un acteur-critique par lots à une étape. Son cousin le plus célèbre est l'acteur-critique à avantage proposé par :citet:`Mnih.Badia.Mirza.ea.2016`, qui pondère ce même score par des avantages à $n$ étapes et y ajoute un bonus d'entropie. La version originale, A3C, faisait tourner de nombreux travailleurs de façon asynchrone. La forme synchrone aujourd'hui utilisée dans les implémentations, *A2C*, effectue un unique pas de gradient conjoint par collecte réalisée en parallèle sur de nombreux environnements.

<!--en:1f4f8c02-->
Le poids de l'acteur est l'erreur TD brute, non normalisée au sein du lot comme l'était le poids de Monte-Carlo de la :numref:`sec_deeprl`, en raison de la manière dont Adam met ses pas à l'échelle. Adam divise chaque coordonnée du gradient par la racine carrée d'une moyenne mobile de ses carrés passés, moyenne qui, avec le facteur d'oubli par défaut, garde la mémoire d'environ un millier de pas, soit davantage que nos 150 mises à jour. Ses premiers pas ont donc sensiblement la même amplitude quelle que soit l'échelle des poids, et les pas ultérieurs ne diminuent que lorsque les gradients passent sous leur amplitude initiale. À mesure que le critique progresse, l'écart-type des erreurs TD passe d'environ $3$ en début d'entraînement à $0.1$ ou moins à l'approche du plafond, où elles ne reflètent plus guère que le bruit propre du critique, et les pas d'Adam diminuent avec elles, d'un facteur d'environ huit sur l'ensemble d'une exécution. Des erreurs TD normalisées maintiendraient le gradient proche de son amplitude initiale, et Adam continuerait d'effectuer de grands pas dans des directions dictées par ce bruit (exercice :exref:`ex_actor-critic-gradient-norms`).

<!--en:6a7b0bff-->
En début d'entraînement, les poids bruts, et avec eux le gradient de l'acteur, sont plus grands que ne le donnerait un poids normalisé. Nous plafonnons la norme du gradient à $0.5$, valeur usuelle. Sous Adam, cet écrêtage ne limite pas directement l'amplitude d'un pas ; il limite le poids de ces grands premiers lots dans les moyennes mobiles d'Adam. La fonction `policy_step_clip` reprend `policy_step` de la :numref:`sec_imitation`, soit un pas de gradient sur les log-probabilités pondérées des actions du lot, en y ajoutant ce plafond ; elle renvoie la norme mesurée avant écrêtage.

<!--en:1830f367-->
La perte seule est `actor_loss`, que réutilise la sonde en fin de section.

<!--en:66a1198b-->
`policy_step_clip` complète son lot jusqu'à une longueur de palier avec `d2l.padded`, tout comme `d2l.policy_step`, afin que la fonction compilée `_actor_pass` soit réutilisée sur des lots de longueurs différentes ; le masque exclut de la perte les lignes de remplissage. Le gradient seul est `actor_grads`, que réutilise la sonde en fin de section.

<!--en:57ed6861-->
`train` constitue la boucle d'entraînement. Chaque mise à jour collecte un lot avec `d2l.rollout`, demande à une fonction `weight(ac, b)` le poids de l'acteur à chaque pas du lot `b`, effectue un pas d'acteur écrêté avec ces poids, puis produit le nombre de pas d'environnement effectués jusque-là, le retour moyen du lot et la norme du gradient de l'acteur avant écrêtage. La fonction de pondération ajuste également le critique, de sorte que la boucle demeure identique pour tous les estimateurs de cette section et que seul le poids change. Le poids acteur-critique est `td_weight` : `d2l.fit_value` (:numref:`sec_deeprl`) effectue un pas d'Adam sur l'erreur quadratique entre les prédictions du critique et un vecteur cible, `ac.value_np` évalue le critique sur un lot d'états, et à l'issue des passes du critique le poids est l'erreur TD brute du critique réajusté.

<!--en:d2c40009-->
Ajuster le critique avant de calculer les poids de l'acteur relève d'un choix d'architecture. A2C et la plupart des implémentations de GAE calculent les erreurs TD à l'aide du critique qui était actif lors de la collecte du lot, puis mettent à jour les deux réseaux ensuite. Avec un seul pas de critique par collecte, comme dans A2C, l'ordre importe peu. Avec vingt passes par lot, en revanche, il peut compter : le critique réajusté est nettement plus proche de $V^\pi$ sur les états mêmes du lot, si bien que les poids de l'acteur, qui reposent ici entièrement sur le critique, portent moins son erreur (l'exercice :exref:`ex_actor-critic-critic-passes` compare ces deux ordres).

<!--en:efed8168-->
Le renouvellement des lots aide le critique d'une seconde manière. Chaque lot provient de la politique courante et des états qu'elle visite, de sorte qu'une erreur du critique qui affecte le comportement courant a toutes les chances de rencontrer des transitions pertinentes dès le lot suivant. Cette rétroaction ne garantit toutefois pas la convergence : l'apprentissage TD par semi-gradient avec un critique non linéaire peut diverger même sur les données de sa propre politique :cite:`Tsitsiklis.VanRoy.1997`. Entraînée sur des transitions rejouées issues d'anciennes politiques, cette même mise à jour réunit approximation de fonctions, bootstrapping et données hors politique, soit la *triade mortelle* décrite par :citet:`Sutton.Barto.2018`, et la divergence devient fréquente ; la :numref:`sec_dqn` traite ce cas.

<!--en:1fcf03a6-->
### Poids par bootstrapping et poids de Monte-Carlo sur CartPole

<!--en:0761e890-->
Le poids obtenu par bootstrapping apprend-il plus vite que le poids de Monte-Carlo qu'il remplace ? Notre point de comparaison est REINFORCE muni d'une ligne de base apprise, la boucle de la :numref:`sec_deeprl`, réécrite sous la forme d'une seconde fonction de pondération, `mc_weight`, afin que les deux branches partagent toutes les autres lignes de code. Deux précautions supplémentaires garantissent que seul le poids diffère : le pas de l'acteur passe par `policy_step_clip`, et le critique effectue le même nombre `critic_steps` de passes de régression par lot, ici vers les cibles fixes de Monte-Carlo $\hat{G}_t$. Comme dans la :numref:`sec_deeprl`, `truncation_bootstrap` ajoute à la récompense future cumulée la valeur actualisée du critique lors d'une coupure par limite de temps, `d2l.standardize` normalise les poids au sein du lot, et ces poids sont calculés avant les passes du critique ; l'acteur et le critique étant deux réseaux distincts, cet ordre ne modifie pas le pas de l'acteur.

<!--en:980df5ed-->
Nous entraînons trois graines aléatoires pour chaque méthode et traçons le retour moyen du lot en fonction du nombre de pas d'environnement, mesure de coût retenue dans toute la suite du chapitre. La fonction `d2l.plot_curves` (:numref:`sec_utils`) trace la médiane sur les graines entourée d'une bande allant de la graine minimale à la graine maximale. Les différentes graines effectuant un nombre variable de pas par mise à jour, `d2l.on_grid` interpole au préalable chaque exécution sur une grille commune de pas.

<!--en:3b5e8dd5-->
Entraînons maintenant la branche `'actor-critic'` avec `td_weight` sur les trois mêmes graines, interpolons les deux branches sur une grille commune de pas `grid` à l'aide de `d2l.on_grid`, et traçons le retour médian par lot ainsi que la bande min-max entre graines :

<!--en:f16fd4b4-->
Pour lire le graphique graine par graine, nous comptons le nombre de pas nécessaires à chaque exécution avant que le retour moyen de ses dix derniers lots n'atteigne pour la première fois 450, ainsi que la fréquence à laquelle le plafond sur le gradient de l'acteur s'est déclenché. La fonction `steps_to` repère le premier pas vérifiant ce critère dans les lignes d'une exécution ; la :numref:`sec_sac` la réutilisera.

<!--en:0312f550-->
Appliquer `steps_to(run, 450, 10)` à chaque graine de `runs` résume combien de milliers de pas d'environnement il faut à chaque branche pour maintenir un retour moyen de 450 sur dix lots, ainsi que la proportion de mises à jour où la norme du gradient de l'acteur a dépassé `grad_clip` :

<!--en:b9e5d5a6-->
Le poids de Monte-Carlo atteint le plafond en premier sur au moins deux des trois graines représentées. Trois graines constituent un petit échantillon ; sur 40 graines, avec les mêmes vingt passes de critique par lot, REINFORCE a atteint 450 en premier sur au moins 35 d'entre elles, avec typiquement un sixième à un tiers de pas d'environnement en moins, et aucune exécution de REINFORCE n'a terminé loin sous le plafond, contre deux pour l'acteur-critique. L'écrêtage s'active sur un cinquième à deux cinquièmes des mises à jour de l'acteur-critique et sur aucune de celles de REINFORCE, dont les poids normalisés maintiennent un gradient de faible norme.

<!--en:a9273f04-->
Sur CartPole, le bootstrapping ne rend même pas les exécutions plus régulières. La récompense vaut de manière déterministe $+1$ à chaque pas, et le bootstrapping à la limite de temps remplace déjà la longue queue de chaque épisode tronqué par la valeur du critique, si bien que le poids de Monte-Carlo est beaucoup moins bruité que dans le pire des cas. Ce qui subsiste est le biais du critique, maximal tant que le critique est jeune, précisément la phase durant laquelle l'acteur-critique prend du retard. Le signal uniforme $\delta_t \approx 1$ d'un critique non entraîné en illustre le cas extrême.

<!--en:d1790810-->
### Les deux poids mesurés sur des lots partagés

<!--en:f72fef94-->
Si le bootstrapping n'accélère pas l'apprentissage ici, que modifie-t-il exactement ? Mesurons les deux poids sur les mêmes lots. La cellule ci-dessous relance la branche acteur-critique pour une graine à l'aide d'une fonction de pondération qui appelle `td_weight` et enregistre en outre, à chaque mise à jour, l'écart-type de l'erreur TD ainsi que celui de l'avantage de Monte-Carlo `A_mc`, c'est-à-dire le poids de `mc_weight` avant normalisation.

<!--en:72302ea0-->
À partir de `trace`, nous comparons l'écart-type médian de l'erreur TD à celui de l'avantage de Monte-Carlo sur les 10 premières et les 50 dernières mises à jour, calculons le rapport médian de leurs variances et traçons les deux variances par lot sur une échelle logarithmique :

<!--en:ba2de90c-->
Sur les mêmes transitions, l'avantage de Monte-Carlo présente un écart-type deux à trois fois supérieur à celui de l'erreur TD lors des premières mises à jour, soit une variance cinq à dix fois plus élevée, et sur l'ensemble de l'exécution sa variance vaut quelques dizaines de fois celle de l'erreur TD ; l'échelle du graphique est logarithmique. L'erreur TD ne dépend que d'une récompense et d'une transition ; l'avantage de Monte-Carlo dépend de toutes les récompenses et transitions restantes de l'épisode. Les deux variances chutent brutalement dès que presque chaque épisode atteint la coupure à 500 pas : celle de l'erreur TD parce que le critique est alors précis, et celle de l'avantage de Monte-Carlo parce que le bootstrapping remplace la queue de chaque épisode coupé par la valeur du critique.

<!--en:f0bcf2cd-->
La réduction de variance est bien réelle, mais sur CartPole ce n'est pas la variance qui limite l'apprentissage. REINFORCE moyenne huit épisodes par mise à jour et normalise ses poids, ce qui suffit avec une ligne de base bien ajustée ; le biais du critique, en revanche, freine chaque mise à jour tant que le critique n'a pas comblé son retard.

<!--en:ab85078d-->
L'atout durable du bootstrapping est structurel : l'erreur TD ne demande qu'une seule transition, de sorte qu'une mise à jour peut intervenir avant la fin de l'épisode. Dans une tâche continue, le retour complet n'arrive jamais, et dans une tâche dont les épisodes durent des milliers de pas, huit épisodes par mise à jour exigent des dizaines de milliers de pas. Là, un critique est l'unique option (l'exercice :exref:`ex_actor-critic-fully-online` en construit la version entièrement en ligne). Entre ces deux extrêmes existe un curseur : procéder au bootstrapping au bout de plusieurs pas plutôt qu'un seul, afin de conserver l'essentiel du gain en variance tout en subissant moins le biais du critique.

<!--en:edef40c8-->
## Retours multi-étapes et GAE

<!--en:46000c1f-->
### Retours à n étapes

<!--en:aa091060-->
La cible à une étape et le retour de Monte-Carlo constituent les deux extrémités d'une même famille. Incluons $n$ récompenses échantillonnées avant de procéder au bootstrapping à partir du critique :

<!--en:bae22576-->
et utilisons $\hat{G}^{(n)}_t-\hat{V}(s_t)$ comme estimation de l'avantage. Pour $n=1$, on retrouve $\delta_t$ ; lorsque $n$ atteint la fin de l'épisode, on retrouve l'avantage de Monte-Carlo. Chaque pas supplémentaire actualise l'erreur du critique d'un facteur $\gamma$ de plus et l'évalue en un état ultérieur, tout en ajoutant une récompense et une transition échantillonnées. C'est exactement le compromis observé sur l'exemple de la chaîne, où $n = 4$ réalisait le meilleur équilibre.

<!--en:b3c92ca0-->
### Le $\lambda$-retour et l'identité de télescopage

<!--en:16327494-->
Plutôt que de fixer une unique profondeur, nous pouvons les moyenner toutes à l'aide de poids géométriques qui rendent cette moyenne facile à calculer :

<!--en:c7187455-->
La somme des poids $(1-\lambda)\lambda^{n-1}$ vaut un. En $\lambda = 0$, tout le poids porte sur l'estimation à une étape. Sur un épisode qui se termine, toute profondeur dépassant la fin coïncide avec l'avantage de Monte-Carlo, de sorte que lorsque $\lambda \to 1$ le mélange tend vers l'avantage de Monte-Carlo. Écrit sous cette forme, l'estimateur semble exiger le calcul séparé de chaque profondeur. Il n'en est rien, car le mélange se simplifie par télescopage.

<!--en:4aa5f413-->
**Proposition.** Ce mélange est égal à une somme actualisée d'erreurs TD :

<!--en:42612293-->
**Démonstration.** Chaque profondeur se télescope en une somme d'erreurs TD : $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l} = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t) = \hat{G}^{(n)}_t - \hat{V}(s_t)$, les termes intérieurs en $\hat{V}$ s'annulant deux à deux. Substituons cette expression dans l':eqref:`eq_lambda_return` et intervertissons les deux sommes : le couple $(n, l)$ tel que $l < n$ apporte la contribution $(1-\lambda)\lambda^{n-1} \gamma^l \delta_{t+l}$, d'où $\hat{A}^{\textrm{GAE}}_t = \sum_{l \ge 0} \gamma^l \delta_{t+l}\, (1-\lambda) \sum_{n \ge l+1} \lambda^{n-1}$. La somme géométrique intérieure vaut $\lambda^l$. $\blacksquare$

<!--en:8f706c1a-->
Cette identité transforme une moyenne sur toutes les profondeurs en une unique passe arrière sur l'épisode, linéaire en sa longueur, qui est la manière dont les implémentations la calculent :cite:`Schulman.Moritz.Levine.ea.2016`. Sur une tâche épisodique, les sommes s'arrêtent à la terminaison, où $\hat{V} = 0$ et où plus aucune récompense ne suit : tous les $\delta$ au-delà de la fin sont donc nuls et la somme infinie coïncide avec la somme finie.

<!--en:46601a7f-->
### GAE comme balayage arrière

<!--en:17bbaeda-->
La somme de l':eqref:`eq_gae_deltas` fournit directement un algorithme d'*estimation généralisée de l'avantage* (GAE) : calculer les erreurs TD, puis les accumuler à rebours avec le facteur $\gamma\lambda$, en repartant de zéro à chaque frontière d'épisode. La méthode `Batch.backward_scan` de la :numref:`sec_baselines`, qui calcule la récompense future cumulée selon la récurrence $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$, implémente déjà exactement cette récurrence ; seuls son entrée et son facteur changent.

<!--en:8660bcf5-->
Les deux extrémités constituent des identités que nous pouvons vérifier sur un lot. En $\lambda = 0$, le balayage renvoie directement les erreurs TD. En $\lambda = 1$, sur des épisodes qui se terminent, le télescopage va jusqu'à la terminaison et renvoie la récompense future cumulée diminuée de la ligne de base, soit l'avantage de Monte-Carlo de la :numref:`sec_baselines`.

<!--en:2544e4b6-->
L'identité en $\lambda = 1$ suppose que les épisodes se terminent effectivement. Sur un épisode interrompu par la limite de temps, `gae` amorce par bootstrapping le futur manquant à travers sa dernière erreur TD, tandis que `reward_to_go` traite le futur comme vide tant que `truncation_bootstrap` ne l'a pas réintégré ; la politique non entraînée ci-dessus laisse tomber le pendule bien avant la limite de temps, si bien que l'assertion est vérifiée. Cette même somme arrière admet une formulation en ligne, TD($\lambda$), qui entretient une *trace d'éligibilité* décroissante par paramètre du critique et convient aux agents apprenant au fil d'un flux continu sans stocker d'épisodes :cite:`Sutton.1988,Elsayed.Vasan.Mahmood.2024`.

<!--en:91dc9a94-->
## Biais et variance du $\lambda$-retour

<!--en:82cd75cc-->
### Balayage de $\lambda$

<!--en:486bd1cc-->
Quelle valeur de $\lambda$ entraîne le mieux ? Ce réglage requiert un nouveau poids ainsi qu'une nouvelle cible pour le critique. L'acteur est pondéré par l'avantage GAE, et le critique est ajusté vers le $\lambda$-retour, somme de l'avantage et de la valeur de référence depuis laquelle il est mesuré, que calcule `lambda_return` ; en $\lambda = 0$, on retrouve la cible à une étape de `td_weight`. La :numref:`sec_ppo` ajuste son critique de la même manière.

<!--en:043131ee-->
`gae_weight(lam)` renvoie la fonction de pondération associée à une position du curseur, et `gae_run` entraîne une graine avec celle-ci. Contrairement à `td_weight`, le poids est normalisé, car au voisinage de $\lambda = 1$ il possède l'échelle de l'avantage de Monte-Carlo, dont la variance atteint plusieurs dizaines : des poids bruts déclencheraient l'écrêtage pour les grands $\lambda$ et non pour les petits $\lambda$. Le budget est volontairement court, 50 mises à jour de quatre épisodes, afin que la comparaison mette en évidence quel estimateur aide le mieux un agent dont le critique est encore en cours d'apprentissage.

<!--en:0b1ad7ca-->
Pour chaque valeur de $\lambda$ dans `sweep`, nous indiquons la meilleure moyenne glissante du retour sur 20 mises à jour par graine (ainsi que la médiane entre graines) et traçons le retour médian par lot au fil des 50 mises à jour :

<!--en:e8a07d4c-->
En médiane sur les graines, $\lambda = 0$ et $\lambda = 0.5$ plafonnent sur une meilleure fenêtre de 20 mises à jour autour de 150 à 250, bien en deçà du maximum, tandis que $\lambda \geq 0.9$ monte environ deux fois plus haut. Les graines individuelles se chevauchant de part et d'autre de cette frontière, nous comparons les médianes. Sur un budget court, le critique reste imprécis pendant l'essentiel de l'entraînement, et ce sont les estimateurs qui s'appuient le moins sur lui qui apprennent le plus vite. Nous retrouvons sous un autre angle la comparaison précédente sur CartPole : le biais d'un jeune critique y coûte plus cher que la variance qu'il retire.

<!--en:86166ce3-->
### Sonde à politique figée

<!--en:3c5c641a-->
Les courbes d'entraînement mêlent la qualité de l'estimateur à l'optimisation et à l'évolution de la distribution des données. Pour étudier l'estimateur isolément, nous figeons un agent partiellement entraîné, tirons un grand nombre de lots à paramètres constants et comparons l'estimation du gradient de politique pour chaque $\lambda$ à une valeur de référence. Cette référence est la moyenne des estimations en $\lambda = 1$ sur l'ensemble des tirages. Lorsque les épisodes se terminent avant la limite de temps, elle approche le gradient de Monte-Carlo sans biais sans nécessiter de modèle de l'environnement (l'exercice :exref:`ex_actor-critic-lambda-return-recursion` traite le cas des épisodes tronqués). La fonction `grad_vec` renvoie sous forme de vecteur plat le gradient des log-probabilités pondérées d'un lot.

<!--en:5e036e65-->
Ensuite, `freeze` entraîne un nouvel agent avec `td_weight` durant `warmup=40` mises à jour acteur-critique (environ un quart d'un entraînement complet), afin d'examiner ses estimations de gradient de politique pendant que son critique est encore imprécis :

<!--en:7eb39b9b-->
La fonction `probe` tire 200 lots de quatre épisodes auprès d'un agent figé et renvoie, pour chaque $\lambda$, le biais de l'estimation moyenne ainsi que la variance d'une estimation isolée, le biais étant rapporté à la norme de la référence et la variance au carré de cette norme. Leur somme, carré du biais plus variance, représente l'erreur quadratique moyenne attendue d'un tirage.

<!--en:23827e43-->
Un agent figé unique ne constitue qu'une réalisation parmi bien d'autres, et le meilleur $\lambda$ pour un agent donné dépend du degré d'erreur propre à son critique. Nous figeons donc huit agents et rapportons, pour chaque $\lambda$, la médiane sur ces agents du biais, de la variance et de l'erreur divisée par l'erreur du même agent en $\lambda = 1$ :

<!--en:638662b0-->
Sur l'ensemble des huit agents figés, l'erreur médiane est minimale en $\lambda = 0.9$ ou $0.95$, où elle vaut environ la moitié aux trois cinquièmes de l'erreur en $\lambda = 1$. Elle se situe également sous l'erreur en $\lambda = 0$, avec une marge qui fluctue fortement d'une exécution à l'autre. De $\lambda = 0$ à $\lambda = 1$, le biais tombe à zéro tandis que la variance est multipliée par plus de dix, l'essentiel de cette hausse survenant lors du dernier pas, lorsque le poids $(\gamma\lambda)^l$ des erreurs TD lointaines cesse de décroître rapidement. Les agents pris individuellement varient : la plupart atteignent leur erreur minimale en $0.9$ ou $0.95$, et chez les autres un $\lambda$ plus petit l'emporte, conformément à ce que prédit la proposition ci-dessous lorsque le critique est déjà précis. La ligne $\lambda = 1$ présente un biais nul par construction, puisque sa propre moyenne sert de référence. La valeur par défaut courante dans les implémentations de PPO est $\lambda = 0.95$ :cite:`Schulman.Wolski.Dhariwal.ea.2017`.

<!--en:34b39483-->
### L'origine de l'optimum intérieur

<!--en:32ec377b-->
Pourquoi le meilleur $\lambda$ se situe-t-il strictement entre les deux extrémités ? Le cas d'un critique parfait en livre la clé par contraste.

<!--en:6bb1fa9a-->
**Proposition.** Supposons le critique exact, $\hat{V} = V^\pi$, et les épisodes sans limite de temps. Alors tout $\lambda$ fournit une estimation sans biais de $A^\pi(s_t, a_t)$, et

<!--en:f8357cbe-->
de sorte que l'erreur de l'estimation est minimale en $\lambda = 0$.

<!--en:e7d3026d-->
**Démonstration.** Avec un critique exact, l'erreur TD en tout état est d'espérance conditionnelle nulle sachant cet état : $\mathbb{E}[\delta_{t+l} \mid s_{t+l}] = \sum_a \pi(a \mid s_{t+l})\, Q^\pi(s_{t+l}, a) - V^\pi(s_{t+l}) = 0$, en moyennant sur l'action l'identité de la section précédente. Par la propriété de Markov, cette nullité reste vraie conditionnellement à tout l'historique jusqu'en $s_{t+l}$, lequel inclut pour $l \geq 1$ l'état $s_t$, l'action $a_t$ ainsi que toutes les erreurs TD antérieures. Chaque terme d'indice $l \geq 1$ dans l':eqref:`eq_gae_deltas` est donc d'espérance nulle sachant $(s_t, a_t)$, et l'espérance de l'estimateur vaut $\mathbb{E}[\delta_t \mid s_t, a_t] = A^\pi(s_t, a_t)$. Pour $k < l$, le terme croisé $\mathbb{E}[\delta_{t+k}\, \delta_{t+l} \mid s_t, a_t]$ s'annule pour la même raison, ne laissant que la somme des carrés. Chaque terme carré étant positif et son coefficient $(\gamma\lambda)^{2l}$ croissant avec $\lambda$ tandis que l'espérance demeure inchangée, l'erreur quadratique moyenne croît avec $\lambda$. $\blacksquare$

<!--en:c426439a-->
Avec un critique exact, la queue échantillonnée n'ajoute que du bruit, et l'erreur TD à une étape est optimale. Un optimum intérieur mesure par conséquent l'imperfection du critique : il n'existe que parce que le critique se trompe, et doit se déplacer vers $\lambda = 0$ à mesure que le critique s'améliore, ce que vérifie l'exercice :exref:`ex_actor-critic-bias-of-gae` à politique figée. En ce sens, le choix usuel $\lambda = 0.95$ traduit le degré typique de précision atteint par un critique en cours d'entraînement.

<!--en:dda65763-->
### Critique ou ligne de base de groupe

<!--en:76c9f2ba-->
Un critique appris constitue une première façon d'estimer l'avantage. La :numref:`sec_baselines` en a présenté une autre, la ligne de base de groupe, qui compare entre eux plusieurs échantillons issus d'un même état initial. Le choix entre les deux découle directement du compromis analysé dans cette section. Un critique est le meilleur estimateur lorsque des récompenses arrivent à chaque pas, que les épisodes sont longs et que l'évaluation des états est peu coûteuse : son erreur diminue au fil de l'apprentissage, et il autorise une mise à jour avant la fin de l'épisode. Une ligne de base de groupe est préférable lorsque chaque épisode s'achève sur une unique récompense finale et que les échantillons sont coûteux, comme lorsqu'un modèle de langage répond à une instruction générative (prompt) et qu'un vérificateur note la réponse. Un critique devrait alors prédire la note finale à partir de chaque préfixe de chaque réponse, problème de régression ardu en soi, tandis que les autres réponses générées pour la même instruction fournissent une ligne de base sans second réseau. C'est ce choix qu'opère GRPO, dont les poids ont été établis à la :numref:`sec_baselines`.

<!--en:0177a1e8-->
En pratique, les implémentations acteur-critique déployées ne collectent pas non plus d'épisodes complets. Elles font avancer de nombreux environnements en parallèle sur un nombre fixe de pas, tronquent chaque segment à cet horizon que ses épisodes soient terminés ou non, puis effectuent la mise à jour. Cette coupure est traitée comme une limite de temps : la dernière erreur TD d'un segment inachevé s'appuie par bootstrapping sur la valeur du critique au point de coupure, exactement comme le fait `td_target` sur un épisode tronqué, et le balayage arrière de `gae` redémarre à chaque coupure. Des segments de longueur fixe rendent l'intervalle entre deux mises à jour indépendant de la durée des épisodes, exploitant enfin la propriété structurelle du bootstrapping que des lots d'épisodes entiers laissaient inutilisée.

<!--en:cd5cc470-->
Nous savons désormais mettre à jour une politique à partir d'une unique transition et doser la part de queue échantillonnée conservée : l'erreur TD pour un seul pas, le $\lambda$-retour pour un mélange géométrique de toutes les profondeurs, et GAE pour évaluer ce mélange en une seule passe arrière. Sur CartPole, le meilleur réglage conserve l'essentiel de la queue, avec $\lambda$ proche de $0.95$, parce que le critique reste jeune durant une grande partie de l'entraînement. Deux limites de la :numref:`sec_deeprl` demeurent toutefois : chaque lot ne sert qu'à un seul pas de l'acteur avant d'être jeté, et rien ne borne l'ampleur du déplacement imposé à la politique par ce pas. La :numref:`sec_ppo` s'attaque à ces deux questions.

<!--en:30ac03ff-->
## Résumé

<!--en:e63e70cc-->
Une méthode acteur-critique pondère le gradient de politique par l'erreur TD d'un critique appris au lieu du retour échantillonné. Avec un critique exact, l'erreur TD fournit un échantillon sans biais de l'avantage sur une seule transition ; avec un critique appris, elle échange la variance de la queue échantillonnée contre le biais du critique, tandis que la mise à jour propre du critique est un pas de semi-gradient d'évaluation de politique échantillonnée. Sur CartPole, à budgets égaux pour le critique, le poids de Monte-Carlo atteint le plafond en moins de pas d'environnement, car le biais d'un jeune critique nuit davantage que la variance qu'il supprime ; l'avantage durable du bootstrapping tient au fait qu'une mise à jour n'exige aucun épisode terminé. Les retours à $n$ étapes et le $\lambda$-retour interpolent entre ces deux poids, et GAE calcule le $\lambda$-retour sous la forme d'un balayage arrière des erreurs TD. À politique figée, l'erreur est minimale vers $\lambda = 0.9$ à $0.95$ ; avec un critique exact, elle serait minimale en $\lambda = 0$, de sorte que cet optimum intérieur mesure l'erreur du critique.

<!--en:2294243a-->
## Exercices

<!--en:010374b1-->
1. **Biais du poids par bootstrapping.** L'identité de moyenne conditionnelle nulle de la :numref:`sec_baselines` permet de retrancher toute fonction $b(s_t)$ de l'état courant du poids appliqué au score $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ sans biaiser le gradient. Notons $e(s) = \hat{V}(s) - V^{\pi}(s)$ l'erreur du critique, avec $e = 0$ aux états terminaux, où les deux valeurs sont nulles.
    1. Montrez que l'erreur TD de l':eqref:`eq_td_error_v` se décompose en $\delta_t = \delta^{\pi}_t + \gamma\, e(s_{t+1}) - e(s_t)$, où $\delta^{\pi}_t$ désigne l'erreur TD du critique exact $V^{\pi}$. L'identité élimine l'un des deux termes d'erreur. Pour l'autre, quelle étape de la démonstration de l'identité est mise en défaut ?
    1. Montrez que le biais du terme au pas $t$, $\mathbb{E}[\delta_t\, \boldsymbol{\psi}_t]$, par rapport à $\mathbb{E}[A^{\pi}(s_t, a_t)\, \boldsymbol{\psi}_t]$ vaut $\gamma\, \mathbb{E}\big[\bar{e}(s_t, a_t)\, \boldsymbol{\psi}_t\big]$ avec $\bar{e}(s, a) = \mathbb{E}[e(s_{t+1}) \mid s_t = s, a_t = a]$. Sous quelle condition sur $e$ ce biais s'annule-t-il ? L'égalité $\hat{V} = V^{\pi}$ est-elle nécessaire ?
    1. Supposons que le critique surestime chaque état non terminal d'une même constante $c > 0$. En un état où une action met fin à l'épisode et l'autre non, quelle action le biais favorise-t-il, et qu'est-ce qui change pour $c < 0$ ? Sur CartPole, qui rapporte $1$ par pas, un critique fraîchement initialisé prédit des valeurs proches de zéro tandis que $V^{\pi}$ est strictement positif. Dans quelle direction ce modèle prédit-il que le biais pousse la politique en début d'entraînement ?
   :exlabel:`ex_actor-critic-why-baseline-argument-does`

<!--en:708dffcc-->
1. [code] **Profondeur optimale de bootstrapping.** Reprenez l'exemple de la chaîne de cette section : $\sigma = 0.15$, $\gamma = 0.97$ et l'erreur du critique $e(s) = 0.5\,(1 - s/9)^2$.
    1. Établissez le biais $\gamma^n e(n)$ et la variance $\sigma^2 (1 - \gamma^{2n}) / (1 - \gamma^2)$ de la cible de profondeur $n$ à partir de l'état $0$. Simulez ensuite $20{,}000$ trajectoires pour chaque profondeur, comparez les erreurs quadratiques moyennes mesurées aux formules et confirmez l'optimum $n = 4$.
    1. Remplacez l'erreur du critique par la constante $e(s) = 0.5$ en tout état non terminal. Montrez que pour $n \leq 9$ l'erreur quadratique moyenne s'écrit

       $$\frac{\sigma^2}{1 - \gamma^2} + \gamma^{2n} \Big( 0.25 - \frac{\sigma^2}{1 - \gamma^2} \Big),$$

       de sorte qu'elle est monotone sur les profondeurs à bootstrapping pour tout $\sigma$. Reste-t-elle monotone une fois incluse la cible de Monte-Carlo $n = 10$ ? Quelles profondeurs peuvent être optimales pour un tel critique, et laquelle est optimale pour $\sigma = 0.15$ ?
    1. Revenez à l'erreur décroissante et déterminez la profondeur optimale pour $\sigma = 0.04$ puis pour $\sigma = 0.3$. Expliquez dans quel sens se déplace l'optimum.
   :exlabel:`ex_actor-critic-optimal-bootstrap-depth`

<!--en:fa7c97df-->
1. [code] **Passes du critique et ordre des mises à jour.** La fonction `td_weight` accorde au critique `critic_steps` passes de régression par lot et recalcule `td_target` avant chaque passe.
    1. Relancez la branche acteur-critique pour `critic_steps` dans $\{1, 5, 20\}$, avec deux graines par réglage, et tracez les courbes. Comment le nombre de passes modifie-t-il la vitesse d'apprentissage et le comportement au voisinage du plafond de $500$ ?
    1. Calculez plutôt la cible une seule fois par lot et ajustez-la avec `d2l.fit_value(ac, b.obs, target, num_steps=critic_steps)`. Entraînez les deux mêmes graines avec $20$ passes. En négligeant la généralisation entre états, de combien de pas en arrière le long d'un épisode l'influence d'une récompense sur $\hat{V}$ peut-elle remonter au cours d'un lot lorsque la cible est fixe ? Jusqu'à combien de pas peut-elle remonter avec une cible recalculée avant chaque passe ? À l'aide de ces deux réponses, expliquez l'écart entre les courbes à cible fixe et à cible recalculée pour $20$ passes.
    1. Déplacez la ligne qui calcule `delta` au-dessus des passes du critique, afin que l'acteur soit pondéré par les erreurs TD du critique qui était actif au moment de la collecte du lot. Entraînez dix graines selon chacun des deux ordres et comptez les exécutions dont la moyenne des dix derniers lots reste inférieure à 300. Pourquoi l'ordre importe-t-il davantage avec vingt passes qu'avec une seule ?
   :exlabel:`ex_actor-critic-critic-passes`

<!--en:74a551db-->
1. **Récurrence du $\lambda$-retour.** Notons $G^{\lambda}_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$ la cible sur laquelle `gae_weight` ajuste le critique.
    1. À partir de l':eqref:`eq_gae_deltas`, montrez que $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma \lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$ au sein d'un épisode, et déduisez-en qu'en tout pas non terminal qui n'est pas le dernier de son épisode,

       $$G^{\lambda}_t = r_t + \gamma \big( (1 - \lambda)\, \hat{V}(s_{t+1}) + \lambda\, G^{\lambda}_{t+1} \big).$$

       Que devient cette récurrence au dernier pas d'un épisode qui se termine, et au dernier pas d'un épisode tronqué par la limite de temps ?
    1. Considérez un épisode tronqué au bout de $T$ pas, et soit $s_T$ sa dernière observation suivante `next_obs`. Montrez qu'au pas $t$ de cet épisode, `b.gae(value_fn, gamma, 1.0)` dépasse `b.reward_to_go(gamma) - value_fn(b.obs)` d'exactement $\gamma^{T-t}\, \hat{V}(s_T)$. Pour un $\lambda$ quelconque, calculez la dérivée de $G^{\lambda}_t$ par rapport à $\hat{V}(s_T)$. Quels pas d'un épisode tronqué la valeur du critique au point de troncature influence-t-elle lorsque $\lambda < 1$ ?
    1. Le poids de $\delta_{t+l}$ dans l':eqref:`eq_gae_deltas` vaut $(\gamma \lambda)^l$. Établissez la demi-vie $\tau$, c'est-à-dire le nombre de pas au bout duquel ce poids est tombé à la moitié de sa valeur en $l = 0$, et évaluez-la pour $\gamma = 0.99$ et $\lambda \in \{0.5, 0.9, 0.95, 1\}$. La variance affichée par la sonde à politique figée croît surtout entre $\lambda = 0.95$ et $\lambda = 1$. Reliez ce phénomène aux demi-vies obtenues.

   *Adapté de Richard S. Sutton et Andrew G. Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf), exercice 12.1 et exercice 12.2.*
   :exlabel:`ex_actor-critic-lambda-return-recursion`

<!--en:b2e3d594-->
1. [extended] **Entièrement en ligne.** ● La mise à jour de l':eqref:`eq_actor_critic` peut être appliquée après chaque transition, sans aucun lot : un pas du critique vers l'unique cible $r_t + \gamma\, \hat{V}(s_{t+1})$, masquée à la terminaison, et un pas de l'acteur pondéré par $\delta_t$ lui-même, comme dans `td_weight`.
    1. Implémentez cette variante en appliquant `d2l.fit_value` et `policy_step_clip` à des tableaux de longueur un. Comptez le nombre de pas d'environnement d'une exécution acteur-critique de `train` et accordez le même budget à la variante en ligne. Entraînez trois graines au taux d'apprentissage par défaut de `ActorCritic.mlp` ainsi qu'à un taux dix fois plus petit, passé via `lr` dans `cartpole_agent`, et comparez les courbes à celles de la boucle par lots.
    1. Des mises à jour successives proviennent désormais d'états consécutifs d'un même épisode. Qu'est-ce qui se dégrade ? Un tampon de rejeu stocke les transitions passées et s'entraîne sur des mini-lots tirés uniformément parmi elles. Lequel de ces défauts corrigerait-il ? Pourquoi la mise à jour par fonction de score de l'acteur ne peut-elle pas simplement s'entraîner sur des transitions rejouées ?
    1. Des environnements parallèles décorèlent les données sans tampon de rejeu :cite:`Mnih.Badia.Mirza.ea.2016`. Faites avancer huit environnements CartPole de concert et effectuez la mise à jour sur chaque tranche de huit transitions, une par environnement. Lequel des défauts cela corrige-t-il, et lequel subsiste ?
   :exlabel:`ex_actor-critic-fully-online`

<!--en:0fd97653-->
1. [code] **Normes du gradient et écrêtage.** ● La norme rapportée par `policy_step_clip` est celle de $\hat{\mathbf{g}} = \frac{1}{N} \sum_t \hat{A}_t\, \boldsymbol{\psi}_t$, où $\hat{A}_t$ est le poids de l'acteur, à savoir l'avantage de Monte-Carlo normalisé dans `mc_weight` et l'erreur TD brute dans `td_weight`, et $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$. La dernière colonne de `runs` l'enregistre à chaque mise à jour.
    1. Comparez la norme médiane des deux branches dans `runs`. En traitant les $N$ termes comme indépendants et identiquement distribués, montrez que

       $$\mathbb{E}\big[\|\hat{\mathbf{g}}\|^2\big] = \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 + \frac{1}{N} \Big( \mathbb{E}\big[\|\hat{A}_t\, \boldsymbol{\psi}_t\|^2\big] - \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 \Big).$$

       Décomposez le poids entre son signal $\mathbb{E}[\hat{A}_t \mid s_t, a_t] - \mathbb{E}[\hat{A}_t \mid s_t]$ et le reste, et montrez que seul le signal contribue à $\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]$. Quel est l'effet d'un reste important dans un poids de variance unité sur cette norme ?
    1. Auprès de l'agent `freeze(0)`, tirez 50 lots de huit épisodes avec `d2l.rollout`. Pour chaque lot, calculez la norme de `grad_vec(ac, b, d2l.standardize(w))` pour l'erreur TD et pour l'avantage de Monte-Carlo `b.reward_to_go(gamma) - ac.value_np(b.obs)`, puis recalculez-la après avoir permuté aléatoirement chaque vecteur de poids au sein du lot. Normaliser les deux poids élimine la différence d'échelle portée par l'erreur TD brute de `td_weight`. Que supprime la permutation ? Comment la norme de chaque estimateur se compare-t-elle à celle de sa version permutée ?
    1. Modifiez la branche acteur-critique pour enregistrer à chaque lot l'écart-type de `delta` (dans `td_weight`) ainsi que la norme de la variation des paramètres de l'acteur induite par le pas (dans `train`). Entraînez dix graines selon trois règles : telle quelle, avec `clip=float('inf')`, et avec `d2l.standardize(delta)` comme poids. Comparez la variation des paramètres sur les dix premières et les cinquante dernières mises à jour sous chaque règle, et comptez les exécutions qui retombent sous une moyenne glissante de 300 après avoir atteint 475. Utilisez les écarts-types enregistrés ainsi que la mise à l'échelle par coordonnée d'Adam pour expliquer pourquoi normaliser un poids qui se contracte vers le bruit du critique peut nuire en fin d'entraînement, et ce que modifie l'écrêtage sous Adam.
   :exlabel:`ex_actor-critic-gradient-norms`

<!--en:405ad163-->
1. [code] **Biais de GAE.** ● L'exercice :exref:`ex_actor-critic-why-baseline-argument-does` a exprimé le biais du poids $\delta_t$ en fonction de l'erreur du critique $e = \hat{V} - V^{\pi}$. Cet exercice étend ce résultat à tout $\lambda$ ; considérez des épisodes qui se terminent, avec $e = 0$ à la terminaison et au-delà.
    1. Montrez que

       $$\hat{A}^{\textrm{GAE}}_t = \sum_{l \geq 0} (\gamma \lambda)^l\, \delta^{\pi}_{t+l} - e(s_t) + (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, e(s_{t+k}),$$

       où $\delta^{\pi}$ désigne l'erreur TD associée à $V^{\pi}$. À l'aide de la proposition sur l'optimum intérieur, déduisez-en que le biais du terme au pas $t$ de l'estimation du gradient vaut $\mathbf{b}(\lambda) = (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, \mathbf{c}_k$ avec $\mathbf{c}_k = \mathbb{E}[e(s_{t+k})\, \boldsymbol{\psi}_t]$.
    1. Supposons $\mathbf{c}_k = q^{k-1} \mathbf{c}_1$ pour un vecteur fixe $\mathbf{c}_1$ et un certain $0 \leq q \leq 1$ : l'influence de l'action sur l'erreur du critique aux états ultérieurs décroît géométriquement. Montrez que $\|\mathbf{b}(\lambda)\| / \|\mathbf{b}(0)\| = (1 - \lambda) / (1 - \gamma \lambda q)$, et évaluez ce rapport pour les valeurs de `lams` en $\gamma = 0.99$ avec $q = 1$ puis $q = 0.9$. Pour chacun des huit agents de la sonde à politique figée, divisez son biais en chaque $\lambda$ par son biais en $\lambda = 0$ et comparez les résultats aux rapports prédits. Quelle valeur de $q$ s'ajuste le mieux ? Si un rapport dépasse $1$, qu'est-ce que cela indique sur les vecteurs $\mathbf{c}_k$ ?
    1. Maintenez fixe la politique de `freeze(0)` et continuez d'ajuster uniquement son critique : exécutez 50 lots supplémentaires de passes du critique sans pas de l'acteur, puis relancez la sonde. Comment évoluent le biais relatif et la valeur de $\lambda$ minimisant l'erreur sur un tirage à mesure que le critique est ajusté plus longtemps à politique fixe ? L'optimum mesuré se déplace-t-il vers la valeur $\lambda = 0$ prédite par la proposition pour un critique exact ?
   :exlabel:`ex_actor-critic-bias-of-gae`

<!--en:741da015-->
[Discussions](https://d2l.discourse.group/t/36801)

<!--en:f3cb366d-->
Méthodes acteur-critique et estimation généralisée de l'avantage<br>**erreur TD comme avantage · critiques à semi-gradient · compromis biais-variance · retours à n étapes · balayage arrière GAE**

<!--en:8e5f789f-->
::: {.slide title="Pourquoi attendre la fin d'un épisode avant de mettre à jour ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:2f0fa2b9-->
- **Le goulot d'étranglement de Monte-Carlo :** pondérer par $\hat{G}_t - \hat{V}(s_t)$ oblige à attendre la terminaison et accumule une forte variance sur tous les pas restants.

<!--en:e6f4c2ec-->
- **La synthèse acteur-critique :** puisque $\hat{V}(s_{t+1})$ prédit déjà $\hat{G}_{t+1}$, on substitue la prédiction du critique à la queue échantillonnée, échangeant la variance du reste de l'épisode contre le biais d'un critique jeune.

<!--en:3ad198c4-->
::: {.slide title="Amorcer par bootstrapping la récompense future cumulée avec un critique"}

<!--en:fea45a4a-->
[L'avantage TD]{.kicker}

<!--en:888d2dc6-->
Développer d'un pas la récurrence de la récompense future cumulée $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ et substituer $\hat{V}(s_{t+1})$ à $\hat{G}_{t+1}$ transforme le poids diminué de la ligne de base $\hat{G}_t - \hat{V}(s_t)$ en l'**erreur de différence temporelle (TD)** :

<!--en:3b4151fc-->
**Terminaison face à la troncature :** le terme de bootstrapping n'est annulé que lorsque `terminated` est vrai ($\hat{V}(s_{\textrm{term}}) = 0$) ; lors d'une coupure `truncated` par limite de temps à 500 pas, le pendule n'est pas tombé et la valeur future reste non nulle.

<!--en:b86ae5e7-->
::: {.slide title="Suivre une transition à la main sur CartPole"}

<!--en:21490583-->
[Intuition concrète]{.kicker}

<!--en:afbbe55f-->
- **Critique calibré ($\hat{V}(s) = 100$) :** survivre donne $\delta_t = 1 + 0.99(100) - 100 = 0$ ; laisser tomber le pendule (`terminated`) donne $\delta_t = 1 + 0 - 100 = -99$.

<!--en:bfd3b994-->
- **Critique fraîchement initialisé ($\hat{V}(s) \approx 0$) :** la survie comme la chute produisent exactement la même erreur TD strictement positive $\delta_t \approx +1$, ce qui n'enseigne rien à l'acteur tant que le critique n'a pas rattrapé son retard.

<!--en:07d7b39a-->
::: {.slide title="Un critique exact fournit un échantillon sans biais de l'avantage"}

<!--en:014e75ac-->
[Fondement théorique]{.kicker}

<!--en:4c2babd6-->
- **L'erreur à l'état courant s'annule :** l'erreur $e(s_t) = \hat{V}(s_t) - V^\pi(s_t)$ ne dépend que de $s_t$ et se moyenne à zéro dans le gradient de politique.

<!--en:eb24e44e-->
- **Couplage par l'état suivant :** l'erreur $\gamma e(s_{t+1})$ dépend de l'action $a_t$ via $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ et biaise la mise à jour de l'acteur.

<!--en:22cb3ce7-->
::: {.slide title="Évaluation de politique par semi-gradient dans le critique"}

<!--en:ae66fdcb-->
[Mécanique du critique]{.kicker}

<!--en:cb73393c-->
- **Mise à jour de Bellman échantillonnée :** ajuste $\hat{V}_w(s_t)$ vers la cible à une étape $y_t = r_t + \gamma \hat{V}_w(s_{t+1})$.

<!--en:4722814d-->
- **Pourquoi semi-gradient ?** `td_target` bloque le gradient à travers $y_t$, de sorte que les dérivées ne sont prises qu'à travers la prédiction $\hat{V}_w(s_t)$.

<!--en:7cab5db0-->
::: {.slide title="Compromis biais-variance sur une chaîne à dix états"}

<!--en:31238753-->
[Analyse sous forme fermée]{.kicker}

<!--en:fe1ab023-->
- Considérons une chaîne déterministe à 10 états ($s \to s+1$, bruit de récompense $\sigma = 0.15$, $\gamma = 0.97$) où un critique jeune présente une erreur décroissante $e(s) = 0.5(1 - s/9)^2$.

<!--en:698f5425-->
- Une cible à $n$ étapes échantillonne $n$ récompenses puis s'appuie par bootstrapping sur l'état $n$ :
  $$\textrm{Bias}(n) = \gamma^n e(n), \quad \textrm{Var}(n) = \sigma^2 \frac{1 - \gamma^{2n}}{1 - \gamma^2}$$

<!--en:6de3f706-->
- **Optimum intérieur ($n = 4$) :** $\textrm{MSE} = \textrm{Bias}^2 + \textrm{Var}$ descend de $0.17$ en $n=1$ à $0.10$ en $n=4$, puis remonte à $0.17$ en $n=10$ (Monte-Carlo).

<!--en:0b94c5ac-->
::: {.slide title="Deux mises à jour de paramètres pilotées par un seul scalaire"}

<!--en:1f34cfe9-->
[La boucle acteur-critique]{.kicker}

<!--en:3c971ad6-->
- Chaque transition $(s_t, a_t, r_t, s_{t+1})$ produit une unique erreur TD scalaire $\delta_t = r_t + \gamma \hat{V}_w(s_{t+1}) - \hat{V}_w(s_t)$ qui pilote les deux réseaux :
  $$w \leftarrow w + \alpha\, \delta_t\, \nabla_w \hat{V}_w(s_t)$$
  $$\theta \leftarrow \theta + \eta\, \delta_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

<!--en:d4471ad1-->
- **Condition à deux échelles de temps (Konda et Tsitsiklis, 2000) :** si l'acteur évolue plus vite que le critique, il optimise des estimations de valeur obsolètes ; le critique doit se mettre à jour plus rapidement (`critic_steps = 20` passes par lot) afin de suivre $V^{\pi_\theta}$.

<!--en:506d00e0-->
::: {.slide title="Écrêter les gradients de l'acteur sous Adam" only="pytorch"}

<!--en:f3cf294d-->
[Mécanique d'optimisation]{.kicker}

<!--en:eca6a08f-->
Mise à jour de l'acteur à partir des erreurs TD brutes (non normalisées), avec écrêtage de la norme du gradient à `grad_clip = 0.5` :

<!--en:7876bdac-->
**Pourquoi utiliser $\delta_t$ brut avec Adam ?** À mesure que le critique converge, $\textrm{std}(\delta_t)$ diminue de $\sim 3.0$ à $\le 0.1$ (essentiellement du bruit du critique). Comme Adam divise par une moyenne mobile longue des carrés des gradients ($\beta_2 = 0.999$), la contraction des erreurs TD brutes réduit naturellement la taille effective du pas d'un facteur $\sim 8\times$ à l'approche du plafond, alors que des erreurs TD normalisées par lot amplifieraient le bruit tardif du critique.

<!--en:54ba8c42-->
::: {.slide title="Écrêter les gradients de l'acteur sous Adam" only="jax"}

<!--en:f3cf294d-2-->
[Mécanique d'optimisation]{.kicker}

<!--en:eca6a08f-2-->
Mise à jour de l'acteur à partir des erreurs TD brutes (non normalisées), avec écrêtage de la norme du gradient à `grad_clip = 0.5` :

<!--en:54bb5e53-->
::: {.slide title="Écrêter les gradients de l'acteur sous Adam (suite)" only="jax"}

<!--en:f3cf294d-3-->
[Mécanique d'optimisation]{.kicker}

<!--en:a6e0e4cb-->
`policy_step_clip` complète le lot et exécute le pas compilé avec écrêtage :

<!--en:7876bdac-2-->
**Pourquoi utiliser $\delta_t$ brut avec Adam ?** À mesure que le critique converge, $\textrm{std}(\delta_t)$ diminue de $\sim 3.0$ à $\le 0.1$ (essentiellement du bruit du critique). Comme Adam divise par une moyenne mobile longue des carrés des gradients ($\beta_2 = 0.999$), la contraction des erreurs TD brutes réduit naturellement la taille effective du pas d'un facteur $\sim 8\times$ à l'approche du plafond, alors que des erreurs TD normalisées par lot amplifieraient le bruit tardif du critique.

<!--en:e804c3f4-->
::: {.slide title="La boucle acteur-critique par lots à TD ajusté"}

<!--en:ce0f4436-->
[Implémentation]{.kicker}

<!--en:a2775fc9-->
Chaque mise à jour collecte 8 épisodes, réajuste le critique durant `critic_steps = 20` passes vers des cibles à une étape recalculées à chaque passe (*TD ajusté*), puis effectue un pas d'acteur écrêté :

<!--en:54532a0e-->
::: {.slide title="Trois choix système dans l'acteur-critique par lots"}

<!--en:17e72255-->
[Décisions de conception]{.kicker}

<!--en:d0b6fb39-->
- **1. Réajuster le critique *avant* de pondérer l'acteur :** les 20 passes de TD ajusté sur `b` s'exécutent avant l'évaluation de $\delta_t$, afin que les poids de l'acteur portent moins l'erreur du critique.

<!--en:2cccc504-->
- **2. Recalculer les cibles à chaque passe :** appeler `b.td_target` à l'intérieur de la boucle de 20 pas propage la récompense jusqu'à 20 pas en arrière par lot.

<!--en:56e1b092-->
- **3. $\delta_t$ brut + plafond de gradient à $0.5$ :** évite d'amplifier le bruit tardif du critique tout en limitant les grands pas TD initiaux sous Adam.

<!--en:3af76e05-->
::: {.slide title="Poids par bootstrapping face aux poids de Monte-Carlo sur CartPole"}

<!--en:5b1e3b8b-->
[Comparaison expérimentale]{.kicker}

<!--en:267a7970-->
- Afin d'isoler l'effet du seul poids, `mc_weight` accorde à REINFORCE exactement les mêmes `critic_steps = 20` passes de régression et le même plafond de norme du gradient `0.5`.

<!--en:0bd727e8-->
- Sur 40 graines, **REINFORCE + ligne de base** atteint un retour de 450 en premier sur au moins 35 graines, en utilisant $15\%$ à $35\%$ de pas d'environnement en moins que l'acteur-critique à une étape.

<!--en:e7bfbeaf-->
- L'écrêtage du gradient se déclenche sur $20\%$ à $40\%$ des mises à jour de l'acteur-critique (en raison des $\delta_t$ initiaux non normalisés) contre $0\%$ pour REINFORCE.

<!--en:5f53ab89-->
::: {.slide title="Pourquoi le biais d'un critique jeune freine le début d'apprentissage"}

<!--en:858fcfb2-->
[Analyse diagnostique]{.kicker}

<!--en:6fbef916-->
- Mesurer les deux poids sur exactement les mêmes trajectoires confirme que la variance de l'erreur TD est **$25\times$ à $60\times$ plus faible** que celle de l'avantage de Monte-Carlo.

<!--en:8ffee643-->
- **Pourquoi une variance réduite ne l'emporte-t-elle pas sur CartPole ?** La récompense de CartPole vaut de façon déterministe $+1$ par pas, et le bootstrapping à la troncature de 500 pas élimine déjà la variance d'une queue infinie.

<!--en:0ab0bc99-->
- Avec 8 épisodes par lot, la variance de Monte-Carlo reste tout à fait maîtrisable, tandis que le **biais** du jeune critique égare les premières mises à jour de l'acteur.

<!--en:2585ca13-->
::: {.slide title="Interpoler les horizons grâce aux retours à n étapes"}

<!--en:5780512f-->
[Retours multi-étapes]{.kicker}

<!--en:c92004dd-->
- **Extrémité $\lambda = 0$ :** place tout le poids sur $n = 1$, retrouvant l'erreur TD à une étape $\delta_t$.

<!--en:b373039a-->
- **Extrémité $\lambda \to 1$ :** place tout le poids sur le retour complet de l'épisode, retrouvant $\hat{G}_t - \hat{V}(s_t)$.

<!--en:9642aee8-->
::: {.slide title="Télescoper le lambda-retour en erreurs TD"}

<!--en:de057a66-->
[Établissement mathématique]{.kicker}

<!--en:51505bcf-->
- **Annulation par télescopage :** chaque avantage à $n$ étapes $\hat{G}^{(n)}_t - \hat{V}(s_t)$ se réduit à $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$, les termes intérieurs $\pm \gamma^l \hat{V}(s_{t+l})$ s'annulant deux à deux.

<!--en:8623aaa7-->
- **Somme géométrique :** le terme $\gamma^l \delta_{t+l}$ apparaît dans chaque profondeur $n \ge l + 1$ avec un poids total $(1 - \lambda) \sum_{n > l} \lambda^{n-1} = \lambda^l$.

<!--en:1dbd3f4f-->
::: {.slide title="L'estimation généralisée de l'avantage en deux lignes"}

<!--en:fc59d994-->
[Implémentation de GAE]{.kicker}

<!--en:c3991695-->
Comme $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma\lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$, GAE s'identifie exactement au `backward_scan` employé pour la récompense future cumulée au chapitre §{num:chap_reinforcement_learning}, appliqué à $\delta_t$ avec le facteur d'actualisation $\gamma\lambda$ :

<!--en:1073e590-->
::: {.slide title="Balayer lambda sur CartPole à budget court" layout="tight"}

<!--en:61fca2e0-->
[Balayage empirique]{.kicker}

<!--en:3a816602-->
- Avec GAE, le critique s'ajuste sur le **$\lambda$-retour** $G^\lambda_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$ ; l'acteur utilise des avantages normalisés.

<!--en:b5a93611-->
- Sur un budget court (50 mises à jour de 4 épisodes, 5 graines), les estimateurs fortement appuyés sur le bootstrapping ($\lambda = 0$ et $\lambda = 0.5$) plafonnent à des retours médians de $150$ à $250$.

<!--en:3264577c-->
- Les mélanges à horizon plus long ($\lambda \in \{0.9, 0.95, 1.0\}$) montent environ deux fois plus haut (médianes d'environ $350$ à $450$), car atténuer le biais du jeune critique l'emporte sur le bruit supplémentaire des récompenses.

<!--en:3de8713a-->
::: {.slide title="Mesurer le biais et la variance du gradient à politiques figées"}

<!--en:9d495338-->
[Sonde à politique figée]{.kicker}

<!--en:0939109b-->
Pour découpler la qualité de l'estimateur de la dynamique d'entraînement, on fige 8 agents partiellement entraînés (à 40 mises à jour), on tire 200 lots de 4 épisodes chacun et on mesure le biais et la variance relatifs du gradient par rapport à la moyenne sur 200 lots en $\lambda = 1$ :

<!--en:3ebf2459-->
Sur l'ensemble des 8 agents figés, faire croître $\lambda$ de $0$ à $1$ ramène le biais à $0$ tout en multipliant la variance par plus de $10\times$ (surtout entre $0.95$ et $1.0$, où la demi-vie de $(\gamma\lambda)^l$ bondit de $11$ pas à $69$ pas). L'erreur totale $\textrm{Bias}^2 + \textrm{Var}$ est minimale pour **$\lambda \in [0.9, 0.95]$**.

<!--en:86023579-->
::: {.slide title="Pourquoi un critique exact rend lambda = 0 optimal"}

<!--en:038d89f8-->
[Théorie et pratique]{.kicker}

<!--en:6408d0dd-->
- **Proposition (critique exact $\hat{V} = V^\pi$) :** comme $\mathbb{E}[\delta_{t+l} \mid s_t, a_t, \delta_t, \dots, \delta_{t+l-1}] = 0$ pour tout $l \ge 1$ par la propriété de Markov, tous les termes croisés s'annulent et :
  $$\mathbb{E}\big[(\hat{A}^{\textrm{GAE}}_t)^2 \mid s_t, a_t\big] = \sum_{l=0}^{\infty} (\gamma\lambda)^{2l}\, \mathbb{E}\big[\delta_{t+l}^2 \mid s_t, a_t\big]$$
  quantité strictement minimale en **$\lambda = 0$**. Un optimum intérieur ($\lambda \approx 0.95$) n'existe donc *que* parce que le critique est imparfait.

<!--en:b33bc58f-->
| Architecture d'estimateur | Structure de récompense | Horizon d'épisode | Surcoût | Cas d'usage canonique |

<!--en:4de61cbf-->
| **Critique appris + GAE** | Récompenses denses à chaque pas | Long ou continu | Réseau de valeur + biais du critique | Robotique, jeux, PPO (§{sec_ppo}) |

<!--en:568b29ad-->
| **Ligne de base de groupe (GRPO)** | Verdict final unique | Génération unique | $K$ trajectoires parallèles par instruction | Raisonnement de LLM avec vérificateurs (§{sec_rl_sequences}) |

<!--en:b465137a-->
::: {.slide title="Vérification des acquis : erreurs TD, horizons GAE et biais du critique"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:6ad34534-->
Résoudre ces trois questions diagnostiques :

<!--en:b60050df-->
1. **Horizon effectif :** pour $\gamma = 0.99$, au bout de combien de pas $l$ le poids GAE $(\gamma\lambda)^l$ décroît-il jusqu'à $0.5$ lorsque $\lambda = 0.95$ par rapport à $\lambda = 1.0$ ?

<!--en:3a8207d9-->
2. **Adaptation au fil de l'entraînement :** vers la fin d'un long entraînement, le critique $\hat{V}_w$ est devenu quasi exact sur tous les états visités. Faut-il augmenter $\lambda$ vers $1$ ou le diminuer vers $0$ ?

<!--en:d30eeb70-->
3. **Surestimation constante :** supposons que $\hat{V}(s) = V^\pi(s) + c$ pour une constante strictement positive $c > 0$ en tout état non terminal (et $\hat{V} = 0$ aux états terminaux). L'erreur $\delta_t$ reste-t-elle sans biais ?

<!--en:557b98b6-->
**Réponses :**

<!--en:41c1d72d-->
1. Demi-vie $l_{1/2} = \ln 2 / (-\ln(\gamma\lambda))$ : pour $\lambda = 0.95$ ($\gamma\lambda = 0.9405$), **$l_{1/2} \approx 11.3$ pas** ; pour $\lambda = 1.0$ ($\gamma\lambda = 0.99$), **$l_{1/2} \approx 69.0$ pas**.

<!--en:76939824-->
2. **Diminuer $\lambda$ vers $0$ :** dès que le biais du critique s'annule, les erreurs TD futures $\delta_{t+l}$ ($l \ge 1$) sont d'espérance conditionnelle nulle et n'ajoutent que de la variance.

<!--en:213baf08-->
3. **Uniquement sur les transitions non terminales**, où $\gamma c - c = (\gamma - 1)c$ ne dépend pas de l'état ; en tout état où une action risque la terminaison ($e(s') = 0$), le terme $+c$ biaise l'acteur *contre* la terminaison.

<!--en:0bda4151-->
::: {.slide title="Résumé : estimateurs d'avantage sur le spectre TD–MC"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:50ad3804-->
| Estimateur | Formule du poids d'avantage $\hat{A}_t$ | Biais (quand $\hat{V} \neq V^\pi$) | Variance sur un échantillon | Épisode terminé requis ? |

<!--en:75377a47-->
| **TD à une étape ($\lambda = 0$)** | $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ | **Maximal** ($\gamma \mathbb{E}[e(s_{t+1})]$) | **Minimale** ($1$ transition) | **Non** (en ligne / 1 pas) |

<!--en:5cac73d6-->
| **Retour à $n$ étapes** | $\sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t)$ | Décroît en $\gamma^n \mathbb{E}[e(s_{t+n})]$ | Croît avec l'horizon $n$ | **Non** (horizon de $n$ pas) |

<!--en:cd6d6114-->
| **GAE ($\lambda \in (0, 1)$)** | $\sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$ (`backward_scan`) | Réglable via $1 - \lambda$ | Équilibrée vers $\lambda \approx 0.95$ | Coupure de segment + bootstrap |

<!--en:1e07a48a-->
| **Monte-Carlo ($\lambda = 1$)** | $\hat{G}_t - \hat{V}(s_t) = \sum_{l=0}^{T-t-1} \gamma^l r_{t+l} - \hat{V}(s_t)$ | **Nul** (ligne de base exacte) | **Maximale** (somme complète) | **Oui** (ou troncature) |
