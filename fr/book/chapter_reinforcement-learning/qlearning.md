<!--en:4fb31a04-->
# Apprentissage par différences temporelles

<!--en:b1663aa0-->
La section précédente a déterminé la meilleure façon de traverser le lac glissant en lisant sa table de transition : pour chaque case et chaque commande, elle faisait la somme sur les trois cases vers lesquelles l'agent pouvait glisser. Un agent déposé sur un vrai lac ne dispose d'aucune table de ce genre. Il peut seulement agir, constater où il atterrit et recueillir la récompense qui s'ensuit. Chaque pas ne lui dévoile qu'un seul successeur, tiré par l'environnement, jamais la liste complète des successeurs possibles assortis de leurs probabilités. L'agent peut-il malgré tout apprendre la valeur de chaque commande, et en déduire la politique optimale, à partir de tels tirages individuels ?

<!--en:2f632049-->
La réponse a été apportée par Richard Sutton en 1988 pour la prédiction des valeurs, puis par Chris Watkins en 1989 pour le choix des actions :cite:`Sutton.1988,Watkins.1989,Watkins.Dayan.1992`. Il s'agit de traiter l'unique successeur observé par l'agent comme une estimation à un échantillon de la somme qu'il ne peut pas calculer, et de déplacer légèrement l'élément correspondant de la table vers cette estimation. Au fil de nombreuses visites, ces petits pas font la moyenne des échantillons, et cette moyenne reconstitue la mise à jour de la programmation dynamique. La méthode qui en résulte, le *Q-learning*, ne requiert aucun modèle de l'environnement. En remplaçant la table par un réseau de neurones, elle devient le Q-learning profond étudié au chapitre suivant.

<!--en:b4e04cad-->
Apprendre à partir d'échantillons soulève deux questions. D'une part, les échantillons sont bruités, si bien que la taille des pas doit diminuer à mesure que les visites s'accumulent : à quelle vitesse ? D'autre part, l'élément associé à une commande que l'agent n'essaie jamais n'est jamais mis à jour, de sorte que l'agent doit continuer d'essayer des commandes mal notées par sa table. Cette section répond à la première question et résout la seconde par la règle la plus simple, consistant à agir au hasard à un faible taux ; la :numref:`sec_exploration` étudiera le coût de cette règle. La section se conclut en exploitant ces mêmes transitions d'une seconde manière : estimer la table de transition elle-même puis planifier dans ce modèle estimé.

<!--en:4daebbe4-->
## La mise à jour échantillonnée

<!--en:b77db790-->
Nous partons de l'équation résolue par l'itération sur les valeurs et cherchons quelle partie de celle-ci fait appel au modèle.

<!--en:cd00a1e3-->
### De l'opérateur de Bellman à un seul échantillon

<!--en:25694936-->
Dans la :numref:`sec_valueiter`, l'itération sur les valeurs répétait une même opération, la mise à jour d'optimalité de Bellman. Formulé sur les valeurs état-action plutôt que sur les valeurs d'état, l'opérateur de Bellman $\mathcal{T}$ associe à une table $Q$ la table

<!--en:808dd994-->
Chaque élément de $\mathcal{T}Q$ est égal à la récompense immédiate espérée augmentée de la valeur actualisée obtenue en agissant de manière gloutonne selon $Q$ depuis la case où atterrit l'agent. Son unique point fixe est $Q^*$, et son application répétée converge vers $Q^*$ depuis n'importe quelle table initiale, car $\mathcal{T}$ réduit le plus grand écart entre deux tables du facteur $\gamma$, selon le même argument de contraction qu'à la :numref:`sec_valueiter`, transposé aux valeurs état-action.

<!--en:72090934-->
Le modèle n'intervient dans cette mise à jour qu'à un seul endroit : la moyenne sur l'état successeur $s'$. Or une moyenne peut s'estimer à partir d'échantillons. Supposons que l'agent se trouve en $s$, exécute la commande $a$, reçoive la récompense $r$ et atterrisse en $s'$. La quantité $r + \gamma \max_{a'} Q(s', a')$ est aléatoire ; sur le lac, la récompense dépend elle aussi de la case d'arrivée. Prise en espérance sur le successeur et la récompense, cette quantité vaut exactement $(\mathcal{T}Q)(s, a)$. Une transition unique fournit donc une estimation sans biais à un échantillon d'un élément de la mise à jour de Bellman.

<!--en:9f0bcfa7-->
C'est la raison pour laquelle la commande sans modèle apprend $Q$ plutôt que $V$. La mise à jour des valeurs d'état $V(s) \leftarrow \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')]$ place le maximum à l'extérieur de la moyenne sur $s'$. Or une transition unique montre seulement l'effet d'une action donnée et ne dit rien des expressions entre crochets associées aux autres actions : elle ne permet donc pas d'en estimer le maximum. Sous la forme en $Q$, chaque action dispose de son propre élément dans la table, la moyenne se trouve à l'intérieur de cet élément et le maximum ne porte que sur des nombres déjà stockés dans la table. Cette même représentation réduit la politique gloutonne $\mathrm{argmax}_a Q(s, a)$ à une simple lecture dans une ligne de la table, là encore sans recourir au modèle.

<!--en:79d5761f-->
Le Q-learning déplace l'élément visité d'une fraction $\alpha$ du chemin vers cet échantillon, appelé sa *cible* :

<!--en:c5d39adc-->
La taille du pas $\alpha \in (0, 1]$ règle l'amplitude du déplacement : $\alpha = 1$ remplace purement et simplement l'élément par la cible, tandis qu'un petit $\alpha$ calcule une moyenne sur de nombreuses cibles successives. Comme la cible est elle-même construite à partir de l'estimation fournie par la table à l'état suivant, on dit que la mise à jour procède par *bootstrapping*. En réarrangeant les termes, la variation est proportionnelle à un unique scalaire,

<!--en:f043993a-->
Ce nombre $\delta$ est l'*erreur de différence temporelle* :cite:`Sutton.1988` : ce que la paire état-action semble valoir un pas plus tard, diminué de ce qu'indiquait la table avant le pas. Le panneau (d) de la :numref:`fig_rl_backups` illustre cette substitution : la mise à jour exacte somme sur tous les successeurs possibles, tandis que la mise à jour échantillonnée suit l'unique transition observée tout en conservant le maximum à l'état suivant.

<!--en:a989c960-->
Le recours au bootstrapping relève d'un choix. L'estimation de *Monte-Carlo* attend la fin de l'épisode et prend le retour effectivement réalisé pour cible de $Q(s_t, a_t)$. Cette cible est sans biais pour la valeur de la politique qui a engendré l'épisode, mais elle subit l'aléa cumulé de toutes les transitions ultérieures. Une cible par *différences temporelles* n'anticipe que d'un pas et s'en remet à la table pour le reste de la trajectoire. Elle est biaisée tant que la table reste imprécise, mais présente en général une variance nettement moindre :cite:`Sutton.1988,Sutton.Barto.2018`. En incorporant le maximum dans cette cible à un pas, le Q-learning estime directement $Q^*$ plutôt que la valeur de la politique de collecte des données.

<!--en:8cc3e9a3-->
### Une transition calculée à la main

<!--en:08c4aa20-->
Partons d'une table entièrement nulle sur le lac glissant, avec $\gamma = 0.95$ et, pour simplifier le calcul mental, $\alpha = 0.5$. Toutes les cibles restent nulles tant que l'agent n'a pas atteint le but une première fois, puisque les récompenses valent zéro partout ailleurs et que tous les éléments utilisables par bootstrapping sont nuls. Supposons que la première réussite survienne depuis la case $14$, où la commande *droite* glisse dans le but, la case $15$, avec probabilité $1/3$. Le but étant terminal, la cible se réduit à la seule récompense immédiate, et

<!--en:dcdaea37-->
Aucun autre élément de la table ne change. Plus tard, l'agent se trouve sur la case $13$, commande *droite* et glisse vers la case $14$. Sa cible vaut alors $0 + 0.95 \cdot \max_{a'} Q(14, a') = 0.95 \cdot 0.5 = 0.475$, d'où $Q(13, \textrm{right}) \leftarrow 0.5 \cdot 0.475 \approx 0.24$. Avant la mise à jour de la case $14$, cette même transition depuis $13$ n'aurait rien appris à l'agent. La valeur remonte ainsi à rebours depuis le but, d'une case par visite, le long des transitions que l'agent effectue au hasard de ses trajectoires, là où l'itération sur les valeurs la propageait d'une case par balayage le long de toutes les transitions simultanément.

<!--en:50e0bd8c-->
Ces cibles demeurent bruitées. Si, lors d'un passage ultérieur en $14$, l'agent commande *droite* et glisse vers le haut sur la case $10$, dont les éléments sont encore nuls, la cible vaut $0$ et $Q(14, \textrm{right}) \leftarrow 0.25$. L'élément oscille ainsi entre des cibles égales à $1$ et à $0$, puis plus tard entre des valeurs estimées par bootstrapping depuis les cases $10$ et $14$. Seule la moyenne de ces cibles reconstitue l'opérateur de Bellman, et la vitesse à laquelle la taille du pas doit décroître pour former cette moyenne fait l'objet de l'étude des tailles de pas ci-dessous.

<!--en:cb983037-->
### Moindres carrés et double échantillonnage

<!--en:e3b7ae62-->
Pourquoi de tels pas bruités devraient-ils converger ? Maintenons la table fixe et prenons la moyenne de l'erreur de différence temporelle sur l'état successeur et la récompense :

<!--en:d22e6f56-->
En espérance, la mise à jour $Q(s, a) \leftarrow Q(s, a) + \alpha \big((\mathcal{T}Q)(s, a) - Q(s, a)\big)$ est un pas amorti d'itération sur les valeurs appliqué à cet unique élément. Le Q-learning exécute ainsi l'itération sur les valeurs un élément échantillonné à la fois, chaque pas étant perturbé par un bruit centré.

<!--en:201cf635-->
Un lecteur familier des modèles de régression objectera que la manière naturelle d'ajuster une table à des cibles passe par les moindres carrés. Étant donné $N$ transitions enregistrées $(s_i, a_i, r_i, s_i')$, nous pourrions minimiser le carré de l'erreur de différence temporelle par descente de gradient,

<!--en:adac7b82-->
Le gradient d'un terme comporte deux parties : l'une passant par $Q(s_i, a_i)$, et l'autre par le maximum figurant à l'intérieur de la cible. La mise à jour de l':eqref:`eq_td_error` conserve la première et supprime la seconde en maintenant la cible figée. On l'appelle pour cette raison un pas de *semi-gradient*, qui ne correspond donc pas à une véritable descente de gradient sur $\ell$.

<!--en:23f30319-->
C'est pourtant l'abandon de cette seconde partie qui assure l'exactitude du Q-learning. Supposons que les données contiennent chaque paire $(s, a)$ avec une fréquence $d(s, a)$, la distribution de visite de la politique de collecte, en quantité infinie. En conditionnant par rapport à $(s, a)$, chaque terme quadratique espéré se décompose en le carré de sa moyenne augmenté de la variance de la cible :

<!--en:eefb0cad-->
Le premier terme est le carré du résidu de Bellman, qui s'annule en $Q^*$. Le second est la variance de la cible par rapport au successeur et à la récompense, laquelle dépend de $Q$ dès que les transitions sont aléatoires. Minimiser $L$ arbitre donc entre la petitesse du résidu de Bellman et la réduction de la variance de la cible, si bien que son minimiseur n'a aucune raison de coïncider avec $Q^*$. Un exemple à trois états illustre le sens de cette distorsion. Depuis $s$, l'unique action mène avec probabilité $1/2$ chacune soit vers $u_1$, qui verse $1$ et termine l'épisode, soit vers $u_2$, qui verse $0$ et termine l'épisode ; on a donc $Q^*(u_1) = 1$, $Q^*(u_2) = 0$ et $Q^*(s) = \gamma/2$. La variance de la cible en $s$ vaut $\gamma^2 (Q(u_1) - Q(u_2))^2/4$, et le minimiseur de $L$ l'abaisse en rapprochant l'une de l'autre les valeurs des deux successeurs, les écartant ainsi de $1$ et de $0$. L'exercice :exref:`ex_qlearning-double-sampling-counterexample` calcule l'ampleur exacte de ce biais.

<!--en:2c90a146-->
Les méthodes de gradient résiduel suivent le gradient complet du résidu quadratique et se heurtent à la même difficulté :cite:`Baird.1995`. Une estimation sans biais de ce gradient complet exige deux successeurs indépendants issus d'une même paire état-action, l'un pour évaluer la cible et l'autre pour évaluer sa dérivée, alors qu'un agent parcourant une trajectoire réelle n'en observe jamais qu'un seul. C'est le *problème du double échantillonnage* (double-sampling problem). Lorsque les transitions et les récompenses sont déterministes, le terme de variance disparaît et les deux approches concordent. L'idée de maintenir la cible figée réapparaîtra avec les réseaux de neurones sous la forme d'une seconde copie du réseau mise à jour lentement pour calculer les cibles : le réseau cible de la :numref:`sec_dqn`.

<!--en:ca1b4742-->
### Tailles du pas et convergence

<!--en:8902acb0-->
La transition détaillée à la main a montré comment un même élément reçoit un flux de cibles bruitées $y_1, y_2, \ldots$. La façon la plus directe de les combiner consiste à en prendre la moyenne. Avec la taille du pas $\alpha_n = 1/n$ lors de la $n$-ième visite de la paire, la mise à jour s'écrit $Q_n = Q_{n-1} + (y_n - Q_{n-1})/n = \big((n-1) Q_{n-1} + y_n\big)/n$, d'où par récurrence

<!--en:d0e9f938-->
soit exactement la moyenne empirique des cibles, quelle qu'ait été la valeur initiale. Si les cibles étaient des tirages indépendants de moyenne fixe, l'élément convergerait vers cette moyenne en vertu de la loi des grands nombres. Robbins et Monro ont établi les conditions sous lesquelles une suite décroissante de tailles de pas produit cet effet dans le cadre général de l'approximation stochastique :cite:`Robbins.Monro.1951` :

<!--en:d2b12f99-->
La première condition autorise les pas cumulés à parcourir une distance arbitrairement grande, de manière à effacer toute trace de la valeur initiale. La seconde maintient finie la variance du bruit accumulé. Le choix de la moyenne empirique $\alpha_n = 1/n$ vérifie ces deux conditions. Une taille du pas constante viole la seconde : l'élément continue alors de fluctuer indéfiniment autour de la moyenne avec une variance d'ordre $\alpha$ pour $\alpha$ petit.

<!--en:9d0da42b-->
**Proposition (convergence du Q-learning tabulaire).** *Supposons les ensembles d'états et d'actions finis, les récompenses bornées et $\gamma < 1$. Si chaque paire $(s, a)$ est mise à jour infiniment souvent avec des tailles du pas vérifiant les conditions de Robbins-Monro, alors $Q$ converge vers $Q^*$ avec probabilité un* :cite:`Watkins.Dayan.1992,Jaakkola.Jordan.Singh.1994,Tsitsiklis.1994`.

<!--en:337d4354-->
Un simple argument de prise de moyenne ne suffit pas à démontrer ce résultat, car les cibles sont calculées à partir de la table elle-même en cours d'apprentissage et n'ont donc pas d'espérance fixe. La descente de gradient résiduel possède elle aussi un déplacement espéré qui s'annule en un point fixe, mais ce point fixe n'est pas le bon. Ce qui distingue le Q-learning, c'est la propriété de contraction : quelles que soient les erreurs courantes de la table, le pas espéré contracte la plus grande d'entre elles, tandis que les conditions sur les tailles de pas font s'annuler en moyenne le bruit autour de cette trajectoire déterministe.

<!--en:a4fd3e94-->
Sur glace calme, où chaque commande déplace l'agent exactement là où elle l'indique, chaque paire ne possède qu'un unique successeur et la cible est exempte de tout bruit de transition. La mise à jour à pas constant $\alpha$ se réduit alors à une mise à jour de Bellman amortie, $Q(s, a) \leftarrow (1 - \alpha) Q(s, a) + \alpha (\mathcal{T}Q)(s, a)$, qui, appliquée à tous les éléments, est contractante de rapport $(1 - \alpha) + \alpha \gamma < 1$. Un pas aussi grand que $\alpha = 0.9$ est alors parfaitement sûr.

<!--en:ba485de8-->
Les conditions de Robbins-Monro portent toutefois sur la limite asymptotique, non sur un budget fini d'interactions. La moyenne empirique accorde le même poids à toutes les cibles, y compris les toutes premières calculées à partir d'une table encore presque entièrement nulle, qui sur le lac sont beaucoup trop petites. Avec $\alpha_n = 1/n$, le nombre de mises à jour nécessaires au Q-learning peut croître exponentiellement en $1/(1 - \gamma)$, ici égal à $20$ ; avec $\alpha_n = 1/n^\omega$ pour $1/2 < \omega < 1$, il ne croît que polynomialement :cite:`EvenDar.Mansour.2003`. Ci-dessous, nous testons $\alpha_n = 1/(1 + n)$, qui correspond à la moyenne empirique lorsque la valeur initiale nulle compte pour une cible supplémentaire. Notre programme par défaut, $\alpha_n = 1/(1 + 0.1\, n)$, vérifie lui aussi les deux conditions tout en prenant asymptotiquement des pas dix fois plus grands que ceux de la moyenne empirique. Il pondère beaucoup plus fortement les cibles récentes, la $k$-ième recevant un poids proportionnel à environ $k^9$ (exercice :exref:`ex_qlearning-step-sizes`), ce qui permet à l'estimation de suivre rapidement l'amélioration des cibles.

<!--en:04feb20a-->
### Masquage aux états terminaux

<!--en:c124d2c4-->
Sur une tâche épisodique, la cible requiert une précision importante. Un état terminal, ici un trou ou le but, n'a aucun futur : sa valeur de poursuite est nulle et la cible se réduit à la seule récompense immédiate :

<!--en:bc0244f5-->
Ce masque s'appuie sur `terminated`, et jamais sur `truncated`. Comme l'a expliqué la :numref:`sec_mdp`, une limite de temps interrompt l'enregistrement dans un état à partir duquel le processus se poursuivrait normalement, de sorte que sa valeur de poursuite n'est pas nulle. Assimiler la troncature à une terminaison enseignerait à tort à la table que la dernière case atteinte par tout épisode long n'a aucune valeur. Dans le code, cette règle se traduit par un simple facteur multiplicatif : `gamma * (1 - terminated) * Q[s_next].max()`.

<!--en:dc02fb55-->
## Le Q-learning sur le lac glissant

<!--en:b1653528-->
Nous exécutons maintenant cette mise à jour sur le lac glissant de la :numref:`sec_mdp` avec $\gamma = 0.95$ et évaluons le résultat obtenu par rapport à la solution exacte de la :numref:`sec_valueiter`. L'apprenant n'interagit avec l'environnement qu'à travers `reset` et `step`. Le modèle `mdp`, les valeurs optimales `V_star`, les valeurs état-action optimales `Q_star` (une mise à jour de Bellman à partir de $V^*$) et la politique optimale `pi_star` ne servent qu'à l'évaluation.

<!--en:1a5e768e-->
### La politique de comportement

<!--en:d884c02c-->
Pour choisir ses actions pendant l'apprentissage, le Q-learning a besoin d'une règle appelée sa *politique de comportement* $\pi_e$. Agir de manière purement gloutonne selon la table courante échoue pour deux raisons. Sur une table initialisée à zéro, chaque ligne présente une égalité quadruple et `np.argmax` renvoie systématiquement le premier indice : un agent glouton commanderait donc toujours *gauche* sans jamais découvrir le but. En outre, une action dont l'estimation courante est basse n'est jamais essayée ; son élément n'étant plus jamais mis à jour, sa sous-estimation devient définitive. Le correctif le plus simple consiste à agir au hasard avec une petite probabilité $\epsilon$ :

<!--en:6da01a76-->
C'est la politique *$\epsilon$-gloutonne*. Elle explore avec probabilité $\epsilon$ et choisit sinon une action gloutonne, en départageant uniformément au hasard les ex æquo de l'argmax. La fonction tire un nombre uniforme pour trancher entre les deux modes, puis sélectionne au hasard soit une action quelconque, soit un élément de l'ensemble des maximiseurs :

<!--en:6e07d801-->
Une table encore vierge doit beaucoup explorer, tandis qu'une table presque exacte doit surtout exploiter. Nous faisons donc décroître $\epsilon$ au cours de l'entraînement. La fonction `linear_schedule` transforme une valeur initiale, une valeur finale et un nombre de pas en une fonction de l'indice de pas qui interpole linéairement avant de maintenir constante la valeur finale :

<!--en:f0852b4a-->
### La boucle d'apprentissage

<!--en:605dc9dd-->
La fonction `q_learning` exécute la mise à jour de l':eqref:`q_learning` munie du masque terminal. Elle reçoit la table `Q` ainsi qu'une table de compteurs de visites `visits` et les modifie toutes deux sur place. Les compteurs fixent la taille du pas propre à chaque paire via `alpha(n)` et témoignent ensuite des paires qui ont été essayées. Le taux d'exploration est une fonction `epsilon(k)` du numéro d'épisode qui, par défaut, décroît de $1$ à $0.05$ sur la première moitié de l'entraînement puis demeure fixé à $0.05$. Le corps de la boucle choisit une action, observe une transition et modifie un unique élément de $\alpha\delta$ ; la fonction produit au fil de l'eau le retour de chaque épisode :

<!--en:efd8d8aa-->
Toutes les cellules de cette section sont écrites en NumPy pur, car une table ne requiert que de l'arithmétique d'indices. Nous entraînons une table par graine pendant $4{,}000$ épisodes et traçons le retour par épisode :

<!--en:10fd7323-->
Chaque point de la courbe représente la moyenne des $200$ épisodes qui s'achèvent en ce point, de sorte que le tracé débute à l'épisode $200$ ; la bande colorée couvre l'étendue des différentes graines. Le retour reste proche de zéro tant que les réussites sont rares, progresse à mesure que la valeur remonte depuis le but et se stabilise aux alentours de $0.5$ une fois que le taux d'exploration a atteint son plancher à l'épisode $2{,}000$.

<!--en:6ea8a72c-->
### La table apprise face à la solution exacte

<!--en:523fcfc0-->
Un retour voisin de $0.5$ constitue-t-il un bon résultat ? La politique optimale de la :numref:`sec_valueiter` atteint le but dans la limite des $100$ pas environ $73\%$ du temps. Comme elle maximise le retour actualisé, qui favorise la rapidité, une politique faisant abstraction de l'actualisation réussit environ un point de pourcentage plus souvent. Surtout, la courbe d'entraînement mesure la performance de la politique de comportement, qui continue d'agir au hasard un pas sur vingt : elle n'évalue donc pas directement la qualité de la table apprise.

<!--en:51a44728-->
Puisque le vrai modèle est connu ici, nous pouvons évaluer la table de manière exacte. Avec $\gamma = 1$ et une récompense de $1$ versée uniquement au but, la valeur de l'état initial est égale à la probabilité d'atteindre le but. Exécutée sur $100$ balayages à partir de zéro, la fonction `policy_evaluation` de la :numref:`sec_valueiter` calcule la probabilité d'atteindre le but en $100$ pas au plus, et `success` encapsule ce calcul pour toute politique fournie sous forme d'une ligne de probabilités d'action par état. Le masque `live` repère les cases non terminales où l'agent agit, et `greedy` contient la politique gloutonne extraite de chaque table. La cellule affiche pour chaque table l'erreur sur les valeurs d'état, l'erreur sur les valeurs état-action, la perte maximale subie sous $Q^*$ par une action gloutonne apprise, les taux de réussite exacts, le taux de réussite de $\pi^*$ lorsqu'elle agit au hasard avec probabilité $0.05$, ainsi que le nombre total de pas consommés :

<!--en:1499f299-->
La troisième ligne vaut zéro pour chaque graine : dans aucune case une action gloutonne apprise ne cède la moindre valeur sous $Q^*$, de sorte que chaque politique gloutonne est optimale aux ex æquo près et réussit exactement au taux de $73\%$ de $\pi^*$. Il s'agit là du comportement typique, mais non d'une garantie absolue à ce budget. Dans environ une exécution sur huit, au moins une action gloutonne demeure légèrement sous-optimale après $4{,}000$ épisodes, le plus souvent à faible coût (taux de réussite de $71\%$ à $74\%$). Dans le rare pire des cas, l'agent préfère encore commander *droite* dès le départ et réussit moins d'une fois sur deux : en cette case, l'écart entre les deux meilleures actions dans $Q^*$ est inférieur à $0.01$, les estimations de cette exécution sont restées basses et une sous-estimation ne se corrige que lentement, puisque la règle gloutonne n'essaie cette action que lors des pas d'exploration. D'une graine à l'autre, l'erreur sur la fonction de valeur d'état reste inférieure à environ $0.03$ par rapport à $V^*$. L'erreur sur la fonction de valeur état-action est plusieurs fois supérieure, comprise entre $0.05$ et $0.17$ environ : les éléments associés aux actions délaissées par la politique gloutonne ne sont mis à jour qu'au gré de l'exploration et font donc la moyenne d'un nombre bien moindre de cibles.

<!--en:27ce36d7-->
Contrainte d'agir au hasard un pas sur vingt, $\pi^*$ elle-même ne réussit plus qu'environ $54\%$ du temps. Le palier observé sur la courbe d'entraînement autour de $0.5$ reflète donc ce coût de l'exploration, et non un défaut de la table apprise.

<!--en:e8049ffc-->
Une exécution typique consomme environ $96{,}000$ pas d'environnement. L'itération sur les valeurs avait certifié $V^*$ en $164$ balayages de $64$ mises à jour chacun, soit environ $10{,}500$ mises à jour, mais ces deux décomptes ne mesurent pas la même opération : une mise à jour de programmation dynamique lit toute une ligne de la table de transition, tandis qu'un pas d'environnement ne révèle qu'un seul successeur échantillonné. L'exercice :exref:`ex_qlearning-samples-backups` compare ces deux régimes en explicitant leurs exigences respectives en information.

<!--en:33fcf77e-->
Voici les valeurs apprises et les flèches directionnelles obtenues pour la première graine, juxtaposées à la solution exacte :

<!--en:a15af705-->
Les flèches apprises reproduisent fidèlement la stratégie prudente face aux glissades établie dans la :numref:`sec_valueiter`, à l'exception de la case $6$, où le Q-learning commande *droite* alors que $\pi^*$ commande *gauche*. Or la case $6$ se trouve prise en étau entre les trous $5$ et $7$, et ces deux commandes possèdent exactement la même valeur sous $Q^*$ : cette divergence apparente n'est qu'une autre façon de trancher une égalité exacte. Les estimations numériques des valeurs sont particulièrement précises dans les cases fréquemment traversées par l'agent et plus grossières dans le coin supérieur droit, rarement visité.

<!--en:038b30e9-->
### Comparaison des programmes de taille du pas

<!--en:6ad62b70-->
Sur glace calme, les cibles ne comportent aucun bruit de transition, et l'argument de contraction ci-dessus autorise le pas constant $\alpha = 0.9$. Un huitième du budget d'épisodes suffit alors presque toujours, et la politique gloutonne issue de la table finale atteint ici le but à chaque épisode :

<!--en:3b3678ee-->
L'exécution sur glace calme ne demande qu'environ $3{,}500$ pas d'environnement, contre environ $96{,}000$ sur glace glissante. Lorsqu'une rare exécution échoue, c'est que l'agent a atteint le but trop peu de fois pour que sa valeur remonte jusqu'à la case départ, un défaut d'exploration qu'étudie la :numref:`sec_exploration`. C'est donc le bruit de transition, bien plus que la règle d'apprentissage, qui dicte l'essentiel du coût en échantillons. Sur glace glissante, le choix de la taille du pas devient déterminant. Nous comparons trois programmes sur les mêmes graines en suivant l'évolution d'un élément particulier, $Q(s_0, \textrm{left})$, dont la valeur exacte $0.180$ coïncide avec la valeur de l'état initial sous $\pi^*$. Le graphique trace la médiane sur les graines entourée de la bande allant du minimum au maximum :

<!--en:d6f1a061-->
Le pas constant ne se stabilise jamais. Chaque nouvelle cible déplace l'estimation de $90\%$ de son écart courant, si bien qu'au bout de $4{,}000$ épisodes les valeurs finales se dispersent largement autour de $0.180$, depuis près de $0.05$ jusqu'à plus de $0.25$. Le programme par défaut termine à moins de $0.02$ environ de la valeur exacte lors d'une exécution typique. Le programme $1/(1 + n)$ vérifie lui aussi les conditions de Robbins-Monro, et pourtant toutes ses exécutions plafonnent sous $0.03$, soit moins d'un sixième de la valeur exacte, pour ce budget : les premières cibles, calculées à partir d'une table nulle, conservent en effet tout leur poids dans la moyenne. Nous observons là exactement la lenteur prédite par Even-Dar et Mansour. Les conditions de Robbins-Monro garantissent la limite asymptotique ; elles ne suffisent pas à choisir un programme efficace à budget fini.

<!--en:06619221-->
### Rétroaction entre estimation et collecte des données

<!--en:61cd5ba2-->
Comme la politique de comportement dépend des estimations courantes, toute erreur d'estimation modifie les données collectées aux pas suivants. Si $Q(s, a)$ est surestimée, la politique $\epsilon$-gloutonne sélectionne l'action $a$ plus fréquemment et recueille des transitions dont les cibles ramènent l'estimation vers le bas. Si au contraire $Q(s, a)$ est sous-estimée, l'action n'est essayée qu'à l'occasion des pas d'exploration et, comme l'a illustré l'exécution mentionnée plus haut, l'erreur ne se résorbe que lentement. Les surestimations s'autocorrigent donc rapidement, contrairement aux sous-estimations, ce qui explique pourquoi une exécution partie trop bas met autant de temps à rectifier sa première action.

<!--en:cf3e4aa1-->
En un point fixe de la règle de mise à jour, la correction espérée s'annule pour chaque paire effectivement visitée par la politique de comportement : on y a $Q(s, a) = (\mathcal{T}Q)(s, a)$. Cela ne suffit pas encore à garantir l'équation d'optimalité globale, car le maximum figurant dans $\mathcal{T}Q$ continue de porter sur des éléments jamais visités et par conséquent soumis à aucune contrainte. Une table peut ainsi vérifier les équations de Bellman sur toutes les paires visitées tout en restant erronée ailleurs, raison pour laquelle le théorème de convergence exige que chaque paire soit essayée infiniment souvent. Un agent apprenant à partir d'un journal fixe de transitions perd totalement cette boucle de rétroaction ; le chapitre suivant reviendra sur ce régime hors ligne.

<!--en:453a9043-->
## Apprentissage hors politique

<!--en:449b7134-->
La présence du maximum dans la cible permet au Q-learning d'apprendre au sujet d'une politique tout en en suivant une autre. Les deux sous-sections ci-dessous donnent un nom à cette propriété ainsi qu'au biais qui l'accompagne.

<!--en:7ea44568-->
### La cible hors politique et SARSA

<!--en:5c7f78da-->
Le terme $\max_{a'}$ figurant dans l':eqref:`eq_td_error` évalue une poursuite gloutonne quelle que soit l'action choisie ensuite par la politique de comportement en $s'$. Le Q-learning est par conséquent *hors politique* : il estime les valeurs de la politique gloutonne alors que les données proviennent de la politique exploratoire $\pi_e$. La variante *sous la politique courante* (on-policy) applique quant à elle le bootstrapping à partir de l'action $a'$ effectivement sélectionnée par la politique de comportement en $s'$,

<!--en:3dd16099-->
Cette méthode s'appelle *SARSA*, d'après le quintuplet $(s, a, r, s', a')$ utilisé par chaque mise à jour :cite:`Rummery.Niranjan.1994,Sutton.Barto.2018`. À politique de comportement fixée, la mise à jour espérée de SARSA admet pour point fixe l'équation d'espérance de Bellman associée à $\pi_e$ : SARSA apprend donc $Q^{\pi_e}$, c'est-à-dire la valeur de la politique exploratoire incluant ses propres actions aléatoires. Sur le lac glissant, un agent SARSA maintenant $\epsilon = 0.05$ attribuerait aux cases voisines des trous une valeur inférieure à celle qu'y obtient $\pi^*$, car ses propres pas aléatoires l'y font parfois tomber. Le Q-learning peut continuer d'explorer indéfiniment tout en extrayant une politique gloutonne conforme à $\pi^*$, comme nous l'avons constaté plus haut. Cette même propriété lui permet d'apprendre à partir d'expériences anciennes, d'un autre agent ou d'un journal fixe de transitions, pourvu que les données couvrent toutes les paires requises par la politique gloutonne. Lorsqu'un réseau de neurones remplace la table, cette souplesse peut toutefois déstabiliser l'apprentissage, comme le montrera le chapitre suivant.

<!--en:9d46ae7f-->
### Biais de maximisation

<!--en:286a23f0-->
Le maximum d'estimations bruitées tend à dépasser le maximum de leurs espérances, car l'opérateur maximum sélectionne préférentiellement les éléments dont les erreurs se trouvent être strictement positives. La fonction maximum étant convexe, l'inégalité de Jensen entraîne $\mathbb{E}[\max_{a'} \hat{Q}(s', a')] \geq \max_{a'} \mathbb{E}[\hat{Q}(s', a')]$, si bien que toute cible calculée par bootstrapping à partir d'une ligne bruitée hérite de ce *biais de maximisation* (maximization bias). Les courbes de taille du pas tracées plus haut le mettent clairement en évidence. Avec le programme par défaut, l'estimation de $Q(s_0, \textrm{left})$ grimpe d'abord au-dessus de $0.180$ avant d'y redescendre progressivement. En l'absence de bruit, un tel dépassement serait impossible : en partant d'une table nulle avec des récompenses jamais négatives, chaque mise à jour exacte ne peut qu'accroître les valeurs en restant sous $Q^*$, de sorte que l'itération sur les valeurs approche $0.180$ de façon monotone par valeurs inférieures. Ici, la courbe médiane se maintient au contraire vers $0.22$ ou davantage entre l'épisode $500$ et l'épisode $1{,}500$ : le bruit, filtré à travers le maximum, l'a poussée vers le haut. Les pics des exécutions affichées s'échelonnent entre environ $0.2$ et $0.33$, et sur douze graines la plupart des exécutions dépassent ainsi la valeur exacte de quelques centièmes à plus d'un dixième. Avec un pas constant, dont les estimations sont plus bruitées, le dépassement est encore plus marqué et avoisine $0.5$ pendant une grande partie du premier millier d'épisodes.

<!--en:536f2e19-->
Ce biais s'estompe à mesure que les estimations tabulaires convergent, mais il peut persister en approximation de fonctions, où le bruit ne s'annule jamais complètement. Le double Q-learning entretient deux estimateurs distincts, utilise l'un pour sélectionner l'action maximisante et l'autre pour en évaluer la valeur, éliminant ainsi le biais par excès au prix d'une légère tendance à la sous-estimation :cite:`vanHasselt.2010`. L'exercice :exref:`ex_qlearning-maximization-bias` l'implémente sur une tâche où ce biais de maximisation induit le Q-learning ordinaire en erreur.

<!--en:1e62898a-->
## Planification dans un modèle appris

<!--en:a4135651-->
Le Q-learning n'exploite chaque transition qu'une seule fois : il déplace un unique élément de la table puis jette l'échantillon, si bien que lorsque la valeur estimée près du but évolue ultérieurement, l'ancienne transition n'est plus là pour propager ce changement vers l'amont. Au lieu de les oublier, on peut dénombrer ces mêmes transitions. Notons $N(s, a, s')$ le nombre de transitions observées menant de $s$ vers $s'$ sous l'action $a$, et $N(s, a) = \sum_{s'} N(s, a, s')$. Ces compteurs définissent directement un modèle empirique estimé,

<!--en:f68165ab-->
à savoir la fréquence empirique de chaque successeur et la récompense moyenne observée pour chaque paire. Appliquer l'itération sur les valeurs à $(\hat{P}, \hat{r})$, en traitant ce modèle estimé comme s'il était exact, relève du principe d'*équivalence à la certitude*. Cela ramène le problème d'apprentissage sans modèle au problème de planification résolu dans la :numref:`sec_valueiter`.

<!--en:798fb7e3-->
La classe `Counts` enveloppe un environnement : elle laisse passer chaque interaction sans la modifier tout en enregistrant les compteurs $N(s, a, s')$ et la somme des récompenses reçues. Comme `q_learning` n'interagit avec l'environnement qu'à travers `reset` et `step`, elle s'exécute telle quelle sur cette enveloppe et apprend exactement la même table qu'en son absence. La fonction `learned_model` divise les compteurs pour former $\hat{P}$ et $\hat{r}$ puis les renvoie sous la forme d'une instance de `d2l.TabularMDP`. Les lignes associées aux paires jamais essayées restent nulles, de sorte que le planificateur les traite comme des impasses sans récompense :

<!--en:270c1e87-->
Dans quelle mesure le modèle exploite-t-il mieux les données collectées ? Accordons au Q-learning un budget court de $500$ épisodes puis un budget plus long de $2{,}000$ épisodes, chacun constituant une exécution complète dotée de son propre programme d'exploration. Sur les transitions recueillies lors de chaque exécution, nous comparons deux tables : celle apprise directement par le Q-learning, et les valeurs état-action issues du modèle estimé, obtenues par une mise à jour de Bellman à partir de sa solution par itération sur les valeurs. La fonction `grade` renvoie l'erreur en norme uniforme d'une table par rapport à `V_star` ainsi que le taux de réussite exact de sa politique gloutonne, calculé par `success` :

<!--en:c43df607-->
À faible volume de données, soit environ $10{,}000$ pas, la politique gloutonne planifiée l'emporte nettement : elle atteint typiquement le but environ deux fois sur trois, contre environ une fois sur deux pour celle du Q-learning, et se montre au moins aussi performante dans neuf exécutions sur dix environ. À ce budget, l'erreur maximale sur les valeurs est dictée par quelques cases rarement visitées ; elle est le plus souvent inférieure pour le modèle, quoique pas systématiquement, et les cinq exécutions affichées ici avantagent incidemment le Q-learning sur ce critère. Avec environ $47{,}000$ pas, les deux politiques gloutonnes deviennent optimales sur la plupart des exécutions, et les valeurs planifiées se révèlent environ deux fois plus précises : elles surpassent le Q-learning sur presque chaque graine et atteignent une précision comparable à celle de tables de Q-learning entraînées sur deux fois plus d'épisodes. L'explication tient exactement au mécanisme mis en lumière par la transition calculée à la main : le Q-learning ne fait remonter la valeur que d'une transition par visite, à l'aide de cibles calculées sur une table encore imprécise au moment où la transition est survenue. Le modèle conserve au contraire toutes les transitions en mémoire, et chacun des quelques centaines de balayages de l'itération sur les valeurs propage la récompense du but à travers l'ensemble de celles-ci. L'exercice :exref:`ex_qlearning-batch-td-monte-carlo` met en évidence ce même phénomène sur un processus à deux états.

<!--en:8f429352-->
Ce modèle empirique comporte néanmoins ses propres coûts. Il stocke $|\mathcal{S}|^2 |\mathcal{A}|$ compteurs, soit un millier de nombres environ ici mais un volume prohibitif dès que l'espace d'états s'agrandit, et chaque nouveau lot de données impose d'en recalculer la solution. En outre, le planificateur accorde une confiance aveugle à l'estimation : une paire jamais essayée passe pour une impasse sans valeur, tandis qu'une paire essayée une seule fois avec une issue chanceuse paraît meilleure qu'elle ne l'est réellement. La :numref:`sec_model_based` ajuste un tel modèle de transition par régression plutôt que par comptage sur le pendule, puis planifie à l'intérieur.

<!--en:3364ec8f-->
L'agent sait désormais apprendre des valeurs état-action optimales à partir de seuls échantillons et agir en conséquence, ou convertir ces mêmes échantillons en un modèle afin d'y planifier. Dans les deux cas, tout repose sur la manière dont les données sont collectées, or la règle $\epsilon$-gloutonne employée ici demeure rudimentaire : contrainte d'agir au hasard un pas sur vingt, même $\pi^*$ ne réussit plus qu'environ $54\%$ du temps au lieu de $73\%$, et l'extraction d'une politique gloutonne à partir d'une table exige un ensemble fini d'actions sur lequel prendre un maximum. La :numref:`sec_exploration` examine si une règle d'exploration plus fine permet d'apprendre autant tout en perdant moins en chemin ; plus loin dans le chapitre, c'est la politique elle-même qui deviendra l'objet directement appris.

<!--en:30ac03ff-->
## Résumé

<!--en:4b56f23f-->
Le Q-learning remplace l'espérance de la mise à jour de Bellman par une unique transition observée et déplace l'élément visité d'un pas $\alpha$ le long de l'erreur de différence temporelle $\delta$. En espérance, ce déplacement équivaut à un pas amorti d'itération sur les valeurs, et comme l'opérateur de Bellman est contractant, le Q-learning tabulaire converge vers $Q^*$ dès lors que chaque paire est essayée infiniment souvent avec des tailles du pas vérifiant les conditions de Robbins-Monro. Il s'agit d'une méthode de semi-gradient : une descente de gradient sur le carré de l'erreur de différence temporelle converge vers un autre point lorsque les transitions sont aléatoires, du fait du problème du double échantillonnage. Sur le lac glissant, ses tables gloutonnes atteignent l'optimalité lors d'une exécution typique, le programme de taille du pas gouverne la vitesse de convergence, et la présence du maximum dans la cible rend la méthode hors politique tout en biaisant temporairement ses estimations vers le haut tant qu'elles demeurent bruitées. Dénombrer ces mêmes transitions pour planifier dans le modèle estimé fournit des valeurs plus précises à partir des mêmes données, au prix du stockage et de la résolution du modèle.

<!--en:2294243a-->
## Exercices

<!--en:82cde62d-->
1. **TD par lots face à Monte-Carlo.** Un processus de récompense markovien est un MDP
   dépourvu d'actions : chaque état possède une distribution fixée sur la récompense
   et l'état successeur. Considérons un tel processus comportant deux
   états non terminaux $x$ et $y$, avec $\gamma = 1$. Un lot rassemble huit
   épisodes : un épisode va de $x$ en $y$ avec récompense $0$ puis se termine
   avec récompense $0$ ; six démarrent en $y$ et se terminent avec récompense $1$ ; un dernier
   démarre en $y$ et se termine avec récompense $0$. L'algorithme TD(0) est la forme en valeurs d'état
   de l':eqref:`eq_td_error` sans l'opérateur maximum,
   $V(s) \leftarrow V(s) + \alpha \big(r + \gamma V(s') - V(s)\big)$.
    1. Calculez les estimations de Monte-Carlo de $V(x)$ et de $V(y)$ sur ce
       lot, ainsi que les valeurs vers lesquelles converge TD(0) lorsqu'on rejoue ce
       lot un grand nombre de fois avec une petite taille du pas.
    1. Lequel de ces deux couples d'estimations présente la plus petite erreur quadratique sur les huit
       retours observés ?
    1. Estimez par comptage les probabilités de transition et les récompenses espérées
       du processus, puis résolvez exactement son équation de Bellman.
       Lequel des deux couples d'estimations cette solution reproduit-elle ?
    1. Lequel de ces deux couples devrait selon vous le mieux prédire les retours de futurs
       épisodes partant de $x$, et sous quelle hypothèse concernant le
       processus ?

    *Adapté de Richard S. Sutton et Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    exemple 6.4.*
   :exlabel:`ex_qlearning-batch-td-monte-carlo`

<!--en:c788c1fe-->
1. **Troncature assimilée à une terminaison.** Une tâche ne comporte qu'un état et qu'une
   action, verse une récompense de $1$ à chaque pas et ne se termine jamais. Une limite de
   temps tronque chaque épisode au bout de $H$ pas, comme le fait `FrozenLake-v1`
   après $100$ pas. Une implémentation fautive masque le terme de bootstrapping à l'aide de
   `terminated or truncated` au lieu de `terminated`.
    1. Avec des tailles du pas décroissantes, l'estimation converge vers la valeur pour
       laquelle la mise à jour espérée moyennée sur les $H$ transitions d'un épisode
       s'annule. Exprimez cette valeur limite en fonction de $\gamma$ et de $H$, puis
       comparez-la à la vraie valeur $1/(1 - \gamma)$ pour
       $\gamma = 0.95$ et $H = 100$. Quel facteur d'actualisation effectif
       cette implémentation fautive applique-t-elle implicitement ?
    1. Supposons à l'inverse que la limite de temps fasse réellement partie de la tâche, de sorte que
       le retour s'arrête véritablement au bout de $H$ pas. Montrez qu'aucun nombre unique
       ne peut représenter correctement la valeur de cet état. Adjoignez le nombre $h$ de pas
       restants à l'état, comme dans l'exercice :exref:`ex_mdp-time-limits`
       de la :numref:`sec_mdp`. Déterminez la valeur de chaque état augmenté $(s, h)$ et montrez
       que le masque `terminated or truncated` devient alors exact.
   :exlabel:`ex_qlearning-truncation-termination`

<!--en:221a3720-->
1. **SARSA glouton et Q-learning.** SARSA remplace le maximum de
   l':eqref:`eq_td_error` par la valeur de l'action $a'$ sélectionnée par la politique de
   comportement en $s'$, selon l':eqref:`eq_qlearning_sarsa`. Une
   implémentation sélectionne $a'$ avant de mettre à jour $Q(s, a)$, puis exécute effectivement
   $a'$ au pas suivant. Supposons que les deux méthodes choisissent leurs actions de façon purement
   gloutonne sur leurs tables courantes respectives en départageant les ex æquo selon la même règle fixe.
   SARSA et le Q-learning deviennent-ils alors exactement le même algorithme, effectuant les mêmes choix
   d'actions et les mêmes mises à jour ? S'ils diffèrent, construisez une transition
   sur le lac calme ainsi que des valeurs initiales de table pour lesquelles les deux méthodes choisissent
   des actions différentes au pas suivant.

    *Adapté de Richard S. Sutton et Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    exercice 6.12.*
   :exlabel:`ex_qlearning-greedy-sarsa`

<!--en:61ee3bbd-->
1. [code] **Le contre-exemple du double échantillonnage.** ● Construisez un MDP à trois états
   ne comportant qu'une seule action par état. Depuis l'état $s$, l'action verse une récompense de
   $0$ et mène vers $u_1$ ou vers $u_2$ avec probabilité $1/2$ chacune. Depuis $u_1$,
   elle verse une récompense de $1$ et termine l'épisode ; depuis $u_2$, elle verse une récompense de $0$ et
   termine l'épisode. Notons $Q(s)$, $Q(u_1)$ et $Q(u_2)$ les trois éléments de la table.
    1. Différentiez un terme de l'objectif empirique de
       l':eqref:`q_learning_optimization_problem` par rapport à la table.
       Quels éléments présentent une dérivée non nulle, et laquelle de ces
       dérivées la mise à jour par semi-gradient de l':eqref:`eq_td_error` omet-elle ?
    1. Écrivez les valeurs exactes $Q^*$ de ces trois éléments.
    1. Pour une distribution $d$ uniforme sur les trois états, écrivez explicitement l'objectif en
       population de l':eqref:`eq_double_sampling` et déterminez son minimiseur sous forme de
       solution analytique en fonction de $\gamma$. Quels éléments ce
       minimiseur déforme-t-il par rapport à $Q^*$, et dans quel sens ?
    1. En visitant les trois états à fréquence égale avec une taille du pas décroissante,
       exécutez d'une part la mise à jour par semi-gradient et d'autre part la descente de gradient stochastique
       sur la dérivée complète calculée à la partie (a). Vérifiez que chacune converge vers
       le point prédit aux parties (b) et (c).
    1. Supposons que l'environnement puisse être réinitialisé en $s$ de manière à fournir, à chaque
       visite en $s$, deux successeurs indépendants. Utilisez le premier dans la
       cible et le second dans la dérivée de la partie (a). Montrez que
       le gradient stochastique ainsi construit est un estimateur sans biais du gradient du
       résidu quadratique de Bellman, et vérifiez par simulation qu'il
       converge bien vers $Q^*$.
   :exlabel:`ex_qlearning-double-sampling-counterexample`

<!--en:ab077ea7-->
1. [code] **Tailles du pas à budget fini.** ● Cette section a comparé une
   taille du pas constante aux programmes $\alpha = 1/(1 + c\, n)$ pour
   $c = 0.1$ et $c = 1$, où $n$ dénombre les visites de l'élément considéré,
   visite courante incluse. Pour l'analyse théorique, assimilons les cibles reçues par
   un élément donné à des tirages indépendants de moyenne $m$ et de variance
   $\sigma^2$.
    1. Pour un pas constant $\alpha$, calculez la variance asymptotique de l'estimation après un
       grand nombre de mises à jour. Évaluez-la en $\alpha = 0.9$ pour l'élément
       $Q(s_0, \textrm{left})$, en prenant pour cibles $r + \gamma V^*(s')$ avec
       $s'$ tiré selon `mdp.P[0, a0]` et `V_star` issu de cette section, puis
       comparez l'écart-type obtenu à la dispersion des
       estimations finales à pas constant affichées autour de la valeur
       exacte $0.180$. Quelle hypothèse de cette analyse simplifiée est mise en défaut pour cet
       élément, et d'où provient le surplus de dispersion observé ?
    1. Pour $c = 1$, exprimez l'estimation après $n$ visites comme une moyenne pondérée
       de la valeur initiale et des $n$ cibles reçues. Quel poids reçoit
       l'initialisation à zéro ?
    1. Pour un $c$ quelconque, écrivez sous forme de produit le poids attribué à la $k$-ième cible au bout de $n$
       visites, puis comparez le logarithme de ce produit à une
       intégrale afin de montrer que ce poids croît comme $k^{1/c - 1}$ en fonction de $k$
       pour $k \leq n$ grand. Comment le choix $c = 0.1$ traite-t-il les cibles
       calculées au début de l'apprentissage à partir d'une table encore très imprécise ?
    1. Faites varier $c \in \{0.01, 0.03, 0.1, 0.3, 1\}$ sur le lac glissant, à raison de
       cinq graines par valeur, et tracez en fonction de $c$ d'une part l'erreur finale ponctuelle
       $|\hat{Q}(s_0, \textrm{left}) - Q^*(s_0, \textrm{left})|$ et d'autre part l'erreur en norme
       uniforme $\|\hat{Q} - Q^*\|_\infty$ sur l'ensemble de la table. Expliquez
       l'allure de ces courbes à la lumière des parties (a) et (c). Ces deux mesures d'erreur
       sélectionnent-elles la même valeur optimale de $c$ ?
   :exlabel:`ex_qlearning-step-sizes`

<!--en:0467eb2c-->
1. [code] **Échantillons d'environnement face aux mises à jour du modèle.** ● Prenons `Q_star` pour vérité terrain.
    1. Enregistrez $\|\hat{Q} - Q^*\|_\infty$ à l'issue de chaque épisode de
       `q_learning` sur le lac glissant et tracez cette erreur en fonction du nombre cumulé de
       pas d'environnement, totalisé par le tableau `visits`. Sur le même
       graphique, tracez l'erreur de l'itération sur les valeurs, en posant $Q_k$ = `mdp.backup`
       appliqué au $k$-ième itéré de `d2l.value_iteration`, en fonction du nombre
       de mises à jour élémentaires de Bellman à raison de $64$ par balayage. Combien de mises à jour faut-il à l'itération
       sur les valeurs pour atteindre le niveau d'erreur obtenu par le Q-learning après
       $4000$ épisodes ?
    1. Exécutez `q_learning` sur `Counts(env)` et, après $100$, $400$, $1000$
       puis $4000$ épisodes, résolvez `learned_model` à l'aide de
       `d2l.value_iteration`, comme dans le texte. Ajoutez au graphique l'erreur des
       valeurs état-action issues de ce modèle aux nombres correspondants de pas d'environnement.
       Combien de pas d'environnement faut-il au modèle appris pour égaler l'erreur
       du Q-learning à $4000$ épisodes, et combien de mises à jour de Bellman coûte chaque
       résolution complète du modèle ?
    1. L'itération sur les valeurs consomme des mises à jour du modèle, le Q-learning consomme des
       pas d'environnement, et la planification sur modèle estimé de la partie (b) consomme
       les deux. Supposons qu'un pas d'interaction avec l'environnement coûte autant de calcul
       que $b$ mises à jour de Bellman. À partir de vos mesures, déterminez sur quelle plage de valeurs de
       $b$ chacune des trois méthodes atteint l'erreur du Q-learning à
       $4000$ épisodes pour le coût total le plus faible. Lesquelles de ces trois méthodes
       restent accessibles à un agent qui n'a pas directement accès au noyau de
       transition ?
   :exlabel:`ex_qlearning-samples-backups`

<!--en:631dde7a-->
1. [code] **Biais de maximisation dans une tâche à deux états.** ● Chaque épisode
   démarre à l'état $s_0$, où deux actions sont proposées : *droite* termine immédiatement l'épisode avec une
   récompense de $0$, tandis que *gauche* mène à l'état $s_1$ avec une récompense de $0$. En $s_1$,
   chacune des $m$ actions disponibles termine l'épisode en versant une récompense tirée selon
   $\mathcal{N}(-0.1, 1)$, de sorte que choisir *gauche* est une erreur. Utilisez $\gamma = 1$, la
   taille du pas constante $\alpha = 0.1$, une initialisation nulle et
   `epsilon_greedy` avec $\epsilon = 0.1$.
    1. Implémentez le Q-learning tabulaire pour $m = 10$ et tracez en fonction du numéro
       d'épisode la proportion d'exécutions qui choisissent *gauche* en $s_0$,
       moyennée sur $1000$ exécutions indépendantes de $300$ épisodes chacune. Quelle proportion présenterait un
       agent $\epsilon$-glouton agissant directement sur la vraie table $Q^*$ ?
    1. Le double Q-learning :cite:`vanHasselt.2010` entretient deux tables $Q_1$
       et $Q_2$, agit de façon $\epsilon$-gloutonne selon la somme $Q_1 + Q_2$ et tire à pile ou face avec une pièce équilibrée
       à chaque transition. Sur face, il applique la mise à jour
       $$Q_1(s, a) \leftarrow Q_1(s, a) + \alpha \big( r + \gamma\, Q_2(s', \mathrm{argmax}_{a'} Q_1(s', a')) - Q_1(s, a) \big),$$
       et sur pile, il applique la mise à jour symétrique en échangeant le rôle des deux
       tables. Ajoutez sa courbe au graphique précédent.
    1. Toute récompense accessible après avoir choisi *gauche* possède une moyenne strictement négative. Expliquez
       comment l'estimation $Q(s_0, \textrm{left})$ du Q-learning ordinaire parvient néanmoins à devenir
       strictement positive. Prédisez comment évolue la courbe du Q-learning pour
       $m = 1$ et pour $m = 100$, puis vérifiez-le expérimentalement. Pour
       $m = 100$, quelle part de cet effet provient du bruit des estimations, et quelle part tient à la présence d'actions
       qui n'ont encore jamais été essayées ?

    *Adapté de Richard S. Sutton et Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    exemple 6.7.*
   :exlabel:`ex_qlearning-maximization-bias`

<!--en:1eaf2b87-->
1. [code] **SARSA et Q-learning au bord de la falaise.** ● Dans l'environnement `CliffWalking-v1`,
   l'agent traverse une grille de taille $4 \times 12$ depuis le coin inférieur gauche jusqu'au
   coin inférieur droit. Chaque pas coûte $-1$, tandis qu'un pas dans la falaise longeant
   le bord inférieur coûte $-100$ et renvoie immédiatement l'agent à la case départ.
   Utilisez $\gamma = 1$, la taille du pas constante $\alpha = 0.5$ et un taux d'exploration constant
   $\epsilon = 0.1$.
    1. Écrivez `sarsa`, une variante de `q_learning` qui sélectionne la prochaine action
       $a'$ à l'aide de `d2l.epsilon_greedy` avant la mise à jour, l'utilise dans la
       cible de l':eqref:`eq_qlearning_sarsa`, puis l'exécute effectivement au pas suivant. Entraînez les deux méthodes pendant
       $500$ épisodes sur dix graines et tracez le retour obtenu par épisode.
    1. Suivez depuis le départ la politique gloutonne extraite de chacune des tables finales. Quel
       chemin chaque méthode a-t-elle appris, et quelle en est la longueur ? Laquelle des deux méthodes
       recueille le meilleur retour cumulé pendant l'entraînement lui-même, et pourquoi ces deux comparaisons
       aboutissent-elles à des conclusions opposées ?
    1. Faites décroître progressivement $\epsilon$ vers zéro au cours de l'entraînement. Qu'advient-il des deux
       chemins appris, et vers quelles valeurs converge chacune des deux méthodes à la
       limite ?

    *Adapté de Richard S. Sutton et Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    exemple 6.6.*
   :exlabel:`ex_qlearning-cliff-walking`

<!--en:f8c6172a-->
[Discussions](https://d2l.discourse.group/t/36797)

<!--en:356fdf80-->
Apprentissage par différences temporelles<br>**mises à jour échantillonnées · Q-learning et SARSA · biais de double échantillonnage · tailles du pas de Robbins-Monro · biais de maximisation · planification à équivalence à la certitude**

<!--en:2f1f4b17-->
::: {.slide title="Apprendre à agir sans la table de transition P"}

<!--en:b0445376-->
[Motivation et modèle mental]{.kicker}

<!--en:0ab460ad-->
La programmation dynamique sommait sur toutes les glissades possibles à l'aide du tenseur connu $P(s' \mid s, a)$, tandis qu'un agent déposé sur un lac inconnu n'observe qu'une unique transition réalisée par pas :

<!--en:13ec2826-->
- **Réalité à un seul échantillon :** commander *bas* à la case 9 produit un unique tirage $(r, s')$ de l'environnement, jamais la distribution complète $(1/3, 1/3, 1/3)$ sur les cases 8, 13 et 10.

<!--en:fe810973-->
- **Approximation stochastique :** Sutton (1988) et Watkins (1989) ont remplacé l'espérance exacte de la mise à jour de Bellman par un unique successeur observé en effectuant un petit pas amorti $\alpha$ dans sa direction.

<!--en:d826ecad-->
::: {.slide title="Pourquoi la commande sans modèle apprend les valeurs état-action Q"}

<!--en:1825611e-->
[Valeurs d'état face aux valeurs état-action]{.kicker}

<!--en:498c3c69-->
- **Pourquoi $V^*(s)$ ne s'échantillonne pas directement :** dans $\max_a \mathbb{E}_{s'}[r + \gamma V(s')]$, l'opérateur $\max_a$ se trouve *à l'extérieur* de l'espérance.

<!--en:28382a73-->
- **Pourquoi $Q^*(s, a)$ s'échantillonne directement :** à $(s, a)$ fixé, $\mathbb{E}_{s'}$ se trouve *à l'extérieur* de $\max_{a'} Q(s', a')$, faisant de $r + \gamma \max_{a'} Q(s', a')$ un échantillon sans biais de $(\mathcal{T}Q)(s, a)$.

<!--en:fafe2110-->
::: {.slide title="Des mises à jour exactes de Bellman aux cibles échantillonnées"}

<!--en:ecb9103a-->
[La mise à jour du Q-learning]{.kicker}

<!--en:0ba3b488-->
La comparaison des panneaux (c) et (d) montre comment le Q-learning remplace la moyenne sur l'environnement par l'unique transition observée tout en conservant la maximisation gloutonne à l'état suivant $s'$ :

<!--en:6aa19915-->
- **Erreur de différence temporelle (TD) $\delta_t$ :** mesure l'écart entre la cible par bootstrapping à un pas $y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$ et l'estimation courante $Q(s_t, a_t)$.

<!--en:c732830b-->
::: {.slide title="Bootstrapping face à l'estimation de Monte-Carlo"}

<!--en:eb86dc8c-->
[Compromis biais-variance dans les cibles de valeur]{.kicker}

<!--en:b7bc5ff4-->
- **Cible de Monte-Carlo ($R_t = \sum_{k \geq 0} \gamma^k r_{t+k}$) :** doit attendre la fin de l'épisode ; sans biais pour $Q^{\pi_e}$, mais accumule une forte variance de transition sur toute la fin de trajectoire.

<!--en:6f880448-->
- **Cible TD à un pas ($y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$) :** met à jour en ligne après chaque transition individuelle avec une faible variance à un pas, troquant le bruit de fin d'épisode contre le biais courant de la table tout en estimant $Q^*$ hors politique.

<!--en:c7041c83-->
::: {.slide title="Suivre la remontée de la valeur au fil des visites"}

<!--en:5111126b-->
[Calcul détaillé à la main]{.kicker}

<!--en:c1eba7bf-->
- **Première entrée dans le but ($14 \xrightarrow{\textrm{right}} 15$) :** la cible terminale $y = 1$ met à jour $Q(14, \textrm{right}) \leftarrow 0.500$.

<!--en:7076647d-->
- **Arrivée en 14 ($13 \xrightarrow{\textrm{right}} 14$) :** applique le bootstrapping $y = 0.95(0.500) = 0.475$, fixant $Q(13, \textrm{right}) \leftarrow 0.238$.

<!--en:cefdc94f-->
- **Glissade vers la case 10 non visitée ($14 \xrightarrow{\textrm{right}} 10$) :** la cible $y = 0$ ramène $Q(14, \textrm{right}) \leftarrow 0.250$, illustrant pourquoi $\alpha_n$ doit décroître.

<!--en:1f050bb8-->
::: {.slide title="Pourquoi le Q-learning est un semi-gradient et non des moindres carrés"}

<!--en:d229612b-->
[Le problème du double échantillonnage]{.kicker}

<!--en:9733aff9-->
- **Pourquoi le gradient complet sur $\delta^2$ échoue (Baird, 1995) :** minimiser $\delta_i^2$ empirique pénalise la variance de transition $\textrm{Var}(y \mid s, a)$, rapprochant artificiellement les valeurs des branches stochastiques $Q(u_1), Q(u_2)$.

<!--en:bff111d8-->
- **Correction par semi-gradient :** maintenir $y_i = r_i + \gamma \max_{a'} Q(s_i', a')$ figée durant le pas afin que $\mathbb{E}[\delta \mid s, a] = (\mathcal{T}Q)(s, a) - Q(s, a)$.

<!--en:91a7e54a-->
::: {.slide title="Tailles du pas de Robbins-Monro et convergence"}

<!--en:92092676-->
[Éliminer le bruit de transition par moyennage]{.kicker}

<!--en:d74843d6-->
Lors de la $n$-ième visite de la paire $(s, a)$, poser $\alpha_n = 1/n$ calcule la moyenne empirique exacte des cibles ; plus généralement, Robbins et Monro (1951) imposent :

<!--en:d593e228-->
- **Théorème de convergence asymptotique (Watkins et Dayan, 1992) :** dans un MDP fini avec $\gamma < 1$, si chaque paire $(s, a)$ est visitée infiniment souvent et que $\alpha_n(s, a)$ vérifie Robbins-Monro, alors $Q_n \to Q^*$ avec probabilité $1$.

<!--en:9bf2ec86-->
- **Écueil à budget fini de $\alpha_n = 1/n$ :** une pondération uniforme donne aux premières cibles (calculées lorsque $Q$ était encore quasi nulle) le même poids qu'aux dernières, exigeant un nombre de mises à jour exponentiel en $1/(1-\gamma)$ (Even-Dar et Mansour, 2003).

<!--en:debee8b2-->
- **Programme par défaut à poids polynomiaux :** le choix $\alpha_n = 1/(1 + 0.1\,n)$ vérifie Robbins-Monro tout en pondérant la $k$-ième cible proportionnellement à $\approx k^9$, oubliant rapidement les premières cibles nulles.

<!--en:b0f73b5f-->
::: {.slide title="Masquer le bootstrapping uniquement à la terminaison"}

<!--en:8f52446a-->
[Traiter correctement les fins d'épisode]{.kicker}

<!--en:a1f09f98-->
Lorsqu'un pas aboutit en $s'$, il faut annuler le terme de bootstrapping $\max_{a'} Q(s', a')$ lors d'une terminaison physique (`terminated=True`), mais le conserver lors d'une troncature d'horloge (`truncated=True`) :

<!--en:0290dce9-->
- **Trous terminaux et but :** ont un retour futur nul, de sorte que `(1 - terminated)` masque `Q[s_next].max()`.

<!--en:74bd13bc-->
- **Limite de temps de 100 pas :** interrompt l'enregistrement sur de la glace active ; masquer sur `truncated` écraserait à tort vers zéro les valeurs au voisinage du pas 100.

<!--en:c66251ee-->
::: {.slide title="Politique de comportement epsilon-gloutonne avec départage aléatoire"}

<!--en:1d01f36f-->
[Garantir l'essai de toutes les paires]{.kicker}

<!--en:69ef0087-->
Pour éviter que la sélection gloutonne ne reste bloquée sur une table nulle non visitée ou n'ignore définitivement une action sous-estimée, la politique de comportement $\pi_e$ explore avec probabilité $\epsilon$ :

<!--en:2ae3818e-->
- **Pourquoi le départage aléatoire des ex æquo est essentiel :** sur une table entièrement nulle, `np.argmax` renvoie de façon déterministe l'indice `0` (action *gauche*), tandis qu'un départage uniforme explore même lorsque $\epsilon$ est petit.

<!--en:76759ca2-->
::: {.slide title="La boucle d'entraînement du Q-learning tabulaire"}

<!--en:908271a0-->
[Implémentation en NumPy]{.kicker}

<!--en:fcfdcd06-->
`q_learning` fait décroître $\epsilon$ linéairement de $1.0$ à $0.05$ sur la première moitié de l'entraînement et ajuste la taille du pas de chaque paire selon son compteur de visites `visits[s, a]` :

<!--en:30342af8-->
- **Pure arithmétique d'indices :** chaque pas d'environnement met à jour un seul élément `Q[s, a]` en temps $O(|\mathcal{A}|)$ à partir du seul quintuplet `(s, a, r, s_next, terminated)`.

<!--en:46ea1a8f-->
::: {.slide title="Pourquoi la courbe d'entraînement plafonne vers 0,50"}

<!--en:2b4e4bb4-->
[Retour de comportement face à l'évaluation gloutonne]{.kicker}

<!--en:4e6e9d05-->
Sur 5 graines de $4{,}000$ épisodes sur FrozenLake glissant, la moyenne mobile sur 200 épisodes des retours d'entraînement grimpe puis se stabilise vers $0.50$ :

<!--en:ded4fb6a-->
- **Ce que mesure réellement la courbe :** les retours d'entraînement évaluent la *politique de comportement* $\pi_e$, qui continue de prendre une action aléatoire un pas sur vingt ($\epsilon = 0.05$) après l'épisode $2{,}000$.

<!--en:c3220adb-->
- **Le coût de l'exploration :** même la politique optimale exacte $\pi^*$, forcée d'agir au hasard au taux $\epsilon = 0.05$, voit son taux de réussite en 100 pas chuter de **$73.0\%$ à $53.7\%$**.

<!--en:0a8bd8c1-->
::: {.slide title="Évaluer les tables apprises face aux valeurs exactes V* et Q*"}

<!--en:7d16f0b2-->
[Évaluation exacte sur le modèle]{.kicker}

<!--en:12205e5f-->
L'évaluation exacte des politiques gloutonnes apprises $\mathrm{argmax}_a \hat{Q}(s, a)$ avec $\epsilon = 0$ révèle que chaque graine a retrouvé une politique optimale :

<!--en:4a420ff4-->
- **Regret glouton nul :** chaque graine atteint un regret de $0.000$ sous $Q^*$ et le plein taux de réussite de **$73.0\%$** après une médiane de $\approx 96{,}000$ pas d'environnement.

<!--en:f5b9cabf-->
- **Erreur asymétrique :** les valeurs d'état $\max_a \hat{Q}(s, a)$ approchent $V^*$ à $0.03$ près, tandis que les éléments des actions sous-optimales présentent une erreur plus marquée ($0.05$–$0.17$), car ils ne sont visités que lors des pas d'exploration aléatoire.

<!--en:f11a23a3-->
::: {.slide title="Table Q apprise face à l'itération sur les valeurs exacte"}

<!--en:775e9956-->
[Visualiser la politique gloutonne]{.kicker}

<!--en:0263a7de-->
La comparaison des valeurs apprises $\max_a \hat{Q}(s, a)$ et des commandes gloutonnes de la graine 0 avec l'itération sur les valeurs exacte confirme la stratégie adaptée aux glissades :

<!--en:7e587962-->
- **Départage d'une égalité exacte à la case 6 :** la graine 0 commande *droite* (`>`) à la case 6 alors que l'itération sur les valeurs a retenu *gauche* (`<`) ; les deux actions ont exactement la même valeur $Q^*(6, \textrm{left}) = Q^*(6, \textrm{right})$ et le même risque $1/3$ de chute dans un trou.

<!--en:2ec0fa29-->
::: {.slide title="Programmes de taille du pas sur glace calme et glissante" layout="tight"}

<!--en:6ba35433-->
[Dynamique de convergence à budget fini]{.kicker}

<!--en:f553becf-->
Sur glace calme déterministe, les cibles ont une variance de transition nulle si bien qu'un pas constant $\alpha = 0.9$ résout le lac en $3{,}500$ pas ; sur glace glissante, le suivi de $Q(s_0, \textrm{left})$ face à $Q^*(s_0, \textrm{left}) = 0.180$ départage trois programmes :

<!--en:05564744-->
- **Pas constant $\alpha = 0.9$ :** ne se stabilise jamais, oscillant fortement entre $0.05$ et $0.25+$ au gré des glissades individuelles.

<!--en:f1846d16-->
- **Moyenne empirique $1/(1+n)$ :** reste piégée sous $0.03$, car les premières cibles nulles conservent leur plein poids en $1/n$.

<!--en:439d7d74-->
- **Programme par défaut $1/(1+0.1n)$ :** décroît assez lentement pour oublier les zéros initiaux et se stabilise au voisinage de $0.180$.

<!--en:39b3f45a-->
::: {.slide title="Q-learning hors politique et SARSA sous la politique courante"}

<!--en:1e9febfa-->
[Politique cible face à la politique de comportement]{.kicker}

<!--en:39bc8a82-->
- **Hors politique (Q-learning) :** apprend $Q^*$ pour la politique cible gloutonne quelle que soit la politique de comportement ayant généré $(s, a, r, s')$.

<!--en:41d76097-->
- **Sous la politique courante (SARSA) :** applique le bootstrapping sur l'action $a' \sim \pi_e(\cdot \mid s')$ effectivement exécutée au pas suivant, convergeant vers $Q^{\pi_e}$.

<!--en:a95a8b96-->
::: {.slide title="Biais de maximisation et double Q-learning"}

<!--en:a0420b05-->
[Pourquoi le maximum d'estimations bruitées surestime]{.kicker}

<!--en:6445e5cf-->
Dans la trajectoire de $Q(s_0, \textrm{left})$ ci-dessus, les mises à jour exactes parties de zéro s'approchent de $0.180$ de manière monotone par valeurs inférieures, alors que le Q-learning dépasse la cible jusqu'à $0.22$–$0.33$ entre les épisodes 500 et 1500 :

<!--en:d0e3f35c-->
- **Inégalité de Jensen sur $\max$ :** prendre le maximum d'estimations bruitées sélectionne l'action présentant momentanément une erreur d'estimation strictement positive, biaisant vers le haut chaque cible obtenue par bootstrapping.

<!--en:2faf54a9-->
- **Double Q-learning (van Hasselt, 2010) :** entretient deux tables indépendantes $\hat{Q}_A$ et $\hat{Q}_B$, utilisant $\hat{Q}_A$ pour sélectionner $a^* = \mathrm{argmax}_{a'} \hat{Q}_A(s', a')$ et $\hat{Q}_B(s', a^*)$ pour évaluer sa cible, ce qui élimine le biais de maximisation vers le haut.

<!--en:f9a73ce6-->
::: {.slide title="Planification à équivalence à la certitude dans un modèle appris"}

<!--en:afa21842-->
[Efficacité d'échantillonnage : sans modèle face à base de modèle]{.kicker}

<!--en:5290c04b-->
Au lieu d'écarter chaque transition $(s, a, r, s')$ après un seul pas TD, on peut compiler les compteurs empiriques $N(s, a, s')$ dans $\hat{P}(s' \mid s, a) = N(s, a, s')/N(s, a)$ et exécuter l'itération sur les valeurs sur $(\hat{P}, \hat{r})$ :

<!--en:5cac4c79-->
- **Propagation globale face à la propagation locale :** à 500 épisodes ($\approx 10{,}000$ pas), planifier dans $\hat{P}$ atteint un taux de réussite médian de $63.9\%$ contre $48.6\%$ pour le Q-learning, car l'itération sur les valeurs propage les récompenses simultanément à travers toutes les transitions enregistrées.

<!--en:7cd8a964-->
::: {.slide title="Vérification des acquis : commande par différences temporelles"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:9da0f1b0-->
Vérifier la maîtrise des mises à jour TD, des tailles du pas et des modèles empiriques :

<!--en:d5a2d7fa-->
1. **Mise à jour TD à la main :** supposons $Q(14, \textrm{right}) = 0.25$ et que, lors de la visite suivante, *droite* glisse dans le but terminal ($r = 1$). Avec $\alpha = 0.5$, quelles sont l'erreur TD $\delta$ et la nouvelle valeur de l'élément ?

<!--en:9c0deb6d-->
2. **Conditions de Robbins-Monro :** pourquoi $\alpha_n = 1/(1 + n)$ vérifie-t-il le théorème de convergence de Robbins-Monro tout en donnant de mauvais résultats après $4{,}000$ épisodes sur FrozenLake glissant ?

<!--en:7f8b737e-->
3. **Écueil de l'approche à base de modèle :** dans une planification à équivalence à la certitude, que suppose le noyau empirique $\hat{P}$ au sujet d'une paire état-action $(s, a)$ essayée une seule fois et ayant malencontreusement glissé dans un trou ?

<!--en:557b98b6-->
**Réponses :**

<!--en:a6beb8c3-->
1. Le but étant terminal, la cible vaut $y = 1.0$, l'erreur TD vaut $\delta = 1.0 - 0.25 = +0.75$ et $Q(14, \textrm{right}) \leftarrow 0.25 + 0.5(0.75) = 0.625$.

<!--en:ba413a81-->
2. $\alpha_n = 1/(1+n)$ pondère uniformément toutes les cibles (moyenne empirique en $1/n$) ; comme les premières cibles proviennent d'une table nulle, il faut un nombre de visites exponentiel en $1/(1-\gamma) = 20$ pour diluer ces zéros initiaux.

<!--en:c37e56e5-->
3. Avec $N(s, a) = 1$, $\hat{P}(\textrm{hole} \mid s, a) = 1/1 = 1.0$ ; le planificateur se fie aveuglément à l'estimation empirique et traite $(s, a)$ comme une chute certaine jusqu'à ce que l'exploration impose une nouvelle visite.

<!--en:492b4da4-->
::: {.slide title="Résumé : commande tabulaire sans modèle et à base de modèle"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:59a03092-->
| Méthode | Cible / règle de mise à jour | Type de politique et propriétés clés |

<!--en:1868d39f-->
| **Monte-Carlo** | $Q(s_t, a_t) \leftarrow Q + \alpha(R_t - Q(s_t, a_t))$ | Cible sans biais ; forte variance cumulée sur toute la fin d'épisode |

<!--en:b285a5c7-->
| **SARSA** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma Q(s', a') - Q(s, a))$ | TD sous la politique courante ; apprend $Q^{\pi_e}$ en intégrant le risque lié à l'exploration |

<!--en:7bc3bc82-->
| **Q-learning** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma \max_{a'} Q(s', a') - Q(s, a))$ | TD par semi-gradient hors politique ; converge vers $Q^*$ sous Robbins-Monro |

<!--en:e037837b-->
| **Double Q-learning** | $y = r + \gamma Q_B(s', \mathrm{argmax}_{a'} Q_A(s', a'))$ | Découple sélection et évaluation de l'action pour éliminer le biais de maximisation |

<!--en:d03f4730-->
| **Planification empirique** | Résoudre $V = \mathcal{T}_{\hat{P}, \hat{r}} V$ sur $\hat{P} = N(s,a,s')/N(s,a)$ | Haute efficacité d'échantillonnage ; requiert un stockage du modèle en $O(|\mathcal{S}|^2|\mathcal{A}|)$ |
