<!--en:9ab3c867-->
# Programmation dynamique

<!--en:730c0ea3-->
La section précédente a représenté le lac gelé par deux tableaux et un facteur d'actualisation, tout en laissant une question en suspens. Sur la case 9, *bas* est la seule commande qui ne risque pas de faire glisser l'agent dans le trou voisin, mais elle le fait dériver latéralement deux fois sur trois. Cette sécurité vaut-elle les coups perdus ? Sur glace calme, il n'y aurait aucune hésitation : le plus court chemin jusqu'au but compte six coups, et le suivre est optimal. Sur glace glissante, ce plus court chemin longe les trous, si bien qu'une commande qui rapproche d'une case peut, sur une glissade, mettre brutalement fin à l'épisode. La meilleure commande ne se lit donc pas sur la seule case visée : elle dépend de la récompense que l'agent peut encore espérer recueillir depuis chacune des cases où il risque d'atterrir, en supposant qu'il continue d'y agir au mieux par la suite.

<!--en:c7da81f1-->
Richard Bellman a étudié ces problèmes de décision séquentielle dans les années 1950 et montré que ce score, la *valeur* d'un état, obéit à une équation locale :cite:`BellmanDPBook`. La valeur d'une case est égale à la récompense immédiate d'un coup augmentée de la valeur actualisée de la case où mène ce coup, moyennée sur les glissades possibles. Bien que les valeurs soient définies par l'intégralité du futur, chacune n'est reliée qu'à celles de ses voisines immédiates : on peut donc toutes les calculer conjointement en répétant une anticipation d'un seul pas. Bellman a donné à cette approche le nom de *programmation dynamique* (dynamic programming). Les solutions exactes qu'elle fournit constituent la cible que chercheront à approcher les méthodes d'apprentissage des sections suivantes, et sur un problème de petite taille elles nous permettent de vérifier rigoureusement chacune de ces méthodes.

<!--en:a05bff06-->
Cette section définit les fonctions de valeur d'une politique fixée puis de la politique optimale, établit les équations de Bellman et démontre que l'application répétée de l'anticipation à un pas converge, assortie d'un critère d'arrêt certifié. Sur le lac glissant, la politique optimale qu'elle découvre atteint le but environ seize fois plus souvent que le plus court chemin, en choisissant dans quatre cases de tourner le dos au but ; nous calculons précisément pourquoi. En fin de section, nous revenons sur le bonus d'approche introduit à la section précédente et calculons comment il déforme la politique optimale. Tous les calculs effectués ici lisent directement la table de transition connue $P$.

<!--en:63c44335-->
## Fonctions de valeur et équations de Bellman

<!--en:d1ffe34a-->
### Politiques et valeurs

<!--en:960b970d-->
La :numref:`sec_mdp` a appelé politique toute règle de sélection des actions. Dans le cas général, une *politique* $\pi(a \mid s)$ est une distribution conditionnelle sur les actions $a \in \mathcal{A}$ sachant l'état $s \in \mathcal{S}$ : sur une case donnée du lac, les probabilités respectives de *gauche*, *bas*, *droite* et *haut* pourraient être $(0.4, 0.2, 0.1, 0.3)$. Nous notons $\pi(\cdot \mid s)$ la distribution complète à l'état $s$. Une politique *déterministe* concentre toute sa masse de probabilité sur une unique action, que nous notons alors simplement $\pi(s)$.

<!--en:e6a57176-->
Fixons une politique. Un agent partant de l'état $s_0$ tire $a_t \sim \pi(\cdot \mid s_t)$, transite vers $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ et recueille le retour actualisé $\sum_t \gamma^t r(s_t, a_t)$ défini dans la :numref:`sec_mdp`. Comme des exécutions distinctes engendrent des trajectoires différentes, nous évaluons l'état initial par la moyenne de ce retour,

<!--en:32a62b72-->
C'est la *fonction de valeur* de $\pi$. L'état initial étant quelconque, $V^\pi$ associe un nombre à chaque état : la récompense totale actualisée qu'un agent suivant $\pi$ à partir de cet état peut espérer recueillir. Sur le lac, l'unique récompense étant versée lors de l'entrée dans le but, $V^\pi(s)$ représente la probabilité d'atteindre le but depuis $s$, chaque réussite étant pondérée par $\gamma^t$ où $t$ désigne le pas d'entrée dans le but.

<!--en:1acd58c0-->
Or le dilemme posé à la case 9 consiste à comparer différentes commandes entre elles, tandis que $V^\pi$ prend déjà la moyenne sur les choix de la politique. La *fonction de valeur état-action* fige la première action puis suit la politique pour toute la suite :

<!--en:c32989e7-->
La somme sous l'espérance débute à $t = 1$ car la récompense initiale est fixée par le choix de $a_0$ : exécuter l'action imposée pendant un pas, puis suivre la politique indéfiniment. En prenant la moyenne de cette valeur état-action selon le premier choix de la politique elle-même, on retrouve immédiatement la valeur d'état :

<!--en:975432be-->
Ainsi, $V^\pi(s)$ est une moyenne pondérée des nombres $Q^\pi(s, \cdot)$ et ne peut jamais dépasser le plus grand d'entre eux : $\max_a Q^\pi(s, a) \geq V^\pi(s)$, avec égalité si et seulement si la politique concentre toute sa probabilité sur des actions réalisant ce maximum. Chaque étape d'amélioration de politique développée dans cette section repose sur cette inégalité élémentaire.

<!--en:75970310-->
### Les équations d'espérance

<!--en:7b600de9-->
Bien que les valeurs soient définies par des sommes infinies, la propriété de Markov relie chacune d'elles à celles de ses voisines immédiates. Découpons une trajectoire juste après sa première transition. La première partie contient l'action $a_0$, la récompense $r(s_0, a_0)$ et l'état suivant $s_1$ ; le reste forme une nouvelle trajectoire démarrant en $s_1$. En vertu de la propriété de Markov, le retour espéré de cette suite ne dépend du passé qu'à travers $s_1$ et vaut exactement $V^\pi(s_1)$. La valeur en $s_0$ est donc égale à la récompense immédiate espérée augmentée de la valeur espérée actualisée de l'état suivant :

<!--en:49fd169b-->
L'espérance extérieure porte sur le choix de l'action $a_0$ par la politique ; l'espérance intérieure porte sur le tirage de l'état suivant $s_1$ par l'environnement sachant cette action. Lorsque les espaces d'états et d'actions sont finis, ces espérances s'écrivent explicitement comme des sommes finies :

<!--en:18d825df-->
En conditionnant également par rapport à la première action, on obtient l'équation analogue pour la valeur état-action :

<!--en:2db2357b-->
Ce sont les *équations d'espérance de Bellman*. À politique fixée, l':eqref:`eq_dynamic_programming_val` constitue un système linéaire de $|\mathcal{S}|$ équations à $|\mathcal{S}|$ inconnues $V^\pi(s)$ : l'horizon infini s'est entièrement résorbé dans la relation de récurrence.

<!--en:a2ff5392-->
Examiner une seule case du lac éclaire la nature de ce système. Considérons une politique qui commande *bas* sur la case 14, juste à côté du but. La commande *bas* heurte le mur inférieur et maintient l'agent sur la case 14, tandis que les deux glissades latérales l'emmènent soit à gauche sur la case 13, soit à droite dans le but, ce qui verse une récompense de un. Chacune de ces trois issues ayant une probabilité $1/3$ et le but, état terminal, ayant une valeur nulle, l':eqref:`eq_dynamic_programming_val` évaluée à la case 14 s'écrit

<!--en:b6e924d6-->
L'inconnue $V^\pi(14)$ figure des deux côtés du signe égal, puisqu'une glissade peut laisser l'agent sur place, et $V^\pi(13)$ dépend à son tour de ses propres voisines, parmi lesquelles figure de nouveau la case 14. Dans un arbre de jeu sans cycle, on pourrait remplir les valeurs des feuilles vers la racine une par une. Sur le lac glissant, la présence de boucles impose de résoudre toutes ces équations simultanément : soit directement comme un système linéaire, soit en partant d'une estimation initiale et en réappliquant itérativement le membre de droite. Nous mettons en œuvre ces deux approches ci-dessous.

<!--en:8af570d1-->
Chacun des membres de droite ci-dessus évalue la même quantité entre crochets pour une paire état-action donnée : la récompense immédiate augmentée de la valeur espérée actualisée de l'état suivant. Cette opération d'anticipation d'un pas s'appelle une *mise à jour de valeur* (backup), car elle fait remonter les valeurs des états successeurs vers l'état courant. Sur les tableaux de `TabularMDP` introduits dans la :numref:`sec_mdp`, le calcul simultané de ces mises à jour pour toutes les paires état-action se réduit à un unique produit matriciel contractant le dernier axe de `P[s, a, s']` avec un vecteur de valeurs `V`. Nous l'ajoutons à la classe sous le nom de méthode `backup`, qui renvoie le tableau des valeurs anticipées indexé par $(s, a)$ :

<!--en:2e4fbddf-->
### L'équation d'optimalité

<!--en:3d871996-->
Une politique *optimale* maximise la fonction de valeur. En principe, la meilleure stratégie pourrait dépendre de l'état initial, consulter l'intégralité de l'historique de l'épisode ou recourir à de l'aléa. Pour un MDP fini actualisé, rien de tout cela n'est nécessaire, comme l'annonçait la :numref:`sec_mdp` :

<!--en:36afc271-->
**Proposition (existence d'une politique optimale uniforme).** *Dans tout MDP fini muni d'un facteur d'actualisation $0 \leq \gamma < 1$, il existe une politique optimale déterministe et stationnaire $\pi^*$ qui est optimale simultanément en tout état : $V^{\pi^*}(s) \geq V^\pi(s)$ pour tout $s \in \mathcal{S}$ et toute politique $\pi$, y compris les politiques stochastiques et celles qui dépendent de l'historique* :cite:`Puterman.1994`.

<!--en:e865eeec-->
La valeur d'une politique dépendant de l'historique reste définie par le même retour espéré. Posons $V^* \equiv V^{\pi^*}$ et $Q^* \equiv Q^{\pi^*}$, et cherchons quelle équation vérifie $V^*$. Deux inégalités fournissent immédiatement la réponse. D'une part, l'équation d'espérance appliquée à $\pi^*$ indique que $V^*(s)$ coïncide avec l'expression entre crochets $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s')$ évaluée en l'action $a = \pi^*(s)$ ; par conséquent, $V^*(s)$ ne saurait dépasser le plus grand de ces crochets. D'autre part, une politique qui exécute une action quelconque $a$ une première fois en $s$ puis suit $\pi^*$ à tous les pas suivants obtient pour valeur exactement le crochet associé à $a$ ; d'après la proposition précédente, aucune politique ne surpasse $\pi^*$, de sorte qu'aucun crochet ne peut dépasser $V^*(s)$. Réunies, ces deux comparaisons établissent que $V^*(s)$ est égale au maximum des crochets :

<!--en:6dd0deb2-->
C'est l'*équation d'optimalité de Bellman* :cite:`BellmanDPPaper,BellmanDPBook`. En langage courant, la valeur d'un état sous un jeu optimal est égale à la valeur du meilleur premier coup suivi d'un jeu optimal depuis tout état auquel ce coup peut mener. Contrairement à l'équation d'espérance, cette équation ne mentionne aucune politique : elle porte directement sur la table inconnue $V^*$, et l'opérateur maximum la rend non linéaire. La première comparaison montre en outre que l'action $\pi^*(s)$ réalise ce maximum. Une fois $V^*$ connue, il suffit donc d'une anticipation d'un pas à l'aide du modèle pour extraire une action optimale :

<!--en:d7ccc7ef-->
La version en valeurs état-action de l':eqref:`eq_bellman_optimality` s'obtient immédiatement en reportant $V^*(s') = \max_{a'} Q^*(s', a')$ dans l'expression entre crochets :

<!--en:ea432ab6-->
Les deux formulations se distinguent par ce qu'exige l'extraction de la politique optimale. À partir de $Q^*$, l'action optimale se lit directement par $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$, sans aucun modèle, tandis que son extraction à partir de $V^*$ via l':eqref:`eq_optimal_policy` requiert la connaissance de $P$ et de $r$. Cette distinction devient cruciale dès que le modèle de l'environnement est inconnu. Lorsque le modèle est connu, en revanche, l'anticipation à un pas de l':eqref:`eq_optimal_policy` peut également s'étendre sur plusieurs coups d'avance : c'est ainsi que les programmes de jeux de plateau explorent un arbre sur de nombreux coups, en s'appuyant soit sur les règles exactes du jeu comme modèle :cite:`Silver.Hubert.Schrittwieser.ea.2018`, soit sur un modèle appris :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020`.

<!--en:f667fe8f-->
### Diagrammes de mise à jour

<!--en:72553858-->
Ces quatre équations partagent une même architecture : la valeur à la racine est assemblée à partir des valeurs situées un pas plus bas. La :numref:`fig_rl_backups` les représente côte à côte. Le dernier diagramme résume ce que doit faire un apprenant dépourvu de modèle : ne pouvant calculer la moyenne sur les états suivants de l'environnement, il s'appuie sur l'unique transition effectivement observée.

<!--en:8a29f13b-->
![Diagrammes de mise à jour de Bellman. Les cercles vides représentent les états, les disques pleins les paires état-action, et chaque diagramme montre comment la valeur à la racine est construite à partir des valeurs situées un pas plus bas. De gauche à droite : (a) la fonction de valeur d'état prend la moyenne sur les actions de la politique puis sur les états suivants de l'environnement ; (b) la fonction de valeur état-action fige la première action puis prend la moyenne ensuite ; (c) l'opérateur d'optimalité remplace la moyenne sur les actions par un maximum, figuré par l'arc de cercle ; (d) une mise à jour échantillonnée ne peut prendre la moyenne de l'environnement et suit donc l'unique transition observée, en bleu, tout en conservant le maximum à l'état suivant.](../img/mdl-rl-backups.svg)

<!--en:f7a40e5e-->
## Itération sur les valeurs

<!--en:df8e6716-->
Nous chargeons le lac glissant de la :numref:`sec_mdp` sous la forme d'un objet `TabularMDP` avec $\gamma = 0.95$, accompagné d'un symbole de flèche par action pour l'affichage :

<!--en:23685785-->
### L'algorithme

<!--en:a4600db9-->
L'équation d'optimalité ne définit $V^*$ que de manière implicite. Pour la calculer, interprétons le membre de droite de l':eqref:`eq_bellman_optimality` comme une application : l'*opérateur d'optimalité de Bellman* $\mathcal{T}$ associe à toute table $V: \mathcal{S} \to \mathbb{R}$ la table des meilleurs crochets anticipés,

<!--en:29325f5a-->
L'équation d'optimalité s'écrit alors $V^* = \mathcal{T}V^*$ : la fonction de valeur optimale est un *point fixe* de l'opérateur de Bellman $\mathcal{T}$. La manière la plus naturelle de chercher un point fixe consiste à appliquer itérativement l'opérateur. Partons de $V_0 = 0$ et effectuons les balayages successifs

<!--en:86594dc2-->
c'est-à-dire $V_{k+1} = \mathcal{T}V_k$. C'est l'*itération sur les valeurs* :cite:`BellmanDPBook`. Chaque balayage évalue une mise à jour par paire état-action et ne retient que la meilleure en chaque état. En code, un balayage tient en une seule ligne, car `backup` évalue tous les crochets simultanément. La fonction renvoie toute la suite des itérés afin que nous puissions observer l'évolution des valeurs :

<!--en:829ba9f6-->
Ces itérés successifs sont bien davantage que de simples étapes intermédiaires sur le chemin vers $V^*$ : chacun répond à un problème précis à part entière. Supposons qu'il ne reste à l'agent que $k$ pas pour agir, et qu'aucune récompense ne soit plus versée au-delà. Lorsqu'il ne reste aucun pas, il ne peut plus rien recueillir, d'où $V_0 = 0$. Lorsqu'il ne reste qu'un seul pas, le mieux qu'il puisse espérer est la plus grande récompense immédiate espérée, $\mathcal{T}V_0$, et par récurrence $V_k = \mathcal{T}V_{k-1}$ représente le meilleur retour espéré sur un horizon de $k$ pas. C'est la programmation dynamique *à horizon fini*. Un problème qui s'arrête au bout de $H$ pas se résout à rebours depuis son échéance : si $V_t$ désigne le meilleur retour espéré à compter du pas $t$, alors $V_H = 0$ (ou la récompense terminale si une telle récompense est versée) et $V_t = \mathcal{T}V_{t+1}$. Une différence essentielle apparaît alors par rapport au régime stationnaire : la valeur dépend de l'instant aussi bien que de l'état, et il en va de même de l'action optimale, car un détour prudent optimal à long terme peut ne plus valoir la peine lorsqu'il ne reste que quelques pas à jouer. La :numref:`sec_optimal_control` résout ses problèmes de commande sous cette forme rétrograde.

<!--en:abc63e25-->
### Sur glace calme

<!--en:e5fe5e44-->
Le cas le plus simple est celui du lac sans glissade, où chaque commande exécute exactement le déplacement annoncé. La récompense du but étant versée lors du pas qui y entre, toute case située à un coup du but a pour valeur 1. Une case située à deux coups a pour valeur $\gamma$, puisque son meilleur coup atteint un pas plus tard une case de valeur 1. Plus généralement, toute case dont le plus court chemin contournant les trous compte $j$ coups a pour valeur exacte $V^*(s) = \gamma^{j-1}$. Partant de $V_0 = 0$, l'itération sur les valeurs découvre ces valeurs couronne par couronne : à l'issue du balayage $k$, toutes les cases situées à $k$ coups ou moins du but possèdent une valeur non nulle, d'ores et déjà définitive, tandis que les autres valent encore zéro. La :numref:`fig_rl_value_wavefront` illustre les six premiers balayages.

<!--en:33a1636c-->
![Itération sur les valeurs sur FrozenLake calme, dont les valeurs admettent une solution analytique. Le balayage $k$ atteint les cases situées à $k$ coups ou moins du but, le contour orange signalant les cases nouvellement atteintes, et une case située à $j$ coups du but vaut $\gamma^{j-1}$. La case départ se trouvant à six coups, son estimation demeure nulle pendant cinq balayages puis vaut $\gamma^5 = 0.774$ à partir du sixième.](../img/mdl-rl-value-wavefront.svg)

<!--en:ba1678be-->
La cellule ci-dessous exécute dix balayages sur le lac calme, compte le nombre de cases de valeur non nulle après chaque balayage et extrait la politique gloutonne `shortest` au moyen de l':eqref:`eq_optimal_policy` :

<!--en:93d99de8-->
Ce décompte progresse selon 1, 3, 5, 7, 10, 11 puis se stabilise à 11, soit le nombre total de cases gelées distinctes du but. Au bout de six balayages, toutes les valeurs sont figées, et la case départ affiche $\gamma^5 = 0.774$. Sur glace calme, l'itération sur les valeurs se comporte comme un algorithme de plus court chemin : les valeurs remontent depuis le but d'un coup par balayage. Sa politique gloutonne `shortest` emprunte un plus court chemin depuis chaque case ; sur les cases 0 et 9, deux directions offrent un chemin de même longueur minimale, et `argmax` retient la première dans l'ordre des indices, à savoir *bas*.

<!--en:899a5917-->
Les glissades changent radicalement la donne. Une glissade pouvant ramener l'agent vers une case déjà traversée ou le laisser sur place, comme nous l'avons vu à la case 14, les valeurs de toutes les cases rebouclent les unes sur les autres. Aucun nombre fini de balayages ne permet plus d'atteindre exactement la solution, ce qui soulève trois questions : l'itération converge-t-elle toujours, à quelle vitesse, et quand peut-on l'arrêter ?

<!--en:3888aabb-->
### Convergence par contraction

<!--en:d95e0fd2-->
Les réponses à ces trois questions découlent d'une unique propriété de $\mathcal{T}$ : cet opérateur rapproche systématiquement deux tables quelconques. Nous mesurons l'écart entre deux tables à l'aide de la norme uniforme $\|V\|_\infty = \max_{s} |V(s)|$, c'est-à-dire le plus grand désaccord observé sur l'ensemble des états.

<!--en:f6386d48-->
**Proposition (l'opérateur de Bellman est une $\gamma$-contraction).** *Pour tout couple de tables $V, V': \mathcal{S} \to \mathbb{R}$,*

<!--en:f9d4939d-->
**Démonstration.** Fixons $s$ et notons $f(a)$ et $g(a)$ les expressions entre crochets intervenant respectivement dans $(\mathcal{T}V)(s)$ et dans $(\mathcal{T}V')(s)$. Pour toute action $a$, on a $|f(a) - g(a)| = \gamma\, |\sum_{s'} P(s' \mid s, a)(V(s') - V'(s'))| \leq \gamma \|V - V'\|_\infty$, car les probabilités sont positives ou nulles et de somme égale à un. Or l'écart entre deux maximums est majoré par le plus grand écart entre leurs arguments, $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$, d'où $|(\mathcal{T}V)(s) - (\mathcal{T}V')(s)| \leq \gamma \|V - V'\|_\infty$ pour tout état $s$. $\blacksquare$

<!--en:ed92fe7f-->
Ainsi, un seul balayage réduit le plus grand écart entre deux tables quelconques d'au moins le facteur $\gamma$. Appliquée à l'itéré $V_k$ et à $V^*$, que $\mathcal{T}$ laisse invariant, cette inégalité garantit que chaque balayage réduit l'erreur de l'itération sur les valeurs d'au moins un facteur $\gamma$. La :numref:`fig_rl_contraction` visualise ce phénomène sur un MDP à deux états, où chaque table correspond à un point du plan.

<!--en:c2e0ea41-->
![L'itération sur les valeurs converge parce que l'opérateur de Bellman $\mathcal T$ est contractant en norme uniforme. Ce MDP comporte deux états ; dans chacun, l'agent peut rester sur place ou changer d'état, rester en $s_1$ rapporte 1, tout autre choix rapporte 0, et $\gamma = 0.8$, d'où $V^* = (5, 4)$. Les carrés représentent les boules en norme uniforme de rayon $\gamma^k r_0$ centrées en $V^*$, où $r_0 = \|V_0 - V^*\|_\infty = 7$ pour le point de départ $V_0 = (-2, 3)$, et le balayage $k$ atterrit à l'intérieur du $k$-ième carré.](../img/mdl-rl-contraction.svg)

<!--en:b0df4595-->
Quatre conséquences en découlent immédiatement. Premièrement, le point fixe est unique : si $V$ et $V'$ sont tous deux des points fixes, alors $\|V - V'\|_\infty = \|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma \|V - V'\|_\infty$, ce qui pour $\gamma < 1$ impose $V = V'$. Par conséquent, $V^*$ est l'unique solution de l'équation d'optimalité.

<!--en:2f50204d-->
Deuxièmement, l'itération sur les valeurs converge à vitesse géométrique depuis n'importe quelle initialisation. En notant $e_k = \|V_k - V^*\|_\infty$ l'erreur commise après $k$ balayages, on a

<!--en:e906e8b6-->
de sorte que l'erreur passe sous le seuil $10^{-6}$ en au plus $\log(e_0/10^{-6})/\log(1/\gamma)$ balayages. Lorsque $\gamma$ est proche de un, le dénominateur équivaut à $1-\gamma$, et le nombre de balayages requis croît proportionnellement à l'horizon effectif $1/(1-\gamma)$ introduit dans la :numref:`sec_mdp`.

<!--en:e78824b7-->
Troisièmement, les itérés certifient eux-mêmes leur propre exactitude. Bien que l'erreur exacte $e_k$ ne soit pas directement observable puisque $V^*$ est précisément l'inconnue recherchée, l'écart entre deux itérés consécutifs est quant à lui observable et majore rigoureusement l'erreur restante (l'exercice :exref:`ex_value-iter-certificate` établit cette borne) :

<!--en:a77270fc-->
Le membre de droite ne dépendant que des deux derniers itérés calculés, l'itération sur les valeurs peut s'arrêter en toute sécurité dès que cette borne passe sous la tolérance visée.

<!--en:a8709a0c-->
Quatrièmement, cette analyse justifie l'extraction gloutonne de la politique. En remplaçant le maximum dans $\mathcal{T}$ par la moyenne sous une politique fixée $\pi$, on définit l'opérateur $\mathcal{T}^\pi$, qui associe à toute table $V$ le membre de droite de l'équation d'espérance de l':eqref:`eq_dynamic_programming_val` en remplaçant $V^\pi$ par $V$. La démonstration ci-dessus, en substituant une moyenne au maximum, montre que $\mathcal{T}^\pi$ est lui aussi une $\gamma$-contraction, dont $V^\pi$ est par conséquent l'unique point fixe :cite:`Puterman.1994,Bertsekas.2025`. Soit maintenant $\pi$ une politique gloutonne par rapport à $V^*$, au sens de l':eqref:`eq_optimal_policy`. On a alors $\mathcal{T}^\pi V^* = \mathcal{T}V^* = V^*$, si bien que $V^*$ coïncide avec l'unique point fixe de $\mathcal{T}^\pi$, qui n'est autre que $V^\pi$. Toute politique gloutonne extraite de $V^*$ est donc optimale, quelle que soit la règle utilisée pour départager d'éventuelles actions ex æquo, ce qui garantit la validité d'une extraction par `argmax`.

<!--en:4185711a-->
Ces quatre propriétés reposent toutes sur l'hypothèse $\gamma < 1$. Pour $\gamma = 1$, la démonstration établit seulement que $\mathcal{T}$ est non expansif, et tant l'unicité du point fixe que la convergence peuvent être mises en défaut (exercice :exref:`ex_value-iter-undiscounted-lake`). La politique commandant toujours *haut* de la :numref:`sec_mdp`, dont l'épisode ne se termine jamais, en fournit une illustration immédiate : avec une récompense de $0.05$ par pas, ses valeurs non actualisées augmenteraient de $0.05$ à chaque balayage sans jamais converger. Les problèmes dans lesquels toute politique termine ses épisodes avec probabilité un, appelés problèmes de plus court chemin stochastique, conservent quant à eux une unique solution en $\gamma = 1$ dès lors que la valeur des états terminaux est fixée à zéro :cite:`Bertsekas.2025`.

<!--en:d729abbf-->
### Sur glace glissante

<!--en:71d82027-->
Exécutons à présent l'itération sur les valeurs sur le lac glissant. Au bout de 1000 balayages, la borne garantie $\gamma^{1000} e_0$ est inférieure à $10^{-22}$ ; nous pouvons donc assimiler le dernier itéré à $V^*$ et en extraire la politique optimale gloutonne $\pi^*$ selon l':eqref:`eq_optimal_policy`. La cellule ci-dessous vérifie numériquement l'équation de la case 14, affiche les valeurs état-action $Q^*(9, \cdot)$ répondant au dilemme de la case 9, puis trace côte à côte les valeurs et commandes gloutonnes obtenues sur les deux lacs :

<!--en:054e5584-->
L'équation de la case 14 est vérifiée avec $V^*(13) = 0.509$ : $\tfrac13 + 0.95\,(0.509 + 0.724)/3 = 0.724$, soit exactement le même nombre dans les deux membres. Le dilemme posé à la case 9 reçoit enfin sa réponse : commander *bas* vaut $0.375$, contre $0.289$ pour *droite*, la meilleure des commandes exposant au trou ; la sécurité procurée par *bas* compense largement les glissades latérales. Comparées à la glace calme, les glissades abaissent toutes les valeurs : la case départ chute de $0.774$ à $0.180$, et même la case 14, pourtant contiguë au but, ne vaut plus que $0.724$ au lieu de $1$. Les commandes optimales changent tout autant : dans quatre cases, la stratégie optimale sur glace glissante tourne le dos au but, et dans plusieurs autres elle pointe délibérément contre un mur ; la :numref:`subsec_vi_slippery_ice` en détaillera chaque raison.

<!--en:4ca16f33-->
À quelle vitesse les balayages ont-ils convergé ? La cellule suivante compare l'erreur réelle $e_k$ au cours des 170 premiers balayages à la garantie théorique $\gamma^k e_0$, en matérialisant la tolérance $10^{-6}$ par une droite horizontale en tirets et en vérifiant que la borne n'est jamais franchie :

<!--en:12791b6b-->
En échelle logarithmique, une décroissance géométrique se traduit par une droite. La borne théorique décroît du facteur $\gamma = 0.95$ à chaque balayage ; partant de $e_0 = V^*(14) = 0.724$, elle atteint $10^{-6}$ au balayage 264. L'erreur réellement mesurée décroît plus vite, d'un facteur proche de $0.92$ par balayage, et franchit la ligne en tirets dès le balayage 158. Comme la garantie théorique vaut uniformément pour tout MDP doté de ce facteur d'actualisation, ni le nombre de cases ni leur éloignement du but n'y figurent (l'exercice :exref:`ex_value-iter-contraction-rate` explique ce taux empirique plus favorable).

<!--en:e030a58e-->
### Critères d'arrêt

<!--en:edde3ee9-->
En pratique, une implémentation ne peut pas surveiller l'erreur réelle puisqu'elle ignore $V^*$. Elle doit s'arrêter sur la foi d'une quantité observable. La cellule ci-dessous confronte deux règles observables à la vérité terrain : s'arrêter dès que la variation entre deux balayages $\|V_k - V_{k-1}\|_\infty$ passe sous $10^{-6}$, ou attendre que le certificat de l':eqref:`eq_vi_certificate` franchisse ce seuil :

<!--en:9d227453-->
La règle fondée sur la variation brute s'arrête au balayage 128. Or, à ce stade, l'erreur véritable vaut encore $1.1 \times 10^{-5}$, soit plus de onze fois la tolérance demandée, sans qu'aucun indice directement visible par cette règle ne le signale. Le certificat s'arrête quant à lui au balayage 164, six balayages seulement après le franchissement effectif du seuil $10^{-6}$ au balayage 158 : il demeure prudent, mais à peine.

<!--en:e0aeac20-->
## Évaluation de politique et itération sur les politiques

<!--en:d91f88e6-->
L'itération sur les valeurs améliore implicitement la politique à chaque balayage. Une seconde grande famille d'algorithmes sépare explicitement ces deux tâches : mesurer la qualité d'une politique donnée, puis l'améliorer. Savoir mesurer une politique est également précieux en soi, car cela permet d'évaluer n'importe quelle règle de décision, y compris des politiques que nous n'avons pas obtenues par optimisation.

<!--en:fd6fea82-->
### Évaluation de politique

<!--en:7e44746e-->
Remplaçons le maximum du balayage par la moyenne pondérée selon la politique considérée, autrement dit appliquons $\mathcal{T}^\pi$ au lieu de $\mathcal{T}$ :

<!--en:43139aca-->
C'est l'*évaluation de politique*. Elle converge vers $V^\pi$ depuis n'importe quel point de départ puisque $\mathcal{T}^\pi$ est une $\gamma$-contraction. Le code reprend exactement le balayage de l'itération sur les valeurs en remplaçant le maximum par la moyenne sous `pi[s, a]` ; appliquons-le à la politique uniformément aléatoire :

<!--en:93bafc7f-->
La politique uniformément aléatoire obtient une valeur initiale de $0.0078$, soit environ quatre pour cent seulement de l'optimum $0.180$ : un marcheur qui tire ses commandes au hasard atteint rarement le but, et lorsqu'il y parvient c'est tardivement.

<!--en:5f82ae4d-->
En l'absence de l'opérateur maximum, les équations redeviennent linéaires, et une table de taille modérée autorise une résolution algébrique directe. Notons $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ le noyau de transition induit par $\pi$, soit la probabilité de passer de $s$ à $s'$ en un pas lorsque l'action est tirée selon $\pi$, et $r_\pi(s) = \sum_a \pi(a \mid s) r(s, a)$ sa récompense immédiate espérée. L':eqref:`eq_dynamic_programming_val` s'écrit alors matriciellement $V^\pi = r_\pi + \gamma P_\pi V^\pi$, dont la solution est

<!--en:df83b985-->
La matrice $I - \gamma P_\pi$ est inversible pour tout $\gamma < 1$, car $\gamma P_\pi$ contracte strictement tout vecteur en norme uniforme ; l'exercice :exref:`ex_value-iter-linear-system` interprète les coefficients de son inverse comme des nombres actualisés de visites. Sur une petite table, la résolution d'un unique système linéaire fournit donc $V^\pi$ de manière exacte. Les balayages itératifs accomplissent le même calcul une contraction à la fois, sous une forme qui s'étend aux espaces d'états trop vastes pour permettre une inversion directe. Ajoutons cette résolution directe à `TabularMDP` :

<!--en:f181f6ec-->
Les deux méthodes renvoient $0.0078$. L'appel à `einsum` construit $P_\pi$ en prenant la moyenne des lignes du noyau sur les actions selon les probabilités de la politique. Sur ces tableaux, la résolution linéaire directe exige $\gamma < 1$ : `from_gym` représentant chaque état terminal par une boucle sur soi, la matrice $I - P_\pi$ possède en $\gamma = 1$ une ligne identiquement nulle par état terminal et devient singulière. Le calcul de quantités non actualisées en $\gamma = 1$, telles que la probabilité d'atteindre le but en un nombre borné de pas, passe donc par les balayages.

<!--en:5f4d239c-->
### Itération sur les politiques et itération généralisée sur les politiques

<!--en:fa649ff4-->
La combinaison de l'évaluation exacte et du pas glouton conduit à un second algorithme fondamental, dû à :citet:`Howard.1960` : évaluer exactement la politique courante, agir de manière gloutonne par rapport à ses valeurs, puis recommencer. L'étape gloutonne s'appuie sur l'inégalité $\max_a Q^\pi(s, a) \geq V^\pi(s)$ établie au début de la section, appliquée simultanément en chaque état.

<!--en:3de83b04-->
**Proposition (amélioration de politique).** *Soit $\pi$ une politique quelconque et soit $\pi'$ une politique gloutonne par rapport à $V^\pi$, c'est-à-dire $\pi'(s) = \mathrm{argmax}_a \big[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^\pi(s') \big]$. Alors $V^{\pi'}(s) \geq V^\pi(s)$ en tout état, et si l'égalité a lieu partout, alors ces deux politiques sont optimales.*

<!--en:9f69dd47-->
**Démonstration.** Par définition du choix glouton, effectuer un pas selon $\pi'$ suivi des valeurs de $\pi$ fait au moins aussi bien qu'un pas selon $\pi$ : $\mathcal{T}^{\pi'} V^\pi = \mathcal{T} V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$. Or l'opérateur $\mathcal{T}^{\pi'}$ est monotone, puisque ses coefficients sont des probabilités : $V \leq U$ composante par composante entraîne $\mathcal{T}^{\pi'} V \leq \mathcal{T}^{\pi'} U$. En l'appliquant de manière répétée, on obtient la suite croissante $V^\pi \leq \mathcal{T}^{\pi'} V^\pi \leq (\mathcal{T}^{\pi'})^2 V^\pi \leq \cdots$, qui converge vers l'unique point fixe de $\mathcal{T}^{\pi'}$, à savoir $V^{\pi'}$. Si $V^{\pi'} = V^\pi$, la première relation devient $\mathcal{T}V^\pi = V^\pi$, de sorte que $V^\pi$ vérifie l'équation d'optimalité de Bellman ; son unique solution étant $V^*$, la politique $\pi$ est optimale. $\blacksquare$

<!--en:a225ecce-->
Chaque tour d'*itération sur les politiques* ou bien accroît strictement la valeur d'au moins un état, ou bien laisse toutes les valeurs inchangées, auquel cas la politique courante est d'ores et déjà optimale. Comme le vecteur des valeurs ne décroît jamais, aucune politique ne peut réapparaître avant que l'optimum ne soit atteint ; un MDP fini ne possédant qu'un nombre fini de politiques déterministes, l'itération sur les politiques se termine nécessairement en un nombre fini de tours :cite:`Puterman.1994`. Le bon critère d'arrêt est directement donné par le cas d'égalité de la proposition : vérifier que le pas glouton n'apporte plus aucun gain en aucun état. Tester à la place si la politique gloutonne a cessé de changer expose à boucler indéfiniment en présence d'ex æquo, comme il en existe sur le lac glissant : à la case 6, *gauche* et *droite* ont exactement la même valeur état-action, et la moindre erreur d'arrondi numérique peut faire basculer `argmax` de l'une à l'autre d'un tour au suivant. La boucle ci-dessous part de la politique uniforme, évalue chaque politique avec `policy_value` et s'arrête dès qu'aucune action ne surpasse la valeur courante au-delà d'une tolérance d'erreur d'arrondi :

<!--en:8f359bfc-->
L'assertion confirme que l'itération sur les politiques et l'itération sur les valeurs s'accordent sur $V^*$ jusqu'à la douzième décimale. La cellule suivante compare le volume de calcul effectué par chacune. En comptant pour une mise à jour élémentaire chaque évaluation d'un crochet sur une paire état-action, un balayage complet d'itération sur les valeurs coûte $|\mathcal{S}||\mathcal{A}| = 64$ mises à jour :

<!--en:67311b3f-->
L'itération sur les politiques n'a eu besoin que de deux résolutions linéaires exactes : la politique gloutonne extraite des valeurs de la politique uniforme coïncide déjà avec $\pi^*$, et le second tour sert uniquement à certifier qu'aucun gain supplémentaire n'est possible. De son côté, l'itération sur les valeurs a consommé 10 496 mises à jour pour certifier ses valeurs à la tolérance voulue, mais sa politique gloutonne coïncidait déjà avec $\pi^*$ dès le balayage 14, soit au bout de 896 mises à jour seulement. Une politique ne dépendant que de l'ordre relatif des valeurs état-action, elle se fige souvent bien avant que les estimations numériques des valeurs n'aient fini de converger. Ici, chaque tour d'itération sur les politiques résout un système linéaire à 16 inconnues, ce qui est immédiat ; lorsque le nombre d'états devient grand, le coût cubique d'une résolution linéaire directe rend toutefois l'avantage aux balayages approchés (l'exercice :exref:`ex_value-iter-backup-budgets` compare ces coûts).

<!--en:ea16b9c7-->
Évaluation et amélioration n'ont nullement besoin d'alterner par phases menées chacune jusqu'à son terme exact. On appelle *itération généralisée sur les politiques* tout schéma entremêlant des pas qui rapprochent les valeurs de $V^\pi$ et des pas qui rapprochent la politique de la politique gloutonne associée :cite:`Sutton.Barto.2018`. L'itération sur les politiques mène chaque évaluation à son terme avant d'améliorer ; l'itération sur les valeurs améliore dès l'issue d'un unique balayage d'évaluation. Les méthodes d'apprentissage par l'expérience effectuent quant à elles des pas plus courts et plus bruités relevant de ces deux mêmes mécanismes, calculés à partir de transitions échantillonnées plutôt que du modèle. La :numref:`fig_rl_gpi` schématise ces quatre régimes.

<!--en:e2226811-->
![Itération généralisée sur les politiques. La courbe $V = V^\pi$ regroupe les fonctions de valeur exactes pour leur politique, la courbe $\pi = \mathrm{greedy}(V)$ les politiques gloutonnes pour leur estimation de valeur, et les deux conditions ne sont satisfaites simultanément qu'en $(V^*, \pi^*)$. Depuis une même initialisation, l'itération sur les politiques projette exactement jusqu'à la première courbe avant chaque amélioration, l'itération sur les valeurs n'effectue qu'un balayage dans sa direction, les mises à jour échantillonnées progressent par petits pas bruités, et les méthodes mettant conjointement à jour une politique et son critique déplacent légèrement les deux coordonnées à la fois. Les axes symbolisent les espaces des fonctions de valeur et des politiques ; le schéma est purement qualitatif.](../img/mdl-rl-gpi.svg)

<!--en:a819bbae-->
## La politique optimale sur glace glissante

<!--en:770c4729-->
Les fonctions de valeur attestent que $\pi^*$ est la meilleure politique. Dans quelle mesure surpasse-t-elle l'alternative la plus intuitive, le plus court chemin de la glace calme, et pourquoi pointe-t-elle à l'opposé du but dans quatre cases ? Nous répondons exactement à ces deux questions à partir du modèle, puis vérifions nos calculs par simulation.

<!--en:2662cbd9-->
### Évaluation de Monte-Carlo

<!--en:ea5e5cd0-->
Une vérification indépendante du modèle consiste à exécuter la politique dans le simulateur et à prendre la moyenne empirique des retours obtenus. À cette fin, nous représentons toute politique comme une fonction `policy(obs, rng)` associant une action à une observation, en puisant dans le générateur pseudo-aléatoire `rng` lorsque la politique est stochastique. La fonction `evaluate` renvoie le retour actualisé moyen sur un nombre donné d'épisodes :

<!--en:0f52be98-->
La variable `discount` entretient le facteur $\gamma^t$ du pas courant, et un épisode prend fin dès que `terminated` ou `truncated` passe à vrai. Avec la valeur par défaut $\gamma = 1$ et l'unique récompense unitaire versée par le lac à l'entrée dans le but, ce retour moyen mesure directement la proportion d'épisodes atteignant le but dans la limite des 100 pas du simulateur.

<!--en:501fa7cd-->
### Taux de réussite

<!--en:c182f26c-->
Cette même probabilité peut se calculer exactement à partir du modèle. Pour $\gamma = 1$, effectuer $k$ balayages d'évaluation de politique en partant de $V_0 = 0$ cumule les récompenses espérées au cours des $k$ premiers pas. L'unique récompense étant celle de l'entrée dans le but, la valeur du $k$-ième itéré en $s_0$ est exactement la probabilité d'atteindre le but en $k$ pas au plus, et poser $k = 100$ reproduit fidèlement la limite d'horloge du simulateur. Nous construisons ce modèle non actualisé $\gamma = 1$ sous le nom `lake1` et calculons la probabilité exacte pour $\pi^*$, pour `shortest` et pour la politique uniforme, en juxtaposant à chacune une estimation de Monte-Carlo sur 2000 épisodes :

<!--en:ccede963-->
La politique optimale atteint le but en 100 pas au plus avec probabilité $0.730$, contre $0.045$ pour la politique du plus court chemin, soit environ seize fois moins souvent, et $0.014$ pour le marcheur aléatoire. Chaque estimation de Monte-Carlo ne s'écarte de sa valeur théorique exacte que dans les limites attendues du bruit d'échantillonnage : sur 2000 épisodes, l'erreur type est d'environ un point de pourcentage autour de $0.73$ et d'un quart de point autour de $0.014$. La limite des 100 pas pénalise légèrement $\pi^*$, car sa prudence allonge la durée des épisodes et interrompt certaines trajectoires qui auraient fini par atteindre le but au-delà de 100 pas.

<!--en:95e449f1-->
### Des commandes qui tournent le dos au but

<!--en:4a7bea43-->
Pourquoi le plus court chemin échoue-t-il aussi lourdement ? Examinons chacune des onze cases gelées où l'agent prend une décision sous deux angles : dans quelle direction pointe la commande choisie par $\pi^*$, et quelle est la probabilité que la commande de chaque politique précipite l'agent dans un trou dès le pas suivant. L'orientation par rapport au but se lit sur les valeurs sur glace calme : une commande rapproche du but si son successeur déterministe sur glace calme possède une valeur `V_calm` strictement supérieure, pointe contre un mur si ce successeur est la case elle-même, et s'éloigne du but sinon ; un mouvement dirigé droit vers un trou ou vers le but est compté dans la dernière catégorie sur les cases concernées, tous deux ayant une valeur nulle sur glace calme. Le tableau `risk[s, a]` contient la probabilité de chute immédiate en un pas $\sum_{s' \textrm{ a hole}} P(s' \mid s, a)$ :

<!--en:af0e6889-->
La politique optimale ne vise directement vers le but que dans deux cases sur onze : 9 et 13. Dans cinq cases, à savoir 0, 1, 3, 4 et 14, elle commande délibérément *contre un mur*. Une telle commande transforme le déplacement principal voulu en maintien sur place, ne laissant plus que les deux glissades perpendiculaires comme mouvements possibles. Sur la case 4, par exemple, commander *gauche* fait glisser l'agent vers le haut ou vers le bas le long de la paroi gauche, sans jamais l'envoyer à droite dans le trou de la case 5. Sur la case 14, *bas* et *droite* atteignent toutes deux le but une fois sur trois et laissent l'agent sur la case 14 une fois sur trois ; la troisième issue mène toutefois à la case 13 pour *bas* contre la case 10 pour *droite*, or la case 10 vaut sensiblement moins (0,40 contre 0,51 sur la grille affichée plus haut).

<!--en:bfcc6397-->
Dans quatre cases, à savoir 2, 6, 8 et 10, la politique optimale tourne carrément le dos au but. Sur les cases 8 et 10, les commandes dirigées vers le but risquent une chute immédiate dans un trou, le trou 12 sous la case 8 et le trou 11 à droite de la case 10 ; commander *haut* en 8 et *gauche* en 10 écarte totalement ce danger, tout en permettant encore à *gauche* en 10 de glisser avantageusement vers le bas sur la case 14 une fois sur trois. Sur la case 6, prise entre deux trous latéraux, aucune commande n'est sans danger : *gauche* et *droite* présentent un risque d'un tiers, contre deux tiers pour *haut* et *bas*. La politique optimale $\pi^*$ retient l'une des deux commandes les moins risquées, qui sont exactement ex æquo (`argmax` sélectionne *gauche*, alors que *droite* pointerait vers le but) : elle préfère viser directement le trou 5, où elle tombe une fois sur trois, parce que ses deux glissades perpendiculaires atterrissent sur des cases sûres, tandis que les deux glissades de *haut* ou de *bas* tombent toutes deux dans des trous. Enfin, sur la case 2, aucune commande ne menace directement d'un trou, et *gauche* l'emporte parce qu'elle évite toute glissade vers le coin supérieur droit de la case 3, la case la moins favorable de la première ligne, d'où tout itinéraire doit obligatoirement repasser par la case 2.

<!--en:3f49937f-->
Sur l'ensemble des onze cases, le risque immédiat pris par la commande optimale est systématiquement le plus bas disponible, et il est nul partout sauf à la case 6. À l'inverse, la politique du plus court chemin encourt un risque d'un tiers sur les cases 1, 3, 4, 8 et 10, et de deux tiers sur la case 6. Ces risques à un pas ne disent pas encore où s'achèvent réellement les épisodes, car cela dépend aussi du nombre de passages par chaque case. Pour toute politique déterministe $\pi$, notons $P_\pi$ le noyau sous $\pi$ après mise à zéro des lignes associées aux états terminaux, afin d'y arrêter le processus. Les deux politiques comparées ici terminant tout épisode avec probabilité un, la matrice $I - P_\pi$ est inversible, et les nombres espérés de visites des différents états depuis $s_0 = 0$ forment la ligne d'indice $s_0$ de $(I - P_\pi)^{-1}$, que la fonction `falls` calcule par résolution du système transposé. En multipliant le nombre moyen de visites de chaque case par le risque immédiat de la commande qu'y choisit la politique, on obtient la probabilité exacte que l'épisode prenne fin par une chute déclenchée depuis cette case :

<!--en:daf624df-->
En l'absence de limite de temps, la politique optimale tombe dans un trou avec probabilité $0.22$, intégralement depuis le passage obligé de la case 6, et atteint le but dans les $78$ % d'épisodes restants ; la limite de 100 pas ramène ce second chiffre aux $0.730$ mesurés plus haut. La politique du plus court chemin chute quant à elle dans $96$ % de ses épisodes ! Environ un tiers de ses chutes surviennent depuis la case 4, située sur son itinéraire nominal, et un autre tiers depuis la case 1, qui ne figure même pas sur cet itinéraire : dès le premier coup, commander *bas* à la case 0 fait glisser l'agent à droite sur la case 1 une fois sur trois, où `shortest` commande *droite* et glisse vers le bas dans le trou de la case 5 une fois sur trois. Le tiers restant des chutes se répartit entre les cases 8, 6, 3 et 10. Ainsi, le plus court chemin échoue moins le long de sa trajectoire prévue que dans les cases latérales où les glissades le déportent, tandis que la politique optimale élimine tout risque de chute dans chaque case où une commande le permet.

<!--en:4075de2a-->
## Façonnage de la récompense et politique optimale

<!--en:40c0ad6b-->
La :numref:`sec_mdp` avait envisagé de guider un apprenant sur le lac à récompense éparse en lui versant un bonus de $0.3$ à chaque pas qui le rapproche du but au sens de la distance de Manhattan $\ell(s)$, avant de montrer par un calcul élémentaire sur glace calme qu'un tel bonus rémunère les trajectoires qui tournent en rond. Munis de l'itération sur les valeurs et de l'évaluation de politique exacte, nous pouvons désormais calculer précisément l'effet de ce bonus sur la politique optimale du lac glissant, puis démontrer que la forme fondée sur un potentiel proposée alors laisse bel et bien la politique optimale inchangée.

<!--en:a93e1c84-->
### Un bonus d'approche

<!--en:06be0f27-->
Moyenné sur l'état suivant, ce bonus ajoute à la récompense espérée $0.3$ fois la probabilité de se rapprocher du but :

<!--en:114450e4-->
La cellule ci-dessous construit cette récompense modifiée pour des bonus d'amplitude $0.3$, $0.1$ et $0$, détermine par itération sur les valeurs la politique optimale de chacun des MDP façonnés correspondants, puis évalue cette politique sous la vraie récompense initiale à l'aide de `policy_value`. La ligne associée au bonus $0$ correspond au problème original non modifié :

<!--en:f8689aee-->
Avec un bonus de $0.3$, la politique optimale du MDP façonné commande *gauche* sur la case 14, ce qui mène aux cases 13, 10 ou 14 et jamais au but ! Évaluée selon la récompense façonnée, sa valeur initiale grimpe à $2.15$, très au-dessus du $0.180$ de la vraie politique optimale ; évaluée selon la récompense originale, sa valeur tombe exactement à zéro, puisqu'elle n'entre plus jamais dans le but. L'examen des valeurs façonnées en livre la raison : sous la récompense façonnée, la case 13 vaut davantage que la case 14, $1.71$ contre $1.52$, car un déplacement de 13 vers 14 encaisse le bonus, et depuis 14 l'agent peut toujours revenir en 13 afin de l'encaisser de nouveau. Nous retrouvons exactement la boucle décrite dans la :numref:`sec_mdp`, désormais chiffrée sur glace glissante : faire la navette entre les cases 13 et 14 rapporte le bonus à chaque aller-retour, ce qui surpasse la somme de la récompense finale et du bonus que l'entrée dans le but ne verse qu'une seule fois. En réduisant le bonus à $0.1$, la boucle devient moins lucrative que le but et la politique optimale façonnée atteint de nouveau le but, mais sa vraie valeur n'est plus que de $0.115$ au lieu de $0.180$ : il s'agit donc encore d'une politique différente et sous-optimale. Un bonus en apparence raisonnable bouleverse ainsi du tout au tout la politique optimale, et même un bonus trois fois plus modeste suffit à la dégrader.

<!--en:dc46e414-->
### Façonnage fondé sur un potentiel

<!--en:ef661e97-->
Le bonus alternatif proposé dans la :numref:`sec_mdp` prend la forme d'une différence de potentiels,

<!--en:51bb53d5-->
pour une fonction bornée $\Phi$ définie sur l'espace des états. Le long de tout cycle fermé, ses termes s'annulent à l'actualisation près, et la proposition suivante démontre qu'un tel façonnage décale d'une même quantité la valeur de toutes les politiques.

<!--en:9c803deb-->
**Proposition (façonnage fondé sur un potentiel).** *Soit $0 \leq \gamma < 1$, supposons les états terminaux absorbants comme dans `TabularMDP`, et notons $\tilde V^\pi$ et $\tilde Q^\pi$ les fonctions de valeur sous la récompense façonnée. Alors, pour toute politique $\pi$, tout état $s$ et toute action $a$,*

<!--en:ae21837e-->
*En particulier, $\tilde V^* = V^* - \Phi$ et $\tilde Q^*(s, a) = Q^*(s, a) - \Phi(s)$, de sorte que le MDP façonné et le MDP initial admettent exactement les mêmes politiques optimales* :cite:`Ng.Harada.Russell.1999`.

<!--en:7e381f09-->
**Démonstration.** Le long de toute trajectoire, la somme actualisée des termes de façonnage sur les $T$ premiers pas est télescopique :

<!--en:8144ab1b-->
Lorsque $T \to \infty$, le premier terme tend vers zéro puisque $\Phi$ est bornée et que $\gamma < 1$. Le retour façonné de toute trajectoire infinie est donc égal à son retour original diminué de $\Phi(s_0)$. En prenant l'espérance sous $\pi$ à partir de l'état initial $s$, on obtient la première identité, et en conditionnant en outre sur la première paire $(s, a)$ on obtient la seconde. En chaque état, le décalage $\Phi(s)$ est identique pour toutes les politiques et pour toutes les actions : l'ordre relatif des politiques ainsi que l'ensemble des actions maximisant $Q^*(s, \cdot)$ demeurent par conséquent strictement inchangés. $\blacksquare$

<!--en:7ac37a39-->
Ainsi, l'ajout d'un potentiel modifie chacune des valeurs numériques, mais affecte toutes les politiques d'un décalage rigoureusement identique, préservant dès lors la comparaison entre politiques sur laquelle repose toute optimisation. La question c de l'exercice :exref:`ex_mdp-reward-design-its-failure` vérifie numériquement la relation $\tilde V^* = V^* - \Phi$ sur le lac. :citet:`Ng.Harada.Russell.1999` ont également démontré une réciproque : si un terme additif $F(s, a, s')$ ne s'écrit pas comme une différence de potentiels actualisée, alors il existe un noyau de transition et une récompense sur ces mêmes ensembles d'états et d'actions pour lesquels aucune politique optimale du MDP façonné n'est optimale pour le MDP original. Le bonus d'approche naïf constitue un tel terme, et le lac glissant en fournit précisément un contre-exemple.

<!--en:1bda9a3a-->
Si un potentiel ne modifie jamais la politique optimale, quel intérêt y a-t-il à en introduire un ? Pour de la planification exacte, il n'y en a effectivement aucun, puisque l'itération sur les valeurs découvre la même politique avec ou sans lui. Son intérêt apparaît pour un apprenant qui n'observe que des transitions échantillonnées : un potentiel croissant à l'approche du but, tel que $\Phi = -0.3\,\ell$, étale le signal de récompense du but tout au long du parcours, offrant à l'apprenant un retour informatif dès chaque déplacement plutôt qu'uniquement au tout dernier pas.

<!--en:9d3d887d-->
La démonstration ci-dessus s'est appuyée sur une propriété structurelle de `TabularMDP` : ses états terminaux étant modélisés comme absorbants, toute trajectoire se prolonge formellement à l'infini et le terme résiduel $\gamma^T \Phi(s_T)$ s'évanouit à la limite. Or un simulateur épisodique interrompt l'exécution dès la première entrée dans un état terminal. Si cet arrêt survient au bout de $T$ pas, le retour façonné de l'épisode vaut le retour original augmenté de $\gamma^T \Phi(s_T) - \Phi(s_0)$. Le terme résiduel $\gamma^T \Phi(s_T)$ dépend alors à la fois de l'état terminal atteint et de l'instant d'arrêt, ce qui peut altérer la politique optimale à moins d'imposer que $\Phi$ s'annule en tout état terminal. Nous retrouvons là algébriquement la condition aux limites formulée verbalement dans la :numref:`sec_mdp`. Le potentiel $\Phi = -0.3\,\ell$ vaut bien zéro au but, mais prend des valeurs strictement négatives sur les quatre trous : dans un simulateur, sans mise à zéro sur les trous, il infligerait à l'agent une pénalité supplémentaire en cas de chute, d'autant plus lourde que la chute survient tôt, modifiant par là même la définition de la tâche initiale.

<!--en:9ca2e4b1-->
Tous les algorithmes développés dans cette section lisaient directement la table $P$ : chaque mise à jour calculait une moyenne sur les états suivants pondérée par leurs probabilités exactes. Nous savons désormais calculer la valeur de chaque état et de chaque commande d'un MDP fini connu, extraire une politique optimale assortie d'un certificat d'arrêt et prédire exactement l'impact d'une modification de la récompense. En pratique, un agent en apprentissage reçoit rarement cette table : il n'observe qu'une transition à la fois, celle produite par sa propre action. La :numref:`sec_qlearning` examine comment apprendre les valeurs optimales et une politique optimale à partir de ces seuls échantillons.

<!--en:30ac03ff-->
## Résumé

<!--en:a4f5ad35-->
La programmation dynamique détermine la politique optimale d'un MDP connu à partir des valeurs de ses états. La fonction de valeur $V^\pi(s)$ représente le retour actualisé espéré depuis $s$ sous $\pi$, et les équations de Bellman relient la valeur de chaque état à celles de ses successeurs immédiats : par une moyenne sur les actions pour une politique fixée, et par un maximum pour la politique optimale. Lorsque $\gamma < 1$, l'opérateur de Bellman $\mathcal{T}$ est une $\gamma$-contraction en norme uniforme : l'itération sur les valeurs converge géométriquement vers l'unique point fixe $V^*$ depuis toute initialisation et l'écart entre deux balayages consécutifs certifie l'erreur restante, tandis que l'itération sur les politiques alterne évaluation exacte par résolution d'un système linéaire et amélioration gloutonne. Sur le lac glissant, la politique optimale atteint le but environ seize fois plus souvent que le plus court chemin, car elle sélectionne dans chaque case la commande minimisant le risque immédiat de chute dans un trou, quitte à tourner momentanément le dos au but. Un bonus naïf récompensant le simple rapprochement vers le but peut détourner la politique optimale, alors qu'un façonnage exprimé comme une différence de potentiels la préserve intégralement.

<!--en:2294243a-->
## Exercices

<!--en:e3d5ef90-->
1. [code] **Évaluation de politique sous forme de système linéaire.** D'après
   l':eqref:`eq_policy_value_solve`, $V^\pi = M_\pi r_\pi$ avec
   $M_\pi = (I - \gamma P_\pi)^{-1}$.
    1. Montrez que $I - \gamma P_\pi$ est inversible pour $0 \leq \gamma < 1$ et
       que $M_\pi = \sum_{t \geq 0} \gamma^t P_\pi^t$.
    1. Interprétez le coefficient $M_\pi(s, s')$ en termes de visites en $s'$ d'un
       agent qui part de $s$ et suit $\pi$ dans le processus avec arrêt
       de l'exercice :exref:`ex_mdp-discount-as-termination`b
       de la :numref:`sec_mdp`. Déduisez-en que la somme de chaque ligne de $M_\pi$ vaut
       $1/(1-\gamma)$, de sorte que $(1 - \gamma) M_\pi(s, \cdot)$ est une
       loi de probabilité sur les états, la *distribution actualisée de visite
       des états* de $\pi$ à partir de $s$. Écrivez $V^\pi(s)$ comme $1/(1-\gamma)$
       fois l'espérance de $r_\pi$ sous cette distribution.
    1. Calculez $M_\pi$ pour la politique `uniform` sur le lac glissant et vérifiez
       que $M_\pi r_\pi$ reproduit la valeur de l'état initial $0.0078$ affichée par
       `policy_evaluation`. Les épisodes de cette politique durent moins de huit pas
       en moyenne, et pourtant la somme de la ligne de l'état initial vaut $20$. Où se
       trouve le reste de la masse ?
   :exlabel:`ex_value-iter-linear-system`

<!--en:0ef2dd89-->
1. **Certificat d'arrêt.** Le certificat de l':eqref:`eq_vi_certificate` majore
   l'erreur inobservable $\|V_k - V^*\|_\infty$ à l'aide de la variation observable
   $\|V_k - V_{k-1}\|_\infty$.
    1. Établissez-le à partir de la proposition de contraction de
       la :numref:`subsec_vi_contraction` en majorant le reste
       $\sum_{j \geq k} \|V_{j+1} - V_j\|_\infty$ d'une somme télescopique. Quelle
       petitesse doit atteindre la variation d'un balayage au suivant pour garantir
       une erreur inférieure à une tolérance donnée ?
    1. Établissez une borne a priori qui fixe le nombre de balayages avant le début
       de l'itération sur les valeurs et n'utilise que $\gamma$, la tolérance et
       $\|V_1 - V_0\|_\infty$. Évaluez-la pour le lac glissant avec
       $V_0 = 0$ et une tolérance de $10^{-6}$, puis comparez-la aux $164$
       balayages dont le certificat a eu besoin lors de l'itération sur les valeurs de
       la :numref:`subsec_vi_value_iteration` sur ce lac.
   :exlabel:`ex_value-iter-certificate`

<!--en:ee0d0cd3-->
1. **Le lac non actualisé.** La proposition de contraction de
   la :numref:`subsec_vi_contraction` requiert $\gamma < 1$, mais l'itération sur
   les valeurs sur FrozenLake converge également pour $\gamma = 1$. Dans FrozenLake,
   les trous et le but sont des états absorbants de récompense nulle, et la seule
   récompense non nulle, $1$, est perçue à l'entrée dans le but.
    1. Reprenez la démonstration de la proposition avec $\gamma = 1$. Que montre-t-elle
       encore ? Montrez ensuite que dès que l'opérateur $\mathcal{T}$ de
       l':eqref:`eq_bellman_operator` admet un point fixe en $\gamma = 1$, il en admet
       une infinité.
    1. Montrez que l'itération sur les valeurs issue de $V_0 = 0$ pour $\gamma = 1$
       produit une suite croissante au sens large $V_0 \leq V_1 \leq V_2 \leq \cdots$
       majorée par un, de sorte qu'elle converge. Que mesure $V_k(s)$ ?
    1. Construisez un MDP à deux états et une seule action sur lequel $V_k$ croît
       sans borne pour $\gamma = 1$. Quelle propriété de FrozenLake utilisée à la
       partie b lui fait défaut ?
   :exlabel:`ex_value-iter-undiscounted-lake`

<!--en:926237fa-->
1. [code] **Balayages en place.** ● La fonction `value_iteration` calcule l'intégralité de $V_{k+1}$
   à partir de $V_k$. Un balayage *en place* parcourt au contraire les états dans un ordre fixé
   et écrase $V(s)$ immédiatement, de sorte que les états visités plus tard au cours du même balayage
   utilisent déjà les nouvelles valeurs.
    1. Montrez qu'un balayage en place est une $\gamma$-contraction pour la norme du supremum
       quel que soit l'ordre des états, avec le même point fixe que
       $\mathcal{T}$ dans l':eqref:`eq_bellman_operator`. Déduisez-en que le
       certificat de l':eqref:`eq_vi_certificate` demeure valide pour ses itérés.
    1. Implémentez le balayage en place et comptez le nombre de balayages nécessaires au certificat
       pour atteindre $10^{-6}$, en parcourant les états par ordre croissant puis par
       ordre décroissant, sur les cartes glissante et calme de tailles $4 \times 4$ et
       $8 \times 8$. Comparez ces nombres à ceux de `value_iteration`.
    1. Pourquoi l'ordre a-t-il beaucoup plus d'importance sur la glace calme que sur la glace glissante ?
       Expliquez les nombres de balayages sur glace calme à l'aide de la :numref:`fig_rl_value_wavefront`.

    *Adapté de Sutton et Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    2e édition, section 4.1 et section 4.5.*

<!--en:f9baee31-->
1. [code] **Taux de contraction mesuré.** ● Dans
   la :numref:`subsec_vi_value_iteration`, l'erreur de l'itération sur les valeurs diminue d'un
   facteur d'environ $0.92$ par balayage, plus rapidement que le taux garanti
   $\gamma = 0.95$. À partir du balayage 14, la politique gloutonne
   de chaque itéré est `pi_star`.
    1. Montrez qu'à partir de ce rang, l'erreur vérifie la récurrence linéaire
       $V_{k+1} - V^* = \gamma P_{\pi^*} (V_k - V^*)$, où $P_{\pi^*}$ désigne le
       noyau associé à $\pi^*$ dans l':eqref:`eq_policy_value_solve`, et que
       l'erreur est nulle aux trous et au but. Déduisez-en que le taux asymptotique
       est le rayon spectral $\rho$ de $\gamma P_{\pi^*}$ restreint aux
       états non terminaux, et calculez $\rho$.
    1. Calculez $\rho$ pour $\gamma = 0.999$, en utilisant la politique optimale pour ce
       facteur d'actualisation, et prédisez le nombre de balayages nécessaires à l'itération
       sur les valeurs pour atteindre une erreur de $10^{-6}$. La garantie
       $\gamma^k \|V_0 - V^*\|_\infty$ exige plus de $13{,}000$ balayages. Vérifiez
       votre prédiction avec `value_iteration`. Quelle propriété de FrozenLake rend
       $\rho$ strictement inférieur à $\gamma$ ?
    1. La règle $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ de
       la :numref:`subsec_vi_value_iteration` s'arrête au balayage 128. À cet instant, l'erreur
       réelle valait $11.7$ fois la variation d'un balayage au suivant, bien en deçà
       du facteur $\gamma/(1-\gamma) = 19$ du certificat. Montrez qu'une erreur
       qui décroît géométriquement de raison $\rho$ donne le facteur
       $\rho/(1-\rho)$. Pourquoi le certificat de l':eqref:`eq_vi_certificate` ne peut-il
       pas remplacer $\gamma$ par $\rho$ ?
   :exlabel:`ex_value-iter-contraction-rate`

<!--en:2c72df1b-->
1. [code] **Amélioration quantifiée.** ● La proposition d'amélioration de politique de
   la :numref:`subsec_vi_policy_iteration` affirme qu'un pas glouton ne diminue
   pas la valeur. L'identité suivante, forme matricielle du
   lemme de différence de performance :cite:`Kakade.Langford.2002`, mesure ce
   gain. Pour une politique $\pi'$, soit $\mathcal{T}^{\pi'}$ l'opérateur
   d'évaluation de politique de l':eqref:`eq_policy_eval` associé à $\pi'$, et soit
   $M_{\pi'}$ la matrice de l'exercice :exref:`ex_value-iter-linear-system`.
    1. Montrez que pour tout couple de politiques $\pi$ et $\pi'$

       $$V^{\pi'} - V^\pi = M_{\pi'} \big( \mathcal{T}^{\pi'} V^\pi - V^\pi \big),$$

       et que
       $(\mathcal{T}^{\pi'} V^\pi - V^\pi)(s) = \sum_a \pi'(a \mid s)\, \big[ Q^\pi(s, a) - V^\pi(s) \big]$.
    1. Utilisez cette identité pour redémontrer la proposition d'amélioration de politique. Montrez
       que l'amélioration est stricte en tout état $s$ vérifiant
       $Q^\pi(s, \pi'(s)) > V^\pi(s)$.
    1. Appliquez cette identité en prenant $\pi^*$ dans le rôle de $\pi$ afin de montrer que
       $V^{\pi'} \leq V^*$ pour toute politique stationnaire $\pi'$, y compris
       les politiques stochastiques.
    1. Vérifiez numériquement l'identité à l'état initial pour $\pi$ =
       `uniform` et $\pi' = \pi^*$.
   :exlabel:`ex_value-iter-improvement-quantified`

<!--en:bbfc3b9e-->
1. [code] **Façonnement de récompense par potentiel.** ● La proposition de
   la :numref:`subsec_vi_shaping` vaut pour tout potentiel lorsque les états
   terminaux sont absorbants, comme dans `TabularMDP`, mais uniquement pour les potentiels qui
   s'annulent sur les états terminaux lorsque les épisodes s'y arrêtent, comme dans le
   simulateur.
    1. Ajoutez une constante $c$ à chaque élément de `mdp.r`, états absorbants
       compris. Montrez que le gain actualisé de chaque trajectoire varie
       de la même quantité, et déterminez cette quantité. Quel potentiel constant
       $\Phi$ vérifie $\gamma \Phi(s') - \Phi(s) = c$ ?
    1. Appliquez à présent cette constante uniquement tant que l'épisode est en cours : ajoutez $c$ à
       $r(s, a)$ sur les seuls états non terminaux. Pour
       $c \in \{-0.02, -0.01, 0.01, 0.05\}$, calculez la politique optimale avec
       `value_iteration`, et indiquez son action à l'état 0, sa valeur pour
       la récompense initiale avec `mdp.policy_value`, ainsi que sa probabilité
       d'atteindre le but en 100 pas au plus, calculée comme
       dans la :numref:`subsec_vi_slippery_ice`. Expliquez l'effet de chaque signe de
       $c$ à l'aide du potentiel constant et de la condition terminale.
    1. Remplacez le bonus d'approche de `shaped` par le potentiel
       $\Phi(s) = -0.3\, \ell(s)$, où $\ell$ est la distance de Manhattan
       `dist`, et prenez la moyenne de la récompense façonnée sur l'état suivant, ce qui donne
       en chaque état

        $$\tilde r(s, a) = r(s, a) + \sum_{s'} P(s' \mid s, a)\,[\gamma \Phi(s') - \Phi(s)].$$

       Vérifiez que les valeurs $\tilde V$ renvoyées par `value_iteration`
       satisfont $\tilde V(s) = V^*(s) - \Phi(s)$ en tout état, et que
       l'optimum façonné possède la même valeur pour la récompense initiale que
       `pi_star` ; à la case 6, où *gauche* et *droite* sont ex æquo, les deux politiques
       peuvent différer. Supprimez ensuite le terme de façonnement sur les états terminaux, comme le ferait un
       simulateur qui s'y arrête, et recalculez la valeur de
       l'optimum pour la récompense initiale. Enfin, fixez $\Phi$ à zéro sur les
       états terminaux et recommencez.

    *Adapté de Sutton et Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    exercice 3.15 et exercice 3.16.*
   :exlabel:`ex_mdp-reward-design-its-failure`

<!--en:9a9f64f2-->
1. [extended] **Budgets de mises à jour de Bellman.** ●● L'itération sur les politiques de
   la :numref:`subsec_vi_policy_iteration` n'a eu besoin que de deux tours, comportant chacun une
   résolution linéaire exacte, tandis que l'itération sur les valeurs a nécessité 164 balayages pour certifier ses
   valeurs. Lorsque les états sont nombreux, une résolution exacte devient trop coûteuse et l'évaluation s'effectue
   alors par balayages. Mesurez le coût en *mises à jour élémentaires* : une mise à jour évalue le
   crochet de l':eqref:`eq_value_iteration` pour un couple état-action, de sorte qu'un
   balayage d'itération sur les valeurs coûte $|\mathcal{S}||\mathcal{A}|$ mises à jour et qu'un
   balayage d'évaluation d'une politique déterministe en coûte $|\mathcal{S}|$.
   L'*itération sur les politiques modifiée* :cite:`Puterman.1994` interpole entre
   ces deux algorithmes. Elle part de $U_0 = 0$. Le tour $k$ effectue un
   balayage d'itération sur les valeurs, qui fournit également la politique gloutonne $\pi_k$ associée à
   $U_k$, suivi de $m$ balayages de l':eqref:`eq_policy_eval` pour $\pi_k$ partant
   de la table courante. Avec l'opérateur $\mathcal{T}^{\pi_k}$ de
   l':eqref:`eq_policy_eval`, un tour s'écrit
   $U_{k+1} = (\mathcal{T}^{\pi_k})^{m+1} U_k$. Pour $m = 0$, on retrouve l'itération
   sur les valeurs, et lorsque $m \to \infty$, on obtient l'itération sur les politiques.
    1. Soit $V_k = \mathcal{T}^k U_0$ la suite des itérés de l'itération sur les valeurs. Montrez
       que $\mathcal{T} U_0 \geq U_0$ implique
       $V_k \leq U_k \leq U_{k+1} \leq V^*$ pour tout $k$ et tout $m$, et
       vérifiez que cette hypothèse est satisfaite sur FrozenLake. Déduisez-en qu'après le
       même nombre de tours, l'itération sur les politiques modifiée n'est jamais plus éloignée de
       $V^*$ que l'itération sur les valeurs.
    1. Implémentez l'itération sur les politiques modifiée et tracez l'erreur
       $\|U - V^*\|_\infty$ de la table courante $U$ après chaque balayage
       en fonction du nombre cumulé de mises à jour pour
       $m \in \{0, 1, 5, 20, 100\}$ sur les cartes glissantes $4 \times 4$ et
       $8 \times 8$ pour $\gamma = 0.95$.
    1. Expliquez l'allure des courbes lorsque $m$ est grand. Pourquoi l'erreur
       stagne-t-elle entre deux pas gloutons ?
    1. Reprenez la partie b pour $\gamma = 0.99$. Comment évolue la valeur de $m$ qui atteint une
       erreur de $10^{-6}$ avec le moins de mises à jour lorsque $\gamma \to 1$ ?
   :exlabel:`ex_value-iter-backup-budgets`

<!--en:ce0b2b04-->
[Discussions](https://d2l.discourse.group/t/36795)

<!--en:1b62fa42-->
Programmation dynamique<br>**valeurs d'état et état-action · équations d'espérance et d'optimalité de Bellman · contraction et certificats · itération sur les politiques · commande prudente face au risque**

<!--en:555c188b-->
::: {.slide title="Pourquoi la distance locale échoue sur glace glissante"}

<!--en:b0445376-->
[Motivation et modèle mental]{.kicker}

<!--en:8da6cdaa-->
Sur glace calme, suivre le plus court chemin en 6 coups atteint toujours le but ; sur glace glissante, cette même politique du plus court chemin ne réussit que dans **$4.5\%$** des épisodes :

<!--en:bf686d10-->
- **Décisions séquentielles couplées :** à la case 9, *droite* rapproche du but sur glace calme, mais sur glace glissante elle tombe dans le trou 5 une fois sur trois.

<!--en:b83836a8-->
- **Sécurité face au détour :** *bas* n'entre jamais dans le trou 5, mais glisse latéralement vers la case 8 ou 10 deux fois sur trois.

<!--en:322d3848-->
- **Idée clé de Bellman :** impossible de classer les actions selon la distance à un pas ; il faut évaluer chaque case par le retour futur total qu'elle permet encore d'atteindre.

<!--en:3bb12176-->
::: {.slide title="Fonctions de valeur d'état et de valeur état-action"}

<!--en:92fe9cf1-->
[Évaluer les états et les commandes]{.kicker}

<!--en:3889dc13-->
- **Interprétation sur FrozenLake :** $V^\pi(s)$ est la probabilité d'atteindre le but depuis $s$, pondérée par $\gamma^t$ pour une arrivée au pas $t$.

<!--en:cde3de2b-->
- **Valeur état-action $Q^\pi(s, a)$ :** impose l'action $a$ au pas $0$, puis suit $\pi$ ensuite, vérifiant $V^\pi(s) = \sum_a \pi(a \mid s) Q^\pi(s, a)$.

<!--en:66b77e0a-->
::: {.slide title="Équations d'espérance de Bellman et mise à jour tensorielle"}

<!--en:34c79b0f-->
[Anticipation récursive à un pas]{.kicker}

<!--en:ac872332-->
Découper une trajectoire après son premier pas et invoquer la propriété de Markov transforme la somme à horizon infini en un système linéaire couplé reliant les états voisins :

<!--en:2ce38032-->
- **Le crochet de mise à jour à un pas :** pour tout vecteur de valeurs $\mathbf{V} \in \mathbb{R}^{|\mathcal{S}|}$, l'anticipation sur toutes les paires $(s, a)$ se calcule en un unique produit matrice-vecteur :

<!--en:f651b358-->
::: {.slide title="Les équations d'optimalité de Bellman"}

<!--en:dcdc949b-->
[Caractériser le jeu optimal]{.kicker}

<!--en:d7967fea-->
- **Optimalité des valeurs état-action :** $Q^*(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q^*(s', a')$.

<!--en:51cf7fc7-->
- **Extraction avec ou sans modèle :** extraire $\pi^*$ à partir de $V^*$ exige une anticipation utilisant $P$ et $r$, tandis que $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$ ne requiert aucun modèle.

<!--en:087c261e-->
::: {.slide title="Visualiser les mises à jour de Bellman exactes et échantillonnées"}

<!--en:2f96d869-->
[Diagrammes arborescents de mise à jour]{.kicker}

<!--en:54c6716a-->
Chaque équation de Bellman assemble la valeur d'un nœud racine à partir des valeurs situées un pas plus bas :

<!--en:d1e1c032-->
- **Espérance face à l'optimalité (a–c) :** $V^\pi$ et $Q^\pi$ prennent la moyenne selon les actions $\pi(a \mid s)$ de la politique, tandis que l'opérateur d'optimalité remplace cette moyenne par $\max_a$ (figuré par un arc).

<!--en:60cb5163-->
- **Mise à jour échantillonnée (d) :** lorsque $P$ est inconnu (§{sec_qlearning}), l'apprenant suit une unique transition réalisée dans l'environnement (en bleu) au lieu de sommer selon $P(s' \mid s, a)$.

<!--en:664cb022-->
::: {.slide title="Itération sur les valeurs : balayer l'opérateur de Bellman"}

<!--en:19e495e0-->
[Itération de point fixe]{.kicker}

<!--en:eb14323f-->
L'**opérateur d'optimalité de Bellman** $\mathcal{T}$ associe à toute table de valeurs $V$ sa meilleure anticipation à un pas $(\mathcal{T}V)(s) = \max_a \big[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')\big]$ :

<!--en:0712e503-->
- **Caractérisation par point fixe :** la table optimale $V^*$ vérifie $V^* = \mathcal{T}V^*$ ; l'itération sur les valeurs part de $V_0 = \mathbf{0}$ et applique répétitivement $V_{k+1} = \mathcal{T}V_k$.

<!--en:aed428c2-->
::: {.slide title="Propagation en front d'onde sur glace calme"}

<!--en:7293394c-->
[Limite déterministe du plus court chemin]{.kicker}

<!--en:d537fd9b-->
Lorsque les transitions sont déterministes, l'itération sur les valeurs propage les valeurs exactes à rebours depuis le but, d'une couronne par balayage :

<!--en:a84e6853-->
- **Solution analytique sur glace calme :** toute case dont le plus court chemin contournant les trous prend $j$ coups a pour valeur exacte $V^*(s) = \gamma^{j-1}$.

<!--en:64155355-->
- **Convergence exacte en 6 balayages :** le balayage $k$ fige toutes les cases à distance $k$ ; la case départ ($j = 6$) reste à $0$ pendant cinq balayages puis atteint $\gamma^5 = 0.774$ au balayage 6.

<!--en:052ba08a-->
- **Pourquoi les glissades exigent une analyse :** les glissades stochastiques créent des cycles (tels que $14 \leftrightarrow 13$), couplant tous les états à travers une infinité de balayages.

<!--en:d2d8b543-->
::: {.slide title="Contraction de l'opérateur de Bellman en norme uniforme"}

<!--en:d1b75494-->
[Pourquoi l'itération sur les valeurs converge toujours]{.kicker}

<!--en:67832d9a-->
En norme uniforme $\|V\|_\infty = \max_s |V(s)|$, $\mathcal{T}$ réduit l'écart entre deux tables de valeurs quelconques d'au moins le facteur $\gamma$ :

<!--en:9ad3ea62-->
- **Démonstration en deux inégalités :** premièrement, une moyenne selon $P(\cdot \mid s, a)$ ne dépasse jamais $\max_{s'} |V(s') - V'(s')|$ ; deuxièmement, $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$.

<!--en:45740789-->
- **Boules emboîtées géométriquement :** en partant à distance $r_0 = \|V_0 - V^*\|_\infty$, le balayage $k$ atterrit dans le carré en norme uniforme de rayon $\gamma^k r_0$ autour de $V^*$.

<!--en:792cbb83-->
::: {.slide title="Unicité, vitesse de convergence et certificats"}

<!--en:52f43092-->
[Quatre conséquences de la contraction]{.kicker}

<!--en:f7f52528-->
1. **Point fixe unique :** $V = \mathcal{T}V$ et $V' = \mathcal{T}V'$ entraînent $V = V' = V^*$.

<!--en:f403a5dc-->
2. **Décroissance géométrique :** l'erreur $e_k \leq \gamma^k e_0$ diminue d'un facteur $\gamma$ par balayage.

<!--en:c01a676b-->
3. **Certificat d'arrêt observable :** borne la distance exacte à partir de deux itérés consécutifs et du facteur d'horizon $\gamma/(1-\gamma)$.

<!--en:e217d5e1-->
::: {.slide title="Valeurs et politiques optimales sur glace calme et glissante" layout="tight"}

<!--en:7194fcf9-->
[Résoudre exactement FrozenLake]{.kicker}

<!--en:227b84e0-->
L'itération sur les valeurs sur FrozenLake glissant tranche le dilemme de la case 9 et montre à quel point les glissades transforment le comportement optimal :

<!--en:5a4d2891-->
- **La sécurité l'emporte à la case 9 :** $Q^*(9, \textrm{down}) = 0.375$ bat $Q^*(9, \textrm{right}) = 0.289$ ; éviter le trou 5 vaut bien une glissade latérale deux fois sur trois.

<!--en:bd399c64-->
- **Baisse générale des valeurs :** les glissades réduisent la valeur initiale $V^*(s_0)$ de $0.774$ à $0.180$, et même la case 14 contiguë au but passe de $1.000$ à $0.724$.

<!--en:91639a44-->
::: {.slide title="Convergence empirique face aux critères d'arrêt" layout="tight"}

<!--en:5293367e-->
[Certifier l'exactitude numérique]{.kicker}

<!--en:5ac981b8-->
Confronter la distance réelle $\|V_k - V^*\|_\infty$ à la borne a priori $\gamma^k e_0$ et au certificat observable met en lumière un piège classique d'arrêt :

<!--en:e568236a-->
- **S'arrêter sur l'écart brut est prématuré :** s'arrêter dès que $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ stoppe au balayage 128, où l'erreur réelle vaut encore $1.1 \times 10^{-5}$ ($11\times$ la tolérance).

<!--en:e2bcfc15-->
- **Fiabilité du certificat :** attendre $\frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ stoppe au balayage 164, tout juste 6 balayages après le passage réel sous $10^{-6}$ au balayage 158.

<!--en:8e5a53e1-->
::: {.slide title="Évaluation de politique : balayages ou résolution linéaire directe" layout="tight"}

<!--en:5ceb004b-->
[Évaluer une politique fixée]{.kicker}

<!--en:7b898573-->
- **Système linéaire de Bellman :** à politique $\pi$ fixée, $V^\pi = r_\pi + \gamma P_\pi V^\pi$ avec $P_\pi(s' \mid s) = \sum_a \pi(a \mid s)P(s' \mid s, a)$.

<!--en:f74ed5d1-->
- **Résolution matricielle exacte :** pour $\gamma < 1$, $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ donne la valeur initiale de la politique uniforme $V(s_0) = 0.0078$ en une seule résolution en $O(|\mathcal{S}|^3)$.

<!--en:34bf1fdc-->
::: {.slide title="Évaluation de politique : balayages ou résolution directe (code)" layout="tight"}

<!--en:5ceb004b-2-->
[Évaluer une politique fixée]{.kicker}

<!--en:1ef322e5-->
::: {.slide title="Amélioration de politique et itération sur les politiques"}

<!--en:a68c6885-->
[La boucle d'amélioration monotone de Howard]{.kicker}

<!--en:b2d65eab-->
Agir de manière gloutonne par rapport à $V^\pi$ selon $\pi'(s) = \mathrm{argmax}_a Q^\pi(s, a)$ garantit une amélioration monotone $V^{\pi'}(s) \geq V^\pi(s)$ en chaque état :

<!--en:ffe9bd9d-->
- **Démonstration par monotonie :** le choix glouton assure $\mathcal{T}^{\pi'}V^\pi = \mathcal{T}V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$ ; l'application répétée de l'opérateur monotone $\mathcal{T}^{\pi'}$ donne $V^\pi \leq (\mathcal{T}^{\pi'})^k V^\pi \to V^{\pi'}$.

<!--en:c9296845-->
- **Arrêt robuste aux ex æquo :** s'arrêter dès que $\max_a Q^\pi(s, a) \leq V^\pi(s) + \varepsilon$ partout, plutôt que de tester si les indices de `argmax` ont changé (ce qui pourrait boucler sur des actions ex æquo comme à la case 6).

<!--en:089ab257-->
::: {.slide title="Itération généralisée sur les politiques (GPI)"}

<!--en:e8a031aa-->
[Entrelacer évaluation et amélioration]{.kicker}

<!--en:e8e7fa98-->
L'itération sur les politiques et l'itération sur les valeurs constituent deux cas extrêmes de l'**itération généralisée sur les politiques**, qui alterne pas d'évaluation vers $V^\pi$ et pas d'amélioration gloutonne vers $\textrm{greedy}(V)$ :

<!--en:2e221f6d-->
- **Itération sur les politiques :** achève l'évaluation exacte ($V = V^\pi$) avant chaque pas glouton ; sur FrozenLake, le tout premier pas glouton sur les valeurs de la politique uniforme fournit déjà $\pi^*$ (2 résolutions au total).

<!--en:e7b054f2-->
- **Itération sur les valeurs :** n'effectue qu'un seul balayage d'évaluation avant d'améliorer ; bien que certifier $V^*$ prenne 164 balayages ($10{,}496$ mises à jour), sa politique gloutonne atteint $\pi^*$ dès le balayage 14 ($896$ mises à jour).

<!--en:3966e81e-->
::: {.slide title="L'optimum adapté aux glissades bat le plus court chemin à 16 contre 1"}

<!--en:f45c4686-->
[Taux de réussite exacts face aux estimations de Monte-Carlo]{.kicker}

<!--en:96b69d9c-->
Évaluer les politiques sur 100 balayages à $\gamma = 1$ donne la probabilité exacte d'atteindre le but dans la limite des 100 pas de Gymnasium, en parfait accord avec des simulations de Monte-Carlo sur 2000 épisodes :

<!--en:020fd65c-->
- **Écart spectaculaire de survie :** la politique optimale prudente $\pi^*$ atteint le but dans **$73.0\%$** des épisodes, contre **$4.5\%$** pour le plus court chemin de la glace calme et **$1.4\%$** pour une marche aléatoire.

<!--en:6efb5c1a-->
::: {.slide title="Pourquoi la politique optimale tourne le dos au but"}

<!--en:319135b6-->
[Analyse du risque case par case]{.kicker}

<!--en:2c7b8016-->
Résoudre $(I - P_\pi^\top)\,\mathbf{v} = \mathbf{e}_{s_0}$ pour calculer le nombre espéré de visites avant terminaison révèle précisément d'où partent les chutes dans les trous :

<!--en:890dbc6a-->
- **Rebondir sur les murs comme bouclier :** dans cinq cases (0, 1, 3, 4, 14), $\pi^*$ commande *contre un mur* afin que la direction principale reste sur place et que les deux glissades perpendiculaires évitent tout trou.

<!--en:027d43c0-->
- **Pointer à l'opposé du but :** dans quatre cases (2, 6, 8, 10), $\pi^*$ tourne le dos au but, ramenant le risque de chute à un pas à $0$ partout sauf à la case 6 (encadrée par les trous 5 et 7), d'où proviennent la totalité de ses $22\%$ de chutes.

<!--en:9b643a1a-->
::: {.slide title="Comment un bonus d'approche naïf corrompt le jeu optimal"}

<!--en:b6946204-->
[Vérification du façonnage de la récompense]{.kicker}

<!--en:1795567c-->
L'itération sur les valeurs appliquée au MDP façonné $\tilde{r}(s, a) = r(s, a) + b \sum_{s'} P(s' \mid s, a)\mathbf{1}(\ell(s') < \ell(s))$ démontre qu'un bonus de progression naïf détruit $\pi^*$ sur glace glissante :

<!--en:e4faffb7-->
- **Boucle catastrophique ($b = 0.3$) :** l'optimum façonné commande *gauche* (`<`) à la case 14 afin de retourner vers la case 13 et récolter indéfiniment le bonus, obtenant une valeur façonnée de $2.15$ mais **une vraie valeur au but égale à $0.000$**.

<!--en:d001c7e5-->
- **Invariance par potentiel (Ng et al., 1999) :** façonner selon $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$ décale la valeur de toute politique de la même quantité $-\Phi(s)$ ($\tilde{V}^\pi = V^\pi - \Phi$), laissant $\pi^*$ invariante.

<!--en:95ccbec2-->
::: {.slide title="Vérification des acquis : équations de Bellman et contraction"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:7e2f748c-->
Répondre à ces trois questions sur la programmation dynamique :

<!--en:279e30a8-->
1. **Équation de Bellman à la case 14 :** la case 14 est située juste à gauche du but contre le mur inférieur. Si $\pi$ commande *bas* à la case 14, écrire l'équation d'espérance de Bellman pour $V^\pi(14)$ en fonction de $V^\pi(13)$ et de $V^\pi(14)$.

<!--en:09bf1316-->
2. **Contraction et certificats :** si $\gamma = 0.95$ et que deux balayages consécutifs d'itération sur les valeurs vérifient $\|V_k - V_{k-1}\|_\infty = 10^{-5}$, quelle borne supérieure le certificat fournit-il sur $\|V_k - V^*\|_\infty$ ?

<!--en:37a95d2a-->
3. **Valeurs état-action face aux valeurs d'état :** une fois la convergence atteinte vers les tables optimales, pourquoi un agent peut-il agir de façon optimale à partir de $Q^*$ sans connaître $P(s' \mid s, a)$, alors qu'agir à partir de $V^*$ requiert encore $P$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:8f71996d-->
1. Commander *bas* heurte le mur inférieur (restant en 14), glisse à gauche en 13 ou glisse à droite dans le but (récompense 1, valeur future 0) avec probabilité $1/3$ chacun : $V^\pi(14) = \frac{1}{3} + \frac{\gamma}{3}[V^\pi(13) + V^\pi(14)]$.

<!--en:b1dfe87c-->
2. D'après l'inégalité du certificat, $\|V_k - V^*\|_\infty \leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty = 19 \times 10^{-5} = 1.9 \times 10^{-4}$.

<!--en:b1226b0e-->
3. Comme $Q^*(s, a)$ intègre déjà la moyenne selon la distribution de transition $P(\cdot \mid s, a)$, l'extraction gloutonne se réduit à $\mathrm{argmax}_a Q^*(s, a)$, tandis qu'extraire depuis $V^*$ impose d'évaluer $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V^*(s')$.

<!--en:ab5fb31e-->
::: {.slide title="Résumé : méthodes de programmation dynamique"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:4f8b270a-->
| Méthode / opérateur | Mise à jour mathématique | Coût de calcul et garantie |

<!--en:075d9f66-->
| **Espérance de Bellman $\mathcal{T}^\pi$** | $(\mathcal{T}^\pi V)(s) = \sum_a \pi(a \mid s)[r + \gamma \sum_{s'} P V(s')]$ | $\gamma$-contraction linéaire ; point fixe $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ |

<!--en:c0cccee4-->
| **Optimalité de Bellman $\mathcal{T}$** | $(\mathcal{T}V)(s) = \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')]$ | $\gamma$-contraction non linéaire en $\|\cdot\|_\infty$ ; point fixe unique $V^*$ |

<!--en:d9315a92-->
| **Itération sur les valeurs** | $V_{k+1} = \mathcal{T}V_k$ depuis $V_0 = \mathbf{0}$ | $O(|\mathcal{S}|^2|\mathcal{A}|)$ par balayage ; erreur $\leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty$ |

<!--en:e0ca16e9-->
| **Itération sur les politiques** | Résoudre $V^{\pi_k} = \mathcal{T}^{\pi_k}V^{\pi_k}$, poser $\pi_{k+1} = \mathrm{argmax}_a Q^{\pi_k}$ | $O(|\mathcal{S}|^3)$ par résolution exacte ; converge en 2 tours sur le lac |

<!--en:93c77c3d-->
| **Façonnage par potentiel** | $\tilde{r}(s, a, s') = r(s, a) + \gamma\Phi(s') - \Phi(s)$ | Décale $\tilde{Q}^*(s, a) = Q^*(s, a) - \Phi(s)$ et préserve exactement $\pi^*$ |
