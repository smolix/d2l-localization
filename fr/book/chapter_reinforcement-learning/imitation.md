<!--en:b69328c5-->
# Apprentissage à partir de démonstrations

<!--en:6b6b50e3-->
Tous les modèles de la partie Fondamentaux ont appris à partir d'exemples étiquetés : une image et sa classe, une phrase et son mot suivant. La section précédente a montré tout ce que perd un agent lorsque personne ne lui fournit d'étiquettes et qu'il doit découvrir les bonnes actions en essayant les mauvaises. Bien souvent, quelqu'un peut au contraire nous montrer la voie. Supposons que nous enregistrions ce qu'un conducteur expérimenté voit et fait : l'image de la caméra à chaque instant et l'angle du volant choisi en réponse. Pourrions-nous entraîner une politique de conduite à partir de ces paires exactement comme nous avons entraîné un classifieur sur Fashion-MNIST, avec l'image en entrée et l'angle de braquage en guise d'étiquette ?

<!--en:9d6af0a1-->
Dean Pomerleau a construit un tel réseau à Carnegie Mellon à la fin des années 1980. Son réseau ALVINN, doté d'une seule couche cachée, associait des images de la chaussée à une direction de braquage et conduisait une camionnette sur route ouverte :cite:`Pomerleau.1989` ; une version ultérieure apprenait à conduire en quelques minutes simplement en observant un conducteur humain :cite:`Pomerleau.1991`. Cette méthode porte aujourd'hui le nom de *clonage de comportement* (behavior cloning). Elle ne requiert ni modèle de l'environnement ni fonction de récompense, mais seulement un expert dont on puisse enregistrer les décisions, et elle demeure de nos jours la façon la plus répandue d'apprendre d'un expert : le réglage fin (fine-tuning) d'un modèle de langage sur des réponses sélectionnées n'est autre que du clonage de comportement, où le texte déjà produit constitue l'état et le prochain jeton (token) l'action.

<!--en:c92bd798-->
Pomerleau en a également perçu d'emblée la faiblesse. Comme le conducteur maintenait le véhicule au milieu de sa voie, les enregistrements ne contenaient aucune vue du bas-côté ni aucun exemple de manœuvre de redressement. Dès que le réseau déviait légèrement, il découvrait des images qu'on ne lui avait jamais montrées, au point que Pomerleau dut synthétiser des vues décalées de la route étiquetées avec le braquage permettant de ramener le véhicule au centre. Un classifieur est évalué sur des entrées issues de la même loi que ses données d'entraînement, tandis qu'une politique choisit par ses actions les entrées qu'elle verra ensuite. Cette section mesure exactement ce qu'il en coûte sur le lac, montre comment ce coût peut croître avec l'horizon de la tâche, puis modifie la collecte de données afin que l'expert étiquette directement les états que l'apprenant atteint de lui-même.

<!--en:986d80b0-->
## Clonage de comportement

<!--en:6afad21b-->
Une *démonstration* est une trajectoire enregistrée auprès d'un expert. Le clonage de comportement ne retient que les états visités par l'expert et les actions qu'il y a prises ; il n'utilise ni récompenses ni modèle de transition. Sur le lac, notre expert est la politique optimale $\pi^*$ calculée par itération sur les valeurs à la :numref:`sec_valueiter`, de sorte que dans toute cette section $\pi^*$ désigne indifféremment la politique optimale et l'expert. Nous travaillons sur la glace calme, où chaque commande déplace l'agent dans la direction voulue. L'expert emprunte alors à chaque épisode le même chemin de six déplacements reliant le départ au but, et ses états dessinent un étroit couloir à travers le lac, comparable au centre de la voie dans les enregistrements de Pomerleau. Comme le modèle du lac est connu, nous pouvons calculer exactement chaque taux de réussite et comparer l'apprenant à l'expert sans aucun bruit d'échantillonnage.

<!--en:25d83aba-->
### La réduction à la classification

<!--en:35a34e73-->
La cellule ci-dessous construit le lac calme sous forme de `TabularMDP`, c'est-à-dire les tableaux $P$ et $r$ munis du facteur d'actualisation $\gamma$ de la :numref:`sec_mdp`, le résout via `d2l.value_iteration` et lit la politique de l'expert sur `mdp.backup`, l'opérateur de Bellman appliqué à $V^*$, en retenant la meilleure action en chaque état. `demonstrations` exécute l'expert dans l'environnement en ne consignant que ce qu'il a observé et ce qu'il a fait :

<!--en:9fce0f97-->
Trois épisodes fournissent 18 paires étiquetées, à savoir trois répétitions des six mêmes paires, puisque sur la glace calme tous les épisodes de l'expert sont identiques : *bas*, *bas*, *droite*, *bas*, *droite*, *droite*. Aux états 0 et 9, *bas* et *droite* mènent à des chemins tout aussi courts, et l'égalité est tranchée en faveur de *bas*. L'expert ne visite jamais les cases gelées 1, 2, 3, 6 et 10.

<!--en:e0f8a284-->
Le clonage de comportement traite ces paires exactement comme la :numref:`sec_softmax` traitait des images et leurs étiquettes : l'état est l'entrée, l'action de l'expert est la classe cible, et nous ajustons une loi conditionnelle $\pi_\theta(a \mid s)$ de paramètres $\theta$ en maximisant la log-vraisemblance $\sum_i \log \pi_\theta(a_i \mid s_i)$, autrement dit en minimisant l'entropie croisée. Il nous suffit pour cela d'une politique paramétrée et d'une primitive effectuant des pas de gradient sur ses paramètres.

<!--en:87eac8f6-->
### Le conteneur de politique

<!--en:800c18c8-->
`Policy` encapsule un réseau `policy` qui associe à un état un score par action, de sorte que $\pi_\theta(\cdot \mid s)$ est le softmax des scores en $s$, accompagné d'un optimiseur Adam `opt_pi` dédié à ses paramètres. `log_prob` renvoie $\log \pi_\theta(a \mid s)$ pour un lot d'états et les actions qui y ont été prises, c'est-à-dire précisément la quantité que maximise le clonage de comportement :

<!--en:ecb2886a-->
Le constructeur `tabular` réalise un modèle de régression softmax : une table de plongement (embedding) conserve une préférence $\theta_{s,a}$ par paire état-action, un état entier sélectionne sa ligne, et un softmax produit $\pi_\theta(\cdot\mid s)$. L'initialisation à zéro rend la politique initiale uniforme.

<!--en:56149477-->
L'argument `seed` fige l'initialisation aléatoire des réseaux construits par ce constructeur et les suivants. `seeded` initialise le générateur CPU de PyTorch à partir de `seed` à l'intérieur d'un bloc `with`, puis restaure l'état antérieur du générateur à la sortie, de sorte que la graine n'affecte aucun tirage aléatoire extérieur au constructeur.

<!--en:8e8cfc6e-->
La table est une instance de `d2l.Embed` (:numref:`subsec_utils_embed`), une variante de `nnx.Embed` dont le gradient se calcule par un unique produit matriciel plutôt que par des additions atomiques sur accélérateur. Des additions atomiques visant une même ligne arrivent en effet dans un ordre non déterministe, ce qui modifierait d'une exécution à l'autre les derniers bits d'un pas, puis des trajectoires d'entraînement entières après de nombreuses mises à jour à grand pas.

<!--en:a578aee7-->
Comme l'environnement échange des entiers et des tableaux NumPy, trois méthodes assurent la conversion à la frontière. `act` échantillonne une action selon $\pi_\theta(\cdot \mid s)$ à l'aide d'un générateur NumPy fourni par l'appelant, afin que tout l'aléa transmis à l'environnement provienne d'une source unique et explicite. Elle respecte le protocole d'action attendu par `d2l.evaluate` de la :numref:`sec_valueiter`, qui moyenne les retours d'épisodes échantillonnés. `act_greedy` renvoie l'action la plus probable, et `log_prob_np` renvoie les log-probabilités sous forme de tableau NumPy :

<!--en:19c129d1-->
Ces trois méthodes s'exécutent sous `torch.inference_mode`, puisque rien de ce qu'elles calculent n'est différentié.

<!--en:599c107e-->
`act` et `act_greedy` évaluent le réseau via `d2l.forward_np` ; `log_prob_np`, ainsi que `policy_step` ci-dessous, complètent leur lot jusqu'à une longueur de palier avec `d2l.padded` afin de réutiliser le code compilé d'une taille du lot à l'autre ; `d2l.shared_adam` partage un même optimiseur entre tous les agents de même taux d'apprentissage pour mutualiser la compilation des mises à jour. Ces fonctions utilitaires figurent dans la :numref:`sec_utils`. `log_prob` accepte un argument optionnel `policy` parce que `nnx.value_and_grad` différentie par rapport au module qui lui est transmis, module que la mise à jour lui repasse en entrée. JAX ne calcule en effet de gradients qu'à l'intérieur d'une telle transformation.

<!--en:c169ca01-->
Pour une politique définie sur un petit ensemble d'états, `probs` extrait toute la table $\pi_\theta(a \mid s)$ de l'apprenant sous forme de tableau, ce qui permet les calculs exacts menés dans ce chapitre :

<!--en:68fa13d0-->
### Ajustement du clone

<!--en:6e72879f-->
Ajuster le clone revient à effectuer une montée de gradient sur $\frac{1}{n}\sum_i w_i \log \pi_\theta(a_i \mid s_i)$ avec tous les poids $w_i$ égaux à un. `policy_step` exécute un pas d'optimiseur sur cet objectif pour un lot d'états, d'actions et de poids :

<!--en:480f0f64-->
Les poids arrivent sous la forme d'un tableau NumPy, autrement dit comme de simples données à travers lesquelles aucun gradient ne se propage. Dans le cas du clonage de comportement, ils valent tous un.

<!--en:fd83b020-->
Combien de temps faut-il poursuivre l'ajustement ? Entraînée jusqu'à convergence complète, une table comportant une ligne par état copierait exactement les six actions démontrées, et sur la glace calme le clone reproduirait alors sans faute le chemin de l'expert. Or un classifieur réel n'est jamais exact : des entrées d'apparence semblable, une capacité limitée et du bruit d'étiquetage laissent toujours subsister une erreur résiduelle sur la distribution d'entraînement. Afin de doter notre clone d'une telle erreur réaliste, `clone` appelle `policy_step` avec des poids unitaires jusqu'à ce que $\pi_\theta$ ne soit plus en désaccord avec les actions démontrées qu'avec une probabilité d'au plus $\varepsilon = 0.2$, en moyenne sur les paires. Cette règle d'arrêt fixe $\varepsilon$, maintenant constante l'erreur d'ajustement dans toutes les comparaisons de la section :

<!--en:4216b5ce-->
Quatorze pas d'Adam ramènent le taux de désaccord à 0,182. Comme chacun des états démontrés apparaît le même nombre de fois et reçoit le même gradient, chacune des six lignes termine avec une probabilité de 0,818 sur l'action de l'expert et de 0,061 sur chacune des trois autres, ainsi qu'en témoigne la ligne de l'état 9. L'état 10 n'a jamais figuré dans les démonstrations : sa ligne ne reçoit aucun gradient et reste uniforme, de sorte qu'en cet état le clone s'écarte de l'expert trois fois sur quatre. Répéter les données ne change rien à l'ajustement : la perte moyenne calculée sur trois copies de six paires est identique à la perte moyenne sur une seule copie, si bien qu'un clone entraîné sur un épisode d'expert et un clone entraîné sur cent épisodes aboutissent exactement à la même table.

<!--en:94193d26-->
## Décalage de distribution

<!--en:6a40f976-->
### Entraînement et déploiement

<!--en:417e3491-->
La garantie de généralisation d'un classifieur se rapporte à la distribution dont proviennent ses données d'entraînement. Or le clonage de comportement s'entraîne sur les états visités par l'expert mais est déployé sur les états engendrés par ses propres actions. Nous déployons le clone selon deux modalités : de manière gloutonne, en retenant systématiquement l'action la plus probable, et par échantillonnage selon $\pi_\theta$ via `act`, à la façon dont un modèle de langage échantillonne son prochain jeton.

<!--en:3fbc8f76-->
Comme la dynamique du lac est connue, la distribution des états visités par une politique peut être calculée exactement plutôt qu'estimée par échantillonnage. Notons $d^\pi_t(s)$ la probabilité que la politique $\pi$ se trouve dans l'état $s$ après $t$ pas. Toute la masse est initialement concentrée sur l'état de départ, puis chaque pas transporte cette masse à travers la politique et le noyau de transition :

<!--en:15a42a7f-->
La masse présente en $s'$ au pas suivant est la somme des masses que chaque état y envoie sous l'effet des actions choisies par la politique. `visitation` exécute cette récurrence jusqu'à la limite de 100 pas du lac ; le but et les trous mettent fin à l'épisode et conservent leur masse, de sorte que la masse accumulée au but au bout de 100 pas donne exactement la probabilité de réussite. Une évaluation de Monte-Carlo par `d2l.evaluate` confirme cette valeur exacte pour le clone par échantillonnage :

<!--en:7c9ff1fd-->
L'expert atteint systématiquement le but, tout comme le clone glouton : dans chaque ligne démontrée, l'action la plus probable demeure celle de l'expert, si bien que le clone glouton suit fidèlement le chemin de l'expert. Le clone par échantillonnage n'atteint en revanche le but que dans 66 % de ses épisodes et tombe dans un trou le reste du temps ; les 1000 épisodes échantillonnés le confirment à leur bruit statistique près. Rien n'étant aléatoire sur la glace calme hormis les tirages du clone lui-même, chaque pas qui l'écarte du chemin résulte directement de l'une de ses propres erreurs.

<!--en:92d1bf5b-->
Faut-il incriminer le classifieur ? La cellule suivante mesure la fréquence à laquelle le clone s'écarte de l'expert sur trois ensembles d'états : ses paires d'entraînement, les états issus de 100 nouveaux épisodes d'expert, et les états que le clone visite lui-même, pondérés par sa propre fréquence de passage. Elle clone ensuite successivement 1, 10 et 100 épisodes d'expert :

<!--en:02dfcbe6-->
Sur de nouveaux épisodes de l'expert, le clone se trompe exactement aussi souvent que sur ses paires d'entraînement, soit 18 % du temps ; il n'y a donc aucun écart de généralisation, les démonstrations couvrant intégralement la distribution de l'expert. Accumuler davantage de données d'expert ne peut rien y changer : aucun nouvel état n'apparaît, et tout clone ajusté sur ces six paires répétées redonne la même table, plafonnant à 66 % de réussite. Sur ses propres états, en revanche, le clone se trompe plus fréquemment, 22 % du temps, car une partie d'entre eux sont des cases dépourvues de données où il est en désaccord avec probabilité $3/4$. La distribution des états sur lesquels la politique est évaluée s'est déplacée, et ce sont ses propres actions qui l'ont déplacée : c'est le *décalage de distribution*. Sur une tâche de six pas, ce décalage demeure modéré, et la :numref:`subsec_il_state_divergence` chiffre la part exacte de perte qu'il engendre.

<!--en:c28616b4-->
### Défaut de couverture

<!--en:c837160f-->
Le défaut de couverture constitue un mode d'échec bien distinct. Sur la glace glissante, l'expert dérape lui-même, si bien que l'ensemble des états qu'il visite au cours d'un échantillon fini est aléatoire : quelques épisodes peuvent omettre un état où le choix de la bonne action est décisif. La cellule suivante construit le lac glissant et sa politique optimale, tire 200 jeux de données de $n$ épisodes d'expert pour chaque valeur de $n$, et évalue exactement le clone glouton associé à chacun d'eux. Ce clone applique l'action de l'expert en tout état démontré ; en tout autre état, sa ligne est uniforme et l'égalité est tranchée en faveur de l'action 0. La cellule assemble directement cette table au lieu d'entraîner 600 clones par gradient :

<!--en:8f888116-->
Avec un seul épisode, environ un jeu de données sur trois produit un clone inférieur à la moitié du taux de réussite de l'expert ; avec trois épisodes, cela ne concerne plus qu'un ou deux cas sur cent ; avec dix épisodes, aucun des 200. Le défaut de couverture se résorbe à mesure que s'accumulent les données d'expert. Il n'en va pas de même du décalage de distribution, car les états dans lesquels le clone s'égare du fait de ses propres erreurs sont des états que l'expert ne visite jamais.

<!--en:97eac60b-->
## Accumulation des erreurs

<!--en:e48dbf40-->
### Croissance quadratique et linéaire de l'erreur

<!--en:0d4ab126-->
Sur le lac, le chemin de l'expert ne compte que six déplacements. Comment le coût d'une erreur par pas évolue-t-il lorsque la tâche s'allonge ? L'apprentissage supervisé borne la probabilité d'erreur lors d'une décision isolée. Dans une tâche séquentielle, une erreur précoce altère tous les états ultérieurs et peut faire perdre toutes les récompenses suivantes. Comme les démonstrations échantillonnent les états selon les lois $d^{\pi^*}_t$ de l'expert, le clonage de comportement ne contrôle le taux d'erreur du clone que sur ces lois et nulle part ailleurs.

<!--en:f6d9ac75-->
**Proposition (accumulation des erreurs).** *Considérons une tâche épisodique de $T$ pas à récompenses dans $[0, 1]$ à chaque pas, ainsi qu'une politique $\hat\pi$ qui, à chaque pas $t$, s'écarte de l'expert avec probabilité d'au plus $\varepsilon$ lorsque l'état est tiré selon la distribution de l'expert $d^{\pi^*}_t$. (i) Le retour espéré de $\hat\pi$ accuse par rapport à celui de l'expert un déficit d'au plus $\varepsilon T(T+1)/2 \leq \varepsilon T^2$, et il existe des tâches pour lesquelles ce déficit atteint cet ordre de grandeur dès que $\varepsilon T \leq 1$. (ii) Si en revanche $\hat\pi$ s'écarte de l'expert avec probabilité d'au plus $\varepsilon$ lorsque l'état est tiré selon sa propre distribution $d^{\hat\pi}_t$, et qu'une mauvaise action suivie du comportement de l'expert coûte au plus $u$, alors le déficit est majoré par $u \varepsilon T$* :cite:`Ross.Bagnell.2010`.

<!--en:e717e562-->
**Démonstration.** (i) Exécutons conjointement $\hat\pi$ et l'expert depuis le même état initial avec les mêmes aléas de l'environnement, de sorte que leurs trajectoires coïncident jusqu'au premier pas où $\hat\pi$ choisit une action différente de celle de l'expert. Au pas $t$, l'état de l'expert suit la loi $d^{\pi^*}_t$, et le premier désaccord ne peut survenir au pas $t$ que si $\hat\pi$ se trompe en cet état, événement de probabilité au plus $\varepsilon$. À compter de cet instant, $\hat\pi$ peut perdre au plus les récompenses des pas $t, \ldots, T$, au nombre de $T-t+1$. En sommant sur $t$, le déficit total est majoré par $\sum_{t=1}^{T} \varepsilon (T-t+1) = \varepsilon T(T+1)/2$. (ii) Notons $\pi_k$ la politique hybride qui suit $\hat\pi$ pendant les $k$ premiers pas puis l'expert ensuite, de sorte que $\pi_0$ coïncide avec l'expert et $\pi_T$ avec $\hat\pi$. Deux politiques hybrides consécutives $\pi_{k-1}$ et $\pi_k$ ne diffèrent que par l'action exécutée au pas $k$, en un état tiré selon $d^{\hat\pi}_k$. Cette action s'écarte de l'expert avec probabilité au plus $\varepsilon$, et un tel écart suivi du comportement de l'expert coûte au plus $u$. L'écart de retour entre l'expert et $\hat\pi$ étant la somme télescopique des $T$ écarts entre hybrides consécutives, il est majoré par $u \varepsilon T$. $\blacksquare$

<!--en:56768b55-->
La seconde partie reprend l'argument télescopique dû à :citet:`Kakade.Langford.2002`. Si $\varepsilon$ désigne la moyenne des taux d'erreur par pas sur les $T$ pas plutôt que leur maximum, la somme de la partie (i) reste majorée par $\varepsilon T^2$. La partie (i) impute à la toute première faute la perte de tout le reste de l'épisode, car au-delà la politique évolue dans des états où plus rien ne borne son erreur. La partie (ii) déplace la garantie $\varepsilon$ sur les propres états de la politique apprise ; elle n'apporte un gain réel que lorsque $u$ est petit, autrement dit lorsque la tâche permet de se rétablir après une erreur isolée. Si la moindre faute est irrémédiable, $u$ est de l'ordre de l'horizon restant et la partie (ii) redonne elle aussi un ordre en $\varepsilon T^2$.

<!--en:330cdd33-->
L'horizon du lac étant fixé, observons la croissance en fonction de $T$ sur une chaîne de $T$ pas. L'expert se déplace vers la droite à chaque pas et récolte une récompense de un par pas. Deux imitateurs s'écartent indépendamment de lui avec probabilité $\varepsilon$ à chaque pas. Pour l'imitateur *cloné*, toute faute est définitive : il quitte la chaîne vers des états jamais vus à l'entraînement et ne récolte plus rien ensuite, recevant ainsi la récompense du pas $t$ avec probabilité $(1-\varepsilon)^t$. L'imitateur *capable de récupération* réintègre la chaîne au bout d'un pas, de sorte qu'une faute lui coûte exactement une unité de récompense, cas de la partie (ii) avec $u = 1$, et qu'il perçoit la récompense du pas $t$ avec probabilité $1-\varepsilon$. La cellule suivante calcule exactement le retour perdu pour $\varepsilon = 0.01$ et $T$ allant jusqu'à 64 :

<!--en:fcb2ad1a-->
En échelle logarithmique, l'imitateur cloné épouse de près la parabole de référence $\varepsilon T(T+1)/2$, à moins de 3 % pour $T = 10$ et de 10 % pour $T = 30$, avant de passer progressivement au-dessous lorsque $\varepsilon T$ augmente, car une première faute ne peut survenir qu'une seule fois : le premier désaccord intervient au pas $t$ avec probabilité $\varepsilon(1-\varepsilon)^{t-1}$, inférieure au terme $\varepsilon$ compté par la borne. La courbe ne dépasse jamais la référence, conformément à la partie (i). L'imitateur capable de récupération perd quant à lui exactement $\varepsilon T$. En $T = 64$, l'imitateur cloné perd environ 17 récompenses tandis que celui qui se rétablit en perd 0,64 soit environ 27 fois moins. L'exercice :exref:`ex_imitation-chain-closed-form` établit l'expression analytique fermée de ces deux courbes.

<!--en:8c4c625c-->
### Décomposition de la perte du clone

<!--en:4f23af7c-->
De retour sur le lac, quelle part de la perte de 34 points du clone provient réellement du décalage de distribution ? Le clone peut échouer de deux façons. Il peut tomber directement dans un trou depuis le chemin même de l'expert, à la suite d'une mauvaise action en l'un des six états sur lesquels il a été entraîné : c'est l'erreur $\varepsilon$ sur la distribution de l'expert, que seul un meilleur ajustement du classifieur peut réduire. Ou bien il peut quitter le chemin vers une case dépourvue de données et échouer à partir de là : c'est l'effet du décalage. La cellule suivante rend absorbantes les cases hors du chemin afin que `visitation` mesure la fréquence à laquelle le clone sort du chemin, puis compare le taux d'atteinte du but entre les épisodes qui restent sur le chemin et ceux qui s'en écartent. Sa dernière ligne évalue un apprenant hypothétique présentant la même erreur de 18 % sur toutes les cases, sur le chemin comme en dehors :

<!--en:a8d93a85-->
Le clone quitte le chemin dans 17 % de ses épisodes, toujours par une mauvaise action menant de l'état 0 vers la case 1, ou de l'état 9 ou 14 vers la case 10 (:numref:`fig_rl_compounding_error`). Les épisodes qui demeurent sur le chemin atteignent le but 72 % du temps, contre 39 % pour ceux qui le quittent. La perte totale se décompose en conséquence : sur les 34 points perdus, 24 correspondent à des chutes directes depuis le chemin ($0.828 \times 0.285$) et 10 à des échecs survenus après être sorti du chemin ($0.172 \times 0.606$). Un apprenant commettant la même erreur que le clone sur chaque case atteindrait le but 73,5 % du temps ; étiqueter les cases hors du chemin permet donc de récupérer environ 7,5 des 34 points, soit moins que les 10 points perdus hors du chemin, parce qu'une case étiquetée conserve malgré tout un taux d'erreur de 18 %. Sur ce petit lac, le décalage de distribution explique environ un cinquième de la perte du clone. Le reste provient directement du taux d'erreur de 18 %, sur le chemin et hors du chemin, qu'aucun enrichissement des données ne saurait effacer. Sur un parcours plus long, le clone quitte bien plus souvent la trajectoire de l'expert ; l'exercice :exref:`ex_imitation-dagger-s-budget` examine l'évolution de ces deux parts de perte sur le lac $8 \times 8$.

<!--en:d28756ab-->
![Où va le clone de cette section sur le lac calme. Les flèches bleues indiquent le chemin en six déplacements de l'expert. Chaque case affiche la probabilité que le clone déployé, qui échantillonne ses actions et s'écarte de l'expert avec probabilité $\varepsilon = 0.18$ sur les états de l'expert, pénètre dans la case avant la limite de 100 pas ; une teinte plus foncée signale une visite plus fréquente. Les flèches tiretées représentent les sorties du clone hors du chemin vers des cases sans données où il agit uniformément : de 0 vers 1, et de 9 ou 14 vers 10. Le clone atteint le but avec probabilité $0.66$ ; les trous bordant le chemin, 5 et 12, absorbent l'essentiel du reste.](../img/mdl-rl-compounding-error.svg)

<!--en:1c571f9c-->
## Collecte interactive de données

<!--en:a81a5e9e-->
### Agrégation de jeux de données

<!--en:fa9487b6-->
Davantage de démonstrations ne peuvent pas corriger ce décalage, car l'expert ne visite jamais les cases où le clone se trompe. L'apprenant doit les visiter lui-même, et l'expert doit les étiqueter. C'est ce que fait *DAgger*, abréviation d'*agrégation de jeux de données* (dataset aggregation) :cite:`Ross.Gordon.Bagnell.2011` : il exécute l'apprenant courant, demande à l'expert quelle action il aurait choisie dans chaque état visité par l'apprenant, ajoute ces paires au jeu de données et réajuste le modèle (:numref:`fig_rl_dagger_loop`). Le modèle, la perte, l'optimiseur et la règle d'arrêt restent inchangés ; seules les données changent.

<!--en:71585537-->
![Un tour de DAgger. L'apprenant choisit les états et l'expert fournit les étiquettes : l'apprenant est exécuté, l'expert indique l'action qu'il prendrait dans chaque état visité par l'apprenant, et ces paires rejoignent le jeu de données sur lequel l'apprenant est réajusté. Le premier jeu de données est constitué des propres démonstrations de l'expert.](../img/mdl-rl-dagger-loop.svg)

<!--en:5d92c5f0-->
La fonction `relabel` déploie l'apprenant avec `act`, en échantillonnant comme lors du déploiement, et étiquette ses états avec les actions de l'expert :

<!--en:4d3d38e4-->
La fonction `dagger` part des trois démonstrations, exécute quatre tours de dix épisodes de l'apprenant chacun, réajuste le modèle avec `clone` après chaque tour et évalue exactement chaque apprenant. La fonction `d2l.run_seeds` de la :numref:`sec_utils` l'exécute sur dix graines aléatoires et empile les résultats :

<!--en:96c9c87f-->
Le tour 0 correspond au clonage de comportement, à 0,66. Chaque tour ajoute environ 65 étiquettes, la plupart sur les six états du chemin, et de temps à autre sur une case hors du chemin. En quatre tours, soit quelques centaines d'étiquettes, la médiane sur dix graines atteint entre 0,70 et 0,735 selon le tirage des dix graines, au niveau ou au voisinage du score de 0,735 d'un apprenant présentant l'erreur du clone sur chaque case ; pour chaque graine, l'apprenant du quatrième tour surpasse le clonage de comportement. Le clonage de comportement, quel que soit le nombre d'étiquettes de l'expert, plafonne à 0,66. DAgger récupère la part de la perte issue des états hors du chemin. L'écart restant par rapport à l'expert provient de l'erreur d'ajustement de 18 % elle-même, à laquelle DAgger ne touche pas. Un apprenant tombe sur 0,735 exactement, et non approximativement : Adam divise le pas de chaque paramètre par l'amplitude de ses propres gradients, et le gradient d'une ligne étiquetée vaut son nombre d'étiquettes multiplié par un facteur commun à toutes les lignes étiquetées, si bien que chaque ligne étiquetée aboutit au même 0,818 quel que soit le nombre de fois où elle a été étiquetée. L'apprenant est donc entièrement déterminé par l'ensemble des cases portant une étiquette, et dès que chaque case qu'il atteint en possède une, il coïncide avec l'apprenant à 0,735.

<!--en:21049617-->
Les tours ne s'améliorent pas nécessairement de façon monotone. Pour certaines graines, un tour abaisse légèrement le taux de réussite, jusqu'à 0,649 au pire, et l'exercice :exref:`ex_imitation-dagger-guarantee` en identifie la cause. La garantie établie par :citet:`Ross.Gordon.Bagnell.2011` porte sur le meilleur apprenant de la séquence, ou sur un apprenant tiré au hasard dans celle-ci, et non sur le dernier. Elle suppose de nombreux tours de collecte de données, un apprenant à regret nul entraîné sur le jeu de données accumulé et, dans l'analyse originale, un mélange d'actions de l'expert et de l'apprenant lors de la collecte. Elle exige également que l'expert reste disponible à la demande pour étiqueter tous les états atteints par l'apprenant. Conserver les données de tous les tours précédents empêche la politique ajustée de ne dépendre que de ses trajectoires les plus récentes.

<!--en:eb460ec4-->
### Le réglage fin supervisé vu comme clonage de comportement

<!--en:c267efa5-->
Le MDP au niveau des jetons de la :numref:`sec_mdp` fait du réglage fin supervisé d'un modèle de langage un cas particulier du clonage de comportement. L'état est le contexte, à savoir l'*instruction générative* (prompt) suivie des jetons déjà écrits ; l'action est le jeton suivant ; la transition l'ajoute avec probabilité un ; et les réponses sélectionnées constituent les démonstrations de l'expert. L'entropie croisée du réglage fin correspond à la log-vraisemblance négative du clonage de comportement, sommée sur les jetons de chaque réponse. L'horizon $T$ est la longueur de la réponse, et $u$ mesure le coût d'un jeton erroné lorsque le modèle poursuit correctement ensuite : faible pour un mot inhabituel mais sans conséquence, élevé pour un chiffre faux au début d'un calcul sur lequel s'appuient toutes les étapes ultérieures. Au déploiement, le modèle échantillonne ses propres jetons et se conditionne sur eux, de sorte que ses contextes dérivent par rapport à ceux des réponses sélectionnées à mesure que la réponse s'allonge.

<!--en:f1db1044-->
Appliquer DAgger à un modèle de langage requiert un expert qui étiquette les propres préfixes du modèle : pour chaque contexte généré par l'élève, déterminer quel jeton doit suivre. Des humains ne peuvent pas accomplir cela pour des millions de préfixes, mais un modèle plus grand le peut. La distillation sous la politique courante (on-policy) entraîne un modèle élève sur ses propres échantillons, en prenant pour étiquettes les distributions du jeton suivant fournies par un modèle enseignant :cite:`Agarwal.Vieillard.Zhou.ea.2024` ; il s'agit de DAgger avec l'enseignant comme expert disponible à la demande. Le clonage de comportement constitue également la méthode de référence initiale en apprentissage par renforcement hors ligne, où seul un jeu de données fixe est disponible, et la :numref:`sec_offline` y compare les méthodes hors ligne.

<!--en:8db2ea81-->
Le clonage de comportement transforme les choix enregistrés d'un expert en une politique à l'aide d'un simple classifieur, et DAgger élimine la part de sa perte imputable aux états propres de l'apprenant en ne modifiant que les données. Tous deux nécessitent un expert : un expert qui fournit des démonstrations, et pour DAgger un expert disponible à la demande pour étiqueter tout ce que fait l'apprenant. Lorsqu'aucun expert n'est disponible, deux voies demeurent. Si les règles de l'environnement sont connues et différentiables, de bonnes actions peuvent s'en déduire par le calcul, ce que réalise la :numref:`sec_optimal_control` pour des états et des actions continus. Si les règles sont elles aussi inconnues, la mise à jour du clonage s'applique encore dès lors que le poids $w_i = 1$ est remplacé par un nombre mesurant la qualité du résultat obtenu par l'action. La :numref:`sec_policygradient` établit ce poids à partir de la récompense.

<!--en:30ac03ff-->
## Résumé

<!--en:8ef07467-->
Le clonage de comportement ajuste une politique $\pi_\theta(a \mid s)$ aux paires état-action d'un expert par entropie croisée, comme une régression softmax, sans nécessiter ni modèle de transition ni récompense ; chaque pas d'ajustement est un pas de gradient sur les log-probabilités affectées de poids unitaires. L'ajustement contrôle l'erreur de la politique sur la distribution d'états de l'expert, mais la politique déployée visite les états produits par ses propres actions. Une erreur par pas $\varepsilon$ sur les états de l'expert peut coûter jusqu'à $\varepsilon T(T+1)/2$ de retour sur $T$ pas, tandis que la même erreur sur les états propres de la politique coûte au plus $u \varepsilon T$ lorsqu'une erreur unique coûte au plus $u$. Sur le chemin en six coups du lac calme, davantage de données de l'expert ne peuvent pas modifier le clone, et le décalage vers des états que l'expert ne visite jamais représente environ un cinquième de sa perte. DAgger étiquette les propres états de l'apprenant avec les actions de l'expert et récupère cette part en ne changeant que les données.

<!--en:2294243a-->
## Exercices

<!--en:709f0dd5-->
1. **La chaîne sous forme analytique.** Dans l'expérience de la chaîne de la
   :numref:`subsec_il_error_bounds`, un imitateur est en désaccord avec l'expert
   indépendamment avec probabilité $\varepsilon$ à chaque pas
   $t = 1, \ldots, T$. L'imitateur cloné ne gagne la récompense du pas $t$ que
   s'il a été en accord à chaque pas jusqu'à $t$. L'imitateur capable de récupérer la gagne
   chaque fois qu'il est en accord au pas $t$.
    1. Établissez sous forme analytique le retour espéré $G(T)$ que l'imitateur cloné
       perd par rapport à l'expert, et montrez que l'imitateur capable de récupérer
       perd $\varepsilon T$. Comparez ces deux expressions aux valeurs affichées pour
       $\varepsilon = 0.01$ et $T = 64$.
    1. Développez $G(T)$ au second ordre en $\varepsilon$. Montrez que le
       terme du premier ordre est la borne $\varepsilon T(T+1)/2$ de la
       proposition, et déterminez le terme du second ordre. Qu'indique son signe
       quant à la position de la courbe du clone par rapport à la référence ? Pour
       $\varepsilon = 0.01$, jusqu'à quel horizon le terme du premier ordre reste-t-il
       à moins de 10 % de $G(T)$ ?
    1. Comment $G(T)$ croît-il dès lors que $\varepsilon T \gg 1$, et quelle condition
       sur $\varepsilon T$ le régime quadratique requiert-il par conséquent ?
       Calculez le rapport des deux pertes pour $\varepsilon = 0.01$ et
       $T = 64$, à l'extrémité droite du graphique, et comparez-le au rapport
       $(T+1)/2$ des deux courbes de référence.
   :exlabel:`ex_imitation-chain-closed-form`

<!--en:12ae6aa0-->
1. **Le réglage fin vu comme clonage de comportement.** La :numref:`subsec_il_sft` identifie
   le réglage fin supervisé d'un modèle de langage au clonage de comportement : le
   contexte est l'état, le jeton suivant est l'action et les réponses sélectionnées
   sont les démonstrations.
    1. La proposition de la :numref:`subsec_il_error_bounds` suppose le même
       taux d'erreur $\varepsilon$ à chaque pas. Un modèle affiné peut commettre des erreurs à
       un faible taux constant le long des réponses sélectionnées, mais à un taux qui
       croît avec la position le long de ses propres réponses. Expliquez pourquoi, et précisez
       quelle partie de la proposition décrit alors le modèle.
    1. Outre leur nombre, pourquoi des annotateurs humains constituent-ils une mauvaise source d'étiquettes DAgger
       pour un modèle de langage ? La distillation sous la politique courante étiquette chacun des préfixes
       de l'élève avec la distribution complète du jeton suivant fournie par l'enseignant plutôt
       qu'avec un seul jeton. Écrivez la perte correspondante et montrez qu'elle
       se réduit à la perte du clonage de comportement lorsque l'enseignant concentre toute sa
       probabilité sur un unique jeton.

<!--en:8caec13f-->
1. [code] **Démonstrations nécessaires à la couverture.** ● La cellule de couverture de la
   :numref:`subsec_il_distribution_shift` construit le lac glissant
   `mdp_ice` et sa politique optimale `pi_ice`. La probabilité qu'une
   politique déterministe `pi` atteigne le but est la masse au but après
   `visitation(mdp_ice, one_hot[pi])`.
    1. Pour chaque état non terminal $s$, calculez la probabilité de réussite de la
       politique qui suit `pi_ice` partout sauf en $s$, où elle prend l'action 0.
       Appelez $s$ critique si cet écart abaisse la probabilité de réussite à
       moins de la moitié de celle de `pi_ice`. Quels états sont critiques ?
    1. Soit $q_s$ la probabilité qu'un épisode de l'expert visite $s$.
       Calculez exactement $q_s$ à l'aide de l'argument `absorbing` de `visitation` :
       rendez $s$ absorbant et lisez la masse en $s$ après 100 pas. Quel
       état non terminal vérifie $q_s = 0$, et qu'est-ce que cela implique quelle que soit
       la quantité de données de l'expert ? Quelle est la probabilité qu'un jeu de données de trois épisodes
       ne visite jamais l'état 13 ?
    1. En traitant les états critiques comme indépendants, prédisez à partir de leurs $q_s$
       la probabilité que $n \in \{1, 3, 10\}$ épisodes de l'expert laissent au moins un
       état critique sans démonstration, et comparez cette prédiction aux
       taux affichés par la cellule. La prédiction est-elle trop haute ou trop basse,
       et qu'est-ce que cela indique sur les visites des différents états critiques ?
   :exlabel:`ex_imitation-demonstrations-coverage`

<!--en:9e1e5755-->
1. [code] **DAgger sur un chemin plus long.** ● Sur le lac calme $4 \times 4$,
   le décalage de distribution explique environ un cinquième de la perte du clone. Répétez
   l'expérience sur le lac calme $8 \times 8$,
   `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=False)`, dont le
   chemin optimal comporte 14 coups : reconstruisez `env`, `mdp`, `pi_star`, `demo_s`
   et `demo_a`, puis réexécutez les cellules de cette section.
    1. Calculez la probabilité de réussite du clone par échantillonnage, la probabilité
       qu'il quitte le chemin de l'expert et la probabilité de réussite d'un
       apprenant ayant l'erreur du clone sur chaque case. Quelle part de la
       perte du clone survient après qu'il a quitté le chemin, et quelle part
       des étiquettes hors du chemin peuvent-elles récupérer ? Pourquoi la première croît-elle avec la
       longueur du chemin alors que la seconde n'augmente pas ?
    1. Exécutez DAgger sur dix graines et tracez le taux de réussite en fonction du nombre
       de requêtes à l'expert, aux côtés du clonage de comportement sur au moins autant
       d'étiquettes de l'expert.
    1. Une politique tabulaire nécessite au plus une étiquette par état. Comptez les états
       distincts étiquetés par DAgger après chaque tour, et estimez combien
       de requêtes lui suffiraient s'il n'interrogeait l'expert que sur les états dépourvus
       d'étiquette.
   :exlabel:`ex_imitation-dagger-s-budget`

<!--en:2a7f3bd8-->
1. **La garantie de DAgger.** ● Dans l'analyse proposée par
   :citet:`Ross.Gordon.Bagnell.2011`, la politique de collecte de données $\pi_i$ de
   l'itération $i$ choisit l'action de l'expert avec probabilité $\beta_i$ à
   chaque pas, et celle de l'apprenant courant $\hat\pi_i$ sinon.
   L'apprenant suivant $\hat\pi_{i+1}$ minimise la perte sur les données agrégées
   des itérations $1, \ldots, i$, comme le fait le réajustement avec `clone`. Notons
   $d_\pi = \frac{1}{T}\sum_{t=1}^T d^\pi_t$ la distribution moyenne d'états
   de $\pi$, soit $c(s, \pi) \in [0, c_{\max}]$ une
   perte de classification de $\pi$ en $s$, telle que
   $\mathbf{1}(\pi(s) \neq \pi^*(s))$, et posons
   $c_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}[c(s, \pi)]$.
    1. Montrez que $\|d_{\pi_i} - d_{\hat\pi_i}\|_1 \leq 2\min(1, T\beta_i)$.
    1. Soit $\varepsilon_N = \min_\pi \frac{1}{N}\sum_{i=1}^N c_i(\pi)$ la
       perte de la meilleure politique a posteriori, et supposons que les
       apprenants aient un regret moyen d'au plus $\delta_N$ :
       $$\frac{1}{N}\sum_{i=1}^N c_i(\hat\pi_i) - \varepsilon_N \leq \delta_N.$$
       Montrez qu'au moins un apprenant $\hat\pi_j$ de la séquence vérifie
       $$\mathbb{E}_{s \sim d_{\hat\pi_j}}[c(s, \hat\pi_j)] \leq \varepsilon_N + \delta_N + \frac{2c_{\max}}{N}\sum_{i=1}^N \min(1, T\beta_i).$$
       La démonstration du théorème 4.1 de l'article établit cette borne avant de
       simplifier la dernière somme.
    1. La boucle de la :numref:`subsec_il_dagger` utilise $\beta_1 = 1$ et
       $\beta_i = 0$ pour $i \geq 2$. Spécialisez la borne à ce programme
       et à la perte 0-1, puis combinez-la avec la partie (ii) de la proposition
       de la :numref:`subsec_il_error_bounds`. Comment $N$ doit-il croître avec $T$ pour que le
       terme indépendant de $\varepsilon_N$ et de $\delta_N$ reste
       borné ?
    1. Pour certaines graines de l'exécution affichée, l'apprenant du premier tour est
       moins bon que le clonage de comportement. Montrez qu'étiqueter uniquement l'état 1 abaisse
       le taux de réussite exact du clone sur le lac calme, et expliquez cette baisse à partir
       de l'action de l'expert à l'état 1 et des lignes de l'apprenant aux états
       1 et 2 avant et après l'ajout de l'étiquette. Qu'exigerait l'identification du meilleur
       apprenant d'une séquence ?
   :exlabel:`ex_imitation-dagger-guarantee`

<!--en:0804f968-->
1. **Les récompenses derrière les démonstrations.** ● Le chapitre a appris à partir des actions
   de l'expert. L'*apprentissage par renforcement inverse* infère au contraire une récompense pour
   laquelle les démonstrations sont optimales, puis planifie avec cette récompense.
    1. Par l'argument télescopique de la :numref:`subsec_vi_shaping`, tout
       façonnage fondé sur un potentiel $\tilde r(s, a, s') = r(s, a) + \gamma
       \Phi(s') - \Phi(s)$ de $r$ vérifiant $\Phi = 0$ aux états terminaux préserve
       l'optimalité de l'expert. Montrez que la récompense nulle rend elle aussi l'expert
       optimal. Qu'impliquent ces deux faits quant à la reconstruction de $r$ à partir de
       démonstrations ?
    1. L'apprentissage par renforcement inverse à entropie maximale
       :cite:`Ziebart.Maas.Bagnell.ea.2008` modélise les trajectoires d'une
       tâche épisodique déterministe à état initial fixe selon
       $P_\theta(\tau) \propto \exp\big(\sum_t r_\theta(s_t, a_t)\big)$ sur l'ensemble
       des trajectoires réalisables, et ajuste $\theta$ en maximisant la
       vraisemblance des démonstrations. Pourquoi ce critère rejette-t-il la
       récompense nulle pour un expert qui atteint le but ? Supposons que toute
       trajectoire réalisable se termine en un état terminal. Pourquoi ce critère
       ne peut-il alors pas distinguer $r$ de son façonnage avec $\gamma = 1$, et
       quelle étape de votre raisonnement tombe en défaut pour des trajectoires interrompues par une
       limite de temps ?

<!--en:98c64ec1-->
[Discussions](https://d2l.discourse.group/t/36796)

<!--en:2c4e9eab-->
Apprendre à partir de démonstrations<br>**clonage de comportement · décalage de covariables et de distribution · erreur cumulative quadratique · DAgger · réglage fin supervisé et distillation**

<!--en:61882b83-->
::: {.slide title="Pourquoi un clone exact à 82 % ne réussit que 66 % des épisodes"}

<!--en:b0445376-->
[Motivation et modèle mental]{.kicker}

<!--en:7466c255-->
- **ALVINN de Pomerleau (1989) :** le conducteur humain restant bien au centre de la chaussée, les démonstrations filmées ne contenaient aucun exemple de retour depuis le bas-côté.

<!--en:a1707bed-->
- **Banc d'essai FrozenLake calme :** un clone accordant la probabilité $0.818$ à $\pi^*$ sur les états démontrés ne réussit que **$66.0\%$** des épisodes, qu'il ait été entraîné sur $3$ ou sur $1{,}000$ épisodes d'expert.

<!--en:047aee1b-->
::: {.slide title="Enregistrer des démonstrations d'expert sur glace calme"}

<!--en:d3bf98f8-->
[Réduction à la classification supervisée]{.kicker}

<!--en:81a21615-->
Une **démonstration** est une trajectoire d'expert $(s_0, a_0^*, s_1, a_1^*, \ldots)$ ; le **clonage de comportement** écarte récompenses et dynamique pour ne retenir que les paires $(s_i, a_i^*)$ :

<!--en:51722905-->
- **Couloir étroit dans l'espace d'états :** sur la glace calme, chaque épisode de l'expert emprunte exactement la même trajectoire de 6 cases $[0, 4, 8, 9, 13, 14]$ (*bas, bas, droite, bas, droite, droite*), laissant les cases gelées $1, 2, 3, 6, 10$ totalement inexplorées.

<!--en:76e8cf7b-->
::: {.slide title="Le conteneur de politique différentiable" only="pytorch"}

<!--en:360bda5c-->
[Régression softmax sur les préférences état-action]{.kicker}

<!--en:1a87b3e6-->
`Policy` associe un modèle de scores neuronal ou tabulaire à un optimiseur Adam et calcule $\log \pi_\theta(a \mid s)$ via `log_softmax` :

<!--en:b9e2573c-->
- **Spécialisation tabulaire (`Policy.tabular`) :** utilise une table de plongement $16 \times 4$ initialisée à zéro contenant les préférences $\theta_{s,a}$, de sorte que $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ démarre uniformément à $1/4$.

<!--en:4794fdbe-->
::: {.slide title="Le conteneur de politique différentiable" only="jax"}

<!--en:360bda5c-2-->
[Régression softmax sur les préférences état-action]{.kicker}

<!--en:1a87b3e6-2-->
`Policy` associe un modèle de scores neuronal ou tabulaire à un optimiseur Adam et calcule $\log \pi_\theta(a \mid s)$ via `log_softmax` :

<!--en:b9e2573c-2-->
- **Spécialisation tabulaire (`Policy.tabular`) :** utilise une table de plongement $16 \times 4$ initialisée à zéro contenant les préférences $\theta_{s,a}$, de sorte que $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ démarre uniformément à $1/4$.

<!--en:06b636c4-->
::: {.slide title="Pas de montée sur la log-vraisemblance pondérée"}

<!--en:cbdfc1b3-->
[La primitive commune d'optimisation de politique]{.kicker}

<!--en:628ece46-->
Tant le clonage de comportement que les méthodes à gradient de politique (§{sec_policygradient} – §{sec_deeprl}) appellent `policy_step` pour effectuer un pas de montée sur $\frac{1}{n}\sum_{i=1}^n w_i \log \pi_\theta(a_i \mid s_i)$ :

<!--en:2ef2cb89-->
- **Poids unitaires pour le clonage :** le clonage de comportement passe $w_i = 1$ pour chaque paire démontrée, minimisant ainsi la perte d'entropie croisée multiclasse usuelle.

<!--en:d99fd3c9-->
::: {.slide title="Ajuster le clone jusqu'à un taux de désaccord fixé"}

<!--en:75dd128a-->
[Contrôler l'erreur de classification sur le jeu d'entraînement]{.kicker}

<!--en:963d33d3-->
Pour représenter l'imperfection des classifieurs réels (capacité bornée, confusion de caractéristiques ou étiquettes humaines bruitées), `clone` s'arrête dès que le taux moyen de désaccord à l'entraînement passe sous $\varepsilon = 0.20$ :

<!--en:77dca41a-->
- **Lignes démontrées face aux lignes non démontrées :** quatorze pas d'Adam portent chaque case démontrée (telle que $s = 9$) à $\pi_{\textrm{bc}}(a^* \mid s) = 0.818$ ($\varepsilon = 0.182$), tandis que la case non démontrée $s = 10$ ne reçoit aucun gradient et reste uniforme ($0.250$, en désaccord avec $\pi^*$ $3/4$ du temps).

<!--en:28e0cd74-->
::: {.slide title="Propagation exacte de la distribution de visite des états"}

<!--en:ac0cee2b-->
[Évaluer les politiques sans bruit d'échantillonnage]{.kicker}

<!--en:f13559ca-->
- **Probabilité exacte de réussite à 100 pas :** rendre absorbants les trous terminaux et le but dans $P_\pi$ garantit que $d_{100}^\pi(\textrm{goal})$ est égal au taux exact de réussite en 100 pas.

<!--en:427a392f-->
::: {.slide title="Déploiement glouton face au déploiement par échantillonnage"}

<!--en:31ed7e26-->
[Mesurer le taux de réussite au déploiement]{.kicker}

<!--en:74721f19-->
Déployer le clone ajusté soit de manière gloutonne ($\mathrm{argmax}_a \pi_{\textrm{bc}}(a \mid s)$), soit par échantillonnage ($a_t \sim \pi_{\textrm{bc}}(\cdot \mid s)$, comme lorsqu'un modèle de langage échantillonne des jetons) fait apparaître une chute de $34$ points de pourcentage :

<!--en:cf2ae308-->
- **Pourquoi le déploiement glouton réussit à $100\%$ :** sur chaque case du parcours en 6 déplacements, l'action de l'expert conserve la plus forte probabilité ($0.818 > 0.061$), de sorte que `argmax` reste indéfiniment dans le couloir.

<!--en:3c8ae140-->
- **Pourquoi l'échantillonnage tombe à $66.0\%$ :** une erreur ($\varepsilon = 0.182$ par pas) n'est fatale immédiatement qu'au voisinage des trous 5 et 12 ; ailleurs, l'agent heurte un bord, revient sur le parcours ou dévie vers les cases 1 et 10, dont les lignes sont uniformes en $1/4$.

<!--en:f3ee12e5-->
::: {.slide title="Diagnostiquer le décalage de distribution induit par la politique"}

<!--en:efb18f6b-->
[Pourquoi davantage de données d'expert ne suffit pas]{.kicker}

<!--en:6a6e8950-->
Comparer le taux de désaccord du clone $1 - \pi_{\textrm{bc}}(\pi^*(s) \mid s)$ sur trois distributions d'états prouve que la dégradation relève du **décalage de distribution** et non du surapprentissage :

<!--en:24ccee18-->
- **Écart de généralisation nul sur $d^{\pi^*}$ :** le clone se trompe à $18.2\%$ sur ses 18 paires d'entraînement et à $18.2\%$ sur 100 nouveaux épisodes d'expert ; cloner 1, 10 ou 100 épisodes d'expert produit donc exactement la même table à $66.0\%$.

<!--en:cd800605-->
- **Erreur accrue sur $d^{\pi_{\textrm{bc}}}$ :** pondérée par sa propre fréquence de visite, l'erreur du clone bondit à **$21.6\%$** car ses propres fautes l'entraînent dans des cases inexplorées où son taux d'erreur atteint $75\%$.

<!--en:d5c52488-->
::: {.slide title="Décalage de distribution face au défaut de couverture"}

<!--en:49105e94-->
[Deux carences de données bien distinctes]{.kicker}

<!--en:5a76f01c-->
Sur la glace *glissante*, l'expert dérape lui-même vers différentes cases d'un épisode à l'autre, ce qui permet d'opposer le défaut de couverture à échantillon fini au décalage de distribution :

<!--en:a70a6879-->
- **Le défaut de couverture disparaît avec $n$ :** sur glace glissante, $1$ épisode d'expert manque des cases critiques $32.0\%$ du temps, $3$ épisodes échouent $1.5\%$ du temps, et $10$ épisodes couvrent intégralement les états accessibles à l'expert ($0.0\%$ d'échecs).

<!--en:6dbbf56d-->
- **Le décalage de distribution persiste pour tout $n$ :** même avec une infinité de données d'expert ($n \to \infty$), les états hors du support de l'expert ($d^{\pi^*}(s) = 0$) ne reçoivent jamais d'étiquette.

<!--en:a36a2b43-->
::: {.slide title="Le théorème d'accumulation des erreurs"}

<!--en:4d30d636-->
[Croissance quadratique face à la croissance linéaire avec l'horizon]{.kicker}

<!--en:a3cd7cc3-->
- **$O(\varepsilon T^2)$ sous clonage de comportement :** la première erreur commise au pas $t$ peut coûter jusqu'aux $T - t + 1$ pas restants.

<!--en:4e8282e0-->
- **$O(u\varepsilon T)$ par télescopage hybride :** deux politiques hybrides consécutives $\pi_{k-1}, \pi_k$ ne diffèrent qu'au pas $k$ sur $d_k^{\hat{\pi}}$, perdant au plus $u\varepsilon$ par pas.

<!--en:cd2d5070-->
::: {.slide title="Croissance quadratique ou linéaire de l'erreur sur une chaîne à 64 pas"}

<!--en:5e8f4a2f-->
[Visualiser la pénalité d'horizon]{.kicker}

<!--en:92fecc07-->
Sur une chaîne de $T$ pas (où l'expert gagne $1$ par pas et les imitateurs se trompent au taux $\varepsilon = 0.01$), le clonage diverge nettement d'une politique capable de récupération ($u = 1$) :

<!--en:4757eb80-->
- **Imitateur cloné :** reçoit la récompense du pas $t$ avec probabilité $(1-\varepsilon)^t$, perdant **$17.03$** récompenses en $T = 64$ (suivant de près $\varepsilon T(T+1)/2 = 20.80$).

<!--en:92243490-->
- **Imitateur avec récupération :** réintègre le chemin après une pénalité de 1 pas ($u = 1$), perdant exactement $\varepsilon T = \mathbf{0.64}$ récompense, soit une **réduction d'un facteur $27\times$**.

<!--en:3b9b41e8-->
::: {.slide title="Où le clone s'égare sur FrozenLake calme"}

<!--en:c28ab8f7-->
[Carte des fréquences de visite des états]{.kicker}

<!--en:a036ea11-->
Suivre les probabilités de visite des 16 cases par le clone déployé révèle exactement les points par lesquels il quitte le couloir en 6 déplacements de l'expert :

<!--en:73de3916-->
- **Trois sorties hors du chemin (flèches tiretées) :** le clone quitte la trajectoire bleue de l'expert dans **$17.2\%$** des épisodes, en allant à droite de la case 0 vers la case 1, ou vers le haut ou la droite depuis les cases 9 et 14 vers la case 10.

<!--en:0b819fe4-->
- **Errance sans étiquettes :** une fois arrivé en case 1 ou 10, le clone agit uniformément au hasard ($1/4$ par direction) et finit souvent dans les trous 5, 7 et 11.

<!--en:e68e0353-->
::: {.slide title="Décomposer la chute de performance de 34 points du clone"}

<!--en:ccc6dce7-->
[Erreur d'ajustement sur le chemin face au décalage hors du chemin]{.kicker}

<!--en:8e9c777e-->
Rendre absorbantes les cases hors du chemin partage la perte de $34.0$ points du clone ($1.000 \to 0.660$) entre erreurs commises sur le chemin et décalage de distribution hors du chemin :

<!--en:7f04a97f-->
- **Chutes directes depuis le chemin ($23.6$ points) :** parmi les $82.8\%$ d'épisodes qui ne quittent jamais le chemin, le clone atteint le but $71.5\%$ du temps ($0.828 \times 0.285 = 0.236$ perdu dans les trous adjacents 5 et 12).

<!--en:dbde9acd-->
- **Échecs hors du chemin ($10.4$ points) :** parmi les $17.2\%$ d'épisodes qui sortent du chemin, seuls $39.4\%$ récupèrent ($0.172 \times 0.606 = 0.104$ perdu) ; étiqueter toutes les cases hors du chemin avec la même erreur résiduelle de $18.2\%$ remonte la réussite globale de **$0.660$ à $0.735$**.

<!--en:4cf2d70b-->
::: {.slide title="DAgger : agrégation de jeux de données"}

<!--en:26b4af2b-->
[Collecter les états de l'apprenant et les étiquettes de l'expert]{.kicker}

<!--en:f910b1f9-->
- **Réétiquetage interactif (Ross et al., 2011) :** dérouler l'apprenant courant $\hat{\pi}_k$ et interroger l'expert $\pi^*$ sur les états effectivement visités par l'apprenant.

<!--en:be67064f-->
- **Agrégation de tous les tours :** ajouter les paires réétiquetées à $\mathcal{D}_k = \mathcal{D}_{k-1} \cup \mathcal{D}_{\textrm{new}}$ et réajuster $\hat{\pi}_{k+1}$ afin de ne jamais oublier les états antérieurs.

<!--en:d985e8e8-->
::: {.slide title="Quatre tours de DAgger récupèrent la perte hors chemin"}

<!--en:fbcd4abc-->
[Convergence empirique vers le plafond de couverture complète]{.kicker}

<!--en:2def91f0-->
L'exécution de 4 tours de DAgger (10 épisodes de l'apprenant par tour sur 10 graines) comble l'écart lié au décalage de distribution, faisant passer le score de $0.660$ au plafond de couverture complète de $0.735$ :

<!--en:90efa0ec-->
- **Pourquoi DAgger atteint $0.735$ et s'y arrête :** une fois que l'apprenant visite les cases 1, 2, 3, 6 et 10 et y reçoit les étiquettes de l'expert, chaque état accessible présente $\varepsilon = 0.182$ ; l'écart restant ($0.735$ face à $1.000$) correspond à l'erreur par pas $\varepsilon$ du classifieur.

<!--en:a02cd973-->
::: {.slide title="Réglage fin supervisé et distillation sous la politique courante"}

<!--en:ef2970b1-->
[Apprentissage par imitation dans les grands modèles de langage]{.kicker}

<!--en:b8f3919f-->
Dans le MDP au niveau des jetons de §{sec_mdp}, les étapes classiques de post-entraînement des grands modèles de langage correspondent directement au clonage de comportement et à DAgger :

<!--en:caa2f926-->
| Concept d'apprentissage par imitation | Équivalent en post-entraînement des modèles de langage |

<!--en:450f4710-->
| **État $s_t$ et action $a_t$** | Instruction plus préfixe généré $(x, y_{<t})$ et jeton suivant $y_t$ |

<!--en:44572b2c-->
| **Clonage de comportement sur $\mathcal{D}^*$** | **Réglage fin supervisé (SFT) :** entropie croisée sur des réponses d'experts sélectionnées |

<!--en:ec50c1a1-->
| **Décalage de distribution au déploiement** | Biais d'exposition autorégressif lorsque le modèle se conditionne sur ses propres jetons échantillonnés |

<!--en:59ef564c-->
| **Coût de récupération $u$ face à l'horizon $T$** | $u$ est faible pour un synonyme stylistique, mais $u \approx T - t$ pour une erreur de signe précoce en arithmétique |

<!--en:971925b9-->
| **DAgger avec expert interactif** | **Distillation sous la politique courante :** l'élève déroule des préfixes $y_{<t} \sim \pi_\theta$, l'enseignant fournit les étiquettes $\pi^*(\cdot \mid x, y_{<t})$ |

<!--en:2c49e808-->
::: {.slide title="Vérification des acquis : apprentissage par imitation et DAgger"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:7a1a4355-->
Vérifier la maîtrise du décalage de distribution, de la composition des erreurs et de DAgger :

<!--en:2ca377af-->
1. **Passage à l'échelle des données :** sur FrozenLake calme, pourquoi l'augmentation du jeu de données de clonage de comportement de $3$ épisodes d'expert à $1{,}000$ épisodes d'expert laisse-t-elle le taux de réussite du clone par échantillonnage strictement inchangé à $0.660$ ?

<!--en:5eb90420-->
2. **Borne quadratique ou linéaire :** sous quelle condition de tâche la partie (ii) de la proposition sur l'accumulation des erreurs ($u\,\varepsilon\,T$) retombe-t-elle sur le taux quadratique $O(\varepsilon\,T^2)$, même lorsque $\varepsilon$ est petit sur $d_t^{\hat{\pi}}$ ?

<!--en:1bf2b8bd-->
3. **Combler l'écart restant :** après 4 tours de DAgger sur FrozenLake calme, le taux de réussite de l'apprenant sature à $0.735$. Que faut-il modifier pour pousser ce taux de réussite de $0.735$ vers $1.000$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:6235286f-->
1. Sur une glace calme déterministe, l'expert suit exactement le même chemin de 6 cases à chaque épisode ; ajouter $1{,}000$ épisodes ne fait que répéter ces 6 paires sans jamais étiqueter les cases hors chemin $1, 2, 3, 6, 10$.

<!--en:4a68f0ae-->
2. Lorsqu'une seule erreur est fatale ou irrécupérable (comme tomber dans un trou), le coût de récupération en un pas $u$ égale l'horizon restant $\approx T - t$, ce qui donne $u\,\varepsilon\,T = \Theta(\varepsilon\,T^2)$.

<!--en:325b514d-->
3. Il faut réduire l'erreur d'ajustement par pas $\varepsilon$ du classifieur en dessous de $0.182$ (p. ex. en entraînant pendant davantage de pas ou en déployant de manière gloutonne) ; DAgger élimine uniquement le décalage de distribution, pas l'erreur de classification de base $\varepsilon$.

<!--en:0e99ede7-->
::: {.slide title="Résumé : méthodes d'apprentissage par imitation"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:0d3fd178-->
| Méthode / Régime | Distribution d'entraînement | Manque à gagner en retour espéré et propriétés clés |

<!--en:c1c97352-->
| **Clonage de comportement (BC)** | États de l'expert $s \sim d_t^{\pi^*}$ | $\leq \varepsilon T(T+1)/2 = O(\varepsilon T^2)$ ; aucune interaction avec l'environnement ni récompense requise |

<!--en:e889f802-->
| **Déploiement glouton du BC** | États de l'expert $s \sim d_t^{\pi^*}$ | Réussit sur les tâches déterministes si $\mathrm{argmax}_a \hat{\pi}(a \mid s) = \pi^*(s)$ le long du chemin |

<!--en:6cf19062-->
| **DAgger** | États agrégés de l'apprenant $s \sim d_t^{\hat{\pi}_k}$ | $\leq u\,\varepsilon\,T = O(u\varepsilon T)$ pour les tâches récupérables ; nécessite un expert interactif à la demande |

<!--en:a6815f37-->
| **SFT des modèles de langage** | Préfixes humains ou enseignants sélectionnés | Souffre d'un biais d'exposition sur les longues chaînes de raisonnement lorsque les erreurs décalent le contexte |

<!--en:ce713421-->
| **Distillation sous la politique courante** | Préfixes de l'élève réétiquetés par l'enseignant | Implémente DAgger pour les LLM à l'aide des logits de l'enseignant $\pi^*(\cdot \mid x, y_{<t})$ |

<!--en:4da0c222-->
**À suivre (§{sec_optimal_control} Commande optimale et §{sec_policygradient} Gradient de politique) :** lorsqu'aucun expert n'est disponible pour l'imitation, on peut soit différentier directement à travers une physique continue connue $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ par LQR, iLQR et MPC (§{sec_optimal_control}), soit optimiser une politique paramétrée $\pi_\theta(a \mid s)$ à partir de récompenses scalaires échantillonnées grâce au gradient de politique par fonction de score (§{sec_policygradient}).
