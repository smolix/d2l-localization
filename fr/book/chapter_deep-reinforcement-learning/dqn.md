<!--en:b311d0df-->
# Réseaux Q profonds

<!--en:128e2fcd-->
Dans la :numref:`sec_qlearning`, un agent apprenait une table de valeurs d'action une transition à la fois, à partir de transitions pouvant provenir de n'importe quel comportement. Dans la :numref:`sec_deeprl`, nous avons remplacé une table de politique par un réseau et l'avons entraîné sur CartPole. Faire de même pour le Q-learning ressemble à une modification d'une seule ligne : laisser un réseau produire les deux valeurs d'action et conserver la règle de mise à jour. Pour le gradient de politique, cette substitution ne coûtait rien, car rien dans son établissement n'exploitait la structure tabulaire. Pour le Q-learning, en revanche, la table figure à l'intérieur même de la cible, $r + \gamma \max_{a'} Q(s', a')$. Dès que la table devient un réseau, chaque mise à jour déplace la cible en même temps que la prédiction, un seul pas modifie les valeurs d'états jamais visités, et l'argument de contraction qui assurait la convergence de la méthode tabulaire ne s'applique plus. Un réseau peut-il conserver cette liberté qu'avait la table d'apprendre à partir de n'importe quelle transition ?

<!--en:c4c3377b-->
En 2013, une équipe de DeepMind a réussi cette transposition : un réseau a appris à jouer à sept jeux Atari directement à partir des pixels de l'écran, en s'entraînant sur une mémoire de transitions passées :cite:`mnih2013playing`. Ils l'ont baptisé réseau Q profond (Deep Q-Network, DQN). En 2015, ce même réseau et ces mêmes hyperparamètres, désormais munis d'une copie figée du réseau servant à calculer les cibles, jouaient à 49 jeux, égalant ou surpassant un joueur humain sur plus de la moitié d'entre eux :cite:`mnih2015human`. Les deux mécanismes qui assuraient sa stabilité, le tampon de transitions et la copie figée, font depuis partie de presque toutes les méthodes profondes hors politique. Ils offrent en outre à l'agent ce que les sections précédentes ne permettaient pas : l'acteur-critique n'utilisait chaque lot qu'une seule fois et PPO sur quelques époques, tandis que DQN s'entraîne maintes et maintes fois sur chaque transition stockée.

<!--en:d6dac93a-->
Nous montrons d'abord pourquoi la substitution naïve peut échouer, sur un exemple à sept états dont les poids croissent sans borne en l'absence même de tout bruit d'échantillonnage. Nous construisons ensuite DQN sur CartPole, retirons la copie figée pour observer ce qu'elle empêche, et terminons par le biais qu'engendre le maximum dans la cible ainsi qu'une légère modification qui le réduit. La :numref:`sec_regularized` avait remplacé ce maximum par un maximum adouci ; ici, il demeure exact.

<!--en:d4e4bda9-->
Nous reprenons CartPole avec un facteur d'actualisation de $0.99$, mais exprimons le budget d'entraînement en pas d'environnement, fixés à $50{,}000$, car la durée des épisodes évolue à mesure que la politique progresse. L'agent effectue un pas de gradient tous les deux pas d'environnement, sur un mini-lot de 128 transitions stockées. Son réseau Q envoie un état à travers deux couches cachées de 128 unités vers une valeur par action, et l'action gloutonne est donnée par l'argmax. L'exploration est $\epsilon$-gloutonne, avec $\epsilon$ décroissant linéairement de 1 à 0,05 au cours des 10 000 premiers pas, selon la fonction `linear_schedule` de la :numref:`sec_qlearning`. La fonction `make_env` construit l'environnement, dont l'argument optionnel `copies` propose chaque action en plusieurs exemplaires (il servira lors de la dernière expérience de la section et vaut 1 jusque-là).

<!--en:951d39c8-->
Ensuite, `make_qnet(seed, copies=1)` construit un MLP à deux couches cachées initialisé avec une graine fixe, qui envoie l'état de dimension 4 de CartPole sur $2 \times \text{copies}$ valeurs d'action :

<!--en:fda610a6-->
Les couches du réseau Q sont des `d2l.Linear`, dont l'initialisation uniforme est décrite à la :numref:`sec_deeprl`. Avec l'initialisation par défaut de Flax, ce DQN résolvait CartPole sur moins de graines lors de nos essais.

<!--en:61874785-->
## Sources d'instabilité

<!--en:1c0358b2-->
### La mise à jour par semi-gradient

<!--en:aebed964-->
Remplaçons la table de la :numref:`sec_qlearning` par un réseau $Q_w$ de paramètres $w$ : la règle de mise à jour reste un pas de semi-gradient vers la cible obtenue par bootstrapping. Échantillonnons une transition $(s, a, r, s')$, formons la cible

<!--en:a77af6e1-->
maintenons $y$ fixe et effectuons un pas d'optimiseur rapprochant $Q_w(s, a)$ de $y$. L'indicatrice supprime le terme de bootstrapping lorsque $s'$ met fin à l'épisode. Pris isolément, chaque pas est un pas de régression ordinaire vers un nombre fixé. La suite de ces pas ne constitue cependant la descente d'aucune fonction objectif fixe, car ce nombre se déplace avec $w$, comme l'observait déjà la :numref:`sec_deeprl` pour toute cible issue d'un bootstrapping. Une perte qui diminue indique donc que le réseau s'ajuste à ses cibles courantes, et non que ces cibles sont exactes.

<!--en:c48b5ef8-->
Pour une table, la mise à jour en espérance est un pas amorti d'itération sur les valeurs, et l'opérateur de Bellman est une contraction (:numref:`sec_valueiter`) : il réduit la plus grande erreur sur tous les états d'un facteur $\gamma$. Un réseau ne pouvant pas représenter toute fonction issue de l'opérateur de Bellman, chaque régression renvoie la fonction de sa classe la plus proche des cibles. Cette proximité est mesurée au sens des moindres carrés sur les données d'entraînement, où l'erreur en un état pèse proportionnellement à sa fréquence de visite ; pour des caractéristiques linéaires, cet ajustement est une projection. L'opérateur de Bellman contracte l'erreur maximale, tandis que l'ajustement réduit une erreur moyenne pondérée par les visites. Ces deux normes ne coïncident pas : un ajustement réduisant l'erreur pondérée peut accroître l'erreur en un état rarement visité, erreur que la mise à jour de Bellman suivante répercute dans les cibles des états qui y mènent. Lorsque les données proviennent de la politique évaluée elle-même, les deux mesures s'accordent suffisamment pour que des caractéristiques linéaires convergent :cite:`Tsitsiklis.VanRoy.1997`. Avec des données issues d'une autre politique, même des caractéristiques linéaires peuvent diverger.

<!--en:1f9d0f60-->
### Données corrélées et cibles mouvantes

<!--en:069d56a1-->
En pratique, deux couplages rendent le cas neuronal bien plus délicat que le cas tabulaire. Le premier réside dans les données. Les transitions consécutives d'un même épisode sont quasi identiques, puisque le chariot et le pendule ne bougent que très peu d'un pas au suivant ; s'entraîner au fil de l'eau met donc à jour de nombreuses fois d'affilée une région étroite de l'espace d'états. Une table ne modifie que la case visitée, si bien que cette corrélation ne fait que la ralentir. Un réseau, lui, modifie ses prédictions en de nombreux états à chaque pas (:numref:`fig_rl_table_vs_network`), de sorte qu'une série de mises à jour similaires peut effacer ce qu'il avait appris ailleurs.

<!--en:e39f7031-->
Le second couplage réside dans les cibles. La cible $y$ contenant $Q_w$, chaque pas de l'optimiseur déplace simultanément la prédiction et la valeur vers laquelle on l'ajuste. Le critique de la :numref:`sec_actorcritic` subissait ce même couplage, mais il était réajusté après chaque mise à jour sur des transitions fraîches de la politique courante, de sorte qu'une erreur commise sur les états visités par la politique était rapidement exposée et corrigée.

<!--en:8462ae85-->
### La triade mortelle et le contre-exemple de Baird

<!--en:b7a799b3-->
Trois ingrédients se rencontrent dans la version neuronale du Q-learning : l'*approximation de fonctions*, le *bootstrapping* et les *données hors politique*, c'est-à-dire collectées par une politique distincte de celle dont on apprend les valeurs. La :numref:`fig_rl_deadly_triad` répartit les algorithmes de ce chapitre et du précédent selon les ingrédients qu'ils emploient. Chaque région n'en réunissant que deux abrite une méthode qui converge sous ses propres hypothèses. Le Q-learning tabulaire procède par bootstrapping sur des données hors politique et converge sous les conditions de taille de pas de la :numref:`sec_qlearning`. L'apprentissage par différence temporelle linéaire, c'est-à-dire le critique d'un acteur-critique sous sa forme la plus simple, associe bootstrapping et approximation de fonctions et converge pour des caractéristiques linéaires lorsque les données proviennent de la politique évaluée. Le clonage de comportement ajuste un réseau sur des données hors politique sans bootstrapping, ce qui se ramène à une régression supervisée vers des étiquettes fixes. Il s'agit là de conditions suffisantes et non d'un théorème général sur les paires : l'apprentissage TD non linéaire peut diverger même sous la politique courante :cite:`Tsitsiklis.VanRoy.1997`. Le nom de *triade mortelle* désigne la réunion simultanée des trois ingrédients :cite:`Sutton.Barto.2018,vanHasselt.Doron.Strub.ea.2018`.

<!--en:cf009db2-->
Le contre-exemple de Baird isole cette triade au sein d'un problème linéaire à sept états :cite:`Baird.1995`. Toutes les récompenses étant nulles, la vraie fonction de valeur est identiquement nulle et représentée exactement par $w = 0$. Le calcul utilise les mises à jour TD en espérance, sans aucun bruit d'échantillonnage. Il pondère uniformément les sept états, ce qui constitue une distribution hors politique, tout en évaluant une politique qui se rend systématiquement à l'état 7 :

<!--en:9265af0e-->
Après un régime transitoire, les poids sont multipliés à chaque balayage par un facteur qui se stabilise vers une constante : au bout de mille balayages, leur norme infinie est passée de $10$ à $335$, et la valeur attribuée par ces poids à l'état 7 atteint $677$, alors que sa vraie valeur est zéro. Aucune erreur d'échantillonnage n'entre en jeu, et réduire la taille du pas ralentit la divergence sans la supprimer. Comme la vraie fonction de valeur est exactement représentable, la cause n'est pas non plus une erreur d'approximation. Sous cette pondération hors politique, la mise à jour en espérance possède une direction le long de laquelle les poids croissent :cite:`Sutton.Barto.2018`. Pondérer plutôt les états selon les visites propres de la politique évaluée stoppe la divergence, bien que les valeurs atteintes soient erronées sur les états que cette pondération ne visite jamais (exercice :exref:`ex_dqn-baird-on-policy`).

<!--en:7be64a52-->
Le rejeu d'expériences et les réseaux cibles ne suppriment aucun des trois ingrédients de la triade. Ils réduisent la corrélation temporelle et ralentissent le déplacement des cibles, ce qui rend l'entraînement beaucoup plus stable en pratique sans pour autant restaurer de garantie générale de convergence.

<!--en:23dec802-->
![La triade mortelle. Chaque cercle représente un ingrédient, et chaque région est occupée par un algorithme étudié dans ces deux chapitres ; l'intersection centrale, réunissant simultanément les trois ingrédients, est le domaine de DQN et du Q-learning hors ligne, et l'endroit où le contre-exemple de Baird montre que la divergence est possible. Retirer n'importe lequel des trois ingrédients permet de retrouver un argument de convergence, chacun sous ses propres conditions de taille du pas, de couverture et de représentation : la triade est un signal d'alerte, non un théorème par condition nécessaire et suffisante.](../img/mdl-rl-deadly-triad.svg)

<!--en:d64bdad9-->
## Rejeu d'expériences et réseaux cibles

<!--en:5f272508-->
DQN répond aux deux couplages par deux dispositifs dédiés, un pour chacun. La :numref:`fig_rl_dqn_dataflow` montre comment ils s'articulent.

<!--en:2bfefa15-->
![Le Q-learning profond vu comme flux de données. La politique de comportement agit à l'aide du réseau en ligne ; les transitions entrent dans le tampon de rejeu, et des mini-lots tirés uniformément brouillent la chronologie, rendant les données quasi indépendantes et réutilisables. La cible de régression est calculée par une copie figée du réseau, rafraîchie tous les $C$ pas, si bien que les cibles demeurent immobiles entre deux synchronisations. Le gradient ne circule que le long d'un unique chemin, vers le réseau en ligne ; l'arête marquée issue de la copie figée ne transporte aucun gradient. Chaque transition stockée porte l'indicateur $\mathrm{term}$, et le masque $1 - \mathrm{term}$ dans la cible n'interrompt le bootstrapping qu'en cas de véritable terminaison. Le tampon représenté est plein et évince ses entrées les plus anciennes, régime permanent d'une longue exécution ; dans les expériences de cette section, le budget de 50 000 pas ne remplit jamais l'anneau de 200 000 emplacements, de sorte qu'aucune transition n'est évincée.](../img/mdl-rl-dqn-dataflow.svg)

<!--en:55e44b01-->
### Rejeu d'expériences

<!--en:2f2b808e-->
Le remède aux données corrélées est un *tampon de rejeu d'expériences* :cite:`Lin.1992`. Chaque transition est enregistrée dans un grand tableau, et chaque mini-lot d'entraînement est tiré uniformément dans ce tableau. Un mini-lot réunit alors des transitions collectées à des instants différents, et chaque transition sert lors de nombreuses mises à jour. Le Q-learning l'autorise parce que la cible associée à $(s, a, r, s')$ ne dépend pas de la politique qui a choisi $a$. Ce rejeu comporte néanmoins un revers : la plupart des transitions stockées ayant été recueillies par d'anciennes politiques, une erreur dans les cibles peut persister sur de nombreuses mises à jour tant que le comportement courant ne revisite pas les états où elle loge.

<!--en:ff315f26-->
`ReplayBuffer` conserve les cinq champs d'une transition dans des tableaux préalloués : l'état, l'action, la récompense, l'état suivant et le booléen `term` qui consigne la terminaison. La méthode `add` écrit une transition au prochain emplacement libre, en écrasant la plus ancienne une fois le tableau plein, tandis que `sample` tire uniformément `batch_size` emplacements et les renvoie sous la forme du `Batch` de la :numref:`sec_policygradient` :

<!--en:1f440462-->
La capacité retenue dans cette section est de $200{,}000$ transitions, supérieure au budget de $50{,}000$ pas, de sorte qu'aucune transition n'est évincée ; l'exercice :exref:`ex_dqn-shrink-buffer` étudie un tampon plus petit. La méthode `sample` déclare chaque transition comme un fragment d'épisode de longueur un, puisqu'un tirage uniforme ne préserve aucun ordre temporel. Sur un tel lot, `reward_to_go` se réduit à la récompense elle-même, et `truncation_bootstrap` de la :numref:`sec_deeprl` ajoute $\gamma (1 - \mathrm{term})\, \hat{V}(s')$ pour une estimation de valeur donnée $\hat V$, si bien que leur somme redonne exactement la cible à une étape calculée par `td_target` de la :numref:`sec_actorcritic`. Le rejeu uniforme ne laisse subsister que la cible à une étape, raison pour laquelle il s'associe naturellement au bootstrapping à une étape. Une cible à $n$ étapes exige des transitions consécutives, ce qui imposerait au tampon d'en conserver l'ordre (exercice :exref:`ex_dqn-nstep-replay`).

<!--en:c26cac42-->
### Le réseau cible

<!--en:4e0657d7-->
Le remède aux cibles mouvantes est le *réseau cible* :cite:`mnih2015human`. Une copie figée $Q_{w^-}$ du réseau en ligne calcule chaque terme de bootstrapping,

<!--en:d6901edc-->
et cette copie est synchronisée avec les poids en ligne, $w^- \leftarrow w$, tous les $C$ pas d'environnement, ici 250. Entre deux synchronisations, les cibles restent immobiles et le réseau en ligne résout un problème de régression ordinaire. Les prédictions ne se réinjectent dans les cibles qu'une fois par synchronisation au lieu d'une fois par pas de gradient. Le critique de la :numref:`sec_actorcritic` procédait au bootstrapping à partir de ses poids les plus récents parce que chaque lot était frais ; le rejeu supprime cette fraîcheur, et DQN accepte des cibles vieilles de quelques centaines de pas en échange d'un problème de régression évoluant lentement.

<!--en:2aad4569-->
Deux garde-fous supplémentaires bornent l'amplitude d'un pas. La perte de Huber est quadratique pour les résidus inférieurs à 1 et linéaire au-delà, de sorte que sa dérivée par rapport à la prédiction ne dépasse jamais 1. Le gradient complet contient également $\nabla_w Q_w(s, a)$, que la perte de Huber ne borne pas ; la mise à jour écrête donc la norme du gradient par rapport aux paramètres à 10, valeur par défaut de Stable-Baselines3 plutôt que de l'article original :cite:`Raffin.Hill.Gleave.ea.2021`. Dans le code, `q_values` évalue le réseau sur un état NumPy sans enregistrer de gradients, `fit_q` effectue un pas de Huber écrêté rapprochant $Q_w(s, a)$ de cibles fixes $y$, et `q_step` réalise la mise à jour DQN : les cibles sont données par `batch.td_target` avec le terme de bootstrapping $\max_{a'} Q_{w^-}(s', a')$ issu de la copie figée.

<!--en:bee12a54-->
`q_values` correspond à `d2l.forward_np`, qui compile une passe avant par structure de réseau (:numref:`sec_utils`). L'écrêtage de norme fait partie de la chaîne de l'optimiseur, et `q_step` est compilée en intégrant le calcul de `td_target`. Une fonction compilée acceptant des tableaux et non un `d2l.Batch`, `q_step` reçoit les colonnes du lot et ne reconstruit un `Batch` en interne que pour appeler `td_target`.

<!--en:b53114de-->
### La boucle d'entraînement

<!--en:02d20d5a-->
Les éléments de l'apprenant qui diffèrent d'un framework à l'autre sont fournis par `make_learner` : la copie figée, l'optimiseur, `update`, qui exécute un pas de la règle de mise à jour `step` sur un lot échantillonné, et `sync`, qui copie les poids en ligne dans la copie figée.

<!--en:dec6d9e3-->
`nnx.cached_partial` lie une seule fois le réseau, sa copie et l'optimiseur au pas compilé, évitant ainsi à la boucle de parcourir les modules à chaque appel.

<!--en:d48e636d-->
La boucle agit de manière $\epsilon$-gloutonne grâce à `epsilon_greedy` de la :numref:`sec_qlearning`, qui choisit une action aléatoire avec probabilité $\epsilon$ et l'argmax sinon, stocke chaque transition et, après un échauffement de 1000 pas, appelle `update` sur un mini-lot échantillonné un pas sur deux. Un interrupteur prépare l'expérience de cette section. Avec `use_target=True`, la copie est rafraîchie tous les `sync_every` pas. Avec `use_target=False`, elle est rafraîchie après chaque pas, de sorte que la cible est calculée par le réseau en ligne lui-même, selon la recette naïve dépourvue de réseau cible. L'argument `step` sélectionne la règle de mise à jour, et `copies` le nombre d'exemplaires de chaque action. À la fin de chaque épisode, le générateur produit le compteur de pas, le retour de l'épisode ainsi que l'estimation du réseau $\max_a Q_w(s_0, a)$ à l'état initial centré $s_0 = \mathbf{0}$.

<!--en:5fed1bb3-->
Le tampon enregistre `terminated`, jamais `truncated`. Un épisode CartPole interrompu à 500 pas s'achève dans un état qui possède un futur, et la :numref:`sec_qlearning` a montré qu'y masquer le bootstrapping enseigne à tort au réseau que survivre ne vaut rien ; l'exercice :exref:`ex_dqn-terminated-not-done` détaille ce qui se dérègle alors.

<!--en:ecb04604-->
### Ablation du réseau cible

<!--en:3bbdd245-->
La copie figée est-elle indispensable ? Nous entraînons trois graines pour chaque branche, identiques à l'exception de cet interrupteur. Les affirmations ci-dessous portant sur la fréquence d'un phénomène entre graines ont été vérifiées sur vingt graines par branche. Les réseaux sont construits hors de la boucle d'entraînement afin que les cellules suivantes puissent évaluer les agents entraînés. La fonction `train_checked` encapsule `train_dqn`. Elle recueille les relevés par épisode et, à la première fin d'épisode franchissant chaque multiple de 5000 pas d'environnement, exécute la *politique gloutonne*, qui choisit systématiquement $\mathrm{argmax}_a Q_w(s, a)$, durant dix épisodes sur une copie séparée de l'environnement, puis une dernière fois à la fin du budget ; `d2l.evaluate` est l'évaluation de Monte-Carlo de la :numref:`sec_valueiter`, qui moyenne les retours d'une politique sur plusieurs épisodes, et `greedy` transforme un réseau Q en une telle politique. Ces évaluations ne modifient pas l'entraînement ; nous les lirons une fois comprises les estimations de valeur.

<!--en:c5068294-->
À l'aide de `train_checked`, nous entraînons maintenant trois graines pour chaque branche de `arms = ('DQN', 'no target network')`, en stockant les relevés d'entraînement par épisode dans `runs` et les scores périodiques d'évaluation gloutonne dans `checks` :

<!--en:107c7b9d-->
Les différentes graines achevant un nombre variable d'épisodes, nous traçons les courbes en fonction des pas d'environnement, unité dans laquelle est exprimé le budget. `d2l.on_grid` rééchantillonne les relevés par épisode de chaque exécution sur une grille commune de pas d'environnement, et `d2l.plot_curves` trace la médiane entre graines entourée d'une bande allant de la graine minimale à la graine maximale :

<!--en:6a4f41ed-->
Avec un réseau cible, chaque graine progresse depuis le retour d'environ 20 de la politique aléatoire jusqu'à des retours de plusieurs centaines, bien que les courbes restent irrégulières. Le retour de la politique de comportement sous-estime la politique apprise, car le taux d'exploration final $\epsilon = 0.05$ impose encore une action aléatoire un pas sur vingt. Sans réseau cible, le retour ne s'élève jamais au-dessus de celui de la politique aléatoire et retombe rapidement autour de 9, longueur d'un épisode où le chariot est poussé dans le même sens à chaque pas.

<!--en:e5baa4b5-->
Les estimations de valeur révèlent ce qui a déraillé. La boucle d'entraînement enregistre $\max_a Q_w(s_0, a)$ à l'état initial centré, et nous pouvons prédire à l'avance vers quelle valeur elle doit tendre. Le tampon ne masquant le bootstrapping que sur `terminated`, la mise à jour continue d'amorcer par bootstrapping au-delà de la limite de 500 pas, et l'état ne comporte aucune horloge. Le réseau apprend par conséquent la valeur d'une tâche continue, dans laquelle la limite de temps interrompt la collecte de données mais non le processus sous-jacent. Une politique maintenant le pendule en équilibre indéfiniment gagne $\sum_t \gamma^t = 1/(1-\gamma) = 100$ depuis l'état initial, et aucune politique ne peut gagner davantage puisque chaque pas rapporte 1. La ligne pointillée indique ce plafond :

<!--en:774b2742-->
L'estimation de DQN monte progressivement vers ce plafond, tandis que l'estimation sans réseau cible franchit $10^8$. L'emballement part vers le haut plutôt que dans une direction quelconque parce que CartPole rapporte 1 à chaque pas. Toute cible d'une transition ne mettant pas fin à l'épisode vaut $1 + \gamma \max_{a'} Q_w(s', a')$, soit un de plus qu'une sortie actualisée du réseau lui-même, et les paramètres partagés qui rehaussent $Q_w(s, a)$ vers cette cible rehaussent du même coup $Q_w(s', \cdot)$, car $s'$ est proche de $s$. La cible garde ainsi une longueur d'avance sur la prédiction à chaque pas, et rien n'arrête l'ascension. La :numref:`fig_rl_target_feedback` illustre ce cycle ainsi que l'unique arête que coupe une copie figée.

<!--en:b745e16a-->
![Q-learning sans réseau cible sur CartPole. Un pas de gradient rehausse $Q_w(s, a)$ vers sa cible $y$ ; les poids partagés rehaussent également $Q_w(s', \cdot)$ ; la cible suivante est calculée à partir de $Q_w(s', \cdot)$ et monte avec elle, puis le pas suivant poursuit cette cible plus haute. Une copie figée $Q_{w^-}$ calcule la cible à sa place et coupe ainsi l'arête marquée jusqu'à la synchronisation suivante.](../img/mdl-rl-target-feedback.svg)

<!--en:547603cc-->
Une copie figée maintient la cible immobile durant 125 pas de gradient, de sorte que les valeurs ne peuvent progresser que d'un cran par synchronisation. Supposons que toutes les valeurs partent de zéro et que le réseau en ligne s'ajuste exactement à ses cibles entre deux synchronisations. Alors, au bout de $n$ synchronisations, aucune valeur ne dépasse

<!--en:7368074c-->
soit le retour actualisé de $n$ pas rapportant chacun une récompense de 1. Le budget comporte environ 196 synchronisations après le premier pas de gradient, ce qui majore la valeur de l'état initial par environ 86. L'estimation tracée suit de près cette borne, quelques points au-dessus à partir d'environ 10 000 pas, et termine au-dessus de 86 sur chaque graine, parce qu'un réseau généralise : un pas qui rehausse la valeur d'un état rehausse aussi celle de ses voisins, si bien que la valeur se propage plus vite qu'au rythme d'une seule mise à jour de Bellman par synchronisation (exercice :exref:`ex_dqn-sync-period`).

<!--en:f4528e64-->
Un réseau cible constitue un remède à cette boucle de rétroaction, mais non le seul. PQN :cite:`Gallici.Fellows.Ellis.ea.2025` abandonne à la fois la copie figée et le tampon de rejeu, normalise les activations de chaque couche cachée et collecte des données sur de nombreux environnements en parallèle ; l'exercice :exref:`ex_dqn-layernorm` teste cette normalisation sur CartPole.

<!--en:f1b8c48d-->
### Évaluation de la politique gloutonne

<!--en:ff7ed917-->
La courbe des retours en cours d'entraînement résume mal une exécution. Elle inclut les actions d'exploration, sa valeur finale dépend de l'instant précis où l'exécution s'arrête, et sa meilleure valeur est relevée après examen de toute la courbe, ce qui flatte n'importe quelle méthode. Nous évaluons donc la politique gloutonne à des budgets fixés à l'avance. Ce sont les relevés enregistrés par `train_checked`, à savoir un retour glouton moyenné sur dix épisodes tous les 5000 pas d'environnement ainsi qu'à la fin du budget :

<!--en:113dd0c2-->
Évaluée ainsi, la politique gloutonne de DQN demeure le plus souvent entre 50 et 250 de retour durant les 30 000 premiers pas, avec parfois une pointe précoce à 500, puis atteint 500 sur la plupart des graines entre 35 000 et 45 000 pas. Une bonne évaluation n'est toutefois pas définitive : certaines graines reperdent ensuite des centaines de points, comme l'illustre l'une des graines affichées, et environ la moitié des vingt graines l'ont fait. Sans réseau cible, la politique gloutonne ne tient jamais plus d'environ 10 pas lors d'aucun relevé ; prolonger l'entraînement ne la sauve donc pas. Bien que DQN s'entraîne de nombreuses fois sur chaque transition stockée, il lui faut davantage de pas d'environnement pour maintenir le pendule en équilibre sur tout l'épisode que n'en demandait PPO avec quatre époques par lot à la :numref:`sec_ppo`.

<!--en:a4a3e02e-->
Un retour glouton indique la qualité de la politique, mais non si le réseau mesure correctement cette qualité. :citet:`Hasselt.Guez.Silver.2016` confrontent une estimation de valeur au retour actualisé réellement obtenu par la politique gloutonne, qui est précisément la grandeur que l'estimation prétend prédire. La fonction `audit` calcule trois nombres pour un réseau entraîné : le retour glouton sur 100 épisodes, le retour actualisé de la politique gloutonne sur 20 épisodes (`d2l.evaluate` avec `gamma`), et l'estimation $\max_a Q_w(s_0, a)$. Les épisodes démarrant au voisinage de l'état centré, ce retour actualisé mesure bien la valeur de $s_0$. Sous la limite de 500 pas, même une politique parfaite ne gagne que $(1 - \gamma^{500})/(1 - \gamma) \approx 99.3$, légèrement moins que le plafond de la tâche continue.

<!--en:1a6f6a89-->
Là où la politique gloutonne maintient le pendule en équilibre, l'estimation se situe à moins de huit points environ du retour actualisé réellement obtenu par la politique, le plus souvent en dessous, car les valeurs continuent encore de monter à la fin du budget : la courbe de la valeur à l'état initial ci-dessus ne s'est pas encore stabilisée. Là où la politique gloutonne échoue, ce qui s'est produit sur environ deux graines sur cinq, l'estimation dépasse ce que gagne réellement la politique, de plus de 20 points sur près de la moitié de ces échecs. Avec seulement deux actions, ces exécutions en échec constituent le seul indice d'un réseau promettant davantage que ce que sa politique réalise, trop rares et trop mêlées à d'autres erreurs pour isoler le phénomène. Un test plus net exige un maximum pris sur un plus grand nombre d'actions.

<!--en:aa00c0b7-->
## Surestimation

<!--en:5f8d90a6-->
### Le biais de maximisation en chiffres

<!--en:099f8fba-->
La cible de l':eqref:`eq_dqn_target` prend le maximum de valeurs d'action estimées. Pour des estimations bruitées, $\mathbb{E}[\max_{a'}\hat{Q}(s',a')]\geq\max_{a'}\mathbb{E}[\hat{Q}(s',a')]$, avec inégalité stricte dès que le bruit peut modifier quelle action l'emporte. La :numref:`sec_qlearning` a mis ce biais en évidence dans une table, et la :numref:`sec_regularized` a montré que le maximum exact constitue la limite $\beta\to0$ de l'opérateur adouci muni d'une référence uniforme. Avec une approximation de fonctions, le biais présent en un état se répercute dans les cibles des états qui y conduisent :cite:`Thrun.Schwartz.1993`.

<!--en:ad2acbcb-->
La simulation suivante attribue à quatre actions la même vraie valeur nulle et ajoute à chaque estimation un bruit indépendant de variance unité. L'estimateur simple sélectionne et évalue une action à l'aide des mêmes valeurs bruitées. L'estimateur double sélectionne avec un premier jeu de valeurs bruitées et évalue avec un second jeu indépendant :cite:`vanHasselt.2010` :

<!--en:6cbce485-->
Le maximum de quatre estimations à bruit unitaire présente un biais positif d'environ une unité. Avec des estimations indépendantes pour la sélection et pour l'évaluation, le bruit de l'évaluateur est de moyenne nulle quelle que soit l'action retenue, et le biais mesuré reste proche de zéro. La :numref:`fig_rl_max_bias` montre que le biais de l'estimateur simple croît avec le nombre d'actions, tandis que l'estimateur double indépendant demeure à zéro. Un modèle de langage choisissant son prochain jeton parmi $10^5$ actions subirait un biais autrement plus considérable en prenant le maximum d'estimations bruitées, ce qui est l'une des raisons pour lesquelles le post-entraînement des modèles de langage recourt aux gradients de politique plutôt qu'à un réseau Q. Un jeu de données fixe aggrave encore ce biais, puisqu'aucune nouvelle interaction ne vient corriger une action surévaluée (:numref:`sec_offline`).

<!--en:ec722469-->
![Un maximum pris sur des estimations bruitées est biaisé vers le haut. À gauche : distribution du maximum de quatre estimations indépendantes d'une même vraie valeur nulle, comparée à la distribution d'une estimation isolée ; le maximum présente un biais mesuré de $1.03$. À droite : le biais de l'estimateur simple croît avec le nombre d'actions, tandis que celui de l'estimateur double indépendant, où un jeu d'estimations sélectionne l'action et un jeu indépendant l'évalue, demeure indiscernable de zéro sur toute la plage.](../img/mdl-rl-max-bias.svg)

<!--en:539886ec-->
### Double DQN

<!--en:17ea875b-->
L'estimateur double a besoin de deux estimations de valeur, et DQN dispose déjà de deux réseaux. Double DQN :cite:`Hasselt.Guez.Silver.2016` sélectionne l'action à l'aide du réseau en ligne et l'évalue à l'aide du réseau cible :

<!--en:651ad81e-->
Une action que le réseau en ligne surévalue par hasard se trouve alors notée par un autre réseau. Cette modification n'exige aucun nouveau réseau, seulement une passe avant supplémentaire du réseau en ligne sur $s'$. Les deux réseaux ne sont pas indépendants, puisque la copie n'est autre que le réseau en ligne d'au plus 125 pas de gradient plus tôt : Double DQN n'élimine donc qu'une partie du biais. Si l'estimation servant à l'évaluation présente un coefficient de corrélation $\rho$ avec celle servant à la sélection, le biais résiduel vaut $\rho$ fois celui de l'estimateur simple (exercice :exref:`ex_dqn-max-bias-closed-form`). La modification de `q_step` tient en trois lignes :

<!--en:06f726ac-->
### Actions dupliquées

<!--en:280c9c0a-->
Sur CartPole, le maximum n'a guère l'embarras du choix. Le biais du maximum de deux estimations indépendantes à bruit unitaire vaut $1/\sqrt{\pi} \approx 0.56$, soit environ la moitié de la valeur à quatre actions, et les estimations à deux actions de notre ablation sont tirées en sens inverse par le retard dû aux synchronisations. Pour observer ce biais sur un réseau entraîné sans modifier la tâche, nous proposons chacune des actions de CartPole neuf fois. L'appel `make_env(copies=9)` expose 18 actions, soit la taille du jeu complet d'actions d'Atari, où l'action $a$ pousse le chariot exactement comme l'action $a \bmod 2$ ; `make_qnet(seed, copies=9)` comporte 18 sorties. Ces doublons ne modifient ni les valeurs optimales ni le plafond de 100. Les 18 sorties constituent neuf estimations bruitées de chacune des deux vraies valeurs, et le maximum figurant dans la cible retient la plus chanceuse des neuf, reproduisant le panneau droit de la :numref:`fig_rl_max_bias` sur un véritable réseau. La cellule suivante entraîne DQN et Double DQN à 18 actions, ainsi que Double DQN à deux actions, puis audite chaque réseau entraîné ; DQN à deux actions est repris de l'ablation :

<!--en:ce0b73aa-->
Pour chaque branche, nous affichons graine par graine le retour glouton, le retour actualisé de la politique gloutonne et l'estimation à l'état initial :

<!--en:6a5bbd4b-->
Évolution au fil de l'entraînement des estimations à l'état initial pour la paire à 18 actions, comparées au plafond :

<!--en:b9bc5cb9-->
Lorsque chaque action est proposée neuf fois, l'estimation de DQN à l'état initial termine au-dessus du plafond sur chaque graine, typiquement de 10 à 30 points plus haut. Là où sa politique gloutonne maintient le pendule en équilibre et gagne environ 99, l'estimation dépasse ce retour d'autant. Aucune valeur autorisée par la tâche ne pouvant excéder ce plafond, la surestimation est certaine sans autre évaluation. Sur le graphique, l'estimation de DQN franchit le plafond avant 40 000 pas et continue de grimper, tandis que celle de Double DQN demeure proche du plafond ou en dessous. L'estimation de Double DQN termine de 10 à 25 points plus bas sur presque chaque graine, au voisinage du plafond, même si une graine dont la politique échoue peut encore le dépasser. Quelques-unes des vingt exécutions de DQN à 18 actions montent encore à 50 000 pas, le biais s'auto-alimentant à travers le bootstrapping. À deux actions, les deux cibles s'accordent à quelques points près et, pour ce budget, le retour glouton ne diffère pas d'une branche à l'autre au-delà de la variabilité entre graines. Sur CartPole, l'estimateur double rend les valeurs plus exactes sans changer l'aptitude de la politique gloutonne à maintenir le pendule en équilibre.

<!--en:3c10f2ec-->
Nous savons désormais entraîner un réseau de valeur sur des transitions issues de n'importe quelle politique, rejouées de nombreuses fois, grâce à une copie figée qui stabilise les cibles et à une seconde estimation qui empêche le maximum de les gonfler. Ces deux correctifs supposent toutefois que le maximum sur les actions puisse être calculé : les deux poussées de CartPole et les 18 commandes de manette d'Atari forment une liste finie. Le couple exercé par un moteur est un nombre appartenant à un intervalle continu, et y prendre un argmax constitue à chaque pas un problème d'optimisation à part entière. La section suivante conserve le rejeu et la copie figée, mais remplace le maximum par un second réseau entraîné à proposer la meilleure action, complétant ainsi la colonne hors politique de la :numref:`fig_rl_roadmap`.

<!--en:30ac03ff-->
## Résumé

<!--en:81c838a6-->
Remplacer la table Q par un réseau réunit approximation de fonctions, bootstrapping et données hors politique, et l'exemple à sept états de Baird montre que cette combinaison peut diverger alors même que les vraies valeurs sont représentables et qu'aucun bruit d'échantillonnage n'est présent. DQN conserve ces trois ingrédients mais corrige deux couplages : un tampon de rejeu brise la corrélation des transitions consécutives et réutilise chacune d'elles de nombreuses fois, tandis qu'un réseau cible figé maintient les cibles de régression immobiles entre deux synchronisations. Sur CartPole, supprimer la copie figée propulse la valeur de l'état initial au-delà de $10^8$ ; avec elle, la valeur progresse synchronisation après synchronisation vers le plafond de 100, et la politique gloutonne maintient le pendule en équilibre sur les 500 pas complets pour la plupart des graines au bout de 35 000 à 45 000 pas d'environnement. Le maximum présent dans la cible biaise les valeurs vers le haut, d'autant plus qu'il porte sur davantage d'actions, si bien qu'en proposant chaque action neuf fois l'estimation de DQN termine au-dessus du plafond sur chaque graine. Double DQN sélectionne l'action avec le réseau en ligne et l'évalue avec la copie figée, éliminant l'essentiel de ce biais au prix d'une seule passe avant supplémentaire.

<!--en:2294243a-->
## Exercices

<!--en:3e98d4e8-->
1. [code] **Baird sous pondération de la politique courante.** Le calcul du contre-exemple de Baird dans la :numref:`subsec_dqn-deadly-triad` pondère uniformément les sept états via `.mean(0)`. Sous forme matricielle, un balayage s'écrit $\mathbf{w} \leftarrow \mathbf{w} + \alpha A \mathbf{w}$ avec $\alpha = 0.01$ et

   $$A = \Phi^\top D (\gamma P - I) \Phi,$$

   où $D$ est la matrice diagonale des poids d'états et $P$ la matrice de transition de la politique évaluée, dont chaque ligne concentre toute la probabilité sur l'état 7.
    1. Calculez les valeurs propres de $A$ pour $D = I/7$. Comparez $1 + \alpha\lambda$, pour la valeur propre $\lambda$ ayant la plus grande partie réelle, au facteur de croissance par balayage de la norme infinie de $\mathbf{w}$ vers la fin d'une exécution de $20{,}000$ balayages.
    1. La politique évaluée se rend à l'état 7 et y demeure, de sorte que sa distribution de visite place tout le poids sur l'état 7. Relancez l'itération avec cette pondération. Vers quels poids et quelles valeurs d'états converge-t-elle, et comment ces valeurs se comparent-elles aux vraies valeurs ?
    1. Mélangez les deux pondérations, $\mathbf{d} = (1 - p)\,\mathbf{1}/7 + p\,\mathbf{e}_7$, et déterminez par dichotomie le plus petit $p$ pour lequel aucune valeur propre de $A$ n'a de partie réelle strictement positive, pour $\gamma \in \{0.9, 0.95, 0.99\}$. Comment la part de pondération hors politique tolérée par l'itération dépend-elle du facteur d'actualisation ?
   :exlabel:`ex_dqn-baird-on-policy`

<!--en:c4352e39-->
1. **Terminaison plutôt que fin d'épisode.** `train_dqn` enregistre `float(terminated)`, de sorte qu'une transition atteignant la limite de temps de 500 pas de CartPole continue de procéder par bootstrapping. Considérez une implémentation enregistrant plutôt `float(terminated or truncated)`.
    1. Quelles transitions stockées ce changement affecte-t-il tant que la politique gloutonne échoue encore en quelques centaines de pas, et lesquelles une fois que chaque épisode atteint la limite de temps ?
    1. L'observation ne comportant aucune horloge, le réseau ne peut pas distinguer un état au pas 499 d'un état équilibré analogue au pas 50. Modélisez son estimation sur les états équilibrés par un unique nombre $q$, valeur d'une tâche à un seul état qui rapporte une récompense de 1 à chaque pas et s'arrête au bout de $H$ pas. Avec le masque erroné, $H - 1$ des $H$ transitions d'un épisode ont pour cible $1 + \gamma q$ et la dernière a pour cible $1$. Montrez que le point fixe de la mise à jour moyennée vaut $q = H / \big(H - \gamma (H - 1)\big)$, et évaluez-le pour $H = 500$ et $\gamma = 0.99$. Le graphique de la valeur à l'état initial de la :numref:`subsec_dqn-ablation` indique $1/(1 - \gamma)$ comme plafond. Comparez $q$ à la valeur de l'état initial d'un épisode de 500 pas lorsque le temps restant est connu, $(1 - \gamma^{H})/(1 - \gamma)$. Laquelle de ces deux quantités constitue le plafond de l'implémentation erronée pour un réseau sans horloge ? Qu'indiquerait une estimation finale égale à $94$ ?
   :exlabel:`ex_dqn-terminated-not-done`

<!--en:56bc4aca-->
1. [code] **Biais de maximisation sous forme fermée.** Supposons que les estimations $X_1, \ldots, X_m$ de $m$ actions partageant la même vraie valeur $0$ suivent conjointement une loi normale de variance $\sigma^2$ chacune.
    1. Pour $m = 2$ et des estimations indépendantes, montrez que $\mathbb{E}[\max(X_1, X_2)] = \sigma/\sqrt{\pi}$, à l'aide de l'identité $\max(x, y) = (x + y)/2 + |x - y|/2$.
    1. Les sorties d'un même réseau partageant ses couches cachées, leurs erreurs sont corrélées. Pour $m = 2$ et un coefficient de corrélation $c$ entre $X_1$ et $X_2$, montrez que le biais devient $\sigma \sqrt{(1 - c)/\pi}$.
    1. Dans Double DQN, le réseau cible évalue l'action sélectionnée par le réseau en ligne, et les erreurs des deux réseaux sont corrélées. Modélisez l'estimation d'évaluation de l'action $a$ par $Y_a = \rho X_a + \sqrt{1 - \rho^2}\, Z_a$, où $Z_1, \ldots, Z_m$ sont centrées, de variance $\sigma^2$ chacune et indépendantes de $X_1, \ldots, X_m$, de sorte que $Y_a$ est de variance $\sigma^2$ et de corrélation $\rho$ avec $X_a$. Montrez que le biais de $Y_{\mathrm{argmax}_a X_a}$ vaut $\rho\, \mathbb{E}[\max_a X_a]$.
    1. Vérifiez les questions (a) et (c) en modifiant la simulation de la :numref:`subsec_dqn-max-bias` : utilisez deux actions et tirez la seconde estimation selon `rho * est + np.sqrt(1 - rho**2) * noise` avec un bruit `noise` tiré indépendamment selon une loi normale centrée réduite, pour $\rho \in \{0, 0.5, 0.9\}$.
   :exlabel:`ex_dqn-max-bias-closed-form`

<!--en:666f19a7-->
1. [code] **Réutilisation du rejeu et capacité du tampon.** ● Dès que le tampon contient `warmup` transitions, `train_dqn` effectue un pas de gradient sur `batch_size` $= 128$ transitions échantillonnées uniformément tous les `train_freq` $= 2$ pas d'environnement. Avec la capacité par défaut, aucune transition n'est évincée.
    1. Montrez qu'une transition stockée au pas $t_0 \geq 1000$ est échantillonnée environ $64 \ln(50{,}000/t_0)$ fois en espérance au cours de l'exécution, et évaluez cette quantité pour $t_0 \in \{1000, 25{,}000, 49{,}000\}$. Les données de quelle phase de l'entraînement dominent-elles les mises à jour ?
    1. Avec une capacité de 500 transitions, combien de fois en espérance une transition est-elle échantillonnée pendant son séjour dans le tampon plein ? Comparez ce chiffre à celui de la question (a).
    1. Fixez `buffer_size` à $500$ puis à $5000$, en abaissant `warmup` à 500 pour la plus petite capacité puisque `train_dqn` attend que le tampon contienne `warmup` transitions. Entraînez une graine pour chaque capacité et comparez la courbe de retour ainsi que la trace de la valeur à l'état initial avec l'exécution par défaut. À quel stade de l'entraînement la dégradation apparaît-elle ?
    1. Un petit tampon corrèle les transitions d'un mini-lot tout en jetant les anciens états. Afin de dissocier ces deux effets, conservez la capacité par défaut et modifiez `ReplayBuffer.sample` pour qu'elle renvoie `batch_size` transitions consécutives à partir d'un indice de départ tiré uniformément. Comparez cette exécution à celle de capacité 500. Lequel des deux effets explique la dégradation observée à la question (c) ?
   :exlabel:`ex_dqn-shrink-buffer`

<!--en:4d7d3a57-->
1. [code] **La période de synchronisation.** ● `train_dqn` copie les poids en ligne dans le réseau cible tous les `sync_every` $= 250$ pas d'environnement, soit tous les 125 pas de gradient.
    1. La :numref:`subsec_dqn-ablation` majore toute valeur après $n$ synchronisations par $(1 - \gamma^n)/(1 - \gamma)$. Évaluez cette borne à la fin du budget pour `sync_every` $\in \{10, 50, 250, 1000, 5000\}$, en comptant les synchronisations qui suivent le premier pas de gradient.
    1. Relancez la branche DQN pour ces cinq valeurs, sur deux graines chacune, et enregistrez l'évaluation gloutonne en fin de budget ainsi que la trace de la valeur à l'état initial. Quelle extrémité du balayage se comporte comme l'exécution sans réseau cible ? À quelle extrémité la borne de la question (a) bride-t-elle ce que l'exécution peut atteindre ?
    1. La borne suppose que toutes les valeurs partent de zéro et que le réseau en ligne s'ajuste exactement à ses cibles entre deux synchronisations. Pour `sync_every` $= 250$, enregistrez $\max_a Q_w(s_0, a)$ juste avant chacune des 40 premières synchronisations d'une graine et tracez-la face à la borne. À quel moment l'exécution franchit-elle la borne pour la première fois, et laquelle des deux hypothèses ce franchissement met-il en défaut ?
   :exlabel:`ex_dqn-sync-period`

<!--en:4d8f3f9a-->
1. **Cibles à n étapes avec rejeu.** ● Plusieurs successeurs de DQN remplacent la cible à une étape de l':eqref:`eq_dqn_target` par une cible à $n$ étapes, c'est-à-dire le retour à $n$ étapes de la :numref:`sec_actorcritic` terminé par un maximum :

   $$y^{(n)}_t = \sum_{i=0}^{n-1} \gamma^i r_{t+i} + \gamma^n \max_{a'} Q_{w^-}(s_{t+n}, a'),$$

   écrite ici pour un épisode qui se poursuit au-delà du pas $t + n$.
    1. `ReplayBuffer.sample` renvoie des transitions isolées. Que doit stocker le tampon, et comment `sample` doit-elle choisir ses indices, pour permettre de former $y^{(n)}_t$ ?
    1. Écrivez $y^{(n)}_t$ pour un épisode qui se termine au pas $t + j$ avec $j < n$. Qu'est-ce qui change lorsque l'épisode est plutôt tronqué au pas $t + j$ ?
    1. Les actions $a_{t+1}, \ldots, a_{t+n-1}$ ont été choisies par la politique de comportement $\epsilon$-gloutonne d'un réseau antérieur. Pour $n = 2$ et $Q_{w^-} = Q^*$, exprimez $\mathbb{E}[y^{(2)}_t \mid s_t, a_t]$ et montrez qu'elle ne coïncide avec la cible à une étape de $Q^*$ que si $a_{t+1}$ est gloutonne pour $Q^*$ avec probabilité un. La valeur de quelle politique la cible à $n$ étapes estime-t-elle ?
    1. Les retours à $n$ étapes de la :numref:`sec_actorcritic` ne soulevaient pas la difficulté de la question (c). Pourquoi ?
   :exlabel:`ex_dqn-nstep-replay`

<!--en:b24c3ccb-->
1. [code] **Baird avec réseau cible.** ●● DQN calcule son terme de bootstrapping à partir d'une copie figée des poids. Dans le calcul du contre-exemple de Baird de la :numref:`subsec_dqn-deadly-triad`, calculez `delta` à l'aide d'une copie `w_target` selon `gamma * (Phi @ w_target)[6] - Phi @ w`, et effectuez `w_target = w.copy()` tous les $k$ balayages.
    1. Exécutez $100{,}000$ balayages pour $k \in \{1, 10, 30, 100, 300, 1000\}$ et tracez à la fois la norme infinie de $\mathbf{w}$ et la plus grande erreur de valeur $\max_i |(\Phi \mathbf{w})_i|$. Pour quelles valeurs de $k$ l'itération converge-t-elle, et comment sa vitesse dépend-elle de $k$ ? Pourquoi la norme infinie de $\mathbf{w}$ ne tend-elle pas vers zéro là où les valeurs le font ?
    1. Montrez que les sept lignes de `Phi` sont linéairement indépendantes, de sorte que tout vecteur de valeurs cibles est représenté exactement par un certain $\mathbf{w}$. Déduisez-en que si la régression entre deux synchronisations était résolue exactement, chaque synchronisation enverrait le vecteur de valeurs $\mathbf{v}$ sur $\gamma P \mathbf{v}$ sous toute pondération d'états strictement positive. Expliquez à l'aide de ce résultat les deux extrémités observées à la question (a).
    1. Dans le contre-exemple de Tsitsiklis et Van Roy, deux états non terminaux ont pour valeurs $w$ et $2w$ avec un unique poids $w$, et toutes les récompenses sont nulles. Le premier état mène au second, et le second reste sur place avec probabilité $1 - \xi$ et termine sinon. Pondérez uniformément les deux états. Montrez que la régression exacte par moindres carrés vers les cibles d'un poids figé $w_k$ donne $w_{k+1} = \gamma (6 - 4\xi)\, w_k / 5$, et que l'itération par semi-gradient sans réseau cible diverge exactement sous la même condition sur $\gamma$ et $\xi$.
    1. Les deux exemples réunissent les trois ingrédients de la triade. Quelle propriété de la classe de fonctions distingue l'exemple qu'un réseau cible répare de celui qu'il ne peut pas réparer ?

    *Adapté de Richard S. Sutton et Andrew G. Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf), exemple 11.1.*
   :exlabel:`ex_dqn-baird-target-network`

<!--en:a9593da7-->
1. [extended] **LayerNorm à la place d'un réseau cible.** ●● :citet:`Gallici.Fellows.Ellis.ea.2025` démontrent qu'un réseau Q suffisamment large muni de LayerNorm, entraîné avec une pénalité $\ell_2$ sur les poids de sa dernière couche, vérifie une condition de stabilité pour l'apprentissage par différence temporelle sans réseau cible, même sur des données hors politique. Dans leurs expériences, LayerNorm seul a suffi sur tous les environnements à l'exception du contre-exemple de Baird.
    1. Insérez une couche LayerNorm après chaque couche linéaire cachée de `make_qnet`, avant la ReLU, et relancez la branche sans réseau cible sur trois graines. Comparez les traces de la valeur à l'état initial et les évaluations gloutonnes aux deux branches de la :numref:`subsec_dqn-ablation`.
    1. Ajoutez ces mêmes couches à la branche DQN qui conserve son réseau cible. Qu'est-ce que LayerNorm y modifie ?
    1. Si une graine de la question (a) diverge encore, ajoutez une pénalité $\ell_2$ sur les poids de la dernière couche linéaire et déterminez le plus petit coefficient empêchant la divergence. Quel effet un grand coefficient produit-il sur les valeurs apprises ?
    1. Le théorème porte sur des réseaux suffisamment larges et une mise à jour régularisée. Lesquelles de ses hypothèses votre expérience satisfait-elle ? Quels résultats des questions (a) à (c) contrediraient l'affirmation de l'article, et lesquels sortiraient simplement de son cadre ?
   :exlabel:`ex_dqn-layernorm`

<!--en:42be191d-->
[Discussions](https://d2l.discourse.group/t/36804)

<!--en:486893f4-->
Réseaux Q profonds, tampons de rejeu et Double DQN<br>**la triade mortelle · contre-exemple de Baird · rejeu d'expériences · réseaux cibles · biais de maximisation · Double DQN**

<!--en:09051ca5-->
::: {.slide title="Pourquoi un Q-learning neuronal naïf explose au-delà de 10^8"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:cd1bcb68-->
- **Boucle de rétroaction divergente :** sur CartPole ($V^\infty = 100$ pour $\gamma = 0.99$), ajuster directement $Q_w(s, a)$ sur $1 + \gamma \max_{a'} Q_w(s', a')$ rehausse $Q_w(s', \cdot)$ via les poids partagés, propulsant les prédictions au-delà de **$10^8$** tandis que le retour glouton s'effondre à $\sim 9$.

<!--en:6458e095-->
- **La percée de DQN (Mnih et al., 2015) :** le rejeu d'expériences et un réseau cible figé $Q_{w^-}$ stabilisent l'apprentissage de valeurs hors politique.

<!--en:1748ced5-->
::: {.slide title="Pourquoi les mises à jour par semi-gradient s'opposent aux moindres carrés"}

<!--en:470751d7-->
[Sources d'instabilité]{.kicker}

<!--en:6e52c0f2-->
- **Cibles mouvantes :** les pas de semi-gradient maintiennent $y$ fixe lors de la mise à jour de $w$, et ne correspondent donc à la descente de gradient d'aucune perte fixe.

<!--en:fa09cfc0-->
- **Désaccord de normes :** l'opérateur de Bellman contracte en norme du supremum $\|\cdot\|_\infty$, alors que la régression neuronale projette en norme $L_2(d)$ pondérée par les visites, ce qui peut dilater $\|\cdot\|_\infty$.

<!--en:d4f25bd9-->
::: {.slide title="La triade mortelle et le contre-exemple de Baird"}

<!--en:db0f0718-->
[Théorie fondamentale]{.kicker}

<!--en:bc6dbafd-->
- **La triade mortelle (Sutton et Barto, 2018) :** l'instabilité surgit lorsque l'**approximation de fonctions**, le **bootstrapping** et les **données hors politique** sont réunis simultanément.

<!--en:3bd7a315-->
- **Contre-exemple de Baird à 7 états (1995) :** fonction de valeur linéaire $v = \Phi \mathbf{w}$ (8 poids, 7 états), récompenses nulles partout ($V^* = \mathbf{0}$, exactement représentable par $\mathbf{w} = \mathbf{0}$) et mises à jour exactes en espérance (bruit nul).

<!--en:824ae128-->
- Sous une pondération hors politique uniforme des états lors de l'évaluation d'une politique sautant toujours vers l'état 7, $\|\mathbf{w}\|_\infty$ diverge exponentiellement de $10 \to 335$.

<!--en:800afc5b-->
::: {.slide title="Où se situent les algorithmes au sein de la triade mortelle"}

<!--en:e9c6b82f-->
[Taxonomie algorithmique]{.kicker}

<!--en:1092ca7e-->
- **Toute paire d'ingrédients peut converger :**
  - *Bootstrapping + hors politique (sans réseau) :* le **Q-learning tabulaire** converge par contraction en $\|\cdot\|_\infty$.
  - *Approx. de fonctions + bootstrapping (sous la politique courante) :* **TD($0$) linéaire / acteur-critique** converge sous la distribution stationnaire de la politique évaluée (Tsitsiklis et Van Roy, 1997).
  - *Approx. de fonctions + hors politique (sans bootstrap) :* le **clonage de comportement** est un apprentissage supervisé standard sur cibles fixes.

<!--en:1334c912-->
- **Intersection centrale :** DQN et l'apprentissage par renforcement hors ligne combinent les trois et exigent une stabilisation architecturale.

<!--en:9bd23766-->
::: {.slide title="Deux mécanismes architecturaux : rejeu et réseaux cibles"}

<!--en:d9229db3-->
[Architecture de DQN]{.kicker}

<!--en:dcc216fe-->
- **Mécanisme 1 – Tampon de rejeu d'expériences :** stocke les transitions $(s, a, r, s', \textrm{term})$ dans un anneau circulaire et tire des mini-lots uniformes, brisant la corrélation temporelle et réutilisant chaque transition des dizaines de fois.

<!--en:0198cf3d-->
- **Mécanisme 2 – Réseau cible figé ($Q_{w^-}$) :** calcule le terme de bootstrapping $\max_{a'} Q_{w^-}(s', a')$ à partir d'une copie figée des poids synchronisée seulement tous les $C = 250$ pas d'environnement, maintenant les cibles stationnaires pendant $125$ pas de gradient.

<!--en:6f93c5df-->
::: {.slide title="Rejeu d'expériences : tampon circulaire préalloué" layout="tight"}

<!--en:db513a2b-->
[Mécanique du rejeu]{.kicker}

<!--en:cfc13c85-->
- **Tampon circulaire ($200{,}000$ emplacements) :** écrase les transitions les plus anciennes à l'indice `ptr = (ptr + 1) % cap` et échantillonne uniformément des mini-lots de $128$ fragments décorrélés à 1 étape.

<!--en:f30d83c6-->
::: {.slide title="Rejeu d'expériences : tampon circulaire préalloué (code)" layout="tight"}

<!--en:db513a2b-2-->
[Mécanique du rejeu]{.kicker}

<!--en:fe7c93aa-->
::: {.slide title="Régression sur réseau cible avec perte de Huber écrêtée"}

<!--en:90a8fefb-->
[Implémentation de la mise à jour]{.kicker}

<!--en:79e8791c-->
Entre deux synchronisations (tous les $C = 250$ pas), $Q_w$ résout une régression de Huber stationnaire, avec une norme de gradient écrêtée à `10.0` :

<!--en:8320039f-->
::: {.slide title="La boucle d'entraînement de DQN sur CartPole" layout="tight"}

<!--en:b0a65151-->
[Boucle d'entraînement]{.kicker}

<!--en:d77fcefa-->
Après un échauffement de $1{,}000$ pas, `train_dqn` agit de façon $\epsilon$-gloutonne ($\epsilon: 1.0 \to 0.05$ sur $10\text{k}$ pas), effectue une mise à jour tous les `train_freq = 2` pas et synchronise $w^- \leftarrow w$ tous les `sync_every = 250` pas (ou à chaque pas lorsque `use_target=False`) :

<!--en:4620fd49-->
::: {.slide title="La boucle d'entraînement de DQN sur CartPole (suite)" layout="tight"}

<!--en:b0a65151-2-->
[Boucle d'entraînement]{.kicker}

<!--en:7df0f4b2-->
Chaque pas d'environnement choisit une action, stocke la transition, puis entraîne et synchronise selon leurs cadences respectives :

<!--en:7f1aa261-->
Toujours stocker `float(terminated)`, jamais `terminated or truncated`, afin que les épisodes atteignant la limite de temps de 500 pas de CartPole continuent d'amorcer par bootstrapping leur valeur de continuation.

<!--en:405891d6-->
::: {.slide title="Ablation : retours de comportement avec et sans réseau cible"}

<!--en:2f6749f2-->
[Ablation du réseau cible]{.kicker}

<!--en:ea26f3b3-->
- Avec le réseau cible figé rafraîchi tous les $250$ pas (**DQN**), chaque graine grimpe depuis le retour de la politique aléatoire ($\sim 20$) jusqu'à plusieurs centaines de pas (l'exploration $\epsilon = 0.05$ tirant encore au hasard $1$ action sur $20$).

<!--en:4461ad27-->
- **Sans réseau cible** (`use_target=False`, synchronisation à chaque pas), la politique s'effondre à $\sim 9$ pas sur chaque graine et ne s'en relève jamais.

<!--en:fd8ab646-->
::: {.slide title="Borner la propagation des valeurs au fil des synchronisations"}

<!--en:81350fdb-->
[Pourquoi le réseau cible fonctionne]{.kicker}

<!--en:2a98ddb3-->
- Sans réseau cible, les poids partagés rehaussent $Q_w(s', \cdot)$ en même temps que $Q_w(s, a)$, propulsant $\max_a Q_w(s_0, a) > 10^8$.

<!--en:094c384d-->
- **Borne de synchronisation :** si les valeurs partent de $0$ et s'ajustent exactement aux cibles entre deux synchronisations, alors après $n$ synchronisations avec $r=1$ aucune valeur ne peut dépasser :
  $$Q \le \sum_{k=0}^{n-1} \gamma^k = \frac{1 - \gamma^n}{1 - \gamma}$$

<!--en:237ccba5-->
- Sur $50{,}000$ pas ($n \approx 196$ synchronisations après échauffement), la borne vaut $\approx 86$ ; la généralisation neuronale hisse $\max_a Q_w(s_0, a)$ juste au-dessus de cette courbe vers le vrai plafond $100$.

<!--en:a719fa6e-->
::: {.slide title="Évaluation gloutonne périodique à budgets de pas fixes"}

<!--en:024ded35-->
[Évaluation de politique]{.kicker}

<!--en:0aeed4eb-->
Les courbes de retour d'entraînement mêlent actions d'exploration $\epsilon$-gloutonnes et progrès de la politique. Évaluer la **politique gloutonne** déterministe ($\operatorname{argmax}_a Q_w(s, a)$) sur 10 épisodes à des jalons fixes de $5{,}000$ pas fournit un suivi sans biais :

<!--en:9f7466b0-->
- **Progression de DQN :** les retours gloutons évoluent autour de $50$ à $250$ durant les $30{,}000$ premiers pas, puis atteignent le plafond de $500$ pas sur la plupart des graines entre $35{,}000$ et $45{,}000$ pas (bien que certaines graines rechutent temporairement).

<!--en:f042b146-->
- **Sans réseau cible :** ne dépasse jamais $\sim 10$ pas à aucun point de contrôle tout au long des $50{,}000$ pas.

<!--en:7122e43b-->
::: {.slide title="Auditer les estimations de valeur face aux retours réalisés"}

<!--en:b9106305-->
[Calibration de la valeur]{.kicker}

<!--en:d38551fc-->
Un retour glouton élevé montre que le *classement par argmax* est bon, et non que les *prédictions de valeur* sont exactes. Suivant van Hasselt, Guez et Silver (2016), `audit` compare $\max_a Q_w(s_0, a)$ au retour actualisé réel sur 500 pas de la politique (plafond $(1 - 0.99^{500})/0.01 \approx 99.3$) :

<!--en:1578fc72-->
- Sur les graines résolues, $Q_w(s_0, a)$ se situe à moins de $\sim 8$ points de $99.3$ ; sur les graines en échec (où la politique laisse tomber le pendule prématurément), le réseau **surestime** souvent son propre retour actualisé de $20+$ points.

<!--en:97b51fe1-->
::: {.slide title="Biais de maximisation : pourquoi prendre le maximum surestime"}

<!--en:bc589876-->
[Biais de surestimation]{.kicker}

<!--en:4c82cfe3-->
- D'après l'inégalité de Jensen, le maximum d'estimations bruitées est biaisé vers le haut : $\mathbb{E}[\max_a \hat{Q}(s', a)] \ge \max_a \mathbb{E}[\hat{Q}(s', a)]$ (Thrun et Schwartz, 1993).

<!--en:17577cfb-->
- Pour $m = 4$ actions de vraie valeur $0$ avec un bruit indépendant $\mathcal{N}(0, 1)$, l'estimateur simple $\max_a \hat{Q}(a)$ vaut en moyenne **$+1.03$**.

<!--en:f5941ee7-->
- **L'estimateur double (van Hasselt, 2010) :** sélectionner $a^\star = \operatorname{argmax}_a \hat{Q}^{(1)}(a)$ avec une première estimation et évaluer $\hat{Q}^{(2)}(a^\star)$ avec une seconde estimation indépendante a pour espérance **$0.000$** quel que soit le nombre d'actions $m$.

<!--en:e70eeab7-->
::: {.slide title="Double DQN : découpler la sélection de l'évaluation"}

<!--en:85d73890-->
[Double DQN]{.kicker}

<!--en:391ab3f7-->
- **Sélection et évaluation découplées (van Hasselt et al., 2016) :** réutilise le réseau en ligne $Q_w$ pour *sélectionner* $a^\star$ et le réseau cible $Q_{w^-}$ pour l'*évaluer*.

<!--en:6c00916a-->
::: {.slide title="Révéler la surestimation avec 18 actions dupliquées"}

<!--en:e6766613-->
[Audit à 18 actions]{.kicker}

<!--en:afd57b88-->
Proposer chacune des 2 poussées de CartPole $9$ fois (`copies=9`, soit 18 actions, la taille du jeu d'actions d'Atari) laisse inchangés $Q^*$ et le plafond $V^\infty = 100$, mais force $\max_{a'}$ à retenir la plus chanceuse parmi $9$ têtes d'action bruitées :

<!--en:bfea2a5c-->
- Avec 18 actions, **DQN standard termine de $10$ à $30$ points au-dessus du plafond impossible de $100$ sur chaque graine**, tandis que **Double DQN** rabaisse les estimations de $10$ à $25$ points pour les maintenir près de $100$.

<!--en:c83ebc57-->
::: {.slide title="Double DQN maintient les estimations à 18 actions près du plafond"}

<!--en:cdbe23e5-->
[Comparaison des trajectoires de valeur]{.kicker}

<!--en:816c0ca8-->
- Suivre $\max_a Q_w(s_0, a)$ au fil de l'entraînement sur CartPole à 18 actions montre que DQN standard franchit le plafond théorique de $100$ avant $40{,}000$ pas et continue de monter à mesure que le biais de maximisation s'auto-alimente par bootstrapping.

<!--en:5de72181-->
- La cible découplée de Double DQN maintient la trajectoire de valeur bornée au voisinage du vrai plafond continu de $100$.

<!--en:a712b046-->
::: {.slide title="Vérification des acquis : triade, période de synchro et espaces de jetons"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:1775cdbb-->
Résoudre ces trois questions de conception :

<!--en:3e0b5ed6-->
1. **Identification de la triade :** quel(s) ingrédient(s) de la triade mortelle sont absents dans (a) le Q-learning tabulaire, (b) REINFORCE sous la politique courante avec un réseau de neurones, et (c) le clonage de comportement ?

<!--en:c976ac55-->
2. **Ralentir la période de synchronisation :** si l'on porte `sync_every` de $C = 250$ à $C = 1{,}000$ sur un budget de $50{,}000$ pas (échauffement de $1{,}000$ pas), quelle est la borne supérieure théorique $(1 - \gamma^n)/(1 - \gamma)$ sur $Q(s_0, a)$ après $n = 49$ synchronisations pour $\gamma = 0.99$ ?

<!--en:37199cdf-->
3. **Q-learning pour les LLM :** pourquoi n'entraîne-t-on pas un DQN standard sur le vocabulaire de $m = 10^5$ jetons d'un modèle de langage ?

<!--en:557b98b6-->
**Réponses :**

<!--en:58007ad6-->
1. (a) Pas d'**approximation de fonctions** ; (b) ni **bootstrapping** ni **données hors politique** ; (c) pas de **bootstrapping**.

<!--en:9347ea17-->
2. Avec $n = 49$ synchronisations, $(1 - 0.99^{49}) / 0.01 \approx \mathbf{38.9}$ : une synchronisation trop lente du réseau cible stabilise la régression mais freine la propagation de la valeur.

<!--en:9dc336cb-->
3. L'espérance du maximum de $m = 10^5$ variables de bruit de variance unité vaut $\approx \mathbf{4.4\sigma}$ (majorée par $\sqrt{2 \ln 10^5} \approx 4.8\sigma$, et $Q_{w^-}$ reste fortement corrélé à $Q_w$), ce qui engendre un biais massif de maximisation sur $10^5$ têtes.

<!--en:c5f03741-->
::: {.slide title="Résumé : stabiliser l'apprentissage profond de valeurs hors politique"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:e6a8810d-->
| Composant / Variante | Mécanisme | Mode de défaillance évité | Coût / Compromis |

<!--en:2c1036ed-->
| **Rejeu d'expériences** | Tirage uniforme de mini-lots dans un tampon circulaire | Corrélation temporelle et oubli catastrophique | Exige une cible hors politique ; fragments à 1 pas |

<!--en:226bca0c-->
| **Réseau cible ($Q_{w^-}$)** | Copie figée synchronisée tous les $C = 250$ pas | Boucle de rétroaction divergente ($Q(s_0) > 10^8$) | Propage la récompense de $1$ pas d'horizon par synchro |

<!--en:3d051f78-->
| **Masque de terminaison** | Masquer sur `terminated` et non `truncated` | Enseigner à tort que survivre jusqu'au pas 500 vaut $0$ | Apprend la valeur continue $V^\infty = 1/(1-\gamma) = 100$ |

<!--en:ebfe42b6-->
| **Double DQN** | $Q_{w^-}(s', \operatorname{argmax}_{a'} Q_w(s', a'))$ | Biais positif de maximisation sur de nombreuses actions | $1$ passe avant supplémentaire du réseau en ligne |
