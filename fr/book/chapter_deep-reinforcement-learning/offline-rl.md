<!--en:2f930a8b-->
# Apprentissage par renforcement hors ligne

<!--en:0cc7f509-->
Jusqu'ici, chaque méthode de ce chapitre pouvait expérimenter dans l'environnement. Lorsque le Q-learning surestimait une action, l'agent finissait par l'exécuter, constatait le résultat et corrigeait sa table ; le planificateur de la :numref:`sec_model_based` ne faisait confiance à son modèle appris qu'au voisinage des états visités par ses propres épisodes, et collectait de nouveaux épisodes lorsqu'il en avait besoin. Supposons maintenant qu'il n'y ait plus de nouveaux épisodes. Un hôpital dispose d'années de dossiers de traitements, mais ne fera pas d'expériences sur ses patients. Une entreprise possède les journaux du système de recommandation qu'elle a déployé l'an dernier. Un laboratoire de robotique dispose d'heures de démonstrations téléopérées. Peut-on apprendre une politique à partir d'un tel enregistrement fixe uniquement, et quelle qualité peut-elle atteindre ?

<!--en:ef2bae7f-->
L'enregistrement a été collecté par une certaine *politique de comportement* $\pi_e$, et la cible du Q-learning ne dépend pas de qui a choisi l'action, de sorte que nous pouvons exécuter le Q-learning sur les transitions consignées. La difficulté survient ensuite. Pour faire mieux que la politique de comportement, la politique apprise doit privilégier des actions que la politique de comportement a rarement prises, or ce sont précisément celles dont la valeur repose sur le moins d'échantillons. Le maximum dans la cible retient les estimations les plus élevées, lesquelles sont souvent les plus chanceuses, et aucun nouvel essai ne viendra jamais les mettre à l'épreuve. Le remède, appelé *pessimisme*, se méfie d'une estimation à proportion du manque de données sur lequel elle s'appuie. C'est l'exact symétrique de l'optimisme qui guidait l'exploration à la :numref:`sec_exploration`.

<!--en:63bd9e2f-->
Nous travaillons sur le lac glissant de la :numref:`sec_valueiter`, dont l'optimum exact est connu, afin que chaque valeur prédite par une table apprise puisse être confrontée à la vérité. Nous demandons d'abord quelles règles de mise à jour peuvent exploiter les données d'une autre politique. Nous apprenons ensuite à partir de deux journaux fixes, mesurons de combien les prédictions dépassent ce que toute politique peut obtenir, et voyons ce que le pessimisme corrige et dans quels cas il est superflu.

<!--en:f42c105a-->
## Apprentissage à partir d'un enregistrement fixe

<!--en:b3c53532-->
### Cibles capables d'exploiter les données d'une autre politique

<!--en:3954d209-->
Les règles de mise à jour des deux derniers chapitres se répartissent en deux familles. Un gradient de politique est une espérance sur les propres trajectoires de la politique courante, de sorte que des échantillons issus d'une autre politique estiment une grandeur différente. REINFORCE et l'acteur-critique fonctionnent donc *sous la politique courante* (on-policy), et PPO n'étire un lot sur quelques époques qu'en corrigeant la probabilité de chaque action par un rapport. La cible du Q-learning $r + \gamma \max_{a'} \hat{Q}(s', a')$ dépend de la réaction de l'environnement à $(s, a)$, mais non de la politique qui a choisi $a$. Une transition collectée par une politique antérieure, par un autre agent ou dans un journal fixe constitue donc un échantillon valide de la même mise à jour de valeur, et le Q-learning est *hors politique* (off-policy). La :numref:`fig_rl_data_rules` présente côte à côte ces trois régimes d'utilisation des données.

<!--en:b5a22b83-->
![Trois régimes de données. (a) Sous la politique courante : chaque lot provient de la politique actuelle et devient obsolète après la mise à jour ; les rapports de PPO autorisent une réutilisation sur quelques époques. (b) Hors politique : un tampon conserve des transitions plus anciennes, car la cible de Bellman ne dépend pas de la politique qui les a collectées. (c) Hors ligne : un jeu de données fixe est parcouru de manière répétée, et aucune nouvelle transition ne met à l'épreuve les actions choisies par la politique déployée.](../img/mdl-rl-data-rules.svg)

<!--en:ddf5883c-->
SARSA, le cousin sous la politique courante du Q-learning présenté à la :numref:`sec_qlearning`, amorce sa cible sur l'action $a'$ effectivement prise par la politique de comportement en $s'$ plutôt que sur la meilleure action. Rappelons son erreur de différence temporelle issue de la :numref:`sec_qlearning` :

<!--en:8ac89a88-->
Moyennée sur $a' \sim \pi_e(\cdot \mid s')$, cette cible est la mise à jour d'espérance de Bellman de $\pi_e$, de sorte que SARSA apprend $Q^{\pi_e}$, c'est-à-dire les valeurs de la politique qui a collecté les données. Un journal provenant d'un tiers n'enseigne à SARSA que le comportement de ce tiers. Le Q-learning apprend $Q^*$ à partir de n'importe quel journal, et l'exercice :exref:`ex_qlearning-cliff-walking` de la :numref:`sec_qlearning` compare les deux côte à côte sur la falaise.

<!--en:06b062ee-->
Être hors politique ne signifie pas que n'importe quelles données suffisent. Une entrée de la table du Q-learning ne vaut que ce que valent les transitions qui l'alimentent : les paires choisies par la politique gloutonne, en chaque état qu'elle atteint, doivent avoir été essayées, et essayées assez souvent pour être estimées correctement. Cette exigence s'appelle la *condition de couverture*. En ligne, un agent remédie à une mauvaise couverture en explorant les zones où ses estimations sont incertaines. En *apprentissage par renforcement hors ligne* (offline reinforcement learning), l'agent reçoit un jeu de données fixe et rien d'autre :cite:`Levine.Kumar.Tucker.ea.2020`, si bien que tout repose sur la couverture du journal.

<!--en:382edc4e-->
### Deux journaux du lac glissant

<!--en:cb0e9a43-->
Le lac glissant comporte 16 cases et 4 actions. Onze cases ne sont ni un trou ni le but, de sorte que l'agent peut agir dans 44 paires état-action, et chaque déplacement glisse latéralement deux fois sur trois. L'expérimentateur connaît la table de transition du lac et la charge dans un `d2l.TabularMDP`, c'est-à-dire les tableaux $P(s' \mid s, a)$ et $r(s, a)$ de la :numref:`sec_mdp` ; les apprenants ci-dessous ne la voient jamais. Nous tirons 40 journaux de chaque type :

<!--en:0ebe2ebe-->
L'itération sur les valeurs de la :numref:`sec_valueiter` appliquée au vrai modèle fournit l'étalon : aucune politique ne peut obtenir plus que $V^*(s_0)$ depuis la case de départ. `greedy` transforme une table de valeurs d'actions en sa politique gloutonne, représentée sous forme de table de probabilités d'actions, et partage les ex æquo uniformément, comme le fait `d2l.epsilon_greedy` ; une règle qui attribuerait chaque ex æquo à la première action irait à gauche sur toute ligne de zéros. `mdp.policy_value` évalue exactement une telle table en résolvant les équations linéaires de Bellman $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$ de la :numref:`sec_valueiter`. Chaque valeur ci-dessous qu'une politique *obtient* est calculée de cette manière, sans déroulements simulés.

<!--en:4dbcc763-->
Le premier type de journal provient d'un agent dénué de toute compétence : 500 épisodes d'actions uniformément aléatoires. Il essaie chaque action partout, mais atteint rarement le but. Le second provient d'un opérateur compétent mais imparfait : 100 épisodes d'actions $\epsilon$-gloutonnes sur $Q^*$ avec $\epsilon = 0.2$, de sorte que l'opérateur choisit la meilleure action avec probabilité $0.8 + 0.2/4 = 0.85$ et une action aléatoire sinon. Nous l'appelons le journal *étroit*, car il concentre ses échantillons sur les choix de l'opérateur. `make_log` collecte un journal avec `d2l.rollout`, qui exécute une politique sur des épisodes complets et renvoie les transitions dans un `d2l.Batch` doté des champs `obs`, `act`, `rew`, `next_obs` et `term` ; la graine fixe le journal. `count` dénombre $n(s, a)$, le nombre d'essais de chaque paire dans le journal. Chaque élément de `logs` conserve également la table de probabilités d'actions de la politique de comportement, afin que nous puissions évaluer cette dernière :

<!--en:42c3e24e-->
L'agent aléatoire obtient $0.008$ depuis la case de départ, soit environ un vingtième de l'optimum $0.180$, mais ses 500 épisodes essaient chaque paire active, une paire typique étant visitée une quarantaine de fois. L'opérateur obtient $0.087$, soit près de la moitié de l'optimum, à partir d'un journal deux fois plus court. Il accumule ses échantillons sur ses propres choix, laisse deux paires sans aucun essai et ne fournit à une paire typique que huit échantillons. Couverture et compétence tirent dans des directions opposées, et nos deux journaux occupent les deux extrêmes.

<!--en:a1df4a35-->
### Décalage de distribution face à l'optimum exact

<!--en:30505c11-->
Le Q-learning s'exécute sur un journal comme il s'exécute sur un environnement. `offline_q_sweeps` mélange les transitions consignées, applique la mise à jour de la :numref:`sec_qlearning` avec le pas décroissant $1/(1 + 0.1\, n)$ de `d2l.q_learning`, où $n$ compte les mises à jour déjà subies par la paire, et répète l'opération sur 200 passages complets :

<!--en:1de5e643-->
Chaque passage revisitant les mêmes transitions, la table se stabilise en un point fixe qui ne dépend que du journal. Agrégeons le journal en un modèle estimé : $\hat{P}(s' \mid s, a)$ est la fraction des essais de $(s, a)$ qui ont abouti en $s'$, et $\hat{r}(s, a)$ leur récompense moyenne. Le point fixe est la table des valeurs d'actions optimales de ce *MDP empirique*, c'est-à-dire la table d'équivalence à la certitude de la :numref:`sec_qlearning`. `offline_q` la calcule directement par itération sur les valeurs sur le modèle compté. Son argument `kappa` est une pénalité par paire soustraite à l'intérieur de chaque mise à jour de Bellman, qui reste nulle tant que nous n'abordons pas le pessimisme plus loin. Une paire jamais essayée possède une ligne de zéros : elle ne mène nulle part et ne vaut rien. Le seuillage à zéro, la plus petite valeur qu'une politique puisse avoir sur ce lac puisque les récompenses ne sont jamais négatives, empêche la pénalité de faire descendre les valeurs sous ce plancher. Lorsque `kappa` est strictement positif, la fonction inflige aussi une pénalité infinie à toute paire non essayée, mais le seuillage la ramène au même plancher nul, de sorte que le pessimisme laisse les paires non essayées là où la table naïve les plaçait déjà :

<!--en:f948b945-->
La boucle incrémentale et la résolution directe concordent-elles ? Exécutons-les toutes deux sur le premier journal uniforme :

<!--en:2942d193-->
Les deux tables diffèrent de moins d'un centième sur chaque entrée, et leurs politiques gloutonnes obtiennent exactement le même retour. La boucle prend quelques secondes par journal contre quelques millisecondes pour la résolution directe ; les expériences qui suivent appellent donc `offline_q`. L'exercice :exref:`ex_offline-rl-dataset-size` étudie la vitesse à laquelle l'erreur résiduelle de la table diminue avec la taille du journal.

<!--en:e7c62b4e-->
Le second apprenant est le clonage de comportement de la :numref:`sec_imitation`, qui ajuste la politique ayant collecté le journal. Dans le cas tabulaire, l'entraînement par entropie croisée retrouve les fréquences d'actions du journal en chaque état ; `clone_policy` les compte donc directement et agit uniformément dans tout état que le journal n'a jamais visité. Un clone prédit ce que le journal a réalisé, soit le retour actualisé moyen de ses épisodes :

<!--en:26db761b-->
Sur chacun des 40 journaux de chaque type, nous ajustons la table naïve, celle sans pénalité, ainsi que le clone, et nous relevons ce que chacun prédit à la case de départ et ce que sa politique y obtient réellement. `fit_and_score` effectue ce calcul pour la table, pour n'importe quelle pénalité `kappa`, tandis que la méthode `episode_returns` de `Batch` fournit le retour actualisé de chaque épisode consigné, d'où la prédiction du clone :

<!--en:1cdc9338-->
`summary` affiche les médianes sur les 40 journaux, ainsi que le nombre de journaux sur lesquels la prédiction dépasse l'optimum et la valeur exacte propre de la politique ; `tally` compte sur combien de journaux la politique d'un apprenant obtient plus, moins ou autant que celle d'un autre :

<!--en:d495e091-->
Sur les journaux uniformes, la table naïve prédit plus que ce que sa propre politique obtient sur 36 des 40 journaux, et plus que ce que toute politique peut obtenir sur 28 ; la prédiction médiane vaut environ $0.20$, au-dessus de l'optimum $0.18$. Sur les journaux étroits, l'écart se creuse : la prédiction dépasse $V^*$ sur 39 des 40 journaux, avec une médiane de $0.25$, alors que les politiques n'obtiennent qu'environ $0.1$. Comparer ce qu'un apprenant prédit à ce que sa politique obtient effectivement constitue le diagnostic standard de l'apprentissage par renforcement hors ligne, et avec des réseaux profonds cet écart peut être bien plus vaste :cite:`Fujimoto.Meger.Precup.2019`.

<!--en:193df6b7-->
D'où proviennent ces prédictions gonflées ? Prenons le premier journal étroit, traçons chaque paire active essayée selon son effectif $n(s, a)$ en fonction de l'erreur $\hat{Q}(s, a) - Q^*(s, a)$ de la table naïve, et marquons la paire retenue par la politique gloutonne dans chaque case (en cas d'égalité entre deux actions, `argmax` marque la première tandis que `greedy` partage la probabilité ; les ex æquo parmi les choix retenus sont rares sur ces journaux) :

<!--en:5b305700-->
Toutes les paires comptant plus de vingt échantillons pèchent par excès, d'environ $0.05$ à $0.15$. Leurs propres transitions sont bien estimées, mais leurs cibles s'amorcent sur les valeurs des cases ultérieures, lesquelles portent les erreurs des cases qui les suivent, biaisées vers le haut par le maximum de chaque mise à jour aval. En dessous d'une dizaine d'échantillons, les erreurs s'étalent dans les deux sens, de $-0.15$ à $+0.26$, et les choix à faible effectif de la politique gloutonne incluent les deux plus grandes erreurs de la figure : deux choix reposent sur deux échantillons et un sur cinq, et deux d'entre eux sont surestimés de $0.26$ et $0.20$, soit davantage que l'optimum lui-même. Un seul journal pourrait relever d'une coïncidence ; nous regroupons donc les choix sur l'ensemble des 40 journaux étroits et comparons ceux qui reposent sur un à cinq échantillons à toutes les paires ayant un support aussi faible :

<!--en:6587a646-->
Environ un quart des choix de la politique gloutonne reposent sur cinq échantillons ou moins, et ces choix sont surestimés d'environ $0.2$, soit deux à trois fois l'erreur typique des paires d'effectif aussi réduit. Le maximum ne pioche pas au hasard parmi les paires peu représentées : il sélectionne celles dont l'erreur se trouve être positive – le biais de maximisation de la :numref:`subsec_dqn-max-bias` – et la mise à jour suivante propage leurs valeurs gonflées aux cases situées en amont. Ce décalage entre les actions contenues dans le journal et celles que choisit la politique apprise est le *décalage de distribution*. En ligne, il se corrigerait de lui-même : l'agent exécuterait l'action surestimée, recueillerait les transitions qui ramènent sa valeur vers le bas et passerait à autre chose. Hors ligne, le journal est immuable et l'erreur persiste.

<!--en:ec50538d-->
### Le clone et le raccordement

<!--en:f6326055-->
Le clone est presque calibré. Sa prédiction n'est autre que le retour moyen observé dans le journal, un estimateur sans biais de la valeur de la politique de comportement, dont la valeur du clone est très proche ; la prédiction se situe au-dessus de la valeur du clone sur environ la moitié des journaux et en dessous sur l'autre moitié. Sur les journaux uniformes, cette même propriété fait sa faiblesse : il reproduit une marche aléatoire et n'obtient que $0.01$.

<!--en:afd2fd00-->
La table naïve bat le clone sur la totalité des 40 journaux uniformes et obtient environ $0.14$, soit les trois quarts de l'optimum, à partir de données dont le collecteur n'obtenait que $0.008$. La raison tient à la mise à jour par transition. Supposons qu'un épisode aléatoire atteigne la case 10 avant de tomber dans un trou, tandis qu'un autre atteint cette même case 10 par un autre chemin puis glisse jusqu'au but (:numref:`fig_rl_stitching`). La mise à jour de Bellman évalue la case 10 d'après la suite du second épisode et remonte cette valeur le long du trajet du premier épisode, composant ainsi un chemin qu'aucun épisode individuel n'a emprunté. Cette composition s'appelle le *raccordement* (stitching), et c'est elle qui permet au Q-learning hors ligne de surpasser la politique ayant collecté ses données. Sur les journaux étroits, le clone devient une référence solide : il copie un opérateur qui obtient $0.087$ et atteint lui-même environ $0.09$, tandis que la table naïve, égarée par ses choix à faible support, ne le bat que sur 27 des 40 journaux.

<!--en:78161965-->
![Raccordement sur le lac. (a) Deux épisodes consignés passent par la case 10 (encadrée). Le premier (bleu) descend le long du bord gauche et finit dans le trou 11 ; le second (orange) longe la ligne supérieure et poursuit jusqu'au but. (b) La mise à jour par transition relie le début du premier épisode à la suite du second, formant un chemin qu'aucun épisode consigné n'a suivi.](../img/mdl-rl-stitching.svg)

<!--en:8fa19aaa-->
## Le pessimisme

<!--en:4f4d0fa3-->
### Un bandit à deux bras traité à la main

<!--en:e25527a6-->
Avant de modifier l'apprenant sur le lac, prenons le cas le plus simple possible. Un journal hors ligne pour un bandit manchot à deux bras contient 100 tirages du bras 1, qui rapporte toujours $1/2$, et un unique tirage du bras 2, qui rapporte $1$ avec probabilité $1/4$ et $0$ sinon. Supposons que cet unique tirage ait rapporté $1$, ce qui se produit une fois sur quatre. Le bras ayant la meilleure moyenne empirique est alors le bras 2, avec $1$ contre $0.5$, alors que le choisir ne rapporte en moyenne que $0.25$.

<!--en:a8864dce-->
Une *borne inférieure de confiance* soustrait à chaque moyenne empirique $\hat{r}(a)$ un rayon qui diminue avec le nombre de tirages $n(a)$ du bras. L'inégalité de Hoeffding, pour des récompenses dans $[0, 1]$, donne le rayon

<!--en:cc4828e8-->
pour $K$ bras et une probabilité d'échec $q$ : avec probabilité au moins $1 - q$, la vraie moyenne de chaque bras se situe à une distance au plus $b(a)$ de sa moyenne empirique. Pour $K = 2$ et $q = 0.1$, on obtient $b(1) = \sqrt{\log 40 / 200} \approx 0.136$ et $b(2) = \sqrt{\log 40 / 2} \approx 1.358$. Les bornes inférieures valent $0.5 - 0.136 = 0.364$ pour le bras 1 et $1 - 1.358 = -0.358$ pour le bras 2, si bien que la règle retient le bras 1 :cite:`Rashidinejad.Zhu.Ma.ea.2021`. En moyenne sur ce qu'aurait pu rapporter l'unique tirage, le meilleur bras empirique obtient $\frac34 \cdot 0.5 + \frac14 \cdot 0.25 \approx 0.44$, tandis que la règle de la borne inférieure obtient $0.5$ à coup sûr.

<!--en:878254ba-->
Le pessimisme a un coût. Si le bras 2 rapportait $0.7$ en moyenne et que sa moyenne empirique valait $0.7$, la règle continuerait à l'écarter tant que $0.7 - \sqrt{\log 40 / (2 n_2)}$ ne dépasse pas $0.364$, ce qui n'arrive qu'à partir de $n_2 = 17$ tirages. Un apprenant pessimiste renonce à de bonnes actions tant que les données ne s'en portent pas garantes.

<!--en:e09a48e7-->
### La pénalité en une ligne

<!--en:5e9272b0-->
L'apprenant du lac reçoit le même traitement. Chaque entrée de la table naïve fait la moyenne de $n(s, a)$ cibles bruitées, de sorte que son erreur d'échantillonnage décroît en $1/\sqrt{n(s, a)}$. Pour $\kappa > 0$, `offline_q` soustrait $\kappa/\sqrt{n(s, a)}$ à l'intérieur de chaque mise à jour de Bellman et seuille le résultat à zéro,

<!--en:11af50cb-->
La mise à jour est identique à la version naïve ; la seule différence réside dans la pénalité, maximale là où le journal est le plus clairsemé. Une paire jamais essayée demeure au plancher de zéro, avec ou sans pénalité. Cette formulation est la version tabulaire de l'itération sur les valeurs pessimiste :cite:`Jin.Yang.Wang.2021`. Ici, $\kappa$ est un facteur d'échelle libre plutôt que la constante de l'inégalité de Hoeffding, car les cibles d'une même paire s'amorcent sur les mêmes successeurs estimés et ne sont donc pas indépendantes.

<!--en:c577d488-->
Cette pénalité est le symétrique du bonus de la règle de borne supérieure de confiance de la :numref:`sec_exploration`, qui choisit le bras maximisant $\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}$. Les deux termes décroissent en $1/\sqrt{n}$ ; ils sont de signes opposés parce que la boucle de rétroaction diffère. En ligne, une estimation optimiste pousse l'agent à essayer l'action, et cet essai corrige l'estimation. Hors ligne, aucun essai n'est possible : la même incertitude est donc retranchée, et une action n'est retenue que lorsque les données l'étayent.

<!--en:a78be2ac-->
### Données étroites et données uniformes

<!--en:5c2eeed9-->
Exécutons à présent `offline_q`, c'est-à-dire la mise à jour de l':eqref:`eq_offline_pessimistic` avec $\kappa = 0.1$, sur les mêmes 80 journaux :

<!--en:bb964254-->
Sur les journaux étroits, le pessimisme tient la promesse du bandit. La prédiction redescend de $0.25$ à environ $0.13$ et ne dépasse plus l'optimum que sur 4 journaux. La politique obtient un meilleur retour que la table naïve sur 29 des 40 journaux et un moins bon sur 1 seul, avec une médiane d'environ $0.14$, et elle bat le clone sur 39 journaux sur 40.

<!--en:97b68437-->
Sur les journaux uniformes, cette même pénalité supprime la surestimation, sans aucune prédiction au-dessus de l'optimum, mais elle abaisse le retour sur 28 des 40 journaux et ne l'améliore que sur 4. Chaque action ayant été essayée des dizaines de fois, il y a peu d'estimations chanceuses dont il faille se prémunir, et une pénalité qui varie d'une paire à l'autre ne fait que modifier laquelle des actions bien étayées paraît la meilleure. La théorie de l'apprentissage hors ligne pessimiste précise quand attendre chacun de ces comportements : la garantie de l'apprenant par borne inférieure de confiance exige seulement que le journal couvre les paires de la politique *optimale*, et non toutes les paires :cite:`Rashidinejad.Zhu.Ma.ea.2021`. Le journal étroit couvre abondamment les choix de la politique optimale et faiblement tout le reste, là où le pessimisme est précieux ; un journal uniforme couvre tout, et la table naïve n'a besoin d'aucune protection.

<!--en:7cc44447-->
### Choix de la pénalité

<!--en:e7d8e68d-->
Quelle valeur donner à $\kappa$ ? Une valeur plus élevée rend la table plus prudente ; essayons $\kappa = 0.3$ sur les mêmes journaux :

<!--en:d4261d1b-->
À $\kappa = 0.3$, la valeur initiale est ramenée à zéro sur presque tous les journaux, et la politique fait moins bien que la table naïve sur 36 des 40 journaux étroits ainsi que sur la totalité des 40 journaux uniformes. La raison en est que la pénalité est prélevée à chaque mise à jour de Bellman, or une valeur est une somme actualisée le long d'un chemin. Sur un chemin dont les paires comptent chacune environ $n$ échantillons, ces prélèvements s'accumulent jusqu'à environ $\kappa / (\sqrt{n}\,(1 - \gamma))$ au plus, soit vingt fois la pénalité par pas pour $\gamma = 0.95$ ; comme les épisodes s'arrêtent au but ou dans un trou, la pénalité effectivement cumulée le long d'un chemin est moindre. Même cette borne reste inférieure à $V^*(s_0) = 0.18$ pour $\kappa = 0.3$ dès que chaque paire du chemin compte plus d'un millier d'échantillons, tandis que les journaux de 100 épisodes n'en contiennent que quelques centaines à la case de départ et beaucoup moins plus loin. Avec cinq fois plus de données issues du même opérateur, la pénalité par pas est divisée par $\sqrt{5}$. La plupart des paires le long du chemin optimal disposent alors de quelques centaines d'échantillons, en deçà du millier requis par la borne, et pourtant, comme le montre l'exercice :exref:`ex_offline-rl-how-much-pessimism`, $\kappa = 0.3$ n'y cause guère de tort : la pénalité réellement cumulée est déjà suffisamment faible. La pénalité doit être adaptée au volume de données, si bien que le choix de $\kappa$ est un problème de sélection de modèle.

<!--en:49991b7b-->
### Calibration et sélection de modèle

<!--en:75a22ff4-->
Toutes les comparaisons ci-dessus utilisaient le modèle exact du lac connu de l'expérimentateur, dont aucun déploiement hors ligne ne dispose. En pratique, on ne possède que le journal, et il faut estimer à partir de ce seul journal la performance d'une politique candidate pour chaque valeur de $\kappa$ ou chaque table apprise. Un premier estimateur repondère les épisodes consignés par le rapport de probabilités de chaque action sous la politique candidate et sous la politique de comportement. Son poids est le produit de ces rapports sur tout l'épisode – le produit même dont la variance explose avec l'horizon à la :numref:`sec_ppo` – et, pour une politique candidate gloutonne, la plupart des épisodes reçoivent un poids nul. Un second estimateur évalue la politique candidate dans le MDP empirique construit sur une partie mise de côté du journal, ce qui n'est fiable que là où cette partie couvre les choix de la politique candidate. La calibration peut être vérifiée partiellement : une table qui prédit davantage que le meilleur retour actualisé observé dans son propre journal est suspecte. Sur le lac, cette alerte ne se déclenche jamais : le meilleur épisode de chaque journal rapporte environ $0.5$ ou plus, bien au-dessus de toutes les prédictions de cette section. L'exercice :exref:`ex_offline-rl-what-you-cannot-measure` met ces deux estimateurs à l'épreuve sur les journaux uniformes.

<!--en:c25fbbb0-->
## Au-delà du cas tabulaire

<!--en:6d4ab51b-->
### Contrainte sur la politique ou les valeurs

<!--en:2591873f-->
Lorsque les états et les actions sont continus, on ne dispose plus d'effectifs de comptage, mais les deux réponses de cette section demeurent : maintenir la politique proche des actions étayées par le journal, ou abaisser la valeur des actions qui ne le sont pas. La première correspond à l'objectif régularisé par divergence KL de la :numref:`sec_regularized`, en prenant la politique de comportement pour référence. En chaque état, la politique maximise

<!--en:3b7c239b-->
et toute action que le journal n'a jamais prise reçoit une pénalité infinie. En pratique, $\pi_e$ est inconnue et remplacée par le journal. TD3+BC, par exemple, ajoute à l'objectif de l'acteur le carré de la distance entre l'action de la politique et l'action consignée :cite:`Fujimoto.Gu.2021`. À une constante additive près, cette distance quadratique est l'opposé de la log-vraisemblance de l'action consignée sous une gaussienne centrée sur l'action de la politique : ce terme fournit donc une estimation empirique de la divergence dans l'autre sens, $D_{\textrm{KL}}(\pi_e \Vert \pi)$. L'optimisation directe des préférences (DPO), qui clôt la section suivante, apprend à partir d'un jeu de données fixe de préférences entre paires de réponses sous la même contrainte, avec une politique de référence dans le rôle de $\pi_e$.

<!--en:cdaba0ae-->
La seconde réponse remplace $\kappa/\sqrt{n}$, qui requiert des comptages, par une pénalité qui n'utilise que les sorties du réseau. Le Q-learning conservateur (conservative Q-learning, CQL) ajoute à la perte de différence temporelle un terme qui abaisse les valeurs de toutes les actions en un état consigné et relève la valeur de l'action effectivement consignée ; pour des actions discrètes, ce terme s'écrit $\alpha_{\textrm{c}}\big(\log\sum_{a'} e^{Q(s, a')} - Q(s, a)\big)$ :cite:`Kumar.Zhou.Tucker.ea.2020`. La première partie de ce terme est un maximum souple sur les actions, de sorte que son gradient abaisse chaque valeur proportionnellement à son poids softmax : les actions qui paraissent les meilleures sont abaissées le plus fortement, que le journal les étaye ou non, et seule l'action consignée est relevée (:numref:`fig_rl_cql_push_pull`). Le :numref:`tab_rl_offline_families` met ces deux familles en regard de ce que cette section a réalisé par comptage.

<!--en:c1c09b85-->
![La pénalité conservatrice en un état consigné, avec six actions dont le journal contient $a_3$. (a) La pénalité est l'écart entre le maximum souple $\log\sum_{a'} e^{Q(s, a')}$ des valeurs (tirets) et la valeur de l'action consignée. (b) Un pas de gradient de taille unité sur la pénalité abaisse chaque valeur de son poids softmax, les valeurs les plus élevées diminuant le plus, et ajoute un à la valeur consignée, la seule qui augmente. La somme des variations est nulle.](../img/mdl-rl-cql-push-pull.svg)

<!--en:9595701d-->
:Deux familles de méthodes hors ligne et leurs équivalents sur le lac.

<!--en:c8f9ef2c-->
| famille | ce qu'elle contraint | dans cette section | représentant |

<!--en:6918034d-->
| contrainte de politique | la politique reste proche des actions consignées | le clone, à l'extrême | TD3+BC |

<!--en:23c2e267-->
| pénalité de valeur | les valeurs des actions non étayées sont abaissées | $\kappa/\sqrt{n}$ dans `offline_q` | CQL |

<!--en:eb2221b0-->
Une règle stricte n'autorisant dans le maximum que les actions présentes dans le journal ne changerait rien sur le lac : une paire jamais essayée vaut déjà zéro, le plancher, et ne remporte donc jamais le maximum. La difficulté venait d'un support trop faible, non d'une absence totale de support. Les lectures complémentaires de ce chapitre (:numref:`sec_deep_rl-further-reading`) comparent les méthodes profondes construites sur ces deux principes.

<!--en:b381d1ed-->
### Conditionnement par le retour

<!--en:83e46a25-->
Une troisième approche évite complètement l'opérateur maximum. Decision Transformer traite chaque trajectoire consignée comme une séquence de retours restants, d'états et d'actions, entraîne un modèle autorégressif à prédire chaque action et, au moment du test, le conditionne sur un retour souhaité élevé :cite:`Chen.Lu.Rajeswaran.ea.2021`. Un petit réseau conditionné sur le retour par simple apprentissage supervisé retrouve l'essentiel de ses performances, ce qui montre qu'une grande part du gain provient du conditionnement par le retour plutôt que de l'architecture séquentielle :cite:`Emmons.Eysenbach.Kostrikov.ea.2022`. Les méthodes conditionnées par le retour font jeu égal avec les méthodes fondées sur la valeur sur les bancs d'essai dont le journal contient déjà de bonnes trajectoires. Elles décrochent lorsqu'une bonne politique doit être assemblée par raccordement de fragments de différents épisodes, et peuvent échouer dans les environnements stochastiques, où un retour élevé dans le journal peut relever d'un coup de chance :cite:`Paster.McIlraith.Ba.2022,Brandfonbrener.Bietti.Buckman.ea.2022`.

<!--en:894ffea5-->
Le cas le plus élémentaire illustre cet échec. Dans une tâche à un seul pas, l'action A rapporte $1$ avec probabilité $1/2$ et $0$ sinon, tandis que l'action B rapporte toujours $0.6$ ; une politique de comportement uniformément aléatoire a enregistré de nombreuses fois les deux actions. Comme chaque épisode consigné de retour $1$ a choisi l'action A, une politique conditionnée sur le meilleur retour du journal choisit systématiquement A et obtient $0.5$, moins que le gain $0.6$ de B. La politique conditionnée par le retour imite les épisodes chanceux, alors qu'un apprenant par Q-learning fait la moyenne des issues de chaque action et retient B.

<!--en:2d03aff7-->
Nous savons désormais apprendre une politique à partir d'un journal fixe, comparer ce qu'elle prédit à ce qu'elle obtient réellement et distinguer une estimation bien étayée d'une estimation chanceuse. Le pessimisme améliore la table naïve lorsque le journal est étroit, mais doit être écarté lorsque le journal couvre tout l'espace. Les effectifs indiquent avec quelle régularité un journal couvre les paires, mais non s'il couvre celles de la politique optimale, et rien dans le journal ne détermine $\kappa$. En pratique, la solution courante consiste à sortir du cadre purement hors ligne : apprendre à partir du journal, puis collecter un peu de nouvelles données et affiner le modèle. L'une des idées de cette section rejoint la :numref:`sec_rl_sequences` : là-bas, DPO entraîne un modèle de langage sur un jeu de données fixe de préférences sous la contrainte KL présentée plus haut.

<!--en:30ac03ff-->
## Résumé

<!--en:acb0f7d6-->
L'apprentissage par renforcement hors ligne apprend une politique à partir d'un journal fixe, que seules des cibles hors politique telles que celle du Q-learning peuvent exploiter, et uniquement là où le journal couvre les paires retenues par la politique apprise. En l'absence d'interaction, le maximum de la mise à jour de Bellman sélectionne les actions à faible support dont l'estimation se trouve être trop élevée, sans qu'aucun nouvel essai vienne les corriger : sur le lac glissant, la table naïve prédit plus que l'optimum sur la plupart des journaux et obtient nettement moins qu'elle ne le prédit. Le pessimisme soustrait une pénalité d'incertitude $\kappa/\sqrt{n}$ au sein de la mise à jour, symétrique exact du bonus d'exploration. Il améliore la politique lorsque le journal est étroit mais coûte du retour lorsque le journal couvre déjà toutes les actions, et son échelle doit être choisie sans l'évaluation exacte sur laquelle s'appuyaient nos expériences. Les méthodes hors ligne profondes contraignent la politique à rester proche des actions consignées ou pénalisent les valeurs non étayées, tandis que les méthodes conditionnées par le retour évitent l'opérateur maximum au prix d'une capacité de raccordement réduite et d'une sensibilité aux épisodes chanceux.

<!--en:2294243a-->
## Exercices

<!--en:59fd218d-->
1. [code] **Dosage du pessimisme.** Réexécutez `offline_q` pour $\kappa \in \{0, 0.02, 0.05, 0.1, 0.2, 0.3, 1\}$ sur les journaux uniformes et étroits, ainsi que sur deux autres séries de 40 journaux chacune : 500 épisodes de l'opérateur à $\epsilon = 0.2$, et 100 épisodes d'un opérateur à $\epsilon = 0.1$.
    1. Pour chaque type de journal, tracez la valeur exacte médiane de la politique gloutonne en fonction de $\kappa$, en figurant la valeur du clone par une droite horizontale. Où la pénalité aide-t-elle, où est-elle indolore et où nuit-elle ?
    1. Que fait la politique gloutonne pour $\kappa = 1$, et dans quelle mesure sa prédiction est-elle calibrée ? Qu'indique ce cas sur l'usage de la calibration comme critère de choix de $\kappa$ ?
    1. Comment le meilleur $\kappa$ évolue-t-il lorsque le journal passe de 100 à 500 épisodes du même opérateur ? Reliez votre réponse à la borne $\kappa / (\sqrt{n}\,(1 - \gamma))$ sur la pénalité cumulée, et expliquez pourquoi la pénalité effectivement accumulée est plus petite.
    1. Quelle information avez-vous utilisée pour trouver le meilleur $\kappa$ dont ne dispose pas un déploiement hors ligne réel ?
   :exlabel:`ex_offline-rl-how-much-pessimism`

<!--en:ddbfa5ec-->
1. **Conditionner sur la chance.** L'apprentissage supervisé conditionné par le retour, forme tabulaire la plus simple de Decision Transformer, agit dans l'état $s$ pour un retour cible $g$ selon la distribution empirique des actions du journal parmi les épisodes ayant atteint $g$, soit $\pi(a \mid s, g) = P_{\mathcal{D}}(a \mid s, G = g)$ :cite:`Brandfonbrener.Bietti.Buckman.ea.2022`. Reprenez la tâche à un pas du texte, mais en faisant rapporter $1$ à l'action A avec probabilité $p$.
    1. Pour quelles valeurs de $p$ le conditionnement sur le meilleur retour du journal sélectionne-t-il l'action optimale ?
    1. Qu'apprend le Q-learning hors ligne à partir des mêmes données, et pourquoi les épisodes chanceux ne l'égarent-ils pas ?
    1. [code] Sur le lac glissant, ne conservez dans chaque journal uniforme que les épisodes ayant atteint le but, clonez-les avec `clone_policy` et évaluez exactement la politique obtenue. Comment se compare-t-elle au clone du journal complet et à la table naïve ? Laquelle des deux limites du conditionnement par le retour mentionnées dans le texte cette comparaison met-elle en évidence ?

<!--en:b4fba1bc-->
1. [code] **Taille du jeu de données et plancher d'erreur.** Chaque entrée de la table naïve fait la moyenne de $n(s, a)$ cibles, ce qui suggère des erreurs décroissant en $1/\sqrt{n}$. Tirez cinq journaux uniformes de $100$, $500$ et $2{,}000$ épisodes chacun. Regroupez les effectifs $n$ des paires actives et leurs erreurs absolues $e = |\hat{Q} - Q^*|$, puis calculez la médiane de $e\sqrt{n}$ pour $n$ dans $[1, 10)$, $[10, 30)$, $[30, 100)$ et $[100, \infty)$. La quantité $e\sqrt{n}$ reste-t-elle constante ? Si elle croît avec $n$, c'est que les erreurs décroissent plus lentement qu'en $1/\sqrt{n}$. Expliquez ce résidu à partir de la cible d'une paire abondamment échantillonnée : que contient cette cible en plus des propres échantillons de la paire, et comment son erreur diminue-t-elle lorsque le journal grandit ?
   :exlabel:`ex_offline-rl-dataset-size`

<!--en:3ef72739-->
1. **Pessimisme dans un bandit à deux bras.** ● Un journal hors ligne pour un bandit à deux bras contient $n_1$ tirages du bras 1, qui rapporte toujours $1/2$, et $n_2$ tirages du bras 2, qui rapporte $1$ avec probabilité $1/4$ et $0$ sinon. Notons $r(a)$ la récompense moyenne du bras $a$, $\hat{r}(a)$ sa moyenne empirique et $a^*$ le meilleur bras. En cas d'égalité, on choisit le bras 1.
    1. Le meilleur bras empirique maximise $\hat{r}(a)$. Calculez la probabilité qu'il s'agisse du bras 2, ainsi que le manque à gagner espéré $r(a^*) - r(\hat{a})$, pour $n_2 \in \{1, 5, 20\}$. Comment la réponse dépend-elle de $n_1$ ?
    1. La règle de borne inférieure de confiance du texte sélectionne $\hat{a} = \operatorname{argmax}_a \hat{r}(a) - b(a)$ avec $b(a) = \sqrt{\log(2K/q) / (2 n(a))}$. Supposons que chaque bras ait été tiré au moins une fois. Utilisez l'inégalité de Hoeffding, telle qu'énoncée dans l'exercice :exref:`ex_qlearning-ucb-logarithmic-regret` de la :numref:`sec_exploration`, ainsi qu'une borne de l'union pour montrer que $r(a^*) - r(\hat{a}) \leq 2 b(a^*)$ avec probabilité au moins $1 - q$.
    1. La règle optimiste $\operatorname{argmax}_a \hat{r}(a) + b(a)$ a la forme de la règle de borne supérieure de confiance. Établissez la borne analogue pour cette règle. De quel effectif la borne dépend-elle désormais, et pourquoi cette dépendance est-elle bénigne en ligne mais néfaste hors ligne ?
    1. Supposons maintenant que le bras 2 rapporte $1$ avec probabilité $0.7$, et prenons $n_1 = 100$ et $q = 0.1$. Pour $n_2 \in \{5, 10, 17, 30\}$, calculez la probabilité exacte que chacune des deux règles – le meilleur bras empirique et la borne inférieure – sélectionne le bras 2, ainsi que la récompense espérée de chaque règle. Comparez avec la partie (a), où le bras 2 était le moins bon : contre quoi le pessimisme protège-t-il, et quel en est le prix ?

<!--en:3768d179-->
1. [code] **Évaluation sans simulateur.** ● Toutes les comparaisons de cette section ont évalué exactement les politiques apprises dans le vrai modèle, ce qu'un véritable déploiement hors ligne ne peut pas faire. L'échantillonnage préférentiel ordinaire estime la valeur d'une politique cible $\pi$ à partir de $m$ épisodes d'une politique de comportement $\pi_e$ par $\frac{1}{m} \sum_i w_i G_i$, et l'échantillonnage préférentiel pondéré par $\sum_i w_i G_i / \sum_i w_i$, où $G_i$ est le retour actualisé de l'épisode $i$ et $w_i = \prod_t \pi(a_t \mid s_t) / \pi_e(a_t \mid s_t)$ le produit sur ses pas.
    1. Pour la politique gloutonne issue de la table naïve du premier journal uniforme, combien des 500 épisodes du journal reçoivent un poids non nul ? Expliquez ce nombre au vu de la longueur des épisodes.
    1. Évaluez plutôt la version $\epsilon$-gloutonne de la table naïve de chaque journal uniforme, avec $\epsilon = 0.3$, sur le journal même qui a servi à l'entraîner. Calculez les deux estimations ainsi que la taille d'échantillon effective $(\sum_i w_i)^2 / \sum_i w_i^2$ des poids, et comparez ces estimations à la valeur exacte `mdp.policy_value(pi)[0]`, que seul l'expérimentateur peut calculer. Pour une politique cible fixée, l'échantillonnage préférentiel ordinaire est sans biais. Comment la dispersion des poids explique-t-elle les erreurs des deux estimations ?
    1. L'un ou l'autre de ces estimateurs aurait-il pu sélectionner $\kappa$ de manière fiable dans l'exercice :exref:`ex_offline-rl-how-much-pessimism` ?

    *Adapté de Richard S. Sutton et Andrew G. Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf), section 5.5.*
   :exlabel:`ex_offline-rl-what-you-cannot-measure`

<!--en:ee3f6dde-->
1. **Q-learning conservateur tabulaire.** ●● Le Q-learning conservateur :cite:`Kumar.Zhou.Tucker.ea.2020` ajoute à l'erreur de Bellman quadratique un terme qui abaisse les valeurs sous une distribution d'actions choisie $\mu(a \mid s)$ et les relève sous la distribution empirique d'actions du journal $\hat{\pi}_e(a \mid s) = n(s, a) / n(s)$, où $n(s) = \sum_a n(s, a)$. Dans une table, une itération choisit
   $$
   \begin{aligned}
   \hat{Q}_{k+1} &= \operatorname*{argmin}_Q\; \alpha_{\textrm{c}} \Big( \mathbb{E}_{s \sim \mathcal{D},\, a \sim \mu(\cdot \mid s)}\big[Q(s, a)\big] - \mathbb{E}_{(s, a) \sim \mathcal{D}}\big[Q(s, a)\big] \Big) \\
   &\quad + \frac{1}{2} \mathbb{E}_{(s, a) \sim \mathcal{D}} \Big[ \big( Q(s, a) - \hat{\mathcal{T}} \hat{Q}_k(s, a) \big)^2 \Big],
   \end{aligned}
   $$
   où $\mathbb{E}_{\mathcal{D}}$ désigne la moyenne sur les transitions du journal, $\alpha_{\textrm{c}} > 0$ règle l'intensité de la pénalité, et $\hat{\mathcal{T}} \hat{Q}_k(s, a)$ fait la moyenne de la cible du Q-learning $r + \gamma \max_{a'} \hat{Q}_k(s', a')$ sur les transitions issues de $(s, a)$ dans le journal. Supposons que $\mu(a \mid s) > 0$ uniquement là où $n(s, a) > 0$ ; sinon, l'objectif n'est pas borné inférieurement.
    1. Montrez que toute paire vérifiant $n(s, a) > 0$ satisfait
       $$\hat{Q}_{k+1}(s, a) = \hat{\mathcal{T}} \hat{Q}_k(s, a) - \alpha_{\textrm{c}} \Big( \frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1 \Big).$$
       Quelles paires la pénalité abaisse-t-elle, et lesquelles relève-t-elle ?
    1. Posons $\mu = \pi$ pour une certaine politique $\pi$. Montrez qu'une itération abaisse $\sum_a \pi(a \mid s) \hat{Q}_{k+1}(s, a)$ d'une quantité $\alpha_{\textrm{c}} \big( \sum_a \pi(a \mid s)^2 / \hat{\pi}_e(a \mid s) - 1 \big)$ par rapport à la même moyenne appliquée à la cible de Bellman, et que cette quantité est positive ou nulle.
    1. Prenez pour $\mu$ la politique gloutonne de la table naïve du premier journal étroit. Pour ses paires actives, tracez la pénalité CQL de la partie (a) et la pénalité $\kappa / \sqrt{n(s, a)}$ de `offline_q` en fonction de $n(s, a)$. À quelle propriété des données chaque pénalité réagit-elle, et quelles paires les deux pénalités traitent-elles différemment ?

<!--en:020c9d61-->
[Discussions](https://d2l.discourse.group/t/36806)

<!--en:00f52c3d-->
Apprentissage par renforcement hors ligne : décalage de distribution et pessimisme<br>**jeux de données fixes · raccordement de trajectoires · extrapolation hors distribution · bornes inférieures de confiance · CQL et contraintes de politique**

<!--en:a480379a-->
::: {.slide title="Apprendre lorsqu'aucune nouvelle action ne peut être essayée"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:2b5ccfa1-->
- **Cadres purement hors ligne :** dossiers cliniques, systèmes de recommandation et journaux de téléopération robotique fournissent un jeu de données fixe $\mathcal{D}$ avec **zéro interaction supplémentaire avec l'environnement**.

<!--en:8ebf5f4e-->
- **Biais de maximisation non corrigé :** sur 100 épisodes étroits de FrozenLake ($V^*(s_0) = 0.180$), le Q-learning hors ligne naïf prédit **$0.25$** tout en n'obtenant que **$0.11$**, car aucun déroulement ne vient réfuter les actions chanceuses à faible support.

<!--en:7434d8f9-->
::: {.slide title="Trois régimes de données : sous la politique courante, hors politique et hors ligne"}

<!--en:9bcb4542-->
[Compatibilité des données et des cibles]{.kicker}

<!--en:8f4d4475-->
- **Sous la politique courante (REINFORCE, A2C, PPO) :** exige des trajectoires issues de la politique actuelle $\pi_\theta$ ; les rapports $\rho_t$ n'étirent un lot que sur quelques époques.

<!--en:6c181ba6-->
- **TD sous la politique courante ($\delta_{\textrm{SARSA}} = r + \gamma Q(s', a') - Q(s, a)$) :** comme $a' \sim \pi_e(\cdot \mid s')$, SARSA sur un journal fixe converge vers $Q^{\pi_e}$ (évaluation du collecteur, sans amélioration).

<!--en:f5c0a2be-->
- **Optimalité hors politique ($r + \gamma \max_{a'} Q(s', a')$) :** ne dépend pas de $\pi_e$ et vise $Q^*$, à condition que $\mathcal{D}$ vérifie la **condition de couverture** sur toutes les paires visitées par la politique gloutonne.

<!--en:b35c598f-->
::: {.slide title="Deux journaux fixes sur FrozenLake glissant"}

<!--en:1d93fbaf-->
[Banc d'essai expérimental]{.kicker}

<!--en:d925f941-->
Sur le lac glissant FrozenLake $4 \times 4$ ($11$ cases non terminales $\times 4$ actions $= 44$ paires actives, valeur optimale exacte au départ $V^*(s_0) = 0.180$), on génère 40 jeux de données pour chacune de deux politiques de comportement contrastées :

<!--en:b6bba99b-->
- **Compromis entre couverture et compétence :**
  - **Journal uniforme (500 épisodes aléatoires) :** retour de comportement médiocre ($0.008$), mais essaie les $44/44$ paires actives avec un support médian $n(s, a) = 42$.
  - **Journal étroit (100 épisodes experts $\epsilon$-gloutons, $\epsilon = 0.2$) :** bon retour de comportement ($0.087$), mais concentre $85\%$ de ses actions sur $\pi^*$, laissant un support médian de seulement $8$ échantillons par paire.

<!--en:d0c882ba-->
::: {.slide title="Parcourir un journal fixe avec le Q-learning tabulaire"}

<!--en:dfd24976-->
[Q-learning hors ligne incrémental]{.kicker}

<!--en:97670018-->
On peut exécuter le Q-learning tabulaire standard (`offline_q_sweeps`) sur un journal fixe $\mathcal{D}$ en mélangeant les transitions enregistrées sur 200 époques avec un pas décroissant $\alpha_n = 1/(1 + 0.1 n(s, a))$ :

<!--en:5563fa44-->
::: {.slide title="Équivalence à la certitude : résoudre le MDP empirique"}

<!--en:634596ab-->
[Le point fixe empirique]{.kicker}

<!--en:8db10f11-->
Comme chaque passage revisite exactement les mêmes transitions consignées, le Q-learning incrémental converge vers la table de valeurs optimale du **MDP empirique** du journal ($\hat{P}(s' \mid s, a) = n(s, a, s')/n(s, a)$, $\hat{r}(s, a) = \sum r / n(s, a)$) :

<!--en:a0b2de32-->
::: {.slide title="Équivalence à la certitude : résoudre le MDP empirique (vérification)"}

<!--en:634596ab-2-->
[Le point fixe empirique]{.kicker}

<!--en:119ffd2d-->
Sur un journal de 500 épisodes (environ 4000 transitions) issu de la politique uniforme, les passages incrémentaux et la résolution directe concordent :

<!--en:5c02a558-->
::: {.slide title="Clonage de comportement et raccordement de trajectoires"}

<!--en:2d32e5c8-->
[Raccordement de sous-trajectoires]{.kicker}

<!--en:deba1571-->
- **Clonage de comportement (`clone_policy`) :** copie les fréquences empiriques $\hat{\pi}_e(a \mid s) = n(s, a)/n(s)$ sans amélioration.

<!--en:5dbdfd65-->
- **Raccordement de trajectoires :** les mises à jour de Bellman propagent vers l'amont, le long du préfixe rapide de l'épisode 1, la suite menant au but depuis la case 10 dans l'épisode 2.

<!--en:e7372c1b-->
::: {.slide title="Q-learning hors ligne naïf face au clonage de comportement"}

<!--en:343fa0a9-->
[Comparaison empirique]{.kicker}

<!--en:f89024af-->
Comparaison entre ce que chaque apprenant **prédit** à la case de départ ($\max_a \hat{Q}(s_0, a)$) et ce que sa politique **obtient réellement** ($V^\pi(s_0)$ résolu exactement dans le vrai MDP) sur 40 journaux uniformes et 40 journaux étroits :

<!--en:146425cf-->
- **Raccordement de trajectoires sur journaux uniformes :** le clonage de comportement copie une marche aléatoire et obtient **$0.01$**, tandis que le Q-learning naïf raccorde les bons segments de différents épisodes aléatoires pour obtenir **$0.14$** (battant le clone sur $40/40$ journaux).

<!--en:c67f6ffc-->
- **Surestimation sur journaux étroits :** le Q-learning naïf prédit **$0.25 > V^* = 0.18$** sur $39/40$ journaux étroits tout en n'obtenant que **$0.11$** (dépassant de peu le score de $0.09$ du clone sur $27/40$ journaux).

<!--en:bd1aa539-->
::: {.slide title="Origine des prédictions gonflées"}

<!--en:ef4e9d12-->
[Choix hors distribution]{.kicker}

<!--en:25b030e0-->
- Tracer l'erreur d'estimation $\hat{Q}(s, a) - Q^*(s, a)$ en fonction du nombre d'échantillons $n(s, a)$ de chaque paire sur le premier journal étroit révèle pourquoi le Q-learning naïf échoue :

<!--en:d23c2d9c-->
- Pour les paires peu échantillonnées ($n \le 10$), les transitions empiriques présentent une variance énorme, étalant les erreurs de $-0.15$ à **$+0.26$**.

<!--en:5074c256-->
- L'opérateur glouton $\operatorname{argmax}_a \hat{Q}(s, a)$ sélectionne systématiquement les paires à faible support ($n = 2$ ou $n = 5$) qui ont bénéficié d'erreurs positives chanceuses.

<!--en:0f2fb0e9-->
::: {.slide title="Regrouper les choix gloutons sur les 40 journaux étroits"}

<!--en:17b075e2-->
[Mesure du décalage de distribution]{.kicker}

<!--en:87400ca6-->
Le regroupement des paires état-action retenues par la politique gloutonne sur les 40 jeux de données étroits confirme que l'opérateur $\max_a$ agit comme un filtre sélectionnant des actions rares et surestimées :

<!--en:2d926f7b-->
**Décalage de distribution hors ligne :** pas moins de **$23\%$ des choix de la politique gloutonne** reposent sur $1$ à $5$ transitions consignées, avec une erreur médiane par excès de **$+0.22$** (supérieure à la vraie valeur optimale $V^*(s_0) = 0.180$ elle-même). Comme le journal est figé, aucun déroulement en ligne ne vient jamais réfuter ces valeurs fantômes.

<!--en:32ec57e8-->
::: {.slide title="Pessimisme sous incertitude : un bandit à deux bras"}

<!--en:95a92155-->
[Bornes inférieures de confiance]{.kicker}

<!--en:709237c1-->
- **Argmax empirique naïf :** piégé par 1 tirage chanceux du bras 2 ($\hat{r}(2) = 1.0$, vraie moyenne $0.25$), pour un retour espéré de $0.4375$.

<!--en:bea038e5-->
- **Borne inférieure de confiance (LCB) :** soustrait le rayon d'incertitude $b(1) = 0.136$ face à $b(2) = 1.358$, sélectionnant prudemment le bras 1 bien étayé ($+0.364 > -0.358$).

<!--en:bdd5a639-->
::: {.slide title="Itération sur les valeurs pessimiste sur le lac"}

<!--en:5b80a234-->
[Pessimisme tabulaire]{.kicker}

<!--en:18af06c9-->
Dans un MDP, l'**itération sur les valeurs pessimiste** (Jin, Yang et Wang, 2021) soustrait une pénalité en inverse de racine carrée de l'effectif $\kappa / \sqrt{n(s, a)}$ à l'intérieur de chaque mise à jour de Bellman (avec seuillage au plancher connu $0$ de l'environnement) :

<!--en:28aef53f-->
- **Image miroir de l'exploration UCB (§{sec_exploration}) :** en ligne, UCB *ajoute* $+\kappa \sqrt{\log t / n(s, a)}$ pour inciter l'agent à visiter les paires incertaines et recueillir des données correctrices ; hors ligne, LCB *soustrait* $-\kappa / \sqrt{n(s, a)}$ pour éloigner la politique des paires peu étayées où aucune nouvelle donnée n'arrivera jamais.

<!--en:09bec38a-->
::: {.slide title="Quand le pessimisme aide et quand il nuit"}

<!--en:764d8e2e-->
[Journaux étroits et uniformes]{.kicker}

<!--en:810bc883-->
L'exécution de l'itération sur les valeurs pessimiste à $\kappa = 0.1$ sur les 40 journaux étroits et les 40 journaux uniformes illustre exactement la frontière théorique du pessimisme hors ligne (Rashidinejad et al., 2021) :

<!--en:c55c2199-->
- **Sur les journaux experts étroits ($\kappa = 0.1$ l'emporte) :** élimine la surestimation ($0.25 \to 0.13$), bat le Q-learning naïf sur **$29/40$ journaux** (ne perdant que sur $1$) et bat le clonage de comportement sur **$39/40$ journaux**.

<!--en:dd957bca-->
- **Sur les journaux aléatoires uniformes ($\kappa = 0.1$ nuit) :** lorsque chaque paire est déjà bien couverte ($n \approx 42$), il n'y a pas de valeurs aberrantes chanceuses à faible support à élaguer, et les pénalités d'effectifs inégaux faussent les vraies différences de valeur (défaite face au Q-learning naïf sur $28/40$ journaux).

<!--en:ee723c4f-->
::: {.slide title="Excès de pessimisme et dilemme de la sélection de modèle hors ligne"}

<!--en:34a4af66-->
[Choisir kappa]{.kicker}

<!--en:811385d1-->
Que se passe-t-il si l'on pousse la pénalité jusqu'à $\kappa = 0.3$ sur les journaux étroits de 100 épisodes ?

<!--en:58ae8850-->
- **Coût cumulé sur l'horizon :** comme $-\kappa/\sqrt{n(s,a)}$ est retranché à *chaque* étape de mise à jour, les pénalités s'accumulent le long d'une trajectoire jusqu'à $\sim \frac{\kappa}{\sqrt{n}(1 - \gamma)} = 20 \frac{\kappa}{\sqrt{n}}$, écrasant la valeur initiale à $0.00$ pour $\kappa = 0.3$.

<!--en:508d448f-->
- **Difficulté du réglage de $\kappa$ hors ligne :** sans simulateur, l'évaluation hors politique par poids d'importance de trajectoire $\prod_t \frac{\pi(a_t \mid s_t)}{\pi_e(a_t \mid s_t)}$ attribue un poids $0$ à la plupart des épisodes sous une politique déterministe et voit sa variance exploser sur les autres.

<!--en:f6e78aab-->
::: {.slide title="RL profond hors ligne : contraintes de politique et pénalités de valeur"}

<!--en:0c75face-->
[Au-delà des comptages tabulaires]{.kicker}

<!--en:e31b8e4f-->
- **1. Contraintes de politique (TD3+BC, IQL, DPO) :** maintiennent $\pi(\cdot \mid s)$ proche de la politique de comportement $\pi_e(\cdot \mid s)$ au moyen d'une divergence KL ou d'une pénalité $L_2$ sur les actions.

<!--en:820058ca-->
- **2. Q-learning conservateur (CQL ; Kumar et al., 2020) :** ajoute $\alpha_{\textrm{c}}\mathbb{E}_s[\log\sum_{a'} e^{Q_w(s,a')} - Q_w(s, a_{\textrm{log}})]$ pour abaisser toutes les valeurs d'actions (en supprimant les pics hors distribution) tout en relevant les actions du journal à proportion de $\hat{\pi}_e(a \mid s)$.

<!--en:a5736104-->
::: {.slide title="Modélisation de séquences conditionnée par le retour et ses pièges"}

<!--en:7c1baf25-->
[Conditionnement par le retour]{.kicker}

<!--en:0ff26c1e-->
**Decision Transformer** (Chen et al., 2021) contourne entièrement les mises à jour de Bellman et l'opérateur $\max_{a'}$ en entraînant un modèle de séquence autorégressif sur $(g_0, s_0, a_0, g_1, s_1, a_1, \dots)$ afin de prédire $a_t$ étant donné un retour restant souhaité $g_t$ :

<!--en:23915724-->
- **Avantage (absence de triade mortelle) :** simple perte supervisée d'entropie croisée ou d'erreur quadratique moyenne sur les séquences consignées, sans amorçage de Bellman ni divergence de valeurs hors distribution.

<!--en:1be4844d-->
- **Limite 1 (faible raccordement) :** conditionné sur un retour élevé $g$, le modèle imite des trajectoires entières ayant atteint $g$ au lieu de raccorder des sous-trajectoires issues d'épisodes ayant échoué.

<!--en:b1b9095f-->
- **Limite 2 (piège de la chance stochastique) :** dans un bandit à 1 pas où l'**action A** rapporte $1$ avec probabilité $0.5$ ($0$ sinon, moyenne $0.5$) et l'**action B** rapporte de façon déterministe $0.6$ :
  - Chaque épisode consigné ayant obtenu le retour $g = 1.0$ avait choisi l'action A.
  - Conditionner sur le retour maximal $g = 1.0$ sélectionne donc l'action A ($0.50$) au lieu de l'action optimale B ($0.60$).

<!--en:fc9fefcc-->
::: {.slide title="Vérification des acquis : raccordement, seuils LCB et CQL"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:9e55f275-->
Vérifier la maîtrise des principes fondamentaux du RL hors ligne :

<!--en:b32c4788-->
1. **Calibration face au retour :** sur les journaux aléatoires uniformes de FrozenLake, pourquoi le clonage de comportement est-il parfaitement calibré ($\text{pred } 0.01 \approx \text{earned } 0.01$) tout en étant plus de dix fois moins performant que le Q-learning hors ligne naïf ($\text{earned } 0.14$) ?

<!--en:a4167b05-->
2. **Support minimal pour LCB :** dans le bandit à 2 bras ($b(a) = \sqrt{\log 40 / (2n(a))}$, LCB du bras 1 $= 0.364$), si le bras 2 a pour moyenne empirique $\hat{r}(2) = 0.70$, pourquoi la règle LCB rejette-t-elle le bras 2 à $n(2) = 10$ tirages mais l'accepte-t-elle à $n(2) = 17$ tirages ?

<!--en:f22563cb-->
3. **Point fixe de CQL tabulaire :** en CQL tabulaire, une itération pose $\hat{Q}(s, a) = \hat{\mathcal{T}}\hat{Q}(s, a) - \alpha_{\textrm{c}}\big(\frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1\big)$. Quelles paires état-action voient leur valeur abaissée, et lesquelles voient leur valeur relevée ?

<!--en:557b98b6-->
**Réponses :**

<!--en:4b6eb8ff-->
1. Le clonage de comportement estime le retour moyen du collecteur aléatoire sans aucun biais lié à $\max_a$ ; le Q-learning hors ligne **raccorde** un épisode aléatoire ayant atteint une case intermédiaire avec un *autre* épisode ayant rejoint le but depuis cette case.

<!--en:0c6e0ed9-->
2. À $n(2) = 10$, $0.70 - \sqrt{\log 40 / 20} = 0.70 - 0.430 = \mathbf{0.270 < 0.364}$ ; à $n(2) = 17$, $0.70 - \sqrt{\log 40 / 34} = 0.70 - 0.329 = \mathbf{0.371 > 0.364}$.

<!--en:b38d171d-->
3. Les actions choisies par $\mu$ *plus souvent* que dans le journal de comportement ($\mu(a \mid s) > \hat{\pi}_e(a \mid s)$) sont **abaissées**, tandis que les actions fréquentes dans le journal ($\mu(a \mid s) < \hat{\pi}_e(a \mid s)$) sont **relevées**.

<!--en:6789a403-->
::: {.slide title="Résumé : méthodes d'apprentissage par renforcement hors ligne"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:1d065aef-->
| Méthode | Objectif optimisé | Capacité de raccordement | Protection contre les actions OOD | Comportement sur journaux étroits et uniformes |

<!--en:5d1edee0-->
| **Clonage de comportement (BC)** | Supervisé $\max_\pi \mathbb{E}_{\mathcal{D}}[\log \pi(a \mid s)]$ | **Aucune** | Complète (reste sur $\hat{\pi}_e$) | Solide sur journaux experts étroits ($0.09$), échoue sur journaux uniformes ($0.01$) |

<!--en:4944aef5-->
| **SARSA hors ligne** | TD sous la politique courante $r + \gamma Q(s', a'_{\textrm{log}})$ | **Aucune** | Évalue $Q^{\pi_e}$ uniquement | Converge vers la valeur du collecteur sans l'améliorer |

<!--en:da9fc920-->
| **Q-learning hors ligne naïf** | Bellman empirique $\max_{a'} \hat{Q}(s', a')$ | **Élevée** | **Aucune** (choisit des paires rares chanceuses) | Excellent sur journaux uniformes ($0.14$), surestime sur journaux étroits ($0.25$ contre $0.11$) |

<!--en:626dd8a7-->
| **Q pessimiste / CQL** | Pénalise la cible par $-\kappa/\sqrt{n}$ ou log-sum-exp | **Élevée** | **Forte** (réprime les paires rares) | Gagne sur journaux étroits ($0.14$, bat BC sur $39/40$) ; nuit si excessif |

<!--en:8cf430c7-->
| **Conditionnement par le retour (DT)** | Autorégressif $\pi(a_t \mid s_{\le t}, g_{\le t})$ | **Limitée** | Évite l'opérateur $\max_{a'}$ | Vulnérable au biais stochastique de « trajectoire chanceuse » |
