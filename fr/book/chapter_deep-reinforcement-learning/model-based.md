<!--en:01465484-->
# Modèles appris et planification

<!--en:8c8a5af5-->
L'acteur-critique souple est parvenu à redresser le pendule au bout de quelques milliers de transitions, en utilisant chacune d'elles exactement de la même manière : comme cible d'une régression scalaire pour son critique, somme d'une récompense et de la valeur actualisée de l'état suivant. Or une transition consigne bien davantage. Elle montre comment le pendule s'est déplacé sous l'effet d'un couple moteur donné, et les lois physiques régissant ce mouvement demeurent identiques à chaque passage. Un enfant que l'on a poussé quelques fois sur une balançoire sait prédire où elle se trouvera un instant plus tard et avec quelle force pousser pour l'envoyer plus haut. Un agent pourrait-il apprendre la physique du pendule à partir de quelques centaines de pas seulement et planifier son redressement, sans critique ni politique ?

<!--en:7dc05427-->
C'est ce que faisait la :numref:`sec_qlearning` sur le lac gelé. Elle comptait les transitions observées pour former un modèle estimé, puis exécutait l'itération sur les valeurs sur cette estimation en la traitant comme exacte. La :numref:`sec_optimal_control` planifiait sur les états continus de Pendulum en différentiant la physique connue dans iLQR et en replanifiant à chaque pas par commande prédictive par modèle à horizon glissant (Model Predictive Control, MPC). Lorsque la physique est inconnue, les états continus de Pendulum ne peuvent pas être dénombrés, si bien que la régression remplace le comptage : un réseau apprend à prédire l'état suivant et la récompense à partir de l'état courant et du couple appliqué. Une recherche à horizon glissant remplace alors l'itération sur les valeurs ou iLQR : l'agent essaie de nombreuses séquences de couples à l'intérieur du modèle appris et exécute le premier couple de la meilleure séquence. L'architecture Dyna de Sutton associait dès 1990 un modèle appris à la planification :cite:`Sutton.1990`, et des modèles par réseaux de neurones explorés de cette façon commandent des robots simulés à partir de quelques minutes d'expérience :cite:`Nagabandi.Kahn.Fearing.ea.2018`.

<!--en:ae482f38-->
Un modèle permet à un agent de substituer du calcul à l'expérience : chaque pas réel peut être suivi de milliers de pas imaginés. Une recherche peut également partir des propositions d'une politique et lui réenseigner en retour son résultat. C'est ainsi qu'AlphaZero et MuZero ont appris à jouer à des jeux de plateau bien au-delà du niveau humain :cite:`Silver.Hubert.Schrittwieser.ea.2018,Schrittwieser.Antonoglou.Hubert.ea.2020`, et la recherche guidée par une politique apprise constitue l'un des moyens par lesquels les modèles de langage consacrent du calcul supplémentaire au moment de l'inférence. Dans cette section, nous ajustons un modèle de Pendulum à partir d'un unique épisode aléatoire, mesurons la croissance de ses erreurs le long d'un plan, planifions avec lui et transformons cette recherche en une meilleure politique. Une question nous accompagne d'un bout à l'autre : jusqu'à quelle distance de ses données peut-on faire confiance à un modèle ?

<!--en:b0da4cc8-->
## Un modèle de dynamique appris à partir des données

<!--en:150b2515-->
### La régression à la place du comptage

<!--en:451c1594-->
Pendulum (`Pendulum-v1`) est le banc d'essai de commande continue introduit avec une physique connue à la :numref:`sec_optimal_control` et abordé sans modèle aux :numref:`sec_deeprl` et :numref:`sec_sac`. Un pendule est suspendu à un pivot motorisé ; l'état est $s = (\cos\vartheta, \sin\vartheta, \dot\vartheta)$, où $\vartheta$ mesure l'écart angulaire à la verticale haute, et l'action est un couple $a \in [-2, 2]$. Chaque pas procure la récompense $-(\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,a^2)$ avec $\vartheta$ ramené dans $[-\pi, \pi]$, et un épisode dure 200 pas. Un pendule immobile en position basse perd $\pi^2 \approx 9.9$ par pas, soit environ $2{,}000$ sur un épisode ; des couples aléatoires perdent environ $900$ à $1{,}700$ ; un contrôleur qui redresse le pendule et le maintient en équilibre franchit le seuil de $-200$ fixé à la :numref:`sec_optimal_control` et à la :numref:`sec_deeprl`, ne perdant qu'entre zéro et quelques centaines selon son point de départ.

<!--en:fa3f4188-->
Un *modèle* de l'environnement prédit la réponse de l'environnement. Nous notons $\hat f_\phi$ un réseau de paramètres $\phi$ qui associe à un état et une action une prédiction de l'état suivant et de la récompense :

<!--en:95d23be1-->
Sur le lac gelé, le modèle était une table de fréquences dont chaque entrée n'était estimée qu'à partir des visites de sa propre paire état-action. Un réseau partageant ses paramètres entre les états, une transition observée à un angle donné renseigne également le modèle sur les angles voisins. Nous l'ajustons par moindres carrés sur les transitions enregistrées $(s_i, a_i, r_i, s'_i)$,

<!--en:44ff6cca-->
Cet ajustement demande au modèle de reproduire l'état suivant et la récompense observés pour chaque transition stockée. Si l'on remplaçait le réseau par une table, le minimiseur en chaque paire serait la moyenne des issues observées en ce point : le modèle par comptage de la :numref:`sec_qlearning`, réduit à son espérance. Pendulum étant déterministe, l'issue moyenne coïncide avec l'issue exacte. Un environnement stochastique exigerait un modèle de la loi complète des états suivants, telle que la fournissaient les comptages sur le lac.

<!--en:bfa29d98-->
Deux choix facilitent grandement la régression. D'une part, le réseau prédit la variation d'état $s' - s$ plutôt que $s'$ directement, car sur un pas de 0,05 seconde le pendule se déplace peu, et c'est précisément cet incrément qu'il importe d'apprendre. D'autre part, chaque coordonnée d'entrée et de cible est centrée et réduite à une moyenne nulle et une variance unité sur les données stockées, car ces coordonnées vivent à des échelles très différentes : le cosinus et le sinus évoluent dans $[-1, 1]$, la vitesse angulaire dans $[-8, 8]$ et la récompense environ dans $[-16, 0]$. Sans standardisation, les moindres carrés ajusteraient principalement la récompense.

<!--en:5624b82a-->
Les réglages communs à toute la section viennent en premier : la borne de couple $c = 2$, la profondeur $n = 25$ d'un plan, le nombre de plans candidats évalués par la recherche, le nombre de pas d'Adam par ajustement du modèle, le nombre de graines et la graine fixant les états initiaux de notre protocole de test.

<!--en:e857c11e-->
Les données proviennent d'épisodes complets. `run_episode` agit dans un *environnement vectorisé*, le conteneur de Gymnasium qui fait avancer de concert plusieurs copies de Pendulum, permettant à un seul appel d'exécuter un contrôleur depuis dix états initiaux simultanément. Un contrôleur est toute fonction associant un lot d'actions à un lot d'observations, et `random_controller` en renvoie un qui tire des couples uniformément au hasard. La fonction `score` exécute un contrôleur sur un épisode depuis dix départs fixes, ceux des graines d'environnement 1000 à 1009, et renvoie le retour moyen ; elle sert de critère d'évaluation pour tous les contrôleurs de cette section. Les transitions sont versées dans un `d2l.ReplayBufferC`, le tampon de rejeu de la :numref:`sec_sac` doté d'une colonne d'actions en virgule flottante. Ici, il sert uniquement de réservoir de tableaux ; nous n'y tirons jamais de lots aléatoires.

<!--en:43d31f38-->
`model_data` convertit les transitions stockées en entrées $(s, a)$ et cibles $(s' - s, r)$ de la régression, accompagnées de leurs moyennes et écarts-types.

<!--en:10d38d0b-->
`DynamicsModel` est un perceptron multicouche à deux couches cachées de 64 unités munies de l'activation régulière SiLU (:numref:`sec_mlp`). Il conserve les statistiques de standardisation au sein même de son état, à côté de ses paramètres ; sa passe avant standardise l'entrée, déstandardise la sortie et ajoute la variation prédite à l'état courant. La fonction `fit_model` recalcule les statistiques sur l'ensemble des données stockées, puis effectue des pas d'Adam sur des mini-lots de 256 transitions. Son optimiseur étant créé une seule fois avec le modèle dans `make_model`, chaque réajustement ultérieur poursuit à partir des paramètres précédents au lieu de repartir de zéro.

<!--en:53897f86-->
Les couches sont des `d2l.Linear`, l'initialisation retenue pour tous les réseaux JAX de ces deux chapitres (:numref:`sec_deeprl`). Les statistiques résident dans une `nnx.Variable`, afin que les fonctions compilées ci-dessous lisent leurs valeurs mises à jour après chaque réajustement. `model_step` représente un pas d'Adam compilé, auquel `nnx.cached_partial` lie le modèle et l'optimiseur une fois par ajustement.

<!--en:e7b6e9e3-->
Nous collectons un épisode de couples aléatoires à partir de la graine 0 et ajustons le modèle sur ses 200 transitions :

<!--en:301912b6-->
Cet épisode aléatoire perd environ un millier de points, et la perte à l'issue de l'ajustement ne représente qu'une infime fraction de la variance des cibles, qui vaut un en unités standardisées.

<!--en:ce341011-->
### Un pas vérifié à la main

<!--en:ff6286ea-->
Une faible perte d'entraînement ne dit pas concrètement ce que prédit le modèle. Examinons une transition de l'épisode dans les unités physiques du problème. `rollout_model` propage un état et une séquence d'actions à travers le modèle, chaque état prédit devenant l'entrée du pas suivant ; pour une action unique, il s'agit d'une prédiction à un pas.

<!--en:a5172b7b-->
`rollout_model` exécute la boucle à l'aide de `jax.lax.scan` au sein de la fonction compilée `_rollout_model`, qui n'est compilée qu'une fois par forme d'entrée, la section ne l'appelant qu'avec un petit nombre de formes ; les résultats reviennent sous forme de tableaux NumPy, comme dans l'autre onglet.

<!--en:035c72d7-->
Au pas 100, le pendule se situe à $\vartheta = \operatorname{atan2}(-0.3394, -0.9407) = -2.795$ radians, soit environ $160$ degrés de la verticale haute, et oscille à $5.69$ radians par seconde sous un couple quasi nul. La récompense vaut $-(2.795^2 + 0.1 \cdot 5.690^2 + 0.001 \cdot 0.08^2) = -11.05$, conformément à l'affichage. Durant les 0,05 seconde d'un pas, l'angle passe à $\operatorname{atan2}(-0.5789, -0.8154) = -144.6$ degrés, soit un déplacement d'environ $5.6 \times 0.05 = 0.28$ radian ou 16 degrés, que le modèle prédit à une fraction de degré près. Sa récompense prédite s'écarte de moins de trois dixièmes. Prédire un seul pas est aisé : il ne s'agit que d'apporter une petite correction à un état qui vient d'être présenté au modèle.

<!--en:8c5fef1b-->
### Accumulation des erreurs

<!--en:65586f12-->
Un plan exige bien plus d'un seul pas. Pour évaluer une séquence de couples, le modèle doit prédire 25 pas à l'avance et, dès le deuxième pas, son entrée n'est autre que sa propre prédiction précédente. Or le modèle n'a été entraîné que sur de vrais états, jamais sur ses propres prédictions légèrement entachées d'erreur, si bien qu'une erreur commise à un pas altère l'entrée du suivant : un léger écart sur l'angle modifie le couple exercé par la gravité, ce qui modifie la vitesse, ce qui dégrade encore davantage l'angle. Nous mesurons ce phénomène au moyen de trajectoires en *boucle ouverte*, qui rejouent les actions enregistrées au cours d'un épisode pendant que le modèle prédit seul les états, puis nous comparons l'angle prédit au bout de $k$ pas à l'angle réellement enregistré.

<!--en:6cef5db4-->
La fonction `kstep_error` lance une trajectoire prédite depuis chaque pas d'un épisode laissant encore au moins 25 pas avant la fin, et rapporte la moyenne quadratique de l'erreur (RMSE) sur l'angle après $k = 1, 5, 10, 25$ pas, repliée modulo un tour complet afin que $+179$ et $-179$ degrés soient distants de deux degrés.

<!--en:2ff95cda-->
Pour chacune de cinq graines, nous ajustons un modèle sur un premier épisode aléatoire et le testons sur un second épisode aléatoire issu de la même graine :

<!--en:fc41ee12-->
Sur chaque graine, l'erreur au bout de dix pas vaut plusieurs fois l'erreur à un pas, laquelle reste inférieure au degré sur la plupart des graines. Au bout de 25 pas, l'erreur dépend de la graine, mais demeure sur ces épisodes de test sous la barre d'environ 20 degrés : soumis à des couples aléatoires, le pendule continue d'osciller au voisinage du bas, c'est-à-dire précisément dans la région explorée par l'épisode d'entraînement. Nous reviendrons sur cette réserve importante dès que le planificateur aura emmené le pendule ailleurs.

<!--en:65d58b37-->
La profondeur d'un plan joue le rôle d'un curseur analogue au $n$ des retours à $n$ étapes de la :numref:`sec_actorcritic`. Un plan plus profond perçoit les conséquences plus lointaines d'un couple ; un redressement complet demande quelques dizaines de pas, et un plan qui s'arrête avant que le pendule ne s'élève ne peut pas distinguer une bonne séquence de balancement d'une mauvaise. Mais chaque pas supplémentaire ajoute l'erreur du modèle à la prédiction. Nous retenons $n = 25$ pas, soit 1,25 seconde, et l'exercice :exref:`ex_model-based-horizon` fait varier ce curseur.

<!--en:e5bcc74d-->
## Planification dans le modèle

<!--en:c176557c-->
### Tir aléatoire

<!--en:e4f32593-->
À l'intérieur du modèle, tester une séquence de couples ne coûte que quelques multiplications matricielles et aucun pas réel. La méthode de recherche la plus simple exploite directement cette propriété. Supposons le pendule immobile tout en bas. Nous tirons cinq séquences aléatoires de 25 couples, déroulons chacune d'elles dans le modèle ajusté ci-dessus et additionnons les récompenses prédites :

<!--en:f47fca04-->
Rester immobile en bas pendant 25 pas ferait perdre environ $25 \times 9.9 \approx 247$, et les cinq prédictions se situent nettement au-dessus de ce niveau, à quelques points les unes des autres. La dernière colonne rejoue ces cinq mêmes séquences dans l'environnement réel à partir du même état. Elles perdent entre 223 et 242 : balancer légèrement le pendule hors de la verticale basse économise entre 5 et 24 points par rapport à l'immobilité, loin des 60 à 80 points prédits par le modèle. Ce dernier se montre trop optimiste de 40 à 70 points sur chaque séquence. La cause probable est un défaut de couverture. Lors de l'épisode aléatoire, le pendule a traversé le point bas à vive allure, si bien que le modèle ne l'y a jamais vu presque immobile, et ses récompenses prédites pour cet état sont trop élevées. Malgré tout, la séquence ayant le plus grand retour prédit se trouve être également la meilleure des cinq dans l'environnement réel : pour choisir parmi des candidates, seul leur classement importe, non leurs valeurs absolues. Parmi ces cinq séquences, nous retiendrions donc celle-ci et appliquerions son premier couple. Savoir jusqu'où faire confiance au modèle est déjà au cœur de ce cas minimal : ici, ses valeurs sont fausses, mais son choix est juste.

<!--en:42f34c92-->
Tel est le principe du *tir aléatoire* (random shooting) : tirer un grand nombre de séquences candidates $(a_0^{(j)}, \ldots, a_{n-1}^{(j)})$, prédire leurs retours

<!--en:4916ff17-->
où $\hat r_t^{(j)}$ désigne la récompense prédite par le modèle au pas $t$ pour la candidate $j$, puis retenir la meilleure. La somme n'est pas actualisée, car sur 25 pas avec $\gamma = 0.99$ un facteur d'actualisation ne modifierait les poids que d'un cinquième au maximum. Seul le premier couple de la meilleure séquence est exécuté. Au pas suivant, l'agent observe le véritable état atteint et replanifie à partir de celui-ci. Nous retrouvons la *commande prédictive* à horizon glissant (MPC) de la :numref:`sec_optimal_control`, qui planifiait à l'aide des équations connues du mouvement du pendule ; ici, la recherche s'effectue à l'intérieur du modèle appris $\hat f_\phi$. Replanifier à chaque pas empêche les erreurs du modèle de s'accumuler le long de la trajectoire réellement exécutée, puisque la nouvelle observation réelle remplace la prédiction avant que ses erreurs ne fassent boule de neige ; les erreurs portant sur les derniers pas d'un plan n'en continuent pas moins d'influencer quel premier couple l'emporte.

<!--en:197007b4-->
La fonction `plan` exécute cette recherche simultanément pour un lot de $B$ états. Pour chaque état, elle perturbe un plan initial donné par un bruit gaussien afin de générer 500 séquences candidates, conserve le plan initial lui-même parmi elles, écrête les couples dans $[-c, c]$, déroule toutes les candidates avec `rollout_model`, et renvoie pour chaque état la meilleure séquence accompagnée de son retour prédit. Comme le plan initial figure parmi les candidates, le plan renvoyé n'a jamais un retour prédit inférieur à celui dont il est parti. Choisir une action coûte $500 \times 25 = 12{,}500$ évaluations du modèle.

<!--en:66b8cddb-->
### Démarrages à chaud

<!--en:bbb23120-->
De quel plan initial la recherche doit-elle partir ? En l'absence de toute information, elle tirerait à chaque pas de nouvelles séquences purement aléatoires. Ce serait jeter le plan trouvé un pas plus tôt, qui était vraisemblablement bon, et contraindre la recherche à redécouvrir un redressement parmi 500 séquences aléatoires à chaque pas. Deux couples consécutifs proviendraient alors de plans sans rapport l'un avec l'autre. Un *démarrage à chaud* (warm start) réutilise le plan précédent : son premier couple venant d'être exécuté, les 24 suivants sont décalés d'un cran vers l'avant, un couple nul est ajouté en fin de séquence, et la recherche perturbe ce plan décalé. Un bon plan est ainsi découvert une fois, puis affiné de pas en pas. La :numref:`fig_rl_model_planning` illustre une étape de cette recherche.

<!--en:d1088e90-->
![Planification dans un modèle appris par tir aléatoire avec démarrage à chaud. (a) À l'état $s_t$, des séquences d'actions candidates tirées autour du plan précédent décalé d'un pas (en tirets) sont déroulées à travers $\hat f_\phi$ sur 25 pas et évaluées par la somme des récompenses prédites (nombres à droite) ; seule la première action de la meilleure séquence (en bleu) est exécutée. (b) L'état réel suivant s'écarte légèrement de l'état prédit (cercle vide), et le planificateur repart de cet état réel, autour du meilleur plan de (a) décalé d'un pas. (c) L'erreur en boucle ouverte du modèle croît avec l'horizon, ce qui justifie de replanifier à chaque pas. L'axe vertical et les scores proviennent d'un modèle unidimensionnel schématique et non de Pendulum ; un score additionnant les récompenses de chaque pas, y compris les coûts de vitesse et de couple, la séquence terminant le plus près de la verticale n'obtient pas nécessairement le meilleur score.](../img/mdl-rl-model-planning.svg)

<!--en:47f308e4-->
La fonction `mpc` construit un tel contrôleur à partir d'un modèle. Les plans courants résident dans la fermeture lexicale du contrôleur, un par environnement, créés lors du premier appel ; l'écart-type de la perturbation est fixé à la borne de couple, $c = 2$. Lors d'exécutions distinctes menées sur cinq graines et évaluées sur un autre jeu de dix états initiaux, nous l'avons comparé à un planificateur tirant 500 nouvelles séquences uniformément aléatoires à chaque pas. Au bout de 600 pas réels, le planificateur à démarrage à chaud obtenait entre $-115$ et $-155$ environ sur chaque exécution, contre environ $-165$ à $-555$ pour le planificateur repartant à froid ; après 1000 pas réels, ce dernier accusait encore un retard de 40 à 110 points sur chaque graine.

<!--en:68067265-->
### Redressement en quelques épisodes

<!--en:b48ae6e1-->
De combien de pas réels le planificateur a-t-il besoin ? `mpc_run` commence par un épisode aléatoire. Puis, à trois reprises, elle réajuste le modèle sur l'ensemble des données recueillies jusque-là, évalue le planificateur sur les dix départs de test et exécute un nouvel épisode avec le planificateur afin d'enrichir les données ; un dernier réajustement et une dernière évaluation concluent la boucle. Les quatre scores obtenus mesurent ainsi le planificateur construit après 200, 400, 600 et 800 pas réels.

<!--en:152d9293-->
L'affichage ci-dessous présente les retours des quatre épisodes collectés ainsi que les quatre scores d'évaluation, pour cinq graines :

<!--en:9b123c58-->
À quoi correspond un bon score ? Depuis les dix états initiaux de test, un contrôleur qui redresse le pendule et le maintient en équilibre ne perd presque rien depuis le départ le plus proche du sommet et perd environ 250 à 320 depuis chacun des cinq départs proches du bas, soit une perte moyenne d'environ 170. L'acteur-critique souple de la :numref:`sec_sac`, lorsque son acteur glouton est évalué de la même manière après chaque épisode, se stabilise au voisinage de $-170$ et franchit pour la première fois $-200$ après environ 5000 à 7500 pas à raison d'une mise à jour par pas.

<!--en:b7e9e816-->
Après 600 pas réels, soit trois épisodes, le planificateur obtient entre $-165$ et $-215$ environ sur chaque exécution, tout près de ce niveau optimal, et entre $-170$ et $-195$ environ au bout de 800 pas. Il franchit $-200$ pour la première fois après 200 à 800 pas réels, et dès 600 pas sur la plupart des exécutions. Sur trois des cinq graines, le modèle ajusté sur l'unique épisode aléatoire initial produit déjà un planificateur atteignant entre $-175$ et $-340$ environ, bien loin des $-1{,}000$ et moins de la politique aléatoire. Sur les deux autres, les graines 3 et 4, le premier planificateur échoue avec un score proche de $-1{,}500$ ; son premier ou ses deux premiers épisodes échouent également, puis au bout de 600 pas réels ce même planificateur réussit.

<!--en:1d277183-->
### Couverture

<!--en:4cb692f6-->
Les deux graines les plus lentes sont précisément celles dont l'épisode aléatoire initial avait perdu le plus, environ $1{,}500$ et $1{,}700$ : les couples aléatoires n'y avaient jamais soulevé le pendule au-dessus de l'horizontale. Reprenons pour chaque graine le modèle ajusté à cet unique épisode aléatoire, comme dans le tableau d'erreurs précédent, mais évaluons-le cette fois le long des épisodes générés par le planificateur lui-même plutôt que sur un second épisode aléatoire :

<!--en:3f583262-->
Sur les graines 0 à 2, les erreurs le long des épisodes du planificateur démarrent aussi bas que sur des données aléatoires, une fraction de degré après un pas, avant d'atteindre quelques dizaines de degrés après 25 pas. Ces épisodes passent l'essentiel de leur temps près de la verticale haute, position instable où une infime erreur sur l'angle prédit suffit à décider de quel côté le pendule retombe. Sur les graines 3 et 4, en revanche, l'erreur atteint déjà plusieurs degrés après un seul pas et plusieurs dizaines de degrés après cinq pas. Le modèle est précis là où ses données sont allées et faux ailleurs. Sur le lac gelé, une paire jamais essayée paraissait sans valeur aux yeux du modèle par comptage ; ici, le réseau extrapole dans le demi-cercle supérieur qu'il n'a jamais observé, et son extrapolation est erronée. Ce sont les tentatives infructueuses du planificateur qui le réparent : une tentative de redressement, même ratée, hisse le pendule plus haut que ne l'avaient fait les couples aléatoires et enregistre ce qui s'y produit réellement. Lors du réajustement suivant, le modèle dispose enfin de données dans ces états, et le plan construit sur lui aboutit. Le planificateur explore ainsi sans aucune règle d'exploration explicite, parce qu'il se dirige là où le modèle promet une récompense et que le modèle se voit corrigé partout où il s'était trompé.

<!--en:81281258-->
### Le coût d'un pas réel

<!--en:3fe68179-->
Le planificateur franchit $-200$ pour la première fois au bout de 200 à 800 pas réels. Sur ce même critère, la moyenne sur les dix départs de test, l'acteur-critique souple franchit $-200$ après environ 5000 à 7500 pas réels à raison d'un pas de gradient par pas d'environnement, et après environ 1600 à 4000 pas à raison de dix pas de gradient par pas d'environnement. Ces chiffres proviennent du code de la :numref:`sec_sac`, avec sa température apprise et cinq graines par réglage, en incluant ses mille premiers pas d'échauffement aléatoire. Sur l'axe des pas d'environnement, le planificateur en demande environ dix fois moins que le premier réglage et plusieurs fois moins que le second.

<!--en:15ef39a8-->
L'autre axe est celui du calcul. Chaque action du planificateur est une recherche : 12 500 évaluations du modèle, soit quelques millisecondes sur un cœur CPU pour ce petit réseau, auxquelles chaque épisode ajoute un réajustement de mille pas d'Adam. L'acteur-critique souple effectue un ou dix pas de gradient sur trois petits réseaux par pas réel, et choisir une action ne demande qu'une unique passe avant de son acteur. Un robot réel doit en outre boucler sa recherche à l'intérieur de sa période d'échantillonnage, ici 0,05 seconde. Le modèle ne rend donc pas l'apprentissage gratuit : il transfère le coût de l'expérience, ressource rare sur un robot physique, vers le calcul, ressource limitée sur son contrôleur embarqué.

<!--en:4d849b71-->
## La recherche comme amélioration de politique

<!--en:15c62343-->
### Recherche amorcée par l'acteur

<!--en:017481e2-->
Le planificateur n'a pas de politique. Chaque action exige une recherche complète, et rien de ce qu'elle trouve n'est mémorisé autrement qu'à travers le modèle et le plan décalé du pas précédent. Un réseau de politique agirait en une seule passe avant et généraliserait d'un état à l'autre, mais il faut l'entraîner, et la :numref:`sec_sac` a eu besoin de milliers de pas pour en entraîner un par l'intermédiaire d'un critique. La recherche peut-elle entraîner la politique à la place ?

<!--en:9613b242-->
Faisons partir la recherche du plan propre de la politique. Soit l'acteur un réseau qui associe à un état un couple moteur, $\bar a_\theta(s)$. Dans le modèle, le plan de l'acteur à partir de l'état $s$ est la suite de couples qu'il choisit le long de sa propre trajectoire prédite : $a_0 = \bar a_\theta(s)$, $\hat s_1$ issu de $\hat f_\phi(s, a_0)$, $a_1 = \bar a_\theta(\hat s_1)$, et ainsi de suite sur $n$ pas. `actor_plan` le calcule pour un lot d'états. `improve` transmet ce plan à `plan` à la place du plan précédent décalé, avec les mêmes 500 candidats et la même perturbation, et renvoie le premier couple du meilleur candidat.

<!--en:28d65407-->
Comme le propre plan de l'acteur figure parmi les candidats, la recherche renvoie une action dont le plan obtient un retour prédit au moins aussi élevé que celui du plan de l'acteur. Dans le modèle et sur $n$ pas, une recherche amorcée par une politique n'est jamais pire que cette politique. C'est l'étape gloutonne de l'itération sur les politiques à la :numref:`subsec_vi_policy_iteration`, qui choisissait en chaque état une action au moins aussi bonne que celle de la politique courante au vu de ses propres valeurs ; ici, le juge est la prédiction du modèle sur les 25 prochains pas. La garantie ne vaut qu'à l'intérieur du modèle et que sur cet horizon. Un modèle erroné peut valider une action moins bonne, et un plan qui s'arrête après 25 pas ne peut pas évaluer ce qui se produit au-delà.

<!--en:65cc1a75-->
### Distillation dans l'acteur

<!--en:3fce70ae-->
Si la recherche améliore l'acteur, nous pouvons entraîner l'acteur à imiter la recherche. C'est le clonage de comportement de la :numref:`sec_imitation` en prenant la recherche pour expert : nous étiquetons des états avec `improve` et effectuons une régression du couple de l'acteur sur ces étiquettes par erreur quadratique, puisque le couple est continu. L'acteur est `d2l.SquashedGaussianPolicy` de la :numref:`sec_sac`, un réseau à deux couches dont la moyenne gaussienne est comprimée par $c \tanh$ dans la plage de couples ; nous n'entraînons que sa moyenne comprimée $\bar a_\theta(s) = c \tanh \mu_\theta(s)$, où $\mu_\theta$ désigne la moyenne gaussienne comme dans cette section, ce qui correspond exactement à la sortie de `act_greedy`. `make_actor` construit l'acteur avec son optimiseur Adam, et `distill` effectue 1000 pas d'Adam de cette régression.

<!--en:9f7a3491-->
`distill_step` correspond à un pas compilé d'Adam pour la régression, lié à l'acteur et à son optimiseur une fois par appel de `distill` via `nnx.cached_partial`, tout comme `model_step` était lié au modèle.

<!--en:1da91b95-->
Chaque cycle de `search_and_distill` (:numref:`fig_rl_search_distill`) réajuste le modèle, étiquette par recherche 200 états mémorisés tirés au hasard, distille ces étiquettes dans l'acteur et collecte un épisode réel en agissant avec la recherche. Seules les étiquettes du cycle courant entraînent l'acteur ; celles des cycles précédents ne sont pas conservées. Agir avec la recherche rend chaque épisode aussi bon que le permettent le modèle et l'acteur courants, de sorte que les données atteignent les états visités par un bon contrôleur. Avec un réseau qui prédit également la valeur de chaque état, une recherche arborescente sur des coups discrets et un tampon qui conserve les cibles de recherche sur de nombreuses parties, cette boucle consistant à agir avec la recherche, étiqueter et distiller est celle d'AlphaZero.

<!--en:1ac764e7-->
![Un cycle de recherche et de distillation. Le modèle est réajusté sur toutes les transitions stockées ; la recherche, amorcée par l'acteur, étiquette 200 états stockés ; l'acteur est ajusté par régression sur ces étiquettes ; et un épisode réel, collecté en agissant avec la recherche, fournit de nouvelles transitions pour le cycle suivant.](../img/mdl-rl-search-distill.svg)

<!--en:38abf4f6-->
La boucle enregistre à chaque cycle le retour de l'épisode collecté avec la recherche ainsi que le score de l'acteur seul, agissant sans aucune recherche ; à la fin, elle évalue l'action guidée par la recherche sur les dix états initiaux. Les deux courbes mesurent des grandeurs différentes. La première correspond à un épisode d'entraînement par cycle, à partir de l'état initial où cet épisode se trouve commencer, de sorte qu'elle fluctue autant avec l'état de départ qu'avec l'agent ; un seul départ difficile se traduit par un creux. La seconde est la moyenne sur les dix départs de test, le score utilisé partout ailleurs dans cette section.

<!--en:a6e5b741-->
Huit cycles partent d'un épisode aléatoire, de sorte que l'acteur du cycle $r$ a vu $200 r$ pas réels. Nous exécutons trois graines aléatoires et traçons la médiane accompagnée de l'étendue sur les graines :

<!--en:76c85a93-->
### Cycles de recherche et de distillation

<!--en:371312e0-->
En agissant avec la recherche, l'agent redresse le pendule en deux ou trois cycles sur chacune des trois exécutions présentées, et après huit cycles il obtient un score compris entre environ $-185$ et $-245$ sur les dix départs, proche du planificateur à démarrage à chaud ci-dessus sur la plupart des exécutions. L'acteur seul progresse sur chaque exécution, passant d'environ $-900$ à $-1{,}600$ après le premier cycle à environ $-190$ à $-1{,}100$ après le huitième, mais son score peut chuter de plusieurs centaines d'un cycle au suivant. Le réseau a appris une partie de ce que sait la recherche ; livré à lui-même, il reste en deçà.

<!--en:889cc4d8-->
Ces exécutions ne montrent pas pourquoi il reste en deçà, et trois causes sont envisageables. La première est le décalage de distribution (distribution shift) que la :numref:`sec_imitation` a mesuré sur le lac. Les étiquettes sont tirées des états stockés, et hormis l'épisode aléatoire ce sont des états visités par la recherche. Un acteur qui imite imparfaitement la recherche dérive, lorsqu'il agit seul, vers des états peu étiquetés où ses erreurs s'accumulent. DAgger (:numref:`subsec_il_dagger`) corrigeait ce défaut sur le lac en étiquetant les propres états de l'apprenant. La deuxième tient à la taille du jeu d'entraînement : chaque cycle entraîne l'acteur sur 200 nouvelles étiquettes et écarte les précédentes, tandis que DAgger agrège ses étiquettes sur tous les cycles et qu'AlphaZero conserve ses cibles de recherche dans un tampon. La troisième tient aux étiquettes elles-mêmes : chacune est le premier couple du meilleur parmi 500 candidats aléatoires, soit une cible bruitée. L'exercice :exref:`ex_model-based-dagger` sépare les deux premières causes. AlphaZero effectue également une recherche au moment du test, de sorte que son réseau doit seulement fournir un bon point de départ à la recherche. La recherche et le réseau s'améliorent alors mutuellement : un meilleur acteur amorce une meilleure recherche, et une meilleure recherche instruit l'acteur.

<!--en:ba12708c-->
### Transitions imaginées comme données

<!--en:8fc44cdd-->
Un modèle peut aussi alimenter un apprenant dépourvu de planificateur. Dyna :cite:`Sutton.1990` entrelace des pas réels et des mises à jour sur des transitions échantillonnées à partir du modèle, et l'optimisation de politique fondée sur un modèle (MBPO) :cite:`Janner.Fu.Zhang.ea.2019` applique ce principe à l'acteur-critique souple : toutes les quelques centaines de pas, elle réajuste le modèle, déroule (rollout) l'acteur courant dans le modèle sur quelques pas à partir d'états du tampon de rejeu (replay buffer) et remplit l'essentiel de chaque lot d'entraînement avec ces transitions imaginées (:numref:`fig_rl_branched_rollouts`). Les données imaginées sont aussi abondantes que le permet le budget de calcul. Les erreurs du modèle entrent toutefois dans les cibles du critique, et la brièveté des déroulements est le moyen par lequel MBPO limite l'erreur cumulée mesurée plus haut.

<!--en:433be11a-->
![Déroulements ramifiés, représentés schématiquement. De courts déroulements imaginés (orange, tirets), ici de trois pas de modèle chacun, partent d'états réels du tampon de rejeu (bleu), de sorte que l'erreur du modèle, la bande grisée, ne s'accumule que sur quelques pas. Un long déroulement imaginé depuis le premier état (gris, pointillés) s'écarte progressivement des données.](../img/mdl-rl-branched-rollouts.svg)

<!--en:67e3c977-->
Cela réduit-il le nombre de pas réels sur Pendulum ? Nous avons exécuté l'acteur-critique souple avec une température fixée à 0,2 et dix pas de gradient par pas d'environnement et des lots composés de 5 % de transitions réelles et de 95 % de transitions imaginées issues de déroulements de trois pas, en réajustant le modèle tous les 250 pas. Sur cinq graines, son acteur glouton a atteint pour la première fois un score de $-200$ ou mieux après 1500 à 3000 pas ; sans le modèle, avec les mêmes dix mises à jour par pas, il lui a fallu de 1500 à 2500 pas. Ces exécutions utilisaient un autre jeu de dix départs fixes, à partir desquels un bon contrôleur perd moins qu'à partir des nôtres, ce qui explique qu'elles atteignent $-200$ plus tôt que les exécutions citées plus haut. À ratio de mises à jour égal, les transitions imaginées n'ont pas réduit le nombre de pas réels. Une grande partie du gain de MBPO par rapport à l'acteur-critique souple à une mise à jour par pas peut provenir des mises à jour supplémentaires par pas réel, que le rejeu fournit sans modèle ; un apprenant sans modèle doté d'un ratio de mises à jour élevé et d'un ensemble de critiques pour maîtriser la surestimation qu'un tel ratio engendre a égalé l'efficacité d'échantillonnage de MBPO :cite:`Chen.Wang.Zhou.ea.2021`. L'exercice :exref:`ex_model-based-dyna` reproduit cette comparaison. Un modèle est surtout utile là où cette section l'a employé : pour anticiper avant d'agir et pour transformer la recherche en politique. Des ensembles de modèles conscients des zones où ils sont incertains, des modèles d'un état latent appris et des recherches se terminant sur une valeur apprise prolongent ces idées ; la :numref:`sec_deep_rl-further-reading` les décrit.

<!--en:771073f7-->
Nous savons désormais ajuster un modèle de la dynamique à partir de quelques centaines de pas, planifier à travers lui et enseigner à une politique ce que la recherche découvre. Chaque étape ne faisait confiance au modèle que là où ses propres épisodes étaient passés et seulement sur 25 pas, et pouvait mettre cette confiance à l'épreuve en agissant puis en réajustant le modèle. La :numref:`sec_offline` supprime l'action dans l'environnement : les données se réduisent à un journal fixe, et rien de ce qu'un modèle ou une fonction de valeur promet au-delà de ce journal ne peut être vérifié.

<!--en:30ac03ff-->
## Résumé

<!--en:ff792294-->
Une transition enregistre la manière dont l'environnement évolue, et un réseau ajusté aux transitions par moindres carrés, $\hat f_\phi(s, a) \to (\hat s', \hat r)$, étend le modèle par comptage du lac aux états continus. Ses erreurs à un pas sont faibles, mais elles s'accumulent au fil d'un déroulement, et elles sont importantes partout où les données ne sont jamais allées. La commande prédictive par modèle explore des suites de couples moteurs dans le modèle, exécute le premier couple et replanifie au pas suivant ; avec un démarrage à chaud, un planificateur construit à partir d'un à trois épisodes redresse le pendule après quelques centaines de pas réels, là où l'acteur-critique souple en exigeait des milliers, mais chacune de ses actions requiert des milliers d'évaluations du modèle. Une recherche amorcée par une politique ne prédit jamais un retour inférieur à celui de la politique : elle améliore donc la politique, et la régression de l'acteur sur les actions de la recherche transfère une partie de cette amélioration ; lorsqu'il agit seul, l'acteur reste toutefois en retrait. Ses étiquettes portent principalement sur les états visités par la recherche, sont peu nombreuses par cycle et sont bruitées, sans que ces exécutions permettent de dire lequel de ces trois facteurs pèse le plus. Utilisées comme données d'entraînement, les transitions imaginées n'ont pas réduit le nombre de pas réels de l'acteur-critique souple à nombre égal de mises à jour par pas.

<!--en:2294243a-->
## Exercices

<!--en:da6d42b2-->
1. [code] **Profondeur du plan.** Le planificateur anticipe $n = 25$ pas à l'avance.
    1. Avant toute exécution, utilisez les deux tableaux d'erreurs de cette section pour prédire ce qu'il advient du score de test avec $n = 10$ et avec $n = 50$, en conservant 500 candidats.
    1. Exécutez `mpc_run` avec ces deux profondeurs sur trois graines et comparez les scores après 600 pas réels à ceux obtenus pour $n = 25$.
    1. Un redressement depuis le bas demande quelques dizaines de pas d'élan. Expliquez le résultat pour $n = 10$ par ce que ses retours prédits peuvent ou non distinguer, et celui pour $n = 50$ à l'aide des tableaux d'erreurs. Comment le coût d'une action évolue-t-il avec $n$ ?
   :exlabel:`ex_model-based-horizon`

<!--en:03aeb26d-->
1. [code] **Quantité de données aléatoires.** Les graines 3 et 4 ont eu besoin des propres épisodes ratés du planificateur avant que le modèle ne couvre le demi-cercle supérieur.
    1. Pour ces deux graines, ajustez le modèle sur un, deux et cinq épisodes aléatoires. Indiquez le point le plus haut atteint par le pendule dans les données (le plus grand $\cos\vartheta$) ainsi que l'erreur à 25 pas de chaque modèle le long des épisodes du planificateur, comme dans le tableau de couverture.
    1. De combien d'épisodes aléatoires un planificateur construit uniquement à partir de données aléatoires a-t-il besoin pour redresser le pendule depuis la plupart des départs de test ? Comparez ce chiffre aux 600 pas nécessaires avec les propres épisodes du planificateur et expliquez la différence.
   :exlabel:`ex_model-based-data`

<!--en:c333293f-->
1. [code] **La méthode de l'entropie croisée.** La *méthode de l'entropie croisée* :cite:`Rubinstein.Kroese.2004` répète le tir aléatoire plusieurs fois par action et réajuste la distribution d'échantillonnage sur les meilleurs candidats.
    1. Modifiez `plan` pour qu'elle exécute cinq tours : après chacun d'eux, fixez la moyenne et l'écart-type de chaque couple du plan à ceux des 50 meilleurs parmi les 500 candidats, et tirez les 500 suivants selon cette loi gaussienne.
    1. Comparez les scores de test après 600 pas réels et le nombre d'évaluations du modèle par action avec ceux du tir aléatoire à démarrage à chaud de cette section.
    1. Exécutez la méthode sans démarrage à chaud, en repartant à chaque pas d'une moyenne de couple nul et d'un écart-type égal à $c$. L'affinement à l'intérieur d'un même pas remplace-t-il l'affinement d'un pas à l'autre ?
   :exlabel:`ex_model-based-cem`

<!--en:8f002f2a-->
1. [code] **Le désaccord comme signal de confiance.** ● Un ensemble de modèles peut indiquer où il ignore la dynamique :cite:`Chua.Calandra.McAllister.ea.2018`.
    1. Pour les graines 3 et 4, ajustez trois modèles initialisés avec des graines différentes sur l'épisode aléatoire. Le long des épisodes du planificateur, comparez le désaccord des trois modèles (l'écart-type de leurs angles prédits) à l'erreur de leur prédiction moyenne après 1, 5 et 25 pas. Un fort désaccord prédit-il une forte erreur ?
    1. Évaluez chaque candidat dans `plan` par le retour prédit moyen des trois modèles diminué de $\kappa$ fois la somme du désaccord sur ses pas, pour $\kappa \in \{0, 1, 10\}$. Comment le premier épisode de MPC évolue-t-il pour les graines 3 et 4 ?
    1. Répétez la partie b avec $-\kappa$, soit un bonus de désaccord. Quel signe convient à un agent qui peut encore collecter des données, et lequel à un agent qui ne le peut plus ?
   :exlabel:`ex_model-based-ensemble`

<!--en:33616801-->
1. [code] **Étiquettes sur les propres états de l'acteur.** ● La boucle de cette section collecte ses épisodes en agissant avec la recherche et n'entraîne l'acteur à chaque cycle que sur les 200 étiquettes de ce cycle.
    1. Continuez à collecter avec la recherche, mais agrégez les étiquettes : ajoutez à chaque cycle les états étiquetés et leurs couples à un ensemble croissant et distillez l'acteur sur l'ensemble complet. Exécutez cinq graines et comparez les scores de l'acteur par cycle à ceux de cette section.
    1. Collectez maintenant l'épisode de chaque cycle avec l'acteur seul, `actor.act_greedy`, étiquetez les états des épisodes de l'acteur avec `improve` et agrégez les étiquettes comme à la partie (a). C'est l'algorithme DAgger de la :numref:`sec_imitation`, avec la recherche dans le rôle de l'expert. Laquelle des trois versions donne l'acteur le plus régulier, et qu'indique cette comparaison sur les causes évoquées dans le texte ?
    1. Sur certaines graines, la version DAgger peut ne jamais parvenir à redresser le pendule. Inspectez les données d'une telle exécution et expliquez cet échec à l'aide du tableau de couverture de cette section. Comment pourrait-on combiner les deux modes de collecte de données ?
   :exlabel:`ex_model-based-dagger`

<!--en:f1707e36-->
1. [extended] **Transitions imaginées pour l'acteur-critique souple.** ●● L'optimisation de politique fondée sur un modèle :cite:`Janner.Fu.Zhang.ea.2019` entraîne l'acteur-critique souple sur des transitions imaginées par un modèle.
    1. Copiez `train_sac` de la :numref:`sec_sac` dans votre notebook. Après l'échauffement, tous les 250 pas d'environnement, réajustez un `DynamicsModel` sur le tampon de rejeu et déroulez l'acteur courant sur trois pas dans le modèle à partir de 2000 états tirés du tampon. Conservez les transitions imaginées des quatre derniers réajustements dans un second `d2l.ReplayBufferC` et tirez-en 95 % de chaque lot.
    1. Avec dix mises à jour par pas d'environnement, exécutez cinq graines sur 4000 pas et évaluez l'acteur glouton sur les dix départs de test tous les 250 pas. Exécutez la branche témoin, soit la même boucle sans le modèle, avec les mêmes graines. Indiquez le premier pas auquel chaque exécution atteint un score de $-200$ ou mieux.
    1. Pourquoi la branche témoin doit-elle utiliser le même nombre de mises à jour par pas d'environnement ? Répétez les deux branches avec une seule mise à jour par pas et interprétez la différence.
    1. Modifiez la longueur des déroulements à un pas puis à dix pas. Quel résultat le tableau d'erreurs de cette section prédit-il, et qu'observez-vous ?
   :exlabel:`ex_model-based-dyna`

<!--en:499cb71b-->
1. [code] **Anticipation guidée par une fonction de valeur.** Le planificateur de cette section additionne les récompenses sur un horizon fixe et ignore ce qui vient ensuite. Avec une fonction de valeur, l'horizon peut se réduire à un seul pas.
    1. Sur CartPole, ajustez un `DynamicsModel` à état de dimension quatre sur 5000 transitions d'actions aléatoires ; laissez l'angle du pendule et la position du chariot décider de la terminaison selon la règle connue de CartPole.
    1. Entraînez le DQN de la :numref:`sec_dqn` pendant 10 000 pas et agissez de façon gloutonne de deux manières : selon $\operatorname{argmax}_a Q(s, a)$ et selon l'anticipation à un pas $\operatorname{argmax}_a \big[\hat r(s, a) + \gamma \max_{a'} Q(\hat s'(s, a), a')\big]$. Comparez les retours sur 20 épisodes pour cinq graines.
    1. Répétez l'expérience après 40 000 pas d'entraînement. Quand l'anticipation aide-t-elle, et quand les erreurs du modèle l'emportent-elles sur ce qu'elle apporte ?
   :exlabel:`ex_model-based-cartpole`

<!--en:1353574c-->
[Discussions](https://d2l.discourse.group/t/36872)

<!--en:b5ae5fe4-->
RL profond fondé sur un modèle : modèles du monde appris et planification<br>**régression de la dynamique · accumulation d'erreurs sur l'horizon · MPC par tir aléatoire · démarrages à chaud · distillation de politique · Dyna et MBPO**

<!--en:8c9c520e-->
::: {.slide title="Pourquoi chaque transition enseigne bien plus qu'une valeur scalaire"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:28787bf3-->
- **Signal de supervision plus riche :** SAC sans modèle n'extrait de chaque pas qu'une cible scalaire 1D $y_t \in \mathbb{R}$ pour son critique, tandis qu'un modèle du monde effectue une régression sur le vecteur physique 4D complet $(s_{t+1} - s_t, r_t) \in \mathbb{R}^4$.

<!--en:80dde352-->
- **De milliers de pas à quelques centaines :** planifier dans un modèle de dynamique appris $\hat{f}_\phi$ redresse Pendulum après seulement **1 à 3 épisodes ($200$ à $600$ pas réels)**.

<!--en:6769363b-->
::: {.slide title="Ajuster un modèle neuronal de dynamique par moindres carrés"}

<!--en:ddf4a183-->
[Régression du modèle du monde]{.kicker}

<!--en:c095ae31-->
- **1. Prédire les variations d'état ($s' - s$) :** sur $\Delta t = 0.05\text{ s}$, $s' \approx s$ ; prédire le résidu $\Delta s = s' - s$ via une connexion de saut $\hat{s}' = s + \Delta\hat{s}$ concentre la capacité du réseau sur le mouvement.

<!--en:5af98b90-->
- **2. Standardisation par coordonnée :** centrer et réduire chaque dimension d'entrée et de cible empêche la récompense à forte variance $r \in [-16.2, 0]$ de dominer la perte $L_2$.

<!--en:333f94f6-->
::: {.slide title="Architecture de DynamicsModel et standardisation" only="pytorch"}

<!--en:2faeb046-->
[Implémentation du modèle]{.kicker}

<!--en:94fac2ce-->
`DynamicsModel` utilise un MLP à 2 couches de $64$ unités régulières `SiLU` et stocke directement dans le module les statistiques de standardisation du jeu de données $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ :

<!--en:67352da1-->
::: {.slide title="Architecture de DynamicsModel et standardisation (suite)" only="pytorch"}

<!--en:2faeb046-2-->
[Implémentation du modèle]{.kicker}

<!--en:fddc0747-->
`forward` reconvertit la sortie du réseau dans les unités des données, et `make_model` associe le modèle à son optimiseur Adam :

<!--en:6755f4f1-->
::: {.slide title="Architecture de DynamicsModel et standardisation (ajustement)" only="pytorch"}

<!--en:2faeb046-3-->
[Implémentation du modèle]{.kicker}

<!--en:97c9eb9a-->
`fit_model` copie les statistiques des données dans le module, puis ajuste le réseau par régression sur les entrées et cibles standardisées :

<!--en:1acc68c7-->
::: {.slide title="Architecture de DynamicsModel et standardisation" only="jax"}

<!--en:2faeb046-4-->
[Implémentation du modèle]{.kicker}

<!--en:94fac2ce-2-->
`DynamicsModel` utilise un MLP à 2 couches de $64$ unités régulières `SiLU` et stocke directement dans le module les statistiques de standardisation du jeu de données $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ :

<!--en:80e846b1-->
::: {.slide title="Architecture de DynamicsModel et standardisation (suite)" only="jax"}

<!--en:2faeb046-5-->
[Implémentation du modèle]{.kicker}

<!--en:683e3592-->
`__call__` reconvertit la sortie du réseau dans les unités des données ; `make_model` et la fonction compilée `model_step` préparent l'entraînement :

<!--en:134ad584-->
::: {.slide title="Architecture de DynamicsModel et standardisation (ajustement)" only="jax"}

<!--en:2faeb046-6-->
[Implémentation du modèle]{.kicker}

<!--en:97c9eb9a-2-->
`fit_model` copie les statistiques des données dans le module, puis ajuste le réseau par régression sur les entrées et cibles standardisées :

<!--en:cc82c449-->
::: {.slide title="Exactitude à un pas sur un unique épisode aléatoire"}

<!--en:a61e0fed-->
[Vérification sur un pas]{.kicker}

<!--en:33cd0acb-->
Ajustement de `DynamicsModel` durant $1{,}000$ pas d'Adam sur **un seul épisode aléatoire ($200$ transitions)** et inspection de la transition $i = 100$ en unités physiques :

<!--en:4871c124-->
Au pas 100 ($\vartheta = -160.2^\circ$, $\dot\vartheta = 5.69\text{ rad/s}$), le pendule tourne de $15.6^\circ$ en $0.05\text{ s}$ ; le modèle appris prédit l'angle suivant à **$0.4^\circ$ près** ($0.30^\circ$ à $0.39^\circ$) et la récompense ($-11.05$) à $0.25$ près.

<!--en:731181f5-->
::: {.slide title="Trajectoires autorégressives et accumulation de l'erreur du modèle" layout="tight"}

<!--en:28e5bcb8-->
[Le goulot d'étranglement de l'horizon]{.kicker}

<!--en:83b7e4fc-->
Pour évaluer une séquence candidate de $n = 25$ couples, le modèle doit dérouler la trajectoire de façon **autorégressive** (en boucle ouverte), en réinjectant chaque état prédit $\hat{s}_{t+1}$ comme entrée du pas $t+1$ :

<!--en:fa8b13f1-->
::: {.slide title="Trajectoires autorégressives et accumulation de l'erreur du modèle (suite)" layout="tight"}

<!--en:28e5bcb8-2-->
[Le goulot d'étranglement de l'horizon]{.kicker}

<!--en:2312bad6-->
- **Pourquoi les erreurs s'accumulent :** le modèle n'a été entraîné que sur des états réels, jamais sur ses propres prédictions légèrement perturbées ; une infime erreur d'angle modifie le couple gravitationnel prédit, ce qui perturbe la vitesse et fait boule de neige sur $k = 10 \to 25$ pas.

<!--en:e04077ab-->
::: {.slide title="Tir aléatoire : classer des séquences candidates en imagination"}

<!--en:e9bc7091-->
[Planifier par la recherche]{.kicker}

<!--en:a681c76d-->
En un état $s$, le **tir aléatoire** génère $J$ séquences d'actions candidates $A^{(j)} = (a_0^{(j)}, \dots, a_{n-1}^{(j)})$, déroule les $J$ séquences en parallèle à travers $\hat{f}_\phi$ et évalue chacune par son retour prédit à $n$ pas $\hat{G}^{(j)} = \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$ :

<!--en:012c49bc-->
**Classement face à la calibration :** depuis la position basse au repos ($\vartheta = \pi$, où rester immobile pendant 25 pas fait perdre $-247$), le modèle surestime chaque séquence de $40$ à $70$ points parce que l'épisode aléatoire d'entraînement a traversé le bas rapidement ; malgré cela, le modèle **classe bien en tête la meilleure séquence réelle**.

<!--en:8c83d980-->
::: {.slide title="MPC à horizon glissant avec démarrages à chaud décalés"}

<!--en:18a88977-->
[Commande prédictive]{.kicker}

<!--en:76c88157-->
- **Exécution à horizon glissant (MPC, §{sec_optimal_control}) :** tout comme dans la MPC analytique du §{sec_optimal_control}, n'exécuter *que le premier couple* $a_0^\star$ du meilleur plan à 25 pas, observer le véritable état suivant $s_{t+1}$ et replanifier aussitôt, empêchant les erreurs en boucle ouverte du modèle de s'accumuler le long de la trajectoire réelle.

<!--en:1d047627-->
- **Recherche à démarrage à chaud :** au lieu de tirer 500 nouvelles séquences aléatoires au pas $t+1$, décaler de 1 pas vers l'avant le plan gagnant du pas $t$, lui ajouter $0$ en queue et le perturber par un bruit gaussien ($\sigma = c = 2$, en conservant le plan décalé non perturbé comme candidate $0$).

<!--en:78236320-->
::: {.slide title="Implémenter une recherche vectorisée par tir aléatoire"}

<!--en:20522ea4-->
[Implémentation de la recherche]{.kicker}

<!--en:31af908f-->
Pour un lot de $B$ états, `plan` perturbe une séquence initiale de $n$ actions en `num_cand = 500` candidates (en conservant la séquence non perturbée à l'indice $0$), écrête les couples dans $[-c, c]$ et évalue l'ensemble des $B \times 500 \times 25$ pas en un seul appel groupé à `rollout_model` :

<!--en:8194af88-->
::: {.slide title="Implémenter une MPC à horizon glissant et démarrage à chaud"}

<!--en:1efc0615-->
[Contrôleur MPC]{.kicker}

<!--en:6b17dfb6-->
`mpc` conserve le plan gagnant du pas précédent dans une fermeture, le décale d'un cran (`plans[:, 1:]` suivi d'un couple nul) et n'exécute que le premier couple `plans[:, 0]` du plan nouvellement affiné :

<!--en:a96316e4-->
Sur 5 graines à 600 pas réels, le démarrage à chaud fait passer les retours de test sur 10 départs de $[-555, -165]$ (tir aléatoire repartant à froid à chaque pas) à **$[-155, -115]$**.

<!--en:3fd1ee39-->
::: {.slide title="Redresser Pendulum en 200 à 600 pas d'environnement"}

<!--en:d4dc47ef-->
[Redressement en quelques épisodes]{.kicker}

<!--en:2216ffb8-->
À partir de 1 épisode aléatoire (200 pas), `mpc_run` alterne réajustement du modèle sur toutes les transitions collectées, évaluation du planificateur MPC sur 10 départs de test fixes et collecte de 1 nouvel épisode sous MPC :

<!--en:bef7598e-->
- **Banc d'essai à 10 départs (plafond $\approx -170$) :** dès **600 pas réels (3 épisodes)**, chaque graine obtient entre $-165$ et $-215$, et 3 des 5 graines redressent déjà le pendule après **l'unique épisode aléatoire initial (200 pas)**.

<!--en:4cd58738-->
::: {.slide title="Extrapolation hors support et autocorrection"}

<!--en:969f6682-->
[Analyse de couverture]{.kicker}

<!--en:95c572e4-->
Pourquoi les graines 3 et 4 plafonnaient-elles vers $\sim -1{,}500$ après le premier épisode aléatoire (200 pas) avant de réussir à 600 pas ? Évaluer le modèle à 200 pas le long des trajectoires *ultérieures* de redressement du planificateur en révèle la cause :

<!--en:62400eca-->
**Exploration implicite par optimisme du modèle :** sur les graines 3 et 4, l'épisode aléatoire initial n'a jamais soulevé le pendule au-dessus de l'horizontale, si bien que le modèle à 200 pas commettait des **erreurs de $40^\circ$ à $72^\circ$ en 5 pas** dans le demi-plan supérieur. Pourtant, même une tentative ratée de redressement sous MPC pousse le pendule vers ces angles supérieurs inexplorés et y enregistre la vraie physique, permettant au réajustement suivant d'aboutir.

<!--en:634ba532-->
::: {.slide title="Expérience et calcul : planificateur MPC face à SAC"}

<!--en:cb9ed94c-->
[Compromis système]{.kicker}

<!--en:225829ee-->
- **Planificateur MPC à démarrage à chaud :** résout Pendulum en **$200$ à $800$ pas réels**, mais évalue $500 \times 25 = 12{,}500$ appels au modèle ($\sim\text{ms}$) à chaque pas de commande à l'exécution.

<!--en:b5474f30-->
- **SAC sans modèle (`UTD = 1` à `10`) :** exige **$1{,}600$ à $7{,}500$ pas réels**, mais n'exécute qu'une seule passe avant de l'acteur ($\sim\mu\text{s}$) à l'exécution en amortissant la planification dans les poids $\theta$ de la politique.

<!--en:74390922-->
::: {.slide title="La recherche comme opérateur d'amélioration de politique"}

<!--en:869634f4-->
[Recherche amorcée par l'acteur]{.kicker}

<!--en:2cb82625-->
- **Amélioration monotone dans $\hat{f}_\phi$ :** initialiser le candidat $0$ de `plan` avec le déroulement non perturbé de l'acteur garantit que le candidat retenu obtient un retour prédit au moins aussi élevé que le plan de l'acteur.

<!--en:c1e414c0-->
::: {.slide title="Distiller les étiquettes de recherche dans un réseau acteur" layout="tight"}

<!--en:383a7832-->
[Distillation de politique]{.kicker}

<!--en:904e23d8-->
- **Amortissement de la recherche dans $\pi_\theta$ :** effectuer une régression de la moyenne déterministe de l'acteur $c\tanh\mu_\theta(s)$ sur les actions issues de la recherche à 500 candidats `improve(model, actor, obs)` via une perte $L_2$ (`distill`).

<!--en:4abed4e7-->
::: {.slide title="Distiller les étiquettes de recherche dans un réseau acteur (code)" layout="tight"}

<!--en:383a7832-2-->
[Distillation de politique]{.kicker}

<!--en:9c32c6e1-->
::: {.slide title="Recherche et distillation itérées (boucle d'AlphaZero)"}

<!--en:c3adfeb8-->
[Recherche et distillation]{.kicker}

<!--en:6f2edf6c-->
- Chaque cycle de `search_and_distill` réajuste $\hat{f}_\phi$, étiquette 200 états du tampon par la recherche amorcée par l'acteur `improve`, ajuste $\bar{a}_\theta(s)$ sur ces étiquettes (`distill`) et collecte 1 épisode en agissant avec la recherche.

<!--en:1db86e1f-->
- **Action avec recherche (bleu) :** redresse le pendule de façon fiable en $2$ à $3$ cycles ($400$ à $600$ pas).

<!--en:51ccdfcb-->
- **Acteur seul (orange) :** progresse de $-1{,}400$ vers $-200$, mais reste en retrait par rapport à la recherche en ligne à cause du décalage de covariables (imitation sans agrégation DAgger) et du bruit des étiquettes de tir à 500 échantillons.

<!--en:b3118d92-->
::: {.slide title="Dyna et MBPO : transitions imaginées face à un ratio UTD élevé"}

<!--en:616b1f09-->
[Données générées par le modèle]{.kicker}

<!--en:f5ba1b7a-->
- **Courts déroulements ramifiés (Janner et al., 2019) :** ramifier des déroulements de $k = 3$ pas depuis des états réels du tampon dans $\hat{f}_\phi$ afin que les données synthétiques restent ancrées près de la vraie distribution d'états sans dérive à long horizon.

<!--en:df39a631-->
- **Ablation à ratio UTD égal (expériences réalisées) :** à `UTD = 10` identique, des lots à $95\%$ imaginés ont mis de $1{,}500$ à $3{,}000$ pas réels pour atteindre $-200$ et le rejeu réel seul de $1{,}500$ à $2{,}500$ : le modèle n'a pas réduit le nombre de pas réels. Un ensemble de critiques sans modèle à UTD élevé (REDQ, Chen et al., 2021) a de même égalé MBPO.

<!--en:c0964c46-->
::: {.slide title="Vérification des acquis : horizons, variations d'état et ensembles"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:d319f8f5-->
Analyser ces trois questions de conception fondée sur un modèle :

<!--en:5310b0cb-->
1. **Compromis sur l'horizon de planification :** sur Pendulum ($\Delta t = 0.05\text{ s}$), que se passe-t-il si l'on raccourcit l'horizon de tir aléatoire de $n = 25$ à $n = 5$, et que se passe-t-il si on l'allonge à $n = 100$ ?

<!--en:aff39415-->
2. **Pourquoi prédire les variations d'état ?** Pourquoi entraîne-t-on le MLP à prédire des résidus standardisés $(s' - s)/\sigma_{\Delta s}$ plutôt que de prédire directement $s'$ en coordonnées brutes ?

<!--en:8fb40609-->
3. **Ensembles de modèles :** si l'on entraîne un ensemble de $M = 5$ réseaux de dynamique $\hat{f}_{\phi_1}, \dots, \hat{f}_{\phi_5}$ depuis différentes initialisations aléatoires sur l'unique épisode aléatoire de la graine 4, où leurs prédictions divergeront-elles le plus ?

<!--en:557b98b6-->
**Réponses :**

<!--en:8e1a8e21-->
1. À **$n = 5$ ($0.25\text{ s}$)**, le planificateur est trop myope pour voir qu'injecter de l'énergie en bas porte ses fruits $20$ pas plus tard près de la verticale ; à **$n = 100$ ($5.0\text{ s}$)**, l'accumulation des erreurs en boucle ouverte réduit les dernières récompenses prédites à du pur bruit.

<!--en:d84aa0c0-->
2. Lorsque $\Delta t = 0.05\text{ s}$, $s' \approx s$, de sorte que la prédiction directe consacre l'essentiel de sa capacité à apprendre l'application identité $s' = s$, et l'erreur quadratique moyenne non standardisée est dominée par la récompense $r \in [-16, 0]$ ($\text{var} \sim 20$) au détriment de $\Delta\cos\vartheta$ ($\text{var} \sim 0.01$).

<!--en:2b0b516e-->
3. Les 5 réseaux s'accordent étroitement dans le demi-cercle inférieur (où résident les données d'entraînement) et **divergent fortement dans le demi-cercle supérieur non visité**, faisant de la variance d'ensemble un signal efficace d'incertitude épistémique (PETS ; Chua et al., 2018).

<!--en:96b6f310-->
::: {.slide title="Résumé : apprentissage profond par renforcement fondé sur un modèle"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:19c02b26-->
| Méthode / Composant | Mécanisme mathématique | Avantage principal | Limite principale |

<!--en:17cd8704-->
| **MLP de variation d'état ($\hat{f}_\phi$)** | $\hat{s}' = s + \sigma_{\Delta s} f_\phi((s,a-\mu_x)/\sigma_x) + \mu_{\Delta s}$ | Apprend la physique globale en $200$ pas | Erreur cumulée sur des déroulements de $k$ pas |

<!--en:cd69d0f4-->
| **MPC par tir aléatoire** | $\operatorname{argmax}_{A^{(j)}} \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$, exécuter $a_0^\star$ seul | La replanification évite l'accumulation d'erreurs | Coût de calcul élevé au test ($J \times n$ appels au modèle) |

<!--en:ff913187-->
| **Démarrage à chaud décalé** | Centrer les candidats sur $A^\star_{1:n}$ issu du pas $t-1$ | Transmet les bons plans multi-pas dans le temps | Peut rester piégé dans des modes locaux de trajectoires |

<!--en:c38d41a2-->
| **Distillation de la recherche** | Régression de l'acteur $\bar{a}_\theta(s)$ sur `improve(s)` amorcé par l'acteur | Inférence rapide $O(1)$ de la politique au test | Décalage de covariables sans agrégation des étiquettes (DAgger) |

<!--en:a09c3c17-->
| **Déroulements Dyna / MBPO** | Entraîner le critique sur de courts déroulements de $k$ pas du modèle | Multiplie les données pour les mises à jour du critique | Un `UTD` égal sur le rejeu réel fait souvent aussi bien |
