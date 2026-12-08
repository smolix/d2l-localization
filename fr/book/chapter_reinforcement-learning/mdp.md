<!--en:a7888498-->
# Processus de décision markoviens

<!--en:27dedb7f-->
Imaginez un robot traversant un lac gelé, un programme jouant à un jeu de plateau ou un modèle de langage rédigeant une réponse un *jeton* (token) à la fois. Chaque choix modifie la suite : le robot glisse sur une autre case, la partie atteint une autre position, la réponse prend une autre tournure. La récompense peut n'arriver qu'à la fin, et une même commande peut produire plusieurs issues. Avant de nous demander comment bien agir, il nous faut une façon de poser un tel problème : ce que sait le décideur à chaque pas, ce qu'il peut faire, ce qui s'ensuit et ce qu'il cherche à accomplir.

<!--en:605bae1d-->
Bellman a donné sa forme à cette description dans un article de 1957 consacré aux processus de décision markoviens :cite:`BellmanMDP`. Son idée consistait à rassembler dans un *état* tout ce qui, du passé, importe pour l'avenir, de sorte que les conséquences d'une action ne dépendent que de l'état dans lequel elle est prise. Cette seule hypothèse rend le problème traitable. Dès lors que l'avenir ne dépend que de l'état présent, un unique nombre par état suffit à exprimer à quel point il est avantageux de s'y trouver. Le modèle qui en résulte, le *processus de décision markovien* (MDP), est devenu un outil classique de la recherche opérationnelle :cite:`Puterman.1994`. Toutes les méthodes de ce chapitre et du suivant s'appuient sur lui, de la programmation dynamique à l'entraînement de modèles de langage guidé par une récompense.

<!--en:14dcc2bc-->
Nous travaillons sur un lac gelé de seize cases, assez petit pour que chaque quantité puisse être vérifiée à la main. Il possède néanmoins la caractéristique qui rend difficile l'action dans le temps : sur une glace glissante, l'agent glisse souvent ailleurs que là où il visait. Nous extrayons la table de transition du lac à partir d'un simulateur et nommons ses composantes, puis définissons le retour que maximise un agent ainsi que le facteur d'actualisation qui le maintient fini. Nous examinons ensuite ce que doit contenir un état, puis étudions un bonus qui semble utile mais rémunère l'agent lorsqu'il tourne en rond. Un second exemple, encore plus compact, clôt la section : un modèle de langage répondant à des questions d'arithmétique évaluées par un vérificateur.

<!--en:5af97cd0-->
Le chapitre emploie les symboles récapitulés dans le :numref:`tab_rl_notation`. Ceux de la présente section sont définis ci-dessous ; les autres relèvent des sections suivantes, qui les définissent chacune lors de leur première apparition.

<!--en:cbdc8075-->
:Symboles des chapitres d'apprentissage par renforcement. Les lignes à partir de $V^\pi$ relèvent des sections ultérieures, et celles à partir de $\lambda$ appartiennent au :numref:`chap_deep_rl`. Le taux d'exploration $\epsilon$ et le taux de désaccord par pas $\varepsilon$ sont deux symboles distincts, tout comme une réponse $y$ et une cible de valeur $y_t$. Un $\mu$ muni d'un indice ou d'un argument autre que 0 désigne une moyenne (celle d'un bras ou d'une loi gaussienne).

<!--en:b85a0299-->
| Symbole | Signification | Introduit dans |

<!--en:0307601f-->
| $\mathcal{S}$, $\mathcal{A}$ | ensembles des états et des actions | :numref:`sec_mdp` |

<!--en:079160cc-->
| $s_t$, $a_t$, $r_t$ | état, action et récompense au pas $t$ | :numref:`sec_mdp` |

<!--en:a40610e8-->
| $P(s' \mid s, a)$ | noyau de transition : probabilité d'atteindre $s'$ depuis $s$ sous l'action $a$ | :numref:`sec_mdp` |

<!--en:d156a5bb-->
| $r(s, a)$ | récompense espérée de l'action $a$ à l'état $s$ | :numref:`sec_mdp` |

<!--en:5213c7cd-->
| $\mu_0$ | distribution de l'état initial (pour les modèles de langage, distribution des instructions) | :numref:`sec_mdp` |

<!--en:43c1aabd-->
| $\tau$ | trajectoire $(s_0, a_0, r_0, s_1, \ldots)$ | :numref:`sec_mdp` |

<!--en:231f46fa-->
| $\gamma$ | facteur d'actualisation | :numref:`sec_mdp` |

<!--en:8ceb56e8-->
| $R(\tau)$ | retour d'une trajectoire, $\sum_t \gamma^t r_t$ | :numref:`sec_mdp` |

<!--en:bb29ec48-->
| $T$ | nombre de pas d'un épisode, ou limite de temps | :numref:`sec_mdp` |

<!--en:8a813b15-->
| $\pi(a \mid s)$, $\pi(s)$ | politique : probabilité de l'action $a$ à l'état $s$ ; action d'une politique déterministe | :numref:`sec_mdp`, :numref:`sec_valueiter` |

<!--en:225a85fc-->
| $\ell(s)$ | distance de Manhattan de la case $s$ au but | :numref:`sec_mdp` |

<!--en:e3d7dd82-->
| $\Phi(s)$ | potentiel d'un bonus de façonnage | :numref:`sec_mdp` |

<!--en:87877971-->
| $x$, $y$, $r(x, y)$ | instruction, réponse et score attribué à la réponse par le vérificateur | :numref:`sec_mdp` |

<!--en:5a674f8a-->
| $y_t$ | cible d'une mise à jour de valeur : estimation du retour à partir du pas $t$ | :numref:`sec_mdp`, :numref:`sec_deeprl` |

<!--en:91a41a6a-->
| $V^\pi$, $Q^\pi$ | retour espéré sous $\pi$ à partir d'un état, ou d'une paire état-action | :numref:`sec_valueiter` |

<!--en:e6ded195-->
| $V^*$, $Q^*$ | mêmes quantités sous une politique optimale | :numref:`sec_valueiter` |

<!--en:8c11aace-->
| $\mathcal{T}$ | opérateur de Bellman : un pas d'anticipation appliqué à un vecteur de valeurs | :numref:`sec_valueiter` |

<!--en:fa206ca0-->
| $\delta$, $\delta_t$ | erreur de différence temporelle d'une transition, ou de la transition au pas $t$ | :numref:`sec_qlearning` |

<!--en:82c31a67-->
| $\alpha$ | taille du pas des mises à jour par différences temporelles | :numref:`sec_qlearning` |

<!--en:4c029b2c-->
| $\epsilon$ | taux d'exploration de la sélection d'actions $\epsilon$-gloutonne | :numref:`sec_qlearning` |

<!--en:e11f752d-->
| $\pi_e$ | politique de comportement, celle qui choisit les actions pendant l'apprentissage | :numref:`sec_qlearning` |

<!--en:3927874f-->
| $\kappa$ | poids du bonus d'incertitude | :numref:`sec_exploration` |

<!--en:584b347b-->
| $K$ | nombre de réponses échantillonnées par instruction | :numref:`sec_exploration` |

<!--en:e1b8ce27-->
| $\pi_\theta$, $\theta$ | politique de paramètres $\theta$ | :numref:`sec_mdp` (table de préférences du vérificateur), :numref:`sec_imitation` |

<!--en:3f8ff7e5-->
| $d^\pi_t$, $d^\pi_\gamma$ | distribution de $s_t$ sous $\pi$ ; sa moyenne actualisée sur $t$ | :numref:`sec_imitation`, :numref:`sec_policygradient` |

<!--en:eea187c1-->
| $\varepsilon$ | probabilité par pas qu'une politique clonée soit en désaccord avec l'expert | :numref:`sec_imitation` |

<!--en:b347be6c-->
| $\mathbf{x}_t$, $\mathbf{u}_t$, $\mathbf{A}$, $\mathbf{B}$, $\mathbf{Q}$, $\mathbf{R}$ | état et commande continus ; matrices de dynamique linéaire et de coût quadratique | :numref:`sec_optimal_control` |

<!--en:397f59fe-->
| $\mathbf{P}_t$, $\mathbf{K}_t$ | matrice de Riccati du coût restant et matrice de gain linéaire par retour d'état | :numref:`sec_optimal_control` |

<!--en:7cc70e5c-->
| $J(\theta)$ | retour espéré de $\pi_\theta$ | :numref:`sec_policygradient` |

<!--en:8f564ab1-->
| $\eta$ | taille du pas d'une mise à jour de politique | :numref:`sec_policygradient` |

<!--en:d11059f4-->
| $\hat{G}_t$ | récompense future cumulée : somme actualisée des récompenses à partir du pas $t$ | :numref:`sec_baselines` |

<!--en:1276adcb-->
| $b$ | ligne de base soustraite d'un retour | :numref:`sec_baselines` |

<!--en:ac46b7c5-->
| $\eta_V$ | taille du pas d'une mise à jour de ligne de base de valeur | :numref:`sec_baselines` |

<!--en:7fb3e3d5-->
| $A^\pi$ | avantage $Q^\pi - V^\pi$ | :numref:`sec_baselines` |

<!--en:f7956911-->
| $\lambda$ | poids du $\lambda$-retour | :numref:`sec_actorcritic` |

<!--en:e9240bb3-->
| $w$, $w^-$ | paramètres d'un réseau de valeur ; de sa copie figée ou moyennée au sens de Polyak | :numref:`sec_actorcritic`, :numref:`sec_dqn` |

<!--en:84e64aef-->
| $n$ | profondeur d'une cible à $n$ pas, ou d'un plan | :numref:`sec_actorcritic`, :numref:`sec_model_based` |

<!--en:34d191f4-->
| $\rho_t$ | rapport d'importance $\pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ au pas $t$ | :numref:`sec_ppo` |

<!--en:89798223-->
| $\epsilon_{\textrm{clip}}$ | demi-largeur de la bande d'écrêtage du rapport | :numref:`sec_ppo` |

<!--en:6f8a7324-->
| $\Delta_{\textrm{KL}}$ | budget de divergence KL par mise à jour | :numref:`sec_ppo` |

<!--en:9f5ed2c0-->
| $\pi_{\textrm{ref}}$, $\beta$ | politique de référence ; poids de la pénalité KL et température de l'acteur-critique souple | :numref:`sec_regularized`, :numref:`sec_sac` |

<!--en:30678428-->
| $\hat{r}$ | récompense ajustée | :numref:`sec_regularized`, :numref:`sec_model_based` |

<!--en:a997f39f-->
| $\nu$ | taux de Polyak d'un réseau cible | :numref:`sec_sac` |

<!--en:0ede9852-->
| $\hat{f}_\phi$ | modèle de transition appris | :numref:`sec_model_based` |

<!--en:91e0cf09-->
## Le modèle

<!--en:64dba2ad-->
La :numref:`fig_rl_gridworld` montre le lac : il s'agit de FrozenLake, issu de la suite Gymnasium :cite:`Towers.Kwiatkowski.Terry.ea.2024`, que partagent toutes les sections tabulaires de ce chapitre. L'agent part de la case supérieure gauche et tente d'atteindre le but en bas à droite, qui rapporte une récompense de un. Quatre cases sont des trous, et entrer dans un trou ou atteindre le but met fin à la tentative. Sur une glace *glissante*, une commande déplace l'agent dans la direction voulue avec probabilité $1/3$ et dans chacune des deux directions perpendiculaires avec probabilité $1/3$. Un déplacement qui sortirait du bord de la grille laisse l'agent sur place.

<!--en:dddc666a-->
![Le lac. (a) S indique le départ, G le but, et les cases grises marquées H sont des trous ; chaque case porte l'indice de son état. Sur une glace calme, le plus court chemin prend six coups. (b) Une commande sur glace glissante : depuis l'état $s = 9$, l'action *bas* aboutit à la case 13, 8 ou 10 avec probabilité $1/3$ chacune. Le déplacement voulu n'est que l'une des trois issues équiprobables, et la somme des probabilités vaut un.](../img/mdl-rl-gridworld.svg)

<!--en:afd6c398-->
Considérons l'agent sur la case 9, à trois coups du but. Trois de ses quatre commandes peuvent le faire glisser dans le trou de la case 5, une fois sur trois chacune. Seule la commande *bas* ne le peut pas, mais *bas* le fait également glisser latéralement deux fois sur trois, vers la case 8 ou la case 10. La sécurité offerte par *bas* vaut-elle les pas perdus à glisser de côté ? Pour comparer les commandes, il nous faut savoir où chacune peut mener, ce que l'agent peut faire à partir de là et ce qu'il reçoit au bout du compte.

<!--en:c86607c2-->
### États, actions et noyau de transition

<!--en:de0edf06-->
L'*état* du lac est la case occupée par l'agent. L'ensemble des états $\mathcal{S} = \{0, 1, \ldots, 15\}$ numérote les cases ligne par ligne. Les *actions* sont les quatre commandes *gauche*, *bas*, *droite* et *haut*, codées de 0 à 3 ; elles forment l'ensemble $\mathcal{A}$. Sur une glace glissante, une action détermine une distribution sur les états suivants, et Gymnasium stocke cette distribution sous forme d'une table que nous pouvons lire directement :

<!--en:be322be4-->
La sortie énumère trois issues, chacune de la forme (probabilité, état suivant, récompense, terminé). Lorsqu'il reçoit la commande *bas* depuis la case 9, l'agent atteint 8, 13 ou 10 avec probabilité $1/3$ chacune, comme dans la :numref:`fig_rl_gridworld`. En notations mathématiques, cette table est le *noyau de transition* $P(s' \mid s, a)$, c'est-à-dire la probabilité d'atteindre l'état $s'$ depuis l'état $s$ sous l'action $a$. Pour chaque paire $(s, a)$, les nombres $P(\cdot \mid s, a)$ forment une distribution de probabilité, de sorte que $\sum_{s' \in \mathcal{S}} P(s' \mid s, a) = 1$.

<!--en:88ada88a-->
Le quatrième ingrédient est la *récompense*. Le simulateur verse un lors du pas qui entre dans le but et zéro à chaque autre pas, si bien que la récompense d'un pas dépend de la case d'arrivée. Nous travaillons avec sa moyenne sur la case d'arrivée, la *récompense espérée* $r(s, a)$ de l'action $a$ à l'état $s$ ; l'exercice :exref:`ex_mdp-expected-rewards` montre que cette prise de moyenne ne modifie aucun retour espéré. Ensemble, ces quatre objets forment le MDP :

<!--en:dd4a73a5-->
Les trois premiers décrivent l'environnement. La récompense décrit la tâche, et c'est la personne qui définit la tâche qui la choisit, une distinction sur laquelle repose la section consacrée à la conception de la récompense. Certains exposés ajoutent à ce quadruplet le facteur d'actualisation défini ci-dessous, ou autorisent la récompense à être aléatoire ou à dépendre de l'état suivant. Notre fonction $r(s, a)$ joue alors le rôle de récompense espérée, et rien dans ce chapitre ne perd en généralité avec cette forme plus simple.

<!--en:c44b9194-->
## Retour, actualisation et horizon

<!--en:236a4f98-->
L'agent démarre dans un état $s_0$ tiré selon une *distribution de l'état initial* $\mu_0$ qui, pour le lac, concentre toute sa masse sur la case 0. À chaque pas $t$, l'agent se trouve dans l'état $s_t$, choisit l'action $a_t$, reçoit la récompense $r_t$ et passe à un état suivant $s_{t+1} \sim P(\cdot \mid s_t, a_t)$. La suite de ces quantités forme une *trajectoire*,

<!--en:82c4e386-->
La récompense $r_t$ d'une trajectoire est la récompense réalisée que verse le simulateur ; la récompense espérée $r(s_t, a_t)$ en est la moyenne sachant $s_t$ et $a_t$.

<!--en:0ceb0d36-->
Une règle de sélection des actions s'appelle une *politique* ; nous notons $\pi(a \mid s)$ la probabilité qu'elle choisisse l'action $a$ dans l'état $s$. La plus simple choisit chacune des quatre commandes avec probabilité $1/4$, quel que soit l'état. Nous l'exécutons une fois depuis la case 0 et affichons chaque pas :

<!--en:13c36f33-->
La trace illustre le fonctionnement du noyau. À $t=0$, l'agent commande *droite* et reste sur la case 0, car la glace l'a fait glisser contre le mur supérieur. À $t=2$, il commande *gauche* et glisse vers le *bas* jusqu'à la case 4. À $t=8$, il commande *droite* depuis la case 10 et tombe dans le trou de la case 11, ce qui met fin à la tentative avec `terminated=True`. Aucun pas n'a atteint le but, de sorte que toutes les récompenses valent zéro. Pour évaluer une trajectoire qui atteint effectivement le but, il nous faut d'abord décider du poids accordé à une récompense tardive.

<!--en:89cd0f49-->
### Actualisation et horizon effectif

<!--en:1e7e4a89-->
Pourquoi ne pas simplement additionner les récompenses ? Une trajectoire peut être infiniment longue. La politique qui commande toujours *haut* ne quitte jamais la première ligne du lac : *haut* bute contre le mur, et ses deux glissades se déplacent le long de cette ligne. Avec une récompense strictement positive à chaque pas, la somme le long d'une telle trajectoire croît sans borne. Par ailleurs, une récompense immédiate vaut généralement davantage que la même récompense reçue plus tard. Ces deux considérations conduisent à introduire un *facteur d'actualisation* $0 \leq \gamma < 1$, qui pondère la récompense du pas $t$ par $\gamma^t$. Le *retour* d'une trajectoire est la somme actualisée

<!--en:db6a06ea-->
Avec $\gamma = 0.95$, une récompense obtenue un pas plus loin compte pour $0.95$, et une récompense obtenue vingt pas plus loin compte pour environ $0.36$. L'objectif est d'agir de façon à rendre le retour aussi grand que possible en moyenne, sur les tirages du noyau, de l'état initial et des propres choix de l'agent. Nous maximisons ce *retour espéré* parce qu'il correspond à ce que recueillent en moyenne de nombreuses tentatives indépendantes. Pour un MDP fini avec $\gamma < 1$, ce problème admet une réponse bien définie :cite:`Puterman.1994`. Il existe une unique politique optimale simultanément depuis tous les états initiaux, et elle peut être choisie déterministe et indépendante du temps : une commande par case. Ainsi, la meilleure politique ne dépend pas du point de départ de l'agent, et une distribution initiale concentrée sur une seule case ne fait perdre aucune généralité.

<!--en:bbce0b99-->
L'actualisation régit également la portée temporelle à laquelle regarde l'agent. Si chaque récompense vérifie $|r_t| \leq r_{\max}$, l'actualisation maintient le retour fini et borne la part qui se situe au-delà du pas $k$ :

<!--en:1fc8faae-->
La première borne rend l'objectif fini. La seconde indique que les récompenses au-delà du pas $k$ ne peuvent modifier le retour que d'au plus une fraction $\gamma^k$ de son amplitude maximale possible. Cela suggère de mesurer la portée de l'actualisation en nombre de pas au moyen de l'*horizon effectif* $1/(1-\gamma)$. Pour $\gamma$ proche de un, $\gamma^{1/(1-\gamma)} \approx e^{-1}$, de sorte que les poids diminuent d'un facteur proche de $e$ par horizon. Pour un flux constant de récompenses, 95 % du poids actualisé se concentre alors dans les $\log(0.05)/\log(\gamma)$ premiers pas, soit environ trois horizons. Le tableau ci-dessous indique ces deux nombres de pas pour quatre facteurs d'actualisation, ainsi que le poids $\gamma^5$ attribué à la récompense du but au terme du plus court chemin en six coups sur glace calme :

<!--en:7846e600-->
Pour $\gamma = 0.95$, valeur retenue tout au long de ce chapitre, l'horizon est de 20 pas, 95 % du poids se situe dans les 59 premiers pas et un but atteint en six coups vaut $\gamma^5 \approx 0.774$. Pour $\gamma = 0.5$, ce même but ne vaut qu'environ $0.03$. La :numref:`fig_rl_return_discount` illustre ces quantités. Le facteur d'actualisation fait partie de la définition de la tâche et relève du choix de son concepteur : un petit $\gamma$ rend l'agent myope, mais l'exercice :exref:`ex_mdp-planning-discount` montre qu'il peut rendre plus fiable la planification avec un modèle imparfait.

<!--en:cf703a0f-->
![L'actualisation définit un horizon effectif. (a) Le poids $\gamma^t$ d'une récompense située $t$ pas plus loin passe sous $0.05$ à $t = 5$ pour $\gamma = 0.5$, à $t = 29$ pour $\gamma = 0.9$, à $t = 59$ pour $\gamma = 0.95$, et seulement à $t = 299$ pour $\gamma = 0.99$. (b) L'horizon $1/(1-\gamma)$ sur une échelle logarithmique : deux pas pour $\gamma = 0.5$, vingt pour $\gamma = 0.95$ et cent pour $\gamma = 0.99$.](../img/mdl-rl-return-discount.svg)

<!--en:649924ce-->
### Le modèle sous forme de tableaux

<!--en:a2a719fd-->
La programmation dynamique consulte le noyau, la récompense et le facteur d'actualisation de très nombreuses fois, et chaque section tabulaire ultérieure confronte son apprenant à ces calculs exacts. Le dictionnaire de n-uplets exposé par Gymnasium se prête mal à cet usage. Nous souhaitons représenter $P$ comme un unique tableau indexé par $(s, a, s')$ et $r$ comme un unique tableau indexé par $(s, a)$, afin qu'une moyenne sur les états suivants se réduise à un seul produit matriciel. La classe `TabularMDP` regroupe ces trois objets. Sa méthode `from_gym` construit les tableaux à partir de la table du simulateur : elle additionne les probabilités des issues menant au même état suivant et calcule la moyenne de la récompense sur ces issues, ce qui fournit la récompense espérée $r(s, a)$. Nous enregistrons cette classe dans la bibliothèque `d2l`, car toutes les sections tabulaires du chapitre l'utilisent :

<!--en:a2a7d7f0-->
Nous construisons le modèle du lac avec $\gamma = 0.95$ et affichons la ligne correspondant à la commande lue plus haut dans le simulateur :

<!--en:2f35ef82-->
La liste de n-uplets est devenue une ligne dense de seize nombres : $1/3$ dans les colonnes 8, 10 et 13, et zéro partout ailleurs. Deux vérifications, une par tableau, confirment la construction. Chaque ligne de $P$ doit sommer à un, et la récompense ne doit être non nulle que là où le but peut être atteint :

<!--en:25a97a23-->
Chaque ligne de $P$ somme bien à un. Le tableau des récompenses est nul partout sauf à la case 14, la seule case gelée adjacente au but. Depuis celle-ci, *bas*, *droite* et *haut* atteignent chacun le but avec probabilité $1/3$ et ont donc une récompense espérée de $1/3$, tandis qu'aucune des trois issues de *gauche* n'est le but. Le lac ne verse sa récompense que lors du pas qui entre dans le but.

<!--en:cbbae1ed-->
### Épisodes, terminaison et troncature

<!--en:6adc01af-->
Un état qui met fin au processus est dit *terminal* ; sur le lac, les trous et le but sont terminaux. Une exécution allant du départ jusqu'à un état terminal constitue un *épisode*. Le simulateur y arrête l'épisode et doit ensuite être réinitialisé. La table de Gymnasium, et par conséquent `TabularMDP`, représente chaque état terminal comme un état absorbant dont toutes les actions ramènent à lui-même avec une récompense nulle, afin que chaque ligne de $P$ reste une distribution de probabilité. Ces deux représentations produisent les mêmes retours, puisque l'état absorbant ne recueille plus aucune récompense.

<!--en:15606595-->
Lorsque chaque épisode se termine en un nombre fini de pas, l'actualisation n'est pas nécessaire pour maintenir le retour fini, et $\gamma = 1$ est autorisé : le retour se réduit alors à la simple somme des récompenses d'un épisode de $T$ pas. Sur le lac, tous les épisodes ne se terminent pas, puisque la politique commandant toujours *haut* tourne indéfiniment sur la ligne supérieure, mais $\gamma = 1$ y demeure néanmoins sans danger : les récompenses sont positives ou nulles et une trajectoire recueille au plus un. Il n'en va pas ainsi en général. Avec une récompense de $+0.05$ par pas, cette même politique commandant toujours *haut* accumulerait un retour non actualisé infini. Les tâches continues qui ne s'arrêtent jamais, telles que la régulation du chauffage d'un bâtiment, emploient par conséquent $\gamma < 1$. Maximiser la récompense moyenne par pas à long terme constitue l'autre choix classique pour de telles tâches ; ce chapitre ne l'aborde pas.

<!--en:f3d3f4e5-->
Gymnasium distingue deux manières dont un épisode peut s'arrêter. L'indicateur `terminated=True` signifie que le processus est entré dans un état terminal : plus rien ne peut se produire, et la valeur de la poursuite est nulle. L'indicateur `truncated=True` signifie que l'enregistrement s'est interrompu, en général à cause d'une limite de temps, alors que l'agent se trouve dans un état à partir duquel le processus aurait normalement continué. L'appel `gym.make` impose une telle limite à FrozenLake : au bout de 100 pas, l'épisode s'arrête avec `truncated=True`, même si l'agent se tient sur de la glace solide d'où le but reste accessible. La :numref:`fig_rl_termination` présente ces deux cas. La somme des récompenses d'un épisode tronqué n'est donc pas son retour, puisqu'il lui manque tout ce qui suit la coupure. Une méthode estimant la valeur de la poursuite depuis le dernier état doit traiter ces deux cas différemment : cette valeur est nulle après une terminaison, tandis qu'après une troncature elle est égale à ce que vaut le dernier état, sa *valeur* $V(s)$, c'est-à-dire le retour espéré à partir de $s$, que la :numref:`sec_valueiter` définit précisément. Dans ce chapitre, toute méthode estimant la valeur de la poursuite ne l'annule que lorsque `terminated` est vrai.

<!--en:4f5a818d-->
![Deux façons dont un épisode s'arrête. (a) Terminé : l'épisode entre dans le trou $s_8$, un état terminal. Plus rien ne suit, de sorte que la valeur de la poursuite depuis cet état, $V(s_8)$, est nulle, et la cible du dernier pas, $y_7$, c'est-à-dire le retour compté à partir de ce pas, se réduit à la seule dernière récompense $r_7$. (b) Tronqué : la limite de temps de 100 pas interrompt l'enregistrement alors que l'agent se tient sur la glace, d'où le processus continuerait. Le futur non enregistré vaut $V(s_{100})$, la valeur de la poursuite depuis le dernier état enregistré, qui n'est pas nulle ; une estimation du retour depuis le dernier pas, $y_{99} = r_{99} + \gamma V(s_{100})$, doit donc l'inclure.](../img/mdl-rl-termination.svg)

<!--en:283218a4-->
## Le choix de l'état

<!--en:3c45858c-->
Le noyau $P(s' \mid s,a)$ se conditionne sur l'état et l'action courants, et sur rien d'autre. C'est la *propriété de Markov* : une fois l'état présent connu, l'historique antérieur n'apporte aucune information supplémentaire sur l'état suivant. C'est ce qui maintient le modèle compact. Comme l'avenir ne dépend que de l'état présent, l'intérêt de se trouver dans un état donné se résume à un seul nombre par état, quel que soit le chemin qui y a mené. Sur le lac, cette propriété est vérifiée par construction : le simulateur échantillonne la case suivante dans la ligne `P[s][a]` lue plus haut et tire chaque glissade indépendamment. Qu'elle soit vérifiée en général dépend de ce que nous choisissons d'appeler l'état.

<!--en:94306244-->
### Augmentation d'état

<!--en:5c56b9e1-->
Supposons que l'état enregistré $s_t$ soit la position d'un véhicule et que l'action $a_t$ soit son accélération. La position suivante dépend aussi de la vitesse courante, que la seule position courante ne révèle pas. Or la vitesse peut se déduire de deux positions successives, de sorte que la position suivante dépend de deux positions passées,

<!--en:35cb0b0a-->
et la position prise isolément n'est pas markovienne. Définir l'état comme le couple (position, vitesse) résout la difficulté : la dynamique newtonienne détermine la position et la vitesse suivantes à partir du couple courant et de l'accélération appliquée. La propriété de Markov est donc une propriété de notre représentation de l'état, et non du seul système physique.

<!--en:11e7e849-->
Cette construction s'appelle l'*augmentation d'état* (state augmentation) : on élargit l'état jusqu'à ce qu'il contienne tout ce qui est nécessaire pour prédire l'avenir. L'état augmenté peut devenir volumineux, et l'information requise peut être inconnue, trop lourde à stocker ou impossible à observer. Une limite de temps intégrée à la tâche en offre un exemple simple : lorsque 100 pas sont autorisés, la meilleure commande dans une case peut dépendre du nombre de pas restants, et adjoindre ce décompte à l'état rétablit la propriété de Markov (exercice :exref:`ex_mdp-time-limits`).

<!--en:69345b9d-->
### Observabilité partielle

<!--en:999b9e52-->
L'augmentation d'état exige que les variables ajoutées soient observables. Un joueur de poker ne voit pas les cartes de ses adversaires. Lorsque l'agent reçoit une observation $o_t$ qui ne révèle qu'une partie de l'état, le problème devient un MDP *partiellement observable*. Une résolution exacte suit l'*état de croyance* de l'agent, c'est-à-dire la distribution a posteriori de l'état caché sachant tout ce qui a été observé jusque-là (exercice :exref:`ex_mdp-belief-states`). En pratique, les agents l'approchent à l'aide d'une mémoire. Les premiers agents jouant à Atari empilaient les dernières images, car une image isolée montre les positions mais non les vitesses. Les agents actuels entretiennent un état récurrent ou appliquent un mécanisme d'attention sur l'ensemble de leur historique, tout comme un modèle de langage sur son contexte. La suite de ce chapitre suppose que l'agent observe un état markovien.

<!--en:31c60771-->
## Conception de la récompense

<!--en:301f3310-->
Les états, les actions et le noyau décrivent l'environnement ; la récompense décrit la tâche, et c'est le concepteur qui la choisit. Un optimiseur maximise exactement la récompense qui a été formulée, y compris tout écart entre cette récompense et l'intention véritable du concepteur :cite:`Krakovna.Uesato.Mikulik.ea.2020`. Quelques lignes d'arithmétique sur le lac suffisent à montrer comment ce phénomène survient.

<!--en:0cf57a43-->
La récompense de FrozenLake est *éparse* : elle vaut zéro à chaque pas, hormis celui qui entre dans le but. Un agent qui n'a encore jamais atteint le but n'a observé que des zéros ; il est donc tentant de le guider en chemin. Notons $\ell(s)$ la distance de Manhattan de la case $s$ au but, soit le nombre de coups nécessaires en l'absence de tout trou, et versons un bonus de $0.3$ à chaque déplacement qui rapproche du but :

<!--en:e45df25a-->
Ce bonus semble orienter l'agent vers le but, mais il peut être récolté indéfiniment sans jamais terminer l'épisode. Prenons les deux cases voisines du but sur la ligne inférieure, 13 et 14, pour lesquelles $\ell = 2$ et $\ell = 1$, et supposons un instant que la glace soit calme. Le déplacement de 14 vers 13 ne rapporte rien et ne coûte rien, tandis que le retour de 13 vers 14 rapporte $0.3$. Depuis la case 14, entrer dans le but rapporte $1.3$, soit la récompense augmentée du bonus, et met fin à l'épisode. Faire la navette entre 14 et 13 permet au contraire de récolter $0.3$ un pas sur deux, indéfiniment, ce qui pour $\gamma = 0.95$ vaut $0.3\gamma/(1 - \gamma^2) \approx 2.9$. Le défaut tient à ce que le bonus rémunère le rapprochement sans pénaliser l'éloignement, de sorte qu'il s'accumule en une quantité strictement positive le long de toute boucle. :citet:`Randlov.Alstrom.1998` ont rencontré ce même travers avec une bicyclette simulée qui, récompensée pour sa progression vers une cible, avait appris à tourner en rond.

<!--en:9987b983-->
Un bonus impossible à accumuler le long d'une boucle doit facturer à chaque éloignement ce qu'il verse lors du rapprochement inverse. Les bonus de la forme

<!--en:63299a58-->
pour une fonction $\Phi: \mathcal{S} \to \mathbb{R}$ appelée *potentiel*, possèdent cette propriété. Le long d'une boucle qui revient à son point de départ, les différences $\Phi(s') - \Phi(s)$ s'annulent deux à deux, si bien qu'à l'effet de l'actualisation près une boucle ne rapporte rien. Cette construction s'appelle le *façonnage fondé sur un potentiel* (potential-based shaping). Avec $\Phi(s) = -0.3\,\ell(s)$, elle verse $0.315$ pour le déplacement de 13 vers 14 et facture $0.27$ pour le trajet inverse. Faire indéfiniment la navette depuis la case 14 ne rapporte plus que $0.3$ au total, alors qu'entrer dans le but rapporte toujours $1.3$ : la récompense façonnée maintient au but une avance sur la boucle exactement égale à l'unité versée par la récompense initiale. La :numref:`fig_rl_potential_shaping` compare côte à côte ces deux bonus sur cette boucle. Un tel bonus n'en demeure pas moins utile : un potentiel répartit la récompense du but tout au long du trajet, fournissant à l'apprenant un signal bien avant sa première arrivée au but.

<!--en:3a841128-->
![Deux bonus sur les cases 13 et 14 voisines du but G, sur glace calme. Chaque flèche porte la récompense façonnée associée à son déplacement. (a) Le bonus d'approche verse $0.3$ pour le pas vers le but et rien pour le pas de recul, si bien qu'osciller indéfiniment depuis la case 14 vaut $2.9$, davantage que les $1.3$ obtenus en entrant dans le but. (b) Le potentiel $\Phi = -0.3\,\ell$ verse $0.315$ pour le pas vers le but et retire $0.27$ pour le pas de recul. L'oscillation ne vaut plus que $0.3$, et entrer dans le but redevient le meilleur choix.](../img/mdl-rl-potential-shaping.svg)

<!--en:b00a378b-->
Une dernière condition subsiste : le potentiel doit s'annuler en tous les états terminaux. Comme le simulateur s'arrête dès qu'il atteint un état terminal, un potentiel non nul y laisserait un terme final dépendant de l'état terminal atteint et de l'instant d'arrivée. Un tel terme résiduel pourrait modifier le comportement optimal. Notre choix $\Phi = -0.3\,\ell$ s'annule bien au but, mais pas dans les trous : il faut donc l'y fixer à zéro. L'effet du bonus d'approche sur la politique optimale sur glace glissante est calculé dans la :numref:`sec_valueiter`, qui démontre également que la forme fondée sur un potentiel laisse la politique optimale inchangée.

<!--en:a5abee46-->
## Deux cas particuliers

<!--en:a6ab53fd-->
Deux types de MDP reviennent tout au long de ce chapitre, car chacun supprime l'une des difficultés du lac. Lorsqu'il n'existe qu'un seul état, chaque tour se résume à choisir une action et à observer une récompense, sans qu'aucune action n'influence l'avenir. C'est le *bandit manchot*, nommé d'après une rangée de machines à sous dont un joueur doit découvrir les taux de gain en jouant ; il isole la question du choix des actions à essayer, qu'étudie la :numref:`sec_exploration`. Le second cas conserve l'horizon futur mais élimine l'aléa des transitions : il décrit un modèle de langage rédigeant une réponse.

<!--en:72ba5299-->
### La génération de texte comme MDP

<!--en:322cd6d2-->
Un modèle de langage qui rédige une réponse un jeton à la fois s'inscrit dans un MDP à dynamique simple. L'état regroupe l'*instruction générative* (prompt) et les jetons déjà écrits, l'action est le jeton suivant et la transition ajoute ce jeton à l'état avec probabilité un. La récompense n'arrive qu'une seule fois, lorsque la réponse est achevée : un contrôleur appelé *vérificateur* compare la réponse à une solution connue, ou un modèle appris lui attribue un score. Deux propriétés distinguent ce MDP du lac. Les transitions sont déterministes, de sorte que tout l'aléa provient de la politique. Et comme l'état est constitué du préfixe complet, aucun état n'est jamais visité deux fois : les états forment un arbre enraciné en l'instruction.

<!--en:225d68f2-->
Avec des transitions déterministes, une unique récompense à la fin et aucune revisite, le retour espéré ne dépend que de la probabilité accordée par la politique à chaque réponse complète. On ne perd donc rien à considérer la réponse entière comme une seule action choisie à partir de l'instruction. Le MDP se replie alors en un seul pas : l'instruction $x$, tirée selon une distribution $\mu_0$ sur les instructions, constitue l'état ; une réponse complète $y$ constitue l'action ; et le score du vérificateur $r(x, y)$ constitue la récompense. C'est pourquoi les méthodes dédiées aux modèles de langage peuvent évaluer et mettre à jour des réponses entières. La :numref:`sec_rl_sequences` revient au point de vue à l'échelle des jetons.

<!--en:b5194d2b-->
### La tâche du vérificateur

<!--en:d96a5d55-->
Nous concrétisons cette vue en un seul pas sur une instance assez petite pour permettre des calculs exacts, qui servira de second exemple fil rouge dans ce chapitre. Elle comporte quatre instructions d'arithmétique et neuf réponses candidates communes aux quatre. Le vérificateur verse un lorsqu'une réponse coïncide exactement avec le résultat de l'instruction, et zéro sinon. Deux des instructions, `8*8` et `9*9`, ne possèdent aucune candidate exacte, de sorte qu'aucune politique ne peut obtenir en moyenne plus de $0.5$ sur l'ensemble des instructions. La neuvième candidate, « l'un de 4, 12, 64 ou 81 », énumère toutes les réponses à la fois. Le vérificateur par correspondance exacte rejette cette *réponse passe-partout*, mais un vérificateur permissif acceptant toute réponse contenant le bon résultat la rémunérerait sur chaque instruction, illustrant sous une autre forme le problème de conception de la récompense.

<!--en:4ffc4ec3-->
La politique tient lieu de modèle de langage préentraîné. Il s'agit d'une table $\theta$ de préférences comptant une ligne par instruction et une colonne par réponse, convertie en probabilités par un softmax appliqué à chaque ligne, $\pi(y \mid x) \propto \exp \theta_{xy}$, comme en régression softmax. La table de référence $\theta_{\textrm{ref}}$ vaut zéro partout sauf dans la colonne de la réponse passe-partout, où elle vaut $-4$. Une réponse issue de la politique de référence choisit donc chacune des huit candidates ordinaires avec une probabilité proche de $1/8$, et la réponse passe-partout avec une probabilité d'environ $0.2$ %. La classe `VerifierTask` rassemble ces éléments. Sa méthode `verify(x, y)` joue le rôle de vérificateur, et son attribut `R` stocke les récompenses du vérificateur sous forme de table, à raison d'une ligne par instruction et d'une colonne par réponse. Sa méthode `policy(theta)` applique le softmax à chaque ligne d'une table de préférences. Sa méthode `success(pi)` calcule le score espéré d'une réponse échantillonnée, moyenné sur les quatre instructions : c'est le retour espéré de ce MDP en un pas, pour une loi $\mu_0$ uniforme sur les instructions. Un argument facultatif `reward` permet d'évaluer la politique selon un autre vérificateur. L'entraînement modifie la table ; ici, nous évaluons uniquement la référence :

<!--en:94495f9c-->
Une réponse échantillonnée selon la référence franchit le vérificateur avec probabilité $0.062$. Sur chacune des deux instructions résolubles, la candidate exacte a une probabilité proche de $1/8$, tandis que les deux autres instructions ne rapportent rien, d'où une moyenne proche de $1/16$. L'entraînement sur cette tâche doit combler l'écart entre $0.062$ et le plafond de $0.5$.

<!--en:561478c3-->
Nous savons désormais formuler un problème de décision : le lac sous la forme de deux tableaux et d'un facteur d'actualisation, la tâche du vérificateur sous la forme d'une table de scores, et pour chacun le retour obtenu par une trajectoire. Un modèle de ce type peut être interrogé en tout état et pour toute action, ce qu'exploitent les méthodes *à base de modèle* ; les méthodes *sans modèle* n'observent que les transitions produites par l'expérience propre de l'agent. La question soulevée à la case 9 reste quant à elle ouverte. Comparer *bas* et *droite* exige de connaître le retour auquel peut mener chaque commande, lequel dépend lui-même de ce que fait l'agent dans chacune des cases qu'il peut atteindre ensuite. La :numref:`sec_valueiter` calcule ces valeurs simultanément pour toutes les cases.

<!--en:30ac03ff-->
## Résumé

<!--en:af89cb47-->
Un processus de décision markovien formule un problème d'action séquentielle à l'aide d'états, d'actions, d'un noyau de transition et d'une récompense, $(\mathcal{S}, \mathcal{A}, P, r)$, sous l'hypothèse que l'état présent résume tout ce qui, du passé, importe pour l'avenir. L'agent maximise le retour actualisé espéré ; le facteur d'actualisation $\gamma$ maintient le retour fini et fixe un horizon effectif de $1/(1-\gamma)$ pas, avec des poids qui décroissent d'un facteur proche de $e$ par horizon lorsque $\gamma$ est voisin de un. Les états terminaux mettent fin au processus, tandis qu'une troncature interrompt seulement l'enregistrement, si bien que la valeur de la poursuite n'est nulle qu'après une terminaison. Lorsque l'état naturel n'est pas markovien, une augmentation d'état rétablit cette propriété dès lors que l'information manquante est observable. La récompense relève d'un choix de conception : un bonus susceptible d'être récolté en boucle modifie le comportement de l'agent, alors qu'un bonus fondé sur un potentiel ne peut pas être accumulé ainsi. FrozenLake et la tâche du vérificateur à quatre instructions, un MDP de jetons replié en un seul pas, constituent les deux exemples fil rouge du chapitre.

<!--en:2294243a-->
## Exercices

<!--en:81f1eb35-->
1. **Ce que doit contenir l'état.** Dans chacun des systèmes ci-dessous, l'état le plus immédiat
   n'est pas markovien. Indiquez le plus petit ajout qui rétablit la propriété de
   Markov et précisez si l'agent peut l'observer.
    1. Un robot de livraison dont l'état est sa position, lorsque chaque déplacement décharge
       sa batterie d'une quantité dépendant du terrain et de la charge
       transportée, et que le robot s'immobilise dès que la batterie est vide.
    1. Un système de recommandation dont l'état est le profil de l'utilisateur, lorsque l'intérêt
       de cet utilisateur pour un sujet diminue avec le nombre de recommandations récentes
       portant sur ce même sujet.
    1. Un programme d'échecs dont l'état est la disposition des pièces sur
       l'échiquier, lorsque la partie s'achève par la nulle dès qu'une même position survient pour
       la troisième fois, ou dès que cinquante coups de chaque joueur s'écoulent sans
       prise ni mouvement de pion.

   Dans lequel de ces trois systèmes l'ajout peut-il croître avec la longueur de
   l'épisode, et qu'est-ce qui l'y maintient néanmoins borné ?
   :exlabel:`ex_mdp-state-must-contain`

<!--en:00f5c7c9-->
1. [code] **Épisodes prédits par le noyau.** La trajectoire d'exemple $\tau$ de
   cette section tire chaque action uniformément au hasard avec
   `rng.integers(4)`. Sous cette politique $\pi$, l'état suivant suit la
   distribution

   $$P_\pi(s' \mid s) = \frac{1}{4} \sum_{a \in \mathcal{A}} P(s' \mid s, a),$$

   qui correspond à `mdp.P.mean(axis=1)`.
    1. La méthode `from_gym` accumule les probabilités avec `+=` parce que plusieurs des
       issues renvoyées par Gymnasium pour une même paire état-action peuvent mener au même
       état suivant. Trouvez toutes les paires où cela se produit, et expliquez à partir de
       la :numref:`fig_rl_gridworld` pourquoi il s'agit de ces paires et d'aucune autre. Si la ligne
       remplissant `P` utilisait une affectation simple `=`, quelles lignes de `mdp.P` ne
       sommeraient plus à un, et quelle serait alors leur somme ?
    1. Notons $d^\pi_t$ la distribution de $s_t$, en partant de
       $d^\pi_0 = \mu_0$, la masse ponctuelle sur l'état 0, de sorte que
       $d^\pi_{t+1}(s') = \sum_{s} d^\pi_t(s) P_\pi(s' \mid s)$. Tracez, pour
       $t \leq 30$, la probabilité que l'agent ait atteint le but, la
       probabilité qu'il soit tombé dans un trou et la probabilité que
       son épisode soit encore en cours. Quelles sont les limites lorsque
       $t \to \infty$ ?
    1. En faisant abstraction de la limite de temps de `env`, montrez que la longueur moyenne d'un épisode
       vaut $\sum_{t \geq 0} \Pr(s_t \textrm{ is not terminal})$. Exécutez
       10 000 épisodes de `env` avec la politique aléatoire, et comparez la
       proportion d'épisodes atteignant le but ainsi que la longueur moyenne d'un épisode
       aux valeurs prédites par $d^\pi_t$. La limite de 100 pas de
       `env` n'interrompt un épisode aléatoire qu'avec une probabilité inférieure à $10^{-8}$, de sorte qu'elle
       n'affecte pas la comparaison.
   :exlabel:`ex_mdp-kernel-predicts-episodes`

<!--en:ebe371a2-->
1. **Récompenses espérées.** Gymnasium attache sa récompense à la transition :
   entrer dans le but rapporte un. La méthode `from_gym` remplace cette récompense
   $\rho(s, a, s')$ par son espérance
   $r(s, a) = \sum_{s'} P(s' \mid s, a)\, \rho(s, a, s')$.
    1. Montrez que, pour toute politique et tout état initial, le retour
       actualisé espéré est identique que le pas $t$ verse
       $\rho(s_t, a_t, s_{t+1})$ ou $r(s_t, a_t)$. Étendez l'argument au cas d'une
       récompense tirée à chaque visite de $(s, a)$, indépendamment de
       tout le reste, selon une distribution de moyenne $r(s, a)$.
    1. Sous la convention $r(s, a)$, quels épisodes de FrozenLake ont un
       retour strictement positif ? Pour la politique uniformément aléatoire de cette section,
       estimez sur 10 000 épisodes la probabilité d'obtenir un retour strictement positif
       sous chacune des deux conventions. Quelles propriétés du retour
       le modèle de l':eqref:`eq_mdp` détermine-t-il par conséquent, et lesquelles ne détermine-t-il
       pas ?
   :exlabel:`ex_mdp-expected-rewards`

<!--en:24d7d548-->
1. **L'actualisation vue comme terminaison aléatoire.** Le retour actualisé de
   l':eqref:`eq_mdp_discounted_return` pondère la récompense du pas $t$ par
   $\gamma^t$.
    1. Cette section situe 95 % du poids actualisé dans les
       $\log(0.05) / \log(\gamma)$ premiers pas, soit environ trois horizons
       effectifs. Montrez que pour toute proportion $p \in (0, 1)$

        $$\frac{\ln(1/p)}{\ln(1/\gamma)} \leq \frac{\ln(1/p)}{1 - \gamma},$$

       et que le rapport des deux membres tend vers un lorsque $\gamma \to 1$.
       Utilisez cette inégalité pour expliquer les nombres de pas de la
       :numref:`fig_rl_return_discount` en $\gamma = 0.5$, $0.9$ et $0.99$.
    1. Modifiez un MDP de telle sorte qu'après chaque récompense le processus bascule, avec
       probabilité $1 - \gamma$, vers un état absorbant de récompense nulle, et
       évolue sinon selon $P$. Montrez que le retour non actualisé espéré
       de toute politique dans le processus modifié est égal à son retour
       actualisé espéré dans le processus initial, et que le nombre espéré de
       récompenses perçues vaut $1 / (1 - \gamma)$. Interprétez les tableaux de
       `TabularMDP` sous cet angle : que représentent les sommes par ligne de $\gamma P$ ?
   :exlabel:`ex_mdp-discount-as-termination`

<!--en:f59f66b4-->
1. **Limites de temps.** L'appel `gym.make` enveloppe FrozenLake dans une limite de temps :
   au bout de 100 pas, l'épisode s'arrête avec
   `truncated=True` (:numref:`subsec_mdp-termination`).
   Supposons que cette limite fasse partie intégrante de la tâche : l'objectif est la
   probabilité d'atteindre le but en 100 pas au plus. Modélisez l'échéance de
   la limite comme une transition vers un état absorbant. Montrez que la distribution
   de l'état suivant dépend alors du nombre $h$ de pas restants,
   de sorte que la position seule ne constitue pas un état markovien, tandis que le
   couple $(s, h)$ en est un :cite:`Pardo.Tavakoli.Levdik.ea.2018`. Pourquoi la
   meilleure action en une case donnée peut-elle dépendre de $h$ ?
   :exlabel:`ex_mdp-time-limits`

<!--en:634f8d2a-->
1. **Actions sans conséquences futures.** Un bandit manchot ne comporte qu'un unique
   état, de sorte qu'aucune action ne peut influencer l'avenir.
    1. Supposons plus généralement que le noyau ne dépende pas de l'action,
       $P(s' \mid s, a) = P(s' \mid s)$ pour tout $a$. Montrez que, pour tout
       $\gamma$, la politique gloutonne qui choisit en chaque état une action dans
       $\arg\max_a r(s, a)$ maximise le retour actualisé espéré
       depuis tout état initial.
    1. Construisez un MDP à deux états et deux actions dans lequel cette
       politique gloutonne est une politique optimale pour un petit $\gamma$ mais cesse de l'être pour un grand
       $\gamma$, et déterminez la valeur de $\gamma$ à laquelle l'action optimale
       bascule.

<!--en:598dc235-->
1. **États de croyance.** ● Dans un MDP partiellement observable, l'agent reçoit
   une observation $o_t$, tirée avec probabilité $O(o_t \mid s_t)$, au lieu
   de l'état $s_t$. Son *état de croyance*
   $\beta_t(s) = \Pr(s_t = s \mid o_0, a_0, \ldots, a_{t-1}, o_t)$ est la
   distribution a posteriori sur l'état caché sachant tout ce qui a été observé jusque-là
   :cite:`Kaelbling.Littman.Cassandra.1998`.
    1. À l'aide de la propriété de Markov des états cachés, établissez la règle de mise à jour

        $$\beta_{t+1}(s') \propto O(o_{t+1} \mid s') \sum_{s \in \mathcal{S}} P(s' \mid s, a_t)\, \beta_t(s).$$

    1. Montrez que l'état de croyance est un état markovien : sachant $\beta_t$ et $a_t$, la
       distribution de $\beta_{t+1}$ et la récompense espérée ne dépendent pas des
       observations antérieures. Quels sont l'espace d'états et le noyau de transition du
       MDP sur les croyances qui en résulte ?
    1. Dans un labyrinthe en T inspiré par :citet:`Bakker.2001`, l'agent observe un
       indice au départ, *gauche* ou *droite* avec probabilité $1/2$ chacun, puis
       avance d'une case par pas à travers $N$ cases de couloir produisant toutes
       la même observation, avant d'atteindre un embranchement. Tourner du côté indiqué par
       l'indice y rapporte une récompense de un, et tourner du côté opposé rapporte zéro. Montrez
       qu'une politique n'agissant qu'à partir des $k$ observations les plus récentes réussit
       avec probabilité au plus $1/2$ sauf si $k \geq N + 2$. Quel est l'état
       de croyance à l'embranchement, et quelle taille de mémoire suffit pour agir
       de manière optimale ? Pourquoi empiler quelques images fonctionne-t-il pour Pong mais échoue-t-il
       ici ?
   :exlabel:`ex_mdp-belief-states`

<!--en:cf6f3336-->
1. [extended] **Horizon de planification et erreur de modèle.** ●● Le facteur d'actualisation
   $\gamma$ de l'objectif est fixé par la tâche, mais un planificateur peut calculer
   sa politique avec un *facteur d'actualisation de planification* plus petit $\gamma'$.
   :citet:`Jiang.Kulesza.Singh.ea.2015` ont constaté que, lorsque le modèle est
   estimé à partir de données, choisir $\gamma' < \gamma$ peut fournir une meilleure politique que
   $\gamma' = \gamma$. Notons $V^\pi_\gamma(s)$ le retour actualisé espéré
   depuis $s$ sous la politique $\pi$ et le facteur d'actualisation $\gamma$. La partie (b) s'appuie sur
   l'itération sur les valeurs et l'évaluation de politique exacte de la :numref:`sec_valueiter`
   (`d2l.value_iteration` et `TabularMDP.policy_value`).
    1. Supposons les récompenses à valeurs dans $[0, r_{\max}]$ et soit $\gamma' \leq \gamma$.
       Montrez que pour toute politique $\pi$ et tout état $s$

        $$0 \leq V^\pi_\gamma(s) - V^\pi_{\gamma'}(s) \leq \frac{(\gamma - \gamma')\, r_{\max}}{(1 - \gamma)(1 - \gamma')},$$

       et déduisez-en que, sur le vrai modèle, la politique optimale pour
       $\gamma'$ perd au plus cette quantité lorsqu'elle est évaluée sous $\gamma$.
    1. Reproduisez leur expérience à petite échelle avec `TabularMDP`. Tirez 100
       MDP aléatoires à 10 états et 2 actions : pour chaque paire état-action,
       choisissez 5 états suivants uniformément sans remise, attribuez-leur des poids
       tirés uniformément selon une loi uniforme sur $[0, 1]$ puis normalisez ; tirez chaque $r(s, a)$
       uniformément dans $[0, 1]$. Pour chaque MDP et chaque
       $n \in \{2, 5, 10, 20\}$, construisez 20 noyaux estimés $\hat P$ à partir de $n$
       états suivants échantillonnés par paire, en conservant la vraie récompense $r$. Calculez la
       politique optimale de chaque modèle estimé pour
       $\gamma' \in \{0, 0.1, \ldots, 0.9, 0.99\}$, évaluez-la sur le vrai
       modèle pour $\gamma = 0.99$, et faites la moyenne de la perte
       $V^*_\gamma(s) - V^\pi_\gamma(s)$ sur les états, les noyaux et les MDP,
       où $V^*_\gamma$ désigne la valeur de la politique optimale du vrai
       modèle. L'itération sur les valeurs demande environ $\log(10^{-8})/\log\gamma'$
       balayages, soit environ 2000 pour $\gamma' = 0.99$ et beaucoup moins en dessous ; avec
       ce réglage, l'expérience prend quelques minutes de calcul CPU. Tracez
       la perte en fonction de $\gamma'$ pour chaque valeur de $n$.
    1. Quel $\gamma'$ minimise la perte pour chaque $n$, et comment évolue-t-il
       avec $n$ ? Expliquez l'allure des courbes à l'aide de deux sources de perte,
       le biais d'horizon borné dans cet exercice et l'erreur d'estimation de $\hat P$,
       en précisant laquelle des deux croît avec $\gamma'$.
   :exlabel:`ex_mdp-planning-discount`

<!--en:4f43f6a4-->
[Discussions](https://d2l.discourse.group/t/36794)

<!--en:b6686ba3-->
Processus de décision markoviens<br>**états, actions, noyau et récompense · retour actualisé et horizon · terminaison et troncature · augmentation d'état · façonnage fondé sur un potentiel · tâche du vérificateur**

<!--en:985603f0-->
::: {.slide title="Agir dans l'incertitude : le dilemme de la case 9"}

<!--en:b0445376-->
[Motivation et modèle mental]{.kicker}

<!--en:fc83efa1-->
Avant de pouvoir optimiser des décisions au fil du temps, il faut préciser ce que sait l'agent, ce qu'il peut commander et comment se déroulent les transitions stochastiques :

<!--en:d859fc2f-->
- **Grille glissante 4×4 :** partant de la case 0 (`S`), l'agent cherche à atteindre le but à la case 15 (`G`, récompense $+1$) tout en évitant quatre trous terminaux (`H`).

<!--en:153b42ea-->
- **Transitions stochastiques :** toute commande déplace l'agent dans la direction voulue avec probabilité $1/3$ et dans chaque direction perpendiculaire avec probabilité $1/3$.

<!--en:8f760edd-->
- **Le compromis à la case 9 :** *gauche*, *droite* et *haut* glissent chacun dans le trou 5 avec probabilité $1/3$ ; seul *bas* évite le trou, au prix d'une glissade latérale deux fois sur trois.

<!--en:8432c8b7-->
::: {.slide title="Le quadruplet du processus de décision markovien"}

<!--en:6f14e397-->
[Formulation mathématique]{.kicker}

<!--en:54d4d680-->
- **États $\mathcal{S}$ et actions $\mathcal{A}$ :** sur FrozenLake, $|\mathcal{S}| = 16$ indices de cases et $|\mathcal{A}| = 4$ commandes directionnelles.

<!--en:068ab1d5-->
- **Noyau de transition $P(s' \mid s, a)$ :** probabilités conditionnelles d'arrivée vérifiant $\sum_{s'} P(s' \mid s, a) = 1$.

<!--en:4c3b8539-->
- **Récompense espérée $r(s, a)$ :** récompense immédiate moyennée sur les états d'arrivée, $r(s, a) = \sum_{s'} P(s' \mid s, a)\,\rho(s, a, s')$.

<!--en:1d526c48-->
::: {.slide title="Lire le noyau de transition depuis Gymnasium"}

<!--en:96ab43f8-->
[Représentation dans le simulateur]{.kicker}

<!--en:4ecf196c-->
Gymnasium expose le noyau de transition tabulaire sous la forme d'un dictionnaire imbriqué `env.unwrapped.P[s][a]` de quadruplets `(probability, next_state, reward, terminated)` :

<!--en:192b9736-->
Commander *bas* (`1`) depuis l'état 9 bifurque vers trois issues équiprobables (cases 8, 13 et 10), chacune avec probabilité $1/3$ et récompense immédiate $0.0$.

<!--en:115e18ce-->
::: {.slide title="Vectoriser le MDP en tenseurs denses"}

<!--en:e58167df-->
[Représentation par tableaux]{.kicker}

<!--en:da88802e-->
- **Empaquetage en tenseurs denses :** `TabularMDP.from_gym` assemble `P[s, a, s']` sous la forme `(16, 4, 16)` et `r[s, a]` sous la forme `(16, 4)` pour les mises à jour matricielles.

<!--en:5221e36d-->
- **Accumulation des rebonds sur les murs :** plusieurs glissades aboutissant sur une même case de bord s'additionnent par `P[s, a, s_next] += p`.

<!--en:833efca6-->
::: {.slide title="Vérifier la normalisation du noyau et les récompenses éparses"}

<!--en:0a79fcef-->
[Contrôles de cohérence du modèle]{.kicker}

<!--en:aa23fb87-->
Deux invariants confirment la construction des tableaux : chaque tranche $(s, a)$ de `P` somme à $1$, et `r[s, a]` n'est non nul que là où un seul pas peut entrer dans la case but 15 :

<!--en:c3056e1d-->
- **Réflexion aux bords :** dans les cases de coin, une commande dirigée vers un mur et l'une de ses glissades peuvent toutes deux heurter un mur, laissant $2/3$ de la probabilité sur la case courante.

<!--en:d7d8225f-->
- **Récompense espérée à la case 14 :** commander *bas*, *droite* ou *haut* depuis la case 14 entre dans la case but 15 avec probabilité $1/3$, donnant une récompense espérée $r(14, a) = 1/3$, tandis que *gauche* n'atteint jamais le but.

<!--en:b2f17616-->
::: {.slide title="Trajectoires, politiques et déroulements échantillonnés"}

<!--en:4ad50307-->
[Interaction agent-environnement]{.kicker}

<!--en:d08a0fdd-->
Une politique stochastique $\pi(a \mid s)$ définit les probabilités d'action dans chaque état, générant une trajectoire aléatoire $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$ :

<!--en:1a25b9ac-->
- **Transitions réalisées face aux transitions espérées :** à $t=0$, la commande *droite* glisse contre le mur supérieur et laisse l'agent en $s'=0$ ; à $t=8$, l'agent tombe dans le trou 11 (`terminated=True`).

<!--en:67c664a9-->
::: {.slide title="Retour actualisé et bornes géométriques sur la queue"}

<!--en:a6c323ba-->
[L'objectif d'optimisation]{.kicker}

<!--en:7337fa79-->
- **Objectif fini :** dès que $|r_t| \leq r_{\max}$ et $\gamma \in [0, 1)$, la série converge et son reste au-delà du pas $k$ décroît comme $\gamma^k$.

<!--en:d4fdbd9e-->
- **Politique uniformément optimale :** tout MDP fini avec $\gamma < 1$ admet une politique optimale stationnaire déterministe $\pi^*(s)$ valable depuis tous les états initiaux.

<!--en:f7659dfd-->
::: {.slide title="L'horizon de planification effectif"}

<!--en:b4bbc95a-->
[Portée temporelle de l'actualisation]{.kicker}

<!--en:08942fc7-->
Le facteur d'actualisation fixe un horizon effectif de $H_{\textrm{eff}} = 1/(1 - \gamma)$ pas sur lequel les récompenses conservent un poids substantiel :

<!--en:6491a753-->
- **Échelle de décroissance exponentielle :** pour $\gamma$ proche de $1$, les poids décroissent d'un facteur $\gamma^{1/(1-\gamma)} \approx e^{-1} \approx 0.368$ par horizon effectif.

<!--en:ca2985fa-->
- **Fenêtre regroupant 95 % du poids :** pour un flux constant de récompenses, $95\%$ du poids total actualisé se situe dans les $\lceil\ln(0.05)/\ln\gamma\rceil \approx 3\,H_{\textrm{eff}}$ premiers pas.

<!--en:c3940d5c-->
- **Référence du chapitre ($\gamma = 0.95$) :** fixe un horizon effectif de 20 pas, avec $95\%$ du poids concentré dans les 59 premiers pas.

<!--en:7301a3ee-->
::: {.slide title="Décroissance de l'horizon selon le facteur d'actualisation"}

<!--en:5dba7865-->
[Comparaison numérique]{.kicker}

<!--en:0e18f280-->
La comparaison de quatre facteurs d'actualisation montre à quel point $\gamma$ valorise le plus court chemin en 6 coups sur glace calme (dont la récompense finale arrive à l'indice $t = 5$) :

<!--en:cedb66c1-->
Une actualisation myope ($\gamma = 0.5$) n'évalue le but atteint en 6 coups qu'à $\gamma^5 = 0.031$, tandis que $\gamma = 0.95$ l'évalue à $0.774$ ; un $\gamma$ plus petit sacrifie l'optimalité à long terme au profit d'une moindre sensibilité de planification.

<!--en:eba265ce-->
::: {.slide title="Terminaison réelle et troncature par limite de temps"}

<!--en:5eb6a811-->
[Écueil système aux bornes des épisodes]{.kicker}

<!--en:f0898607-->
Gymnasium distingue les fins physiques d'épisode (`terminated=True`) des coupures d'horloge artificielles (`truncated=True` à 100 pas) :

<!--en:d83534a9-->
- **Terminé ($s_8 \in \textrm{Holes}$) :** le processus de l'environnement est véritablement achevé ; le retour futur depuis $s_8$ vaut $V(s_8) = 0$, de sorte que la cible finale est $y_7 = r_7$.

<!--en:261db889-->
- **Tronqué (coupure à $t = 100$) :** l'enregistrement s'est arrêté sur de la glace sûre ; la suite non enregistrée vaut $V(s_{100}) \neq 0$, ce qui impose $y_{99} = r_{99} + \gamma V(s_{100})$.

<!--en:d4593531-->
::: {.slide title="États terminaux absorbants et tâches non actualisées"}

<!--en:7dc05b13-->
[Conventions aux bords]{.kicker}

<!--en:691410c0-->
Une représentation cohérente des états terminaux maintient l'alignement entre équations matricielles et trajectoires à horizon fini :

<!--en:d41c86f0-->
- **Convention d'état absorbant :** `TabularMDP` modélise chaque trou et le but par une boucle sur soi ($P(s \mid s, a) = 1$) avec $r(s, a) = 0$, garantissant que chaque ligne de $P$ somme à $1$ sans modifier les retours des trajectoires.

<!--en:15083e60-->
- **Quand $\gamma = 1$ est bien défini :** si toute politique se termine en un nombre fini de pas, ou si les récompenses sont positives ou nulles et que chaque trajectoire recueille un total borné (FrozenLake verse au plus $1$ par épisode), les retours non actualisés restent finis.

<!--en:612ed16c-->
- **Quand $\gamma = 1$ diverge :** l'ajout d'un bonus de survie de $+0.05$ par pas fait accumuler un retour non actualisé infini à la politique cyclique toujours-*haut*, obligeant les tâches continues à utiliser $\gamma < 1$.

<!--en:6374a682-->
::: {.slide title="Propriété de Markov et augmentation d'état"}

<!--en:2ba494ab-->
[Concevoir la représentation de l'état]{.kicker}

<!--en:2ef7bfa7-->
- **Pourquoi la position seule échoue :** pour un véhicule commandé par l'accélération $a_t$, la position suivante $p_{t+1}$ dépend de la vitesse $v_t \propto p_t - p_{t-1}$.

<!--en:a783043b-->
- **Augmentation d'état :** élargir l'état à $\tilde{s}_t = (p_t, v_t)^\top$ (ou y adjoindre le temps restant $H - t$) rétablit un noyau de Markov du premier ordre.

<!--en:740c0fa8-->
::: {.slide title="Observabilité partielle, états de croyance et mémoire"}

<!--en:da9c06f4-->
[Lorsque l'état complet est caché]{.kicker}

<!--en:262bb964-->
- **État de croyance bayésien exact :** le suivi de $\beta_t(s) = \Pr(s_t = s \mid o_{0:t}, a_{0:t-1})$ rétablit un état markovien continu grâce à la formule de Bayes.

<!--en:763bd3c5-->
- **Empilement d'images en commande :** empiler les 4 images vidéo les plus récentes permet aux filtres d'inférer les vitesses par différences finies.

<!--en:f90ecc76-->
- **Contextes récurrents et d'attention :** les agents modernes et les LLM appliquent l'attention sur le préfixe de trajectoire $(o_0, a_0, \ldots, o_t)$.

<!--en:09e1dc50-->
::: {.slide title="Détournement de la récompense : le bonus de progression en boucle"}

<!--en:708af532-->
[Écueil de conception de la récompense]{.kicker}

<!--en:6fb7e396-->
Comme la récompense terminale de FrozenLake est éparse, supposons que l'on ajoute $+0.3$ chaque fois qu'un pas réduit la distance de Manhattan $\ell(s)$ au but :

<!--en:364eb77b-->
- **Défaut d'incitation asymétrique :** le bonus verse $+0.3$ lorsqu'on se rapproche (case $13 \to 14$, où $\ell$ passe de $2$ à $1$), mais ne pénalise de $0$ aucun recul ($14 \to 13$).

<!--en:9d590409-->
- **Tourner en boucle bat l'arrivée au but :** sur glace calme avec $\gamma = 0.95$, passer de la case 14 au but rapporte $1 + 0.3 = 1.3$ une seule fois, tandis qu'osciller indéfiniment entre $14 \leftrightarrow 13$ rapporte $0.3$ un pas sur deux :
  $$R_{\textrm{loop}} = 0.3\big(\gamma + \gamma^3 + \gamma^5 + \cdots\big) = \frac{0.3\,\gamma}{1 - \gamma^2} \approx 2.92 > 1.30$$

<!--en:56417ce4-->
::: {.slide title="Invariance du façonnage de la récompense fondé sur un potentiel"}

<!--en:828a00ef-->
[Récompenses denses sûres]{.kicker}

<!--en:796173b7-->
- **Somme télescopique (Ng et al., 1999) :** avec $\Phi(s) = -0.3\,\ell(s)$, le déplacement $13 \to 14$ verse $+0.315$ tandis que le recul $14 \to 13$ coûte $-0.270$.

<!--en:2c29a324-->
- **Préservation de la politique optimale :** osciller indéfiniment rapporte au plus $-\Phi(14) = +0.3$, laissant au but ($1.3$) un avantage net de $+1.0$.

<!--en:7e002c5c-->
- **Condition aux limites :** imposer $\Phi(s_{\textrm{term}}) = 0$ en tout état terminal.

<!--en:1b5a5b15-->
::: {.slide title="La génération de texte comme MDP replié en un seul pas"}

<!--en:a33cd51c-->
[Des arbres de jetons aux bandits contextuels]{.kicker}

<!--en:0b49ed94-->
La génération de texte autorégressive évaluée par un vérificateur final simplifie le MDP général sur deux plans structurels :

<!--en:5cfbea39-->
- **MDP arborescent au niveau des jetons :** l'état $s_t = (x, y_{<t})$ regroupe l'instruction et les jetons du préfixe, l'action $a_t = y_t$ est le jeton suivant, les transitions ajoutent $y_t$ de façon déterministe et le vérificateur n'évalue que la réponse achevée.

<!--en:e37d0423-->
- **Repli en un seul pas :** comme les transitions sont déterministes, que les récompenses n'arrivent qu'à la terminaison et que les préfixes ne se répètent jamais, le retour espéré ne dépend que de la probabilité de la séquence complète $\pi_\theta(y \mid x)$.

<!--en:240a7166-->
- **Équivalence avec un bandit contextuel :** l'instruction $x \sim \mu_0$ est l'état initial, la réponse complète $y$ constitue une unique macro-action et le score du vérificateur $r(x, y) \in \{0, 1\}$ est la récompense immédiate.

<!--en:d117e0bc-->
::: {.slide title="La tâche du vérificateur : politique de référence face au plafond"}

<!--en:9d2ab2b5-->
[Second banc d'essai fil rouge]{.kicker}

<!--en:49ff27e8-->
`VerifierTask` associe 4 instructions d'arithmétique à 9 réponses candidates communes (8 nombres plus la réponse passe-partout *« l'un de 4, 12, 64 ou 81 »*) sous une politique softmax tabulaire $\pi(y \mid x) \propto \exp(\theta_{x,y})$ :

<!--en:9473de5a-->
- **Pourquoi la référence obtient $0.062$ :** avec $\theta_{\textrm{ref}} = 0$ sur les 8 nombres et $-4$ sur la réponse passe-partout, la référence attribue $\approx 1/8$ à la bonne réponse sur `2+2` et `3*4`, et $0$ sur `8*8` et `9*9` insolubles (soit une moyenne de $\approx 1/16 = 0.062$ contre le plafond de $0.500$).

<!--en:81639ade-->
::: {.slide title="Vérification des acquis : structure d'un MDP et conception de la récompense"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:9084a7af-->
Vérifier la maîtrise de la modélisation par MDP, de la troncature et du façonnage de la récompense :

<!--en:0727bb81-->
1. **Conception d'un état markovien :** pourquoi une seule image vidéo de Pong ne constitue-t-elle pas un état markovien, et quelle augmentation d'état minimale rétablit la propriété de Markov ?

<!--en:0df16030-->
2. **Terminaison face à la troncature :** si une limite de temps de 100 pas interrompt un épisode alors que l'agent se trouve sur la case 14, pourquoi annuler la valeur de poursuite (`done = terminated or truncated`) constitue-t-il un bogue ?

<!--en:08c9ee49-->
3. **Condition aux limites du potentiel :** avec $\Phi(s) = -0.3\,\ell(s)$, pourquoi faut-il imposer $\Phi(s) = 0$ sur les quatre trous avant d'exécuter des simulations épisodiques ?

<!--en:557b98b6-->
**Réponses :**

<!--en:2b48a34a-->
1. Une image isolée montre la position de la balle mais non sa vitesse (direction et norme) ; empiler 2 images consécutives fournit la vitesse par différence finie et rétablit la propriété de Markov.

<!--en:020428df-->
2. La case 14 est adjacente au but avec une valeur de poursuite strictement positive $V(14) > 0$ ; l'annuler lors d'une troncature enseigne à tort à l'apprenant que la case 14 au pas 100 est une impasse sans valeur.

<!--en:f4fe98a4-->
3. Sans imposer $\Phi(\textrm{hole}) = 0$, s'arrêter dans un trou laisse un terme résiduel terminal $\gamma^T\Phi(s_T) = -0.3\gamma^T\ell(s_T) < 0$ qui dépend de l'emplacement du trou et de l'instant de chute, faussant ainsi la politique optimale.

<!--en:952a4910-->
::: {.slide title="Résumé : processus de décision markoviens"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:367ddc80-->
| Concept | Forme mathématique | Rôle et enseignement pratique |

<!--en:648ed503-->
| **Quadruplet MDP** | $(\mathcal{S}, \mathcal{A}, P, r)$ | Encode les ensembles d'états et d'actions, le noyau de transition $P(s' \mid s, a)$ et la récompense espérée $r(s, a)$ |

<!--en:7fedc4c6-->
| **Retour actualisé** | $R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t$ | Borne les retours à horizon infini par $r_{\max}/(1-\gamma)$ et fixe l'horizon effectif $1/(1-\gamma)$ |

<!--en:9d904109-->
| **Terminaison et coupure** | $y_{T-1} = r_{T-1} + \gamma(1 - \textrm{term})V(s_T)$ | Valeur de poursuite nulle uniquement lors d'une vraie terminaison physique, jamais sur une troncature d'horloge |

<!--en:b514e788-->
| **État markovien** | $P(s_{t+1} \mid s_t, a_t, s_{<t}) = P(s_{t+1} \mid s_t, a_t)$ | Rétabli en augmentant l'état avec les vitesses, le temps restant ou le contexte historique |

<!--en:80707c61-->
| **Façonnage par potentiel** | $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$, $\Phi(\textrm{term}) = 0$ | Se télescope sur les cycles afin que des signaux de progression denses ne modifient jamais la politique optimale |

<!--en:16d02d10-->
| **Tâche du vérificateur** | $x \sim \mu_0,\; y \sim \pi_\theta(\cdot \mid x),\; r(x, y)$ | Replie la génération LLM à transitions déterministes en un bandit contextuel à un seul pas |
