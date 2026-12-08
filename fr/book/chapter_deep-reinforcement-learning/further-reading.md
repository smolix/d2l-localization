<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:c45e1dc7-->
Chaque section de ce chapitre a présenté une méthode et l'a évaluée sur une tâche de taille réduite. Un lecteur ouvrant un article récent y rencontre des variantes de ces méthodes, dont la plupart ne modifient qu'un seul aspect : un détail de la mise à jour, les données qu'elle peut exploiter, ou ce qu'elle contraint. Cette page recense les variantes les plus fréquemment rencontrées, dans l'ordre du chapitre, en précisant le problème visé et le changement apporté par chacune, avant de se conclure par des ressources de référence et un projet construisant intégralement la boucle de post-entraînement de la :numref:`sec_rl_sequences`.

<!--en:e16fc97d-->
## Optimisation de politique en pratique

<!--en:3a647a0d-->
Le PPO de la :numref:`sec_ppo` atteint le plafond de CartPole, mais une implémentation reproduisant les résultats publiés sur des tâches plus difficiles s'en distingue par une multitude de petits choix que les articles mentionnent rarement. :citet:`Huang.Dossa.Raffin.ea.2022` en ont rattaché 37 à des lignes précises du code de référence. Ceux qui modifient le plus la mise à jour sont les suivants :

<!--en:e3d9467b-->
| détail | ce qu'il change |

<!--en:d331c4dc-->
| normalisation des observations et récompenses | des statistiques glissantes maintiennent les entrées du réseau et les cibles du critique proches de l'échelle unité |

<!--en:b34efdf3-->
| normalisation des avantages par mini-lot | la standardisation par lot de la :numref:`sec_baselines`, appliquée à chaque mini-lot |

<!--en:2cfda119-->
| décroissance du taux d'apprentissage vers zéro | des pas plus petits en fin d'entraînement |

<!--en:203d32d7-->
| initialisation orthogonale, petite tête de politique | la politique initiale est quasi uniforme, de sorte que les premiers rapports restent proches de 1 |

<!--en:d2749ec0-->
| écrêtage de la norme globale du gradient | borne également chaque pas dans l'espace des paramètres |

<!--en:d6bc0311-->
| perte unique pour l'acteur et le critique | les termes de politique, de valeur et d'entropie partagent chaque passe de mini-lot, là où la :numref:`sec_ppo` ajuste d'abord le critique |

<!--en:2b7af87a-->
| écrêtage de la perte de valeur | bande d'écrêtage sur la variation du critique, présente dans certaines implémentations et absente d'autres |

<!--en:eadfa0d7-->
| arrêt anticipé sur la divergence KL approchée | les époques sur un lot s'interrompent dès que la divergence KL mesurée franchit un seuil |

<!--en:daea6e43-->
Deux études ont mesuré lesquels de ces détails comptent réellement. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` ont constaté qu'en leur absence, les rapports de PPO sortent librement de la bande d'écrêtage, et que TRPO doté des mêmes choix d'implémentation obtient des performances très proches de PPO, de sorte qu'une part importante de l'avantage de PPO provient du code entourant son objectif. :citet:`Andrychowicz.Raichuk.Stanczyk.ea.2021` ont entraîné des centaines de milliers d'agents sur une grille de tels choix pour en dégager des recommandations : normaliser les observations aidait sur la plupart des tâches, tandis qu'aucune des deux études n'a trouvé d'intérêt à écrêter la perte de valeur. Lire une implémentation maintenue tenant en un seul fichier en parallèle de la :numref:`sec_ppo` traduit directement ce tableau en code.

<!--en:973bddb1-->
L'article original de PPO propose une seconde manière de borner le pas :cite:`Schulman.Wolski.Dhariwal.ea.2017` : une pénalité KL sur l'écart à l'ancienne politique, dont le coefficient est doublé après un lot ayant dépassé une divergence KL cible et divisé par deux lorsqu'il reste en deçà. Moins performante que l'écrêtage lors de leurs expériences, elle demeure très proche de la pénalité par rapport à une référence fixe étudiée à la :numref:`sec_regularized`.

<!--en:f4fdeda7-->
En entraînement distribué, de nombreux acteurs collectent des données avec des copies de la politique en retard de plusieurs mises à jour sur l'apprenant. La cible V-trace d'IMPALA :cite:`Espeholt.Soyer.Munos.ea.2018` corrige les cibles à $n$ étapes de la :numref:`sec_actorcritic` à l'aide de rapports d'importance tronqués à un. Cette troncature maintient la variance bornée et, en contrepartie, les cibles estiment la valeur d'une politique intermédiaire entre celle des acteurs et celle de l'apprenant.

<!--en:a0168576-->
Lorsque le simulateur s'exécute lui-même sur GPU, des milliers d'environnements avancent en parallèle, et le véritable coût devient le temps horloge plutôt que le nombre d'échantillons :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`. PPO avec de très grands lots et une randomisation du domaine constitue alors la recette standard pour la locomotion et la manipulation robotiques :cite:`Rudin.Hoeller.Reist.ea.2022`, tandis que les méthodes hors politique et fondées sur un modèle ci-dessous sont privilégiées dès que les pas sont exécutés sur du matériel réel.

<!--en:af00877e-->
## Apprentissage de valeurs après DQN

<!--en:eeb56867-->
Le DQN de la :numref:`sec_dqn` demande des dizaines de milliers de pas sur CartPole, et son maximum pris sur des estimations bruitées surestime les valeurs. Ses successeurs modifient chacun une pièce de l'édifice. Une cible multi-étapes insère le retour à $n$ étapes de la :numref:`sec_actorcritic` au sein de la cible de Q-learning, afin qu'une récompense atteigne les états antérieurs en moins de mises à jour. Le rejeu priorisé :cite:`Schaul.Quan.Antonoglou.ea.2016` échantillonne les transitions proportionnellement à leur erreur TD et les repondère afin de corriger le biais ainsi introduit. Un réseau en duel (dueling network) :cite:`Wang.Schaul.Hessel.ea.2016` scinde la sortie entre la valeur de l'état et les avantages par action, permettant à la valeur partagée d'apprendre à partir des transitions de toutes les actions.

<!--en:a747ee68-->
Les méthodes distributionnelles apprennent la loi complète du retour plutôt que sa seule espérance, au moyen d'une équation de Bellman portant sur les distributions :cite:`Bellemare.Dabney.Munos.2017`. :citet:`Lyle.Castro.Bellemare.2019` ont montré que, dans les cadres tabulaire et linéaire, les espérances apprises coïncident avec celles de la mise à jour ordinaire, de sorte que leurs gains proviennent de la façon dont cette cible plus riche entraîne un réseau profond. Rainbow :cite:`Hessel.Modayil.vanHasselt.ea.2018` a réuni six de ces améliorations, dont l'estimateur double de la :numref:`sec_dqn`. Son étude d'ablation sur Atari a classé le rejeu priorisé et les cibles multi-étapes comme les briques les plus décisives, et l'estimateur double ainsi que la tête en duel comme les moins déterminantes. Un résultat ultérieur va dans le même sens que Lyle et al. : un critique entraîné avec une perte d'entropie croisée, dont la cible scalaire est répartie sur les classes voisines d'un retour discrétisé, passe à l'échelle sur de grands réseaux là où la perte quadratique échoue :cite:`Farebrother.Orbay.Vuong.ea.2024`. Dreamer et TD-MPC2, présentés plus loin, entraînent leurs fonctions de valeur avec une perte de ce type.

<!--en:8ed574de-->
:citet:`vanHasselt.Doron.Strub.ea.2018` ont mesuré à quelle fréquence la triade mortelle de la :numref:`sec_dqn` perturbe réellement les réseaux Q profonds entraînés sous une large gamme de réglages. Une divergence non bornée s'est révélée rare, mais des estimations dépassant durablement tout retour atteignable étaient fréquentes ; les cibles multi-étapes et les réseaux cibles rendaient ces épisodes plus rares. Deux architectures récentes abandonnent complètement les deux correctifs de la :numref:`sec_dqn`. PQN :cite:`Gallici.Fellows.Ellis.ea.2025` s'entraîne sur des lots issus de nombreux environnements parallèles avec une normalisation de couche au sein du réseau, sans tampon de rejeu ni réseau cible. Les méthodes en flux (streaming) :cite:`Elsayed.Vasan.Mahmood.2024` apprennent de chaque transition une seule fois, dès son arrivée, après normalisation des observations et des récompenses et bornage de l'amplitude de chaque mise à jour. Le rejeu et la copie figée ne constituent donc qu'un remède parmi d'autres aux données corrélées et aux cibles mouvantes.

<!--en:6ccc93a2-->
## Commande continue depuis 2018

<!--en:6a0c1161-->
TD3 :cite:`Fujimoto.vanHoof.Meger.2018` a apporté trois modifications à DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016`, dont l'acteur déterministe exploite les erreurs de son critique : les critiques jumeaux adoptés à la :numref:`sec_sac`, un acteur mis à jour moins souvent que les critiques, et l'ajout d'un bruit sur l'action cible afin d'empêcher l'acteur d'exploiter un pic étroit du critique.

<!--en:5e87cef5-->
Depuis lors, l'essentiel des progrès est venu de l'augmentation du nombre de pas de gradient par pas d'environnement, le taux de mise à jour de la :numref:`sec_sac`, sans que les estimations du critique ne s'emballent. REDQ :cite:`Chen.Wang.Zhou.ea.2021` entretient un vaste ensemble de critiques et prend le minimum sur une paire tirée au hasard parmi eux, ce qui autorise de nombreuses mises à jour par pas. DroQ :cite:`Hiraoka.Imagawa.Hashimoto.ea.2022` remplace cet ensemble par du dropout et une normalisation de couche au sein de deux critiques. CrossQ :cite:`Bhatt.Palenicek.Belousov.ea.2024` fait figure d'exception : il égale REDQ avec une seule mise à jour par pas et sans réseaux cibles ; son critique utilise la normalisation par lots et fait traverser le réseau en un seul lot aux paires état-action courantes et suivantes, afin que toutes deux voient les mêmes statistiques. BRO :cite:`Nauman.Ostaszewski.Jankowski.ea.2024` porte le critique à l'échelle d'un large réseau résiduel muni de normalisation de couche et y associe une exploration optimiste. Le fil directeur commun avec PQN est l'introduction de la normalisation à l'intérieur même du critique.

<!--en:dbd6958e-->
La surestimation n'est pas l'unique limite au taux de mise à jour. :citet:`Nikishin.Schwarzer.DOro.ea.2022` ont observé que des agents entraînés à des taux élevés surapprennent leurs toutes premières données et tirent ensuite mal parti des suivantes, biais de primauté que la réinitialisation périodique des réseaux tout en conservant le tampon de rejeu permet de lever. Grâce à de telles réinitialisations, le taux de mise à jour peut être poussé beaucoup plus haut avant que les retours ne cessent de progresser :cite:`DOro.Schwarzer.Nikishin.ea.2023`.

<!--en:4671e4cb-->
## Modèles, imagination et recherche

<!--en:ef7763ae-->
Le planificateur de la :numref:`sec_model_based` dépense des milliers d'évaluations du modèle par pas réel et ne se fie à son modèle qu'au voisinage des données ; les méthodes ci-dessous exploitent un modèle appris autrement. Dyna :cite:`Sutton.1990` s'en sert pour imaginer des transitions supplémentaires destinées à un apprenant sans modèle, à l'image du modèle par comptage de la :numref:`sec_qlearning` alimentant des mises à jour de Q-learning entre deux pas réels. MBPO :cite:`Janner.Fu.Zhang.ea.2019` s'en tient à de courtes trajectoires imaginées de quelques pas embranchées sur des états du tampon de rejeu, qu'il mêle aux lots de l'acteur-critique souple afin de limiter l'accumulation d'erreurs du modèle. REDQ, vu à la rubrique précédente, a égalé l'efficacité d'échantillonnage de MBPO sans modèle, suggérant qu'une grande part du gain de MBPO provenait du nombre accru de mises à jour par pas réel.

<!--en:ae2866c9-->
PETS :cite:`Chua.Calandra.McAllister.ea.2018` ajuste un ensemble de réseaux probabilistes et planifie à travers des trajectoires échantillonnées par la méthode d'entropie croisée. Les membres de l'ensemble s'accordent là où les données sont denses et divergent ailleurs, de sorte que leur désaccord signale les régions où il ne faut pas se fier au plan. Dreamer :cite:`Hafner.Pasukonis.Ba.ea.2025` apprend à partir d'images un modèle récurrent de la dynamique dans un espace latent appris, et entraîne son acteur et son critique exclusivement sur des trajectoires latentes imaginées, avec un jeu unique d'hyperparamètres à travers de nombreux domaines.

<!--en:4ca316a1-->
Combiner recherche et fonction de valeur apprise boucle la boucle ouverte à la :numref:`sec_model_based`. AlphaZero :cite:`Silver.Schrittwieser.Simonyan.ea.2017,Silver.Hubert.Schrittwieser.ea.2018` explore un arbre en prenant les règles du jeu pour modèle et un réseau de valeur aux feuilles, puis distille les choix de la recherche dans la politique. MuZero :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020` apprend un modèle qui ne prédit que les récompenses, les valeurs et les politiques, sans reconstruire les observations, et effectue sa recherche à l'intérieur de celui-ci. TD-MPC2 :cite:`Hansen.Su.Wang.2024` planifie sur de courts horizons dans un modèle latent et referme chaque plan sur une valeur apprise.

<!--en:e1a51a38-->
Un modèle appris s'avère également précieux lorsqu'aucune nouvelle donnée ne peut être collectée, à condition que l'apprenant hors ligne s'en méfie là où les données sont clairsemées. MOPO :cite:`Yu.Thomas.Yu.ea.2020` et MOReL :cite:`Kidambi.Rajeswaran.Netrapalli.ea.2020` pénalisent les récompenses imaginées là où un ensemble de modèles est en désaccord : c'est le pessimisme de la :numref:`sec_offline`, transposé au modèle.

<!--en:ddb2a44d-->
## Méthodes hors ligne à grande échelle

<!--en:3e2199a9-->
La pénalité de la :numref:`sec_offline` décroît avec la racine carrée du nombre d'occurrences d'une paire état-action dans le journal de données. Avec des actions continues, presque chaque action proposée par une politique apprise présente un effectif nul ; les méthodes profondes hors ligne remplacent donc ce comptage par une grandeur estimable par un réseau. Elles se distinguent par ce qu'elles contraignent :

<!--en:0812710f-->
| méthode | ce qu'elle contraint | comment |

<!--en:03f34a7b-->
| BCQ :cite:`Fujimoto.Meger.Precup.2019` | les actions que la politique peut choisir | un modèle génératif des actions consignées propose des candidates, parmi lesquelles la politique choisit |

<!--en:617d5a47-->
| CQL :cite:`Kumar.Zhou.Tucker.ea.2020` | les valeurs | un terme de perte abaisse $Q$ sur les actions de la politique et le relève sur celles du journal |

<!--en:6727e182-->
| IQL :cite:`Kostrikov.Nair.Levine.2022` | les actions interrogées par l'opérateur de mise à jour | $V$ est ajustée sur un expectile supérieur de $Q$ calculé uniquement sur les actions du journal, puis la politique est extraite par régression pondérée par l'avantage |

<!--en:d4c9ebf6-->
| TD3+BC :cite:`Fujimoto.Gu.2021` | l'écart de la politique aux données | un terme de clonage est ajouté à la perte de l'acteur de TD3 |

<!--en:4facf895-->
Les modèles de séquences conditionnés par le retour, qui forment l'autre grande famille, sont présentés à la :numref:`sec_offline` avec leurs limites.

<!--en:bb6913cb-->
La plupart de ces méthodes ajustent une politique gaussienne ou déterministe, forme que les démonstrations humaines n'ont souvent pas : des opérateurs humains résolvent une même tâche de plusieurs manières, et ajuster une unique gaussienne sur deux trajectoires distinctes les moyenne en une action que personne n'a exécutée. Les politiques par diffusion :cite:`Chi.Feng.Du.ea.2023` clonent les démonstrations à l'aide des modèles génératifs du :numref:`chap_diffusion`, capables de représenter plusieurs modes simultanément, et sont devenues la forme courante du clonage de comportement en robotique. Les méthodes hors ligne prennent alors un tel modèle pour politique et le contraignent vers le journal de données comme ci-dessus :cite:`Wang.Hunt.Zhou.2023`, souvent avant une phase de réglage fin en ligne décrite ci-après.

<!--en:136660bc-->
Nombre d'applications disposent d'un journal initial tout en pouvant collecter un peu de données nouvelles. Cal-QL :cite:`Nakamoto.Zhai.Singh.ea.2023` calibre les valeurs pessimistes afin qu'elles ne descendent jamais sous celles d'une politique de référence telle que la politique de collecte, supprimant ainsi la chute initiale de performance que provoquent sinon des valeurs trop basses au démarrage du réglage fin en ligne. RLPD :cite:`Ball.Smith.Kostrikov.ea.2023` se passe d'entraînement hors ligne et lance d'emblée un apprenant hors politique en ligne, en tirant la moitié de chaque lot dans le journal historique et en employant les critiques normalisés évoqués plus haut.

<!--en:9fa65a88-->
## Variantes de post-entraînement

<!--en:f4229ff7-->
La :numref:`sec_rl_sequences` assemble la mise à jour de post-entraînement à partir du poids de groupe de la :numref:`sec_baselines`, du rapport écrêté de PPO et de la pénalité KL de la :numref:`sec_regularized`, et mentionne DAPO, Dr. GRPO et GSPO. Entraînée à l'échelle des modèles de raisonnement :cite:`Shao.Wang.Zhu.ea.2024,DeepSeekAI.2025`, cette mise à jour s'est heurtée à des difficultés que la tâche à un seul jeton ne peut manifester, auxquelles répondent ces variantes. DAPO :cite:`Yu.Zhang.Zhu.ea.2025` moyenne en outre la perte sur l'ensemble des jetons d'un lot plutôt que d'abord au sein de chaque réponse, afin qu'une réponse longue pèse proportionnellement à sa longueur, et façonne la récompense des réponses coupées par la limite de longueur. Dr. GRPO :cite:`Liu.Chen.Li.ea.2025` impute deux biais aux divisions qu'elle supprime : diviser par la longueur de la réponse dilue la pénalité par jeton des longues réponses fausses, incitant l'entraînement à les allonger, et diviser par l'écart-type du groupe accorde le poids maximal aux instructions génératives (prompt) dont le groupe a presque tout juste ou presque tout faux. GSPO :cite:`Zheng.Liu.Li.ea.2025` a été introduit pour stabiliser les grands modèles à mélange d'experts, dont les rapports par jeton sont particulièrement bruités.

<!--en:11549c34-->
Les récompenses de processus modifient l'origine même du signal de récompense. :citet:`Lightman.Kosaraju.Burda.ea.2024` ont entraîné un modèle de récompense sur des étiquettes humaines portant sur chaque étape individuelle de raisonnement, lequel évaluait mieux les solutions qu'un modèle entraîné sur les seules réponses finales. Une récompense de processus apprise attribue un crédit propre à chaque étape, à l'image des valeurs de préfixes de la :numref:`sec_rl_sequences`, tout en réintroduisant les erreurs exploitables d'un modèle de récompense appris mesurées à la :numref:`sec_regularized`.

<!--en:9d0a786d-->
## Au-delà du chapitre

<!--en:05b55ee2-->
Quatre hypothèses communes à ces deux chapitres peuvent être mises en défaut. Lorsque plusieurs agents apprennent simultanément, l'environnement de chacun inclut les autres et plus rien n'est stationnaire ; l'apprentissage en auto-jeu combiné à la recherche a atteint un niveau surhumain au poker sans limite à deux joueurs :cite:`Brown.Sandholm.2017`. Lorsque l'agent ne perçoit que des observations partielles plutôt que l'état complet, la propriété de Markov de la :numref:`sec_mdp` tombe en défaut, et la politique doit disposer d'une mémoire, sous la forme d'un réseau récurrent ou d'un état de croyance :cite:`Kaelbling.Littman.Cassandra.1998`. Lorsque les tâches varient, un agent peut apprendre à s'adapter à une nouvelle tâche en quelques épisodes (méta-apprentissage), ou apprendre des sous-politiques agissant sur plusieurs pas aux côtés d'une politique de haut niveau choisissant parmi elles (apprentissage hiérarchique). Enfin, lorsque les récompenses sont si rares que des actions aléatoires n'en atteignent presque jamais, l'exploration $\epsilon$-gloutonne et le bonus d'entropie explorent trop lentement, et l'agent doit rechercher activement l'inconnu. Un réseau ne conservant pas d'effectifs de visite convertibles en bonus comme à la :numref:`sec_exploration`, les méthodes profondes leur substituent une grandeur calculable par un réseau : le pseudo-comptage d'un modèle de densité :cite:`Bellemare.Srinivasan.Ostrovski.ea.2016`, l'erreur d'un réseau prédisant l'état suivant :cite:`Pathak.Agrawal.Efros.ea.2017` ou la sortie d'un réseau aléatoire figé :cite:`Burda.Edwards.Storkey.ea.2019`, ajoutés à la récompense là où l'expérience de l'agent est clairsemée. Une autre approche consiste à suivre pendant tout un épisode un membre tiré au hasard au sein d'un ensemble de fonctions de valeur, dont les membres divergent là où les données manquent :cite:`Osband.Blundell.Pritzel.ea.2016`. La synthèse de Murphy :cite:`Murphy.2025` passe en revue ces quatre directions.

<!--en:2619697c-->
## Ouvrages de référence, bancs d'essai et bibliothèques de code

<!--en:a398a79c-->
En complément des ressources fondamentales du :numref:`chap_reinforcement_learning` (notamment les implémentations monofichiers de CleanRL :cite:`Huang.Dossa.Ye.ea.2022` et le catalogue des détails d'implémentation de PPO :cite:`Huang.Dossa.Raffin.ea.2022`), les références suivantes accompagnent des sections précises de ce chapitre :

<!--en:4ec45e61-->
- Les chapitres 11 à 13 de Sutton et Barto :cite:`Sutton.Barto.2018` traitent le $\lambda$-retour et les traces d'éligibilité de la :numref:`sec_actorcritic`, les méthodes acteur-critique qui s'appuient dessus, ainsi que la triade mortelle de la :numref:`sec_dqn` et les résultats démontrables dès que l'un de ses trois ingrédients est retiré ; le chapitre 8 développe Dyna et la planification à l'aide d'un modèle appris (:numref:`sec_model_based`).

<!--en:5ced3d7c-->
- L'étude contrôlée menée par :citet:`Engstrom.Ilyas.Santurkar.ea.2020` accompagne la :numref:`sec_ppo` : à choix d'implémentation identiques, PPO et TRPO affichent des performances quasi indiscernables, preuve qu'une large part de l'avantage pratique de PPO tient à des détails que son objectif mathématique ne mentionne pas.

<!--en:13768bd2-->
- [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) :cite:`Raffin.Hill.Gleave.ea.2021` fournit des jeux d'hyperparamètres réglés par environnement pour PPO (:numref:`sec_ppo`), DQN (:numref:`sec_dqn`) et SAC (:numref:`sec_sac`).

<!--en:79721658-->
- [rliable](https://github.com/google-research/rliable) :cite:`Agarwal.Schwarzer.Castro.ea.2021` propose des intervalles de confiance par rééchantillonnage bootstrap stratifié ainsi que des profils de performance pour comparer rigoureusement des exécutions d'apprentissage profond par renforcement sur un petit nombre de graines.

<!--en:47df5cc5-->
- L'article de synthèse rédigé par :citet:`Levine.Kumar.Tucker.ea.2020` prolonge la :numref:`sec_offline` du diagnostic tabulaire jusqu'aux méthodes profondes hors ligne.

<!--en:8307001c-->
- [The RLHF Book](https://rlhfbook.com/) :cite:`Lambert.2026` développe à l'échelle de modèles de langage complets les méthodes de post-entraînement dont la :numref:`sec_regularized` et la :numref:`sec_rl_sequences` assemblent la règle de mise à jour.

<!--en:2c81a0f1-->
## Un projet

<!--en:99499977-->
La :numref:`sec_rl_sequences` assemble la mise à jour de post-entraînement et l'applique à un groupe unique. Ce projet construit la boucle d'entraînement complète autour d'elle et la vérifie par rapport aux quantités que le chapitre sait calculer exactement.

<!--en:01c88719-->
1. **La tâche.** Utilisez les quatre instructions de la tâche du vérificateur, auxquelles on répond par deux jetons numériques comme à la :numref:`sec_rl_sequences`, de sorte que `04`, `12`, `64` et `81` soient les réponses exactes. La politique est une table de préférences pour le chiffre des dizaines par instruction et pour le chiffre des unités par couple d'instruction et de chiffre des dizaines ; la référence est uniforme.

<!--en:254869dd-->
2. **La mise à jour.** Étendez `grpo_step` à des réponses de deux jetons. Pour chaque instruction, échantillonnez un groupe de 16 réponses, enregistrez les log-probabilités de leurs jetons et normalisez les récompenses au sein du groupe. Effectuez ensuite $E$ époques de montée de gradient de taille du pas 1 sur l'objectif de substitution écrêté par jeton avec $\epsilon_{\textrm{clip}} = 0.2$, moyenné sur les jetons du groupe, diminué de $\beta$ fois le terme $k_3$ de la :numref:`sec_rl_sequences` ; enregistrez la fraction écrêtée à chaque époque.

<!--en:f1987787-->
3. **Les vérifications.** Lors de la première époque, chaque rapport vaut 1 et la fraction écrêtée est nulle ; ainsi, pour $E = 1$, la mise à jour se réduit au pas de REINFORCE muni de poids normalisés par groupe.

<!--en:78a18370-->
4. **Le critère de réutilisation.** Avec $\beta = 0$ et la même taille du pas, quatre époques par groupe doivent atteindre un taux de réussite de 0,9 avec environ deux fois moins de réponses échantillonnées qu'une seule époque, sur toutes les graines que vous essaierez, tandis que la fraction écrêtée croît de la première à la quatrième époque.

<!--en:dd0af492-->
5. **Le critère de pénalisation.** Sur la tâche du vérificateur à un seul jeton munie du vérificateur indulgent de la :numref:`sec_rl_sequences`, utilisez le poids par exclusion (leave-one-out) de la :numref:`sec_baselines` avec $\beta = 1/2$, et entraînez jusqu'à stabilisation de la politique. Sous la perte $k_3$, ce compromis doit conserver environ la moitié de la probabilité sur `8*8`, qui est le maximiseur de l'objectif avec la divergence KL prise dans l'autre sens (exercice :exref:`ex_rl-sequences-kl-loss`) ; lorsque la pénalité est intégrée directement à la récompense, cette probabilité doit rester inférieure à deux pour cent, soit l'optimum incliné. Expliquez pourquoi le poids par exclusion est indispensable pour retrouver ces deux valeurs, et ce que changerait une normalisation par l'écart-type du groupe.

<!--en:829dcf23-->
[Discussions](https://d2l.discourse.group/t/36873)
