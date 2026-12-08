<!--en:ff4a4c24-->
# Apprentissage profond par renforcement

<!--en:b4a2a305-->
Le dernier agent du :numref:`chap_reinforcement_learning` parvenait à redresser un pendule au bout de quelques centaines de milliers de pas. Un simulateur rend ce coût négligeable. Un bras robotisé s'userait bien avant, et un modèle de langage entraîné sur ses propres réponses ne peut pas jeter chaque lot de réponses après une seule mise à jour. Cet agent attendait la fin de chaque épisode, n'utilisait chaque lot qu'une fois et ne bornait jamais l'amplitude du déplacement imposé à sa politique par une mise à jour. Quelle quantité d'information peut-on extraire d'un échantillon, et qu'est-ce qui se dérègle lorsqu'on exige de lui davantage ?

<!--en:d7be8a07-->
Quatre idées apportent une réponse, chacune accompagnée de sa propre source d'erreur. Un agent peut se fier à une estimation apprise du reste de l'épisode au lieu d'en attendre la fin :cite:`Samuel.1959,Sutton.1988` ; cette estimation est biaisée tant qu'elle est jeune. Il peut réutiliser les données d'une politique antérieure, repondérées ou rejouées :cite:`Lin.1992` ; les données deviennent obsolètes et les cibles se déplacent. Il peut borner chaque mise à jour par l'ampleur du changement de comportement de la politique :cite:`Kakade.Langford.2002,Schulman.Wolski.Dhariwal.ea.2017` ; la borne encadre chaque pas individuel, mais non l'endroit où mène leur enchaînement. Il peut enfin apprendre un modèle de l'environnement et planifier à l'intérieur de celui-ci :cite:`Sutton.1990`, héritant alors des erreurs du modèle et payant un coût de calcul à chaque pas. Réunis, une cible apprise, un réseau partagé entre tous les états et les données d'une autre politique peuvent faire diverger les valeurs, ce qu'une table ne fait jamais. Contrôleurs robotiques, programmes de jeu et modèles de langage post-entraînés reposent tous sur ces quatre principes.

<!--en:6a9175ed-->
Ce chapitre développe ces idées en trois mouvements. Nous commençons par l'optimisation de politique sous la politique courante et régularisée : la :numref:`sec_actorcritic` remplace l'attente d'épisodes complets par un critique amorcé par bootstrapping et des avantages multi-étapes, la :numref:`sec_ppo` réutilise chaque collecte sur plusieurs mises à jour encadrées par écrêtage du rapport de probabilités, et la :numref:`sec_regularized` ancre la politique à une distribution de référence lorsque la récompense elle-même est apprise à partir de comparaisons. Nous passons ensuite au rejeu hors politique et à la planification : la :numref:`sec_dqn` stabilise le Q-learning neuronal sur des transitions rejouées grâce à une copie cible figée et à Double DQN, la :numref:`sec_sac` associe des critiques jumeaux à un acteur continu à entropie maximale pour redresser le pendule en quelques milliers de pas, et la :numref:`sec_model_based` apprend la physique du système en quelques centaines de pas avant de planifier au sein du modèle. Nous étudions enfin les régimes dépourvus d'exploration en ligne ou d'incertitude de transition : la :numref:`sec_offline` apprend avec prudence à partir d'un journal fixe, et la :numref:`sec_rl_sequences` spécialise les outils du chapitre au post-entraînement des modèles de langage à l'échelle du jeton.

<!--en:0a3d8bbd-->
CartPole sert de fil conducteur aux méthodes à actions discrètes sur un axe commun de pas d'environnement, Pendulum porte l'acteur-critique souple et le modèle appris, tandis que la tâche du vérificateur et deux petits mondes-grilles fournissent des vérifications exactes sous forme fermée. Tous les exemples tournent en PyTorch et en JAX en quelques minutes sur CPU. La :numref:`fig_rl_roadmap` et le :numref:`tab_rl_map` situent chaque méthode des deux chapitres, et la :numref:`sec_deep_rl-further-reading` passe en revue les prolongements dépassant notre cadre, tandis que la partie consacrée aux modèles de langage traite à grande échelle le post-entraînement fondé sur les préférences.

<!--en:fcb2e89d-->
Apprentissage profond par renforcement : efficacité d'échantillonnage et approximation de fonctions<br>**critiques à bootstrapping · régions de confiance · pénalités KL · tampons de rejeu · modèles du monde · journaux hors ligne · post-entraînement des LLM**

<!--en:2a2457a4-->
::: {.slide title="Pourquoi les gradients de politique naïfs gaspillent les interactions"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:5b0222ea-->
- **Attente d'épisodes complets :** les retours de Monte-Carlo $\hat{G}_t$ bloquent l'apprentissage jusqu'à ce qu'un épisode se termine ou atteigne sa limite de temps.

<!--en:d2c602f2-->
- **Expérience à usage unique :** chaque lot de $1{,}600$ transitions alimente un seul pas de gradient avant d'être immédiatement jeté.

<!--en:4b61e0fb-->
- **Pas paramétriques non encadrés :** rien ne borne l'ampleur du décalage des probabilités d'action provoqué par un pas bruité, au risque d'un effondrement irréversible de la politique.

<!--en:08485b7a-->
::: {.slide title="Quatre mécanismes pour extraire davantage de chaque échantillon"}

<!--en:1388122f-->
[Idées directrices]{.kicker}

<!--en:6c7c55fc-->
- **1. Amorcer un critique par bootstrapping (§{sec_actorcritic}, §{sec_dqn}–§{num:sec_sac}) :** remplace la queue d'épisode $\hat{G}_{t+1}$ au prix du biais $e(s')$ d'un jeune critique.

<!--en:4b7976f8-->
- **2. Réutiliser d'anciennes transitions (§{sec_ppo}, §{sec_dqn}–§{num:sec_offline}) :** remplace de nouvelles collectes au prix d'un décalage de distribution et de cibles mouvantes.

<!--en:309b5e65-->
- **3. Borner les déplacements de la politique (§{sec_ppo}–§{num:sec_regularized}, §{sec_rl_sequences}) :** encadre les pas par écrêtage du rapport ou par attache KL à $\pi_{\textrm{ref}}$.

<!--en:c929d493-->
- **4. Planifier dans un modèle du monde (§{sec_model_based}) :** remplace des essais réels par l'imagination à l'exécution, au prix d'une accumulation d'erreurs sur l'horizon.

<!--en:1c8c8cec-->
::: {.slide title="La triade mortelle : quand les réseaux de valeur divergent"}

<!--en:c6154d07-->
[Risque fondamental]{.kicker}

<!--en:d6fc516a-->
- **1. Bootstrapping :** les cibles $y = r + \gamma \hat{V}_w(s')$ se déplacent avec les propres prédictions du réseau.

<!--en:bcc0f0d4-->
- **2. Approximation de fonctions :** les paramètres partagés $w$ couplent globalement tous les états.

<!--en:8d228ef2-->
- **3. Données hors politique :** les transitions proviennent d'un tampon de rejeu ou d'un journal fixe plutôt que de la politique courante, propulsant $\|\mathbf{w}\|_\infty \to \infty$ même sur le MDP linéaire de Baird (§{sec_dqn}).

<!--en:d8bf700d-->
::: {.slide title="Feuille de route taxonomique de l'apprentissage profond par renforcement"}

<!--en:abaa9b03-->
[Cartographie algorithmique]{.kicker}

<!--en:d85c6b8e-->
- **Deux axes structurants :** chaque méthode des chapitres §{num:chap_reinforcement_learning} et §{num:chap_deep_rl} se repère selon *ce qu'elle apprend* (politique, valeur d'action ou modèle de dynamique) et *quelles données alimentent la mise à jour* (sous la politique courante, rejeu hors politique ou journaux fixes hors ligne).

<!--en:29887adb-->
- **Progression de gauche à droite :** passage des collectes strictement sous la politique courante (§{sec_actorcritic}) à la réutilisation bornée d'un lot sur plusieurs époques (§{sec_ppo}), aux tampons de rejeu hors politique (§{sec_dqn}–§{num:sec_model_based}), puis aux jeux de données purement hors ligne (§{sec_offline}–§{num:sec_rl_sequences}).

<!--en:ec7026bf-->
::: {.slide title="Bancs d'essai fil rouge et gains en efficacité d'échantillonnage"}

<!--en:f83b166d-->
[Suite expérimentale]{.kicker}

<!--en:09d2058f-->
- **Pendulum-v1 continu (objectif $\ge -200$) :** le coût en échantillons chute de $\sim 300\text{k}$ pas (REINFORCE) à $2.4\text{k}$–$11\text{k}$ (SAC, §{sec_sac}) puis à $200$–$800$ pas (MPC sur modèle du monde, §{sec_model_based}).

<!--en:4f979d80-->
- **CartPole-v1 discret (plafond de $500$) :** PPO multi-époques (§{sec_ppo}) divise par deux le coût en échantillons des mises à jour à une époque ($\gtrsim 50\text{k} \to \sim 25\text{k}$ pas), tandis que DQN (§{sec_dqn}) résout la tâche en $\sim 40\text{k}$ pas.

<!--en:03895502-->
- **Audits exacts tabulaires et à vérificateur :** diagnostiquent le détournement de la récompense (§{sec_regularized}, §{sec_rl_sequences}) et la surestimation hors ligne (§{sec_offline}) par rapport aux optimums sous forme fermée.

<!--en:258bf3c6-->
::: {.slide title="Feuille de route du chapitre §{num:chap_deep_rl} : huit questions clés"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:bf63b610-->
| Section | Question centrale | Mécanisme mathématique clé |

<!--en:c46cf16b-->
| **§{sec_actorcritic} Acteur-critique et GAE** | Une politique doit-elle attendre la fin de l'épisode ? | Erreur TD $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ et balayage arrière $\sum_l (\gamma\lambda)^l \delta_{t+l}$ |

<!--en:258a6ca9-->
| **§{sec_ppo} Régions de confiance et PPO** | Combien de mises à jour un lot peut-il piloter sans risque ? | Rapport d'importance $\rho_t(\theta)$ et objectif écrêté $\min(\rho_t \hat{A}_t, \textrm{clip}(\rho_t)\hat{A}_t)$ |

<!--en:d89282f4-->
| **§{sec_regularized} RL régularisé par KL** | Jusqu'où s'écarter des données de préférences ? | Inclinaison $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ et opérateur adouci $V_\beta = \beta \log \sum_a \pi_{\textrm{ref}} e^{Q_\beta/\beta}$ |

<!--en:6d4eaf3b-->
| **§{sec_dqn} Réseaux Q profonds** | Un réseau peut-il apprendre des valeurs de toute transition ? | Rejeu d'expériences uniforme, réseau cible figé $Q_{w^-}$ et découplage Double DQN |

<!--en:7ea30964-->
| **§{sec_sac} Acteur-critique souple** | Comment apprendre une commande continue en $3{,}000$ pas ? | Cible à entropie maximale $-\beta \log \pi$, jacobien de la gaussienne comprimée, critiques jumeaux $\min_j Q_j$ |

<!--en:47c64869-->
| **§{sec_model_based} Modèles du monde et MPC** | Un modèle physique appris peut-il planifier un redressement ? | Régression d'incréments $\hat{f}_\phi(s,a)$, tir aléatoire à démarrage à chaud, distillation de politique |

<!--en:d5eb5c1c-->
| **§{sec_offline} RL hors ligne** | Que peut-on apprendre sans aucun nouvel essai ? | Raccordement dans le MDP empirique et pénalité pessimiste $-\kappa/\sqrt{n(s,a)}$ (CQL / TD3+BC) |

<!--en:71cf2b77-->
| **§{sec_rl_sequences} RL pour les séquences** | Que subsiste-t-il lorsque les actions sont des jetons ? | Attribution de crédit par jeton, récompenses vérifiables, GRPO avec perte KL $k_3$ et DPO |
