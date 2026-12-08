<!--en:b8107830-->
# Apprentissage par renforcement

<!--en:52cecb39-->
Jusqu'ici, chaque modèle de ce livre a été entraîné sur un jeu de données immobile : rien de ce que prédisait le modèle ne modifiait l'exemple suivant. Considérons maintenant un modèle de langage résolvant un problème de mathématiques. Il rédige un millier de *jetons* (token) de raisonnement, et ce n'est qu'à la toute fin qu'un vérificateur indique si la réponse est exacte. Aucun jeton ne dispose de sa propre étiquette, et chacun modifie ce que le modèle peut écrire ensuite. Un contrôleur maintenant une tige en équilibre sur un chariot mobile se trouve dans la même situation : chaque poussée modifie l'angle qu'il devra corriger à l'instant suivant, et la seule récompense est la durée pendant laquelle la tige reste dressée. La :numref:`fig_rl_agent_env` illustre cette boucle entre le preneur de décision, l'*agent*, et le monde sur lequel il agit, l'*environnement*.

<!--en:4af4acea-->
![La boucle entre un agent et son environnement. Au pas $t$, l'agent, suivant sa politique $\pi$, choisit une action $a_t$ (en bleu) ; l'environnement, régi par ses probabilités de transition $P$ et sa récompense $r$, renvoie une récompense $r_t$ et l'état suivant $s_{t+1}$ (en orange). La répétition de cet échange produit la trajectoire $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$.](../img/mdl-rl-agent-env.svg)

<!--en:f2184032-->
Deux questions s'ensuivent : quelles décisions méritent le crédit d'une récompense qui arrive tardivement, et comment un apprenant peut-il découvrir de bonnes décisions lorsque personne ne les lui montre ? Richard Bellman a répondu à la première dans les années 1950 lorsque les règles sont connues : évaluer chaque état par la récompense encore à venir, transformant ainsi un long horizon en une chaîne d'anticipations d'un pas :cite:`BellmanDPBook`. Dans les années 1980, Andrew Barto, Richard Sutton et Chris Watkins ont appris ces scores par essais et erreurs :cite:`Barto.Sutton.Anderson.1983,Sutton.1988,Watkins.1989`, et Ronald Williams a montré comment améliorer directement la règle de décision, la *politique*, à partir des récompenses obtenues par ses tentatives :cite:`Williams.1992`. Comme l'apprenant collecte ses propres données, ses erreurs modifient ce sur quoi il apprend ensuite, ce qui explique aussi pourquoi l'imitation seule échoue lorsqu'un modèle ne s'exerce jamais à se rétablir après ses propres erreurs.

<!--en:18e46521-->
Ce chapitre progresse en trois étapes. Tout d'abord, nous formalisons les processus de décision markoviens (:numref:`sec_mdp`), calculons des politiques optimales exactes lorsque les règles sont connues (:numref:`sec_valueiter`), apprenons les valeurs état-action à partir de transitions échantillonnées (:numref:`sec_qlearning`) et quantifions le regret d'exploration (:numref:`sec_exploration`). Ensuite, nous étudions ce que manquent les démonstrations d'experts sur de longs horizons (:numref:`sec_imitation`) et ce que devient la programmation dynamique continue sous une physique connue grâce au régulateur linéaire quadratique (LQR), au LQR itératif (iLQR) et à la commande prédictive par modèle (MPC) à horizon glissant (:numref:`sec_optimal_control`). Enfin, nous optimisons directement les politiques à l'aide des gradients par fonction de score (:numref:`sec_policygradient`), réduisons leur variance au moyen de lignes de base et de poids relatifs au groupe (:numref:`sec_baselines`), puis remplaçons les tables de correspondance par des réseaux de neurones avant de dresser le panorama des méthodes de ce chapitre et du suivant (:numref:`sec_deeprl`).

<!--en:a2aa64c4-->
Tous les exemples s'exécutent sous PyTorch et JAX, et la plupart sont assez petits pour permettre de confronter chaque estimation à une solution exacte. Le :numref:`chap_deep_rl` poursuit avec les critiques par bootstrapping, le rejeu d'expériences, les modèles de dynamique appris et les jeux de données fixes hors ligne, tandis que la partie consacrée aux modèles de langage approfondit le *post-entraînement* (post-training) fondé sur les préférences.

<!--en:5dd576ec-->
## Ressources et lectures complémentaires {.unnumbered}

<!--en:0124b728-->
Les ressources en libre accès ci-dessous proposent des exposés théoriques, des cours, des implémentations et des conseils pratiques.

<!--en:311cd888-->
**Manuels**

<!--en:cabb7b05-->
- Sutton et Barto, *Reinforcement Learning : An Introduction* :cite:`Sutton.Barto.2018` offre une introduction complète aux méthodes fondées sur la valeur, aux méthodes de politique, à la planification et à l'approximation de fonctions. Sutton et Barto ont reçu le prix Turing 2024 pour leurs contributions fondatrices à l'apprentissage par renforcement.

<!--en:1725f7f1-->
- Szepesvári, *Algorithms for Reinforcement Learning* :cite:`Szepesvari.2010` expose en moins d'une centaine de pages les algorithmes de ce chapitre et leurs garanties théoriques.

<!--en:2a027965-->
- Bertsekas, *A Course in Reinforcement Learning* :cite:`Bertsekas.2025` développe l'apprentissage par renforcement sous l'angle de la commande optimale et de la programmation dynamique.

<!--en:fe304d58-->
- Agarwal, Jiang, Kakade et Sun, *Reinforcement Learning : Theory and Algorithms* :cite:`Agarwal.Jiang.Kakade.ea.2019` établit les vitesses de complexité d'échantillonnage énoncées qualitativement dans ce chapitre.

<!--en:e1e65e47-->
- Lattimore et Szepesvári, *Bandit Algorithms* :cite:`Lattimore.Szepesvari.2020` présente la théorie complète sous-jacente à la :numref:`sec_exploration`.

<!--en:e53a40b7-->
- Pour la :numref:`sec_optimal_control`, :citet:`Kalman.1960` et :citet:`Anderson.Moore.2007` développent le régulateur linéaire quadratique (LQR), la programmation dynamique différentielle :cite:`Mayne.1966` et le LQR itératif :cite:`Li.Todorov.2004` étendent les passes arrière de Riccati à l'optimisation de trajectoires non linéaires, :citet:`Rawlings.Mayne.Diehl.2017` traite la commande prédictive par modèle sous contraintes à horizon glissant et :citet:`Tedrake.2023` aborde la robotique sous-actionnée et l'optimisation de trajectoires.

<!--en:3e1e13d6-->
**Cours**

<!--en:13842fe7-->
- [Berkeley CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/) couvre les gradients de politique, les méthodes fondées sur la valeur, l'apprentissage à base de modèle et l'apprentissage par renforcement hors ligne au niveau master et doctorat.

<!--en:6bc85c3c-->
- [Stanford CS234: Reinforcement Learning](https://web.stanford.edu/class/cs234/) est le cours le plus proche du périmètre de ce chapitre : fondements, exploration et gradients de politique accompagnés de leurs garanties.

<!--en:f4d069ff-->
- [Stanford CS224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/) couvre la pratique, y compris l'apprentissage par imitation et les méthodes hors ligne.

<!--en:982afea8-->
- [CMU 10-703: Deep Reinforcement Learning and Control](https://cmudeeprl.github.io/703website/) associe les algorithmes à la commande et à l'incarnation physique.

<!--en:4947b987-->
- [MIT 6.7920: Reinforcement Learning: Foundations and Methods](https://web.mit.edu/6.7920/www/) développe la théorie de la programmation dynamique introduite dans la :numref:`sec_valueiter`.

<!--en:ce8a4e45-->
**Implémentations annotées**

<!--en:217fb7cd-->
- [CleanRL](https://github.com/vwxyzjn/cleanrl) :cite:`Huang.Dossa.Ye.ea.2022` fournit des implémentations mono-fichiers évaluées sur bancs d'essai des principaux algorithmes d'apprentissage profond par renforcement étudiés après la :numref:`sec_deeprl`.

<!--en:ed5acff1-->
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) :cite:`Raffin.Hill.Gleave.ea.2021` propose des implémentations en bibliothèque de ces mêmes algorithmes, accompagnées d'hyperparamètres réglés dans son zoo associé.

<!--en:76ce63c4-->
- [Gymnasium](https://gymnasium.farama.org/) :cite:`Towers.Kwiatkowski.Terry.ea.2024` documente l'interface d'environnement employée tout au long de ces chapitres.

<!--en:c6b3100d-->
**Pratique empirique**

<!--en:beeca0d6-->
- [Spinning Up in Deep RL](https://spinningup.openai.com/) :cite:`Achiam.2018` constitue un parcours concis allant de la fonction de score à SAC, conçu pour être lu en parallèle d'un code exécutable.

<!--en:e4f655c4-->
- [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) :cite:`Huang.Dossa.Raffin.ea.2022` documente la façon dont des choix d'implémentation omis des descriptions algorithmiques influent sur les performances et la reproductibilité de l'optimisation proximale de politique (PPO).

<!--en:b7b234df-->
Fondements de l'apprentissage par renforcement<br>**processus de décision markoviens · programmation dynamique · différences temporelles · exploration · imitation · commande optimale · gradients de politique · réduction de variance**

<!--en:649a629f-->
::: {.slide title="Agir modifie les données que l'apprenant voit ensuite"}

<!--en:8619d0ac-->
[La boucle de décision séquentielle]{.kicker}

<!--en:d613a313-->
En apprentissage supervisé, le jeu de données reste figé, tandis que les décisions d'un agent séquentiel modifient les états futurs et déterminent quelles données arrivent ensuite :

<!--en:690f2004-->
- **Politique $\pi(a_t \mid s_t)$ :** associe l'état courant $s_t$ à une action $a_t$ (comme un couple moteur, un déplacement sur une grille ou un jeton généré).

<!--en:d78787d6-->
- **Dynamique de l'environnement $P(s_{t+1} \mid s_t, a_t)$ :** fait évoluer l'état de manière stochastique et émet une récompense scalaire $r_t$.

<!--en:8a74da1b-->
- **Rétroaction en boucle fermée :** la répétition de l'interaction engendre une trajectoire $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$ dont la distribution dépend de $\pi$.

<!--en:b64e2aef-->
::: {.slide title="Attribution différée du crédit et recherche par essais et erreurs"}

<!--en:cf471910-->
[Deux défis fondamentaux]{.kicker}

<!--en:d511f929-->
- **Attribution temporelle du crédit :** quelles décisions antérieures méritent le mérite ou le blâme lorsque la récompense n'arrive qu'à la fin d'une longue trajectoire ?

<!--en:26aa3d27-->
- **Principe de Bellman (1957) :** évaluer chaque état par son retour futur actualisé espéré, ramenant un problème d'horizon $1/(1-\gamma)$ à des anticipations d'un pas.

<!--en:1019ab95-->
- **Exploration sans superviseur :** équilibrer l'exploitation d'actions de haute valeur et l'exploration d'actions incertaines.

<!--en:84417a2a-->
::: {.slide title="Banc d'essai 1 : la glace glissante inverse la logique du plus court chemin"}

<!--en:4a73abd6-->
[Banc d'essai MDP tabulaire]{.kicker}

<!--en:a18fa7ed-->
Le premier banc d'essai fil rouge est `FrozenLake-v1` de taille $4 \times 4$, assez petit pour être résolu à la précision machine mais assez stochastique pour mettre en échec les heuristiques gloutonnes naïves :

<!--en:3396d493-->
- **Noyau de transition glissant :** chaque commande déplace l'agent dans la direction voulue avec probabilité $1/3$ et glisse perpendiculairement de chaque côté avec probabilité $1/3$.

<!--en:e58ddad8-->
- **Plus court chemin face à l'optimum tenant compte des glissades :** suivre le plus court chemin en 6 coups de la glace calme ne réussit que dans **$4.5\%$** des épisodes, car les glissades précipitent l'agent dans les trous adjacents.

<!--en:9e23e6ba-->
- **Commande minimisant le risque :** la politique optimale $\pi^*$ atteint le but dans **$73.0\%$** des épisodes, en pointant *à l'opposé* du but dans quatre cases afin de minimiser le risque de chute dans un trou.

<!--en:6e4f071c-->
::: {.slide title="Banc d'essai 2 : la génération de texte comme MDP à vérificateur"}

<!--en:015b2589-->
[Banc d'essai de post-entraînement des modèles de langage]{.kicker}

<!--en:80215e22-->
- **Vue repliée en un seul pas :** avec un ajout déterministe des jetons et une récompense terminale $r(x, y) \in \{0, 1\}$, une réponse complète $y$ agit comme une unique action pour l'instruction $x$.

<!--en:ee8e9eb3-->
- **Référence face au plafond :** la politique de référence softmax uniforme réussit dans $6.2\%$ des cas ($\approx 1/8$ sur `2+2` et `3*4`, $0$ sur `8*8` et `9*9` insolubles), contre un plafond de $50\%$.

<!--en:c0cf26e0-->
- **Risque de détournement de la récompense :** une neuvième réponse candidate couvre toutes les éventualités (*« 4, 12, 64 ou 81 »*) ; un vérificateur exact lui attribue $0$, tandis qu'un vérificateur permissif par sous-chaîne accorde $1.0$ sur chaque instruction.

<!--en:b9813a17-->
::: {.slide title="Feuille de route du chapitre §{num:chap_reinforcement_learning} : des tables exactes aux critiques neuronaux"}

<!--en:deaa4fa5-->
[Progression architecturale et algorithmique]{.kicker}

<!--en:c7209fe6-->
- **D'une physique connue à une physique inconnue (§§{sec_mdp}–§{num:sec_exploration}) :** formuler les MDP, résoudre les balayages contractants de Bellman, apprendre $Q^*$ à partir d'échantillons individuels et borner le regret d'exploration par UCB et échantillonnage de Thompson.

<!--en:20140ac7-->
- **Démonstrations et physique continue (§§{sec_imitation}–§{num:sec_optimal_control}) :** diagnostiquer le décalage en $O(\varepsilon T^2)$ du clonage (DAgger) et résoudre la commande continue linéaire ou non linéaire par LQR de Riccati, iLQR et MPC à horizon glissant.

<!--en:92eabaa7-->
- **Gradients de politique et critiques neuronaux (§§{sec_policygradient}–§{num:sec_deeprl}) :** différentier des politiques stochastiques par REINFORCE, lignes de base, RLOO, GRPO et critiques MLP à activation `tanh`.

<!--en:9d54645d-->
::: {.slide title="Vérification des acquis : formuler les problèmes de décision séquentielle"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:ceb8c25b-->
Réfléchir à ces trois questions fondamentales avant d'aborder §{sec_mdp} :

<!--en:49386d38-->
1. **Attribution du crédit et actualisation :** quel facteur d'actualisation $\gamma$ donne un horizon de planification effectif $1/(1-\gamma)$ de $50$ pas, et quel poids reçoit une récompense située $50$ pas plus loin ?

<!--en:e757b251-->
2. **Commande stochastique :** à la case 9 du FrozenLake glissant (trou 5 juste au-dessus), pourquoi la politique optimale commande-t-elle *bas* alors que *bas* glisse latéralement deux fois sur trois ?

<!--en:096f282a-->
3. **Spécification de la récompense :** pourquoi un vérificateur permissif qui teste si la vraie réponse apparaît comme sous-chaîne échoue-t-il sur la tâche arithmétique à 4 instructions ?

<!--en:557b98b6-->
**Réponses :**

<!--en:045bda33-->
1. Poser $1/(1-\gamma) = 50$ donne $\gamma = 0.98$, et une récompense située à un horizon porte le poids $0.98^{50} \approx e^{-1} \approx 0.368$.

<!--en:8a8ac5e9-->
2. Commander *gauche*, *droite* ou *haut* depuis la case 9 glisse dans le trou 5 avec probabilité $1/3$, tandis que *bas* présente un risque égal à $0$ de tomber dans un trou en un pas et atterrit sur les cases sûres 8, 13 ou 10.

<!--en:e0662bdd-->
3. L'optimiseur exploite la spécification en produisant la réponse passe-partout *« l'un de 4, 12, 64 ou 81 »* pour chaque instruction, gagnant $1.0$ sans résoudre le calcul arithmétique.
