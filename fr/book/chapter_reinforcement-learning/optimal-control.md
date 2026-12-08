<!--en:e68f4615-->
# Commande optimale, LQR et commande prédictive par modèle

<!--en:25f0563b-->
La programmation dynamique (:numref:`sec_valueiter`) a résolu le lac glissant en balayant une table de seize valeurs d'état jusqu'à ce que l'équation d'optimalité de Bellman soit vérifiée sur chaque case, et toutes les méthodes étudiées depuis, du Q-learning au clonage de comportement, ont conservé une ligne de table par état. Que se passe-t-il lorsque l'état est un vecteur continu $\mathbf{x}_t \in \mathbb{R}^d$ regroupant positions, angles et vitesses, comme pour le véhicule de la :numref:`sec_mdp`, et que l'action est une commande continue $\mathbf{u}_t \in \mathbb{R}^m$ agissant à travers une dynamique connue $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ ? Les grilles ne passent pas à l'échelle : découper chacune des $d$ coordonnées en $100$ intervalles engendre $100^d$ cellules, ce que Bellman a appelé la *malédiction de la dimension* (curse of dimensionality) :cite:`BellmanDPBook`.

<!--en:2d9364b2-->
La théorie de la commande a résolu ce problème dans des espaces d'états et d'actions continus bien avant l'apprentissage profond par renforcement, à partir d'une observation algébrique due à :citet:`Kalman.1960`. Lorsque la dynamique de transition est linéaire par rapport à l'état et à la commande, et que le coût par pas est une forme quadratique des deux, la programmation dynamique rétrograde de Bellman préserve la forme quadratique de la fonction de valeur à chaque pas. Au lieu d'une table de $100^d$ éléments, la fonction de valeur exacte $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ est paramétrée par une matrice symétrique $\mathbf{P}_t$ de taille $d \times d$ ne comportant que $d(d+1)/2$ coefficients indépendants. La mise à jour de valeur de Bellman se réduit alors à la *récurrence de Riccati*, et la politique optimale est une loi linéaire par retour d'état $\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t$ : c'est le *régulateur linéaire quadratique* (LQR) :cite:`Kalman.1960,Anderson.Moore.2007`.

<!--en:347d1d6a-->
La plupart des systèmes physiques sont toutefois non linéaires, et leurs actionneurs saturent. Deux idées étendent le LQR à la commande continue non linéaire et forment l'ossature de l'optimisation de trajectoires et de la robotique modernes :cite:`Tedrake.2023,Bertsekas.2025`. Premièrement, le *LQR itératif* (iLQR) :cite:`Li.Todorov.2004` linéarise itérativement la dynamique non linéaire et quadratise le coût autour d'une trajectoire candidate, résolvant un problème LQR instationnaire lors de la passe arrière afin d'améliorer la trajectoire lors de la passe avant. Deuxièmement, la *commande prédictive par modèle* (MPC) :cite:`Rawlings.Mayne.Diehl.2017` transforme l'optimisation de trajectoires à horizon fini en une politique en boucle fermée : à chaque pas de temps $t$, elle résout à nouveau le problème de commande sur un horizon d'anticipation glissant à partir de l'état courant mesuré $\mathbf{x}_t$, n'applique que la première commande $\mathbf{u}_{t|t}^*$ et replanifie au pas $t+1$. Cette section développe le LQR, l'iLQR et la MPC à horizon glissant, en montrant où un retour linéaire local suffit, où un pompage d'énergie non linéaire devient indispensable et comment la MPC prépare la planification à l'aide de dynamiques neuronales apprises dans la :numref:`sec_model_based`.

<!--en:ad8ea4d7-->
## Régulation linéaire quadratique

<!--en:f01a288f-->
### Dynamique dans l'espace d'états et coûts quadratiques

<!--en:fc623c45-->
Dans les notations de l'automatique, un état continu s'écrit $\mathbf{x}_t \in \mathbb{R}^d$ et une action (ou entrée de commande) s'écrit $\mathbf{u}_t \in \mathbb{R}^m$. Tandis que l'apprentissage par renforcement maximise une récompense $r(\mathbf{x}_t, \mathbf{u}_t)$, la commande optimale minimise un coût instantané $c(\mathbf{x}_t, \mathbf{u}_t) = -r(\mathbf{x}_t, \mathbf{u}_t)$. Un système linéaire en temps discret évolue selon

<!--en:7c80c399-->
où $\mathbf{A} \in \mathbb{R}^{d \times d}$ est la matrice de transition d'état et $\mathbf{B} \in \mathbb{R}^{d \times m}$ la matrice d'entrée de commande (l'équivalent en temps discret des équations différentielles ordinaires linéaires de la :numref:`sec_mdl-odes-solvers`). L'état cible est l'origine $\mathbf{x} = \mathbf{0}$. Sur un horizon fini de $H$ pas, nous minimisons le coût quadratique total

<!--en:8e23e83b-->
où $\mathbf{Q} \succeq \mathbf{0}$ et $\mathbf{Q}_H \succeq \mathbf{0}$ sont des matrices de coût d'état $d \times d$, matrices symétriques semi-définies positives, et $\mathbf{R} \succ \mathbf{0}$ est une matrice de coût de commande $m \times m$, matrice symétrique définie positive. Exiger $\mathbf{R} \succ \mathbf{0}$ garantit que tout effort de commande important subit une pénalité strictement positive, si bien que la minimisation en un pas par rapport à $\mathbf{u}_t$ admet une unique solution finie.

<!--en:6f1c41ad-->
### Programmation dynamique continue exacte et récurrence de Riccati

<!--en:be89e91c-->
Notons $V_t(\mathbf{x})$ le coût restant optimal à partir de l'état $\mathbf{x}$ au pas $t \in \{0, \ldots, H\}$. Au pas terminal $t = H$, il ne reste plus aucune commande à appliquer et $V_H(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_H \mathbf{x}$ avec $\mathbf{P}_H = \mathbf{Q}_H$. En remontant de $t+1$ à $t$, la forme à horizon fini de l'équation d'optimalité de Bellman (:numref:`sec_valueiter`) s'écrit

<!--en:1458829c-->
Supposons par récurrence rétrograde que $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top \mathbf{P}_{t+1} \mathbf{x}'$ pour une matrice symétrique semi-définie positive $\mathbf{P}_{t+1} \succeq \mathbf{0}$. En substituant $\mathbf{x}' = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$, l'expression entre crochets, qui représente la fonction de valeur état-action $Q_t(\mathbf{x}, \mathbf{u})$, se développe en une forme quadratique strictement convexe en $\mathbf{u}$ :

<!--en:b406a119-->
En annulant le gradient par rapport à $\mathbf{u}$,

<!--en:36c6c7ef-->
on obtient l'unique commande optimale sous forme de solution analytique :

<!--en:92801560-->
En reportant $\mathbf{u} = -\mathbf{K}_t \mathbf{x}$ dans $Q_t(\mathbf{x}, \mathbf{u})$, on vérifie que $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ demeure purement quadratique, où $\mathbf{P}_t$ vérifie la *récurrence de Riccati en temps discret* rétrograde :

<!--en:bad37c53-->
Cette récurrence s'exécute une seule fois à rebours, à partir de $\mathbf{P}_H = \mathbf{Q}_H$, sans nécessiter la connaissance d'aucun état. Faire fonctionner le système devient ensuite très peu coûteux : à chaque pas, le régulateur mesure $\mathbf{x}_t$ et le multiplie par un gain précalculé, comme l'illustre la :numref:`fig_rl_lqr_loop`.

<!--en:5e9dfeb3-->
![Le LQR en boucle fermée. Le régulateur multiplie l'état mesuré $\mathbf{x}_t$ par le gain $-\mathbf{K}_t$, le système commandé répond par l'état suivant, et cet état est mesuré à son tour. Tous les gains sont calculés par la récurrence de Riccati rétrograde avant le démarrage de la boucle.](../img/mdl-rl-lqr-loop.svg)

<!--en:f92e6997-->
Trois propriétés de l':eqref:`eq_lqr_gain` et de l':eqref:`eq_riccati_recursion` méritent d'être soulignées :

<!--en:b3867507-->
1. **Absence de malédiction de la dimension :** chaque mise à jour de Bellman remplace une minimisation sur un espace d'actions continu infini $\mathbb{R}^m$ et sur tous les états $\mathbb{R}^d$ par des opérations matricielles en $O(d^3 + m^3)$ sur $\mathbf{P}_{t+1}$.

<!--en:984fbcb8-->
2. **Gain linéaire par retour d'état :** la politique optimale $\pi_t^*(\mathbf{x}) = -\mathbf{K}_t \mathbf{x}$ est linéaire en l'état, et la matrice de gain $\mathbf{K}_t \in \mathbb{R}^{m \times d}$ ne dépend que de $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R})$, jamais de l'état initial $\mathbf{x}_0$.

<!--en:f5827be8-->
3. **Équivalence à la certitude :** même lorsqu'un bruit indépendant centré $\mathbf{w}_t$ de covariance $\boldsymbol{\Sigma}$ perturbe la transition ($\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$), le terme croisé $\mathbb{E}[\mathbf{w}_t^\top \mathbf{P}_{t+1}(\mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t)]$ s'annule, ajoutant uniquement la constante $\textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ à la fonction de valeur tout en laissant la matrice optimale de retour d'état $\mathbf{K}_t$ strictement inchangée (exercice :exref:`ex_optimal-control-certainty-equivalence`).

<!--en:02354bfa-->
Lorsque l'horizon $H \to \infty$ (sous les hypothèses usuelles de commandabilité et d'observabilité), $\mathbf{P}_t$ converge vers une solution stationnaire $\mathbf{P}_\infty$ de l'*équation algébrique de Riccati en temps discret* (DARE), et le régulateur stationnaire $\mathbf{u}_t = -\mathbf{K}_\infty \mathbf{x}_t$ stabilise la dynamique en boucle fermée $\mathbf{x}_{t+1} = (\mathbf{A} - \mathbf{B}\mathbf{K}_\infty)\mathbf{x}_t$ de telle sorte que chaque valeur propre de $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ se situe strictement à l'intérieur du disque unité, $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) < 1$.

<!--en:b52bbe6e-->
### Le double intégrateur

<!--en:48209fb7-->
Nous testons `riccati_lqr` sur le véhicule de l'exemple d'augmentation d'état de la :numref:`sec_mdp` : une masse unitaire se déplaçant sur une droite avec pour état $\mathbf{x}_t = (p_t, v_t)^\top$ (position et vitesse), pour commande $u_t$ (accélération) et un pas de temps $\Delta t = 0.1$. D'après les lois de Newton, $p_{t+1} = p_t + v_t \Delta t + \frac{1}{2} u_t \Delta t^2$ et $v_{t+1} = v_t + u_t \Delta t$. Nous pénalisons les écarts de position et de vitesse au moyen de $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ et faisons varier le poids de l'effort de commande $r_u \in \{0.01, 0.10, 1.00\}$ dans $\mathbf{R} = [r_u]$ :

<!--en:593574f7-->
Nous pouvons également tracer les trajectoires de position en boucle fermée $p_t$ issues de $\mathbf{x}_0 = (1, 0)^\top$ pour les trois niveaux de pénalisation de l'effort de commande :

<!--en:deb10f65-->
Observons les deux composantes de la loi de rétroaction stationnaire $u_t^* = -k_p p_t - k_v v_t$ : la programmation dynamique a automatiquement établi un régulateur *proportionnel-dérivé* (PD), qui s'oppose à l'erreur de position $p_t$ avec le gain $k_p$ et amortit la vitesse $v_t$ avec le gain $k_v$. Lorsque l'effort de commande coûte peu ($R = 0.01$), le LQR choisit des gains vigoureux $\mathbf{K}_\infty = [7.613, 4.585]$ qui contractent la norme de l'état au taux $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) = 0.761$ par pas ; lorsque l'effort de commande est coûteux ($R = 1.00$), il applique des accélérations douces $\mathbf{K}_\infty = [0.930, 1.395]$ avec un taux de contraction $\rho = 0.930$ et un coût cumulé plus élevé $V_0(\mathbf{x}_0) = \mathbf{x}_0^\top \mathbf{P}_\infty \mathbf{x}_0$ ($P_{00} = 15.00$ contre $6.02$).

<!--en:38ae19ce-->
## Linéarisation d'un système non linéaire autour d'un équilibre

<!--en:d141faa3-->
### Linéarisation analytique de `Pendulum-v1`

<!--en:5ba48bcf-->
Considérons à présent un banc d'essai physique qui nous accompagnera jusqu'à la fin de ce chapitre et dans le :numref:`chap_deep_rl` : le pendule inversé (`Pendulum-v1`). Une tige rigide de masse $m = 1$ et de longueur $l = 1$ pivote autour de l'une de ses extrémités sous l'effet de la gravité $g = 10$, entraînée par un couple moteur borné $u_t \in [-2, 2]$. Son état continu est $\mathbf{x}_t = (\vartheta_t, \dot\vartheta_t)^\top$, où $\vartheta_t$ désigne l'angle mesuré par rapport à la verticale haute ($\vartheta = 0$ dressé vers le haut, $\vartheta = \pi$ pendant verticalement vers le bas) et $\dot\vartheta_t \in [-8, 8]$ la vitesse angulaire. Comme le couple gravitationnel maximal à l'horizontale ($\vartheta = \pi/2$) vaut $mgl/2 = 5 > 2$, le moteur est *sous-actionné* : il ne peut pas hisser directement la tige du bas vers le haut d'une seule poussée. Sur un pas de simulation de $\Delta t = 0.05\text{ s}$, la transition d'Euler semi-implicite $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ s'écrit

<!--en:4ad09bd2-->
avec une vitesse angulaire écrêtée à $[-8, 8]$. Chaque pas engendre le coût instantané quadratique $c(\vartheta_t, \dot\vartheta_t, u_t) = \vartheta_t^2 + 0.1\,\dot\vartheta_t^2 + 0.001\,u_t^2$ (avec $\vartheta_t$ ramené dans $[-\pi, \pi]$, ce qui correspond à $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ et $\mathbf{R} = [[0.001]]$), ou de façon équivalente émet la récompense $r_t = -c(\vartheta_t, \dot\vartheta_t, u_t)$. Les épisodes standard du banc d'essai durent $200$ pas ($10\text{ s}$) : un pendule non commandé obtient un score compris entre $-1{,}200$ et $-1{,}500$ environ, tandis qu'un régulateur qui balance la tige vers le haut et la maintient en équilibre vertical atteint en moyenne environ $-200$ ou mieux sur les états initiaux aléatoires du banc d'essai. Ici, nous planifions directement à l'aide des équations du mouvement connues de l':eqref:`eq_pendulum_discrete` ; la :numref:`sec_deeprl`, la :numref:`sec_sac` et la :numref:`sec_model_based` reviendront sur ce même banc d'essai du pendule lorsque l'agent devra agir ou apprendre un modèle de dynamique sans connaître la physique du système.

<!--en:8552cd51-->
La position verticale haute $\mathbf{x}^* = (0, 0)^\top$ sous couple nul $u^* = 0$ est un point fixe, $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$. Au voisinage de tout couple de référence $(\bar{\mathbf{x}}, \bar{u})$, un développement de Taylor du premier ordre approche la transition non linéaire par un modèle linéaire local portant sur les écarts $\delta\mathbf{x}_t = \mathbf{x}_t - \bar{\mathbf{x}}$ et $\delta u_t = u_t - \bar{u}$ :

<!--en:87d91525-->
En différentiant l':eqref:`eq_pendulum_discrete` par rapport à $(\vartheta_t, \dot\vartheta_t)$ et à $u_t$, on obtient $\partial\dot\vartheta_{t+1}/\partial\vartheta_t = \frac{3g}{2l}\cos(\vartheta_t)\Delta t$ et $\partial\dot\vartheta_{t+1}/\partial u_t = \frac{3}{ml^2}\Delta t$ :

<!--en:6ff9e26c-->
Au point fixe vertical supérieur, la matrice jacobienne en boucle ouverte $\mathbf{A}$ possède une valeur propre instable $\lambda_1 = 1.2133 > 1$ : toute légère inclinaison croît exponentiellement de plus de $21\%$ par pas, comme le montre le portrait de phase de la :numref:`sec_mdl-odes-solvers`. La résolution de la récurrence de Riccati avec les matrices de coût de `Pendulum-v1`, $\mathbf{Q} = \textrm{diag}(1, 0.1)$ et $\mathbf{R} = [[0.001]]$, fournit le gain de retour d'état $\mathbf{K}_\infty = [19.693, 5.263]$, qui ramène les deux valeurs propres en boucle fermée à l'intérieur du disque unité ($\lambda_1 = 0.8537, \lambda_2 = 0.2467$).

<!--en:929b3736-->
### Saturation du couple et bassin d'attraction

<!--en:bf42e44a-->
Jusqu'à quelle distance du sommet ce régulateur linéaire peut-il rattraper le pendule lorsque le couple moteur est écrêté à $[-2, 2]$ ? Le couple gravitationnel qui tire le pendule vers le bas vaut $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$, alors que le moteur fournit au maximum $|u| = 2$. Dès que $|\vartheta| > \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$), la gravité dépasse le couple maximal de maintien statique du moteur. Nous testons la politique LQR écrêtée $u_t = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}_t, -2, 2)$ sur le pendule non linéaire complet à partir de cinq angles initiaux $\vartheta_0$ au repos :

<!--en:e0b29754-->
À l'intérieur du seuil de maintien statique ($\vartheta_0 = 0.20$ et $0.40\text{ rad}$), le LQR linéaire ramène directement le pendule à la verticale ($\vartheta_{200} = 0.000$) pour un coût quasi nul (retours de $-0.32$ et $-2.97$). Juste au-delà de ce seuil ($\vartheta_0 = 0.50\text{ rad}$), même le couple négatif maximal $u = -2$ ne parvient pas à enrayer la chute, et la tige oscille encore autour de la position basse au bout de 200 pas (retour de $-770.94$). Passé ce seuil, l'issue cesse d'être monotone en $\vartheta_0$. Depuis $0.60\text{ rad}$, la tige retombe tout autant, mais après quelques oscillations supplémentaires il se trouve qu'elle remonte assez lentement pour que le régulateur écrêté la rattrape au passage (retour de $-546.37$). C'est un coup de chance, non une commande maîtrisée. Depuis la position basse ($\vartheta_0 = \pi$), le régulateur linéaire obtient $-1471.86$ sans jamais atteindre le sommet. Comme le moteur est sous-actionné ($u_{\max} = 2 < 5$), redresser la tige depuis $\vartheta_0 = \pi$ exige un *pompage d'énergie* (energy pumping) : pousser dans un sens, inverser le couple lorsque le pendule repasse par le bas afin d'accumuler de l'énergie cinétique et potentielle, et ne basculer vers la stabilisation verticale qu'une fois la tige remontée dans le bassin de capture supérieur.

<!--en:6782f321-->
## Optimisation de trajectoires non linéaires par LQR itératif

<!--en:eaf66320-->
### Linéarisation le long d'une trajectoire

<!--en:7af0af04-->
Une unique linéarisation en $(\mathbf{0}, 0)$ ignore tout de la courbure non linéaire en sin$(\vartheta)$ le long d'un balancement parti de $\vartheta_0 = \pi$. La *régulation linéaire quadratique itérative* (iLQR) :cite:`Li.Todorov.2004`, variante de Gauss-Newton de la programmation dynamique différentielle :cite:`Mayne.1966`, linéarise au contraire autour d'une trajectoire nominale entière.

<!--en:38d13582-->
Pour imposer de manière régulière la borne de couple $u_t \in [-2, 2]$ sans introduire de points anguleux liés à un écrêtage brutal, nous paramétrons $u_t = 2\tanh(v_t)$ au moyen d'une variable de commande sans contrainte $v_t \in \mathbb{R}$. Étant donné une séquence de commandes nominale $\bar{v}_{0:H-1}$ et sa trajectoire issue d'une passe avant $\bar{\mathbf{x}}_{0:H}$ sous la vraie dynamique non linéaire $\mathbf{x}_{t+1} = f(\mathbf{x}_t, v_t)$ (sans l'écrêtage de vitesse, que le redressement étudié ci-dessous n'atteint jamais), chaque itération d'iLQR effectue deux passes :

<!--en:afcc99c6-->
1. **Passe arrière de Riccati le long de $(\bar{\mathbf{x}}_{0:H}, \bar{v}_{0:H-1})$ :** à chaque pas $t = H-1, \ldots, 0$, calculer les matrices jacobiennes locales $\mathbf{A}_t = \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}_t, \bar{v}_t)$ et $\mathbf{B}_t = \frac{\partial f}{\partial v}(\bar{\mathbf{x}}_t, \bar{v}_t)$, puis former une approximation de Taylor du second ordre de la perturbation de valeur état-action $\delta Q_t(\delta\mathbf{x}_t, \delta v_t)$ à partir des gradients $(\boldsymbol{\ell}_{\mathbf{x},t}, \ell_{v,t})$ et des hessiennes $(\mathbf{L}_{\mathbf{x}\mathbf{x},t}, \ell_{vv,t})$ du coût instantané, ainsi que du gradient $\mathbf{v}_{\mathbf{x},t+1}$ et de la hessienne $\mathbf{V}_{\mathbf{x}\mathbf{x},t+1}$ de la fonction de valeur au pas suivant :

   $$
   \begin{aligned}
   \mathbf{q}_{\mathbf{x},t} &= \boldsymbol{\ell}_{\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \qquad q_{v,t} = \ell_{v,t} + \mathbf{B}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \\
   \mathbf{Q}_{\mathbf{x}\mathbf{x},t} &= \mathbf{L}_{\mathbf{x}\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \qquad \mathbf{q}_{v\mathbf{x},t} = \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \\
   q_{vv,t} &= \ell_{vv,t} + \mu + \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{B}_t,
   \end{aligned}
   $$

   où $\mu > 0$ est un terme d'amortissement de Levenberg-Marquardt. La minimisation par rapport à $\delta v_t$ fournit un pas d'anticipation en boucle ouverte $k_t = -q_{v,t}/q_{vv,t}$ ainsi qu'un gain linéaire local de rétroaction $\mathbf{K}_t = -\mathbf{q}_{v\mathbf{x},t}/q_{vv,t}$.

<!--en:361fe6f1-->
2. **Passe avant et recherche linéaire par rebroussement :** comme le modèle linéaire n'est précis qu'au voisinage de $(\bar{\mathbf{x}}_t, \bar{v}_t)$, nous simulons la *vraie dynamique non linéaire* avec une taille du pas $\alpha \in \{1, 1/2, 1/4, \ldots\}$,

   $$
   \begin{aligned}
   v_t^{\textrm{new}} &= \bar{v}_t + \alpha\, k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t), \\
   \mathbf{x}_{t+1}^{\textrm{new}} &= f(\mathbf{x}_t^{\textrm{new}}, v_t^{\textrm{new}}),
   \end{aligned}
   $$
   :eqlabel:`eq_ilqr_forward`

   et retenons la première valeur de $\alpha$ qui diminue le coût réel de la trajectoire non linéaire.

<!--en:d6d8b592-->
Un détail de conception du coût de trajectoire est particulièrement éclairant. Pour pomper de l'énergie depuis $\vartheta_0 = \pi$, le pendule doit d'abord osciller vers $\vartheta > \pi$ du côté opposé avant de repartir vivement vers $\vartheta = 0$. Si nous imposons une lourde pénalité quadratique $\vartheta_t^2$ dès les premiers pas $t$, une méthode locale par gradient refuse de s'écarter de $0$, puisque $\vartheta_t^2$ augmente pendant cet élan arrière. Pondérer faiblement le coût d'état durant la phase d'élan ($q_{\textrm{run}} = 0.02$ pour $t < H - 20$) et fortement durant la fenêtre finale de capture ($q_T = 100$ pour $t \geq H - 20$) permet à l'iLQR d'utiliser les premiers pas pour pomper de l'énergie et les derniers pour verrouiller la tige en $(\vartheta, \dot\vartheta) = (0, 0)$ :

<!--en:6c2fa944-->
Examinons la trajectoire découverte par l'iLQR en 35 itérations depuis la position basse $(\pi, 0)$ :

<!--en:eae7aee9-->
- **Pas 0 à 10 (élan arrière initial) :** il pousse vers la gauche ($u_0 = -1.782$) jusqu'à $\vartheta_{10} = 2.652\text{ rad}$.

<!--en:cfc48410-->
- **Pas 10 à 30 (pompage d'énergie) :** il inverse le couple ($u_{10} = +0.965 \to u_{20} = +1.681$), entraînant le pendule par le bas jusqu'à $\vartheta_{30} = 4.038\text{ rad}$ de l'autre côté afin d'emmagasiner de l'énergie potentielle gravitationnelle.

<!--en:dc509d95-->
- **Pas 30 à 60 (fouetté et capture) :** il inverse de nouveau le couple ($u_{30} = -1.807 \to u_{40} = -1.832$), franchissant le point bas jusqu'à $5.7\text{ rad/s}$ et conservant encore $\dot\vartheta_{40} = -4.440\text{ rad/s}$ lorsqu'il dépasse l'horizontale ($\vartheta_{40} = 1.567\text{ rad}$) pour entrer dans le bassin de capture supérieur ($\vartheta_{50} = 0.375\text{ rad}$) et freiner en douceur jusqu'à l'arrêt au sommet ($\vartheta_{60} = 0.0009\text{ rad}$, $\vartheta_{80} = 0.0001\text{ rad}$, $u_{80} = 0.000$).

<!--en:7e6e2474-->
Ce plan constitue un optimum local qu'il ne faut pas confondre avec le meilleur redressement global possible. Chaque itération d'iLQR améliore la trajectoire qui lui a été fournie, si bien que le résultat dépend de la séquence de commandes initiale. La fonction `ilqr_swingup` part d'une légère poussée durant les 15 premiers pas ($\bar{v}_t = 0.2$) suivie de commandes nulles, avec un amortissement $\mu$ fixé. Cette impulsion initiale est décisive : en partant de $\bar{v} = 0$, ces mêmes 35 itérations ne parviennent pas à immobiliser la tige au sommet. Cette sensibilité à l'initialisation réapparaît plus loin, où elle détermine si un régulateur parvient à se rétablir après un choc.

<!--en:64648dcc-->
## Commande prédictive par modèle à horizon glissant

<!--en:0701b5a3-->
### Plans en boucle ouverte, tubes de rétroaction locale et replanification en ligne

<!--en:a4d41115-->
Une trajectoire optimale $(\bar{\mathbf{x}}_{0:H}, \bar{u}_{0:H-1})$ ne constitue pas encore à elle seule un régulateur robuste. Nous pouvons exécuter ce plan de trois manières :

<!--en:474eb915-->
1. **Exécution en boucle ouverte :** appliquer la séquence précalculée $\bar{u}_t$ à l'aveugle, sans tenir compte de l'état réel $\mathbf{x}_t$. Comme la posture verticale est un point selle instable, la moindre perturbation ou dérive numérique écarte la trajectoire de sa cible.

<!--en:2f4c7d72-->
2. **Poursuite par LQR instationnaire (TV-LQR) :** utiliser les matrices locales de rétroaction $\mathbf{K}_t$ calculées lors de la dernière passe arrière de l'iLQR en appliquant $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$. Cela entoure la trajectoire nominale d'un tube local de rétroaction linéaire sans coût de planification en ligne, mais échoue si un choc important projette $\mathbf{x}_t$ hors du tube, dans une région où un nouveau pompage d'énergie est nécessaire.

<!--en:2f5b9dfe-->
3. **Commande prédictive par modèle (MPC) à horizon glissant :** à chaque pas de temps $t$, observer l'état réel $\mathbf{x}_t$, résoudre de nouveau le problème de commande à horizon fini sur une fenêtre d'anticipation partant de $\mathbf{x}_t$ (initialisée à chaud en décalant d'un pas le plan du pas précédent), appliquer *uniquement la première commande* $u_{t|t}^*$, puis recommencer en $t+1$ :cite:`Rawlings.Mayne.Diehl.2017`.

<!--en:1b060e36-->
Notre fonction `mpc_action` règle deux détails pratiques de ce troisième schéma. Le premier concerne la longueur de la fenêtre. Le plan décalé étant plus court d'un pas que le précédent, la fenêtre débute aux 80 pas du plan nominal et rétrécit avec lui. Dès qu'il ne reste plus que `H_min` $= 25$ pas, le plan est complété par des zéros et la fenêtre glisse en conservant cette longueur. Le second détail porte sur la conduite à tenir lorsque l'initialisation à chaud échoue. L'iLQR étant une méthode locale, un plan initialisé à chaud demeure au voisinage de l'ancienne trajectoire même lorsque celle-ci ne mène plus au sommet. Si le plan réoptimisé se termine à plus de $0.2\text{ rad}$ de la verticale haute, `mpc_action` l'écarte et planifie un nouveau redressement sur `H_mpc` $= 60$ pas ($3\text{ s}$), à partir de l'impulsion initiale qu'utilise `ilqr_swingup` par défaut.

<!--en:64104767-->
Nous comparons ces trois régulateurs sur $T = 120$ pas depuis $\mathbf{x}_0 = (\pi, 0)$ lorsqu'une impulsion externe de vitesse angulaire $\Delta\dot\vartheta \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ frappe le pendule au pas $t = 45$, juste au moment où il franchit l'horizontale en direction du bassin de capture supérieur :

<!--en:a744764b-->
La :numref:`fig_rl_optimal_control` juxtapose les trois étapes de cette section : les lignes de niveau de valeur du LQR local et la frontière de saturation du couple autour de l'équilibre vertical, la trajectoire de pompage d'énergie de l'iLQR dans le plan de phase $(\vartheta, \dot\vartheta)$, et les trajectoires de rejet de perturbation sous la forte impulsion $\Delta\dot\vartheta = +2.2\text{ rad/s}$ à $t = 45$.

<!--en:f1f9ce22-->
![Commande optimale, du LQR local à la MPC à horizon glissant. (a) Lignes de niveau du coût restant LQR vertical $V_\infty(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_\infty\mathbf{x}$ et frontière de maintien statique $|\vartheta| \leq \arcsin(2/5) \approx 0.412\text{ rad}$ (en pointillés) : un départ en $\vartheta_0 = 0.40\text{ rad}$ converge vers l'origine (en bleu), tandis que $\vartheta_0 = 0.50\text{ rad}$ sature le couple moteur $|u| \leq 2$ et retombe (en tirets orange). (b) Trajectoire de redressement iLQR en 80 pas dans le plan de phase $(\vartheta, \dot\vartheta)$, pompant de $(\pi, 0)$ jusqu'à $\vartheta_{30} = 4.04\text{ rad}$ avant de repasser par le bas vers l'équilibre vertical $(0, 0)$. (c) Angle ramené dans l'intervalle principal $\vartheta_t$ lorsqu'une impulsion $\Delta\dot\vartheta = +2.2\text{ rad/s}$ survient en $t = 45$ ($2.25\text{ s}$, droite verticale pointillée) : la boucle ouverte et le TV-LQR échouent, tandis que la MPC à horizon glissant planifie un nouveau redressement et revient à $\vartheta = 0$.](../img/mdl-rl-optimal-control.svg)

<!--en:c494df1b-->
Les trois niveaux de perturbation appliqués à notre banc d'essai du pendule départagent nettement les trois régulateurs :

<!--en:827bdd9c-->
- **Aucune perturbation ($\Delta\dot\vartheta = 0.0$) :** les trois redressent le pendule et obtiennent des retours compris entre $-332$ et $-334$ sur les 120 pas. Ces valeurs se situent sous le seuil de $-200$ mentionné pour le banc d'essai, et ce pour deux raisons : nous partons de la position basse, le pire état initial, alors que le banc d'essai fait la moyenne sur des départs aléatoires ; de plus, l'iLQR minimise son propre coût de trajectoire, doté d'une faible pondération d'état pendant l'élan, et non la récompense du pendule qui sert à calculer le retour. Sur les 40 derniers pas après $t=80$, la boucle ouverte commence à dériver jusqu'à $\vartheta_{120} = +0.075\text{ rad}$ au voisinage du point selle instable, tandis que le TV-LQR et la MPC maintiennent $\vartheta_{120} = 0.000\text{ rad}$.

<!--en:bf667b07-->
- **Perturbation modérée ($\Delta\dot\vartheta = +0.5\text{ rad/s}$) :** l'exécution en boucle ouverte est déviée de son programme précalculé, retombe et termine à $\vartheta_{120} = -2.939\text{ rad}$ (retour de $-502.3$). Aussi bien le TV-LQR ($\vartheta_{120} = -0.001\text{ rad}$, retour de $-333.9$) que la MPC ($\vartheta_{120} = +0.000\text{ rad}$, retour de $-331.7$) absorbent la poussée et maintiennent la tige dressée.

<!--en:9ba62eeb-->
- **Forte perturbation ($\Delta\dot\vartheta = +2.2\text{ rad/s}$) :** le choc stoppe la remontée et renvoie le pendule vers le bas. La rétroaction linéaire du TV-LQR autour de l'ancienne trajectoire nominale sature son couple et échoue ($\vartheta_{120} = +1.959\text{ rad}$, retour de $-797.9$), car la récupération exige un nouveau pompage d'énergie qui n'existe pas dans un voisinage linéaire de l'ancienne trajectoire. La MPC ramène le pendule à l'équilibre vertical ($\vartheta_{120} = 0.000\text{ rad}$, retour de $-558.2$), grâce à sa règle de réinitialisation : au pas du choc, le plan initialisé à chaud manque le sommet, de sorte que `mpc_action` planifie un nouveau redressement depuis l'état post-perturbation et le suit à partir de là. Replanifier uniquement à partir de l'initialisation à chaud ne suffirait pas, car le plan réchauffé reste prisonnier du voisinage de l'ancienne trajectoire.

<!--en:d06401f6-->
### De la commande classique à l'apprentissage par renforcement

<!--en:ef0d2db7-->
Le :numref:`tab_control_vs_rl` résume le dictionnaire reliant la commande optimale classique et l'apprentissage par renforcement, et montre comment les sections suivantes de ce chapitre et du :numref:`chap_deep_rl` assouplissent tour à tour chaque hypothèse du LQR et de l'iLQR :

<!--en:de521a8c-->
:La passerelle entre la commande optimale classique et l'apprentissage par renforcement.

<!--en:b095358b-->
| Concept | Commande optimale classique | Apprentissage par renforcement |

<!--en:feae8bf9-->
| Variables | état $\mathbf{x}_t \in \mathbb{R}^d$, commande $\mathbf{u}_t \in \mathbb{R}^m$ | état $s_t \in \mathcal{S}$, action $a_t \in \mathcal{A}$ |

<!--en:a470ed08-->
| Objectif | minimiser le coût cumulé $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ | maximiser le retour actualisé espéré $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ |

<!--en:97fdce49-->
| Fonction de valeur | coût restant $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ (LQR) | valeur d'état $V^\pi(s)$ ou valeur état-action $Q^\pi(s, a)$ |

<!--en:23e91ca9-->
| Mise à jour de Bellman | récurrence de Riccati de l':eqref:`eq_riccati_recursion` | opérateur de Bellman d'espérance ou d'optimalité (:numref:`sec_valueiter`) |

<!--en:34993305-->
| Physique non linéaire connue $f$ | optimisation de trajectoires par gradient (iLQR / DDP) + MPC | recherche arborescente ou MPC par échantillonnage (:numref:`sec_model_based`) |

<!--en:555994e6-->
| Dynamique inconnue, modèle appris $\hat{f}_\phi$ | identification de systèmes + MPC à équivalence à la certitude | RL à base de modèle par tir aléatoire ou CEM (:numref:`sec_model_based`) |

<!--en:a912dbc4-->
| Dynamique inconnue, sans modèle | commande adaptative sans modèle | gradient de politique (:numref:`sec_policygradient`, :numref:`sec_deeprl`), PPO (:numref:`sec_ppo`), DQN (:numref:`sec_dqn`), SAC (:numref:`sec_sac`) |

<!--en:a9ae8950-->
Lorsque la dynamique $f$ est inconnue et qu'il faut agir sans ajuster de modèle de transition, nous ne pouvons plus calculer les matrices jacobiennes $\mathbf{A}_t = \partial f/\partial \mathbf{x}$ et $\mathbf{B}_t = \partial f/\partial \mathbf{u}$ requises par la passe arrière de Riccati. La :numref:`sec_policygradient` montre comment une politique stochastique $\pi_\theta(a \mid s)$ contourne ces dérivées inconnues en différentiant plutôt la log-probabilité de ses propres actions échantillonnées.

<!--en:30ac03ff-->
## Résumé

<!--en:74c7b621-->
Pour une dynamique linéaire $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$ et des coûts quadratiques $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$, la programmation dynamique rétrograde de Bellman admet une solution analytique exacte en espace continu : le coût restant est quadratique, $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$, où $\mathbf{P}_t$ suit la récurrence de Riccati rétrograde, et la politique optimale est le régulateur linéaire par retour d'état $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ (LQR). Linéariser un système non linéaire autour d'un point fixe instable à l'aide de ses matrices jacobiennes analytiques stabilise les états situés dans le bassin de capture limité par la saturation de l'actionneur, mais échoue en dehors lorsqu'un pompage d'énergie sous-actionné est requis. Le LQR itératif (iLQR) linéarise itérativement la dynamique et quadratise le coût le long d'une trajectoire nominale, découvrant des trajectoires de pompage d'énergie en plusieurs phases grâce à des passes arrière de Riccati et des passes avant non linéaires. L'exécution d'un plan en boucle ouverte échoue en présence de perturbations, et une rétroaction LQR instationnaire autour d'une trajectoire figée n'absorbe que de petites perturbations ; la commande prédictive par modèle (MPC) à horizon glissant résout à chaque pas le problème à horizon fini depuis l'état courant et se rétablit même lorsque de fortes perturbations imposent une trajectoire entièrement nouvelle.

<!--en:2294243a-->
## Exercices

<!--en:dc95d141-->
1. **Mise sous forme canonique dans la mise à jour de Riccati.** Posons $\mathbf{S}_{t+1} = \mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B}$ et $\mathbf{K}_t = \mathbf{S}_{t+1}^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$.
    1. Montrez en développant le produit que, pour tout $\mathbf{x} \in \mathbb{R}^d$ et tout $\mathbf{u} \in \mathbb{R}^m$,

       $$Q_t(\mathbf{x}, \mathbf{u}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + (\mathbf{u} + \mathbf{K}_t\mathbf{x})^\top \mathbf{S}_{t+1}(\mathbf{u} + \mathbf{K}_t\mathbf{x}),$$

       où $\mathbf{P}_t$ est donnée par l':eqref:`eq_riccati_recursion`.
    1. Utilisez $\mathbf{R} \succ \mathbf{0}$ et $\mathbf{P}_{t+1} \succeq \mathbf{0}$ pour en déduire que $\mathbf{S}_{t+1} \succ \mathbf{0}$, que $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}$ est l'unique minimiseur global de $Q_t(\mathbf{x}, \mathbf{u})$ et que $\mathbf{P}_t \succeq \mathbf{0}$.
    1. Vérifiez la forme stabilisée de Joseph

       $$\mathbf{P}_t = \mathbf{Q} + \mathbf{K}_t^\top\mathbf{R}\mathbf{K}_t + (\mathbf{A} - \mathbf{B}\mathbf{K}_t)^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t),$$

       et expliquez pourquoi chaque terme du membre de droite est manifestement semi-défini positif même lorsque $\mathbf{K}_t$ est remplacée par une matrice de rétroaction arbitraire $\mathbf{K}$.

<!--en:feed7733-->
1. **Équivalence à la certitude sous bruit gaussien additif.** Supposons que la dynamique linéaire de l':eqref:`eq_lqr_dynamics` soit perturbée par des vecteurs de bruit gaussien indépendants centrés $\mathbf{w}_0, \ldots, \mathbf{w}_{H-1}$ de covariance $\mathbb{E}[\mathbf{w}_t\mathbf{w}_t^\top] = \boldsymbol{\Sigma}$, de sorte que $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$.
    1. Démontrez par récurrence rétrograde que le coût restant optimal s'écrit $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + c_t$, où $\mathbf{P}_t$ obéit exactement à la même récurrence de Riccati déterministe de l':eqref:`eq_riccati_recursion` et $c_t = \sum_{k=t+1}^{H} \textrm{tr}(\mathbf{P}_k \boldsymbol{\Sigma})$.
    1. Déduisez-en que la politique optimale de rétroaction $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ ne dépend pas de la matrice de covariance du bruit $\boldsymbol{\Sigma}$. Où cette propriété d'équivalence à la certitude tombe-t-elle en défaut lorsque le bruit est multiplicatif, $\mathbf{x}_{t+1} = (\mathbf{A} + \tilde{\mathbf{A}}_t)\mathbf{x}_t + (\mathbf{B} + \tilde{\mathbf{B}}_t)\mathbf{u}_t$ ?
   :exlabel:`ex_optimal-control-certainty-equivalence`

<!--en:36b5f72e-->
1. [code] **Commandabilité et limite à horizon infini.** Un système linéaire $(\mathbf{A}, \mathbf{B})$ à $d$ états est dit *commandable* si sa matrice de commandabilité $\mathcal{C} = [\mathbf{B}, \mathbf{A}\mathbf{B}, \ldots, \mathbf{A}^{d-1}\mathbf{B}]$ est de plein rang ligne égal à $d$.
    1. Montrez qu'en partant de $\mathbf{x}_0 = \mathbf{0}$, l'état atteint au bout de $d$ pas s'écrit $\mathbf{x}_d = \mathcal{C}\,[\mathbf{u}_{d-1}^\top, \mathbf{u}_{d-2}^\top, \ldots, \mathbf{u}_0^\top]^\top$, de sorte que le plein rang ligne de $\mathcal{C}$ est nécessaire et suffisant pour atteindre tout état cible de $\mathbb{R}^d$ en $d$ pas.
    1. Calculez le rang $\textrm{rank}(\mathcal{C})$ et le déterminant $\det(\mathcal{C})$ pour le double intégrateur $(\mathbf{A}_{\textrm{di}}, \mathbf{B}_{\textrm{di}})$ ainsi que pour le pendule dressé linéarisé $(\mathbf{A}_p, \mathbf{B}_p)$.
    1. Fixez $\mathbf{B}_{\textrm{un}} = [0, 0]^\top$ sur la première coordonnée d'un système instable découplé $\mathbf{A} = \textrm{diag}(1.2, 0.8), \mathbf{B} = [0, 1]^\top$, et exécutez `riccati_lqr` pour $H \in \{10, 50, 100\}$. Quel élément de $\mathbf{P}_0$ diverge lorsque $H \to \infty$, et pourquoi ?

<!--en:62e380fc-->
1. [code] **Façonnage d'énergie face à l'optimisation de trajectoires.** En automatique non linéaire classique, on redresse souvent un pendule en asservissant son énergie mécanique totale $E(\vartheta, \dot\vartheta) = \frac{1}{6}ml^2\dot\vartheta^2 + \frac{1}{2}mgl\cos\vartheta$, qui vaut $E^* = \frac{1}{2}mgl = 5$ à l'équilibre vertical au repos $(\vartheta=0, \dot\vartheta=0)$ et $-5$ en position basse $(\vartheta=\pi, \dot\vartheta=0)$ :cite:`Tedrake.2023`.
    1. Montrez que, le long des trajectoires sans frottement en temps continu ($\ddot\vartheta = \frac{3g}{2l}\sin\vartheta + \frac{3}{ml^2}u$), la dérivée temporelle de l'énergie vaut $\dot E = u\dot\vartheta$, de sorte qu'appliquer le couple $u = -k_E (E - E^*)\dot\vartheta$ avec $k_E > 0$ fait décroître $(E - E^*)^2$ de façon monotone dès que $\dot\vartheta \neq 0$.
    1. Implémentez sur `pendulum_step` un régulateur hybride qui applique un pompage d'énergie écrêté $u = \textrm{clip}(-k_E (E - E^*)\dot\vartheta, -2, 2)$ (avec une petite impulsion initiale $u_0 = 2$) tant que $|\textrm{wrap}(\vartheta)| > 0.35$, puis bascule sur le régulateur LQR vertical $u = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}, -2, 2)$ dès que $|\textrm{wrap}(\vartheta)| \leq 0.35$. Comparez son retour sur 200 pas depuis $(\pi, 0)$ à celui de l'iLQR.

<!--en:3ae20b74-->
1. [code] **Longueur de l'horizon et coût terminal en MPC.** La fonction `mpc_action` réoptimise le plan décalé sur au moins `H_min` $= 25$ pas et, lorsque ce plan manque le sommet, planifie un nouveau redressement sur `H_mpc` $= 60$ pas ($3\text{ s}$).
    1. Répétez l'expérience avec choc $\Delta\dot\vartheta = +2.2$ de cette section pour `H_mpc` $\in \{15, 25, 40, 60\}$. Pour quels horizons la MPC ramène-t-elle le pendule au sommet ? Comparez ces valeurs au nombre de pas nécessaires au redressement nominal pour atteindre le sommet, et expliquez pourquoi un horizon trop court piège le planificateur près du point bas.
    1. Remplacez dans `ilqr_swingup` la matrice de coût terminal $q_T \mathbf{Q}_{\textrm{base}}$ par la matrice DARE à horizon infini $\mathbf{P}_\infty$ calculée par `riccati_lqr` à l'équilibre vertical. Montrez que, pour des états initiaux déjà situés dans le bassin supérieur ($|\vartheta_0| \leq 0.35$), un régulateur LQR à horizon glissant muni du coût terminal $\mathbf{x}_H^\top \mathbf{P}_\infty \mathbf{x}_H$ produit la commande optimale *exacte* à horizon infini $\mathbf{u}_t^* = -\mathbf{K}_\infty \mathbf{x}_t$ même lorsque l'anticipation se réduit à un seul pas, $H = 1$.

<!--en:b2493278-->
1. **États adjoints de Pontryagin et gradients de la fonction de valeur.** Soit $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ un système déterministe régulier et $J = \sum_{t=0}^{H-1} c(\mathbf{x}_t, \mathbf{u}_t) + c_H(\mathbf{x}_H)$. Introduisons des multiplicateurs de Lagrange (appelés *états adjoints* ou *co-états*) $\boldsymbol{\lambda}_1, \ldots, \boldsymbol{\lambda}_H \in \mathbb{R}^d$ associés aux contraintes $\mathbf{x}_{t+1} - f(\mathbf{x}_t, \mathbf{u}_t) = \mathbf{0}$.
    1. Différentiez le lagrangien $\mathcal{L} = J + \sum_{t=0}^{H-1} \boldsymbol{\lambda}_{t+1}^\top (f(\mathbf{x}_t, \mathbf{u}_t) - \mathbf{x}_{t+1})$ par rapport à $\mathbf{x}_t$ et à $\mathbf{u}_t$ afin d'établir l'équation adjointe rétrograde

       $$\boldsymbol{\lambda}_H = \nabla_{\mathbf{x}} c_H(\mathbf{x}_H), \qquad \boldsymbol{\lambda}_t = \nabla_{\mathbf{x}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{A}_t^\top \boldsymbol{\lambda}_{t+1},$$

       ainsi que le gradient $\nabla_{\mathbf{u}_t} J = \nabla_{\mathbf{u}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{B}_t^\top \boldsymbol{\lambda}_{t+1}$ :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`.
    1. Comparez cette récurrence adjointe rétrograde aux vecteurs du premier ordre $\mathbf{v}_{\mathbf{x},t}$ et $q_{v,t}$ de la passe arrière de `ilqr_swingup` (ainsi qu'à la rétropropagation dans le temps de la :numref:`sec_bptt`). Qu'apporte la récurrence du second ordre sur la hessienne $\mathbf{V}_{\mathbf{x}\mathbf{x},t}$ de l'iLQR au-delà de la rétropropagation dans le temps du premier ordre ?

<!--en:5c578ac8-->
[Discussions](https://d2l.discourse.group/t/36887)

<!--en:964cfee6-->
Commande optimale, LQR et commande prédictive par modèle<br>**régulation linéaire quadratique · récurrence de Riccati rétrograde · linéarisation locale · LQR itératif · MPC à horizon glissant**

<!--en:0fe41d6b-->
::: {.slide title="Espaces d'états continus et malédiction de Bellman"}

<!--en:b0445376-->
[Motivation et modèle mental]{.kicker}

<!--en:519a32a5-->
- **La malédiction de la dimension :** discrétiser chacune des $d$ coordonnées d'état en $100$ intervalles exige $100^d$ cellules de grille ($10^{28}$ pour un bras robotique à 7 articulations avec $d = 14$).

<!--en:5f7aa81b-->
- **L'intuition algébrique de Kalman (1960) :** une dynamique linéaire et des coûts quadratiques préservent une fonction de valeur quadratique exacte $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ ne comptant que $d(d+1)/2$ éléments matriciels indépendants.

<!--en:becc2d74-->
::: {.slide title="Le problème du régulateur linéaire quadratique (LQR)"}

<!--en:e82de56e-->
[Dynamique linéaire et coûts quadratiques]{.kicker}

<!--en:b1606d16-->
- **Dynamique et pénalités :** $\mathbf{A}, \mathbf{B}$ régissent l'évolution de l'état ; $\mathbf{Q} \succeq \mathbf{0}$ pénalise l'erreur d'état et $\mathbf{R} \succ \mathbf{0}$ pénalise strictement l'effort de commande.

<!--en:7be432e0-->
::: {.slide title="Programmation dynamique continue exacte"}

<!--en:3b1a2852-->
[Développer la mise à jour de Bellman]{.kicker}

<!--en:f853f082-->
En supposant par récurrence rétrograde depuis $t = H$ ($\mathbf{P}_H = \mathbf{Q}_H$) que le coût restant au pas $t+1$ est quadratique, $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top\mathbf{P}_{t+1}\mathbf{x}'$, l'équation d'optimalité de Bellman devient :

<!--en:100e9be2-->
- **Forme quadratique strictement convexe en $\mathbf{u}$ :** le développement de la fonction de valeur état-action $Q_t(\mathbf{x}, \mathbf{u})$ regroupe des termes quadratiques en $\mathbf{x}$, des termes croisés $2\mathbf{u}^\top\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x}$ et un terme quadratique de commande $\mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u}$.

<!--en:7d5edaaf-->
- **Optimalité du premier ordre :** poser $\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0}$ fournit une solution analytique de la mise à jour.

<!--en:4f00e5de-->
::: {.slide title="La récurrence de Riccati rétrograde et la matrice de gain"}

<!--en:bcdef964-->
[Retour d'état linéaire analytique]{.kicker}

<!--en:757c5394-->
- **Trois propriétés structurelles :** (1) $O(d^3 + m^3)$ par pas ; (2) $\mathbf{K}_t$ est indépendant de l'état initial $\mathbf{x}_0$ ; (3) un bruit gaussien additif $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ laisse $\mathbf{K}_t$ inchangé (*équivalence à la certitude*).

<!--en:0e33df82-->
::: {.slide title="Le double intégrateur : le LQR établit un régulateur PD" layout="tight"}

<!--en:5bb47a6b-->
[Rétroaction stationnaire à horizon infini]{.kicker}

<!--en:01b93a7d-->
::: {.slide title="Le double intégrateur : le LQR établit un régulateur PD (suite)" layout="tight"}

<!--en:5bb47a6b-2-->
[Rétroaction stationnaire à horizon infini]{.kicker}

<!--en:1453b7fd-->
Appliquer `riccati_lqr` à un véhicule 1D $\mathbf{x}_t = (p_t, v_t)^\top$ commandé par son accélération $u_t$ établit automatiquement un régulateur proportionnel-dérivé (PD) $u_t^* = -k_p p_t - k_v v_t$ :

<!--en:20e15f8f-->
- **Stabilité asymptotique :** lorsque $H \to \infty$, $\mathbf{P}_t \to \mathbf{P}_\infty$ (équation algébrique de Riccati en temps discret), plaçant toutes les valeurs propres de $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ strictement à l'intérieur du disque unité ($\rho < 1$).

<!--en:c047ff2f-->
::: {.slide title="Pénalité d'effort de commande et vitesse d'amortissement"}

<!--en:4db807b3-->
[Trajectoires en boucle fermée du double intégrateur]{.kicker}

<!--en:338b2db6-->
Faire varier la pénalité de commande $R \in \{0.01, 0.10, 1.00\}$ depuis la position initiale $\mathbf{x}_0 = (1, 0)^\top$ montre comment $\mathbf{R}$ arbitre entre effort d'actionnement et vitesse de convergence :

<!--en:b0cb2959-->
- **Commande peu coûteuse ($R = 0.01$) :** des gains élevés $\mathbf{K}_\infty = [7.613, 4.585]$ contractent rapidement l'erreur d'état ($\rho = 0.761$, valeur $P_{00} = 6.02$).

<!--en:071055c2-->
- **Commande coûteuse ($R = 1.00$) :** des gains modérés $\mathbf{K}_\infty = [0.930, 1.395]$ freinent progressivement ($\rho = 0.930$, valeur $P_{00} = 15.00$).

<!--en:33c15fab-->
::: {.slide title="Le banc d'essai de commande continue Pendulum-v1"}

<!--en:0a6dd942-->
[Banc d'essai de commande non linéaire]{.kicker}

<!--en:5981ea43-->
- **Forte sous-actionnation :** le couple moteur est écrêté à $u_t \in [-2, 2]$, tandis que le couple gravitationnel maximal à l'horizontale ($\vartheta = \pi/2$) vaut $\frac{1}{2}mgl = 5 > 2$.

<!--en:347d6790-->
- **Coût par pas et seuil de stabilisation :** $c_t = \vartheta_t^2 + 0.1\,\dot{\vartheta}_t^2 + 0.001\,u_t^2$ ; une commande aléatoire obtient $\approx -1{,}200$, tandis qu'un redressement suivi d'un maintien à la verticale atteint en moyenne **environ $-200$ ou mieux** sur des départs aléatoires.

<!--en:58f3bf72-->
::: {.slide title="Linéariser une physique non linéaire autour d'un équilibre"}

<!--en:97b94b3f-->
[Approximation par développement de Taylor du premier ordre]{.kicker}

<!--en:87cbcc76-->
Pour un système non linéaire régulier $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ au voisinage d'un point fixe $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$, un développement de Taylor du premier ordre fournit un modèle linéaire local en $(\delta\mathbf{x}_t, \delta u_t)$ :

<!--en:550f9f3d-->
- **Équilibre vertical de `Pendulum-v1` :** en $(\vartheta^*, \dot{\vartheta}^*) = (0, 0)$ avec $u^* = 0$, l'approximation $\sin\vartheta_t \approx \vartheta_t$ donne un modèle linéaire local exact $(\mathbf{A}_p, \mathbf{B}_p)$ autour du point selle supérieur instable.

<!--en:f8ac0d72-->
::: {.slide title="Stabiliser le pendule dressé par LQR local"}

<!--en:d8688f4d-->
[Ramener les valeurs propres instables dans le disque unité]{.kicker}

<!--en:c7255ef2-->
Le calcul des matrices jacobiennes exactes $(\mathbf{A}_p, \mathbf{B}_p)$ de `Pendulum-v1` à l'équilibre vertical $\vartheta = 0$ suivi de la récurrence de Riccati stabilise le point selle :

<!--en:8e266f8d-->
- **Instabilité en boucle ouverte face à la stabilité en boucle fermée :** la matrice jacobienne en boucle ouverte présente une valeur propre instable $\lambda_1 = 1.2133 > 1$ (une inclinaison croît de $21\%$ par pas) ; le gain LQR $\mathbf{K}_\infty = [19.693, 5.263]$ ramène les deux valeurs propres à l'intérieur du disque unité ($0.8537$ et $0.2467$).

<!--en:36d0f5ab-->
::: {.slide title="Où échoue le LQR local : saturation du couple"}

<!--en:8da34ba4-->
[Sous-actionnation et bassin de capture]{.kicker}

<!--en:94fe11da-->
La gravité tire le pendule vers le bas avec un couple $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$, tandis que le moteur est écrêté à $|u_t| \leq 2$, fixant une frontière de maintien statique en $|\vartheta| = \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$) :

<!--en:0c650c16-->
- **Seuil net du bassin :** en partant de $\vartheta_0 = 0.20$ ou $0.40\text{ rad}$, le LQR linéaire écrêté rattrape et stabilise la tige à $\vartheta_{200} = 0.000\text{ rad}$.

<!--en:ce823331-->
- **Échec hors du bassin :** à $\vartheta_0 = 0.50\text{ rad}$ ($5\sin 0.50 = 2.40 > 2$) ou depuis le bas ($\vartheta_0 = \pi$), le couple maximal $u = -2$ ne peut contrer la gravité ; le redressement exige un **pompage d'énergie** sur plusieurs oscillations. Depuis $0.60\text{ rad}$, la tige retombe également et n'est rattrapée que par chance après plusieurs balancements.

<!--en:b2e8a7f7-->
::: {.slide title="LQR itératif (iLQR) : linéarisation de trajectoire"}

<!--en:99799131-->
[Optimisation de trajectoires de type Gauss-Newton]{.kicker}

<!--en:fce7b53d-->
- **Compression régulière du couple :** $u_t = 2\tanh(v_t)$ impose $u_t \in (-2, 2)$ de façon différentiable.

<!--en:ef69c0d5-->
- **Passe arrière de Riccati et recherche linéaire avant :** calculer les matrices jacobiennes instationnaires $(\mathbf{A}_t, \mathbf{B}_t)$, résoudre à rebours pour $(k_t, \mathbf{K}_t)$ et simuler la vraie physique non linéaire avec rebroussement sur $\alpha$.

<!--en:fe085d34-->
::: {.slide title="L'iLQR découvre un pompage d'énergie multi-phases" layout="tight"}

<!--en:87b66eb8-->
[Redressement non linéaire depuis la position basse]{.kicker}

<!--en:ae54042f-->
En 35 itérations depuis l'équilibre pendant $(\pi, 0)$, l'iLQR découvre une trajectoire de redressement et de capture en trois phases sur $H = 80$ pas ($4.0\text{ s}$) :

<!--en:f71d0087-->
- **Pas 0–10 (élan arrière) :** pousse vers la gauche ($u_0 = -1.78$) jusqu'à $\vartheta_{10} = 2.65\text{ rad}$.

<!--en:70870944-->
- **Pas 10–30 (pompage d'énergie) :** inverse le couple ($u_{20} = +1.68$) pour traverser le point bas jusqu'à $\vartheta_{30} = 4.04\text{ rad}$.

<!--en:40ab622b-->
- **Pas 30–80 (fouetté et capture) :** inverse de nouveau ($u_{40} = -1.83$), montant encore à $\dot{\vartheta}_{40} = -4.44\text{ rad/s}$, puis freine jusqu'au repos à $\vartheta_{80} = 0.0001\text{ rad}$.

<!--en:db3d3971-->
::: {.slide title="L'iLQR découvre un pompage d'énergie multi-phases (suite)"}

<!--en:87b66eb8-2-->
[Redressement non linéaire depuis la position basse]{.kicker}

<!--en:53bae74d-->
La trajectoire de redressement tous les 10 pas, de la position initiale pendante jusqu'à l'état vertical stabilisé :

<!--en:f5f1f813-->
::: {.slide title="Boucle ouverte, TV-LQR et MPC à horizon glissant"}

<!--en:845a98a8-->
[Des plans de trajectoire à la commande en boucle fermée]{.kicker}

<!--en:f72870f8-->
1. **Boucle ouverte ($u_t = \bar{u}_t$) :** applique des couples précalculés sans observer l'état $\mathbf{x}_t$ ; le moindre choc fait retomber le point selle supérieur instable.

<!--en:90d2aeaa-->
2. **TV-LQR ($v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$) :** entoure le chemin d'un tube de rétroaction linéaire locale sans coût de calcul en ligne, mais échoue en cas d'expulsion hors du tube.

<!--en:11787734-->
3. **MPC à horizon glissant :** résout à nouveau l'iLQR depuis l'état mesuré $\mathbf{x}_t$ à chaque pas, initialisé à chaud par le plan décalé, applique $u_{t|t}^*$ et replanifie en $t+1$. Si le plan initialisé à chaud manque le sommet, elle planifie un nouveau redressement sur 60 pas.

<!--en:14f9d41a-->
::: {.slide title="Rejet de perturbation sous une impulsion à t = 45" layout="tight"}

<!--en:16d9137a-->
[Tester la boucle ouverte, le TV-LQR et la MPC]{.kicker}

<!--en:44b82a94-->
Appliquer un choc externe de vitesse angulaire $\Delta\dot{\vartheta} \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ au pas $t = 45$ (juste lorsque le pendule remonte vers le bassin de capture) départage nettement les trois régulateurs :

<!--en:6990b962-->
::: {.slide title="Rejet de perturbation sous une impulsion à t = 45 (suite)" layout="tall-output"}

<!--en:16d9137a-2-->
[Tester la boucle ouverte, le TV-LQR et la MPC]{.kicker}

<!--en:8097d6eb-->
Angle final et retour de chaque régulateur pour chaque niveau de choc :

<!--en:38c7aac4-->
::: {.slide title="Portraits de phase et récupération après de forts chocs"}

<!--en:caa4028d-->
[Pourquoi la replanification en ligne est essentielle]{.kicker}

<!--en:1c64d539-->
La comparaison des trois panneaux ci-dessous montre comment s'articulent LQR local, optimisation de trajectoires et replanification à horizon glissant :

<!--en:b7118125-->
- **Choc modéré ($\Delta\dot{\vartheta} = +0.5$) :** la boucle ouverte retombe ($\vartheta_{120} = -2.94$), tandis que le TV-LQR et la MPC absorbent la perturbation à l'intérieur du tube linéaire ($\vartheta_{120} = 0.000$).

<!--en:4cb7cdc2-->
- **Choc fort ($\Delta\dot{\vartheta} = +2.2$) :** stoppe la remontée ; le TV-LQR sature sa rétroaction linéaire autour de l'ancien plan et échoue ($\vartheta_{120} = +1.96$), tandis que **la MPC constate que son plan initialisé à chaud manque le sommet, réamorce un nouveau redressement et rétablit $\vartheta_{120} = 0.000$**.

<!--en:6f19a7bd-->
::: {.slide title="Commande optimale classique et apprentissage par renforcement"}

<!--en:92be91c3-->
[Dictionnaire unificateur entre les deux communautés]{.kicker}

<!--en:933f09ed-->
- **Variables et objectif :** la commande optimale minimise le coût cumulé $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ sur $(\mathbf{x}_t, \mathbf{u}_t) \in \mathbb{R}^d \times \mathbb{R}^m$ ; l'apprentissage par renforcement maximise le retour actualisé $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$.

<!--en:726d12c5-->
- **Mises à jour :** la récurrence de Riccati sur $\mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ reflète l'opérateur de Bellman $\mathcal{T}$ sur $V(s), Q(s, a)$.

<!--en:49549736-->
- **Physique inconnue :** l'identification de systèmes couplée à la MPC mène directement au RL à base de modèle (§{sec_model_based}) et aux gradients de politique sans modèle (§{sec_policygradient}).

<!--en:46bca58d-->
::: {.slide title="Vérification des acquis : LQR, iLQR et MPC"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:b28f9f39-->
Vérifier la maîtrise des mises à jour de Riccati, de la saturation du couple et de la commande à horizon glissant :

<!--en:799e1572-->
1. **Dimensionnalité de Riccati :** pour un robot humanoïde de dimension d'état $d = 36$, combien d'éléments exigerait une grille grossière à $10$ intervalles par axe, comparée à la matrice symétrique de Riccati $\mathbf{P}_t$ ?

<!--en:8b11b9a3-->
2. **Équivalence à la certitude :** si des rafales de vent gaussiennes centrées $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ perturbent le double intégrateur linéaire $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$, comment évolue le gain optimal de rétroaction $\mathbf{K}_t$ ?

<!--en:7699d875-->
3. **TV-LQR face à la MPC :** pourquoi le TV-LQR s'est-il rétabli après l'impulsion de $+0.5\text{ rad/s}$ à $t = 45$ mais a-t-il complètement échoué sous l'impulsion de $+2.2\text{ rad/s}$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:be245716-->
1. Une grille à 10 intervalles par axe requiert $10^{36}$ cellules, tandis que $\mathbf{P}_t \in \mathbb{R}^{36 \times 36}$ ne compte que $d(d+1)/2 = 36 \times 37 / 2 = 666$ coefficients indépendants.

<!--en:3b675c10-->
2. $\mathbf{K}_t$ ne change pas du tout. Dans $\mathbb{E}[(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})^\top\mathbf{P}_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})]$, le terme croisé linéaire en $\mathbf{w}$ s'annule et $\mathbb{E}[\mathbf{w}^\top\mathbf{P}_{t+1}\mathbf{w}] = \textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ n'ajoute qu'une constante indépendante de $\mathbf{u}$.

<!--en:3e196cab-->
3. L'impulsion de $+0.5\text{ rad/s}$ a maintenu la tige dans le tube linéaire local autour de la trajectoire nominale, tandis que $+2.2\text{ rad/s}$ l'a renvoyée vers le bas, où le couple sature et où un tout nouveau pompage d'énergie multi-oscillations (replanifié par la MPC) devient indispensable.

<!--en:bf971734-->
::: {.slide title="Résumé : méthodes classiques de commande optimale"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:a026a255-->
| Méthode | Modèle de dynamique et de coût | Forme de la politique et capacités |

<!--en:44776645-->
| **LQR à horizon fini ou infini** | Linéaire $\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$, quadratique $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$ | Rétroaction linéaire exacte $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ par récurrence de Riccati rétrograde |

<!--en:2f6b126b-->
| **LQR local à l'équilibre** | Linéarisation par matrice jacobienne $(\mathbf{A}, \mathbf{B})$ au point fixe $(\mathbf{x}^*, u^*)$ | Stabilise localement les équilibres instables dans les limites de saturation des actionneurs |

<!--en:7c20eacc-->
| **LQR itératif (iLQR)** | Matrices jacobiennes instationnaires $(\mathbf{A}_t, \mathbf{B}_t)$ le long d'une trajectoire nominale | Découvre des trajectoires non linéaires à plusieurs balancements par passe arrière de Riccati et recherche linéaire |

<!--en:405cc2b2-->
| **Poursuite TV-LQR** | Tube linéaire de perturbation autour de $(\bar{\mathbf{x}}_t, \bar{v}_t)$ | Rétroaction en boucle fermée $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$ pour de petites perturbations |

<!--en:43d673c8-->
| **MPC à horizon glissant** | Résout en ligne l'optimisation à horizon fini depuis $\mathbf{x}_t$ | Récupération globale en boucle fermée ; planifie un nouveau redressement après de forts chocs |
