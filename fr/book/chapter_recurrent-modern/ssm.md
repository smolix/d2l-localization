<!--en:e79c11de-->
# Modèles à espace d'états

<!--en:2ee9485f-->
Combien de temps une mémoire doit-elle durer ? Le sujet grammatical d'une phrase importe sur quelques mots, le thème d'un paragraphe sur quelques centaines, et l'identité d'un personnage de roman tout au long d'un livre entier. En principe, le minGRU de la :numref:`sec_linear-recurrence` peut apprendre n'importe laquelle de ces échelles de temps, mais ses portes débutent au voisinage de $\sigma(0) = 1/2$ (soit une demi-vie d'un seul pas). Conserver un symbole sur 1000 pas exige une décroissance proche de $0.999$ (demi-vie de 693 pas), et un gradient rétropropagé sur 1000 pas à travers des décroissances initiales de $1/2$ est contracté d'un facteur $2^{-1000}$, ce qui subit un soupassement vers zéro en simple précision. Une initialisation uniforme des portes ne dote pas non plus chaque canal d'une banque diversifiée d'échelles de temps dès le départ.

<!--en:74f4035f-->
Les systèmes dynamiques en temps continu offrent une paramétrisation naturelle de la décroissance à échelles de temps multiples. Un *modèle à espace d'états* (state space model, SSM) traite la mémoire de chaque canal comme une banque d'équations différentielles linéaires en temps continu dotées de taux de décroissance distincts, échantillonnée avec une taille de pas discrète $\Delta$. La discrétisation du système produit une récurrence linéaire dont la décroissance par pas est fixée par le produit d'un taux d'état et d'une taille de pas par canal, ce qui nous permet d'initialiser un large spectre de demi-vies avant même le début de l'entraînement, d'attribuer simultanément $N$ échelles de temps à chaque canal et d'évaluer une dynamique invariante dans le temps en parallèle sous forme de convolution causale par FFT. Dans ce qui suit, nous établissons la discrétisation exacte par bloqueur d'ordre zéro, implémentons la couche diagonale S4D proposée par :citet:`Gu.Gupta.Goel.Re.2022`, et testons sur une tâche de rappel différé à 1000 pas si l'initialisation à échelles de temps multiples constitue l'ingrédient clé de la mémoire à longue portée.

<!--en:3e48283b-->
## Du temps continu à la récurrence

<!--en:527c09ea-->
### Dynamique en temps continu

<!--en:e642048b-->
Partons d'un état scalaire $h(t)$ qui décroît au taux $\lambda$ tout en étant piloté par un signal d'entrée $x(t)$ :

<!--en:6c79490d-->
Lorsque $x(t) = 0$, la solution s'écrit $h(t) = e^{\lambda t} h(0)$. La stabilité impose $\lambda < 0$, de sorte que $h(t)$ décroît exponentiellement (en $\lambda = -1$, une fraction $e^{-1} \approx 0.37$ subsiste après une unité de temps continu), tandis que pour $\lambda > 0$ l'état croît sans borne. Point essentiel, $\lambda$ est un taux de décroissance *par unité de temps*, et non par pas de jeton.

<!--en:99e10c8a-->
Un *modèle à espace d'états* (SSM) généralise l':eqref:`eq_ssm_scalar` à un vecteur d'état de dimension $N$, $\mathbf{h}(t) \in \mathbb{R}^N$, piloté par une entrée scalaire $x(t)$ et projeté sur une sortie scalaire $y(t)$ :

<!--en:f3fe1487-->
où $\mathbf{B} \in \mathbb{R}^N$ projette l'entrée dans l'état, la *matrice d'état* $\mathbf{A} \in \mathbb{R}^{N \times N}$ gouverne l'évolution de l'état, $\mathbf{C} \in \mathbb{R}^{1 \times N}$ en assure la lecture, et $D \in \mathbb{R}$ est une connexion de saut directe.

<!--en:2ff4dddd-->
Nous imposons à $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ d'être diagonale, ce qui ramène l':eqref:`eq_ssm_cont` à $N$ copies indépendantes de l':eqref:`eq_ssm_scalar` évoluant aux taux $\lambda_1, \ldots, \lambda_N$ et combinées linéairement par $\mathbf{C}$. Tandis qu'une matrice $\mathbf{A}$ dense coûte $O(N^2)$ par pas et $O(N^3)$ par opération de fusion dans un balayage associatif, une matrice $\mathbf{A}$ diagonale ne coûte que $O(N)$ opérations scalaires. Sur le corps des nombres complexes, presque toute matrice est diagonalisable et $\mathbf{B}, \mathbf{C}$ absorbent le changement de base des vecteurs propres, si bien que la structure diagonale ne sacrifie pratiquement aucun pouvoir d'expression :cite:`Gu.Gupta.Goel.Re.2022`. Retenir des taux *réels* $\lambda_n < 0$ abandonne les modes oscillants ($\lambda = -\alpha + i\omega$, explorés dans les exercices) en échange d'une arithmétique purement réelle.

<!--en:53018e88-->
Une couche SSM traite une séquence d'entrée de dimension $d$ en exécutant indépendamment un tel système à $N$ états par coordonnée (appelée *canal*), ce qui donne un état total de couche comportant $d \times N$ nombres, soit $N$ fois plus qu'un minGRU de largeur $d$.

<!--en:4dd71554-->
### Discrétisation

<!--en:964492d5-->
Pour appliquer l':eqref:`eq_ssm_cont` à une séquence discrète de jetons, nous échantillonnons le système à des intervalles de taille de pas $\Delta$, de sorte que le pas $t$ corresponde à l'instant continu $t\Delta$. Maintenir l'entrée constante égale à $x_t$ sur l'intervalle $((t-1)\Delta, t\Delta]$ (l'hypothèse du *bloqueur d'ordre zéro*, zero-order hold ou ZOH) permet d'intégrer exactement l':eqref:`eq_ssm_scalar`. Comme $\frac{\textrm{d}}{\textrm{d}t}(h + x_t/\lambda) = \lambda(h + x_t/\lambda)$, l'état translaté $h + x_t/\lambda$ décroît d'un facteur $e^{\Delta\lambda}$ sur un pas : $h_t + x_t/\lambda = e^{\Delta\lambda}(h_{t-1} + x_t/\lambda)$. En réarrangeant les termes, nous obtenons la récurrence linéaire discrète exacte :

<!--en:7e0658bd-->
Lorsque $\lambda = -1$, on a $\bar{b} = 1 - \bar{a}$, si bien que l':eqref:`eq_zoh` devient la combinaison convexe $h_t = \bar{a}\, h_{t-1} + (1 - \bar{a})\, x_t$, identique à la mise à jour minimale du GRU (:numref:`subsec_mingru`) où $\bar{a} = e^{-\Delta}$ joue le rôle de porte de mise à jour. La taille du pas $\Delta$ contrôle directement la portée de la mémoire : en $\lambda = -1$, $\Delta = 0.01$ donne $\bar{a} = 0.990$ (demi-vie de 69 pas), $\Delta = 0.1$ donne $\bar{a} = 0.905$ (demi-vie de 7 pas) et $\Delta = 1$ donne $\bar{a} = 0.37$.

<!--en:3b561892-->
Paramétrer $\lambda = -e^\theta < 0$ et $\Delta > 0$ garantit $\bar{a} = e^{\Delta\lambda} \in (0, 1)$, tout comme une porte sigmoïde. La nouveauté réside dans la structure factorisée de la demi-vie $\ln 2 / (\Delta|\lambda|)$ (:numref:`fig_ssm_discretization`) : les $N$ taux $\lambda_1, \ldots, \lambda_N$ répartissent les états d'un canal sur des échelles de temps relatives distinctes, tandis que l'unique taille de pas $\Delta$ du canal dilate ou comprime simultanément l'ensemble des $N$ échelles de temps.

<!--en:ef08f5bb-->
![Le bloqueur d'ordre zéro transforme un taux réel $\lambda < 0$ en une décroissance par pas $\bar{a} = e^{-\Delta|\lambda|}$, qui ne dépend que du produit $\Delta|\lambda|$. Les étiquettes indiquent la demi-vie en nombre de pas, $\ln 2 / (\Delta|\lambda|)$. La bande grisée représente la plage couverte par l'initialisation S4D, pour $\Delta$ compris entre 0,001 et 0,1 et $|\lambda|$ compris entre 1 et 16.](../img/mdl-modernrnn-discretization.svg)

<!--en:a8e4daf6-->
Pour une matrice $\mathbf{A}$ diagonale, la discrétisation ZOH s'applique élément par élément : $\bar{a}_n = e^{\Delta \lambda_n}$ et $\bar{b}_n = (e^{\Delta \lambda_n} - 1) b_n / \lambda_n$ (calculé via `expm1` afin d'éviter toute annulation catastrophique lorsque $\Delta\lambda_n$ est petit ; pour l'exponentielle matricielle dense $\bar{\mathbf{A}} = e^{\Delta\mathbf{A}}$, voir la :numref:`subsec_mdl-ode-driven-linear`).

<!--en:775ff312-->
La variante réelle de S4D initialise $\lambda_n = -n$ pour $n = 1, \ldots, N$ (la diagonale de la matrice de projection de Legendre HiPPO :cite:`Gu.Dao.Ermon.ea.2020`) et tire la taille de pas $\Delta$ de chaque canal selon une loi log-uniforme sur $[0.001, 0.1]$. Avec $N = 16$, les demi-vies initiales s'étendent de moins d'un demi-pas ($\Delta = 0.1, \lambda = -16$) jusqu'à 693 pas ($\Delta = 0.001, \lambda = -1$), couvrant la bande grisée de la :numref:`fig_ssm_discretization` avant même le moindre pas de gradient.

<!--en:cce5006f-->
### La forme convolutive

<!--en:b85c3a7c-->
Lorsque $\bar{a}_n$, $\bar{b}_n$ et $\mathbf{C}$ ne varient pas avec la position de jeton $t$, le système est *linéaire invariant dans le temps* (LTI). Dérouler l':eqref:`eq_zoh` à partir de $\mathbf{h}_0 = \mathbf{0}$ montre que l'état $n$ accumule $\sum_{k \ge 0} \bar{a}_n^k \bar{b}_n x_{t-k}$, et que la lecture $\mathbf{C}$ somme les $N$ états en une unique *convolution causale* :

<!--en:119e6caa-->
La réponse impulsionnelle $\mathbf{K} = (K_0, K_1, \ldots)$ de chaque canal est une combinaison linéaire de $N$ exponentielles décroissantes. Un SSM invariant dans le temps admet par conséquent trois représentations équivalentes (:numref:`fig_ssm_views`) :

<!--en:bed05dd0-->
1. **EDO en temps continu**, où les paramètres spécifient les taux et les tailles de pas ;

<!--en:1fc07a07-->
2. **Récurrence discrète**, utilisée lors de la génération autorégressive en temps et en état $O(1)$ par jeton ;

<!--en:51f52739-->
3. **Convolution causale**, évaluée simultanément sur les $T$ positions d'entraînement en $O(T \log T)$ opérations grâce à la transformée de Fourier rapide (FFT). S4 :cite:`Gu.Goel.Re.2022` s'est appuyé sur cette représentation convolutive pour résoudre le banc d'essai Path-X de 16 384 pas. Notons que la forme convolutive requiert une dynamique invariante dans le temps, tandis que le balayage parallèle de la :numref:`sec_linear-recurrence` fonctionne même lorsque les décroissances varient à chaque jeton.

<!--en:615bdadf-->
![Trois formes d'un même modèle à espace d'états. À gauche : l'état en temps continu répond à une impulsion d'entrée. Au milieu : le système discrétisé est une récurrence linéaire, à raison d'un pas par jeton. À droite : une fois déroulé, ce même système est une convolution causale dont le noyau est la réponse à une impulsion unique.](../img/mdl-modernrnn-ssm-views.svg)

<!--en:fce48777-->
### Échelles de temps et noyaux appris

<!--en:f87a2adf-->
Qu'apporte un SSM diagonal à plusieurs états au-delà d'un simple réglage des biais initiaux d'un minGRU sur les décroissances de S4D ? Premièrement, l'unique taille de pas $\Delta$ par canal met simultanément à l'échelle les $N$ constantes de temps, propriété que la :numref:`sec_mamba` rendra dépendante de l'entrée. Deuxièmement, combiner $N$ états au moyen de la lecture $\mathbf{C}$ permet à chaque canal de façonner un noyau de convolution $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$ qui est une somme de $N$ exponentielles plutôt qu'une unique décroissance monotone.

<!--en:cb864c26-->
Avec quelle précision $N$ exponentielles réelles peuvent-elles approcher un noyau à retard non monotone ? Supposons qu'un canal doive lire l'entrée située 20 pas en arrière : soit un pic étroit ($K_{20} = 1$, zéro ailleurs), soit une bosse gaussienne lisse centrée autour du décalage 20. Un état unique ($N = 1$) culmine toujours au décalage $0$. Ci-dessous, nous ajustons par moindres carrés les poids de lecture $\mathbf{c}$ de $N \in \{1, 4, 16\}$ états (aux taux S4D $\lambda_n = -n$ et à $\Delta = 0.05$ fixe) et examinons à la fois l'erreur résiduelle relative $\|\mathbf{K} - \textrm{target}\| / \|\textrm{target}\|$ et l'amplitude des poids de lecture requis $|\mathbf{c}|_\infty$.

<!--en:6c5e8e17-->
Pour $N = 1$, le noyau culmine au décalage 0 et manque les deux cibles. Pour $N = 16$, le sommet se déplace au décalage 20 et ajuste la bosse lisse avec une erreur relative de 0,03 tandis que le pic étroit reste mal approché (erreur de 0,89). Observons toutefois `|c|` : obtenir un tel ajustement avec des exponentielles réelles exige des poids de lecture de l'ordre de $10^{11}$ de signes alternés qui se compensent presque exactement, car les exponentielles réelles $e^{-n\Delta k}$ forment une base très mal conditionnée. La descente de gradient partant de poids d'ordre un ne peut pas atteindre une telle compensation, si bien que les noyaux des SSM à valeurs réelles demeurent de larges moyennes sur des fenêtres temporelles (alors que des taux complexes oscillants $\lambda = -\alpha + i\omega$ fournissent une base orthogonale de type Fourier ; voir l'exercice 3).

<!--en:8b3a515e-->
## Une couche à espace d'états diagonale

<!--en:8533ca20-->
### La couche S4D

<!--en:68f9d1f9-->
La couche `S4D` maintient $N$ états réels pour chacun de ses $d$ canaux. Elle paramètre les taux sous la forme $\lambda_n = -e^{\theta_n} < 0$ (`log_neg_rate`) et les tailles de pas via `log_dt`, fixe $\mathbf{B} = \mathbf{1}$ (puisque seul le produit $b_n c_n$ intervient dans l':eqref:`eq_ssm_kernel` et que $\mathbf{C}$ est appris), et calcule $(\bar{\mathbf{a}}, \bar{\mathbf{b}})$ dans `discretize` selon l':eqref:`eq_zoh`.

<!--en:25cd3c62-->
Pendant l'entraînement, la passe avant construit le noyau de longueur $T$ de l':eqref:`eq_ssm_kernel` pour chaque canal et effectue la convolution causale au moyen d'une FFT de longueur $2T$ avec remplissage par des zéros (afin d'empêcher tout repliement circulaire).

<!--en:e7479483-->
Lors de la génération autorégressive, `step` fait progresser l'état récurrent de taille $d \times N$ d'un jeton en temps $O(dN)$ et à mémoire constante.

<!--en:457429a8-->
Vérifions que la convolution par FFT, le balayage parallèle `linear_scan` et l'évaluation séquentielle par `step` concordent à la tolérance de la virgule flottante en simple précision près.

<!--en:452fa502-->
Les trois représentations concordent à $\sim 10^{-7}$ près. Remarquez que pour des couches LTI, la convolution par FFT évite de matérialiser le tenseur d'état intermédiaire à quatre dimensions $(B, T, d, N)$ sur le lot, n'exigeant que les puissances du noyau de forme $(d, N, T)$.

<!--en:9ba405fa-->
### Rappel à longue portée

<!--en:f96efe62-->
Afin de tester si les échelles de temps initiales gouvernent la mémoire à longue portée, nous revenons au banc d'essai de rappel différé de la :numref:`sec_lstm` pour des délais de $T = 100$ et $T = 1{,}000$ pas, en utilisant des jetons de bourrage vides identiques (`blank_fillers=True`) de façon que la tâche évalue la durée pure de rétention plutôt que le filtrage fondé sur le contenu (:numref:`sec_mamba`).

<!--en:574f60f4-->
Nous comparons quatre configurations qui croisent le choix de la couche avec ses échelles de temps initiales (:numref:`fig_ssm-recall-design`) :

<!--en:d46724b2-->
1. **`minGRU` par défaut**, dont les portes débutent au voisinage de $1/2$ ;

<!--en:f95d7602-->
2. **`S4D` par défaut** ($d = 64, N = 16$, $\Delta \in [0.001, 0.1]$, demi-vies allant jusqu'à 693 pas) ;

<!--en:7a3b1b74-->
3. **`S4D, short timescales`**, initialisé avec $\Delta \in [0.1, 1.0]$ de sorte qu'aucune demi-vie initiale ne dépasse 7 pas ;

<!--en:eecfeee3-->
4. **`minGRU, S4D timescales`**, dont les biais de porte de mise à jour sont initialisés via `init_timescales` de façon que $\sigma(b) = e^{-\Delta}$ avec $\Delta \in [0.001, 0.1]$ ($b = -\log(e^\Delta - 1)$), s'alignant ainsi sur l'état le plus lent de chaque canal de S4D.

<!--en:5fe7d3d1-->
![Les quatre configurations de l'expérience de rappel à longue portée : deux couches (minGRU et S4D), chacune dotée d'échelles de temps initiales courtes ou longues. Chaque case indique la demi-vie la plus lente à l'initialisation et la fraction d'une valeur stockée que cet état le plus lent conserve encore après le délai de 1000 pas. Si les échelles de temps décident du résultat, les colonnes différeront ; si c'est la couche, ce seront les lignes.](../img/mdl-modernrnn-recall-grid.svg)

<!--en:0ccbeca0-->
Nous entraînons deux graines aléatoires de chaque modèle à l'aide de `d2l.train_delayed_recall` (1500 pas d'Adam au taux d'apprentissage de $3 \times 10^{-3}$) et affichons également la demi-vie la plus lente $\ln 2 / \min_{d,n}(\Delta|\lambda_n|)$ après entraînement pour les deux variantes de S4D.

<!--en:c35c7df7-->
Le résultat suit les échelles de temps initiales plutôt que la classe de couche : en $T = 1{,}000$, tant `S4D` que `minGRU, S4D timescales` atteignent une exactitude de 100 % sur toutes les exécutions, tandis que `minGRU` par défaut et `S4D, short timescales` restent bloqués au niveau du hasard ($0.12$). Remarquez pourquoi `S4D, short timescales` réussit malgré tout en $T = 100$ : bien que sa demi-vie initiale la plus lente ne soit que de 7 pas, l'atténuation sur 99 pas vaut $e^{-0.1 \times 99} \approx 5 \times 10^{-5}$, ce qui demeure au-dessus de la précision float32 et fournit un signal de gradient suffisant pour qu'Adam étire la demi-vie la plus lente jusqu'à 100–200 pas. Sur 999 pas, en revanche, $e^{-100} \approx 10^{-44}$ s'évanouit sous la précision machine, laissant la demi-vie la plus lente figée au voisinage de 7 pas.

<!--en:d5817aad-->
Une dynamique invariante dans le temps souffre néanmoins d'un angle mort fondamental : chaque jeton situé au décalage $k$ reçoit exactement le même poids $K_k$, qu'il s'agisse d'un symbole crucial ou d'un bourrage non informatif. Dans la :numref:`sec_mamba`, nous combinons la banque d'états multi-échelles de S4D avec une sélection dépendant de l'entrée en laissant chaque jeton choisir sa propre taille de pas $\Delta_t$.

<!--en:30ac03ff-->
## Résumé

<!--en:d59e130a-->
La discrétisation d'un modèle à espace d'états diagonal en temps continu $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ aux taux $\lambda_n < 0$ sous bloqueur d'ordre zéro avec une taille de pas $\Delta$ produit une récurrence linéaire dotée des décroissances $\bar{a}_n = e^{\Delta\lambda_n}$ et des demi-vies $\ln 2 / (\Delta|\lambda_n|)$. Initialiser $\lambda_n = -n$ et tirer $\Delta$ selon une loi log-uniforme sur $[0.001, 0.1]$ dote chaque canal de `S4D` de $N$ états à décroissance exponentielle dont les demi-vies s'étendent de moins de 1 pas à près de 700 pas. Ses paramètres étant invariants dans le temps, `S4D` s'évalue de manière équivalente comme une récurrence à état en $O(1)$ lors de l'inférence ou comme une convolution causale par FFT pendant l'entraînement. Sur le rappel différé à 1000 pas, démarrer avec des décroissances à longues échelles de temps (que ce soit dans `S4D` ou en les transférant aux biais des portes de `minGRU`) constitue le facteur décisif qui rend l'apprentissage possible, même si une dynamique fixe demeure incapable d'ignorer sélectivement les entrées non pertinentes.

<!--en:2294243a-->
## Exercices

<!--en:92b9e130-->
1. [code] **Schémas de discrétisation.** Le bloqueur d'ordre zéro n'est qu'une des façons de transformer l':eqref:`eq_ssm_scalar` en une récurrence. Le schéma d'Euler explicite utilise $\bar{a} = 1 + \Delta\lambda$, le schéma d'Euler implicite $\bar{a} = 1/(1 - \Delta\lambda)$ et le schéma bilinéaire $\bar{a} = (1 +
   \Delta\lambda/2)/(1 - \Delta\lambda/2)$ (la :numref:`sec_mdl-stiffness-implicit` étudie les deux schémas d'Euler comme solveurs d'équations différentielles).
    1. Pour chaque schéma, déterminez les tailles de pas $\Delta$ pour lesquelles tout $\lambda < 0$ vérifie $|\bar{a}| < 1$. Quel schéma peut rendre instable un système continu stable ?
    1. Montrez que le schéma d'Euler implicite avec $\lambda = -1$ donne la mise à jour $h_t =
       z h_{t-1} + (1 - z) x_t$ avec $z = \sigma(-\log\Delta)$, soit la combinaison convexe d'un GRU dont la porte de mise à jour a pour pré-activation l'opposé du logarithme de la taille du pas.
    1. Simulez la réponse de chaque schéma à un échelon unitaire en entrée pour $\lambda = -1$ et $\Delta \in \{0.1, 1, 3\}$, puis comparez avec la solution exacte $1 - e^{-t}$.

<!--en:215647ef-->
1. [code] **Retards et noyaux.** Utilisez `fit_kernel` pour étudier quelles mémoires $N$ exponentielles réelles peuvent représenter.
    1. Ajustez un pic unitaire aux retards 5, 20 et 50 avec $N = 16$ états et $\Delta = 0.05$. Comment l'erreur évolue-t-elle avec le retard ? Reliez votre réponse aux demi-vies de l'état le plus lent et de l'état le plus rapide.
    1. Ajustez le pic au retard 20 pour des tailles de pas $\Delta$ comprises entre 0,01 et 0,2. Quelle valeur de $\Delta$ donne le meilleur ajustement ? Qu'est-ce que cela suggère sur la manière dont un S4D entraîné devrait fixer la taille de pas d'un canal ayant besoin d'une mémoire d'une portée donnée ?
    1. Ajustez $\mathbf{c}$ par descente de gradient à partir de zéro (Adam, quelques milliers de pas) au lieu des moindres carrés. Jusqu'à quel point vous approchez-vous de l'erreur des moindres carrés pour la bosse et pour le pic ? Que prédisent les poids obtenus par moindres carrés ?

<!--en:f62ddc7b-->
1. [code] **Taux complexes.** Un état doté du taux complexe $\lambda =
   -\alpha + i\omega$, avec $\alpha > 0$, décroît tout en tournant.
    1. Montrez que le bloqueur d'ordre zéro donne $\bar{a} = e^{-\alpha\Delta}
       e^{i\omega\Delta}$, et que deux états aux taux, poids d'entrée et poids de lecture conjugués produisent un noyau réel $K_k = r\,
       e^{-\alpha\Delta k} \cos(\omega\Delta k + \varphi)$ pour un certain $r \ge 0$ et une phase $\varphi$. Combien de paramètres réels possède une telle paire, et combien en possède une paire d'états réels ?
    1. Quels noyaux de telles paires peuvent-elles représenter que des taux réels ne peuvent pas reproduire ? Pensez à une entrée qui se répète avec une période fixe.
    1. Modifiez `fit_kernel` afin d'utiliser les taux complexes $\lambda_m = -1/2 + i\pi
       m$ pour $m = 0, \ldots, N-1$ (l'initialisation S4D-Lin proposée par :citet:`Gu.Gupta.Goel.Re.2022`) et d'ajuster la partie réelle du noyau. Pour le pic au retard 20, comparez l'erreur et l'amplitude des poids avec l'ajustement obtenu pour des taux réels, puis expliquez la différence.

<!--en:f23f14ba-->
1. [code] **Convolution par FFT.** La passe avant de `S4D` complète la séquence et le noyau par des zéros jusqu'à la longueur $2T$ avant la FFT.
    1. Supprimez ce remplissage afin que la FFT soit de longueur $T$, et comparez les sorties avec celles de `step`. Quelles sorties sont erronées, et qu'est-ce qui leur a été ajouté ?
    1. Quelle est la plus petite longueur après remplissage qui fournit la convolution causale exacte ? Pourquoi les implémentations l'arrondissent-elles souvent à la puissance de deux supérieure ?

<!--en:bb1cffb5-->
[Discussions](https://d2l.discourse.group/t/36781)

<!--en:7e974109-->
Modèles à espace d'états structurés (S4D)<br>**dynamique en temps continu · discrétisation par bloqueur d'ordre zéro · trinité EDO–récurrence–convolution · initialisation à échelles de temps multiples**

<!--en:7707b282-->
::: {.slide title="Pourquoi une mémoire multi-échelles exige des décroissances structurées"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:c5811638-->
- **Trois ordres de grandeur :** le langage couvre la syntaxe sur 10 jetons, le thème d'un paragraphe sur 200 jetons et la persistance d'entités sur 1000 jetons et plus.

<!--en:a8b45d49-->
- **Soupassement à biais nul :** des portes initialisées à $\sigma(0) = 0.5$ atténuent un signal sur 1000 pas d'un facteur $2^{-1000} = 0$ en `float32`.

<!--en:2b72389f-->
- **Banque d'états structurée :** les SSM en temps continu dotent chaque canal de $N$ taux de décroissance $\lambda_n = -n$, mis à l'échelle par une taille de pas log-uniforme $\Delta$.

<!--en:18322994-->
::: {.slide title="Modèles à espace d'états linéaires en temps continu (vue EDO)"}

<!--en:921fe6a0-->
[Dynamique en temps continu]{.kicker}

<!--en:99303edb-->
- **Stabilité exponentielle :** des parties réelles strictement négatives $\textrm{Re}(\lambda_n) < 0$ garantissent que les solutions homogènes $e^{\lambda_n t}$ décroissent régulièrement sans exploser.

<!--en:a4bb8231-->
- **Quatre opérateurs :** vecteur d'écriture $\mathbf{B}$, matrice d'évolution d'état $\mathbf{A} \in \mathbb{C}^{N \times N}$, lecture $\mathbf{C}$ et saut direct $D$.

<!--en:6b9a2f12-->
::: {.slide title="Matrices d'état diagonales : N intégrateurs à fuite par canal"}

<!--en:c7674127-->
[Structure diagonale]{.kicker}

<!--en:2bdd717c-->
- **Banque découplée en $O(N)$ :** une matrice diagonale $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ transforme une EDO matricielle en $O(N^2)$ en $N$ intégrateurs scalaires à fuite parallèles par canal (état total de taille $d \times N$).

<!--en:3eecd81a-->
- **Diagonale réelle ou complexe :** des taux réels $\lambda_n = -e^{\theta_n}$ produisent des fenêtres de décroissance lisses ; des taux complexes ajoutent des oscillations.

<!--en:6d2b3497-->
::: {.slide title="Discrétisation exacte par bloqueur d'ordre zéro (ZOH)"}

<!--en:9fe1a3e7-->
[Du continu au discret]{.kicker}

<!--en:18a871ee-->
- **Bloqueur d'ordre zéro :** maintenir $x(\tau) \equiv x_t$ constant sur $((t-1)\Delta, t\Delta]$ permet d'intégrer l'EDO linéaire sous forme analytique.

<!--en:dfa42e42-->
- **Stabilité numérique :** évaluer $\bar{b}$ via `expm1(dt * rate) / rate` pour éviter les pertes de chiffres significatifs lorsque $\Delta|\lambda| \ll 1$.

<!--en:d66403c7-->
::: {.slide title="La taille du pas Δ agit comme porte de dilatation temporelle"}

<!--en:ab5225f7-->
[Taille du pas et porte de mise à jour]{.kicker}

<!--en:6daaceda-->
- **Combinaison convexe exacte ($\lambda = -1$) :** la discrétisation ZOH coïncide avec la mise à jour GRU/`minGRU` munie de la porte de rétention $\bar{a} = e^{-\Delta}$.

<!--en:5fbf05a1-->
- **Loi inverse des échelles de temps :** réduire $\Delta$ de $1.0$ à $0.001$ dilate la demi-vie discrète de la mémoire de $0.7$ à $693$ pas.

<!--en:ec27d088-->
::: {.slide title="Demi-vies factorisées et bande d'initialisation de S4D"}

<!--en:0fbf111a-->
[Initialisation à échelles de temps multiples]{.kicker}

<!--en:974aec87-->
- **Demi-vie factorisée :** avec $\lambda_n < 0$ et une taille de pas par canal $\Delta_c > 0$, l'état $(c, n)$ a pour demi-vie :
  $$\tau_{1/2}(c, n) = \frac{\ln 2}{\Delta_c\, |\lambda_n|}$$

<!--en:881bea9d-->
- **Initialisation S4D réelle :** fixe $\lambda_n = -n$ pour $n = 1, \ldots, 16$ (la diagonale de la matrice de Legendre HiPPO, Gu et al., 2020) et tire $\Delta_c$ selon une loi log-uniforme sur $[0.001, 0.1]$.

<!--en:46988ad1-->
- **Spectre au pas 0 :** les demi-vies initiales s'étendent de $\ln 2 / (0.1 \times 16) = \mathbf{0.43\text{ steps}}$ à $\ln 2 / (0.001 \times 1) = \mathbf{693\text{ steps}}$.

<!--en:ad169f10-->
::: {.slide title="La vue convolutive des SSM invariants dans le temps"}

<!--en:78aa2b6e-->
[Dualité LTI]{.kicker}

<!--en:affc721a-->
- **Filtre impulsionnel :** lorsque $(\bar{a}_n, \bar{b}_n, c_n)$ sont invariants dans le temps, dérouler la récurrence produit un filtre causal $\mathbf{K}$ de longueur $T$.

<!--en:c821ec5e-->
- **Entraînement FFT en $O(T \log T)$ :** un remplissage par des zéros de $\mathbf{X}$ et $\mathbf{K}$ jusqu'à la longueur $2T$ évalue les $T$ sorties en parallèle via `rfft` / `irfft`.

<!--en:a616463a-->
::: {.slide title="Un même système, trois vues : EDO, récurrence, convolution"}

<!--en:44822927-->
[La trinité des SSM]{.kicker}

<!--en:3511b1ee-->
| Représentation | Forme mathématique | Rôle principal en apprentissage profond |

<!--en:411a20aa-->
| **1. EDO en temps continu** | $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ | Initialisation raisonnée multi-échelles ($\lambda_n, \Delta$) et invariance à la résolution |

<!--en:07755cb0-->
| **2. Récurrence discrète** | $\mathbf{h}_t = \bar{\mathbf{a}} \odot \mathbf{h}_{t-1} + \bar{\mathbf{b}} x_t$ | Génération autorégressive rapide de jetons (`step`) à état en $O(1)$ et coût en $O(dN)$ |

<!--en:b43be6a6-->
| **3. Convolution causale** | $y = \mathbf{K} * x + D x$ | Entraînement parallèle LTI rapide en $O(Td\log T)$ par FFT de longueur $2T$ complétée de zéros |

<!--en:15d1b09d-->
::: {.slide title="Ce que N exponentielles réelles peuvent ou non approcher"}

<!--en:3f6a346f-->
[Expressivité et conditionnement du noyau]{.kicker}

<!--en:baa5f505-->
Une somme de $N$ exponentielles réelles monotones $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$ ($\lambda_n = -n, \Delta = 0.05$) peut-elle culminer au décalage $k = 20$ pour relire un jeton passé ? Ajustement par moindres carrés de $\mathbf{c} \in \mathbb{R}^N$ sur un **pic** étroit au décalage 20 et une **bosse gaussienne** lisse au décalage 20 :

<!--en:45106644-->
**Observons `bump |c|` ($\mathbf{8 \times 10^{10}}$) :** bien que $N = 16$ exponentielles réelles ajustent la bosse au décalage 20 au sens des moindres carrés (erreur de $0.03$), cela exige des poids de lecture d'amplitude $\sim 10^{11}$ aux signes alternés qui se compensent sur $10$ décimales.

<!--en:43f24a52-->
::: {.slide title="Écueil : mauvais conditionnement des bases d'exponentielles réelles"}

<!--en:482d49ef-->
[Pourquoi les SSM réels moyennent des fenêtres]{.kicker}

<!--en:7a421645-->
- **Mauvais conditionnement de Vandermonde :** les modes réels $e^{-n\Delta k}$ décroissent de façon monotone ; former une bosse différée en $k^*=20$ impose de soustraire des courbes quasi colinéaires avec $\|\mathbf{c}\|_\infty \sim 10^{11}$.

<!--en:24d6c5c2-->
- **Taux complexes conjugués (`S4D-Lin`) :** ajouter des parties imaginaires $\lambda_m = -1/2 \pm i\pi m$ engendre des cosinus amortis orthogonaux $e^{-\Delta k/2}\cos(\omega_m \Delta k)$ qui ajustent des pics différés avec des poids en $O(1)$.

<!--en:e3432875-->
::: {.slide title="Implémenter S4D : discrétisation, FFT et pas récurrent"}

<!--en:4b336367-->
[Architecture du code de S4D]{.kicker}

<!--en:1745f88b-->
`S4D` paramètre `log_neg_rate` ($\lambda_n = -e^{\theta_n} < 0$) et `log_dt` ($\Delta = e^\phi > 0$), fixe $\mathbf{B} = \mathbf{1}$ (puisque seul $b_n c_n$ intervient dans $K_k$), et prend en charge à la fois l'entraînement par FFT et la génération à état en $O(1)$ :

<!--en:24c722e9-->
- **Avantage mémoire lors de l'entraînement LTI :** le chemin FFT ne forme qu'une fois par lot le tenseur des puissances $(d, N, T)$ au lieu de matérialiser l'état 4D $(B, T, d, N)$ sur l'ensemble des séquences.

<!--en:1e976f6f-->
::: {.slide title="Équivalence numérique entre convolution, balayage et pas"}

<!--en:76eb996f-->
[Vérification de la couche S4D]{.kicker}

<!--en:15c10c38-->
Le module `S4D` stocke `log_neg_rate` ($\lambda_n = -e^{\theta_n} < 0$), `log_dt` ($\Delta = e^{\phi} > 0$), la lecture `C` et le saut `D` (en fixant $\mathbf{B} = \mathbf{1}$ puisque seul $b_n c_n$ entre dans $K_k$). Comparaison de `forward` par FFT, `linear_scan` et `step` jeton par jeton pour $T = 50$ :

<!--en:7342022b-->
Les trois algorithmes d'évaluation calculent exactement la même fonction mathématique aux erreurs d'arrondi `float32` près ($\sim 10^{-7}$).

<!--en:15881a62-->
::: {.slide title="Démêler échelles de temps et architecture sur le rappel"}

<!--en:5fc3bff8-->
[Protocole d'ablation contrôlée]{.kicker}

<!--en:04ba46d0-->
- **Matrice expérimentale 2×2 :** croise l'architecture (`minGRU` avec $N=1$ face à `S4D` avec $N=16$) et le spectre initial de demi-vies ($\le 7$ pas face à $693$ pas) sur le rappel différé ($T \in \{100, 1{,}000\}$).

<!--en:bda7ebd7-->
- **Transfert des échelles de temps S4D aux portes :** poser $b_c = -\log(e^{\Delta_c} - 1)$ aligne la porte initiale $\sigma(b_c) = e^{-\Delta_c}$ de `minGRU` sur l'horizon log-uniforme de S4D.

<!--en:27b81d22-->
::: {.slide title="Rappel différé à 1000 pas : les échelles initiales décident"}

<!--en:935fbeb2-->
[Résultats du rappel à longue portée]{.kicker}

<!--en:1b486384-->
Exactitude de test (hasard $= 0.125$) et demi-vie la plus lente après entraînement ($\ln 2 / \min(\Delta|\lambda_n|)$) sur deux graines en $T = 100$ et $T = 1{,}000$ :

<!--en:7ec9d66c-->
**Inversion des témoins :** en $T = 1{,}000$, `minGRU` initialisé avec les échelles de temps de S4D atteint **une exactitude de $1.00$**, tandis que `S4D` initialisé avec des échelles courtes ($\le 7$ pas) s'effondre à **$0.12$ (hasard)**.

<!--en:a5233211-->
::: {.slide title="Pourquoi une demi-vie initiale de 7 pas réussit à 100 et échoue à 1000"}

<!--en:48906f30-->
[Horizon du gradient en virgule flottante]{.kicker}

<!--en:56026645-->
Examinons attentivement les dernières lignes du tableau de sortie (`slowest half-life after training`) :

<!--en:f90ef5bc-->
- **En $T = 100$ (`S4D, short timescales` réussit) :** avec le taux initial le plus lent $\Delta|\lambda_1| = 0.1$, l'atténuation initiale du signal sur $99$ pas de bourrage vaut $e^{-0.1 \times 99} = e^{-9.9} \approx \mathbf{5 \times 10^{-5}}$. Comme $5 \times 10^{-5}$ reste bien supérieur à la précision `float32` ($\sim 10^{-7}$), Adam reçoit un gradient non nul et étire la demi-vie la plus lente de **$7$ pas à environ $100$–$200$ pas**.

<!--en:20ffc36d-->
- **En $T = 1{,}000$ (`S4D, short timescales` se fige) :** sur $999$ pas, l'atténuation initiale vaut $e^{-0.1 \times 999} \approx \mathbf{4 \times 10^{-44}}$, subissant un soupassement complet lors de l'accumulation du gradient en `float32`, si bien que la demi-vie la plus lente demeure figée à **$7$ pas**.

<!--en:f270d9d8-->
::: {.slide title="L'angle mort des modèles LTI : cécité au contenu"}

<!--en:3ad8870e-->
[Du régime LTI à la sélectivité]{.kicker}

<!--en:2a010b17-->
Pourquoi utiliser des *jetons de bourrage vides identiques* (`blank_fillers=True`) dans le test de rappel de S4D à $1{,}000$ pas ?

<!--en:1d3ffda7-->
- **Poids de décalage fixes :** dans une convolution invariante dans le temps $y_t = \sum_{k=0}^{t-1} K_k x_{t-k} + D x_t$, le poids $K_k$ dépend **uniquement de la distance $k$**, jamais du jeton $x_{t-k}$ lui-même.

<!--en:1fa20c86-->
- **Incapacité à ignorer un bourrage bruité ou des décalages variables :** si des jetons saillants apparaissent à des positions imprévisibles parmi des jetons de bourrage variés, tout filtre fixe $K_k$ mélange jetons cibles et bruit de bourrage selon des poids fixes.

<!--en:45663d15-->
**À suivre (§{sec_mamba} Modèles à espace d'états sélectifs) :** faire dépendre du jeton d'entrée $\mathbf{x}_t$ la taille du pas $\boldsymbol{\Delta}_t$, le vecteur d'écriture $\mathbf{B}_t$ et le vecteur de lecture $\mathbf{C}_t$, en associant la banque d'états multi-échelles de S4D au filtrage par portes fondé sur le contenu de `minGRU`.

<!--en:c0622270-->
::: {.slide title="Vérification des acquis : discrétisation ZOH et remplissage FFT"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:a3845fe0-->
Vérifier l'assimilation des modèles à espace d'états en temps continu à l'aide de ces trois questions :

<!--en:a5c7c573-->
1. Pour un état en temps continu de taux $\lambda = -2$, quelle taille de pas $\Delta$ produit une demi-vie discrète de $500$ pas de jetons sous bloqueur d'ordre zéro ?

<!--en:7a7bd16f-->
2. Pourquoi `S4D.forward` complète-t-il à la fois la séquence d'entrée $\mathbf{X}$ et le noyau $\mathbf{K}$ de la longueur $T$ à la longueur $2T$ avant d'appeler `rfft` et `irfft` ?

<!--en:f044c02b-->
3. Comment transférer le spectre de décroissance initial $\bar{a} = e^{-\Delta}$ ($\Delta \in [0.001, 0.1]$) de S4D au biais $b$ de la porte de mise à jour d'une porte sigmoïde standard $\sigma(b)$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:975df078-->
2. La multiplication dans le domaine fréquentiel de la TFD calcule une **convolution circulaire** de période $N_{\text{FFT}}$ ; sans remplissage par des zéros jusqu'à au moins $2T - 1$ (arrondi à $2T$), les derniers jetons situés vers $t \approx T$ se replient et corrompent les premières sorties vers $t \approx 0$ (violant la causalité).

<!--en:a66f8a13-->
3. Résoudre $\sigma(b) = 1/(1 + e^{-b}) = e^{-\Delta} \implies e^{-b} = e^\Delta - 1 \implies \mathbf{b = -\log(e^\Delta - 1)}$ (calculé via `-log(expm1(dt))`).

<!--en:835f3573-->
::: {.slide title="Résumé : modèles à espace d'états structurés (S4D)"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:3d797bd1-->
| Concept / Composant | Forme mathématique | Rôle pratique et système |

<!--en:52257ad4-->
| **Banque diagonale d'EDO** | $h_n'(t) = \lambda_n h_n(t) + x(t)$, $\lambda_n = -e^{\theta_n} < 0$ | $N$ taux indépendants par canal ; état et coût par pas en $O(dN)$ |

<!--en:bf8440a8-->
| **Bloqueur d'ordre zéro (ZOH)** | $\bar{a}_n = e^{\Delta \lambda_n}$, $\bar{b}_n = (e^{\Delta \lambda_n} - 1)/\lambda_n$ | Récurrence discrète exacte pour des entrées constantes par morceaux sur le pas $\Delta$ |

<!--en:e71670cb-->
| **Demi-vie factorisée** | $\tau_{1/2} = \ln 2 / (\Delta|\lambda_n|)$ | Les taux $\lambda_n = -n$ séparent les états ; $\Delta \in [10^{-3}, 10^{-1}]$ étend les demi-vies jusqu'à $693$ pas |

<!--en:3370971e-->
| **Dualité convolutive** | $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$, $y = \mathbf{K} * x + D x$ | La FFT de longueur $2T$ complétée de zéros évalue la passe LTI d'entraînement en $O(Td\log T)$ |

<!--en:2cfab0d0-->
| **Taux réels ou complexes** | $\lambda_n \in \mathbb{R}_-$ contre $\lambda_n = -\alpha + i\omega$ | Les taux réels forment des moyennes lisses ; les taux complexes ajustent des pics différés étroits |

<!--en:6c4ee562-->
| **Limite LTI** | Poids de décalage fixes $K_k$ indépendants de $x_{t-k}$ | Résout le rappel à décalage fixe de $1{,}000$ pas, mais échoue si les positions cibles varient (§{sec_mamba}) |
