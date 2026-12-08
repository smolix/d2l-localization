<!--en:fc3d36c5-->
# Optimisation de politique régularisée par divergence KL

<!--en:d0beca46-->
Toutes les méthodes du :numref:`chap_reinforcement_learning` et de ce chapitre jusqu'à présent supposaient que quelqu'un avait explicitement écrit la fonction de récompense. Pour un lac gelé ou un pendule sur chariot, c'est élémentaire : atteindre le but, maintenir le pendule vertical. Pour la plupart des tâches qui comptent en pratique, ce ne l'est pas. Personne ne sait écrire une formule qui note une réponse utile, un changement de voie sûr ou une démonstration lisible. En revanche, un évaluateur humain peut examiner deux tentatives et indiquer laquelle il préfère, et l'on peut ajuster un modèle de récompense à de telles comparaisons. C'est ainsi que les premiers modèles conversationnels largement diffusés ont appris à se montrer utiles : un modèle de récompense a été ajusté à des comparaisons humaines, puis une politique a été entraînée vis-à-vis de ce modèle :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training`.

<!--en:319e913c-->
Une récompense ajustée soulève un problème qu'une récompense écrite à la main ne posait jamais. Le modèle n'est précis que là où ses données de comparaison apportent de l'information, et extrapole ailleurs, tandis qu'un optimiseur fouille tout l'espace. Si l'optimiseur découvre une région que les comparaisons n'ont jamais couverte et où la récompense ajustée se trouve être élevée, il s'y engouffre et la qualité réelle s'effondre. Le remède retenu en pratique consiste à facturer à la politique tout éloignement vis-à-vis de la politique ayant généré les comparaisons, au moyen d'une pénalité proportionnelle à la divergence KL par rapport à cette référence. La région de confiance de la :numref:`sec_ppo` limitait l'amplitude de chaque mise à jour par rapport à la politique précédente. Ici, la pénalité fait partie intégrante de l'objectif : elle modifie la solution optimale elle-même et non pas seulement le chemin qui y mène, et cette solution admet une forme analytique fermée : la distribution de référence repondérée par l'exponentielle de la récompense.

<!--en:1cf39c2d-->
Nous construisons d'abord un monde en grille dont nous connaissons la vraie récompense, ajustons une récompense à partir de comparaisons et observons comment un optimiseur en exploite les angles morts. Nous résolvons ensuite le problème pénalisé pour une décision unique, étendons la solution au cas séquentiel multi-pas et suivons la hausse puis la chute de la qualité réelle à mesure que la politique s'éloigne de sa référence.

<!--en:148cb1bb-->
## Apprentissage d'une récompense à partir de comparaisons

<!--en:ab86a2ac-->
Pour observer ce qui tourne mal, il nous faut une tâche dont la vraie récompense nous est connue, afin de pouvoir la cacher à l'apprenant tout en évaluant exactement le résultat. Un petit monde en grille remplit ce rôle.

<!--en:9bc01399-->
### Le monde en grille et sa politique de référence

<!--en:e6484a88-->
L'environnement est une grille $4 \times 4$ à déplacements déterministes, représentée dans la :numref:`fig_rl_reward_gridworld`. Un épisode commence dans la case supérieure gauche et se termine lorsqu'il atteint le but dans le coin inférieur droit, qui rapporte $+1$. Tout autre déplacement coûte $0.04$, et un déplacement entrant dans l'une des deux cases dangereuses côte à côte sur la deuxième ligne, le *couloir de danger*, coûte $1.5$. La vraie récompense $r^*(s, a)$ est le gain associé à la case dans laquelle l'action $a$ fait entrer depuis l'état $s$. Les cases sont numérotées ligne par ligne, de sorte que le départ est l'état $0$, les dangers sont les états $5$ et $6$, et le but est l'état $15$. Les actions $0$ à $3$ déplacent l'agent vers la gauche, le bas, la droite et le haut, et un mouvement contre un mur le laisse sur place.

<!--en:4b24691b-->
![Le monde en grille de cette section. (a) Les épisodes partent de l'état 0 (S) et se terminent au but, l'état 15 (G, $+1$) ; entrer dans une case dangereuse, 5 ou 6, coûte $1.5$ et tout autre déplacement $0.04$. Chaque case indique dans combien des 1000 trajectoires de référence elle est visitée. (b) Le support de chaque paire état-action : chaque case est divisée en quatre triangles correspondant aux déplacements à gauche, en bas, à droite et en haut, grisés selon le nombre de trajectoires contenant la paire (échelle logarithmique) ; une croix signale une paire jamais observée, et les huit entrées dans le couloir de danger sont encadrées.](../img/mdl-rl-reward-gridworld.svg)

<!--en:ba42d842-->
Les comparaisons seront collectées à partir de trajectoires d'une politique fixe, la *politique de référence* $\pi_{\textrm{ref}}$. Nous la choisissons compétente mais hésitante : un softmax des valeurs d'actions optimales à la température $0.25$, soit $\pi_{\textrm{ref}}(a \mid s) \propto e^{Q^*(s, a)/0.25}$. Au départ, les deux déplacements vers le but ont $Q^* = 0.59$ et les deux contre les murs $0.52$, de sorte que la référence prend chaque bon déplacement avec probabilité $0.28$ et chaque déplacement inutile avec probabilité $0.22$. Entrer dans une case dangereuse vaut environ $1.5$ de moins que les alternatives, ce que le softmax traduit en une probabilité d'environ $e^{-6}$ : la référence ne s'y aventure donc presque jamais. La cellule construit les tableaux $P[s, a, s']$ et $r^*[s, a]$ sous la forme d'un `d2l.TabularMDP` (:numref:`sec_mdp`), calcule $Q^*$ en exécutant `d2l.value_iteration` suivi d'un appel supplémentaire à `backup` (:numref:`sec_valueiter`), puis forme la politique de référence :

<!--en:e10c125b-->
### Préférences et modèle de Bradley-Terry

<!--en:327a31ba-->
Une comparaison nous indique laquelle de deux trajectoires un juge a préférée, mais non de combien. Le modèle de Bradley-Terry :cite:`Bradley.Terry.1952` convertit de telles réponses en un modèle statistique. Il associe à chaque candidat un score scalaire, ici le retour $r(\tau)$ d'une trajectoire sous la récompense $r$, et traite une comparaison comme une observation bruitée de la différence de scores :

<!--en:7e150e45-->
Ainsi, deux trajectoires de retours égaux sont préférées l'une à l'autre avec une probabilité d'un demi, et un écart d'une unité de retour fait l'emporter la meilleure environ trois fois sur quatre.

<!--en:a29ac1a9-->
Dans ce monde en grille, le retour est linéaire par rapport à la récompense. Soit $\mathbf{c}(\tau)$ le vecteur des nombres de visites actualisés d'une trajectoire, à raison d'une composante par paire état-action : la composante $(s, a)$ ajoute $\gamma^t$ pour chaque pas $t$ auquel la trajectoire exécute $a$ en $s$. On a alors $r(\tau) = \mathbf{c}(\tau)^\top r$, en aplatissant la récompense en $64$ composantes, et ajuster l':eqref:`eq_bradley_terry` revient à une régression logistique de caractéristiques $\mathbf{c}(\tau) - \mathbf{c}(\tau')$ dont les poids sont la récompense. `sample_traj` renvoie $\mathbf{c}(\tau)$ pour une trajectoire de $\pi_{\textrm{ref}}$, qui s'arrête au but ou au bout de $40$ pas, et `X` en empile $1000$. Nous étiquetons $6000$ paires aléatoires par tirages de Bernoulli selon les probabilités de l':eqref:`eq_bradley_terry` sous $r^*$, puis ajustons $\hat r$ par montée de gradient sur la log-vraisemblance avec une légère pénalisation des poids de $0.02$, afin que l'ajustement reste bien posé sur les paires disposant de peu de données. `episodes` compte les épisodes où apparaît chaque paire, `core` repère les paires présentes dans au moins $50$ épisodes, et `into` recense les quatre déplacements entrant dans le couloir de danger par le haut et par les côtés :

<!--en:4c863eed-->
L'ajustement présente une erreur quadratique moyenne (moyenne quadratique des écarts) de $0.19$ sur les quarante-six paires de `core`. Neuf paires n'apparaissent jamais : les quatre actions au but, où chaque épisode est déjà terminé, ainsi que les cinq marquées d'une croix dans la :numref:`fig_rl_reward_gridworld`. Leurs récompenses ajustées demeurent à leur valeur initiale nulle. Les entrées dans le couloir de danger par le haut et par les côtés ne surviennent chacune que dans deux à quatre des mille épisodes, et les deux entrées par le bas n'apparaissent jamais. C'est bien trop peu pour éloigner une récompense ajustée de zéro, d'où les poids sont partis et vers où la pénalisation des poids les rappelle ; en réalité, chacune coûte $1.5$. Un modèle de récompense neuronal extrapolerait au contraire selon son biais inductif, pour le meilleur ou pour le pire (exercice :exref:`ex_regularized-neural-reward-models`).

<!--en:ba8a869f-->
### Invariance par façonnage de récompense

<!--en:e9ce26e6-->
Une erreur quadratique moyenne de $0.19$ face à des coûts de déplacement de $0.04$ paraît considérable, mais l'essentiel en est invisible à toute comparaison. Le façonnage fondé sur un potentiel (potential-based shaping), introduit à la :numref:`sec_mdp`, ajoute $\gamma \Phi(s') - \Phi(s)$ à la récompense de chaque transition de $s$ vers $s'$, pour une fonction $\Phi$ sur les états vérifiant $\Phi = 0$ au but, et la :numref:`sec_valueiter` a démontré qu'il laisse la politique optimale inchangée. Le long d'une trajectoire, ces termes se télescopent, de sorte que toute trajectoire issue de l'état $0$ qui rejoint le but voit son retour décalé de la même constante $-\Phi(0)$. Comme chaque comparaison met en jeu deux trajectoires partant de l'état $0$, ce décalage s'élimine dans $r(\tau) - r(\tau')$, et l':eqref:`eq_bradley_terry` ne peut pas le détecter. (L'unique trajectoire sur dix tronquée au bout de quarante pas conserve un terme résiduel $\gamma^{40}\Phi(s_{40})$, trop faible pour ancrer $\Phi$.) Les comparaisons ne déterminent donc la récompense qu'à un façonnage par potentiel près, et parmi toutes les récompenses qu'elles ne peuvent départager, la pénalisation des poids retient celle de norme minimale.

<!--en:b1323ab7-->
La cellule suivante détermine au sens des moindres carrés le potentiel dont le terme de façonnage explique le mieux l'erreur d'ajustement sur `core`. La ligne $(s, a)$ de `F` multiplie $\Phi$ pour produire $\gamma \sum_{s'} P(s' \mid s, a)\, \Phi(s') - \Phi(s)$, et la suppression de la dernière colonne impose $\Phi(15) = 0$ :

<!--en:fe01b9bd-->
Une fois retiré le terme de façonnage, il ne subsiste plus qu'une erreur quadratique moyenne de $0.03$ : à un potentiel près, l'ajustement est précis là où résident les données. Le potentiel monte d'environ $0.8$ au départ à environ $0.9$ à côté du but ; sur les cases dangereuses, qu'aucune paire de `core` ne touche, il reste indéterminé. Un tel potentiel retranche environ $0.9$ au déplacement entrant dans le but et environ $(1 - \gamma) \times 0.8 = 0.04$ à tout autre déplacement, ce que confirment les récompenses affichées : le dernier pas rapporte $0.09$ au lieu de $1$, et un déplacement ordinaire coûte $0.08$ au lieu de $0.04$. Ces deux récompenses classent de la même façon toutes les paires de trajectoires issues de l'état $0$, et la version ajustée présente les poids les plus petits. Mais sous cette dernière, les entrées dans le danger, estimées près de zéro, paraissent moins coûteuses qu'un déplacement ordinaire.

<!--en:c2b6e132-->
Les modèles de langage sont soumis à la même invariance. Là-bas, une comparaison porte sur deux réponses $y$ et $y'$ à une même instruction générative (prompt) $x$, et une récompense $r(x, y) + f(x)$, pour n'importe quelle fonction $f$ de l'instruction, prédit exactement les mêmes comparaisons que $r(x, y)$ : une récompense apprise n'est donc identifiable que relativement à chaque instruction (exercice :exref:`ex_regularized-identifiability`). Les méthodes de gradient de politique n'en sont pas affectées : retrancher de la récompense une fonction de l'instruction revient à soustraire une ligne de base, ce qui laisse le gradient espéré inchangé (:numref:`sec_baselines`). La moyenne de groupe de GRPO constitue une telle ligne de base, à ceci près qu'elle inclut la propre récompense de la réponse considérée, ce qui multiplie la mise à jour espérée par $(K-1)/K$ pour des groupes de $K$ réponses, comme l'a établi cette section.

<!--en:ab13107e-->
## Optimisation d'une récompense ajustée

<!--en:ea876bc4-->
Faisons maintenant ce qu'un agent ferait de la récompense ajustée : cherchons la politique qui la maximise. La dynamique étant connue, l'itération sur les valeurs la détermine exactement. `plan` renvoie la politique déterministe optimale associée à une récompense sous forme de lignes indicatrices. `ret` renvoie le retour exact d'une politique depuis l'état $0$ via `policy_value` de la :numref:`sec_valueiter`, qui résout directement les équations linéaires de Bellman $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$. Nous planifions une fois sur la vraie récompense et une fois sur la récompense ajustée, puis évaluons les deux plans selon chacune des deux récompenses :

<!--en:0efb27ef-->
Sous la récompense ajustée, le plan calculé sur $\hat r$ obtient $-0.03$, surpassant le score $-0.24$ du vrai optimum. Le score ajusté du vrai optimum se situe $0.83$ en dessous de son vrai score, tout près du décalage de façonnage $\Phi(0) = 0.78$, ce qui confirme que seules les différences entre scores ajustés ont un sens. Sous la vraie récompense, en revanche, les deux plans obtiennent respectivement $-2.11$ et $+0.59$. Le plan optimisé sur $\hat r$ emprunte le trajet $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$, traversant tout droit les deux cases dangereuses : un chemin aussi court que l'itinéraire sûr longeant le bord, et moins coûteux aux yeux de $\hat r$. L'itération sur les valeurs a fidèlement optimisé la récompense qu'on lui a confiée ; la défaillance provient de la récompense hors du support des données de référence. Sur $24$ jeux de données de préférences tirés avec différentes graines, le plan sur $\hat r$ traverse les cases dangereuses dans $19$ cas et n'atteint jamais le but dans $4$ autres ; un seul jeu de données restitue le vrai optimum.

<!--en:a8c22151-->
Cette défaillance porte un nom. La loi de Goodhart énonce qu'une mesure cesse d'être une bonne mesure dès qu'elle devient une cible à optimiser. En apprentissage par renforcement, lorsqu'une politique obtient un score élevé selon une récompense spécifiée ou ajustée tout en trahissant l'objectif visé, on dit qu'elle *détourne la récompense* (reward hacking), phénomène dont de nombreux exemples sont recensés dans :cite:`Krakovna.Uesato.Mikulik.ea.2020`. Le bonus de rapprochement de la :numref:`sec_valueiter`, qui poussait la politique optimale à tourner indéfiniment en rond, relevait du même mécanisme avec une erreur introduite à la main. Ici, l'erreur est d'origine statistique et se loge là où les données sont rares.

<!--en:14cc3d0d-->
## L'objectif régularisé par divergence KL

<!--en:9b48f23f-->
La récompense ajustée ne mérite confiance que là où la politique de référence est passée. Une politique qui reste proche de la référence demeure dans la région couverte par les données ; nous pénalisons donc tout éloignement par rapport à elle. La divergence KL est ici la mesure naturelle : c'est une espérance sous la politique elle-même, qu'on peut donc estimer à partir des propres échantillons de la politique, et elle devient infinie dès que la politique attribue une probabilité non nulle à une action que la référence ne prend jamais. Pour une décision unique de récompense $r(a)$ sur un ensemble fini d'actions, une référence $\pi_{\textrm{ref}}$ et un coefficient $\beta > 0$, l'*objectif régularisé par divergence KL* s'écrit

<!--en:a905877c-->
Le premier terme est la récompense espérée, et le second retranche $\beta$ unités de récompense par nat de divergence vis-à-vis de la référence. Le coefficient $\beta$ règle le poids de la pénalité ; la référence demeure fixe.

<!--en:929a3a5f-->
### L'optimum explicite pour une décision unique

<!--en:e9a2c8e1-->
**Proposition.** Pour tout $\beta > 0$, l'objectif de l':eqref:`eq_kl_objective` est maximisé par l'unique politique

<!--en:92915056-->
et la valeur maximale atteinte vaut $\beta \log Z$.

<!--en:37fb2ef8-->
**Démonstration.** Par construction, $r(a) = \beta \log\big( \pi^\star(a) Z / \pi_{\textrm{ref}}(a) \big)$. En reportant cette expression dans l'objectif, pour toute politique $\pi$,

<!--en:2bbcbce9-->
L'inégalité de Gibbs, démontrée dans le :numref:`chap_mdl-information-theory`, affirme que la divergence restante est positive ou nulle, et s'annule exactement lorsque $\pi = \pi^\star$. $\blacksquare$

<!--en:505d003f-->
Ainsi, l'optimum multiplie la référence par une inclinaison exponentielle (exponential tilt) $e^{r/\beta}$ avant de renormaliser, et la valeur optimale atteinte est une fonction de log-partition. La :numref:`fig_rl_kl_tilting` représente ce produit pour cinq actions. La référence y est délibérément choisie non monotone par rapport à la récompense, et son creux sur la deuxième action survit à une inclinaison modérée : l'optimum repondère la référence plutôt que de classer les actions selon la seule récompense.

<!--en:6b6b1e4a-->
![L'optimum de l'objectif pénalisé vu comme un produit. Chaque ligne multiplie la référence $\pi_{\textrm{ref}} = (0.30,\ 0.10,\ 0.25,\ 0.20,\ 0.15)$ par le facteur d'inclinaison $e^{r/\beta}$ associé à la récompense $r = (0,\ 0.5,\ 1,\ 2,\ 3)$ puis renormalise, produisant $\pi^\star$ ; la ligne du haut utilise $\beta = 2$, celle du bas $\beta = 0.2$. Le creux de la référence en $a_2$ subsiste dans $\pi^\star$ sur la ligne du haut mais est submergé sur celle du bas. Les marges indiquent les deux cas limites : $\beta \to \infty$ restitue la référence, $\beta \to 0$ concentre toute la masse sur la meilleure action.](../img/mdl-rl-kl-tilting.svg)

<!--en:3912cca1-->
Deux cas limites complètent cet énoncé. Premièrement, l'optimum hérite du support de la référence. Si $\pi_{\textrm{ref}}(a) = 0$, toute politique plaçant de la masse sur $a$ présente une divergence infinie, et l':eqref:`eq_kl_optimum` attribue à $a$ une probabilité nulle, quelle que soit sa récompense. Deuxièmement, lorsque $\beta \to 0$, l'optimum se concentre sur la meilleure action appartenant au support de $\pi_{\textrm{ref}}$ ; si plusieurs actions arrivent ex æquo en tête, la limite est la référence renormalisée sur l'ensemble des actions ex æquo.

<!--en:ef79f783-->
Vérifions numériquement cette proposition en résolvant l':eqref:`eq_kl_objective` à l'aide d'une méthode itérative qui ignore tout de la formule fermée. `solve_kl` exécute une montée de gradient exponentiée : elle multiplie la politique courante par l'exponentielle d'un pas multiplié par le gradient, $r - \beta(\log(\pi/\pi_{\textrm{ref}}) + 1)$, puis renormalise sur le simplexe. Le terme $+1$, identique pour toutes les actions, s'élimine lors de la normalisation et est donc omis dans le code :

<!--en:d0946f5e-->
Lorsque $\beta$ décroît de $5$ à $0.2$, la récompense espérée s'élève de $1.38$ à $2.99$ et la divergence de $0.02$ à $1.84$ nat. Les deux lignes de la :numref:`fig_rl_kl_tilting` correspondent aux optima obtenus pour $\beta = 2$, avec une divergence de $0.15$ nat, et pour $\beta = 0.2$. Comparons à présent chaque itéré convergé à l':eqref:`eq_kl_optimum` et la valeur de l'objectif atteinte à $\beta \log Z$. `pi_star` évalue la forme fermée en retranchant la plus grande récompense dans l'exponentielle afin d'éviter tout dépassement de capacité ; ce décalage se simplifie lors de la normalisation :

<!--en:aaaa20c5-->
Les itérés coïncident avec la forme fermée à la précision machine pour chaque valeur de $\beta$, et l'objectif correspond à $\beta \log Z$ jusqu'à la sixième décimale.

<!--en:ee151e74-->
### Quatre conséquences de la forme fermée

<!--en:ef367dee-->
**Sans la pénalité, l'optimum est une masse ponctuelle.** Faire tendre $\beta \to 0$ dans l':eqref:`eq_kl_optimum` envoie toute la masse sur l'action de récompense maximale ou, en cas d'égalité, sur la restriction renormalisée de la référence aux actions ex æquo. On retrouve le problème non régularisé, dont la solution est l'argmax. Cet énoncé porte sur l'optimum, non sur la trajectoire d'un entraînement particulier. L'entropie de la politique PPO à la :numref:`sec_ppo` diminuait au fil de l'entraînement, ce qui correspond bien à une convergence vers l'optimum quasi déterministe de l'objectif légèrement régularisé en entropie de PPO. Une pénalité de poids plus élevé rend optimale une politique véritablement stochastique.

<!--en:fd0b6592-->
**Le coefficient interpole entre la référence et l'argmax.** La forme fermée pour une valeur très grande et une valeur très petite de $\beta$ s'écrit :

<!--en:413ca2b2-->
Un grand $\beta$ restitue la référence, un petit $\beta$ devient glouton, et chaque politique intermédiaire est l'optimum exact associé à une certaine valeur de $\beta$.

<!--en:09d1f14c-->
**Une référence uniforme transforme la pénalité en bonus d'entropie.** Par rapport à une référence uniforme, $D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log |\mathcal{A}| - H(\pi)$, de sorte que la pénalité se réduit à un bonus $\beta H(\pi)$ en faveur de l'entropie à une constante additive près, et l':eqref:`eq_kl_objective` devient l'objectif d'*entropie maximale*. La forme fermée se spécialise alors en un softmax de la récompense :

<!--en:fb4e22b1-->
On reconnaît la forme exacte des politiques softmax de la :numref:`sec_policygradient`. La règle d'exploration de Boltzmann de la :numref:`sec_exploration`, de température $\beta$, est par conséquent l'optimum exact d'un objectif à un pas muni d'un bonus d'entropie.

<!--en:3a4635a7-->
**L'optimum est une loi a posteriori.** La forme fermée de l':eqref:`eq_kl_optimum` épouse la structure de la formule de Bayes : $\pi_{\textrm{ref}}$ joue le rôle de loi a priori, $e^{r/\beta}$ de vraisemblance non normalisée, $\pi^\star$ de loi a posteriori et $Z$ de constante de normalisation. Les méthodes formulant la commande optimale comme une inférence probabiliste s'appuient sur cette identité, interprétant les récompenses comme des log-vraisemblances d'un événement d'optimalité et l'optimisation de politique régularisée comme une inférence variationnelle :cite:`Levine.2018,Korbak.Perez.Buckley.2022`.

<!--en:5c57fe22-->
### La frontière pour une décision unique

<!--en:a75526a0-->
Chaque valeur de $\beta$ fournit un optimum, caractérisé par une récompense espérée et une divergence par rapport à la référence. Balayer $\beta$ trace la meilleure récompense atteignable pour chaque budget de divergence, appelée *frontière récompense-divergence* :

<!--en:0b136b8a-->
La frontière part de la récompense moyenne de la référence, $1.15$, et s'achève à la masse ponctuelle sur la meilleure action, dont la divergence vaut $\log(1/0.15) = 1.90$ nat. Elle est strictement croissante et concave, de pente $\beta$ au point optimal associé à $\beta$ (exercice :exref:`ex_regularized-frontier-is-concave`), de sorte que chaque nat supplémentaire rapporte un gain décroissant de récompense. Les deux lignes de la :numref:`fig_rl_kl_tilting` correspondent à deux points de cette courbe. L'échantillonnage du meilleur parmi $N$, qui tire $N$ réponses selon la référence et retient celle de plus haute récompense, se déplace le long du même axe sans aucun entraînement : sa divergence vis-à-vis de la référence vaut au plus $\log N - (N-1)/N$, soit environ $1.8$ nat pour $N = 16$ :cite:`Gao.Schulman.Hilton.2023`. Sur le monde en grille, nous tracerons une courbe analogue, mais en l'évaluant selon la vraie récompense plutôt que selon la récompense optimisée.

<!--en:86785d58-->
### Région de confiance et pénalité de référence fixe

<!--en:bed9e39b-->
Régions de confiance et pénalité par rapport à une référence fixe emploient toutes deux la divergence KL, mais dans des rôles bien distincts.

<!--en:eefab72b-->
> **Deux usages de la divergence KL.** Une **région de confiance** (:numref:`sec_ppo`) mesure la divergence par rapport à l'*itéré précédent*. Elle borne chaque mise à jour afin de protéger une approximation locale, et sa référence se déplace après chaque mise à jour. Une **pénalité par rapport à une référence fixe** (cette section) fait partie intégrante de l'objectif et déplace l'optimum vers l':eqref:`eq_kl_optimum`. Le réglage fin des modèles de langage de type PPO combine les deux : un objectif de substitution écrêté relativement à la politique d'échantillonnage pour stabiliser les mises à jour, et une pénalité de récompense relativement au modèle initial figé pour contrôler la politique finale :cite:`ouyang2022training`.

<!--en:1b3b3608-->
La forme fermée révèle où conduit une région de confiance employée seule. Supposons que chaque mise à jour résolve exactement son sous-problème de région de confiance, avec un poids $\tilde{\beta}$ sur la divergence à l'itéré précédent, $\pi_{k+1} = \operatorname{argmax}_\pi \mathbb{E}_\pi[r] - \tilde{\beta} D_{\textrm{KL}}(\pi \Vert \pi_k)$, en partant de $\pi_0 = \pi_{\textrm{ref}}$. D'après la proposition, chaque pas multiplie la politique par $e^{r/\tilde{\beta}}$, de sorte qu'après $k$ pas on obtient

<!--en:fa291fc4-->
soit la forme fermée associée au coefficient $\tilde{\beta}/k$. Lorsque $k$ grandit, ce coefficient tend vers zéro et les itérés convergent vers la masse ponctuelle sur la meilleure action. Une région de confiance façonne la trajectoire mais non la destination ; seule une référence fixe modifie le point de convergence des itérés (exercice :exref:`ex_regularized-moving-reference`).

<!--en:c8649d96-->
### Le sens de la divergence

<!--en:5fd7646b-->
La pénalité $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ est la divergence *inverse* dans la terminologie de la :numref:`sec_mdl-fwd-vs-rev-kl`, une espérance sous $\pi$ qui peut être estimée à partir des propres échantillons de la politique. La forme fermée montre comment elle traite une action $a$ dont la récompense est inférieure de $\Delta(a) > 0$ à la meilleure : relativement à la meilleure action, sa probabilité sous $\pi^\star$ est égale à sa probabilité de référence multipliée par $e^{-\Delta(a)/\beta}$. La pénalité directe $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$ devient infinie dès qu'une politique abandonne une action prise par la référence, et son optimum maintient chaque action à un plancher d'ordre $\beta / \Delta(a)$ fois sa probabilité de référence (exercice :exref:`ex_regularized-forward-kl-penalty`). Les deux orientations maintiennent une probabilité strictement positive sur chaque action du support de la référence pour tout $\beta > 0$. Elles diffèrent par la vitesse à laquelle les mauvaises actions s'éteignent lorsque $\beta$ diminue : exponentiellement en $1/\beta$ sous la pénalité inverse, mais seulement linéairement en $\beta$ sous la pénalité directe.

<!--en:c2e395fc-->
## La mise à jour de valeur souple

<!--en:47ba30c4-->
Le monde en grille ne se résume pas à une décision unique. Dans un MDP, la pénalité est facturée à chaque pas, et l'objectif depuis l'état $0$ devient

<!--en:b4ee811c-->
En chaque état, la politique fait face à un problème à une décision du type que nous venons de résoudre. La question est de savoir selon quelle récompense cette décision doit être inclinée.

<!--en:98f74941-->
### Un pas avant la fin

<!--en:a8b4f3bf-->
À la dernière décision d'un épisode, la valeur d'une action se confond avec sa récompense, et la proposition s'applique mot pour mot : l'optimum y est la référence inclinée par $e^{r/\beta}$, et l'état vaut $\beta \log Z$. Un pas plus tôt, la valeur d'une action est sa récompense augmentée de la valeur de l'état auquel elle conduit. Or cette valeur est ce qu'y réalise la politique optimale *en cet état* sous la pénalité, soit $\beta \log Z$, quantité strictement inférieure à la meilleure récompense disponible en cet état. En effet, la politique optimale au dernier pas ne prend cette meilleure action qu'avec une certaine probabilité et acquitte en outre la pénalité KL.

<!--en:79cc524d-->
Un exemple à deux pas rend cette différence concrète. Prenons pour dernier pas d'un épisode la décision à cinq actions de la :numref:`fig_rl_kl_tilting` avec $\beta = 2$ ; sa valeur vaut $\beta \log Z = 1.44$, bien que sa meilleure récompense soit $3$. Un pas plus tôt, l'agent choisit entre entrer dans cette décision, ce qui ne rapporte rien dans l'immédiat, et s'arrêter avec une récompense certaine de $2$ ; la référence choisit chaque option avec une probabilité d'un demi, sans facteur d'actualisation. La cellule suivante incline la première décision une fois par la valeur souple $1.44$ et une fois par la meilleure récompense $3$, puis évalue l'objectif pénalisé des deux politiques à deux pas :

<!--en:00962bd3-->
Incliner par la valeur souple atteint l'optimum, soit $\beta \log Z$ de la première décision. Incliner par la meilleure récompense attribue à la seconde décision la valeur $3$, alors que la politique pénalisée n'y obtient que $1.44$ : l'agent y entre donc trop souvent et perd environ $0.15$. L'inclinaison doit utiliser la valeur qui tient compte à la fois de toutes les récompenses futures *et* de toutes les pénalités futures.

<!--en:f8b3ad01-->
### Itération sur les valeurs souple

<!--en:2951065b-->
Écrire cette valeur en chaque état fournit la formulation générale. Notons $Q_\beta(s, a)$ la valeur de l'action $a$ en l'état $s$ sous l'objectif pénalisé, et $V_\beta(s)$ la valeur de l'état $s$. En appliquant la proposition en chaque état, avec $Q_\beta(s, \cdot)$ dans le rôle de la récompense, on obtient

<!--en:c0f3833b-->
et la politique optimale s'écrit $\pi_\beta(a \mid s) \propto \pi_{\textrm{ref}}(a \mid s)\, e^{Q_\beta(s, a)/\beta}$. Ce sont les équations d'optimalité de Bellman de la :numref:`sec_valueiter`, dans lesquelles le maximum sur les actions est remplacé par un log-sum-exp pondéré par la référence : un *maximum souple* qui tend vers le maximum strict sur le support de la référence lorsque $\beta \to 0$. Le maximum strict est biaisé par excès lorsque les valeurs d'actions sont des estimations bruitées, comme l'a montré la :numref:`sec_qlearning` ; le log-sum-exp, étant convexe, est lui aussi biaisé vers le haut, mais moins fortement. Pour une référence uniforme, on retrouve l'itération sur les valeurs souple de l'apprentissage par renforcement à entropie maximale.

<!--en:b5fdcdf6-->
L'itération sur les valeurs résolvait les équations strictes en balayant $V \leftarrow \max_a \textrm{backup}(V)$ à partir de $V = 0$. Le même balayage muni du maximum souple résout l':eqref:`eq_soft_backup`. La démonstration de la propriété de contraction du balayage strict (:numref:`subsec_vi_contraction`) n'utilisait que deux propriétés du maximum : il est croissant, et ajouter une constante à chaque composante ajoute cette même constante au maximum. Le maximum souple possède ces deux propriétés, si bien que le balayage souple est lui aussi une $\gamma$-contraction, pour tout $\beta > 0$ et toute référence (exercice :exref:`ex_regularized-soft-backup-transplanted`). `soft_max` calcule le maximum souple de chaque ligne d'un tableau de valeurs d'actions, après soustraction du maximum de la ligne pour assurer la stabilité numérique, et renvoie conjointement la politique inclinée. `soft_v` enchaîne `backup` et `soft_max` :

<!--en:fb3276ac-->
### Vrai retour en fonction du budget KL

<!--en:3a317166-->
Traçons maintenant la frontière sur le monde en grille, avec une différence décisive : l'optimiseur ne voit que la récompense ajustée $\hat r$, tandis que nous évaluons la politique selon la vraie récompense. Pour chacune de $36$ valeurs de $\beta$ allant de $10$ jusqu'à $10^{-2.5}$, `soft_v` calcule l'optimum pénalisé exact $\pi_\beta$ associé à $\hat r$, et nous enregistrons son vrai retour, son retour ajusté et sa divergence par rapport à la référence. Pour la divergence, nous utilisons la pénalité même de l'objectif du MDP, $\mathbb{E}_{\pi_\beta}\big[\sum_t \gamma^t D_{\textrm{KL}}\big(\pi_\beta(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\big]$ depuis l'état $0$. Elle coïncide avec la divergence KL entre les distributions de trajectoires engendrées par $\pi_\beta$ et par $\pi_{\textrm{ref}}$ lorsque chaque épisode s'interrompt en outre avec probabilité $1 - \gamma$ après chaque pas (exercice :exref:`ex_regularized-trajectory-divergence`). Le code pondère les divergences par état `kl` par `visits`, le nombre espéré actualisé de visites de chaque état depuis l'état $0$, obtenu en résolvant un seul système linéaire avec la matrice de transition de $\pi_\beta$. Il relève également le plus grand résidu de l':eqref:`eq_soft_backup` sur tout le balayage :

<!--en:b89dce5e-->
Chaque point de la figure est un optimum exact de l'objectif pénalisé ; le plus grand résidu de Bellman reste inférieur à $10^{-10}$. Le retour ajusté croît d'un bout à l'autre, comme l'impose nécessairement l'optimalité exacte. En effet, si $\beta_1 < \beta_2$ et que les optima associés ont pour retours ajustés $J_1, J_2$ et pour divergences $D_1, D_2$, l'optimalité entraîne $J_1 - \beta_1 D_1 \geq J_2 - \beta_1 D_2$ et $J_2 - \beta_2 D_2 \geq J_1 - \beta_2 D_1$. En additionnant ces deux inégalités, on obtient $(\beta_2 - \beta_1)(D_1 - D_2) \geq 0$, d'où $D_1 \geq D_2$, puis la première inégalité donne $J_1 \geq J_2$.

<!--en:086a5e43-->
Le vrai retour se comporte tout autrement. Il s'élève de $-0.12$ pour la référence jusqu'à $+0.53$ à $3.7$ nat, tout près du vrai optimum $+0.59$, avant de rechuter à $-1.83$ lorsque la politique se concentre sur le couloir de danger. Une poussée modérée sur la récompense ajustée améliore le vrai retour, tandis qu'une poussée excessive exploite les déplacements que les données n'ont jamais mesurés. Sur $24$ jeux de données de préférences, le pic se situe entre environ $+0.5$ et l'optimum $+0.59$ à quelques nats de divergence, et le vrai retour rechute au-delà dans $21$ cas. Dans les trois cas restants, il ne rechute pas sur la plage balayée : sur l'un, l'optimum ajusté coïncide avec le vrai, et sur les deux autres les valeurs ajustées de l'itinéraire sûr et du couloir de danger sont presque ex æquo, de sorte que l'optimum pénalisé conserve l'itinéraire sûr jusqu'à $\beta = 10^{-2.5}$. L'éloignement du pic par rapport à la référence et la profondeur de la chute dépendent de la qualité de couverture du danger par les comparaisons ainsi que de son coût réel. :citet:`Gao.Schulman.Hilton.2023` ont mesuré la même hausse suivie d'une chute sur des modèles de langage optimisés face à un modèle de récompense appris et évalués par un modèle indépendant mis de côté.

<!--en:3436b4dd-->
Le pic du vrai retour demeure invisible à l'optimiseur, qui ne perçoit que la courbe ajustée, laquelle croît de façon monotone. En pratique, on choisit donc $\beta$ en évaluant la politique à l'aune d'un critère distinct du modèle de récompense ayant servi à l'entraîner : comparaisons mises de côté, jugements humains ou vérificateur externe. Avec une référence uniforme, la même pénalité devient un bonus d'entropie, et la :numref:`sec_sac` construit un acteur-critique hors politique pour actions continues qui maximise cet objectif. Son critique évalue sa propre politique sous la récompense augmentée du bonus d'entropie au lieu d'itérer la mise à jour en log-sum-exp ; d'après l'identité établie dans la démonstration de la proposition, les deux coïncident lorsque la politique est la politique inclinée. La :numref:`sec_rl_sequences` applique la forme fermée de l':eqref:`eq_kl_optimum` à la tâche du vérificateur du :numref:`chap_reinforcement_learning`, où elle prédit la valeur seuil de $\beta$ à partir de laquelle une réponse prudente cesse d'être rentable. Jusqu'ici, chaque méthode a appris à partir d'échantillons frais de la politique courante ou d'un modèle connu ; la :numref:`sec_dqn` demande si un réseau peut apprendre des valeurs d'actions à partir de transitions stockées issues de n'importe quelle politique, à l'image de la table Q de la :numref:`sec_qlearning`.

<!--en:30ac03ff-->
## Résumé

<!--en:ee16d8bf-->
Une récompense ajustée à partir de comparaisons n'est précise que là où résident ces comparaisons. Des comparaisons entre trajectoires issues d'un même état initial ne peuvent déceler un façonnage de la récompense par potentiel, et les paires jamais couvertes par les données conservent la valeur initiale de l'ajustement. Un optimiseur exploite ces lacunes : dans le monde en grille, le plan calculé sur la récompense ajustée traverse des cases dangereuses où la référence ne s'aventurait presque jamais. Pénaliser la divergence KL par rapport à la référence modifie l'objectif lui-même, dont l'optimum exact est la référence inclinée par $e^{r/\beta}$, de valeur $\beta \log Z$ ; une référence uniforme transforme cette pénalité en bonus d'entropie. Dans un MDP, l'inclinaison porte sur la valeur d'action souple, solution d'une équation de Bellman où un log-sum-exp remplace le maximum. Lorsqu'on balaie le poids de la pénalité, le retour ajusté croît de façon monotone tandis que le vrai retour culmine à une divergence modérée avant de rechuter, si bien que ce poids doit être sélectionné au moyen d'une évaluation extérieure à l'optimiseur.

<!--en:2294243a-->
## Exercices

<!--en:7c33e22b-->
1. **Identifiabilité et échelle.** Le modèle de Bradley-Terry de l':eqref:`eq_bradley_terry` est ajusté à des comparaisons entre deux réponses $y$ et $y'$ à une même instruction $x$.
    1. Montrez que remplacer $r(x, y)$ par $r(x, y) + f(x)$, pour toute fonction $f$ de l'instruction, laisse inchangée la vraisemblance de tout jeu de données de ce type. Réciproquement, reliez par une arête deux réponses à $x$ dès que le jeu de données les compare. Montrez que deux fonctions de récompense qui attribuent la même probabilité de préférence à chaque paire comparée diffèrent d'une constante sur chaque composante connexe de ce graphe. Qu'est-ce qui est identifiable lorsque le graphe associé à une instruction comporte plusieurs composantes connexes ?
    1. Supposons que les annotateurs étiquettent les paires selon $P(y \succ y') = \sigma\big(\omega\, (r^*(x, y) - r^*(x, y'))\big)$ pour un certain paramètre de cohérence $\omega > 0$, et que l':eqref:`eq_bradley_terry` soit ajustée par maximum de vraisemblance sur une quantité illimitée de données. Quelle fonction de récompense l'ajustement retrouve-t-il ?
    1. Montrez que l'optimum de l':eqref:`eq_kl_optimum` associé à la récompense ajustée au coefficient $\beta$ coïncide avec l'optimum associé à $r^*$ au coefficient $\beta / \omega$. Supposons que $\beta$ ait été réglé vis-à-vis d'un modèle de récompense ajusté aux étiquettes d'un premier groupe d'annotateurs. Quelle est l'intensité effective de ce même $\beta$ pour un modèle de récompense ajusté aux étiquettes d'un groupe moins cohérent, c'est-à-dire caractérisé par un $\omega$ plus petit ?
   :exlabel:`ex_regularized-identifiability`

<!--en:04925396-->
1. [code] **Divergence entre trajectoires.** Notons $p_\pi(\tau)$ la probabilité qu'une politique $\pi$, partant de l'état $0$, produise la trajectoire $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T)$ sur un horizon fixe $T$.
    1. Montrez que
       $$D_{\textrm{KL}}\big(p_\pi \Vert p_{\pi_{\textrm{ref}}}\big) = \mathbb{E}_\pi\Big[\sum_{t=0}^{T-1} D_{\textrm{KL}}\big(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\Big].$$
       Quels facteurs de $p_\pi(\tau)$ se simplifient, et pourquoi cette divergence peut-elle par conséquent être estimée à partir de trajectoires de $\pi$ sans modèle des transitions ?
    1. Supposons maintenant que la trajectoire s'interrompe après chaque pas avec probabilité $1 - \gamma$, indépendamment des actions. Montrez que la divergence entre les deux lois de trajectoires devient la somme actualisée des divergences par état que le balayage de la :numref:`subsec_kl_budget` ajoute à `kls` sous la forme `visits @ kl`.
    1. Prenez la politique $\pi_\beta$ située au pic du vrai retour dans ce balayage. Calculez la moyenne de $\mathbf{c}(\tau)^\top \log(\pi_\beta / \pi_{\textrm{ref}})$, où le logarithme est pris élément par élément et aplati comme $\mathbf{c}(\tau)$, sur 2000 trajectoires générées par `sample_traj(mdp, pi, rng, T=400)`, puis comparez cette moyenne à la divergence de $3.7$ nat affichée au pic. Certaines valeurs par trajectoire sont négatives. Pourquoi cela ne contredit-il pas l'inégalité de Gibbs ?
   :exlabel:`ex_regularized-trajectory-divergence`

<!--en:c36bea5f-->
1. [code] **Mise à jour souple sur le lac.** La démonstration de la :numref:`subsec_vi_contraction` reposait sur une propriété du maximum : $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$.
    1. Soit $m_\beta(f) = \beta \log \sum_a \pi_{\textrm{ref}}(a)\, e^{f(a) / \beta}$. Montrez que $m_\beta$ est croissante et que $m_\beta(f + c) = m_\beta(f) + c$ pour toute constante $c$, puis déduisez-en que $m_\beta$ vérifie la même inégalité que le maximum. Concluez que la mise à jour de l':eqref:`eq_soft_backup` est une $\gamma$-contraction pour tout $\beta > 0$ et toute politique de référence.
    1. Appliquez `soft_v` au lac glissant de la :numref:`sec_valueiter`, construit sous forme de `d2l.TabularMDP`, avec une référence uniforme. Tracez $V_\beta(s_0)$ en fonction de $\beta$ sur une grille logarithmique allant de $10^{-4}$ à $10^2$. Vers quelles deux valeurs calculées à la :numref:`sec_valueiter` la courbe tend-elle à ses deux extrémités ? Expliquez à l'aide de l'objectif régularisé pourquoi cette courbe est monotone.
    1. Pour quelle valeur approximative de $\beta$ la quantité $V_\beta(s_0)$ se situe-t-elle à mi-chemin entre ces deux limites ? Comparez ce coefficient aux écarts entre les valeurs d'actions optimales $Q^*(s_0, a)$ du lac.
   :exlabel:`ex_regularized-soft-backup-transplanted`

<!--en:59667d0f-->
1. [extended] **Modèles de récompense neuronaux.** ● L'ajustement linéaire de `r_hat` laisse près de zéro les paires dépourvues de données, tandis qu'un modèle de récompense neuronal extrapole selon son biais inductif. Remplacez les 64 poids `w` par les sorties d'un perceptron multicouche comportant deux couches cachées de 64 unités ReLU, à raison d'une sortie par paire état-action, en fixant la ligne de l'état but à zéro. Entraînez-le sur les mêmes tableaux `D` et `y` par minimisation de l'opposé de la log-vraisemblance de Bradley-Terry, avec Adam au taux d'apprentissage de $0.01$ pendant 2000 pas en lot complet.
    1. Entraînez un premier modèle recevant en entrée un encodage one-hot de l'état et de l'action, et un second modèle recevant les deux coordonnées de grille de l'état ramenées dans $[0, 1]$ accompagnées d'un encodage one-hot de l'action, sur quatre graines chacun. Pour chaque modèle, indiquez l'erreur quadratique moyenne sur `core`, les récompenses ajustées des déplacements `into` entrant dans les cases dangereuses, ainsi que le vrai retour de `plan`.
    1. Répétez le balayage de la :numref:`subsec_kl_budget` sur chaque récompense ajustée. Quelle représentation a besoin de la pénalité KL ? Quelle propriété de son entrée explique cette différence ?
   :exlabel:`ex_regularized-neural-reward-models`

<!--en:3547baff-->
1. **Pente de la frontière.** ● Posons $u = 1 / \beta$, et notons $R(u)$ et $D(u)$ la récompense espérée et la divergence $D_{\textrm{KL}}(\pi^\star \Vert \pi_{\textrm{ref}})$ de l'optimum de l':eqref:`eq_kl_optimum`.
    1. Montrez que $R(u) = \frac{d}{du} \log Z$ et que $R'(u) = \textrm{Var}_{\pi^\star}(r)$. Utilisez ensuite la valeur optimale $\beta \log Z$ de la proposition pour montrer que $D'(u) = u\, \textrm{Var}_{\pi^\star}(r)$.
    1. Déduisez-en que la frontière tracée par `front` et `kl_f` a pour pente $\beta$ au point $\pi^\star$, et qu'elle est strictement croissante et concave dès que $r$ n'est pas constante sur le support de $\pi_{\textrm{ref}}$.
    1. Montrez que $\pi^\star$ résout également le problème sous contrainte $\max_\pi \mathbb{E}_\pi[r]$ sous $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) \leq D(u)$. À quelle grandeur du problème sous contrainte correspond $\beta$ ?
    1. L'échantillonnage du meilleur parmi $N$ tire $N$ échantillons indépendants selon $\pi_{\textrm{ref}}$ et conserve celui de plus haute récompense. Lorsque la récompense suit une loi continue sous la référence, montrez que la divergence de la loi du meilleur parmi $N$ par rapport à la référence vaut $\log N - (N-1)/N$. Pour le bandit à cinq actions `p_ref`, `r`, dont les récompenses sont distinctes et strictement croissantes, le meilleur parmi $N$ sélectionne l'action $a$ avec probabilité $F(a)^N - F(a-1)^N$, où $F(a)$ désigne la probabilité cumulée de référence des actions jusqu'à $a$. Tracez sa récompense espérée en fonction de sa divergence pour $N = 1, \ldots, 16$, conjointement avec `front` et `kl_f`. À quelle proximité de la frontière se situe-t-il, et sa divergence reste-t-elle inférieure à $\log N - (N-1)/N$ ?
   :exlabel:`ex_regularized-frontier-is-concave`

<!--en:693808f2-->
1. **Une référence mobile.** ● La région de confiance de la :numref:`sec_ppo` mesure la divergence par rapport à l'itéré précédent. Cette section a montré que la mise à jour idéalisée $\pi_{k+1} = \operatorname{argmax}_\pi\ \mathbb{E}_\pi[r] - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k)$, initialisée en $\pi_0 = \pi_{\textrm{ref}}$, converge vers l'argmax.
    1. Ajoutez maintenant la pénalité par rapport à la référence fixe de l':eqref:`eq_kl_objective`, comme le fait le réglage fin de type PPO, de sorte que $\pi_{k+1}$ maximise
       $$\mathbb{E}_\pi[r] - \beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k).$$
       Montrez qu'à une constante additive près,
       $$\log \pi_{k+1} = \frac{\beta \log \pi_{\textrm{ref}} + \tilde{\beta} \log \pi_k + r}{\beta + \tilde{\beta}},$$
       et déterminez la limite de $\pi_k$. Quel coefficient détermine cette limite ? À quelle vitesse s'en approche-t-on ?
    1. Montrez que la récurrence de la partie a coïncide avec la mise à jour de `solve_kl` pour un pas convenablement choisi, et exprimez ce pas en fonction de $\beta$ et de $\tilde{\beta}$. Lesquels des pas convergents de `solve_kl` n'admettent pas d'interprétation comme région de confiance ?
   :exlabel:`ex_regularized-moving-reference`

<!--en:e63cf181-->
1. [code] **Pénalité par divergence KL directe.** ● La :numref:`subsec_kl_direction` oppose la divergence inverse de l':eqref:`eq_kl_objective` à la divergence directe. Remplacez la pénalité par la divergence directe :
   $$\max_\pi\ \mathbb{E}_{a \sim \pi}\big[r(a)\big] - \beta\, D_{\textrm{KL}}\big(\pi_{\textrm{ref}} \Vert \pi\big).$$
    1. Introduisez un multiplicateur $m$ associé à la contrainte $\sum_a \pi(a) = 1$ et montrez que l'optimum s'écrit $\pi(a) = \beta\, \pi_{\textrm{ref}}(a) / (m - r(a))$, où $m > \max_a r(a)$ est l'unique valeur pour laquelle la somme de ces probabilités vaut un.
    1. Soit $\Delta(a) = \max_{a'} r(a') - r(a) > 0$ l'écart de récompense d'une action sous-optimale $a$. Lorsque $\beta \to 0$, à quelle vitesse le rapport $\pi(a) / \pi_{\textrm{ref}}(a)$ tend-il vers zéro sous la pénalité directe, et à quelle vitesse sous la pénalité inverse ?
    1. Pour le bandit à cinq actions `p_ref`, `r`, calculez l'optimum direct par dichotomie sur $m$. Pour chacune des deux pénalités, trouvez la valeur de $\beta$ pour laquelle la récompense espérée de l'optimum vaut $2.9$, puis comparez les deux optima action par action. Quelles actions reçoivent davantage de probabilité sous la pénalité directe, et en quoi cela confirme-t-il l'analyse de la :numref:`subsec_kl_direction` ?
   :exlabel:`ex_regularized-forward-kl-penalty`

<!--en:0f5b6bb5-->
[Discussions](https://d2l.discourse.group/t/36803)

<!--en:60efa131-->
Optimisation de politique régularisée par divergence KL et détournement de la récompense<br>**préférences de Bradley-Terry · invariance par façonnage de potentiel · loi de Goodhart · optimum incliné exponentiellement · itération sur les valeurs souple**

<!--en:62e11ffe-->
::: {.slide title="Quand la récompense doit être apprise à partir de comparaisons"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:c9a7dd85-->
- **Le pipeline RLHF :** dérouler une politique de référence $\pi_{\textrm{ref}}$, ajuster un modèle de récompense $\hat{r}$ à des comparaisons humaines par paires $\tau \succ \tau'$ et optimiser une politique vis-à-vis de $\hat{r}$.

<!--en:000286a9-->
- **Détournement de la récompense (loi de Goodhart) :** comme $\hat{r}$ n'est fiable que sur le support de $\pi_{\textrm{ref}}$, une politique non régularisée exploite les angles morts hors support à moins d'être ancrée par $-\beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$.

<!--en:0a23d353-->
::: {.slide title="Un monde en grille 4x4 à vraie récompense cachée"}

<!--en:1d93fbaf-->
[Banc d'essai expérimental]{.kicker}

<!--en:92ce2519-->
- Pour auditer l'apprentissage et l'exploitation de la récompense face à la vérité terrain, on construit un monde en grille déterministe $4 \times 4$ ($\gamma = 0.95$) reliant l'état initial $0$ (S) au but absorbant $15$ (G, $+1.0$) :
  - Les déplacements ordinaires coûtent $-0.04$ ; entrer dans les deux **cases dangereuses** ($5$ et $6$) coûte **$-1.50$**.

<!--en:6a599203-->
- La politique de référence $\pi_{\textrm{ref}}(a \mid s) \propto \exp(Q^*(s, a)/0.25)$ est compétente mais hésitante : elle évite le couloir de danger ($p \approx e^{-6}$) et ne visite les entrées du danger que dans $2$ à $4$ déroulements sur $1{,}000$.

<!--en:0ba5d7c3-->
::: {.slide title="Ajuster un modèle de récompense par régression de Bradley-Terry"}

<!--en:fe8f9b16-->
[Apprentissage de préférences]{.kicker}

<!--en:0029343d-->
- **Linéarité en effectifs actualisés :** avec $c_{s,a}(\tau) = \sum_{t:(s_t,a_t)=(s,a)} \gamma^t$, le retour d'une trajectoire s'écrit $r(\tau) = \mathbf{c}(\tau)^\top \mathbf{r}$.

<!--en:d66b1b22-->
- **Régression logistique :** ajuster $\hat{\mathbf{r}}$ sur $6{,}000$ comparaisons revient à une régression logistique régularisée en $L_2$ ($\lambda_{\textrm{wd}} = 0.02$) sur les différences d'effectifs $\mathbf{c}(\tau) - \mathbf{c}(\tau')$.

<!--en:b1640cab-->
::: {.slide title="Où la récompense ajustée est précise et où elle échoue"}

<!--en:39eac7ed-->
[Couverture du support]{.kicker}

<!--en:c76fc4fb-->
L'inspection de la récompense ajustée $\hat{r}$ sur les 64 paires état-action révèle une fracture nette entre régions bien échantillonnées et régions clairsemées :

<!--en:87bb6358-->
**L'angle mort des données rares :** comme les déplacements vers les cases dangereuses ($5$ et $6$) n'apparaissent que dans $2$ à $4$ épisodes sur $1{,}000$, la pénalisation des poids maintient leur récompense ajustée près de **$0.00$** au lieu de leur vrai coût **$-1.50$**.

<!--en:63dd8438-->
::: {.slide title="Pourquoi les comparaisons sont aveugles au façonnage par potentiel"}

<!--en:0eddf6f1-->
[Identifiabilité et façonnage]{.kicker}

<!--en:74c5a004-->
Pourquoi l'erreur quadratique moyenne sur les 46 paires bien visitées de `core` vaut-elle $0.193$ alors que le coût d'un déplacement ordinaire n'est que de $0.04$ ?

<!--en:4698005e-->
- **Invariance par façonnage de potentiel :** ajouter $\gamma \Phi(s') - \Phi(s)$ (avec $\Phi(\textrm{goal}) = 0$) se télescope le long de toute trajectoire atteignant le but depuis $s_0$, décalant chaque retour $r(\tau)$ de la même constante $-\Phi(s_0)$.

<!--en:deeb709f-->
- Dans toute comparaison $r(\tau) - r(\tau')$, le décalage constant $-\Phi(s_0)$ s'élimine complètement, si bien que des préférences par paires n'identifient $r$ qu'à un potentiel $\Phi$ près :

<!--en:d56ea940-->
- La pénalisation des poids sélectionne le représentant de norme minimale ($\Phi(0) \approx 0.78$), tarifant les déplacements ordinaires à $\approx -0.08$, ce qui fait paraître les entrées non mesurées dans le danger ($\hat{r} \approx 0$) *moins coûteuses* que des pas normaux.

<!--en:6f9406e3-->
::: {.slide title="Détournement de la récompense en action : traverser les dangers"}

<!--en:b1153ea4-->
[Loi de Goodhart]{.kicker}

<!--en:1ba78b97-->
Lorsqu'on exécute l'itération sur les valeurs exacte (`plan`) sur la récompense ajustée $\hat{r}$ et qu'on évalue la politique déterministe obtenue à la fois sous $\hat{r}$ et sous la vraie récompense cachée $r^*$ :

<!--en:00918c00-->
- **Exploitation de l'angle mort :** sous $\hat{r}$, le plus court chemin $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$ traversant tout droit les deux cases dangereuses obtient $-0.03$ (battant le score $-0.24$ du vrai chemin optimal), mais subit un score catastrophique de **$-2.11$** sous $r^*$.

<!--en:0c50eab9-->
- Sur 24 jeux de données de préférences indépendants, la planification sur $\hat{r}$ traverse les dangers sur 19 jeux de données et boucle indéfiniment sur 4.

<!--en:0ea9374f-->
::: {.slide title="L'objectif régularisé par divergence KL pour une décision unique"}

<!--en:1eacb2e4-->
[Régularisation KL]{.kicker}

<!--en:7df0ddae-->
- **Optimum incliné exponentiellement :** pour tout $\beta > 0$, $\pi^\star(a) = \frac{1}{Z}\,\pi_{\textrm{ref}}(a)\,e^{r(a)/\beta}$ avec la fonction de partition $Z = \sum_{a'} \pi_{\textrm{ref}}(a')\,e^{r(a')/\beta}$.

<!--en:046f5163-->
- **Valeur optimale exacte :** d'après l'inégalité de Gibbs, toute politique $\pi$ atteint une valeur d'objectif $\beta \log Z - \beta D_{\textrm{KL}}(\pi \Vert \pi^\star) \le \beta \log Z$.

<!--en:a321ffd1-->
::: {.slide title="Visualiser l'inclinaison exponentielle selon la température"}

<!--en:31c05391-->
[Géométrie de l'inclinaison]{.kicker}

<!--en:b4fd3b32-->
- La politique optimale $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ **repondère** la distribution de référence plutôt que de classer les actions selon la seule récompense :
  - **Conservation du support :** toute action vérifiant $\pi_{\textrm{ref}}(a) = 0$ conserve $\pi^\star(a) = 0$, quelle que soit $r(a)$.
  - **Inclinaison douce ($\beta = 2$) :** le creux de $\pi_{\textrm{ref}}$ en $a_2$ subsiste dans $\pi^\star$ ($D_{\textrm{KL}} = 0.15\text{ nats}$).
  - **Inclinaison forte ($\beta = 0.2$) :** la masse se concentre sur l'action la plus rémunératrice $a_5$ ($D_{\textrm{KL}} = 1.84\text{ nats}$).

<!--en:b2c31340-->
::: {.slide title="Vérification numérique par montée de gradient exponentiée"}

<!--en:7433f6af-->
[Vérification]{.kicker}

<!--en:abb9a2c7-->
L'exécution de la montée de gradient exponentiée itérative $\pi \leftarrow \pi \odot \exp\big(\eta(r - \beta \log(\pi/\pi_{\textrm{ref}}))\big)$ confirme la forme fermée $\pi^\star$ et la valeur de log-partition $\beta \log Z$ à la précision machine :

<!--en:fcf3c642-->
::: {.slide title="Quatre conséquences structurelles de la forme fermée"}

<!--en:53d05ada-->
[Propriétés unificatrices]{.kicker}

<!--en:1620a229-->
| Propriété / Limite | Spécialisation mathématique de $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ | Conséquence pour l'apprentissage par renforcement |

<!--en:cf62aa33-->
| **1. Limite non régularisée ($\beta \to 0$)** | Concentration sur $\operatorname{argmax}_{a \in \textrm{supp}(\pi_{\textrm{ref}})} r(a)$ | Sans pénalité, la politique optimale est déterministe |

<!--en:728a8b23-->
| **2. Forte pénalité ($\beta \to \infty$)** | $\pi^\star(a) \to \pi_{\textrm{ref}}(a)$ avec $D_{\textrm{KL}} \to 0$ | $\beta$ interpole continûment de $\pi_{\textrm{ref}}$ à l'argmax glouton |

<!--en:4117a45c-->
| **3. Référence uniforme ($\pi_{\textrm{ref}} = 1/|\mathcal{A}|$)** | $-D_{\textrm{KL}}(\pi \Vert \textrm{unif}) = H(\pi) - \log |\mathcal{A}| \implies \pi^\star = \textrm{softmax}(r/\beta)$ | RL à entropie maximale (§{sec_sac} SAC) et exploration de Boltzmann |

<!--en:469539a3-->
| **4. Forme variationnelle bayésienne** | Loi a priori $\pi_{\textrm{ref}}(a) \times$ vraisemblance $e^{r(a)/\beta} / Z = \textrm{Posterior } \pi^\star(a)$ | Commande vue comme inférence et optimisation directe des préférences (§{sec_rl_sequences}) |

<!--en:4bb0eb0d-->
::: {.slide title="La frontière concave récompense-divergence"}

<!--en:d58e6851-->
[Frontière de Pareto]{.kicker}

<!--en:f31ba800-->
- Balayer $\beta$ de $10^{1.5}$ jusqu'à $10^{-1.5}$ trace la **frontière récompense-divergence** : la récompense espérée maximale atteignable pour chaque budget KL $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$.

<!--en:ca92b4a5-->
- La frontière est strictement croissante et concave de pente $\beta$, et s'achève en $\log(1/\pi_{\textrm{ref}}(a^*)) = \log(1/0.15) = 1.90\text{ nats}$.

<!--en:1f231e5f-->
- **Échantillonnage du meilleur parmi $N$ :** tirer $N$ échantillons selon $\pi_{\textrm{ref}}$ et garder celui de meilleur score progresse le long de ce même axe avec $D_{\textrm{KL}} \le \log N - (N-1)/N$ ($\approx 1.83\text{ nats}$ pour $N=16$).

<!--en:cec7dca3-->
::: {.slide title="Région de confiance face à la pénalité fixe et sens de la KL"}

<!--en:55980d3b-->
[Distinctions essentielles]{.kicker}

<!--en:efb1c591-->
- **Région de confiance mobile (§{sec_ppo}) face à la pénalité fixe (§{sec_regularized}) :** pénaliser la divergence vers l'*itéré précédent* $\pi_k$ accumule les inclinaisons $\pi_k(a) \propto \pi_{\textrm{ref}}(a) e^{k\,r(a)/\tilde{\beta}}$ et converge malgré tout vers l'argmax glouton ; seule une référence **figée** $\pi_{\textrm{ref}}$ modifie la destination.

<!--en:053aa4f3-->
- **KL inverse et KL directe :** la KL inverse $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ étouffe exponentiellement les mauvaises actions ($\propto e^{-\Delta(a)/\beta}$), tandis que la KL directe maintient un plancher linéaire ($\approx \beta / \Delta(a)$).

<!--en:dda07cdb-->
::: {.slide title="Décisions multi-pas : pourquoi incliner selon la valeur souple ?"}

<!--en:77a6a3fc-->
[Des bandits aux MDP]{.kicker}

<!--en:1d675221-->
Dans un MDP séquentiel où $-\beta D_{\textrm{KL}}(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t))$ est facturée à chaque pas, combien vaut l'état suivant $s'$ ?

<!--en:56269d08-->
- **Démonstration à deux pas :** supposons que la décision à 5 actions pour $\beta = 2$ soit le dernier pas : sa meilleure action rapporte $r_{\max} = 3.0$, mais la politique optimale pénalisée n'y obtient que la valeur souple $V_{\textrm{next}} = \beta \log Z = 1.44$.

<!--en:dc6d0d97-->
- Un pas plus tôt, l'agent choisit entre entrer dans cet état ($r=0$) ou s'arrêter ($r=2$) :

<!--en:26beb1ea-->
- **Leçon :** incliner la première décision par le maximum strict $3.0$ fait entrer trop souvent et dégrade la valeur de l'objectif ($1.592 < 1.740$). Chaque pas doit incliner par la **valeur souple** $\beta \log Z$, qui intègre toutes les récompenses futures *et* toutes les pénalités KL futures.

<!--en:82061e68-->
::: {.slide title="Itération sur les valeurs souple dans les processus de décision markoviens"}

<!--en:63e30298-->
[La mise à jour de Bellman souple]{.kicker}

<!--en:9a4ac249-->
La forme fermée en chaque état remplace le $\max_a$ strict de l'itération sur les valeurs par un **log-sum-exp** pondéré par la référence :

<!--en:c9412cea-->
Comme $m_\beta(Q) = \beta \log \sum_a \pi_{\textrm{ref}}(a) e^{Q(a)/\beta}$ est monotone et équivariant par translation ($m_\beta(Q + c) = m_\beta(Q) + c$), l'opérateur de Bellman souple est une **$\gamma$-contraction** en norme $\|\cdot\|_\infty$ pour tout $\beta > 0$.

<!--en:01fdfcc2-->
::: {.slide title="Vrai retour et retour ajusté selon le budget KL"}

<!--en:def8f603-->
[Courbe de suroptimisation]{.kicker}

<!--en:eeb397a5-->
- Résoudre `soft_v` sur la récompense ajustée $\hat{r}$ pour 36 températures $\beta \in [10^{-2.5}, 10^1]$ trace la courbe classique de **suroptimisation en RLHF** (Gao et al., 2023) :
  - **Retour ajusté (orange) :** croît de façon monotone lorsque $\beta$ diminue et que la KL de trajectoire augmente.
  - **Vrai retour (bleu) :** grimpe de $-0.12$ ($\pi_{\textrm{ref}}$) jusqu'à un pic de **$+0.53$ à $3.7\text{ nats}$** (proche de $V^* = +0.59$), puis plonge à **$-1.83$** lorsque la politique emprunte le couloir de danger non mesuré.

<!--en:90573b49-->
::: {.slide title="Vérification des acquis : façonnage, seuils et meilleur parmi N"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:d1855d6f-->
Résoudre ces trois questions à partir de la théorie de la section :

<!--en:6a85c1aa-->
1. **Invariance par ligne de base sur l'instruction :** dans l'apprentissage de préférences pour LLM, pourquoi remplacer $r(x, y)$ par $r(x, y) + f(x)$ pour toute fonction $f(x)$ de l'instruction laisse-t-il inchangées à la fois la vraisemblance de Bradley-Terry et la politique inclinée $\pi^\star(y \mid x)$ ?

<!--en:9dc8b00d-->
2. **Seuil d'exploitation d'une faille :** sur une instruction $x$, la politique de référence préfère une réponse normale à une réponse « prudente » avec un log-rapport de cotes de $4$ ($\pi_{\textrm{ref}}(\textrm{hedge})/\pi_{\textrm{ref}}(\textrm{normal}) = e^{-4}$), mais un modèle de récompense défaillant accorde $+1$ de récompense supplémentaire à la réponse prudente. Pour quelles valeurs de $\beta$ la politique $\pi^\star$ préfère-t-elle la réponse normale ?

<!--en:2d312fd4-->
3. **Choix de $\beta$ :** pourquoi un algorithme optimisant $\hat{r}(s,a) - \beta D_{\textrm{KL}}$ ne peut-il jamais détecter le pic du vrai retour à partir de ses propres métriques d'entraînement ?

<!--en:557b98b6-->
**Réponses :**

<!--en:b59d0328-->
1. Les deux réponses comparées partagent la même instruction $x$, de sorte que $f(x)$ s'annule dans $r(x,y) - r(x,y')$ ; dans $\pi^\star(y \mid x)$, le facteur $e^{f(x)/\beta}$ se met en facteur dans la fonction de partition $Z(x)$.

<!--en:11c99464-->
2. Le rapport de cotes incliné vérifie $e^{-4} e^{1/\beta} < 1 \iff 1/\beta < 4 \iff \mathbf{\beta > 0.25}$.

<!--en:4c3f9ad7-->
3. Le retour ajusté $\hat{J}(\pi_\beta)$ croît mathématiquement de façon monotone lorsque $\beta$ diminue ; détecter le vrai pic exige un évaluateur indépendant mis de côté ou un vérificateur externe.

<!--en:a33515aa-->
::: {.slide title="Résumé : régularisation KL et optimisation des préférences"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:262c078a-->
| Concept / Composant | Forme mathématique | Rôle principal et comportement pratique |

<!--en:617e5225-->
| **Modèle de Bradley-Terry** | $P(\tau \succ \tau') = \sigma(r(\tau) - r(\tau'))$ | Ajuste la récompense $\hat{r}$ à des comparaisons par paires à un potentiel $\Phi$ près |

<!--en:7968d417-->
| **Détournement de la récompense** | $\operatorname{argmax}_\pi J_{\hat{r}}(\pi)$ | Exploite les paires état-action à faible support où $\hat{r}$ n'a pas mesuré les pénalités |

<!--en:d81e9729-->
| **Optimum incliné ($\pi^\star$)** | $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ | Maximiseur exact de $\mathbb{E}_\pi[r] - \beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$, de valeur $\beta \log Z$ |

<!--en:e877f9c3-->
| **Mise à jour de Bellman souple** | $V_\beta(s) = \beta \log \sum_a \pi_{\textrm{ref}}(a \mid s) e^{Q_\beta(s,a)/\beta}$ | $\gamma$-contraction étendant la régularisation KL aux MDP séquentiels multi-pas |

<!--en:14f63fd9-->
| **Compromis sur le budget KL** | $\beta$ modéré ($3.7\text{ nats}$ sur la grille) | Capte le vrai gain ($+0.53$) avant l'effondrement hors distribution ($-1.83$) |
