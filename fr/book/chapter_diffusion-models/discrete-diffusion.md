<!--en:17747603-->
# Diffusion discrète

<!--en:9859e393-->
Tous les modèles des sections précédentes reposaient sur l'ajout d'un bruit gaussien à des vecteurs continus : points de $\mathbb{R}^2$, intensités de pixels ou variables latentes d'autoencodeur. Les séquences discrètes telles que les jetons textuels, le code source ou les jetons d'image quantifiés ne peuvent pas être perturbées par l'addition de petits nombres réels. Tandis que les modèles autorégressifs (:numref:`sec_gpt`) génèrent $L$ jetons en $L$ passes avant séquentielles de gauche à droite, les modèles de diffusion discrète génèrent plusieurs jetons en parallèle à chaque évaluation du réseau en tirant parti d'un contexte bidirectionnel.

<!--en:26a59434-->
Pour définir une diffusion sur un vocabulaire fini, :citet:`Hoogeboom.Nielsen.Jaini.ea.2021` et :citet:`Austin.Johnson.Ho.ea.2021` ont remplacé la perturbation gaussienne par une chaîne de Markov à états discrets gouvernée par des matrices de transition $\mathbf{Q}_t$. Sur le texte et les codes discrets, le processus de corruption le plus efficace est le *noyau absorbant (de masquage)*, qui remplace indépendamment chaque jeton par un symbole de masque $[\textrm{M}]$ jusqu'à l'effacement complet de la séquence. Sous cette chaîne absorbante, la borne inférieure variationnelle de la :numref:`sec_diffusion-design-space` se simplifie en un objectif d'entropie croisée masquée pondérée :cite:`Sahoo.Arriola.Schiff.ea.2024,Shi.Han.Wang.ea.2024`. Dans cette section, nous établissons la chaîne de Markov absorbante et sa borne variationnelle, analysons l'erreur d'indépendance commise lors du démasquage simultané de plusieurs jetons en parallèle sur une version quantifiée à deux jetons du mélange à trois modes ainsi que sur des images binaires de Fashion-MNIST, et relions la diffusion masquée aux modèles de langage autorégressifs et masqués (:numref:`sec_transformer` et :numref:`sec_gpt`).

<!--en:a18c4881-->
## Corruption de jetons

<!--en:6038689a-->
Nous exigeons d'un processus direct sur des jetons ce que fournissait la chaîne gaussienne de la :numref:`sec_diffusion-gaussian-paths` : des distributions marginales et a posteriori sous forme analytique fermée, ainsi qu'un état final ne conservant aucune information sur les données.

<!--en:965725d3-->
### Matrices de transition

<!--en:71b55519-->
Commençons par un changement de notation. Pour nous conformer aux articles consacrés à la diffusion discrète, $t = 1, \ldots, T$ désigne désormais un entier comptant les étapes, rôle que jouait $k$ pour la chaîne gaussienne. Le réseau reçoit toujours $t/T$, l'instant mesuré sur l'horloge du chapitre.

<!--en:cd5d66ac-->
Supposons qu'un jeton prenne l'une de $K$ valeurs possibles, représentée par un vecteur ligne one-hot $\mathbf{x} \in \{0, 1\}^K$. Le bruit appliqué à un jeton consiste en un changement aléatoire de sa valeur, régi par des *matrices de transition* $\mathbf{Q}_t \in [0, 1]^{K \times K}$ dont chaque ligne somme à un : $[\mathbf{Q}_t]_{ij}$ est la probabilité de passer de la valeur $i$ à la valeur $j$ à l'étape $t$. Ce sont les matrices stochastiques par lignes des méthodes de Monte-Carlo par chaînes de Markov (:numref:`sec_mdl-bayes-mcmc`) : une distribution est un vecteur ligne que l'on multiplie à droite par $\mathbf{Q}_t$. Ainsi,

<!--en:3c1676ba-->
où $\mathrm{Cat}(\mathbf{x}; \mathbf{p})$ désigne la loi catégorielle de vecteur de probabilités $\mathbf{p}$, ici la ligne de $\mathbf{Q}_t$ sélectionnée par la valeur courante. Une séquence de $L$ jetons est corrompue en exécutant la chaîne indépendamment en chaque position. Composer deux transitions revient à multiplier leurs matrices ; par récurrence sur $t$, la loi marginale après $t$ étapes s'écrit donc

<!--en:94675da4-->
La distribution a posteriori d'une étape connaissant ses deux extrémités découle de la formule de Bayes et de la propriété de Markov,

<!--en:5ec85c22-->
où $\odot$ désigne le produit élément par élément : chaque prédécesseur possible est pondéré à la fois par sa probabilité sachant le point de départ et par sa probabilité de conduire à l'état observé $\mathbf{x}_t$.

<!--en:a6ee19f1-->
Un jeton binaire qui bascule avec une probabilité $0.1$ à chaque étape illustre le fonctionnement de cette distribution a posteriori. Ici, $\mathbf{Q}_1 = \mathbf{Q}_2 = \left(\begin{smallmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{smallmatrix}\right)$. Partons de la première valeur, $\mathbf{x}_0 = (1, 0)$, et supposons qu'au bout de deux étapes le jeton affiche la seconde valeur, $\mathbf{x}_2 = (0, 1)$. Cet événement se produit avec la probabilité $0.9 \cdot 0.1 + 0.1 \cdot 0.9 = 0.18$, qui constitue le dénominateur. Pour l'état intermédiaire, on a $\mathbf{x}_2 \mathbf{Q}_2^\top = (0.1, 0.9)$ et $\mathbf{x}_0 \bar{\mathbf{Q}}_1 = (0.9, 0.1)$. Leur produit élément par élément vaut $(0.09, 0.09)$, et la division par $0.18$ donne $(1/2, 1/2)$. Le jeton a basculé une fois, et sachant les deux extrémités, ce basculement a autant de chances de s'être produit lors de la première étape que lors de la seconde.

<!--en:2d2af037-->
### Le noyau absorbant

<!--en:51bd260e-->
La borne requiert une expression explicite de $\bar{\mathbf{Q}}_t$, et l'échantillonneur un état initial connu. Le *noyau absorbant* introduit par :citet:`Austin.Johnson.Ho.ea.2021` répond à ces deux exigences. Il enrichit le vocabulaire d'une valeur supplémentaire, le *masque* $[\textrm{M}]$, et y envoie chaque jeton avec une probabilité $\beta_t$ à l'étape $t$ ; un jeton masqué demeure masqué :

<!--en:4758fb21-->
où $\mathbf{1}$ est le vecteur colonne composé de uns et $\mathbf{e}_{\textrm{M}}$ le vecteur colonne one-hot associé au masque, de sorte que chaque ligne de $\mathbf{1} \mathbf{e}_{\textrm{M}}^\top$ concentre toute sa masse sur le masque.

<!--en:ce437910-->
Les produits de telles matrices se simplifient immédiatement. Posons $\mathbf{P} = \mathbf{1} \mathbf{e}_{\textrm{M}}^\top$. Comme $\mathbf{e}_{\textrm{M}}^\top \mathbf{1} = 1$, nous avons $\mathbf{P}^2 = \mathbf{P}$, et par conséquent $(a\mathbf{I} + b\mathbf{P})(c\mathbf{I} + d\mathbf{P}) = ac\, \mathbf{I} + (ad + bc + bd)\, \mathbf{P}$. Lorsque $a + b = c + d = 1$, le second coefficient vaut $1 - ac$, si bien que le coefficient de $\mathbf{I}$ se multiplie le long de la chaîne. Posons $\bar{\alpha}_t = \prod_{s \leq t} (1 - \beta_s)$, soit le même produit que pour la chaîne gaussienne de la :numref:`sec_diffusion-gaussian-paths`. Il représentait alors le carré du poids du point non bruité ; il revêt ici une signification plus directe, la probabilité qu'un jeton survive à $t$ étapes sans être masqué. On obtient alors

<!--en:1cf6454b-->
La chaîne ne confond jamais un jeton avec un autre ; elle ne fait qu'effacer. Un calendrier vérifiant $\bar{\alpha}_T = 0$ aboutit à la séquence entièrement masquée (:numref:`fig_diffusion-masking`), qui ne porte plus aucune information sur les données, tout comme la chaîne gaussienne aboutit au bruit pur. L'autre choix courant, le *noyau uniforme*, rééchantillonne uniformément un jeton dans le vocabulaire :cite:`Hoogeboom.Nielsen.Jaini.ea.2021` (exercice :exref:`ex_discrete-diffusion-uniform-kernel`).

<!--en:b888af41-->
![La chaîne absorbante sur neuf jetons. Dans le sens direct, chaque jeton est remplacé indépendamment par le masque (représenté par ?) avec une probabilité $\beta_t$ par étape et reste masqué ; après $T$ étapes, tous les jetons sont masqués. Dans le sens inverse, le modèle prédit les jetons masqués à partir de la séquence partiellement masquée, et un jeton révélé n'est jamais modifié.](../img/mdl-diffusion-masking.svg)

<!--en:69e1ef78-->
Nous utilisons désormais le noyau absorbant. Il a donné les meilleures vraisemblances sur le texte dans les comparaisons d'Austin et al., et sa distribution a posteriori est d'une simplicité maximale. Il comporte toutefois une contrepartie. En sens inverse, la chaîne ne fait que révéler des jetons, de sorte que l'échantillonneur s'engage définitivement sur chaque jeton qu'il écrit, tout comme le fait un modèle de gauche à droite. Les chaînes qui rééchantillonnent les jetons, telles que le noyau uniforme, ainsi que les échantillonneurs qui remasquent des jetons déjà révélés, tels que ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025`, peuvent quant à eux corriger une erreur précoce (:numref:`sec_diffusion-further-reading`).

<!--en:76511b7f-->
## La borne masquée

<!--en:288b968e-->
Pour entraîner une chaîne inverse, il nous faut une fonction de perte, et la borne variationnelle de la :numref:`sec_diffusion-design-space` nous en fournit une.

<!--en:ff7849fa-->
### La même borne, une cible différente

<!--en:3118e594-->
Le modèle inverse est une chaîne de Markov $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ démarrant de la séquence intégralement masquée. La :numref:`sec_diffusion-design-space` a majoré la log-vraisemblance négative d'une telle chaîne par

<!--en:e85c4b9b-->
C'est l'opposé de la borne inférieure de l'évidence de la :numref:`sec_mdl-latent-em-elbo`, en prenant la chaîne directe comme distribution variationnelle. Son obtention n'ayant fait appel qu'à la propriété de Markov et à la formule de Bayes, elle s'applique telle quelle aux jetons.

<!--en:a633538f-->
Ce qui change, c'est la cible. Pour un bruit gaussien, le réseau prédisait le bruit, la vitesse ou le point propre, chacun étant une fonction affine d'une même moyenne a posteriori $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ (:numref:`sec_diffusion-denoising`). Pour un jeton encodé en one-hot, cette moyenne a posteriori est le vecteur des probabilités des valeurs que peut prendre le jeton propre ; prédire cette distribution constitue donc l'analogue discret du modèle de débruitage par lequel ce chapitre s'est ouvert. Suivant :citet:`Austin.Johnson.Ho.ea.2021`, le réseau produit en chaque position $i$ une distribution $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ sur les valeurs propres sachant l'ensemble de la séquence corrompue, et la transition inverse moyenne la véritable distribution a posteriori selon cette prédiction,

<!--en:fd2a5c6e-->
position par position, la prédiction en une position non masquée étant prise égale au jeton observé. Pour un jeton unique, une prédiction parfaite restitue exactement la vraie transition inverse (exercice :exref:`ex_discrete-diffusion-two-forms`a). Pour une séquence, elle accuse toutefois une limite : les positions révélées au cours d'une même étape sont tirées indépendamment les unes des autres, alors que la véritable transition inverse les tire conjointement. Une grande partie de cette section est consacrée au coût de cette approximation.

<!--en:3042d67f-->
### La distribution a posteriori de la chaîne absorbante

<!--en:44d7502f-->
**Proposition (distribution a posteriori de la chaîne absorbante).** *Sous le noyau absorbant avec $\beta_1 > 0$, de sorte que $\bar{\alpha}_t < 1$ pour tout $t \geq 1$, considérons une position de valeur propre $\mathbf{x}_0 \neq [\textrm{M}]$. Si $\mathbf{x}_t = \mathbf{x}_0$, alors $\mathbf{x}_{t-1} = \mathbf{x}_0$ avec probabilité un. Si $\mathbf{x}_t = [\textrm{M}]$, alors*

<!--en:1acf3433-->
*et aucune autre valeur n'a de probabilité strictement positive.*

<!--en:990f78fb-->
**Démonstration.** Évaluons l':eqref:`eq_diffusion-discrete-posterior` à l'aide de l':eqref:`eq_diffusion-absorbing-kernel` et de l':eqref:`eq_diffusion-discrete-qbar`. Le vecteur $\mathbf{x}_0 \bar{\mathbf{Q}}_{t-1}$ place une masse $\bar{\alpha}_{t-1}$ sur $\mathbf{x}_0$ et $1 - \bar{\alpha}_{t-1}$ sur le masque, de sorte que seuls ces deux prédécesseurs sont possibles. Si $\mathbf{x}_t = \mathbf{x}_0$, le vecteur $\mathbf{x}_t \mathbf{Q}_t^\top$ a pour coordonnée $1 - \beta_t$ en $\mathbf{x}_0$ et $0$ sur le masque, car un masque ne redevient jamais un jeton ; la distribution a posteriori est donc une masse de Dirac. Si $\mathbf{x}_t = [\textrm{M}]$, les coordonnées valent $\beta_t$ en $\mathbf{x}_0$ et $1$ sur le masque, de sorte que la distribution a posteriori non normalisée attribue $\bar{\alpha}_{t-1}\beta_t$ à $\mathbf{x}_0$ et $1 - \bar{\alpha}_{t-1}$ au masque. Leur somme, $1 - \bar{\alpha}_{t-1}(1 - \beta_t) = 1 - \bar{\alpha}_t$, donne le dénominateur $q(\mathbf{x}_t = [\textrm{M}] \mid \mathbf{x}_0)$, avec $\bar{\alpha}_{t-1}\beta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$. $\blacksquare$

<!--en:c12e5b76-->
Un pas en arrière, un jeton masqué reste donc masqué ou revient à sa valeur propre. Le modèle inverse de l':eqref:`eq_diffusion-x0-parameterization` recopie par conséquent les positions non masquées de $\mathbf{x}_t$ et remplace indépendamment chaque position masquée par un tirage suivant $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ avec la probabilité de démasquage correspondante.

<!--en:8d1277d7-->
### Une entropie croisée pondérée

<!--en:48424cae-->
Le modèle inverse recopie ce qui est visible et ne remplit que les masques, si bien que seules les positions masquées peuvent contribuer à la borne. Le résultat suivant, établi sous cette forme par :citet:`Sahoo.Arriola.Schiff.ea.2024` et :citet:`Shi.Han.Wang.ea.2024`, est le résultat central de la section : ce coût prend la forme d'une entropie croisée.

<!--en:bf6e837c-->
**Proposition (borne de diffusion masquée).** *Pour le noyau absorbant vérifiant $\bar{\alpha}_0 = 1$, $\bar{\alpha}_t < 1$ pour $t \geq 1$ et $\bar{\alpha}_T = 0$, associé au modèle inverse décrit ci-dessus,*

<!--en:5fb06c66-->
**Démonstration.** Le terme a priori s'annule : $\bar{\alpha}_T = 0$ fait de $q(\mathbf{x}_T \mid \mathbf{x}_0)$ la masse ponctuelle sur la séquence entièrement masquée, qui coïncide avec $p(\mathbf{x}_T)$. Comme $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ et $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ se factorisent toutes deux selon les positions, chaque divergence se décompose en la somme des divergences par position. En une position non masquée, les deux distributions sont la même masse ponctuelle et la divergence est nulle. En une position masquée, posons $w_t = (\bar{\alpha}_{t-1} - \bar{\alpha}_t) / (1 - \bar{\alpha}_t)$. La vraie distribution a posteriori place $1 - w_t$ sur le masque et $w_t$ sur $\mathbf{x}_0^i$ ; le modèle place $1 - w_t$ sur le masque et $w_t\, p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ sur les jetons ; par suite,

<!--en:f437fce7-->
Cela traite les étapes $t = 2, \ldots, T$. Le terme de reconstruction vaut $\mathbb{E}[-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0 \mid \mathbf{x}_1)]$. Puisque $w_1 = (1 - \bar{\alpha}_1)/(1 - \bar{\alpha}_1) = 1$, le modèle remplace chaque position masquée à l'étape $1$ par un tirage suivant $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_1)$ et recopie les autres ; ce terme est donc égal à la somme des $-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_1)$ sur les positions masquées, ce qui correspond exactement au terme $t = 1$ de la somme. $\blacksquare$

<!--en:e834479c-->
On reconnaît la perte d'un modèle de langage masqué à deux différences près : le taux de masquage parcourt tous les niveaux, de zéro jusqu'à la séquence entière, au lieu de rester fixé à une valeur unique, et chaque niveau reçoit son propre poids. Divisée par $\log 2$ et par le nombre de jetons, la borne s'interprète comme une longueur de code en bits par jeton (:numref:`sec_mdl-coding-compression`), unité dans laquelle nous la lirons sur les images.

<!--en:94dcb8ab-->
Sous le *calendrier linéaire* $\bar{\alpha}_t = 1 - t/T$, une fraction $t/T$ des jetons est masquée à l'étape $t$, et $w_t = (1/T)/(t/T) = 1/t$. Une erreur commise sur une séquence fortement masquée pèse moins que la même erreur sur une séquence faiblement masquée. Comme le nombre de positions masquées croît proportionnellement à $t$, chaque étape porte le même nombre pondéré espéré de positions masquées, soit $L/T$ pour $L$ jetons ; les étapes ne se distinguent que par la difficulté à prédire leurs jetons masqués.

<!--en:1c449fd9-->
Cette somme est également une somme de Riemann. Notons $\ell(\mathbf{x}_0, \mathbf{x})$ l'entropie croisée sur les positions masquées de $\mathbf{x}$, c'est-à-dire la somme interne de l':eqref:`eq_diffusion-masked-loss`, et faisons tendre $T \to \infty$ avec $\bar{\alpha}_t = \bar{\alpha}(t/T)$ pour une fonction décroissante sur l'horloge du chapitre, reliant les données à l'instant $0$ à la séquence entièrement masquée à l'instant $1$. Comme $t$ compte désormais les étapes, nous notons $\tau = t/T$ le temps continu. On a alors $w_t \approx -\bar{\alpha}'(\tau)/(T(1 - \bar{\alpha}(\tau)))$. Son facteur $1/T$ représente la largeur $d\tau$ d'un pas, de sorte que la borne tend vers

<!--en:9dfab90c-->
Effectuons maintenant le changement de variable vers la probabilité de masquage $u = 1 - \bar{\alpha}(\tau)$ (dans cette section, $u$ désigne une probabilité et non une vitesse). Comme $du = -\bar{\alpha}'(\tau)\, d\tau$, l'intégrale devient

<!--en:13dd5814-->
où $\mathbb{E}_u$ masque chaque jeton indépendamment avec la probabilité $u$. Pour un réseau informé de la probabilité de masquage plutôt que du temps, cette limite ne dépend plus du calendrier : c'est la contrepartie discrète de l'invariance au calendrier de la borne gaussienne (:numref:`sec_diffusion-design-space`) :cite:`Kingma.Salimans.Poole.ea.2021`.

<!--en:60bfca58-->
En réalité, le réseau optimal n'a besoin ni de l'un ni de l'autre. Le choix des positions masquées résulte de tirages aléatoires indépendants qui ne consultent jamais la valeur des jetons. Une fois que l'entrée indique quelles positions sont masquées et ce que contiennent les autres, le temps n'apporte aucune information supplémentaire sur les jetons cachés. La meilleure prédiction en une position masquée, à savoir la loi conditionnelle de son jeton sachant les jetons visibles, ne dépend donc aucunement du temps :cite:`Ou.Nie.Xue.ea.2025` (exercice :exref:`ex_discrete-diffusion-time-agnostic`).

<!--en:e87b8afb-->
Les lecteurs d'articles récents rencontreront cette limite sous une autre forme : une *chaîne de Markov en temps continu* qui masque chaque jeton survivant au taux $-\bar{\alpha}'(\tau)/\bar{\alpha}(\tau)$ :cite:`Campbell.Benton.DeBortoli.ea.2022`, inversée à l'aide des rapports de probabilités entre séquences ne différant que d'un seul jeton :cite:`Lou.Meng.Ermon.2024`. Pour le noyau absorbant, un tel rapport s'écrit comme le produit d'une fonction connue du temps par la loi conditionnelle propre que prédit notre réseau :cite:`Ou.Nie.Xue.ea.2025`, si bien que les deux points de vue entraînent le même objet.

<!--en:8f35283e-->
La fonction `masked_loss` estime la borne à l'aide d'une étape $t$ tirée par séquence, étant donné le calendrier `alpha_bar` (les valeurs $\bar{\alpha}_0, \ldots, \bar{\alpha}_T$) et l'indice `mask_id` du masque ; le facteur $T$ fait d'une étape tirée uniformément un estimateur sans biais de la somme sur les étapes. La sommation porte sur tous les axes après le premier, ce qui permet aux paires de jetons et aux images de partager la même fonction. Nos réseaux continuent de recevoir $t/T$ afin de préserver les interfaces du chapitre ; l'exercice :exref:`ex_discrete-diffusion-time-agnostic` mesure à quel point le modèle entraîné sur les paires s'en sert peu.

<!--en:abad2af4-->
## Échantillonnage par démasquage

<!--en:4906586e-->
Un réseau entraîné fournit une distribution en chaque position masquée. La génération doit décider quelles positions remplir, et à quel moment.

<!--en:abd82a27-->
### Révélations parallèles et erreur d'indépendance

<!--en:b91d9d37-->
La génération part de la séquence entièrement masquée. À l'étape $t$, une passe avant fournit $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ en chaque position masquée ; chacune tire alors un jeton candidat et l'accepte avec la probabilité $w_t$. Comme pour les échantillonneurs gaussiens de la :numref:`sec_diffusion-samplers`, nous préférons éviter de dépenser $T$ évaluations du réseau ; nous choisissons donc des niveaux $T = t_0 > t_1 > \cdots > t_S = 0$ et sautons de l'un à l'autre. Sauter des niveaux revient à composer les noyaux et, d'après la réduction établie plus haut, un produit de noyaux absorbants demeure absorbant. La chaîne plus grossière conserve ainsi les lois marginales de l':eqref:`eq_diffusion-discrete-qbar` en ses niveaux, et la proposition s'y applique sans modification : la fonction `unmask` saute de $t_k$ à $t_{k+1}$ en révélant chaque jeton masqué avec la probabilité $(\bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}) / (1 - \bar{\alpha}_{t_k})$.

<!--en:0a499ed3-->
Les décisions de révélation ne consultent jamais le réseau, de sorte que nous pouvons déterminer à l'avance le moment où chaque jeton apparaît. Les probabilités de rester masqué, $(1 - \bar{\alpha}_{t_{k+1}})/(1 - \bar{\alpha}_{t_k})$, se multiplient au fil des sauts et se télescopent : un jeton demeure masqué au niveau $t_k$ avec la probabilité $1 - \bar{\alpha}_{t_k}$, tout comme dans la chaîne directe. Il est par conséquent révélé lors du saut $k$, pour $k = 0, \ldots, S - 1$, avec la probabilité $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$, indépendamment des autres positions.

<!--en:3b3d2d0f-->
La prédiction du réseau se factorise sur les positions. Les jetons révélés au cours d'un même saut sont donc tirés indépendamment les uns des autres, chacun suivant sa propre distribution prédite, tandis que les jetons révélés lors de sauts distincts sont tirés successivement, chacun conditionnellement à ceux déjà révélés. Quel est le prix de cette indépendance ? Commençons par le plus petit cas où elle peut avoir un coût : deux jetons.

<!--en:4ce8897c-->
L'exemple fil conducteur du chapitre nous les fournit. Il s'agit du mélange de trois gaussiennes dans le plan de moyennes $(-2.5, -1.5)$, $(2.5, -1.5)$ et $(0, 2.5)$, de poids $0.5$, $0.3$ et $0.2$, et d'écart-type $0.5$ (:numref:`sec_diffusion-denoising`). Quantifier le plan sur une grille $32 \times 32$ couvrant $[-5, 5]^2$ transforme chaque échantillon en une paire de jetons, les indices de sa cellule selon les deux axes. La table de probabilités $p$ des paires présente trois amas, un par mode. Ses lois marginales $p^1$ et $p^2$ présentent trois bosses le long du premier axe mais seulement deux le long du second, puisque deux des modes partagent la même ordonnée. Le produit des marginales, $p^1 \otimes p^2$, tire les deux jetons indépendamment et place un amas à chaque intersection d'une bosse de l'une avec une bosse de l'autre : six amas au total, dont trois là où ne figure aucune donnée.

<!--en:9229e90e-->
Prenons à présent un réseau *exact*, dont la prédiction en chaque position masquée coïncide avec la vraie loi conditionnelle de ce jeton sachant les jetons démasqués. Avec $S$ sauts égaux sous le calendrier linéaire, $\Delta_k = 1/S$ pour chaque saut, de sorte que les deux jetons sont révélés au cours du même saut avec la probabilité $S \cdot (1/S)^2 = 1/S$, auquel cas la paire est tirée selon $p^1 \otimes p^2$. Dans le cas contraire, un jeton est d'abord tiré selon sa loi marginale puis l'autre ultérieurement selon sa loi conditionnelle, et la paire suit $p$. L'échantillonneur tire donc selon le mélange

<!--en:98d9a40f-->
En distance en variation totale, égale à la moitié de la somme des valeurs absolues des écarts entre deux tables de probabilités, ce mélange se situe à une distance $\mathrm{TV}(p^1 \otimes p^2, p)/S$ de $p$. L'erreur décroît en raison inverse du nombre d'étapes et croît avec la dépendance mutuelle entre les jetons.

<!--en:aa78435a-->
Nous pouvons prévoir l'erreur à une seule étape avant le moindre calcul numérique. Les trois amas fantômes du produit reçoivent $0.5 \cdot 0.2 + 0.3 \cdot 0.2 + 0.2 \cdot 0.8 = 0.32$ de la masse, ce qui correspondrait exactement à la variation totale si les amas ne se chevauchaient pas. Les probabilités des cellules se factorisant en intégrales gaussiennes unidimensionnelles, la cellule ci-dessous calcule $p$ exactement, ainsi que son entropie, l'information mutuelle des deux jetons et l'erreur de l'échantillonneur d'un réseau exact pour quatre nombres d'étapes.

<!--en:62cb2dd9-->
L'échantillonneur en une étape place au mauvais endroit $0.314$ de la masse, un peu moins que la valeur prévue de $0.32$ en raison d'un léger chevauchement entre amas voisins, et trente-deux étapes abaissent cette erreur à $0.010$.

<!--en:bee37495-->
### Révélations ordonnées par la confiance

<!--en:9db219f4-->
En pratique, nombre d'échantillonneurs ne révèlent pas les positions au hasard. MaskGIT :cite:`Chang.Zhang.Jiang.ea.2022` et le modèle de langage par diffusion LLaDA :cite:`Nie.Zhu.You.ea.2025` tirent un candidat en chaque position masquée, conservent les candidats les plus probables selon leurs propres distributions prédites et remasquent les autres. Ce *remasquage par confiance* choisit quels jetons révéler en fonction des valeurs mêmes qu'il vient de tirer. Procède-t-il mieux qu'un ordre aléatoire ? La table à deux jetons tranche la question sans aucun entraînement. Pour deux jetons, le remasquage par confiance tire chacun selon sa marginale, $A \sim p^1$ et $B \sim p^2$, conserve le tirage le plus probable sous sa propre marginale et retire l'autre selon sa loi conditionnelle sachant le jeton conservé. Sa table de sortie s'écrit

<!--en:2dd998ac-->
où le premier terme conserve le tirage $a$ du premier jeton et le second le tirage $b$ du deuxième. La cellule compare cette table à celles obtenues en une étape, en deux sauts aléatoires et selon un ordre fixe (premier jeton selon sa marginale, second selon sa conditionnelle).

<!--en:1d3c8edf-->
Avec des lois conditionnelles exactes, un ordre fixé avant le tirage des jetons, de gauche à droite ou aléatoire, est exact dès lors qu'il révèle un jeton par étape, comme le confirme l'ordre fixe. Deux sauts aléatoires révèlent les deux jetons simultanément une fois sur deux et divisent par deux l'erreur commise en une étape. De manière surprenante, le remasquage par confiance, qui révèle lui aussi un seul jeton par étape mais choisit son ordre d'après les valeurs tirées, s'écarte davantage de $p$ que deux sauts aléatoires, à $0.179$ contre $0.157$. La formule en donne la raison. Un tirage issu d'un mode minoritaire possède une faible probabilité marginale ; il tend donc à perdre la comparaison et à être retiré, à partir d'une loi conditionnelle sachant le gagnant qui ramène rarement vers ce petit mode. L'échantillonneur privilégie les modes dominants : le plus petit mode chute de $0.2$ à environ $0.07$, et l'entropie descend de $4.84$ à $4.41$ nats. Sur du texte, une entropie plus basse donne souvent une impression de fluidité, et face à un réseau imparfait il peut être utile de révéler d'abord les positions faciles. Mais la borne ne décrit pas cet échantillonneur et ne peut déceler son biais : elle évalue les prédictions sous des masques aléatoires, autrement dit elle décrit l'échantillonneur à ordre aléatoire.

<!--en:87124d53-->
## Modèles de débruitage entraînés

<!--en:dca92cf6-->
Jusqu'ici, chaque valeur numérique provenait d'une table exacte. Nous entraînons à présent des réseaux, d'abord sur la paire de jetons, où chaque erreur peut être attribuée avec précision, puis sur des images.

<!--en:cefbc8a2-->
### Le mélange quantifié

<!--en:68f906cf-->
Le réseau dédié à la paire reçoit l'encodage one-hot des deux jetons, le masque constituant une trente-troisième valeur à l'indice $K$, ainsi que l'instant $t/T$, et produit en sortie des logits sur les $32$ valeurs propres possibles en chaque position. Le calendrier est linéaire à $T = 32$ étapes.

<!--en:7c0e1ab8-->
Nous l'entraînons à l'aide de `d2l.train_regression` (:numref:`sec_diffusion-denoising`) sur de nouveaux tirages issus du mélange, à raison de 512 paires par lot associées chacune à une étape tirée uniformément, avec un taux d'apprentissage décroissant selon un cosinus sur 6000 mises à jour.

<!--en:bd4e1baf-->
Avec deux positions, l'espérance figurant dans la borne se calcule exactement. À chaque étape, il existe trois configurations de masquage comportant au moins un masque. Une configuration à $m$ masques a pour probabilité $u^m (1 - u)^{2 - m}$, où $u = 1 - \bar{\alpha}_t$, et les 1024 paires sont pondérées par la table. Cette moyenne ne peut descendre sous l'entropie de la table, qui constitue la plus petite log-vraisemblance négative moyenne qu'un modèle puisse atteindre (:numref:`sec_mdl-information_theory`). Jusqu'où un réseau peut-il s'en approcher ?

<!--en:06450b94-->
Faisons le calcul pour un réseau exact, en notant $X^1$ et $X^2$ les deux jetons d'une paire tirée selon la table. La borne évalue chaque jeton lors de l'étape où la chaîne inverse le révèle : le produit du poids $w_t$ par la probabilité $1 - \bar{\alpha}_t$ que le jeton soit masqué à l'étape $t$ vaut $\bar{\alpha}_{t-1} - \bar{\alpha}_t$, soit précisément la probabilité que la chaîne inverse le révèle à l'étape $t$. Lorsque les deux jetons sont révélés à des étapes distinctes, le premier est prédit à partir de sa marginale et le second à partir de sa conditionnelle sachant le premier ; ensemble, ils coûtent $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$, rien de plus. Deux jetons révélés lors de la même étape sont prédits indépendamment à partir de leurs marginales et coûtent $H(X^1) + H(X^2)$ au lieu de $H(X^1, X^2)$, soit un excédent égal à l'information mutuelle $I(X^1; X^2)$ (:numref:`sec_mdl-mutual-information`). Sous le calendrier linéaire, chaque jeton est révélé à une étape donnée avec la probabilité $1/T$, de sorte que les deux sont révélés lors de la même étape avec la probabilité $T \cdot (1/T)^2 = 1/T$, et un réseau exact atteint

<!--en:7304284a-->
(l'exercice :exref:`ex_discrete-diffusion-revealed-together` transforme cet argument en démonstration pour un calendrier quelconque). Aucun réseau prédisant les positions indépendamment ne peut descendre sous ce plancher, égal à $4.840 + 0.479/32 \approx 4.855$ nats. Lorsque $T \to \infty$, deux jetons ne sont plus jamais révélés à la même étape, et ce plancher rejoint l'entropie.

<!--en:e0b5d0a8-->
La borne se situe à moins de deux centièmes de nat au-dessus de l'entropie : le modèle a bien appris la loi marginale de chaque jeton ainsi que sa loi conditionnelle sachant l'autre. Presque tout l'écart provient du plancher théorique ; l'excédent propre au réseau au-dessus de ce plancher est de l'ordre du millième de nat. Ce plancher ne traduit pas un simple relâchement de la borne : l'échantillonneur à trente-deux étapes d'un réseau exact modélise $(1 - 1/32)\, p + (1/32)\, p^1 \otimes p^2$ plutôt que $p$. La borne et l'échantillonneur s'accordent exactement sur ce qui est perdu.

<!--en:9c2e5bc8-->
L'échantillonneur entraîné accuse-t-il la même perte ? Pour deux jetons, sa table de sortie peut être obtenue par sommation exacte plutôt que par échantillonnage. Chaque jeton est révélé lors du saut $k$ avec la probabilité $\Delta_k$ (`pi` dans le code), indépendamment de l'autre. Deux jetons révélés simultanément sont tirés selon les deux marginales prédites par le réseau à ce niveau, et un jeton révélé ultérieurement selon sa conditionnelle sachant le premier. `conditionals` extrait ces prédictions d'un modèle sur paires, et `sampler_table` somme sur l'ensemble des sauts ; alimentée avec les vraies lois marginales et conditionnelles, elle doit reproduire les erreurs du réseau exact affichées précédemment.

<!--en:5e326cb0-->
Étant donné une fonction `cond` ayant la signature de `conditionals`, `sampler_table` somme sur toutes les combinaisons de sauts pour former la distribution de sortie exacte de l'échantillonneur par démasquage en $S$ étapes, que nous comparons à la vraie loi conjointe `table` tant pour `pair_model` que pour `exact` lorsque $S \in \{32, 8, 2, 1\}$ :

<!--en:387b6941-->
La colonne exacte reproduit $0.314/S$, et l'échantillonneur entraîné la suit à chaque nombre d'étapes. L'erreur propre du réseau, mesurée par la distance entre la table entraînée et la table exacte, vaut environ $0.01$ pour tout $S$. Cette erreur double la distance à trente-deux étapes, $0.020$ contre $0.010$, mais pèse à peine à une ou deux étapes. Augmenter le nombre d'étapes ne saurait l'éliminer ; seul un meilleur réseau le peut.

<!--en:96a67ca5-->
Les panneaux ci-dessous présentent 2000 paires issues des données et 2000 paires issues de chaque échantillonneur, tirées à l'aide de `unmask` et placées chacune aléatoirement au sein de sa cellule. L'échantillonneur en une étape remplit les trois amas fantômes, là où la colonne d'un mode croise la ligne d'un autre.

<!--en:5eee50d2-->
### Les images vues comme des jetons binaires

<!--en:a21e47ef-->
Deux jetons révèlent le mécanisme ; une image le met en lumière à grande échelle. La diffusion masquée pour les images opère sur les codes discrets d'un segmenteur (tokenizer) appris :cite:`Chang.Zhang.Jiang.ea.2022`. Des pixels binaires tiennent ici lieu de tels codes, car ils ne nécessitent aucun segmenteur. Seuiller Fashion-MNIST à mi-intensité fait de chaque pixel un jeton à deux valeurs, le pixel masqué en possédant une troisième. Une image devient alors une séquence de 784 jetons disposés sur une grille, si bien que le réseau peut être le U-Net du chapitre (:numref:`sec_diffusion-images`) ; il reçoit l'encodage one-hot sous la forme de trois canaux d'entrée et renvoie les logits du pixel propre sur deux canaux de sortie. La perte et l'échantillonneur sont ceux utilisés pour la paire, avec un calendrier linéaire de $T = 100$ étapes et le masque placé à l'indice 2.

<!--en:f8b0eec9-->
L'entraînement s'effectue sur 6000 mises à jour par lots de 128 images, avec un taux d'apprentissage constant et une moyenne mobile des poids de demi-vie égale à 1000 mises à jour.

<!--en:35b02d21-->
Nous estimons la borne sur 1000 images mises de côté, à raison d'un masque aléatoire par image et par niveau, et la comparons à l'entropie croisée d'un modèle traitant les pixels comme indépendants à partir de la fréquence du blanc observée en chaque position sur le jeu d'entraînement.

<!--en:72143753-->
La borne s'établit à environ 0,17 bit par pixel, contre environ 0,70 pour des pixels indépendants : interprété en longueurs de code, cela représente environ 135 bits pour un vêtement de test au lieu d'environ 550. Des pixels indépendants constituent certes un point de comparaison modeste, puisque presque tout modèle tenant compte des voisins d'un pixel les surpasse avec une large marge. Ce que l'expérience établit en revanche, c'est l'ampleur du gain : modéliser la dépendance entre pixels économise au moins les trois quarts de la longueur de code de pixels indépendants, et le réseau a appris suffisamment de cette dépendance pour y parvenir. Le concurrent équitable serait un modèle de même taille révélant les pixels un par un dans l'ordre de balayage ligne par ligne. Nous n'en entraînons pas ici ; la :numref:`subsec_diffusion-autoregression` compare la diffusion masquée aux modèles de gauche à droite sur le texte.

<!--en:26ba011e-->
L'échantillonneur tire 1000 images en cent étapes ; la grille affiche les 48 premières.

<!--en:adc0cdf4-->
La plupart des échantillons forment des vêtements binaires reconnaissables, plus rugueux que les échantillons en niveaux de gris des sections précédentes ; environ un sur cinq n'est qu'un fragment ou reste presque vide. Six mille mises à jour laissent le U-Net sous-entraîné, ce qui suffit ici : l'expérience porte sur la borne et sur le nombre d'étapes, non sur l'obtention du meilleur vêtement possible. Chacun des cent sauts révèle environ huit pixels, tirés à partir de prédictions qui observent tous les pixels révélés lors des sauts antérieurs. La grille suivante utilise quatre sauts d'environ 200 pixels chacun.

<!--en:dd641660-->
Aucun vêtement n'y survit. Le premier saut tire ses pixels indépendamment à partir des prédictions associées à une image intégralement masquée, lesquelles savent seulement où les vêtements ont tendance à se situer, et chaque saut ultérieur conditionne sur ce bruit. Il n'en subsiste que la silhouette floue d'un vêtement, plus proche d'un vêtement moyen que d'un article précis, remplie d'une texture granuleuse.

<!--en:423a8961-->
Pour quantifier ce que perdent quatre étapes, nous comptons les *grains isolés* (speckles), c'est-à-dire les pixels qui diffèrent simultanément de leurs quatre voisins directs, sur 1000 images de chaque série, et affichons chaque fraction accompagnée de son erreur type sur les 1000 images. Une troisième série effectue 784 sauts, soit un pixel par saut en moyenne, afin de révéler ce que cent étapes perdent encore. Les cent niveaux de la chaîne ne peuvent accueillir autant de sauts : `unmask` arrondit ses niveaux à ceux de la chaîne, et un saut entre deux niveaux identiques ne révèle rien. Ces sauts s'exécutent donc sur leur propre calendrier linéaire à 784 niveaux. La plupart de leurs instants $k/784$ tombent entre les cent instants vus par le réseau à l'entraînement (les sept derniers se situent sous le plus petit), et la proportion de pixels masqués lui indique de toute façon l'avancement temporel.

<!--en:630b8e2c-->
Les données présentent environ quatre grains isolés pour mille pixels intérieurs, et les échantillons en quatre étapes environ neuf fois plus : c'est l'analogue visuel des amas fantômes observés en une étape sur la paire. Les échantillons en cent étapes en comptent environ deux fois plus que les données, sous l'effet conjugué de deux causes : environ huit pixels apparaissent encore simultanément à chaque saut, et le réseau demeure imparfait après 6000 mises à jour. La ligne à 784 étapes permet de les dissocier. Multiplier les sauts réduit l'erreur d'indépendance tout en laissant inchangée l'erreur propre du réseau, comme sur la paire, et révéler un pixel par saut élimine entre les deux tiers et les trois quarts de l'excédent observé à cent étapes. Le simple aléa du tirage des images pourrait-il expliquer à lui seul cette baisse ? Les deux lignes provenant du même réseau, les 1000 images de chacune constituent la seule source d'aléa de la comparaison. Chaque proportion est une moyenne sur des images indépendantes, affectée d'une erreur type allant de 0,00016 à 0,0002 ; la différence de deux telles moyennes présente une erreur type d'environ 0,00026 ; or la baisse observée est environ dix fois supérieure. L'essentiel de ce que perdent cent étapes provient donc bien de l'erreur d'indépendance, et non du réseau. Le reliquat, qui laisse aux échantillons en 784 étapes environ 1,3 fois le taux de grains isolés des données – soit encore près de quatre erreurs types au-dessus des données –, correspond à l'erreur propre du réseau augmentée du faible résidu d'indépendance subsistant lorsqu'un pixel partage occasionnellement son saut avec un voisin ; l'exercice :exref:`ex_discrete-diffusion-pairs-revealed`e sépare ces deux contributions.

<!--en:e449282d-->
## Modèles voisins et rétrospective

<!--en:ebfe418b-->
Cette section a étudié la diffusion masquée pour elle-même. Ses voisins dans cet ouvrage sont les modèles de langage de la :numref:`sec_gpt` et de la :numref:`sec_transformer`, et ses ancêtres sont les sections précédentes de ce chapitre.

<!--en:3e62b17a-->
### Diffusion et autorégression

<!--en:c39c2aeb-->
Un lecteur ayant entraîné le modèle de langage de la :numref:`sec_gpt` souhaitera savoir quel lien l'unit à celui-ci. Les tables à deux jetons apportent la réponse dès que l'on classe les échantillonneurs selon le nombre de jetons qu'ils révèlent par étape.

<!--en:ab02578d-->
Révélez un jeton par étape dans un ordre fixe, de gauche à droite, et l'échantillonneur prend exactement la forme du modèle de langage de la :numref:`sec_gpt`. Ses lois conditionnelles sont les prédictions du réseau sur des entrées composées d'un préfixe démasqué suivi d'un suffixe masqué. Sur la paire, cela correspond à la ligne à ordre fixe du tableau comparant les quatre ordres, à une distance $0.000$ de $p$ : avec des lois conditionnelles exactes, une chaîne révélant un jeton à la fois est exacte, et sa perte égale l'entropie.

<!--en:2e15e121-->
Révélez un jeton par étape dans un ordre tiré uniformément au hasard, et l'échantillonneur devient un *modèle autorégressif indépendant de l'ordre* :cite:`Uria.Murray.Larochelle.2014`, dont la perte moyenne les log-vraisemblances négatives sur tous les ordres possibles. :citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` ont montré que cette perte coïncide avec la borne en temps continu de la :numref:`subsec_diffusion-masked-ce` pour un réseau ignorant le temps (l'exercice :exref:`ex_discrete-diffusion-order-agnostic` l'établit au moyen d'une intégrale Bêta), et :citet:`Ou.Nie.Xue.ea.2025` ont prouvé qu'ignorer le temps n'entraîne aucune perte d'optimalité, puisque la meilleure prédiction pour un jeton masqué ne dépend que des jetons déjà révélés. Un modèle de diffusion masquée est ainsi entraîné simultanément comme un modèle de langage sur tous les ordres à la fois. Pour un réseau exact, chaque ordre produit la même vraisemblance conjointe, égale à l'entropie des données, de sorte que sa borne en temps continu est exacte. On retrouve ainsi le plancher de la paire vu sous l'angle des ordres : lorsque $T \to \infty$, deux jetons ne sont jamais révélés simultanément et l'excédent $I/T$ disparaît.

<!--en:302980fc-->
Révélez plusieurs jetons par étape, et l'échantillonneur subit l'erreur d'indépendance : sur la paire, $S$ sauts tirent une fraction $1/S$ de la masse dans le produit des marginales, tandis que la borne à $T$ étapes s'élève de $I/T$. En contrepartie, $S$ évaluations du réseau suffisent à générer $L$ jetons, là où un modèle de gauche à droite en exige $L$.

<!--en:6510aee3-->
Les deux types d'évaluation n'ont toutefois pas le même coût unitaire. Un modèle de gauche à droite mettant en mémoire cache ses clés et ses valeurs (:numref:`sec_kv-cache`) ne traite qu'un seul nouveau jeton par étape. Le modèle de débruitage étant dépourvu de masque causal, chaque jeton révélé modifie les activations en toutes les positions : rien ne peut être mis en cache, et chaque évaluation consiste en une passe complète sur les $L$ positions. Comptés en passes-jetons, les coûts respectifs sont de l'ordre de $L$ contre $S L$. Le décodage parallèle économise donc des étapes séquentielles – et par là même de la latence –, alors que son volume total de calcul arithmétique est généralement supérieur. Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` en récupère une partie en réutilisant des caches approchés d'une étape à l'autre, et la diffusion par blocs :cite:`Arriola.Gokaslan.Chiu.ea.2025` en décodant bloc après bloc tout en conservant un cache exact sur les blocs achevés.

<!--en:5ca15a75-->
À l'autre extrémité du spectre figure BERT :cite:`Devlin.Chang.Lee.ea.2018`, qui masque 15 % des jetons d'un texte et les prédit à partir du contexte bilatéral ; le modèle de langage masqué de la :numref:`sec_transformer` procède de même en masquant chaque octet avec une probabilité de 15 %. Restreinte à cet unique taux de masquage, la perte de l':eqref:`eq_diffusion-masked-loss` se ramène à leur objectif de prédiction de jetons masqués, à savoir la somme des log-vraisemblances négatives des jetons cachés, au remplacement près par BERT d'une fraction des masques par des jetons aléatoires ou inchangés. Un modèle de langage masqué est ainsi un modèle de diffusion discrète à une seule étape :cite:`Austin.Johnson.Ho.ea.2021`, mais qui n'a observé qu'un unique niveau de masquage ; un échantillonneur partant de la séquence entièrement masquée lui soumettrait des entrées très éloignées de tout ce qu'il a vu à l'entraînement.

<!--en:969f7786-->
Entre ces deux extrêmes se situent les modèles de langage par diffusion actuels, dont le modèle de débruitage est un transformeur sans masque causal, doté d'une entrée supplémentaire de vocabulaire pour $[\textrm{M}]$ et dépourvu d'entrée temporelle :cite:`Nie.Zhu.You.ea.2025`. Qu'y gagnent-ils ? Pas une meilleure vraisemblance lorsque les données abondent : avec des données sans cesse renouvelées, la diffusion masquée requiert un facteur constant de calcul supplémentaire par rapport à un modèle autorégressif pour atteindre la même perte :cite:`Nie.Zhu.Du.ea.2025`. Lorsque les données sont rares et répétées de nombreuses fois, elle peut en revanche prendre l'avantage :cite:`Prabhudesai.Wu.Zadeh.ea.2025`, ce que les auteurs attribuent au rôle d'augmentation de données joué par les masques aléatoires. L'intérêt de ces modèles repose avant tout sur le décodage parallèle, qui écrit plusieurs jetons par évaluation du réseau et réduit ainsi le nombre d'étapes séquentielles, ainsi que sur le remplissage de lacunes (infilling), qui conditionne la génération par rapport au texte situé de part et d'autre d'un passage manquant.

<!--en:f855e60b-->
### Rétrospective sur les modèles de diffusion

<!--en:e235f60e-->
Hormis ses lectures complémentaires, le chapitre s'achève ici, et avec lui la partie avancée de l'ouvrage ; prenons donc un instant de recul. Une même idée directrice a traversé toutes les sections : un réseau qui prédit le point propre à partir d'un point bruité, à chaque niveau de bruit, constitue un générateur, et un échantillonneur transforme ses prédictions en données en les intégrant. Pour les jetons, le point bruité est devenu une séquence partiellement effacée, la prédiction une distribution sur les valeurs effacées et l'intégration une suite de révélations ; la borne variationnelle s'y est transposée à l'identique.

<!--en:63601d02-->
Chacun des volets de cette réponse comporte un revers auquel tout praticien se heurte. La densité n'est accessible que sous forme de borne, et la pondération qui optimise cette borne n'est pas celle qui produit les meilleurs échantillons (:numref:`sec_diffusion-design-space`). Une simple régression remplace le jeu antagoniste du :numref:`chap_gans`, mais l'échantillonnage sollicite le réseau de nombreuses fois : un millier pour la chaîne DDPM originale, quelques dizaines avec un bon solveur (:numref:`sec_diffusion-samplers`), et seulement une poignée au prix d'un second entraînement distillant un modèle élève (:numref:`sec_diffusion-few-step`). Un espace latent rend abordable le traitement des grandes images mais introduit un second modèle, l'autoencodeur, entraîné au préalable puis figé (:numref:`sec_diffusion-latent`). Enfin, pour le texte, révéler plusieurs jetons par évaluation fait surgir l'erreur d'indépendance, sans que l'échantillonneur puisse revenir sur ce qu'il a déjà écrit.

<!--en:55fcb1bb-->
Plusieurs questions demeurent ouvertes. Les modèles élèves en peu d'étapes entraînés le long des trajectoires de leur enseignant restent encore en retrait par rapport à lui. Les élèves qui égalent ou surpassent leur enseignant adjoignent un critique à l'appariement de distributions, renonçant ainsi à l'application déterministe reliant le bruit à l'échantillon (:numref:`sec_diffusion-few-step`). Aucune pondération unique connue ne procure simultanément la meilleure vraisemblance et les meilleurs échantillons. Quant à savoir si l'écart de coût de calcul entre diffusion masquée et autorégression sur le texte persiste aux plus grandes échelles, la question est aujourd'hui tranchée par des expériences bien plus vastes que toutes celles de cet ouvrage[ ; la partie consacrée aux modèles de langage revient sur les modèles de langage par diffusion parmi les architectures qu'elle passe en revue (:numref:`sec_lm_architectures_fr`)]{.content-visible when-profile="staging"}.

<!--en:30ac03ff-->
## Résumé

<!--en:149affee-->
La diffusion discrète corrompt des jetons catégoriels au moyen de matrices de transition stochastiques par lignes $\mathbf{Q}_t$ ; sous le noyau absorbant, chaque jeton survit à $t$ étapes avec la probabilité $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$ et est sinon remplacé par $[\textrm{M}]$. Sa borne variationnelle sur la log-vraisemblance négative se simplifie en une somme pondérée d'entropies croisées sur les jetons masqués de poids $w_t = (\bar\alpha_{t-1} - \bar\alpha_t)/(1 - \bar\alpha_t)$ ($1/t$ sous un calendrier linéaire) et de limite en temps continu $\int_0^1 \frac{1}{u}\, \mathbb{E}_u[\ell]\, du$, où l'indépendance du masquage rend la distribution optimale du jeton propre en une position masquée indépendante du temps. Comme le modèle inverse se factorise selon les positions au sein de chaque étape, démasquer simultanément plusieurs jetons engendre une erreur d'indépendance : sur une distribution à deux jetons $p$, $S$ sauts linéaires égaux échantillonnent selon $(1 - 1/S)p + (1/S)p^1 \otimes p^2$ avec une erreur en variation totale proportionnelle à $1/S$, et le plancher de la borne à $T$ étapes dépasse l'entropie $H(X^1, X^2)$ de $I(X^1; X^2)/T$. Vue à travers les différents calendriers de démasquage, la diffusion masquée relie entre eux les modèles classiques de séquences : révéler un jeton par étape de gauche à droite redonne la modélisation autorégressive (:numref:`sec_gpt`), révéler un jeton par étape dans un ordre aléatoire redonne l'autorégression indépendante de l'ordre, et s'entraîner à un unique taux de masquage $u = 0.15$ redonne BERT (:numref:`sec_transformer`).

<!--en:2294243a-->
## Exercices

<!--en:26f0478c-->
1. **Le noyau uniforme.** Supposons que la chaîne directe utilise le noyau uniforme $\mathbf{Q}_t = (1 - \beta_t)\, \mathbf{I} + \beta_t\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$ avec $\beta_t > 0$ à chaque étape.
    1. Montrez que $\bar{\mathbf{Q}}_t = \bar{\alpha}_t\, \mathbf{I} + (1 - \bar{\alpha}_t)\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$ et que $\mathbf{x}_t = \mathbf{x}_0$ avec probabilité $\bar{\alpha}_t + (1 - \bar{\alpha}_t)/K$. Un jeton affichant une valeur donnée à l'étape $t$ peut donc avoir été rééchantillonné. À quelle question concernant chaque position un réseau doit-il répondre sous ce noyau, mais pas sous le noyau absorbant ?
    1. Établissez la distribution a posteriori $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ à partir de l':eqref:`eq_diffusion-discrete-posterior`, en traitant séparément les cas $\mathbf{x}_t = \mathbf{x}_0$ et $\mathbf{x}_t \neq \mathbf{x}_0$. Montrez que pour $t \geq 2$, chacune des $K$ valeurs possède une probabilité strictement positive, contrairement à la distribution a posteriori à deux états de l':eqref:`eq_diffusion-masked-posterior`.
    1. Les termes de divergence de la borne comparent cette distribution a posteriori au modèle inverse en chaque position. Pourquoi sont-ils plus coûteux à évaluer que le terme général de la somme de l':eqref:`eq_diffusion-masked-loss` ?
   :exlabel:`ex_discrete-diffusion-uniform-kernel`

<!--en:5c2cb4c8-->
1. [code] **Paires révélées simultanément.** Supposons que l'échantillonneur utilise les niveaux $T = t_0 > t_1 > \cdots > t_S = 0$ sous un calendrier vérifiant $\bar{\alpha}_0 = 1$ et $\bar{\alpha}_T = 0$, et notons $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$ l'accroissement de $\bar{\alpha}$ lors du saut $k$, pour $k = 0, \ldots, S - 1$.
    1. Dans la chaîne plus grossière définie sur les niveaux $t_k$, un jeton est révélé lors du saut $k$ avec la probabilité $\Delta_k$, indépendamment des autres positions. Montrez que deux jetons sont révélés au cours du même saut avec la probabilité $\rho = \sum_k \Delta_k^2$, et que, parmi tous les $S$ accroissements de somme égale à un, des accroissements égaux $\Delta_k = 1/S$ minimisent $\rho$.
    1. Montrez qu'avec un réseau exact, l'échantillonneur tire les deux jetons du mélange quantifié selon $(1 - \rho)\, p + \rho\, p^1 \otimes p^2$.
    1. Pour une séquence de $L$ jetons et des accroissements égaux, calculez l'espérance du nombre de paires de jetons révélées lors du même saut. Combien d'étapes faut-il pour maintenir cette espérance sous un lorsque $L = 1024$ ? Pourquoi ce décompte surestime-t-il l'erreur réelle de l'échantillonneur sur du texte ?
    1. Un saut qui ne révèle aucun jeton laisse inchangée l'entrée du saut suivant. Un échantillonneur dont le réseau ignore le temps, comme le fait le réseau exact d'après l'exercice :exref:`ex_discrete-diffusion-time-agnostic`a, peut donc tirer d'abord les décisions de révélation et n'évaluer le réseau que lors des sauts révélant au moins un jeton. Montrez qu'avec $S$ sauts égaux sous le calendrier linéaire, le nombre espéré d'évaluations vaut $S\, (1 - (1 - 1/S)^L)$ pour $L$ jetons. Évaluez cette quantité pour la paire avec $S = 32$, pour les images binaires avec $S = 100$ et $S = 784$, ainsi que pour $L = S = 1024$.
    1. Les échantillons en 784 étapes de la :numref:`subsec_diffusion-binary-images` conservent entre un quart et un tiers de l'excédent de grains isolés observé à cent étapes. Montrez qu'avec $S$ sauts égaux, un pixel intérieur partage son saut avec au moins l'un de ses quatre voisins avec la probabilité $1 - (1 - 1/S)^4$, et évaluez-la pour $S = 4$, $100$ et $784$. Entraînez ensuite `unet` pendant deux fois plus de mises à jour et recomptez les grains isolés à 100 et à 784 sauts. Quel décompte diminue, et qu'en déduisez-vous quant à la part de l'excédent restant imputable au réseau ?
   :exlabel:`ex_discrete-diffusion-pairs-revealed`

<!--en:33f94ad5-->
1. **Deux paramétrisations inverses.** ● Le modèle inverse de l':eqref:`eq_diffusion-x0-parameterization` moyenne la distribution a posteriori selon la prédiction du réseau. :citet:`Austin.Johnson.Ho.ea.2021` posent plutôt

   $$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \propto \sum_{\hat{\mathbf{x}}_0} q(\mathbf{x}_{t-1}, \mathbf{x}_t \mid \hat{\mathbf{x}}_0)\, \tilde{p}_{\boldsymbol{\theta}}(\hat{\mathbf{x}}_0 \mid \mathbf{x}_t)$$

   pour une sortie de réseau $\tilde{p}_{\boldsymbol{\theta}}$, ce qui repondère chaque candidat par $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$. Pour la plupart des noyaux, ces deux formulations diffèrent. Notons $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ et $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ les lois conditionnelles du processus direct initialisé sur les données.
    1. Considérez un seul jeton. Montrez que si la prédiction dans l':eqref:`eq_diffusion-x0-parameterization` coïncide avec $q(\mathbf{x}_0 \mid \mathbf{x}_t)$, alors le modèle inverse est égal à la vraie transition inverse $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$, quel que soit le noyau.
    1. Montrez que sous le noyau absorbant, le poids $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$ est identique pour tous les candidats en une position masquée, de sorte que les deux formulations coïncident.
   :exlabel:`ex_discrete-diffusion-two-forms`

<!--en:cca70f0f-->
1. [code] **Prédictions indépendantes du temps.** ● Cette section a soutenu que sous le noyau absorbant, la meilleure prédiction en une position masquée ne dépend pas de $t$ :cite:`Ou.Nie.Xue.ea.2025`.
    1. Rédigez cet argument sous la forme d'une courte démonstration. Quelle propriété du processus direct absorbant utilise-t-elle ? En va-t-il de même pour le noyau uniforme ?
    1. Le modèle de langage masqué de la :numref:`sec_transformer` masque chaque jeton indépendamment avec une probabilité de 15 %. D'après la question (a), ses prédictions exactes coïncident avec celles dont l'échantillonneur a besoin pour des configurations de masques de cette densité. Pour des séquences de $L = 512$ jetons, déterminez l'intervalle des fractions de jetons masqués qu'un tel modèle rencontre à l'entraînement, par exemple à plus ou moins trois écarts-types autour de 15 %. Quelle fraction des étapes d'une exécution partant de la séquence entièrement masquée, avec $S = 512$ niveaux régulièrement espacés sous le calendrier linéaire, soumet au réseau une fraction masquée comprise dans cet intervalle ?
    1. `MaskedMLP` reçoit le temps en entrée. Fixez la configuration où le premier jeton est masqué et le second observé, puis calculez les prédictions de `pair_model` pour les 32 valeurs du second jeton en $t \in \{1, 16, 31\}$, c'est-à-dire pour les entrées temporelles $t/32$. Calculez ensuite deux types de divergences de Kullback-Leibler, chacune moyennée selon la loi marginale du second jeton : celle des prédictions en $t = 16$ et en $t = 31$ par rapport à celles en $t = 1$, et celle des prédictions à chaque $t$ par rapport aux lois conditionnelles exactes de `table` (tronquez les probabilités à $10^{-12}$). Que révèlent les ordres de grandeur respectifs de ces deux divergences quant à l'usage que fait le réseau entraîné de son entrée temporelle ?
   :exlabel:`ex_discrete-diffusion-time-agnostic`

<!--en:833e0253-->
1. [code] **Plancher d'un réseau exact.** ● Considérons un calendrier vérifiant $\bar{\alpha}_0 = 1$ et $\bar{\alpha}_T = 0$, d'accroissements $\Delta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$, ainsi que les deux jetons du mélange quantifié.
    1. Montrez que la borne de l':eqref:`eq_diffusion-masked-loss` d'un réseau exact, moyennée sur la vraie table, vaut

       $$H(X^1, X^2) + I(X^1; X^2) \sum_{t=1}^{T} \Delta_t^2.$$

       Exprimez le terme de l'étape $t$ à l'aide des trois configurations de masques et de leurs probabilités ; une somme télescopique sur $(1 - \bar{\alpha}_t)^2$ permet d'évaluer la somme sur $t$. Vérifiez que le calendrier linéaire donne bien $H(X^1, X^2) + I(X^1; X^2)/T$.
    1. Évaluez cette somme sous forme explicite ainsi qu'en $T = 32$ pour le calendrier $\bar{\alpha}_t = 1 - (t/T)^2$, et comparez le plancher obtenu à celui du calendrier linéaire. Pourquoi le choix du calendrier cesse-t-il d'importer lorsque $T \to \infty$ ?
    1. Écrivez une fonction ayant la signature d'appel de `MaskedMLP` qui renvoie les logarithmes des lois conditionnelles exactes calculées à partir de `table`, et des lois marginales lorsque les deux jetons sont masqués (tronquez les probabilités à $10^{-12}$). Transmettez-la à `exact_bound` avec chacun des deux calendriers en tant que `alpha_bar`.
    1. Entraînez `MaskedMLP` à l'aide de `masked_loss` sous le calendrier de la question (b), avec les mêmes réglages que pour `pair_model`, puis comparez sa borne exacte à son plancher ainsi qu'à la borne exacte de `pair_model`.
   :exlabel:`ex_discrete-diffusion-revealed-together`

<!--en:9baa5984-->
1. **La borne indépendante de l'ordre.** ● Considérons un réseau ignorant le temps, comme le fait le réseau exact d'après l'exercice :exref:`ex_discrete-diffusion-time-agnostic`a, et notons $\ell(i, U) = -\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_0^U)$ sa perte en la position $i$ lorsqu'exactement les positions appartenant à l'ensemble $U$ sont démasquées. La limite en temps continu de la borne de la :numref:`subsec_diffusion-masked-ce`, écrite comme intégrale sur la probabilité de masquage $u$, est alors une somme pondérée des pertes $\ell(i, U)$ pour $i \notin U$. :citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` et :citet:`Ou.Nie.Xue.ea.2025` montrent qu'elle est égale à l'espérance de la log-vraisemblance négative d'un modèle autorégressif indépendant de l'ordre :cite:`Uria.Murray.Larochelle.2014`,

   $$\mathbb{E}_{\sigma} \Big[ \sum_{k=1}^{L} -\log p_{\boldsymbol{\theta}}\big(\mathbf{x}_0^{\sigma(k)} \mid \mathbf{x}_0^{\sigma(1)}, \ldots, \mathbf{x}_0^{\sigma(k-1)}\big) \Big],$$

   où $\sigma$ est une permutation tirée uniformément au hasard parmi les $L$ positions.
    1. Déterminez le poids de $\ell(i, U)$ dans l'intégrale lorsque $|U| = L - m$. L'intégrale Bêta $\int_0^1 u^{m-1} (1 - u)^{L-m}\, du = (m-1)!\, (L-m)! / L!$ permet de l'évaluer.
    1. Déterminez la probabilité qu'un ordre aléatoire révèle d'abord les positions de $U$ puis la position $i$ juste après, et concluez que les deux expressions coïncident.
    1. Pour un réseau exact, tous les ordres donnent la même valeur. Quelle est cette valeur ? Comparez avec l'exercice :exref:`ex_discrete-diffusion-revealed-together`a lorsque $T \to \infty$.
    1. Utilisez l'inégalité de Jensen pour montrer que cette expression majore également la log-vraisemblance négative du modèle qui tire uniformément un ordre au hasard puis échantillonne les jetons suivant cet ordre.
   :exlabel:`ex_discrete-diffusion-order-agnostic`

<!--en:330b9b57-->
1. [extended] **Un modèle de langage par diffusion masquée.** ●● :citet:`Prabhudesai.Wu.Zadeh.ea.2025` rapportent que les modèles de diffusion masquée tirent un meilleur parti de données répétées que les modèles autorégressifs. Cet exercice répète volontairement les données. Utilisez les fenêtres au niveau caractère `d2l.TimeMachine(batch_size=64, num_steps=128, tokenization='char', num_train=100000, num_val=3000)` de la :numref:`sec_text-sequence`, dont les 100 000 fenêtres d'entraînement débutent aux 100 000 premières positions de *The Time Machine* ; 2000 mises à jour sur des mini-lots de 64 fenêtres de 128 caractères parcourent alors ces positions environ 160 fois.
    1. Entraînez le modèle `GPT` de la :numref:`sec_gpt` sur ces fenêtres pendant 2000 mises à jour avec sa recette d'origine, `LMOptimizer`, et enregistrez ses pertes d'entraînement et de validation toutes les 200 mises à jour. À quelle mise à jour la perte de validation atteint-elle son minimum, et comment évoluent les deux pertes au-delà ?
    1. Construisez le modèle de débruitage comme une sous-classe de `d2l.GPT` dotée de `vocab_size + 1` jetons, le dernier représentant le masque, et d'une passe avant qui accepte le temps en entrée mais l'ignore, comme l'autorise l'argument développé dans cette section. (Indication : pour supprimer le masque causal, redéfinissez la classe imbriquée `CausalAttention` et appelez l'attention fusionnée du framework sans masque.) Entraînez-le avec `masked_loss` et le calendrier linéaire `alpha_bar` à $T = 128$ étapes pendant 2000 mises à jour.
    1. Toutes les 200 mises à jour, estimez sa borne en bits par caractère sur les fenêtres de validation, à l'aide de plusieurs masques par fenêtre. Tracez cette courbe à côté de la perte de validation de `GPT` exprimée en bits par caractère. Comparez la meilleure valeur atteinte par chaque courbe ainsi que la mise à jour à laquelle elle est obtenue. Attendez-vous à ce que la borne du modèle de débruitage demeure nettement au-dessus de la perte de `GPT` à chaque mise à jour tant que `GPT` ne commence pas à surapprendre : cet écart reflète le surcoût mesuré par les études de lois d'échelle, et non un bogue.
    1. Poursuivez l'entraînement du modèle de débruitage jusqu'à 8000 mises à jour si sa borne continue de diminuer à la mise à jour 2000. Lequel des deux modèles commence à surapprendre le plus tard ? Comment l'entraînement sur des fenêtres masquées aléatoirement modifie-t-il ce que le modèle de débruitage peut mémoriser d'une fenêtre déjà vue de nombreuses fois ?
    1. Échantillonnez des fenêtres avec $S \in \{128, 32, 8\}$ étapes et comparez-les à des échantillons produits par `GPT`. Où échouent les échantillons générés en peu d'étapes ? Reliez ces échecs à l'exercice :exref:`ex_discrete-diffusion-pairs-revealed`c.
   :exlabel:`ex_discrete-diffusion-language-model`

<!--en:f3582890-->
[Discussions](https://d2l.discourse.group/t/36825)

<!--en:c85731cf-->
Modèles de diffusion discrète et masquée<br>**matrices de transition Q_t · noyau absorbant (de masquage) · ELBO d'entropie croisée pondérée · démasquage parallèle et erreur d'indépendance · BERT face à GPT**

<!--en:53c2d012-->
::: {.slide title="Pourquoi les jetons discrets exigent une corruption non gaussienne"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:ea924ed9-->
- **Pas d'addition de vecteurs continus :** ajouter $0.3\,\boldsymbol\epsilon$ à l'indice de jeton `412` (« chat ») n'a aucun sens, les identifiants catégoriels étant dépourvus de structure métrique euclidienne.

<!--en:43a97739-->
- **Goulot d'étranglement séquentiel de GPT :** décoder de manière autorégressive $L = 1{,}024$ jetons requiert $1{,}024$ appels séquentiels, chacun consistant en une passe avec cache sur un seul nouveau jeton.

<!--en:eacbfd40-->
- **Diffusion discrète (Austin et al., 2021 ; Sahoo et al., 2024) :** corrompre les jetons en masques $[\textrm{M}]$ via une chaîne de Markov et entraîner un modèle de débruitage bidirectionnel pour démasquer les jetons en parallèle.

<!--en:22bea60c-->
::: {.slide title="Chaînes directes discrètes par matrices de transition"}

<!--en:cb4c730e-->
[Chaînes de Markov sur un vocabulaire fini]{.kicker}

<!--en:f7f2f967-->
- **Transitions stochastiques par lignes :** pour un vecteur ligne one-hot $\mathbf{x} \in \{0, 1\}^K$, $[\mathbf{Q}_t]_{ij} = P(i \to j)$ corrompt chaque position indépendamment.

<!--en:434d3343-->
- **Distribution a posteriori de Bayes exacte :** sachant $(\mathbf{x}_0, \mathbf{x}_t)$, la loi du prédécesseur s'obtient par un produit élément par élément ($\odot$) des probabilités rétrogrades et directes :
  $$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathrm{Cat}\!\left(\frac{\mathbf{x}_t\mathbf{Q}_t^\top \odot \mathbf{x}_0\bar{\mathbf{Q}}_{t-1}}{\mathbf{x}_0\bar{\mathbf{Q}}_t\mathbf{x}_t^\top}\right)$$

<!--en:96d89b4e-->
::: {.slide title="Exemple détaillé : distribution a posteriori à deux étapes pour un basculement binaire"}

<!--en:174040a0-->
[Évaluer à la main la distribution a posteriori discrète du processus direct]{.kicker}

<!--en:cd136347-->
- **Basculement binaire symétrique à $10\%$ ($\mathbf{Q}_1 = \mathbf{Q}_2$) :** partir de $\mathbf{x}_0 = (1, 0)$ et observer $\mathbf{x}_2 = (0, 1)$ après deux étapes signifie qu'exactement un basculement s'est produit.

<!--en:9e8d65bd-->
- **Loi a priori directe $\odot$ vraisemblance rétrograde :** $\mathbf{x}_0\bar{\mathbf{Q}}_1 = (0.9, 0.1)$ et $\mathbf{x}_2\mathbf{Q}_2^\top = (0.1, 0.9)$ donnent par produit élément par élément $(0.09, 0.09)$, pour une vraisemblance marginale de $0.18$.

<!--en:206ab350-->
- **Distribution a posteriori normalisée $(0.50, 0.50)$ :** l'unique basculement a autant de chances de s'être produit à l'étape 1 ($\mathbf{x}_1 = 1$) qu'à l'étape 2 ($\mathbf{x}_1 = 0$).

<!--en:71994719-->
::: {.slide title="Le noyau absorbant (de masquage)"}

<!--en:f4ef5b82-->
[Le bruit vu comme effacement de jetons]{.kicker}

<!--en:aea72c22-->
Sur le texte et les codes d'images discrets, le **noyau absorbant** (Austin et al., 2021) enrichit le vocabulaire d'un jeton de masque $[\textrm{M}]$ (d'indice $K$). À l'étape $t$, chaque jeton non masqué est remplacé indépendamment par $[\textrm{M}]$ avec la probabilité $\beta_t$, tandis que les jetons masqués le restent définitivement :

<!--en:7fe8f4fe-->
- **Réduction par projection idempotente :** comme $\mathbf{P} = \mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ vérifie $\mathbf{P}^2 = \mathbf{P}$, le produit sur $t$ étapes $\bar{\mathbf{Q}}_t$ se réduit analytiquement avec la probabilité de survie $\bar\alpha_t = \prod_{s=1}^t (1 - \beta_s)$ :
  $$\bar{\mathbf{Q}}_t = \bar\alpha_t\,\mathbf{I} + (1 - \bar\alpha_t)\,\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$$

<!--en:d387f2db-->
- **État final intégralement masqué ($\bar\alpha_T = 0$) :** en $t = T$, chaque jeton vaut $[\textrm{M}]$ avec probabilité $1$.

<!--en:66e82968-->
::: {.slide title="Distribution a posteriori à deux états de la chaîne absorbante"}

<!--en:f42bf360-->
[Pourquoi les jetons visibles ne changent jamais en sens inverse]{.kicker}

<!--en:e89b2c21-->
- **Si $\mathbf{x}_t^i \neq [\textrm{M}]$ (visible) :** jamais corrompu, donc $\mathbf{x}_{t-1}^i = \mathbf{x}_t^i$ avec probabilité $1$ (les jetons révélés ne sont jamais révisés).

<!--en:e263eff7-->
- **Si $\mathbf{x}_t^i = [\textrm{M}]$ (masqué) :** seuls deux prédécesseurs existent : rester $[\textrm{M}]$ avec la probabilité $1 - w_t$, ou démasquer $\mathbf{x}_{t-1}^i \sim p_{\boldsymbol\theta}(\cdot \mid \mathbf{x}_t)$ avec la probabilité $w_t$.

<!--en:a89f84ff-->
::: {.slide title="L'ELBO de la diffusion masquée est une entropie croisée pondérée"}

<!--en:faec8a59-->
[Simplification de la borne variationnelle (Sahoo et al., 2024 ; Shi et al., 2024)]{.kicker}

<!--en:d966aef1-->
- **Simplification exacte dans $D_{\textrm{KL}}$ :** les divergences non masquées s'annulent ($0$), tandis que $(1-w_t)\log\frac{1-w_t}{1-w_t} = 0$ ne laisse subsister que $-w_t\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ sur les positions masquées.

<!--en:8c567823-->
- **Calendrier linéaire ($\bar\alpha_t = 1 - t/T$) :** une fraction $t/T$ des jetons est masquée avec le poids $w_t = 1/t$, ce qui donne un nombre pondéré espéré de masques constant et égal à $L/T$ à chaque étape.

<!--en:0d053d2c-->
::: {.slide title="Invariance au calendrier et optimalité indépendante du temps"}

<!--en:b4f5a2ac-->
[Limite des chaînes de Markov en temps continu (T → ∞)]{.kicker}

<!--en:2344b8b3-->
- **Invariance au calendrier :** le changement de variable vers le taux de masquage $u(\tau) = 1 - \bar\alpha(\tau) \in [0, 1]$ élimine complètement le calendrier $\bar\alpha(\tau)$.

<!--en:917a2d17-->
- **Optimalité indépendante du temps (Ou et al., 2025) :** dès que $\mathbf{x}_t$ révèle quelles positions sont masquées, l'indice d'étape $t$ n'apporte aucune information supplémentaire sur $\mathbf{x}_0$, de sorte que $p^\star(\mathbf{x}_0^i \mid \mathbf{x}_t)$ n'a pas besoin de $t$.

<!--en:3b26966a-->
::: {.slide title="Implémenter la perte et l'échantillonneur de diffusion masquée"}

<!--en:a894be85-->
[Entropie croisée vectorisée et démasquage par sauts]{.kicker}

<!--en:701ab880-->
Comme la composition de noyaux absorbants donne encore un noyau absorbant, `unmask` peut sauter le long de n'importe quelle grille grossière $T = t_0 > t_1 > \cdots > t_S = 0$ en $S$ évaluations en révélant chaque jeton masqué avec la probabilité $(\bar\alpha_s - \bar\alpha_t)/(1 - \bar\alpha_t)$ :

<!--en:f3044103-->
- **Probabilités de révélation télescopiques :** sur $S$ sauts, chaque position $i$ est démasquée lors du saut $k$ avec la probabilité $\Delta_k = \bar\alpha_{t_{k+1}} - \bar\alpha_{t_k}$ ($1/S$ sur une grille linéaire régulière), indépendamment de toutes les autres positions.

<!--en:58d1967e-->
::: {.slide title="L'erreur d'indépendance parallèle sur deux jetons"}

<!--en:2a91c572-->
[Calcul analytique sur le mélange quantifié 32×32]{.kicker}

<!--en:15cd2517-->
- **Révélation séquentielle (probabilité $1 - 1/S$) :** $X^1$ et $X^2$ sont démasqués lors de sauts distincts (loi marginale puis conditionnelle), produisant un échantillon exact suivant $p$.

<!--en:16d3d4b0-->
- **Collision simultanée (probabilité $S \cdot (1/S)^2 = 1/S$) :** tous deux sont démasqués lors du même saut à partir de $([\textrm{M}], [\textrm{M}])$, par tirage indépendant selon $p^1 \otimes p^2$, ce qui engendre des modes fantômes.

<!--en:373870c1-->
::: {.slide title="Modes fantômes dans le produit des marginales"}

<!--en:924b514e-->
[Vérifier la loi de variation totale en 0,314 / S]{.kicker}

<!--en:e147bd47-->
Comme deux des trois modes gaussiens partagent la même moyenne verticale ($y = -1.5$), la marginale $p^1$ compte $3$ pics tandis que $p^2$ n'en compte que $2$, de sorte que le produit indépendant $p^1 \otimes p^2$ crée **$3 \times 2 = 6$ amas** ($3$ modes réels + $3$ modes fantômes concentrant $0.32$ de la masse) :

<!--en:e459aa63-->
::: {.slide title="Ordre aléatoire face au remasquage ordonné par la confiance"}

<!--en:e35b5032-->
[Pourquoi l'ordonnancement par confiance de MaskGIT / LLaDA concentre les modes]{.kicker}

<!--en:7d38edcc-->
En pratique, MaskGIT (Chang et al., 2022) et LLaDA (Nie et al., 2025) tirent des jetons candidats sur tous les sites masqués et **conservent le tirage le plus confiant** (plus forte probabilité marginale prédite), en remasquant le reste. Tester cette règle sur la table exacte à 2 jetons met en évidence un biais caché :

<!--en:5949ac13-->
- **Ordre fixe (1 jeton/étape) :** erreur d'indépendance nulle ($\mathrm{TV} = 0.000$), restituant l'entropie exacte de $4.840$ nats et les poids des modes $[0.500, 0.300, 0.200]$.

<!--en:92531e14-->
- **Remasquage par confiance ($\mathrm{TV} = 0.179$, moins bon que 2 sauts aléatoires à $0.157$) :** comme les tirages issus du mode le plus léger ($\pi_3 = 0.20$) ont une probabilité marginale plus faible, ils perdent la comparaison de confiance et sont écrasés, faisant chuter le poids du mode 3 de **$0.200$ à $0.072$** et abaissant l'entropie à $4.41$ nats.

<!--en:bd6f9a4b-->
::: {.slide title="Le plancher d'ELBO de tout modèle de débruitage factorisé"}

<!--en:15da59d1-->
[Pourquoi l'ELBO discrète à T fini dépasse l'entropie réelle de I / T]{.kicker}

<!--en:60809271-->
Entraînement de `MaskedMLP` ($K = 32, T = 32$) pendant $6{,}000$ mises à jour sur les paires du mélange quantifié et évaluation de l'ELBO discrète exacte sommée sur l'ensemble des $T = 32$ étapes et configurations de masques :

<!--en:08ed2835-->
- **Établissement analytique du plancher $H(X^1, X^2) + I(X^1; X^2)/T$ :**
  - Lorsque $X^1$ et $X^2$ sont démasqués à des étapes distinctes (probabilité $1 - 1/T$), leur entropie croisée espérée vaut $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$.
  - Lorsque tous deux sont démasqués à la même étape (probabilité $1/T$), les prédire indépendamment à partir de $([\textrm{M}], [\textrm{M}])$ coûte $H(X^1) + H(X^2) = H(X^1, X^2) + I(X^1; X^2)$.
  - Ainsi, aucun réseau inverse factorisé ne peut descendre sous $H + I/T = 4.840 + 0.479/32 = \mathbf{4.855\text{ nats}}$ (le MLP entraîné atteint **$4.856\text{ nats}$**, à $0.001$ nat du plancher théorique).

<!--en:677a48fe-->
::: {.slide title="Démasquage entraîné face au démasquage exact selon le nombre d'étapes"}

<!--en:8ed4ec7d-->
[Séparer l'erreur d'indépendance parallèle de l'erreur du réseau]{.kicker}

<!--en:d34b9134-->
Sommer la distribution de sortie exacte de `unmask` pour le modèle entraîné `pair_model` face à l'oracle exact de la table pour $S \in \{32, 8, 2, 1\}$ étapes dissocie l'erreur parallèle en $1/S$ de l'erreur d'approximation du réseau :

<!--en:235d36ff-->
- **1 étape ($\mathrm{TV} = 0.315$) :** entièrement dominée par l'erreur d'indépendance parallèle ($0.314$) ; le nuage de points peuple visiblement les **trois modes fantômes** aux intersections des colonnes et des lignes des modes.

<!--en:cc067256-->
- **32 étapes ($\mathrm{TV} = 0.020$) :** l'erreur parallèle est divisée par $32\times$ pour tomber à $0.010$, ne laissant que l'erreur d'approximation fixe du réseau d'environ $\approx 0.010$.

<!--en:9b06ac2f-->
::: {.slide title="Passage à l'échelle sur des vêtements Fashion-MNIST binaires à 784 jetons"}

<!--en:f0e47f31-->
[Borne en bits par pixel et démasquage en 100 étapes]{.kicker}

<!--en:c3601525-->
Seuiller Fashion-MNIST en pixels binaires $\{0, 1\}$ avec le jeton de masque $[\textrm{M}] = 2$ transforme chaque image en $L = 784$ jetons. Un `MaskedUNet` à 3 canaux d'entrée et 2 canaux de sortie ($T = 100$) est entraîné pendant $6{,}000$ mises à jour :

<!--en:cb636943-->
- **Compression d'un facteur $4\times$ par rapport aux pixels indépendants :** la borne variationnelle atteint **$\approx 0.170\text{ bits/pixel}$** ($\approx 133$ bits par image de vêtement) contre $0.702\text{ bits/pixel}$ ($\approx 550$ bits) pour les marginales de pixels indépendants.

<!--en:e84840d5-->
- **Génération en 100 étapes ($\approx 8$ pixels démasqués par saut) :** produit des silhouettes binaires cohérentes de vêtements.

<!--en:cf3d13f3-->
::: {.slide title="Diagnostiquer l'échec du démasquage parallèle sur les images"}

<!--en:d54de35c-->
[Pourquoi 4 sauts fragmentent les vêtements en grains isolés]{.kicker}

<!--en:683a6c2f-->
Démasquer $L = 784$ pixels binaires en $S = 4$ sauts ($\approx 196$ par saut) face à $S = 100$ ou $784$ sauts ($\approx 1$ par saut) :

<!--en:91d6d9fa-->
- **4 étapes ($9\times$ plus de grains isolés que les données réelles) :** lors du saut 1, $\approx 196$ pixels sont tirés indépendamment selon la marginale entièrement masquée, créant un bruit poivre et sel non corrélé que les sauts suivants ne peuvent plus effacer.

<!--en:02fa7647-->
- **100 contre 784 étapes (baisse de $10\,\mathrm{SE}$ des grains isolés) :** passer de $100$ à $784$ étapes élimine $70\%$ des grains isolés excédentaires en utilisant *exactement le même U-Net entraîné*, démontrant que les artefacts à 100 étapes provenaient de l'erreur d'indépendance parallèle.

<!--en:a725fb6c-->
::: {.slide title="Unifier GPT, les modèles autorégressifs sans ordre fixe et BERT"}

<!--en:94a88708-->
[Les modèles de séquences comme cas particuliers de la diffusion masquée]{.kicker}

<!--en:c7de0916-->
- **Autorégressif (GPT) et AR indépendant de l'ordre :** démasquent $1$ jeton par appel ($L$ appels au total, $\mathrm{TV} = 0$) le long d'un préfixe causal de gauche à droite ou d'une permutation aléatoire $\sigma$ entraînée sur $u \sim U(0, 1)$ avec le poids $1/u$.

<!--en:432211d9-->
- **Modèle de langage par diffusion masquée (MDLM / LLaDA) :** entraîné sur $u \sim U(0, 1)$ avec le poids $1/u$, mais révèle $\approx L/S$ jetons par appel en parallèle, échangeant une erreur d'indépendance en $\propto 1/S$ contre $L/S\times$ moins d'appels séquentiels (chacun effectuant une passe complète sur les $L$ positions, sans cache KV).

<!--en:b2116ba3-->
- **Modèle de langage masqué (BERT) :** unique taux de masquage fixe $u = 0.15$ ; incapable de générer à partir de l'état initial entièrement masqué $u = 1.0$.

<!--en:0510fd7c-->
::: {.slide title="Bilan du chapitre §{num:chap_diffusion} : atouts et frontières ouvertes"}

<!--en:8fe36042-->
[Comparer les modèles de diffusion et de flot à travers l'espace de conception]{.kicker}

<!--en:ca65da3f-->
Tout au long des neuf sections, un même principe a guidé chaque générateur continu ou discret : **effectuer une régression vers le point propre à tous les niveaux de corruption, puis intégrer à rebours depuis le bruit ou le masque pur** :

<!--en:75b92111-->
| Capacité générative | Comment la diffusion / le flow matching y parvient | Compromis d'ingénierie inhérent et frontière ouverte |

<!--en:116280d5-->
| **Entraînement stable à un seul réseau** | Régression par moindres carrés sur $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \mathbf{u}_t$ ou $\log p(\mathbf{x}_0^i \mid \mathbf{x}_t)$ | Élimine l'instabilité minimax des GAN, mais impose une intégration multi-étapes à l'inférence |

<!--en:3bf226d6-->
| **Vraisemblances exactes et couverture des modes** | ELBO continue ($w(\lambda) \equiv 1$) et changement de variables par EDO | La meilleure pondération pour la vraisemblance ($w \equiv 1$) diffère de celle optimale pour la qualité perceptuelle ($e^{-\lambda/2}$) |

<!--en:1e557e9c-->
| **Échantillonnage EDO rapide en $20$–$50$ pas** | DDIM déterministe, Heun d'ordre 2 et solveurs multipas | Encore $20$–$50\times$ plus lent que les générateurs en 1 pas sans distillation secondaire d'application de flot |

<!--en:4cacbd64-->
| **Passage à la haute résolution ($512^2+$)** | Diffusion latente (VAE) + transformeurs de diffusion `adaLN-Zero` | Introduit un pipeline en deux étapes où la modélisabilité de l'autoencodeur limite la FD des échantillons |

<!--en:ee3a1a0a-->
| **Génération parallèle de jetons discrets** | Diffusion masquée absorbante ($w_t = (\bar\alpha_{t-1}-\bar\alpha_t)/(1-\bar\alpha_t)$) | Les révélations simultanées induisent une erreur d'indépendance en $\propto 1/S$ sans révision des jetons écrits |

<!--en:a9b7773e-->
::: {.slide title="Vérification des acquis : lois a posteriori absorbantes et erreur parallèle"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:7b309179-->
Vérifier la maîtrise des mécanismes de la diffusion discrète et masquée :

<!--en:09b9ac8e-->
1. **Visibilité sous noyau absorbant face au noyau uniforme :** sous un noyau de corruption uniforme $\mathbf{Q}_t = (1 - \beta_t)\mathbf{I} + (\beta_t/K)\mathbf{1}\mathbf{1}^\top$, chaque valeur du vocabulaire conserve une probabilité a posteriori strictement positive même aux positions non masquées. À quelle question le réseau doit-il répondre pour chaque jeton visible sous le noyau uniforme, à laquelle il n'a jamais à répondre sous le noyau absorbant ?

<!--en:8bd11106-->
2. **Poids de l'ELBO sous calendrier linéaire :** pour une paire de jetons ($L = 2$) sous un calendrier linéaire $\bar\alpha_t = 1 - t/T$ à $T = 32$ étapes, que valent les poids $w_1$ et $w_{32}$, et quel est le nombre pondéré espéré de jetons masqués à toute étape $t$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:2c954566-->
1. Sous le noyau uniforme, le réseau doit déterminer **si chaque jeton visible provient réellement des données propres ou s'il a été rééchantillonné aléatoirement par le bruit** ; sous le noyau absorbant, tout jeton visible ($\neq [\textrm{M}]$) est garanti propre à $100\%$.

<!--en:af7e3e43-->
2. Comme $w_t = 1/t$, on obtient **$w_1 = 1$** et **$w_{32} = 1/32$**. À l'étape $t$, le nombre espéré de jetons masqués vaut $L(t/T) = 2t/32$, de sorte que le nombre pondéré espéré vaut $(2t/32) \cdot (1/t) = \mathbf{1/16 = L/T}$ à chaque étape $t$.

<!--en:215bece6-->
::: {.slide title="Vérification des acquis : lois a posteriori absorbantes et erreur parallèle (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:1a1cd0da-->
3. **Dissocier l'erreur parallèle de l'erreur du réseau :** sur la paire du mélange quantifié, un échantillonneur à oracle exact commet une erreur en variation totale de $0.314 / S$, tandis que le modèle entraîné `pair_model` affiche $\mathrm{TV} = 0.020$ à $S = 32$ étapes. Porter le budget de l'échantillonneur à $S = 1{,}024$ étapes fera-t-il descendre l'erreur TV du réseau entraîné sous $0.005$ ?

<!--en:23db34b8-->
**Réponse :**

<!--en:0e8da30b-->
3. **Non :** à $S = 32$, l'erreur d'indépendance parallèle vaut $0.314/32 \approx 0.010$ et l'erreur d'approximation conditionnelle propre au réseau entraîné vaut $\approx 0.010$. Prendre $S = 1{,}024$ élimine le terme en $0.314/S$, mais l'erreur du réseau d'environ $\approx 0.010$ demeure fixe quel que soit le nombre d'étapes.

<!--en:67572005-->
::: {.slide title="Résumé : modèles de diffusion discrète et masquée"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:faf9cb35-->
| Concept / Formule | Expression mathématique | Propriété clé / Loi d'échelle | Rôle en diffusion discrète |

<!--en:affff6b7-->
| **Chaîne directe absorbante** | $\bar{\mathbf{Q}}_t = \bar\alpha_t\mathbf{I} + (1 - \bar\alpha_t)\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ | Le jeton survit $t$ étapes avec prob. $\bar\alpha_t = \prod_{s \le t}(1-\beta_s)$ | Envoie toute séquence sur le masque complet $[\textrm{M}]^L$ en $\bar\alpha_T = 0$ |

<!--en:cd2431a4-->
| **Loi a posteriori par étape absorbante** | $q(\mathbf{x}_{t-1} = \mathbf{x}_0 \mid [\textrm{M}], \mathbf{x}_0) = w_t = \frac{\bar\alpha_{t-1}-\bar\alpha_t}{1-\bar\alpha_t}$ | Les jetons visibles sont copiés ($\mathbf{x}_t$) ; les masques se révèlent avec prob. $w_t$ | Concentre toute la divergence KL sur les positions masquées |

<!--en:a767ec5a-->
| **ELBO de diffusion masquée** | $\sum_{t=1}^T w_t\,\mathbb{E}_q\!\big[\sum_{i:\mathbf{x}_t^i=[\textrm{M}]} -\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)\big]$ | Limite continue $\int_0^1 \frac{1}{u}\mathbb{E}_u[\ell]\,du$ ; $w_t = 1/t$ si linéaire | Borne invariante au calendrier ; prédicteur optimal indépendant du temps |

<!--en:c94ca324-->
| **Plancher d'ELBO factorisée** | $H(X^1, X^2) + \frac{1}{T}I(X^1; X^2)$ | L'excédent sur l'entropie s'annule quand $1/T \to 0$ | Le MLP entraîné à 2 jetons approche le plancher théorique à $0.001$ nat près |

<!--en:6dc120df-->
| **Erreur d'indépendance parallèle** | $q_S = (1 - \frac{1}{S})p + \frac{1}{S}p^1 \otimes p^2$ | $\mathrm{TV}(q_S, p) = \mathrm{TV}(p^1 \otimes p^2, p)/S \propto 1/S$ | Les révélations simultanées tirent selon le produit des marginales (grains/fantômes) |
