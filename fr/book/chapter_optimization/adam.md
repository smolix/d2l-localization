<!--en:a8637903-->
# Adam et AdamW

<!--en:ef5fe0e6-->
Dans la :numref:`sec_test_models`, la SGD par mini-lots ordinaire nécessitait un taux d'apprentissage de $\eta = 0.5$ sur `TinyLM` pour atteindre une perte d'environ $2.1$ nats/octet. Adam, avec $\eta = 3 \times 10^{-3}$ – un taux d'apprentissage plus de cent fois inférieur –, atteint $1.59$ nat/octet au bout des mêmes $2{,}000$ pas, comme nous allons le mesurer ci-dessous. Pourquoi un optimiseur doté d'un taux d'apprentissage nominal cent fois plus petit entraîne-t-il plus vite, et pourquoi constitue-t-il le choix universel par défaut pour les transformeurs ?

<!--en:894e3ede-->
Le momentum (:numref:`sec_momentum`) moyenne les gradients au fil du temps mais applique toujours une unique taille de pas scalaire à chaque paramètre. Or, dans les réseaux profonds, et tout particulièrement dans les transformeurs, l'amplitude des gradients varie de plusieurs ordres de grandeur entre les plongements, les projections d'attention, les couches de MLP et les paramètres de normalisation. **Adam** (*Adaptive Moment Estimation*, :citet:`Kingma.Ba.2014`) associe le momentum à un préconditionneur par coordonnée fondé sur la moyenne quadratique (RMS, pour *root-mean-square*) des gradients, issu d'**AdaGrad** :cite:`Duchi.Hazan.Singer.2011` et de **RMSProp** :cite:`Tieleman.Hinton.2012`. Diviser la mise à jour de chaque coordonnée par l'échelle historique de son propre gradient transforme le taux d'apprentissage $\eta$ en une longueur de pas directe dans l'espace des paramètres, plutôt qu'en un simple multiplicateur appliqué aux gradients bruts.

<!--en:8315c05e-->
Cette même division coordonnée par coordonnée met cependant en défaut la régularisation $\ell_2$ classique : l'ajout de $\frac{\lambda}{2}\|\mathbf{x}\|^2$ à la perte remet à l'échelle le taux de décroissance de chaque poids selon l'inverse de l'échelle de son gradient. :citet:`Loshchilov.Hutter.2019` ont résolu ce problème en découplant la décroissance des poids du préconditionneur adaptatif, donnant naissance à **AdamW**. Dans cette section, nous retraçons la progression d'AdaGrad et RMSProp jusqu'à Adam, mesurons les échelles de gradient par coordonnée et comparons Adam à la SGD avec momentum sur `TinyLM`, établissons AdamW ainsi que son échelle de temps de décroissance $\tau = 1/(\eta\lambda)$ et sa norme d'équilibre, puis détaillons quels groupes de paramètres doivent être exemptés de la décroissance des poids.

<!--en:8056206f-->
## Taux d'apprentissage adaptatifs par coordonnée

<!--en:a42d48be-->
### AdaGrad et RMSProp

<!--en:1ba631ca-->
Dans les modèles présentant des caractéristiques creuses ou hétérogènes (comme les plongements de jetons où les jetons fréquents apparaissent dans chaque mini-lot tandis que les jetons rares n'apparaissent qu'occasionnellement), un unique taux d'apprentissage global ne peut convenir à toutes les coordonnées. **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` accumule élément par élément la somme cumulée des carrés des gradients $\mathbf{s}_t$ et met le pas de chaque coordonnée à l'échelle de manière inversement proportionnelle à $\sqrt{\mathbf{s}_t + \epsilon}$ :

<!--en:f0633bad-->
où $\mathbf{s}_0 = \mathbf{0}$ et $\epsilon > 0$ évite toute division par zéro. Dans une vallée alignée sur les axes, mettre chaque coordonnée à l'échelle selon l'amplitude de son propre gradient compense automatiquement l'écart de courbure directionnelle, agissant comme une approximation fondée uniquement sur les gradients du préconditionneur diagonal de la :numref:`subsec_gd-preconditioning` (:numref:`subsec_mdl-per-coordinate`).

<!--en:0a169e47-->
Comme $\mathbf{s}_t$ accumule les carrés des gradients de manière monotone et non bornée, la taille de pas effective d'AdaGrad décroît en $O(t^{-1/2})$ en présence de gradients stochastiques persistants, ce qui finit par bloquer la progression sur les réseaux profonds non convexes. **RMSProp** :cite:`Tieleman.Hinton.2012` remplace cette somme cumulée par une moyenne mobile exponentielle (EMA) $\mathbf{v}_t$ des carrés des gradients sur une fenêtre d'environ $\sim 1/(1-\beta_2)$ pas :

<!--en:7ba73e1a-->
*(Remarque : conformément aux notations usuelles en optimisation, $\mathbf{v}_t$ désigne ici la moyenne des carrés des gradients d'ordre deux, et non le vecteur de vitesse de la :numref:`sec_momentum`.)* En oubliant les gradients anciens, RMSProp conserve une taille de pas non évanescente même à partir d'un taux d'apprentissage modéré $\eta = 0.4$ :

<!--en:7913f864-->
Relevons deux propriétés de l':eqref:`eq_rmsprop` :

<!--en:246c077e-->
1. **Amplification des premiers pas en l'absence de correction du biais :** comme $\mathbf{v}_0 = \mathbf{0}$, le premier pas vérifie $\mathbf{v}_1 = (1 - \beta_2)\mathbf{g}_1^2$, ce qui provoque un saut initial surdimensionné d'amplitude $\eta/\sqrt{1-\beta_2} \approx 3.16\,\eta$ pour $\beta_2 = 0.9$ (et $31.6\,\eta$ pour $\beta_2 = 0.999$).

<!--en:a4103cec-->
2. **Longueur de pas normalisée :** dès que le gradient d'une coordonnée conserve une amplitude à peu près stationnaire, $\sqrt{v_t} \approx |g_t|$ et la mise à jour est d'amplitude $\approx \eta$ aussi petit que devienne $|g_t|$. Au voisinage d'un minimum, une méthode adaptative à taux constant oscille donc dans un voisinage en $O(\eta)$ tant que $\eta$ n'est pas réduit par un calendrier de décroissance (:numref:`sec_scheduler`).

<!--en:7d762b3b-->
### Adam et la correction du biais

<!--en:d91eeacc-->
**Adam** :cite:`Kingma.Ba.2014` associe une EMA du moment d'ordre un (momentum, $\mathbf{m}_t$) à une EMA du moment d'ordre deux non centré ($\mathbf{v}_t$), et applique une **correction du biais** exacte aux deux estimateurs. En déroulant $\mathbf{v}_t = (1-\beta_2)\sum_{s=1}^t \beta_2^{t-s}\mathbf{g}_s^2$ à partir de $\mathbf{v}_0 = \mathbf{0}$, nous constatons que la somme des poids vaut $1 - \beta_2^t$ au lieu de $1$. Diviser par $1 - \beta_1^t$ et $1 - \beta_2^t$ fournit des estimateurs sans biais des moments $\hat{\mathbf{m}}_t$ et $\hat{\mathbf{v}}_t$ :

<!--en:7a1252af-->
La mise à jour des paramètres divise le moment d'ordre un corrigé du biais par l'échelle RMS par coordonnée $\sqrt{\hat{\mathbf{v}}_t}$ :

<!--en:5c2b5f66-->
Les valeurs standard par défaut sont $\beta_1 = 0.9$, $\beta_2 = 0.999$ (ou $\beta_2 = 0.95$ pour l'entraînement des grands modèles de langage :cite:`brown2020language`) et $\epsilon = 10^{-8}$. En $t = 1$, $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ et $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, de sorte que le pas initial vaut exactement $-\eta\,\operatorname{sign}(\mathbf{g}_1)$.

<!--en:e2a17231-->
Plus généralement, remettre à l'échelle n'importe quelle coordonnée de l'objectif par une constante strictement positive $c > 0$ multiplie à la fois $\hat{m}_{t,i}$ et $\sqrt{\hat{v}_{t,i}}$ par $c$, laissant leur rapport invariant (lorsque $\epsilon \to 0$). Ainsi, **sous Adam, $\eta$ spécifie directement une longueur de pas par coordonnée dans l'espace des paramètres** : une coordonnée dont le gradient garde un signe cohérent se déplace d'environ $\approx \eta$ par pas, tandis qu'une coordonnée dominée par un bruit de moyenne nulle se déplace d'environ $\approx \eta\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23\,\eta$.

<!--en:bf6d195e-->
Implémenter Adam de zéro nécessite de maintenir le compteur de pas $t$ ainsi que les deux accumulateurs $(\mathbf{m}, \mathbf{v})$ pour chaque tenseur de paramètres :

<!--en:bf97666a-->
## Adam sur un modèle de langage

<!--en:0b5e2a05-->
### Échelles de gradient et comparaison avec la SGD sur `TinyLM`

<!--en:55d22636-->
Pourquoi la mise à l'échelle par coordonnée est-elle si déterminante pour les transformeurs ? Pour mesurer les échelles de gradient à travers `TinyLM` (:numref:`subsec_tinylm`), nous chargeons tout d'abord le jeu de données `WikiText103` ($b = 64$, longueur de fenêtre $64$) :

<!--en:cf723051-->
Nous définissons ensuite `gradients(model, data)` pour calculer la moyenne quadratique (RMS) du gradient de chaque tenseur de paramètres sur $10$ mini-lots, `snapshot(model)` pour cloner les valeurs des paramètres, ainsi qu'une instance initiale de `TinyLM` entraînée avec Adam ($\eta = 3 \times 10^{-3}$) :

<!--en:a9ff1c09-->
En regroupant les tenseurs selon les $8$ types fonctionnels de paramètres à l'aide de `rms_by_kind`, nous comparons l'amplitude RMS de leurs gradients au pas $0$ et au pas $500$, en regard de la longueur de pas normalisée d'Adam $\|\Delta\mathbf{x}\|_{\text{RMS}} / \eta$ :

<!--en:4bbed372-->
Les amplitudes brutes des gradients s'étendent sur un **facteur $40\times$** à l'initialisation (de $\sim 2 \times 10^{-4}$ sur les plongements de jetons jusqu'à $\sim 7 \times 10^{-3}$ sur les biais) et sur un **facteur $15\times$** au pas $500$. Sous la SGD, un unique taux d'apprentissage scalaire déplace les groupes présentant les plus grands gradients (biais, LayerNorm, tête de sortie) $15\text{--}40\times$ plus vite que les plongements ; sous Adam, la taille de pas normalisée à travers les huit groupes de paramètres demeure contenue dans une bande étroite d'un facteur $2\times$ ($0.1\eta\text{--}0.3\eta$, proche du rapport de bruit pur $\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23$).

<!--en:9fc21fb7-->
Comme les échelles de gradient dans `TinyLM` se situent autour de $10^{-4}\text{--}10^{-2}$ et que l'EMA d'Adam intègre $(1-\beta_1) = 0.1$, Adam avec $\eta \sim 3 \times 10^{-3}$ produit des pas de paramètres d'amplitude comparable à ceux de la SGD avec un momentum de $0.9$ à $\eta \sim 0.3$. Pour comparer les deux optimiseurs sur $3$ graines aléatoires partagées, nous mettons d'abord en place les fermetures de création du modèle et des optimiseurs `make_lm`, `make_sgd` et `make_adam` :

<!--en:b105798f-->
Nous balayons ensuite la SGD avec momentum sur $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ et Adam sur $\eta \in \{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\}$ à partir de poids initiaux identiques pour chaque graine :

<!--en:60a250e9-->
En résumant chaque optimiseur à son meilleur taux d'apprentissage (`best_rate`), nous comparons la plage utilisable de taux d'apprentissage (à moins de $0.15$ nat de l'optimum), le nombre de pas requis pour atteindre $1.8$ nat, les pics maximaux de perte sur un seul pas et les trajectoires de perte lissées :

<!--en:7102bfae-->
Sur `TinyLM`, Adam atteint une perte cible de $1.8$ nat en près de deux fois moins de pas que la SGD avec momentum ($650\text{--}800$ contre $1{,}100\text{--}1{,}500$), termine à une perte finale plus basse, fonctionne sur une fenêtre de taux d'apprentissage utilisables d'un facteur $10\times$ (de $10^{-3}$ à $10^{-2}$) et demeure fini même à $\eta = 3 \times 10^{-2}$ car la longueur de sa mise à jour normalisée est bornée par $\eta$. Le meilleur taux de la SGD, $\eta = 0.3$, se situe un seul cran de grille sous la divergence : ses pires pics de perte sur un pas dépassent de plusieurs fois ceux d'Adam, et à $\eta = 0.5$ la plupart des exécutions divergent vers `inf`. Sur des transformeurs plus vastes dotés de vocabulaires en sous-mots, cet écart se creuse encore davantage en raison de l'hétérogénéité par blocs de la hessienne :cite:`Zhang.Chen.Ding.ea.2024` et de la distribution à queue lourde des fréquences de jetons :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`.

<!--en:333a8557-->
Dans cette exécution, un pic fait reculer une graine de la SGD si loin qu'elle n'atteint jamais $1.8$.

<!--en:f11b62d5-->
### Rôle de $\epsilon$ et limites de l'estimation du moment d'ordre deux

<!--en:6dbe2a5b-->
Dans l':eqref:`eq_adam-update`, $\epsilon$ plafonne le taux d'apprentissage effectif maximal par coordonnée à $\eta / \epsilon$ ; dans la limite $\epsilon \gg \sqrt{\hat{v}_{t,i}}$, Adam se réduit à la SGD avec momentum de taille de pas $(1-\beta_1)\eta/\epsilon$. À l'inverse, lorsque $\beta_2$ est trop petit, une estimation du moment d'ordre deux à mémoire courte peut accorder un poids excessif à de petits gradients fréquents par rapport à de grands gradients opposés plus rares : un phénomène exploité par :citet:`Reddi.Kale.Kumar.2019` pour construire un contre-exemple convexe périodique synthétique ($+4, -1, -1$) sur lequel Adam à faible $\beta_2$ ne converge pas (:numref:`subsec_mdl-adam-counterexample` ; exercice :exref:`ex_adam-two-repairs-variance-estimate`). En pratique, maintenir $\beta_2 \in [0.95, 0.999]$ évite cette pathologie sans recourir à des maximums cumulés monotones (AMSGrad).

<!--en:faf73fbb-->
## Décroissance découplée des poids (AdamW)

<!--en:7b574ad8-->
### Régularisation $\ell_2$ couplée contre décroissance découplée des poids

<!--en:6529a6bf-->
Sous la SGD ordinaire (:numref:`sec_weight_decay`), ajouter une pénalité $\ell_2$ égale à $\frac{\lambda}{2}\|\mathbf{x}\|^2$ à la fonction objectif ajoute $\lambda\mathbf{x}_t$ au gradient, ce qui est mathématiquement identique à un rétrécissement des poids par un facteur $(1 - \eta\lambda)$ avant chaque pas :

<!--en:52fe8f24-->
En revanche, lorsque le gradient pénalisé $\mathbf{g}_t + \lambda\mathbf{x}_t$ est fourni à Adam, le terme de pénalité se trouve divisé par le préconditionneur de chaque coordonnée $\sqrt{\hat{v}_{t,i}} + \epsilon$ :

<!--en:35729dec-->
Sous une régularisation $\ell_2$ couplée, les poids dont les gradients de perte sont faibles subissent une décroissance jusqu'à $10^3\times$ plus agressive que ceux dont les gradients sont élevés ; ou bien, lorsque $\lambda|x_{t,i}|$ domine le gradient de la perte, Adam normalise la pénalité par sa propre amplitude et ramène le poids vers zéro à la vitesse $\eta$ par pas jusqu'à ce que $\lambda|x| \sim |g_{\text{loss}}|$.

<!--en:0d7dd9bb-->
:citet:`Loshchilov.Hutter.2019` ont introduit **AdamW**, qui découple la décroissance des poids du pas de gradient adaptatif :

<!--en:3744beaf-->
où $\hat{\mathbf{m}}_t$ et $\hat{\mathbf{v}}_t$ sont calculés uniquement à partir du gradient de la perte sur les données $\mathbf{g}_t$.

<!--en:1d103323-->
Pour comparer l'absence de décroissance, la version couplée `Adam + l2` et la version découplée `AdamW` sur `TinyLM`, nous définissons d'abord `matrix_rms` afin de mesurer le RMS élément par élément des matrices de poids 2D hors plongements, ainsi que `train_tracked` pour enregistrer à la fois les pertes par pas et le RMS matriciel tous les $250$ pas :

<!--en:7b802673-->
L'exécution des trois configurations pendant $1{,}000$ pas à $\eta = 3 \times 10^{-3}$ et $\lambda = 0.1$ à partir d'une graine commune met en évidence le contraste spectaculaire entre la pénalité $\ell_2$ couplée et la décroissance découplée des poids :

<!--en:8f23c06c-->
La configuration couplée `Adam + l2` à $\lambda = 0.1$ effondre les matrices de poids cachées d'un RMS initial de $0.045$ jusqu'à $< 0.003$, détruisant les représentations du réseau et figeant la perte au niveau de l'entropie unigramme des fréquences d'octets ($\sim 3.2$ nats/octet). La version découplée `AdamW` s'entraîne proprement aux côtés de la référence non régularisée tout en bornant la croissance des poids.

<!--en:c41f0208-->
### Échelle de temps de la décroissance et norme d'équilibre

<!--en:3d808424-->
En notant $\mathbf{u}_t = \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ la direction de mise à jour normalisée d'Adam et en déroulant l':eqref:`eq_adamw` sur $t$ pas, nous obtenons

<!--en:b2eb197f-->
Ainsi, AdamW exprime les paramètres $\mathbf{x}_t$ comme une moyenne mobile pondérée exponentiellement des mises à jour passées, avec un facteur de décroissance $1 - \eta\lambda \approx e^{-\eta\lambda}$ et une **échelle de temps de décroissance** caractéristique de

<!--en:b9b66ece-->
pas :cite:`Wang.Aitchison.2025`. Pour $\eta = 3 \times 10^{-3}$ et $\lambda = 0.1$, l'échelle de temps de décroissance vaut $\tau = 1 / 0.0003 \approx 3{,}333$ pas. Sur un entraînement de $T$ pas, la décroissance des poids agit sur $T / \tau = T\eta\lambda$ échelles de temps.

<!--en:6c1dcbd9-->
Sur des entraînements plus longs que $\tau = 1/(\eta\lambda)$, les poids initiaux s'estompent et chaque coordonnée $x_{t,i}$ atteint une **norme d'équilibre** stochastique où le rétrécissement par pas $\eta\lambda x_{t,i}$ compense l'injection des mises à jour normalisées $-\eta n_{t,i}$ (avec $n_{t,i} = g_{t,i}/\sqrt{\hat{v}_{t,i}}$ de carré moyen unitaire $\sigma^2 \approx 1$). Par exactement la même récurrence de variance que pour la boule de bruit de la SGD (:numref:`sec_sgd`), en remplaçant la courbure par $\lambda_{\text{decay}}$ :

<!--en:fc419ecd-->
Stabiliser la moyenne quadratique des poids à $\text{RMS}(\mathbf{x}_\infty) \propto \sqrt{\eta / (2\lambda)}$ stabilise le **taux relatif de mise à jour angulaire** des matrices de poids normalisées à $\eta / \text{RMS}(\mathbf{x}_\infty) \propto \sqrt{2\eta\lambda}$ (*équilibre rotationnel*, :citet:`Kosson.Messmer.Jaggi.2024`), évitant la croissance incontrôlée en marche aléatoire en $\sqrt{t}$ des poids non régularisés qui ferait sinon décroître la taille de pas angulaire effective en $1/\sqrt{t}$ lors de longs préentraînements :cite:`DAngelo.Andriushchenko.Varre.ea.2024`. Lors d'un balayage sur $\eta$, maintenir constant le rétrécissement par pas $s = \eta\lambda$ (et donc l'échelle de temps $\tau = 1/s$) découple la recherche du taux d'apprentissage de l'échelle de temps de décroissance :cite:`Loshchilov.Hutter.2019,Wang.Aitchison.2025,Bergsma.Dey.Gosal.ea.2025b`.

<!--en:04ee3719-->
### Paramètres exemptés de décroissance des poids et mémoire de l'état de l'optimiseur

<!--en:6842756a-->
Les recettes standard d'entraînement des transformeurs appliquent la décroissance découplée des poids aux matrices de poids et en exemptent les biais ainsi que les paramètres de normalisation. OLMo 2 exempte en outre les tables de plongements, choix que nous adoptons ici. La décroissance ne s'applique dès lors **qu'aux matrices de projection internes 2D** ($90\%$ de `TinyLM`), tandis que deux groupes de paramètres en sont exemptés ($\lambda = 0$) :

<!--en:834db49d-->
1. **Biais 1D et vecteurs de gain et de décalage de LayerNorm/RMSNorm :** les facteurs d'échelle de normalisation démarrent près de $1$ et contrôlent directement la variance des caractéristiques ; les faire décroître vers zéro déforme les activations des couches au lieu de réguler la vitesse de mise à jour angulaire.

<!--en:9fba5b40-->
2. **Tables de plongements de jetons et de plongements positionnels (exemption d'OLMo 2) :** les lignes de plongements de jetons ne reçoivent de gradients que lorsque leur jeton figure dans un mini-lot, alors que la décroissance découplée rétrécit chaque ligne à chaque pas, écrasant les représentations des jetons rares et gonflant les gradients des couches LayerNorm situées en aval :cite:`OLMo.2025`.

<!--en:ef05da27-->
### Mémoire occupée par l'état de l'optimiseur

<!--en:22924577-->
Enfin, maintenir les deux accumulateurs par paramètre $(\mathbf{m}_t, \mathbf{v}_t)$ double l'empreinte mémoire statique liée aux paramètres. En virgule flottante 32 bits ($4$ octets par scalaire), chaque paramètre entraînable requiert **$16$ octets** de mémoire sur l'accélérateur : $4$ octets pour le paramètre $\mathbf{x}$, $4$ octets pour le gradient $\mathbf{g}$ et $8$ octets pour l'état d'AdamW $(\mathbf{m}, \mathbf{v})$ (:numref:`sec_memory_precision`). Pour un modèle à $10^9$ paramètres, l'état de l'optimiseur occupe à lui seul $8\text{ GB}$ avant même de stocker la moindre activation. Geler des paramètres (en les excluant de l'optimiseur) ou quantifier et factoriser $(\mathbf{m}, \mathbf{v})$ élimine ou compresse directement ce surcoût de $8$ octets par paramètre.

<!--en:d7363093-->
Tandis qu'AdamW normalise chaque coefficient de poids indépendamment, les matrices de poids 2D agissent comme des opérateurs linéaires sur les vecteurs d'activations. La :numref:`sec_muon` examine s'il est possible de faire encore mieux en normalisant la mise à jour de chaque matrice de poids 2D en tant qu'opérateur global plutôt que coefficient par coefficient.

<!--en:30ac03ff-->
## Résumé

<!--en:45a7a112-->
**AdaGrad** met chaque coordonnée à l'échelle selon l'inverse de la racine carrée de la somme cumulée des carrés de ses gradients, **RMSProp** remplace cette somme non bornée par une moyenne mobile exponentielle à oubli $\mathbf{v}_t$, et **Adam** y ajoute le momentum du moment d'ordre un $\mathbf{m}_t$ accompagné des corrections du biais $1 - \beta_1^t$ et $1 - \beta_2^t$. Diviser $\hat{\mathbf{m}}_t$ par $\sqrt{\hat{\mathbf{v}}_t}$ rend Adam invariant à tout changement d'échelle diagonal du gradient, faisant de $\eta$ une longueur de pas directe par coordonnée dans l'espace des paramètres et égalisant l'amplitude des mises à jour entre les groupes de paramètres d'un transformeur dont les gradients bruts diffèrent d'un facteur $15\text{--}40\times$. **AdamW** découple la décroissance des poids $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$ du préconditionneur adaptatif, instaurant une échelle de temps de décroissance uniforme $\tau = 1/(\eta\lambda)$, un RMS d'équilibre des poids proportionnel à $\sqrt{\eta/(2\lambda)}$ et un pas angulaire relatif stationnaire proportionnel à $\sqrt{2\eta\lambda}$. Les recettes usuelles n'appliquent la décroissance qu'aux matrices de poids 2D tout en exemptant les biais 1D et les paramètres de normalisation (ainsi que, suivant OLMo 2, les tables de plongements), l'état $(\mathbf{m}_t, \mathbf{v}_t)$ représentant $8$ des $16$ octets par paramètre entraînable en `float32`.

<!--en:2294243a-->
## Exercices

<!--en:8a807910-->
1. [code] **Rotation des coordonnées et invariance d'échelle diagonale.**
    1. Vérifiez avec `adam_2d` sur `d2l.f_valley` qu'Adam est invariant à la multiplication de l'objectif par $c > 0$ (pour $c \gg \epsilon$) ainsi qu'au passage de $\lambda_2$ de $4$ à $400$.
    1. Faites pivoter la vallée de $45^\circ$ en posant $f(\mathbf{x}) = 0.05(x_1 + x_2)^2 + (x_1 - x_2)^2$. Exécutez `adagrad_2d`, `rmsprop_2d` et `adam_2d` à $\eta = 0.4$ pendant $2{,}000$ pas sur la vallée non pivotée et sur la vallée pivotée (ainsi qu'avec $\lambda_2 = 400$), puis expliquez pourquoi écarter la base propre des axes de coordonnées rétablit le mauvais conditionnement pour les préconditionneurs diagonaux.
   :exlabel:`ex_adam-rotation`

<!--en:5dab189c-->
1. [code] **Cycles limites à taux constant et AMSGrad.** ●
    1. Montrez que si une coordonnée 1D alterne selon $x_t = (-1)^t a$ sur $f(x) = \frac{\lambda}{2}x^2$ sous Adam, son amplitude vaut $a = \frac{1-\beta_1}{1+\beta_1}\frac{\eta}{2}$ indépendamment de $\lambda$.
    1. Exécutez `adam_2d` sur `f_valley` pendant $20{,}000$ pas et expliquez pourquoi l'itéré s'approche à moins de $10^{-40}$ de l'origine tant que $\hat{v}_t$ garde la mémoire des gradients initiaux, avant d'être éjecté dès que $\hat{v}_t$ décroît sous le seuil de stabilité du momentum. Vérifiez que remplacer $\hat{v}_t$ par $\max_{s \le t} \hat{v}_s$ (AMSGrad) empêche cette éjection.
   :exlabel:`ex_adam-constant-rate`

<!--en:661a48c7-->
1. [extended] **Jetons fréquents ou rares et taux d'apprentissage par groupe.**
    1. Selon :citet:`Kunstner.Yadav.Milligan.ea.2024`, partitionnez les $256$ valeurs d'octets de `WikiText103` en jetons fréquents ($\ge 0.1\%$) et rares ($< 0.1\%$), puis comparez la perte de validation sur chaque groupe sous la SGD avec momentum réglée, sous Adam et sous la descente par le signe avec momentum ($\eta\,\operatorname{sign}(\mathbf{m}_t)$).
       :exlabel:`ex_adam-frequent-and-rare-tokens`
    1. Attribuez des taux d'apprentissage distincts aux trois groupes de paramètres de `TinyLM` (plongements, matrices 2D, vecteurs 1D) sous la SGD avec momentum, et mesurez quelle part de l'écart entre la SGD et Adam est comblée par une mise à l'échelle par groupe par rapport à une mise à l'échelle par coordonnée.
       :exlabel:`ex_adam-per-group-learning-rates`

<!--en:0765ea34-->
1. [code] **Gradients périodiques défavorables et corrections du moment d'ordre deux.** Sur la suite 3-périodique $f_t(x) = 4x$ ($t \equiv 1 \pmod 3$) et $f_t(x) = -x$ sinon pour $x \in [-1, 1]$ :cite:`Reddi.Kale.Kumar.2019`, exécutez Adam avec $\beta_1 = 0, \beta_2 = 1/17, \eta_t = 0.5/\sqrt{t}$ et comparez-le à AMSGrad ainsi qu'à Yogi :cite:`Zaheer.Reddi.Sachan.ea.2018`.
   :exlabel:`ex_adam-two-repairs-variance-estimate`

<!--en:dc804bc8-->
1. **Deux régimes limites d'AdamW et équilibre rotationnel.**
   :exlabel:`ex_adamw-two-limits`
    1. Pour $x_{t+1} = (1 - \eta\lambda)x_t - \eta n_t$, établissez l'équilibre déterministe $|x_\infty| = 1/\lambda$ lorsque $n_t = -1$ est constant, l'équilibre de bruit centré $\mathbb{E}[x_\infty^2] \approx \eta/(2\lambda)$ lorsque $n_t$ est i.i.d. avec $\mathbb{E}[n_t]=0, \mathbb{E}[n_t^2]=1$, ainsi que l'équilibre mixte $\mathbb{E}[x_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$ lorsque $n_t = \bar{n} + \xi_t$.
    1. Simulez $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\mathbf{u}_t$ dans $\mathbb{R}^{1000}$ avec $\mathbf{u}_t \perp \mathbf{x}_t$ :cite:`Kosson.Messmer.Jaggi.2024` afin de vérifier que le RMS d'équilibre correspond à $\sqrt{\eta/(2\lambda)}$ et que l'angle de rotation par pas correspond à $\sqrt{2\eta\lambda}$.

<!--en:6ca9574e-->
1. [code] **Recherche conjointe sur $(\eta, \lambda)$ et exemptions par groupe de paramètres.** ●
    1. Entraînez `TinyLM` sur $8{,}000$ fenêtres chevauchantes de `d2l.TimeMachine` pendant $800$ pas sur une grille de valeurs de $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ et de $\lambda$, en comparant la paramétrisation par $\lambda$ à la paramétrisation par le rétrécissement par pas $s = \eta\lambda$.
       :exlabel:`ex_adamw-joint-search`
    1. Comparez la perplexité de validation sur `WikiText103` pour $\lambda \in \{0.5, 1.0\}$ lorsque la décroissance s'applique à tous les paramètres ou uniquement aux matrices de poids 2D (:numref:`subsec_adamw-what-not-to-decay`), et déterminez si l'essentiel du gain provient de l'exemption des plongements ou de celle des vecteurs 1D.
       :exlabel:`ex_adamw-exemptions`

<!--en:0b71c54f-->
[Discussions](https://d2l.discourse.group/t/1078)

<!--en:d5ba59f0-->
[Discussions](https://d2l.discourse.group/t/1079)

<!--en:2ecbc1b4-->
Méthodes à taux d'apprentissage adaptatif : AdaGrad, RMSProp, Adam et AdamW<br>**mise à l'échelle RMS par coordonnée · correction du biais · invariance de la longueur de pas · décroissance découplée des poids · échelle de temps et norme d'équilibre**

<!--en:97a0d94f-->
::: {.slide title="Pourquoi les transformeurs ont besoin de taux d'apprentissage par coordonnée"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:08656d77-->
- **Disparité de gradient de 40× entre couches :** dans un transformeur, l'amplitude brute des gradients varie d'un facteur $15\text{--}40\times$ entre les plongements de jetons, les projections d'attention, les couches de MLP et les paramètres de LayerNorm, ce qui sous-entraîne les plongements sous n'importe quel pas scalaire de SGD.

<!--en:93b5e1ac-->
- **Préconditionnement RMS adaptatif :** diviser la mise à jour de chaque coordonnée par l'échelle RMS historique de son gradient transforme $\eta$ en une **longueur de pas directe par coordonnée dans l'espace des paramètres** ($\eta^\star \approx 3 \times 10^{-3}$ contre $0.5$ pour la SGD) et impose de **découpler la décroissance des poids** (AdamW).

<!--en:3b357688-->
::: {.slide title="AdaGrad : préconditionnement par cumul des carrés de gradients"}

<!--en:a292733c-->
[Mise à l'échelle par coordonnée]{.kicker}

<!--en:b6dc4e9f-->
**AdaGrad** (Duchi et al., 2011) accumule élément par élément la somme cumulée des carrés des gradients $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$ à partir de $\mathbf{s}_0 = \mathbf{0}$ et met chaque coordonnée à l'échelle inversement à $\sqrt{\mathbf{s}_t + \epsilon}$ :

<!--en:765af9e7-->
- **Caractéristiques rares ou fréquentes :** les coordonnées rarement mises à jour (p. ex. les plongements de jetons rares) conservent un petit dénominateur $\sqrt{s_{t,i}}$ et effectuent des pas complets chaque fois que leur caractéristique apparaît.

<!--en:78de294a-->
- **Préconditionnement automatique aligné sur les axes :** comme $|g_i| = \lambda_i |x_i|$ est proportionnel à la courbure, diviser par $\sqrt{s_{t,i}}$ annule la disparité $\kappa = 20$ entre $x_1$ et $x_2$ dans la vallée.

<!--en:876d2768-->
::: {.slide title="RMSProp : moyennes mobiles à oubli des carrés de gradients"}

<!--en:dd0f2e3d-->
[Oublier les gradients anciens]{.kicker}

<!--en:0e4e33d1-->
- **Pourquoi AdaGrad stagne sur les réseaux profonds :** comme $\mathbf{s}_t = \sum_{s=1}^t \mathbf{g}_s^2$ croît de façon monotone sans borne ($\mathbf{s}_t \propto t$), la taille de pas effective d'AdaGrad décroît en $O(t^{-1/2})$ et interrompt prématurément l'apprentissage.

<!--en:147142ef-->
- **RMSProp** (Tieleman et Hinton, 2012) remplace la somme cumulée par une moyenne mobile exponentielle (EMA) sur une fenêtre de mémoire de $\tau_2 = \frac{1}{1-\beta_2}$ pas :
  $$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2$$

<!--en:b6acf52a-->
- En oubliant les gradients anciens (fenêtre de pas telle que $\beta_2 = 0.9 \implies 10$), RMSProp maintient une taille de pas non évanescente et converge rapidement dans la vallée pour $\eta = 0.4$.

<!--en:06425692-->
::: {.slide title="Deux conséquences d'une normalisation RMS non corrigée"}

<!--en:e6a92478-->
[Sauts initiaux et oscillations tardives]{.kicker}

<!--en:88ac056d-->
- **1. Amplification du pas au démarrage à froid :** à partir de $\mathbf{v}_0 = \mathbf{0}$, le pas 1 évalue $\mathbf{v}_1 = (1-\beta_2)\mathbf{g}_1^2$, produisant un saut surdimensionné $|\Delta x_{1,i}| = \frac{\eta}{\sqrt{1-\beta_2}}$ ($3.16\,\eta$ pour $\beta_2=0.9$ ; **$31.6\,\eta$** pour $\beta_2=0.999$).

<!--en:cca5b714-->
- **2. Pas tardifs non évanescents :** près d'un minimum où $|g_t|$ est localement stationnaire, $\sqrt{v_t} \approx |g_t|$ et la mise à jour devient $-\eta\,\operatorname{sign}(g_t)$ de longueur fixe $\eta$, sautant dans un intervalle $\pm\eta/2$ tant que $\eta_t \to 0$ n'est pas imposé (§{sec_scheduler}).

<!--en:24d3e5ec-->
::: {.slide title="Adam : moments d'ordre un et deux avec correction du biais"}

<!--en:f96f640d-->
[Estimation adaptative des moments]{.kicker}

<!--en:c1f6dae8-->
- **Double moyenne mobile ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$) :**
  $$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$$

<!--en:4943e33f-->
- **Mise à jour corrigée du biais :**
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$$

<!--en:229f5793-->
- La division par $1 - \beta^t$ normalise les poids géométriques à chaque pas $t \ge 1$ (valeurs par défaut : $\beta_1 = 0.9, \beta_2 \in \{0.95, 0.999\}, \epsilon = 10^{-8}$).

<!--en:d42b4cf0-->
::: {.slide title="Invariance d'échelle : η est une longueur de pas directe par coordonnée"}

<!--en:ec0cc5fe-->
[Géométrie d'Adam]{.kicker}

<!--en:5d1ad436-->
- **Amplitude exacte au pas 1 :** en $t = 1$, $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ et $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, d'où pour $\sqrt{\hat{v}_{1,i}} \gg \epsilon$ :
  $$\Delta x_{1,i} = -\eta\,\frac{g_{1,i}}{|g_{1,i}|} = -\eta\,\operatorname{sign}(g_{1,i})$$
  Chaque coordonnée se déplace de **$\pm\eta$** au pas 1 (diagonale à $45^\circ$ dans la vallée).

<!--en:e58d319f-->
- **Invariance au changement d'échelle diagonal :** multiplier la perte ou remettre la coordonnée $i$ à l'échelle par $c > 0$ transforme $g_{t,i} \to c\,g_{t,i}$, $\hat{m}_{t,i} \to c\,\hat{m}_{t,i}$ et $\sqrt{\hat{v}_{t,i}} \to c\sqrt{\hat{v}_{t,i}}$, annulant $c$ dans le quotient.

<!--en:1dadfca4-->
- **Bornes sur la longueur de pas :** des gradients persistants avancent de $\approx \eta$ ; un bruit centré avance de $\approx \eta\sqrt{\frac{1-\beta_1}{1+\beta_1}} \approx 0.23\,\eta$.

<!--en:f8055ce6-->
::: {.slide title="Implémenter Adam de zéro"}

<!--en:a4fbb6b9-->
[Implémentation en code]{.kicker}

<!--en:ff77a51e-->
Chaque tenseur de paramètres entraînables conserve un compteur de pas $t$ et deux accumulateurs $(\mathbf{m}, \mathbf{v})$ de même forme :

<!--en:645d6589-->
::: {.slide title="Disparité de gradient de 40× contre disparité de pas d'Adam de 2×"}

<!--en:b4ea92bb-->
[Échelles de gradient dans TinyLM]{.kicker}

<!--en:d0ff0f1d-->
- La mesure de l'amplitude RMS du gradient sur $10$ mini-lots pour les $8$ groupes fonctionnels de paramètres de `TinyLM` révèle pourquoi la SGD à taux d'apprentissage scalaire peine :
  - **Au pas 0 :** le RMS des gradients bruts couvre un **facteur $40\times$** (de $2 \times 10^{-4}$ sur `token_emb` à $7 \times 10^{-3}$ sur `biases`).
  - **Au pas 500 :** le RMS des gradients couvre encore un **facteur $15\times$**.

<!--en:7d8bb88a-->
- **Égalisation par Adam :** la division par $\sqrt{\hat{\mathbf{v}}_t}$ resserre la mise à jour RMS effective des paramètres $\|\Delta\mathbf{x}\|_{\text{RMS}}/\eta$ sur l'ensemble des $8$ groupes dans une étroite **bande d'un facteur $2\times$ ($0.12\text{--}0.28\,\eta$)**.

<!--en:500c43fe-->
::: {.slide title="Balayage du taux d'apprentissage : Adam face à la SGD avec momentum" layout="tall-output"}

<!--en:529d752a-->
[Comparaison sur grille à 3 graines]{.kicker}

<!--en:2cf95604-->
- Balayage de la SGD avec momentum ($\beta = 0.9$) sur $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ et d'Adam sur $\eta \in \{3{\times}10^{-4}, 10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}\}$ pour $3$ graines ($2{,}000$ pas sur `TinyLM`) :
  - **Décalage d'échelle nominale de 100× :** le meilleur taux de la SGD est $\eta = 0.3$, alors que celui d'Adam est $\eta = 3 \times 10^{-3}$ ($\approx 0.1 \times \frac{0.3}{\text{scale}}$).
  - **Dégradation maîtrisée à fort taux d'apprentissage :** la SGD diverge le plus souvent vers `inf` dès $\eta = 0.5$ (moins de $2\times$ au-dessus de son optimum), tandis qu'Adam reste fini même à $\eta = 3 \times 10^{-2}$ ($10\times$ au-dessus de son optimum) grâce à sa longueur de pas bornée par $\eta$.

<!--en:4c7a976b-->
::: {.slide title="Adam atteint la perte cible en deux fois moins de pas que la SGD"}

<!--en:511a36d4-->
[Vitesse, plage et stabilité]{.kicker}

<!--en:9a0443fd-->
- La comparaison des $3$ exécutions au meilleur taux d'apprentissage de chaque optimiseur met en évidence trois avantages décisifs d'Adam sur `TinyLM` :
  1. **Vitesse de convergence :** atteint $1.8$ nat en **$650\text{--}775$ pas**, contre $1{,}125\text{--}1{,}550+$ pas pour la SGD avec momentum.
  2. **Fenêtre de taux utilisable (à $+0.15$ nat près) :** **plage d'un facteur $10\times$** ($10^{-3}$ à $10^{-2}$), contre un ou deux points de grille ($0.1$ à $0.3$) pour la SGD.
  3. **Résilience aux pics :** la pire hausse de perte sur un seul pas reste d'environ $0.2$ nat sous Adam dans chaque exécution, contre jusqu'à $1\text{--}1.7$ nat sous la SGD.

<!--en:9003682e-->
::: {.slide title="Descente par le signe, rôle de ε et pathologies à petit β₂"}

<!--en:6b3e6a18-->
[Mécanismes et cas limites]{.kicker}

<!--en:2bef4448-->
- **Adam comme descente par le signe lissée :** poser $\beta_1 = \beta_2 = 0, \epsilon = 0$ donne $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\operatorname{sign}(\mathbf{g}_t)$ ; l'ajout du momentum reproduit l'avance d'Adam sur la SGD pour les transformeurs (Kunstner et al., 2023).

<!--en:2a04100f-->
- **$\epsilon$ comme plafond de taux d'apprentissage :** $\frac{\eta}{\sqrt{\hat{v}_{t,i}} + \epsilon} \le \frac{\eta}{\epsilon}$ ; pour $\epsilon \gg \sqrt{\hat{v}_{t,i}}$, Adam se ramène à la SGD avec momentum au taux $(1-\beta_1)\eta/\epsilon$.

<!--en:99be6189-->
- **Pourquoi $\beta_2$ ne doit pas être trop petit (Reddi et al., 2018) :** un $\beta_2$ à mémoire courte laisse de rares grands gradients gonfler $\sqrt{v_t}$ tandis que de petits gradients opposés effectuent des pas plus longs ; maintenir $\beta_2 \in [0.95, 0.999]$ l'évite.

<!--en:7907a72e-->
::: {.slide title="Pourquoi la régularisation ℓ₂ standard échoue sous Adam"}

<!--en:03107fc6-->
[Décroissance couplée ou découplée]{.kicker}

<!--en:c893ee44-->
- **Pénalité $\ell_2$ couplée au sein d'Adam ($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{x}_t$) :** divise la pénalité de décroissance par le préconditionneur de chaque coordonnée :
  $$\Delta x_{t,i}^{\text{decay}} = -\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}$$

<!--en:fa580a0d-->
- **Pathologie :** les poids associés à de petits gradients de perte subissent une décroissance jusqu'à $10^3\times$ plus sévère que les poids actifs, ou bien normalisent la pénalité par elle-même jusqu'à écraser $x_{t,i} \to 0$ à la vitesse $\eta$ par pas.

<!--en:6271520a-->
::: {.slide title="AdamW : découpler la décroissance des poids du préconditionneur"}

<!--en:f660ab7a-->
[Loshchilov et Hutter (2019)]{.kicker}

<!--en:9cc0fb60-->
**AdamW** calcule $\hat{\mathbf{m}}_t$ et $\hat{\mathbf{v}}_t$ uniquement à partir du gradient de la perte sur les données $\mathbf{g}_t$ et applique directement aux poids un rétrécissement multiplicatif uniforme $(1 - \eta\lambda)$ :

<!--en:cc222010-->
::: {.slide title="La pénalité ℓ₂ couplée effondre les matrices de poids ; AdamW entraîne le modèle"}

<!--en:009ce442-->
[Comparaison sur 1000 pas pour λ = 0,1]{.kicker}

<!--en:7dc766a7-->
- Entraînement de `TinyLM` sur $1{,}000$ pas à $\eta = 3 \times 10^{-3}$ et $\lambda = 0.1$ à partir de poids initiaux identiques (RMS matriciel initial $= 0.0447$) :
  - **Sans décroissance ($\lambda = 0$) :** perte finale **$\approx 1.74$ nat** ; le RMS matriciel croît jusqu'à $0.108\text{--}0.110$.
  - **`AdamW` découplé ($\lambda = 0.1$) :** perte finale **$1.72\text{--}1.74$ nat** ; le RMS matriciel reste borné à $0.097\text{--}0.100$.
  - **`Adam + ℓ2` couplé ($\lambda = 0.1$) :** réduit le RMS matriciel d'un facteur $16\times$ jusqu'à **$0.0027\text{--}0.0028$**, effaçant les représentations internes si bien que le modèle stagne à **$3.15\text{--}3.16$ nats** (entropie unigramme des fréquences d'octets de $3.18$).

<!--en:0c147f33-->
::: {.slide title="Dérouler AdamW : l'échelle de temps de décroissance τ = 1/(ηλ)"}

<!--en:fee52234-->
[Les poids comme EMA des mises à jour]{.kicker}

<!--en:868cda0b-->
- **EMA déroulée des mises à jour normalisées $\mathbf{u}_s = \frac{\hat{\mathbf{m}}_s}{\sqrt{\hat{\mathbf{v}}_s}+\epsilon}$ (Wang et Aitchison, 2025) :**
  $$\mathbf{x}_t = (1 - \eta\lambda)^t\,\mathbf{x}_0 - \eta\sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\,\mathbf{u}_s$$

<!--en:6e56b88b-->
- **Échelle de temps de décroissance des poids :** $\tau = \frac{1}{\eta\lambda}$ pas ($3{,}333$ pas pour $\eta = 3 \times 10^{-3}, \lambda = 0.1$).

<!--en:57162f92-->
- **Découplage des hyperparamètres :** lors d'un balayage sur $\eta$, maintenir fixe le rétrécissement par pas $s = \eta\lambda = 1/\tau$ ($\lambda = s/\eta$).

<!--en:97489e78-->
::: {.slide title="Norme d'équilibre des poids et équilibre rotationnel"}

<!--en:0c89e46d-->
[Dynamique stationnaire des poids]{.kicker}

<!--en:05498d7d-->
- **Équilibre stochastique de la norme ($t \gtrsim 2\tau$) :** l'équilibre entre la décroissance $(1-\eta\lambda)x_t$ et des pas de RMS unitaire $-\eta n_t$ donne :
  $$\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}}$$

<!--en:6f0e8879-->
- **Pourquoi $\lambda = 0$ ralentit l'apprentissage angulaire :** sans décroissance, $\text{RMS}(\mathbf{x}_t) \propto \eta\sqrt{t}$ croît par marche aléatoire, réduisant en $1/\sqrt{t}$ le pas angulaire relatif à travers les sous-couches LayerNorm invariantes d'échelle.

<!--en:1bac190d-->
- **Équilibre rotationnel (Kosson et al., 2024) :** sous AdamW, $\frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ demeure constant à travers les couches.

<!--en:b124f4ce-->
::: {.slide title="Paramètres exemptés de décroissance des poids et mémoire d'état"}

<!--en:e0039170-->
[Groupes de paramètres et empreinte de 16 octets]{.kicker}

<!--en:a1eb5ac6-->
- **Appliquer la décroissance uniquement aux matrices de projection internes 2D ($90\%$ de `TinyLM`) :** la première exemption est classique, la seconde suit OLMo 2.
  - **Exempter les biais 1D et les gains/décalages de LayerNorm ($\lambda = 0$) :** les gains de LayerNorm pilotent directement la variance des caractéristiques autour de $1.0$ ; les faire décroître déforme les activations.
  - **Exempter les plongements de jetons et de positions ($\lambda = 0$) :** les lignes des jetons rares ne reçoivent de gradients que lorsqu'elles sont échantillonnées, si bien qu'une décroissance à chaque pas écrase les plongements rares et gonfle les gradients de LayerNorm en aval (OLMo 2, 2025).

<!--en:9a600dad-->
- **16 octets par paramètre en `float32` :** poids ($4\text{ B}$) $+$ gradient ($4\text{ B}$) $+$ état d'AdamW $\mathbf{m}, \mathbf{v}$ ($8\text{ B}$) $= 16\text{ B}$ (soit $8\text{ GB}$ pour le seul état de l'optimiseur sur un modèle de taille $1\text{B}$).

<!--en:c011b1f1-->
::: {.slide title="Vérification des acquis : correction du biais, échelles de temps et mémoire vidéo"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:4ef5ca81-->
Trois calculs concrets pour vérifier la maîtrise de ces mécanismes :

<!--en:bf140907-->
1. **Absence de correction du biais :** si l'on exécute Adam avec $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$ *sans* correction du biais, quelle est l'amplitude de la mise à jour $|\Delta x_{1,i}|$ au pas $t = 1$ par rapport à Adam corrigé ?

<!--en:090372a6-->
2. **Invariance de l'échelle de temps et du pas relatif :** un entraînement utilise AdamW à $\eta = 3 \times 10^{-3}$ et $\lambda = 0.5$. Si l'on divise le taux d'apprentissage par deux à $\eta = 1.5 \times 10^{-3}$ et que l'on double la décroissance des poids à $\lambda = 1.0$, comment évoluent l'échelle de temps de décroissance $\tau$, le RMS d'équilibre des poids et le pas angulaire relatif $\eta / \text{RMS}$ ?

<!--en:14df45e0-->
3. **Bilan de mémoire vidéo :** on entraîne un transformeur à $7$ milliards de paramètres avec AdamW en conservant les poids maîtres, les gradients et $(\mathbf{m}, \mathbf{v})$ en `float32`. Combien de gigaoctets ces tampons statiques occupent-ils avant les activations ?

<!--en:557b98b6-->
**Réponses :**

<!--en:977d5435-->
1. Sans correction du biais, $|\Delta x_{1,i}| = \eta\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = \eta\frac{0.1}{\sqrt{0.001}} \approx$ **$3.16\,\eta = 3.16 \times 10^{-3}$** ($3.16\times$ plus grand que la longueur de pas exacte $\eta = 10^{-3}$ d'Adam corrigé).

<!--en:692bef24-->
2. Comme $\eta\lambda = 1.5 \times 10^{-3}$ est invariant, l'**échelle de temps $\tau = \frac{1}{\eta\lambda} \approx 667$ pas** comme le **pas angulaire relatif $\sqrt{2\eta\lambda} \approx 0.055$** restent **inchangés**, tandis que la norme d'équilibre $\sqrt{\eta/(2\lambda)}$ est **divisée par deux** (ce qu'ignorent les sous-couches LayerNorm invariantes d'échelle).

<!--en:a16c6e5f-->
3. À raison de $16\text{ bytes/parameter}$, la mémoire statique s'élève à $7 \times 10^9 \times 16\text{ B} =$ **$112\text{ GB}$**, dont **$56\text{ GB}$ ($50\%$)** pour le seul état $(\mathbf{m}, \mathbf{v})$ d'AdamW.

<!--en:08a2fded-->
::: {.slide title="Résumé : méthodes adaptatives par coordonnée et AdamW"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:4d246ed8-->
| Optimiseur / concept | Mise à jour mathématique / invariant | Mémoire et échelle de temps | Rôle en apprentissage profond |

<!--en:4cda9446-->
| **AdaGrad** | $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,\; \Delta\mathbf{x}_t = -\frac{\eta}{\sqrt{\mathbf{s}_t+\epsilon}}\odot\mathbf{g}_t$ | $1$ accumulateur ($4\text{ B}$/param.) ; pas en $O(t^{-1/2})$ | Caractéristiques creuses convexes ; stagne sur réseaux profonds non convexes |

<!--en:94c79ca8-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | $1$ accumulateur ; fenêtre $\tau_2 = \frac{1}{1-\beta_2}$ | Pas adaptatifs non évanescents ; sans momentum ni correction du biais |

<!--en:4d3c4bd8-->
| **Adam** | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t},\; \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t},\; \Delta\mathbf{x}_t = -\eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | $2$ accumulateurs ($8\text{ B}$/param.) ; $\tau_1 = 10, \tau_2 = 1{,}000$ | Invariant au changement d'échelle diagonal ; égalise un écart de gradient de $40\times$ |

<!--en:38b6f7c4-->
| **AdamW** | $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | Échelle de temps $\tau = \frac{1}{\eta\lambda}$ | Évite la division par $\sqrt{\hat{v}_t}$ ; décroissance sur matrices 2D uniquement |

<!--en:b1d54e68-->
| **Norme d'équilibre** | $\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}},\quad \frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ | S'établit après $\sim 2\tau = \frac{2}{\eta\lambda}$ pas | Évite la croissance des poids en $\sqrt{t}$ et la chute du taux effectif en $1/\sqrt{t}$ |
