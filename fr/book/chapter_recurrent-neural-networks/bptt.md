<!--en:7c88427c-->
# Rétropropagation dans le temps

<!--en:b330af27-->
Nos expériences avec le modèle de langage à RNN dans la :numref:`sec_rnn-scratch` ont mis en évidence deux constats empiriques frappants : sans écrêtage du gradient, la plupart des entraînements devenaient instables ; avec écrêtage, l'entraînement convergeait de manière fiable, mais le réseau appris n'exploitait que les tout derniers jetons de sa fenêtre de contexte de 32 jetons. Ces deux phénomènes partagent exactement la même origine mathématique. Comme un réseau récurrent applique la même matrice de poids à chaque pas de temps, tout gradient qui se rétropropage le long d'une séquence est multiplié à chaque pas par une matrice jacobienne d'état. Sur un grand nombre de pas, ces facteurs se composent, à la manière d'intérêts composés, faisant croître ou décroître le gradient de façon géométrique.

<!--en:fd67a699-->
Même une récurrence scalaire $h_t = w_\textrm{h} h_{t-1} + x_t$ permet d'en comprendre la raison : en la déroulant, on obtient $h_t = \sum_{s \leq t} w_\textrm{h}^{t-s} x_s$, de sorte que $\partial h_t / \partial h_{t-k} = w_\textrm{h}^k$. Sur quarante pas, $w_\textrm{h} = 0.9$ contracte un gradient jusqu'à $0.9^{40} \approx 0.015$, tandis que $w_\textrm{h} = 1.1$ l'amplifie jusqu'à $1.1^{40} \approx 45$. L'explosion du gradient déstabilise immédiatement l'optimisation et nous contraint à écrêter les mises à jour ; la disparition du gradient est plus discrète mais plus insidieuse, atténuant les signaux d'erreur issus des jetons éloignés jusqu'à empêcher le modèle d'apprendre des dépendances à longue portée.

<!--en:0e1ad48c-->
Calculer les gradients dans un RNN n'exige aucun nouvel algorithme de différentiation : nous déroulons la récurrence dans le temps sous la forme d'un réseau profond à propagation avant à poids partagés et lui appliquons la rétropropagation standard (:numref:`sec_backprop`), procédure connue sous le nom de *rétropropagation dans le temps* (backpropagation through time, ou BPTT) :cite:`Werbos.1990`. Ci-dessous, nous établissons directement la récurrence arrière sous forme matricielle, mesurons la distance effectivement parcourue par les gradients au sein du RNN entraîné dans la :numref:`sec_rnn-scratch`, puis étudions la rétropropagation tronquée dans le temps.

<!--en:599549e0-->
## Disparition et explosion du gradient

<!--en:aad65e67-->
Considérons un RNN déroulé sur $T$ pas de temps avec des paramètres récurrents partagés et une perte moyenne sur la séquence $L = \frac{1}{T}\sum_{t=1}^T l(\mathbf{y}_t,
\mathbf{o}_t)$. La rétropropagation gère le partage des poids en sommant les contributions locales de gradient provenant de chaque pas de temps où intervient une matrice de poids. Pour faire apparaître clairement la structure de la passe arrière, reprenons le RNN de la :numref:`sec_rnn` en omettant provisoirement les biais ainsi que la non-linéarité $\tanh$ (nous rétablirons $\tanh$ aussitôt après). Pour un mini-lot de $b$ séquences aux entrées par pas $\mathbf{X}_t \in \mathbb{R}^{b\times d}$, le RNN linéaire calcule

<!--en:c8d44cc2-->
avec $\mathbf{W}_\textrm{xh}\in\mathbb{R}^{d\times h}$, $\mathbf{W}_\textrm{hh}\in\mathbb{R}^{h\times h}$ et $\mathbf{W}_\textrm{hq}\in\mathbb{R}^{h\times q}$. La :numref:`fig_rnn_bptt` représente trois pas de temps déroulés de ce réseau, avec la passe avant en gris et la passe arrière en rouge.

<!--en:cc9edc8c-->
![Passe avant (en gris) et passe arrière (en rouge) d'un RNN linéaire déroulé sur trois pas de temps. Le gradient qui atteint chaque état caché hormis le dernier est la somme de deux flèches rouges : l'une issue de sa propre sortie, via $\mathbf{W}_\textrm{hq}^\top$, et l'autre issue de l'état suivant, via $\mathbf{W}_\textrm{hh}^\top$.](../img/mdl-rnn-bptt.svg)

<!--en:483c38e1-->
Notons $\mathbf{G}_t = \partial L/\partial \mathbf{H}_t$ le gradient de la perte totale par rapport à $\mathbf{H}_t$. Comme $\mathbf{H}_t$ alimente à la fois sa sortie immédiate $\mathbf{O}_t$ et l'état caché suivant $\mathbf{H}_{t+1}$, et que rétropropager à travers une multiplication à droite revient à multiplier par la transposée de la matrice de poids (:numref:`sec_backprop`), $\mathbf{G}_t$ vérifie la récurrence arrière

<!--en:73cf4fb4-->
qui correspond aux deux flèches rouges entrantes en chaque état caché de la :numref:`fig_rnn_bptt`. En déroulant l':eqref:`eq_bptt_partial_L_ht_recur` à rebours depuis $\mathbf{G}_T$ jusqu'à $\mathbf{G}_t$, nous obtenons

<!--en:8dd8a3d1-->
Ainsi, la perte à un pas futur $j$ se répercute sur l'état situé $k = j - t$ pas plus tôt à travers la puissance $k^\textrm{th}$ de $\mathbf{W}_\textrm{hh}^\top$ (pour une transition non linéaire générale $\mathbf{H}_t = g(\mathbf{H}_{t-1}, \mathbf{X}_t, \mathbf{W}_\textrm{hh})$, cette puissance matricielle est remplacée par le produit des $j - t$ matrices jacobiennes d'état intermédiaires $\prod_{i=t+1}^j \partial \mathbf{H}_i / \partial \mathbf{H}_{i-1}$). Une fois $\mathbf{G}_1, \ldots, \mathbf{G}_T$ calculés en un seul balayage arrière, les gradients par rapport aux paramètres somment simplement un produit dyadique par pas :

<!--en:d041f7cf-->
Comme nous l'avons vu dans la :numref:`subsec_lin-alg-eigenvalues` et la :numref:`sec_numerical_stability`, élever une matrice à la puissance $k^\textrm{th}$ multiplie chaque vecteur propre par $\lambda^k$. En notant $\rho$ le *rayon spectral* (le plus grand $|\lambda|$) de $\mathbf{W}_\textrm{hh}$, la norme de $(\mathbf{W}_\textrm{hh}^\top)^k$ évolue asymptotiquement comme $\rho^k$ : lorsque $\rho < 1$, les contributions des pas éloignés disparaissent exponentiellement ; lorsque $\rho > 1$, elles explosent exponentiellement. Réintroduire l'activation $\tanh$ multiplie à chaque pas le gradient arrière élément par élément par sa dérivée locale $1 - \mathbf{H}_t^2 \in (0, 1]$ avant la multiplication par $\mathbf{W}_\textrm{hh}^\top$. Comme $1 - h^2 \leq 1$, $\tanh$ n'amplifie jamais un gradient et tire fortement vers la disparition du gradient dès que des unités cachées saturent au voisinage de $\pm 1$, tout en laissant subsister un risque d'explosion si $\mathbf{W}_\textrm{hh}$ est grande et que les activations demeurent proches de zéro.

<!--en:7c396b80-->
Mesurons ce qui se produit réellement à l'intérieur de notre modèle de langage entraîné dans la :numref:`sec_rnn-scratch`. Nous chargeons d'abord le jeu de données `TimeMachine` avec des fenêtres de 32 jetons.

<!--en:5361699a-->
Nous instancions ensuite le modèle de langage récurrent construit de zéro `RNNLMScratch` avec une dimension du plongement $d = 512$, une taille cachée $h = 128$ et du dropout.

<!--en:d30b4af5-->
Nous entraînons `model` pendant 10 époques au taux d'apprentissage `lr=4` avec un écrêtage global du gradient fixé à `gradient_clip_val=1`.

<!--en:a1dd3f4d-->
Afin de sonder le flot de gradient sur un horizon plus long, nous échantillonnons 256 segments aléatoires de validation `seqs` de longueur $L = 64$ (le double de la fenêtre d'entraînement) accompagnés de leurs jetons suivants `targets`.

<!--en:5ad30106-->
Nous exécutons maintenant la passe avant de `model.rnn` sur `seqs` afin de recueillir les 64 états cachés par pas dans `H`, les `logits` du dernier pas ainsi que les matrices de poids `W_hh` et `W_hq`.

<!--en:a90e6313-->
En partant du gradient de la perte au dernier pas $\partial L_L / \partial
\mathbf{O}_L = \textrm{softmax}(\mathbf{O}_L) - \mathbf{Y}_L$, nous remontons le temps via $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 -
\mathbf{H}_t^2))\mathbf{W}_\textrm{hh}^\top$ et traçons la moyenne géométrique de la norme relative du gradient $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ en fonction du décalage $k$.

<!--en:ba77ea2b-->
Bien que la matrice entraînée $\mathbf{W}_\textrm{hh}$ présente un rayon spectral proche de $1.8$, ce qui provoquerait une explosion dans une récurrence purement linéaire, le gradient réel disparaît rapidement : il passe sous 1 % de sa norme initiale en environ huit pas et se contracte jusqu'à quelques milliardièmes sur 32 jetons. Chaque pas arrière conserve un peu plus de la moitié de la norme du gradient (la valeur affichée au décalage 8 donne $0.008^{1/8} \approx 0.55$), proche de l'estimation grossière $1.8 \times 0.27 \approx 0.5$ obtenue en multipliant le rayon spectral par la dérivée moyenne de $\tanh$. Cette décroissance est cohérente avec notre constat de la :numref:`sec_rnn-scratch` selon lequel la perte de validation par position plafonne après deux ou trois jetons de contexte, mais elle ne prouve pas que la disparition du gradient en soit la cause. Aux décalages 2 et 4, le gradient conserve encore environ un tiers et un dixième de son amplitude, une atténuation à travers laquelle la SGD apprend couramment, et les comptages de Kneser-Ney de la :numref:`sec_rnn-scratch` saturent à la même longueur de contexte sans recourir au moindre gradient. Ce que cette décroissance exclut en revanche, c'est tout apprentissage à partir de jetons beaucoup plus anciens, quelle que soit la richesse des données.

<!--en:60d339e6-->
### Remèdes à l'explosion et à la disparition du gradient

<!--en:0742aa08-->
L'explosion et la disparition du gradient appellent des remèdes fondamentalement différents. Comme un gradient explosif menace de corrompre les paramètres en une seule mise à jour démesurée, l'écrêtage global du gradient (:numref:`sec_rnn`) offre un garde-fou simple ; toutefois, multiplier la somme complète des gradients de l':eqref:`eq_bptt_partial_L_ht` par un scalaire ne modifie jamais le poids *relatif* des décalages lointains par rapport aux décalages récents. Surmonter la disparition du gradient impose donc de modifier la récurrence elle-même afin que les matrices jacobiennes d'état restent proches de l'identité le long des directions de mémoire : soit au moyen de cellules récurrentes *à portes* (telles que les LSTM et les GRU) qui créent un chemin de mémoire additif contrôlé par des portes apprises, soit au moyen de *récurrences linéaires structurées* et de modèles à espace d'états qui suppriment la non-linéarité sur l'état et contraignent les valeurs propres au voisinage du cercle unité. Ces deux familles sont développées au :numref:`chap_modern_rnn`.

<!--en:412f1bb0-->
## Rétropropagation tronquée dans le temps

<!--en:7d0508f3-->
Évaluer l':eqref:`eq_bptt_partial_L_ht_recur` sur un corpus entier de $T$ jetons impose de conserver en mémoire l'ensemble des $T$ états cachés de la passe avant et de parcourir les $T$ pas pour une unique mise à jour des paramètres. La *rétropropagation tronquée dans le temps* plafonne à la fois la mémoire et le coût de calcul par mise à jour en découpant les longs flux en segments de longueur fixe $T_0$ et en interrompant la rétropropagation à chaque frontière de segment (:numref:`fig_truncated_bptt`).

<!--en:172987d3-->
![Rétropropagation complète et rétropropagation tronquée dans le temps sur une séquence de jetons. Toutes deux exécutent la même passe avant (en gris). La rétropropagation complète renvoie le gradient (en rouge) tout au long de la séquence entière. La troncature découpe la séquence en segments de quatre jetons et détache l'état à chaque frontière : sa valeur traverse vers le segment suivant, mais aucun gradient ne reflue en sens inverse.](../img/mdl-rnn-truncated-bptt.svg)

<!--en:e641541f-->
Que chaque fenêtre réinitialise $\mathbf{H}_0 = \mathbf{0}$ (comme dans la :numref:`sec_rnn-scratch`) ou qu'elle propage l'état final du segment précédent tout en le *détachant* du graphe de calcul (comme dans la :numref:`fig_truncated_bptt`), aucun gradient ne franchit jamais une frontière de segment, ce qui impose un horizon d'apprentissage strict d'au plus $T_0$ pas :cite:`Jaeger.2002`. Dans un RNN standard, toutefois, la disparition du gradient étouffe déjà le signal arrière après environ huit pas, bien à l'intérieur de notre fenêtre de 32 jetons, de sorte qu'allonger la fenêtre ne suffit pas à étendre la mémoire effective du modèle.

<!--en:30ac03ff-->
## Résumé

<!--en:2a0b99a0-->
La rétropropagation dans le temps applique la rétropropagation ordinaire à un RNN déroulé, en propageant à rebours les sensibilités de la perte selon l':eqref:`eq_bptt_partial_L_ht_recur` et en sommant les gradients des paramètres sur les pas de temps (:eqref:`eq_bptt_param_grads`). Comme un gradient remontant de $k$ pas multiplie $k$ matrices jacobiennes d'état, ce qui se réduit dans un RNN linéaire à $(\mathbf{W}_\textrm{hh}^\top)^k \sim \rho^k$, les gradients explosent lorsque $\rho > 1$ et disparaissent lorsque $\rho < 1$. L'ajout de $\tanh$ multiplie chaque pas par $1 - \mathbf{H}_t^2 \in (0, 1]$, faisant chuter les gradients de notre RNN entraîné sous 1 % en environ huit pas malgré $\rho \approx 1.8$. L'écrêtage du gradient contient les pics explosifs, la BPTT tronquée borne la mémoire et le calcul par mise à jour, et des innovations architecturales (:numref:`chap_modern_rnn`) sont nécessaires pour préserver les gradients sur de longs horizons.

<!--en:2294243a-->
## Exercices

<!--en:2e4e3622-->
1. **Passe arrière à la main.** Un pas de `RNNScratch` (:numref:`sec_rnn-scratch`) calcule
   $$\mathbf{H}_t = \tanh(\mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}} + \mathbf{b}_\textrm{h}).$$
   Soit $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ le gradient arrivant des pas ultérieurs et de la sortie au pas $t$.
    1. Établissez les contributions de ce pas à $\partial L / \partial \mathbf{W}_{\textrm{xh}}$, $\partial L / \partial \mathbf{W}_{\textrm{hh}}$, $\partial L / \partial \mathbf{b}_\textrm{h}$ et $\partial L / \partial \mathbf{H}_{t-1}$ en fonction de $\mathbf{G}_t$, $\mathbf{X}_t$, $\mathbf{H}_t$, $\mathbf{H}_{t-1}$ et $\mathbf{W}_{\textrm{hh}}$.
    1. En ajoutant la contribution de la sortie au pas $t-1$ à la contribution à $\partial L / \partial \mathbf{H}_{t-1}$, on obtient une relation de récurrence pour $\mathbf{G}_{t-1}$. Montrez qu'elle se réduit à l':eqref:`eq_bptt_partial_L_ht_recur` lorsque la fonction $\tanh$ et le biais sont omis, et nommez le facteur que $\tanh$ introduit à chaque pas. Expliquez également comment les gradients des paramètres s'accumulent sur les $T$ pas d'une fenêtre, puis comparez avec l':eqref:`eq_bptt_param_grads`.

    *Adapté du cours CMU 11-785, [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf).*
   :exlabel:`ex_bptt-backward-pass-hand`

<!--en:d6b83c5d-->
1. **Méthode de la puissance itérée et alignement.** Soit $\mathbf{M} \in \mathbb{R}^{h \times h}$ une matrice symétrique de valeurs propres $\lambda_i$ et de vecteurs propres $\mathbf{v}_i$ pour $i = 1, \ldots, h$, ordonnés de sorte que $|\lambda_i| \geq |\lambda_{i+1}|$.
    1. Montrez que $\mathbf{M}^k$ a pour valeurs propres $\lambda_i^k$ associées aux mêmes vecteurs propres.
    1. Montrez que pour un vecteur aléatoire $\mathbf{x} \in \mathbb{R}^h$ dont les éléments sont tirés indépendamment selon la loi normale centrée réduite, $\mathbf{M}^k \mathbf{x}$ s'aligne sur $\mathbf{v}_1$ lorsque $k$ croît. Précisez la condition requise sur les valeurs propres ainsi que le sens dans lequel cet alignement a lieu.
    1. Qu'est-ce que cela implique pour le gradient de l':eqref:`eq_bptt_partial_L_ht` d'un RNN, au-delà de l'évolution de sa norme ?

<!--en:1eb79e18-->
1. [code] **Passe arrière en code.** ● Entraînez `d2l.RNNLMScratch` sur `d2l.TimeMachine` comme dans la :numref:`sec_rnn-scratch`. À l'aide des gradients sur un pas et de la récurrence de l'exercice :exref:`ex_bptt-backward-pass-hand`, implémentez la passe arrière de sa cellule `RNNScratch` sur une fenêtre complète uniquement à l'aide d'opérations tensorielles, en partant du gradient de la perte par rapport aux logits (:numref:`subsec_softmax_and_derivatives`). Exécutez-la sur un mini-lot d'entraînement et comparez vos gradients pour `W_xh`, `W_hh` et `b_h` avec ceux calculés par différentiation automatique.

    *Adapté du cours CMU 11-785, [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf).*

<!--en:657be6de-->
1. [code] **Matrices jacobiennes non linéaires.** ● Tirez une matrice aléatoire symétrique $100 \times 100$, mettez-la à l'échelle pour lui donner un rayon spectral $\rho \in \{0.9, 1.0, 1.1\}$ et tracez la norme de sa puissance $k^\textrm{th}$, $\|\mathbf{J}^k\|$, en fonction de $k$ sur un axe logarithmique : vous obtenez trois droites, comme le prédisent les valeurs propres. Quittez ensuite le cas linéaire symétrique.
    1. Remplacez la matrice symétrique par une matrice générale non symétrique $\mathbf{W}_\textrm{hh}$ mise à l'échelle à chacun de ces rayons, et tracez $\|\mathbf{J}^k\|$ en fonction de $k$. Indiquez la plus grande valeur atteinte par $\|\mathbf{J}^k\|$ pour $\rho = 0.9$ ainsi que le décalage auquel elle apparaît. Expliquez pourquoi le rapport $\|\mathbf{J}^k\| / \rho^k$ peut dépasser un et pourquoi il demeure borné lorsque $k$ croît (une matrice aléatoire est diagonalisable avec probabilité un).
    1. Revenez à la matrice symétrique $\mathbf{W}_\textrm{hh}$ et exécutez le RNN à activation $\tanh$
       $$\mathbf{H}_t = \tanh(\mathbf{H}_{t-1}\mathbf{W}_\textrm{hh} + \mathbf{X}_t), \qquad \mathbf{H}_0 = \mathbf{0},$$
       sur une unique séquence ($\mathbf{H}_t \in \mathbb{R}^{1 \times h}$) avec des entrées $\mathbf{X}_t$ dont les éléments sont tirés indépendamment selon $\mathcal{N}(0, s^2)$. Tracez la norme du produit des matrices jacobiennes $\partial \mathbf{H}_j / \partial \mathbf{H}_{j-1}$ le long de la trajectoire pour $s = 0.1$ et $s = 1$. Comment la non-linéarité et l'échelle des entrées modifient-elles la croissance de la norme, et pourquoi ?
    1. Expliquez pourquoi une plus grande valeur singulière de $\mathbf{W}_\textrm{hh}$ strictement inférieure à un est suffisante pour que le produit se contracte, tandis qu'une plus grande valeur singulière strictement supérieure à un est nécessaire mais non suffisante pour qu'il croisse :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`. Reliez cet argument à vos courbes avec $\tanh$ pour $\rho = 0.9$ et $\rho = 1.1$.

<!--en:28c06f49-->
1. [code] **Longueur de fenêtre et horizon mémoire.** ● Dans le modèle de la :numref:`subsec_bptt_analysis`, le gradient de la dernière perte passe sous 1 % de sa norme en environ huit pas, bien à l'intérieur de la fenêtre d'entraînement de 32 jetons.
    1. Avant toute exécution : si le modèle est réentraîné avec `num_steps=128`, vous attendez-vous à ce que cet horizon se déplace ? Argumentez à partir du produit des matrices jacobiennes d'état dans l':eqref:`eq_bptt_partial_L_ht`.
    1. Réentraînez le modèle en fixant `num_steps` à 128, mesurez le gradient en fonction du décalage sur des segments de 256 jetons de validation, puis comparez le résultat à votre prédiction.
    1. Répétez la mesure de la perte par position de la :numref:`sec_rnn-scratch` sur le modèle réentraîné. La perte continue-t-elle désormais de s'améliorer au-delà du troisième jeton de contexte ?

<!--en:a44b5276-->
[Discussions](https://d2l.discourse.group/t/334)

<!--en:e035fd62-->
Rétropropagation dans le temps<br>**graphes de calcul déroulés · produits de jacobiennes · puissances matricielles et rayon spectral · disparition et explosion du gradient · BPTT tronquée**

<!--en:15559302-->
::: {.slide title="Deux énigmes empiriques issues d'une même racine mathématique"}

<!--en:cb967ea7-->
[Motivation et intuition scalaire]{.kicker}

<!--en:4523d2e4-->
- **Multiplication composée dans le temps :** dans une récurrence linéaire 1D $h_t = w_{\textrm{h}} h_{t-1} + x_t$, la sensibilité sur un décalage $k$ évolue géométriquement en $w_{\textrm{h}}^k$.

<!--en:9e2d85dd-->
- **Le fil du rasoir sur 40 pas :** pour $w_{\textrm{h}} = 0.9$, un gradient remontant 40 pas se contracte à $0.9^{40} \approx 0.015$ (**disparition**) ; pour $w_{\textrm{h}} = 1.1$, il s'amplifie à $1.1^{40} \approx 45.3$ (**explosion**).

<!--en:3e74c16d-->
- **Rétropropagation dans le temps (BPTT) :** dérouler la récurrence sur $T$ pas et appliquer la différentiation automatique en mode inverse explique ces deux phénomènes sous forme matricielle.

<!--en:4ea3f0f1-->
::: {.slide title="Dérouler une récurrence en un graphe à poids partagés"}

<!--en:51621992-->
[Structure du graphe de calcul]{.kicker}

<!--en:8c779f72-->
- **Liaison des poids dans la profondeur :** le déroulement sur $T$ pas produit un réseau de profondeur $T$ où $w_{\textrm{h}}$ est partagé à chaque pas $t \in \{1, \ldots, T\}$.

<!--en:2ef4b4e3-->
- **Dérivée totale sous partage des poids :** d'après la règle de la chaîne multivariée, $w_{\textrm{h}}$ accumule la **somme** de ses chemins locaux de gradient sur l'ensemble des $T$ pas.

<!--en:cf96696c-->
- **Sensibilité récursive :** modifier $w_{\textrm{h}}$ affecte $h_t = g(h_{t-1}, x_t, w_{\textrm{h}})$ à la fois directement au pas $t$ et indirectement par l'intermédiaire de $h_{t-1}$.

<!--en:a2ad175a-->
::: {.slide title="Règle de la chaîne dans le temps : récurrence directe de sensibilité"}

<!--en:fb14519d-->
[Développement en produits de jacobiennes]{.kicker}

<!--en:786394d0-->
- **Récurrence de sensibilité du premier ordre :** l'application de la règle de la chaîne donne $\frac{\partial h_t}{\partial w_{\textrm{h}}} = u_t + c_t \frac{\partial h_{t-1}}{\partial w_{\textrm{h}}}$ avec l'effet immédiat $u_t = \partial g_t / \partial w_{\textrm{h}}$ et la jacobienne d'un pas $c_t = \partial g_t / \partial h_{t-1}$.

<!--en:a795fbbb-->
- **Pourquoi la BPTT en mode inverse l'emporte :** évaluer $\prod_{j=i+1}^t c_j$ séparément pour chaque couple $(i, t)$ coûterait $O(T^2)$ produits jacobiens ; la différentiation automatique en mode inverse factorise la somme à rebours en un unique balayage en $O(T)$.

<!--en:feea68f2-->
::: {.slide title="Flots avant et arrière dans un RNN linéaire déroulé"}

<!--en:59e69589-->
[Cadre matriciel de la BPTT]{.kicker}

<!--en:1732734a-->
Pour visualiser la structure matricielle exacte du balayage arrière, soit un RNN linéaire par mini-lots ($\phi = \textrm{id}$, biais nuls) d'entrées $\mathbf{X}_t \in \mathbb{R}^{b \times d}$, d'états $\mathbf{H}_t \in \mathbb{R}^{b \times h}$ et de sorties $\mathbf{O}_t \in \mathbb{R}^{b \times q}$ :

<!--en:cad8d85e-->
- **Équations de la passe avant (flèches grises) :**
  $$\mathbf{H}_t = \mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$$
  $$\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}}$$

<!--en:c94ed2a5-->
- **Deux successeurs par état caché :** dans le graphe déroulé, chaque état $\mathbf{H}_t$ (pour $t < T$) alimente deux nœuds aval : sa sortie immédiate $\mathbf{O}_t$ (via $\mathbf{W}_{\textrm{hq}}$) et l'état suivant $\mathbf{H}_{t+1}$ (via $\mathbf{W}_{\textrm{hh}}$).

<!--en:27d22530-->
- **Flot arrière (flèches rouges) :** par différentiation en mode inverse, l'adjoint $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ est la somme des deux flèches rouges entrantes au nœud $\mathbf{H}_t$.

<!--en:1765444d-->
::: {.slide title="La récurrence arrière des gradients de l'état caché"}

<!--en:a925d76d-->
[Programmation dynamique en mode inverse]{.kicker}

<!--en:d60d608c-->
- **Deux chemins entrants en $\mathbf{H}_t$ :** comme $\mathbf{H}_t$ alimente à la fois $\mathbf{O}_t$ et $\mathbf{H}_{t+1}$, son adjoint $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t \in \mathbb{R}^{b \times h}$ additionne la sensibilité de sortie locale et l'adjoint futur rétropropagé (avec $\mathbf{G}_{T+1} = \mathbf{0}$).

<!--en:bb10d0ce-->
- **Balayage arrière unique en $O(T)$ :** chaque pas de $t = T$ jusqu'à $1$ n'exige qu'une seule GEMM $(b \times h) \times (h \times h)$ par $\mathbf{W}_{\textrm{hh}}^\top$.

<!--en:3cc52e3f-->
::: {.slide title="Déroulement de G_t : puissances matricielles selon le décalage"}

<!--en:1c69ce36-->
[Développement explicite en puissances matricielles]{.kicker}

<!--en:ba8f388f-->
- **L'opérateur de décalage $k$ :** un signal de perte au pas $j$ traverse la puissance matricielle $k^\textrm{th}$, $(\mathbf{W}_{\textrm{hh}}^\top)^k$ ($k = j - t$), pour atteindre $\mathbf{H}_t$.

<!--en:e8de1fc6-->
- **Accumulation de produits dyadiques :** une fois $\mathbf{G}_{1:T}$ calculés, les gradients des poids somment un produit dyadique par pas.

<!--en:1ca26e94-->
::: {.slide title="Le rayon spectral gouverne la croissance des puissances matricielles"}

<!--en:6de34a91-->
[Analyse par valeurs propres et valeurs singulières]{.kicker}

<!--en:4c93226c-->
- **Comportement asymptotique exponentiel ($\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho^k$) :** en notant $\rho = \max_i |\lambda_i(\mathbf{W}_{\textrm{hh}})|$ le **rayon spectral**, élever $\mathbf{W}_{\textrm{hh}}^\top$ à la puissance $k^\textrm{th}$ multiplie chaque vecteur propre par $\lambda_i^k$ :
  - **Disparition ($\rho < 1$) :** $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \to 0$ exponentiellement.
  - **Explosion ($\rho > 1$) :** le sous-espace propre dominant croît en $\rho^k \to \infty$.
  - **Frontière critique ($\rho = 1$) :** seul $|\lambda_i| = 1$ préserve la norme sur de longs horizons.

<!--en:d26f64dd-->
- **Croissance transitoire non normale :** si $\mathbf{W}_{\textrm{hh}}$ est asymétrique avec $\sigma_{\max}(\mathbf{W}_{\textrm{hh}}) > 1 > \rho$, les normes peuvent croître transitoirement aux faibles décalages avant que $\rho^k$ ne décroisse.

<!--en:446273d8-->
::: {.slide title="Comment la non-linéarité tanh modifie la BPTT linéaire"}

<!--en:ebd463cf-->
[Jacobiennes d'état non linéaires]{.kicker}

<!--en:249fccea-->
- **Contraction locale stricte :** comme $H_{t,i} \in (-1, 1)$, chaque élément de $\tanh'(z) = 1 - \mathbf{H}_t^2$ appartient à $(0, 1]$ et n'amplifie jamais un gradient.

<!--en:e6891d48-->
- **La saturation accélère la disparition :** dès qu'une unité cachée sature au voisinage de $\pm 1$, $1 - H_{t,i}^2 \approx 0$ étouffe le flot arrière du gradient.

<!--en:ec353276-->
- **Multiplicateur effectif par pas :** même lorsque $\rho(\mathbf{W}_{\textrm{hh}}) > 1$, le facteur net par pas $\overline{(1 - H^2)} \cdot \rho(\mathbf{W}_{\textrm{hh}})$ peut tomber nettement sous $1$.

<!--en:200ac4fa-->
::: {.slide title="Protocole de l'expérience sur l'horizon du gradient (L = 64)"}

<!--en:ff4f0b47-->
[Sonde empirique sur le RNN entraîné]{.kicker}

<!--en:250e4d3a-->
Pour mesurer la distance réellement parcourue par les gradients dans le modèle de langage entraîné de §{sec_rnn} ($d = 512, h = 128$, dropout de $0.5$, écrêté à $\theta = 1$), exécution d'une passe avant sur 256 segments de validation de longueur $L = 64$ jetons :

<!--en:627e7c1f-->
- **Isolation de la sensibilité au décalage $k$ :** prise en compte de la perte d'entropie croisée à la position finale $t = L$ et rétropropagation de $\mathbf{G}_t$ sur 64 pas via $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ sans ajouter les pertes des sorties intermédiaires.

<!--en:7ca5c6b8-->
::: {.slide title="Décroissance mesurée du gradient dans le RNN entraîné"}

<!--en:84c7aa8a-->
[Résultats de la sonde empirique]{.kicker}

<!--en:2f5122d5-->
Le tracé de la norme relative du gradient en moyenne géométrique $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ selon le décalage $k \in \{0, \ldots, 63\}$ explique l'horizon court observé dans §{sec_rnn} :

<!--en:ae347504-->
- **Grands poids, disparition rapide :** bien que $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$, la saturation de $\tanh$ abaisse la dérivée moyenne à $\overline{1 - H^2} \approx 0.27$.

<!--en:9551ad91-->
- **$\approx 0.55\times$ par pas :** les gradients diminuent de près de moitié à chaque pas ($1.80 \times 0.27 \approx 0.49$), passant **sous $1\%$ dès le décalage $k = 8$** et à $\sim 10^{-9}$ au décalage 32.

<!--en:8d6f10ae-->
- **Mémoire effective courte :** les décalages 2 à 4 conservent $10\text{--}35\%$ du signal (là où Kneser-Ney sature également) ; au-delà du décalage 8, presque aucun gradient n'atteint $\mathbf{W}_{\textrm{hh}}$.

<!--en:7e351ec2-->
::: {.slide title="Pourquoi l'écrêtage corrige l'explosion mais pas la disparition"}

<!--en:0b812df0-->
[Asymétrie des deux pathologies du gradient]{.kicker}

<!--en:e9eb2e91-->
- **Ce que corrige l'écrêtage (pics explosifs) :** lorsqu'une trajectoire non saturée entraîne $\|\mathbf{g}\| \gg \theta$, le rééchelonnement par $\theta/\|\mathbf{g}\|$ plafonne la taille du pas à $\eta\theta$ afin que les paramètres ne divergent pas.

<!--en:3b61fa10-->
- **Ce que l'écrêtage ne peut pas corriger (rapports évanescents) :** multiplier toute la somme des gradients $\mathbf{g}$ par un même scalaire rééchelonne identiquement les termes aux décalages $0$ et $20$, laissant inchangé le rapport $1 : 10^{-6}$ entre signaux proches et lointains.

<!--en:3bf611a7-->
::: {.slide title="Remèdes architecturaux : portes et récurrences linéaires"}

<!--en:2e595180-->
[Aperçu du chapitre Modèles à espace d'états]{.kicker}

<!--en:5bd64a85-->
Surmonter la disparition du gradient exige de repenser la transition d'état récurrente $g$ afin que la matrice jacobienne pas à pas $\mathbf{J}_t = \partial \mathbf{H}_t / \partial \mathbf{H}_{t-1}$ possède des valeurs propres proches de $1$ le long des directions de mémoire :

<!--en:d4306b64-->
| Famille architecturale | Mécanisme central de transition d'état | Pourquoi les jacobiennes d'état restent proches de l'identité ($\mathbf{J}_t \approx \mathbf{I}$) |

<!--en:4308db6a-->
| **RNN $\tanh$ standard (§{sec_rnn})** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{J}_t = \textrm{diag}(1 - \mathbf{H}_t^2)\mathbf{W}_{\textrm{hh}}^\top$ se contracte d'un facteur $\sim 0.5\times$ par pas dès que les unités saturent |

<!--en:2e2b0097-->
| **RNN à portes (LSTM, GRU – section Réseaux récurrents à portes)** | État de cellule additif $\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$ muni de portes sigmoïdes apprises $\mathbf{F}_t \in (0, 1)^h$ | Lorsque la porte d'oubli vérifie $\mathbf{F}_t \approx \mathbf{1}$, $\partial \mathbf{C}_t / \partial \mathbf{C}_{t-1} = \textrm{diag}(\mathbf{F}_t) \approx \mathbf{I}$, créant une voie rapide sans atténuation pour le gradient |

<!--en:566c7afb-->
| **Modèles structurés à espace d'états (SSM / RNN linéaires – sections Récurrences linéaires et Modèles à espace d'états)** | Récurrence d'état linéaire $\mathbf{h}_t = \mathbf{A}\mathbf{h}_{t-1} + \mathbf{B}\mathbf{x}_t$ avec couches de lecture non linéaires | Supprime toute saturation récurrente de $\tanh$ et contraint les valeurs propres de $\mathbf{A}$ près du disque unité ($|\lambda_i| \le 1$) |

<!--en:6830b809-->
::: {.slide title="Coût en mémoire et en calcul de la BPTT sur séquence complète"}

<!--en:1076c29f-->
[Goulot d'étranglement système sur longs flux]{.kicker}

<!--en:e83275d1-->
- **La mémoire des activations croît linéairement avec $T$ ($O(Tbh)$) :** évaluer la passe arrière au pas $t$ requiert à la fois $\mathbf{H}_t$ (pour $1 - \mathbf{H}_t^2$) et $\mathbf{H}_{t-1}$ (pour $\mathbf{H}_{t-1}^\top \mathbf{G}_t$). La différentiation automatique en mode inverse doit conserver les $T$ états en VRAM jusqu'à la fin du balayage arrière.

<!--en:29396e09-->
- **La latence de mise à jour croît en $O(T)$ :** une BPTT complète sur *The Time Machine* ($T = 65{,}741$ jetons) exécuterait $65{,}741$ pas avant et $65{,}741$ pas arrière pour **une seule mise à jour des poids**.

<!--en:4801353c-->
::: {.slide title="BPTT tronquée : détacher l'état aux frontières des segments"}

<!--en:60f8f826-->
[Borner la mémoire et le calcul par mise à jour]{.kicker}

<!--en:957d7954-->
La **rétropropagation tronquée dans le temps (TBPTT)** découpe une longue séquence en segments fixes de longueur $T_0$ (p. ex., $T_0 = 32$ jetons) et interrompt la passe arrière à chaque frontière de segment :

<!--en:d7729d4b-->
- **L'état avant se prolonge, le gradient arrière s'arrête :** lors du parcours de segments contigus, l'état final $\mathbf{H}_{T_0}$ est transmis comme état initial du segment suivant après avoir été **détaché** du graphe autograd (arrêt du gradient).

<!--en:81dfcba7-->
- **Mémoire en $O(T_0 bh)$ et mises à jour fréquentes :** autograd libère le graphe de calcul de chaque segment sitôt sa mise à jour effectuée, bornant la mémoire à $T_0$ états.

<!--en:dda28e5c-->
::: {.slide title="Compromis statistiques des horizons de troncature"}

<!--en:2f19acaa-->
[Ce que sacrifie la troncature]{.kicker}

<!--en:3e5ef95a-->
Tronquer la rétropropagation à des fenêtres de longueur $T_0$ échange l'attribution de crédit par gradient à longue portée contre une mémoire bornée et un brassage parallèle des mini-lots :

<!--en:c7e246ec-->
- **Horizon strict d'attribution de crédit de $T_0$ pas :** dans un segment de longueur $T_0 = 32$, la perte à la position $j \in \{1, \ldots, 32\}$ se rétropropage sur $j - 1$ pas à l'intérieur de ce segment (au plus $31$ pas, $15.5$ pas en moyenne) et **n'envoie jamais de gradient à travers la frontière détachée** vers le segment précédent.

<!--en:8fb22010-->
- **Fenêtres à état nul ou flux détaché :** dans §{sec_rnn}, `d2l.TimeMachine` échantillonnait des fenêtres brassées de 32 jetons partant de $\mathbf{H}_0 = \mathbf{0}$ afin d'obtenir des mini-lots i.i.d. pour la SGD ; le traitement en flux avec état propage $\mathbf{H}_{T_0}$ d'un segment à l'autre pour préserver le contexte, mais bloque toujours les gradients en $T_0$.

<!--en:9a9cb213-->
- **Quel horizon limite en premier ?** Dans le RNN $\tanh$ standard, les gradients passent déjà sous $1\%$ dès le décalage $k = 8 \ll T_0 = 32$ : c'est donc la décroissance jacobienne de la cellule, et non la fenêtre de 32 jetons, qui constitue le goulot d'étranglement actif.

<!--en:ed072157-->
::: {.slide title="Vérification des acquis : jacobiennes BPTT, écrêtage et détachement"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:de28a550-->
Vérifier l'assimilation des puissances matricielles, du détachement de graphe et des horizons de gradient :

<!--en:83dedc98-->
1. **Sensibilité sur une fenêtre de 32 jetons :** dans un RNN linéaire sur une fenêtre de $T_0 = 32$ jetons, combien de jacobiennes pas à pas séparent la perte finale en $t = 32$ de l'état initial $\mathbf{H}_1$, et selon quel facteur évolue cette sensibilité lorsque $\rho(\mathbf{W}_{\textrm{hh}}) = 0.9$ par rapport à $\rho(\mathbf{W}_{\textrm{hh}}) = 1.1$ ?

<!--en:6e08b242-->
2. **Le bogue de l'oubli de détachement :** lors de l'entraînement d'un RNN sur 1000 segments consécutifs de 32 jetons sur GPU, en transmettant `state` du segment $s$ au segment $s+1$ mais en oubliant de détacher `state` (d'arrêter son gradient) à la fin de chaque segment. Qu'advient-il de la mémoire GPU et du temps d'exécution de la passe arrière aux segments $s = 1, 2, 3, \ldots$ ?

<!--en:41775312-->
3. **Élargir la fenêtre d'un RNN standard :** en réentraînant le RNN $\tanh$ standard de §{sec_rnn} avec `num_steps = 128` au lieu de `num_steps = 32`, sa courbe de perte de validation par position continuera-t-elle de s'améliorer au-delà du jeton 3 ? Pourquoi ?

<!--en:c48c9bf0-->
::: {.slide title="Vérification des acquis : jacobiennes BPTT et détachement (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:85faa7e0-->
1. **$31$ jacobiennes :** en $\rho = 0.9$, $0.9^{31} \approx 0.038$ ($96\%$ perdus) ; en $\rho = 1.1$, $1.1^{31} \approx 19.2$. Décaler $\rho$ de $\pm 10\%$ autour de $1.0$ modifie la norme du gradient sur 32 pas d'un facteur **$500\times$**.

<!--en:c0b51654-->
2. **Croissance non bornée du graphe (saturation mémoire) :** sans détachement, le segment $s$ demeure relié aux graphes de calcul de tous les segments précédents $1, \ldots, s-1$. Le temps de la passe arrière et la mémoire GPU croissent linéairement en $O(s \cdot T_0)$ à chaque pas jusqu'à l'épuisement de la mémoire.

<!--en:8593d284-->
3. **Non :** comme la décroissance mesurée de $\approx 0.55$ par pas atténue les gradients sous $1\%$ en 8 pas quelle que soit la longueur de fenêtre, étendre $T_0$ de $32 \to 128$ n'apporte aucun signal de gradient exploitable à longue portée.

<!--en:e91860ab-->
::: {.slide title="Résumé : rétropropagation dans le temps (BPTT)"}

<!--en:408fcbdb-->
[Points clés de la section]{.kicker}

<!--en:45722085-->
| Concept / Mécanisme | Expression mathématique | Échelle / Asymptotique | Conséquence pratique |

<!--en:7a492e95-->
| **Récurrence arrière linéaire** | $\mathbf{G}_t = \nabla_{\mathbf{O}_t} L\,\mathbf{W}_{\textrm{hq}}^\top + \mathbf{G}_{t+1}\mathbf{W}_{\textrm{hh}}^\top$ | Balayage arrière en $O(T)$ ($1$ GEMM/pas) | Différentiation automatique exacte en mode inverse sur le graphe déroulé |

<!--en:411a1b53-->
| **Développement déroulé au décalage $k$** | $\mathbf{G}_t = \sum_{j=t}^T \nabla_{\mathbf{O}_j} L\,\mathbf{W}_{\textrm{hq}}^\top (\mathbf{W}_{\textrm{hh}}^\top)^{j-t}$ | $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho(\mathbf{W}_{\textrm{hh}})^k$ | $\rho < 1 \implies$ disparition ; $\rho > 1 \implies$ explosion |

<!--en:629e20c2-->
| **BPTT non linéaire avec $\tanh$** | $\mathbf{G}_{t-1} = \nabla_{\mathbf{O}_{t-1}} L\,\mathbf{W}_{\textrm{hq}}^\top + (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ | Décroissance mesurée $\approx 0.55$ par pas (estimation $\overline{(1 - H^2)}\,\rho \approx 0.49$) | La norme du gradient passe sous $1\%$ en $\sim 8$ pas malgré $\rho \approx 1.8$ |

<!--en:d8f2b09c-->
| **Gradients des paramètres partagés** | $\nabla_{\mathbf{W}_{\textrm{hh}}} L = \sum_{t=1}^T \mathbf{H}_{t-1}^\top \mathbf{G}_t$, $\nabla_{\mathbf{W}_{\textrm{xh}}} L = \sum_{t=1}^T \mathbf{X}_t^\top \mathbf{G}_t$ | Somme de $T$ produits dyadiques ; impose de stocker $\mathbf{H}_{1:T}$ | Dominés par les faibles décalages ($j - t \le 3$) quand le gradient disparaît |

<!--en:a5323c02-->
| **Écrêtage global du gradient** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | Facteur scalaire uniforme sur toute la somme $\mathbf{g}$ | Supprime les pics explosifs ; ne modifie pas le rapport proche/lointain |

<!--en:4adf1b16-->
| **BPTT tronquée (`detach`)** | Arrêt du gradient aux frontières de segments de longueur $T_0$ | Borne la mémoire à $O(T_0 bh)$ par mise à jour | Horizon d'attribution de crédit plafonné à $k < T_0$ ; indispensable sur longs flux |
