<!--en:5394ee7a-->
# Approximation de fonctions en apprentissage par renforcement

<!--en:8f944e82-->
Hormis les planificateurs de la :numref:`sec_optimal_control`, qui s'appuyaient sur des équations du mouvement connues, toutes les quantités que nous avons apprises jusqu'ici résidaient dans une table : seize lignes pour les cases du lac, une ligne par instruction (prompt) dans la tâche du vérificateur. Imaginons à présent un chariot chargé de maintenir en équilibre une tige articulée à son sommet. Son état est décrit par quatre nombres réels, la position et la vitesse du chariot ainsi que l'angle et la vitesse angulaire de la tige, et en mille épisodes l'agent ne rencontrera jamais deux fois le même quadruplet. Une table indexée par de tels états exigerait une nouvelle ligne à chaque visite, et ce qu'elle apprendrait lors d'une visite ne dirait rien de la suivante. Nous souhaitons une fonction qui attribue des valeurs voisines à des états voisins, afin que ce que l'agent apprend lorsque la tige penche à gauche à une certaine vitesse se généralise à l'instant où elle penche à gauche à une vitesse légèrement différente.

<!--en:dd86ee45-->
Le problème est aussi ancien que le domaine lui-même. Bellman a baptisé *fléau de la dimension* l'explosion de la taille des tables avec le nombre de variables d'état :cite:`BellmanDPBook`, et dès 1959 le programme de jeu de dames d'Arthur Samuel évaluait les positions du damier par une somme pondérée de caractéristiques plutôt que par lecture dans une table :cite:`Samuel.1959`. Remplacer une table par une fonction paramétrée s'appelle l'*approximation de fonctions*. Avec des réseaux de neurones en guise de fonctions, cette approche a porté l'apprentissage par renforcement jusqu'au backgammon :cite:`Tesauro.1995`, aux jeux Atari :cite:`mnih2015human` et au jeu de go :cite:`Silver.Huang.Maddison.ea.2016`.

<!--en:c7c4d3c3-->
Pour les gradients de politique, le pas à franchir est court, car rien dans les développements de la :numref:`sec_policygradient` et de la :numref:`sec_baselines` ne reposait sur la structure de table. REINFORCE n'a besoin que du score $\nabla_\theta \log \pi_\theta(a \mid s)$, qu'un réseau fournit tout aussi aisément qu'une ligne de table. Ce qui change, c'est qu'une seule mise à jour déplace désormais l'estimation en tous les états à la fois. Ce partage de paramètres rend possible l'apprentissage sur des états continus, mais ouvre aussi une nouvelle façon pour l'apprentissage de dérailler. Nous franchissons cette étape sur deux petites tâches de commande, un chariot surmonté d'une tige et un pendule actionné par un couple continu, nous mesurons jusqu'où se propage une mise à jour, et nous concluons sur ce que l'agent ainsi obtenu ne sait toujours pas faire.

<!--en:06e49a03-->
## Des réseaux à la place des tables

<!--en:a29f3fcd-->
Les tables des sections précédentes deviennent des réseaux à deux endroits : la politique elle-même, et l'estimation de valeur servant de ligne de base (baseline). Avant d'écrire l'un ou l'autre de ces réseaux, réécrivons une table sous une forme qu'un réseau prolonge naturellement.

<!--en:76bf5dfc-->
### Les tables comme réseaux linéaires sur des états one-hot

<!--en:1dc26328-->
`Policy.tabular` de la :numref:`sec_imitation` stocke ses préférences dans une table de plongement (embedding) $\theta$ de taille $16 \times 4$, où les préférences en l'état $s$ correspondent à la ligne $s$ de la table. Or la ligne $s$ s'écrit $\theta^\top \mathbf{e}_s$, où $\mathbf{e}_s$ désigne le vecteur one-hot associé à l'état $s$. Une table n'est donc rien d'autre qu'un réseau linéaire dont les caractéristiques d'entrée sont des vecteurs one-hot fixes. Le remède classique face aux états continus adopte exactement cette forme : on découpe l'espace d'états en boîtes et l'on prend pour $\mathbf{e}_s$ le vecteur one-hot de la boîte contenant $s$. L'un des premiers contrôleurs par apprentissage pour le système chariot-tige ci-dessous utilisait 162 boîtes de ce type, selon une partition conçue à la main :cite:`Barto.Sutton.Anderson.1983`. Un réseau à une couche cachée conserve cette structure tout en remplaçant les caractéristiques figées par des caractéristiques apprises : les préférences deviennent $\mathbf{W}_2 \tanh(\mathbf{W}_1 \mathbf{s} + \mathbf{b}_1) + \mathbf{b}_2$, où $\mathbf{s}$ est désormais directement le vecteur d'observations à valeurs réelles.

<!--en:03a78045-->
Les deux représentations se distinguent par l'effet d'une mise à jour isolée. Considérons une estimation de valeur $\hat{V}_w$ de paramètres $w$ et un unique pas de gradient de taille $\eta_V$ sur $\frac{1}{2}\big(y - \hat{V}_w(s_0)\big)^2$, qui rapproche d'une cible $y$ l'estimation en un seul état $s_0$. Au premier ordre en $\eta_V$, l'estimation en un état quelconque $s$ varie de

<!--en:466175a3-->
Ainsi, la variation en $s$ est égale à la variation demandée en $s_0$, pondérée par le recouvrement des gradients aux deux états. Pour une table, $\nabla_w \hat{V}(s) = \mathbf{e}_s$, de sorte que $k(s, s_0)$ vaut $1$ lorsque $s = s_0$ et $0$ sinon : un pas de gradient en un état laisse toutes les autres entrées strictement inchangées. (Adam, l'optimiseur par défaut de `Policy`, peut néanmoins déplacer une entrée dont le gradient est nul dans le lot courant via son accumulateur de momentum ; l'énoncé porte donc sur les gradients plutôt que sur tout pas d'optimiseur.) Pour un réseau, $k$ est une fonction régulière des deux états, appelée *noyau tangent* du réseau :cite:`Jacot.Gabriel.Hongler.2018`. Un pas effectué en $s_0$ entraîne alors dans son sillage les estimations aux états voisins. L'exercice :exref:`ex_deep-rl-tangent-kernel` établit l':eqref:`eq_deeprl_kernel`, et la :numref:`subsec_deeprl_coupling` mesure le profil de $k$ pour le réseau que nous entraînons.

<!--en:52713464-->
### Les réseaux de politique et de valeur

<!--en:c152d744-->
Le conteneur `Policy` de la :numref:`sec_imitation` regroupe un réseau de politique et son optimiseur. Dans la :numref:`sec_baselines`, la ligne de base apprise était une table NumPy distincte : après chaque lot, elle déplaçait $\hat{V}(s_t)$ d'un pas $\eta_V$ vers la récompense future cumulée (reward-to-go) $\hat{G}_t$ observée en chaque état visité. Ici, la ligne de base devient elle aussi un réseau et intègre le conteneur. `ActorCritic` hérite de `Policy` en lui adjoignant un module de valeur `value` doté de son propre optimiseur Adam `opt_v`. `V` renvoie les valeurs sous forme de tableau du framework, prêt à être différentié par une fonction de perte, tandis que `value_np` accepte et renvoie des tableaux NumPy, à l'image des méthodes d'interface de `Policy`. Son nom désigne ces deux composantes : la politique est souvent appelée l'*acteur* et l'estimation de valeur le *critique*. Son constructeur `tabular` instancie les deux sous forme de tables initialisées à zéro, afin qu'une table puisse se substituer à l'un ou l'autre réseau, comme dans la mesure figurant à la fin de cette section :

<!--en:47345a73-->
Le constructeur `mlp` fournit des réseaux à la place des tables, construits chacun par `tanh_mlp` : un réseau de politique à `obs_dim` entrées et une préférence par action, et un réseau de valeur de même architecture à une seule sortie. Chacun comporte une couche cachée de 64 unités, largeur courante pour des tâches aussi modestes, munie de l'activation tanh, celle qu'une vaste étude empirique des méthodes sous la politique courante a identifiée comme la plus performante pour les réseaux de politique :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`. Le softmax de la :numref:`sec_policygradient`, $\pi_\theta(a \mid s) \propto \exp(\textrm{preference}_a)$, s'applique aux sorties du réseau exactement comme il le faisait sur une ligne de table. Le score englobe désormais la couche cachée, et la différentiation automatique applique la dérivation en chaîne supplémentaire :

<!--en:0e0ccd61-->
Les couches utilisées sont des `d2l.Linear` (:numref:`sec_multihead-attention`), c'est-à-dire des `nnx.Linear` dont les poids et les biais sont tirés uniformément dans $[-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}}]$ pour $n_\textrm{in}$ entrées. Par défaut, Flax tire des poids selon une loi normale de LeCun, dont la dispersion est environ 1,7 fois plus grande, et initialise les biais à zéro. Nous adoptons l'initialisation uniforme pour tous les réseaux de ce chapitre et du suivant, car elle entraîne ces petits réseaux de façon plus fiable. Dans le DQN de la :numref:`sec_dqn`, évalué sur 50 graines aléatoires avec chaque initialisation, elle a résolu CartPole sur environ les deux tiers des exécutions, contre environ un quart pour le réglage par défaut de Flax.

<!--en:6b74d3f9-->
### Régression de la fonction de valeur

<!--en:3566cc3e-->
Pour une table, la mise à jour de la ligne de base apprise rapprochait une entrée isolée d'une cible observée. Pour un réseau, l'équivalent est une régression : des pas d'optimiseur sur l'erreur quadratique moyenne entre $\hat{V}(s_t)$ et les cibles de l'ensemble du lot. `fit_value` effectue `num_steps` pas de ce type vers un vecteur cible fixé, sur le réseau de valeur `ac.value` de l'objet `ActorCritic` ci-dessus.

<!--en:6b1f5327-->
De combien de pas par lot la ligne de base a-t-elle besoin ? Sur nos deux tâches ci-dessous, les cibles sont des retours actualisés de l'ordre de $100$, alors qu'un pas d'Adam ne déplace chaque paramètre que d'une amplitude comparable à son taux d'apprentissage, $0.01$. À raison d'un seul pas par lot, la ligne de base reste à la traîne de ses cibles. Sur la tâche du pendule ci-dessous, la part de variance des cibles expliquée par la ligne de base, $1 - \textrm{Var}(\hat{G} - \hat{V}) / \textrm{Var}(\hat{G})$, ne monte alors qu'entre $0.4$ et $0.8$ en fin d'exécution sur la plupart des graines, et demeure encore plus basse sur certaines. Tout le reste du poids $\hat{G}_t - \hat{V}(s_t)$ n'est que du bruit qu'une bonne ligne de base éliminerait. Quarante pas par lot portent cette part expliquée à environ $0.99$, et c'est cette valeur de quarante qu'adopte la boucle d'entraînement ci-dessous.

<!--en:78c2f05f-->
`value_np` évalue le réseau de valeur via `d2l.forward_np`, et `fit_value` exécute sa passe compilée `_value_pass` sur un lot complété jusqu'à une longueur de palier avec `d2l.padded`, tout comme `policy_step` ; le masque restreint la perte aux seules lignes réelles. Ces fonctions auxiliaires figurent dans la :numref:`sec_utils`.

<!--en:0bcc09ba-->
### Limites de temps

<!--en:28234f9a-->
Les deux tâches de cette section interrompent les épisodes à l'horloge : CartPole après 500 pas, Pendulum après 200. La :numref:`sec_mdp` en a tiré la conséquence : la somme des récompenses d'un épisode interrompu par une limite de temps ne coïncide pas avec son retour, puisque le processus se serait poursuivi. Or la récompense future cumulée traite cette coupure comme une fin véritable. Considérons un épisode de CartPole qui maintient la tige en équilibre jusqu'à la limite. À l'approche de la coupure, sa récompense future cumulée diminue vers $1$, tandis que le réseau de valeur voit une tige en équilibre semblable à n'importe quelle autre et prédit peu ou prou la même valeur qu'aux états verticaux du début de l'épisode. Les poids $\hat{G}_t - \hat{V}(s_t)$ des derniers pas deviennent alors fortement négatifs, et la mise à jour pénalise précisément les actions qui ont maintenu la tige droite. Prenons $\gamma = 0.99$, $T = 500$ et un réseau de valeur qui prédit $1/(1-\gamma) = 100$, valeur d'un équilibre perpétuel. En $t = 490$, la récompense future cumulée ne vaut que $\hat{G}_t = (1 - 0.99^{10})/0.01 \approx 9.6$, soit un poids voisin de $-90$. L'exercice :exref:`ex_deep-rl-time-limit` calcule ces poids tout au long de l'épisode.

<!--en:0037fd5a-->
La correction consiste à rajouter la valeur du futur masqué par la coupure :cite:`Pardo.Tavakoli.Levdik.ea.2018`. Cela revient à traiter la limite de temps comme une commodité d'entraînement et non comme une composante intrinsèque de la tâche ; si elle faisait partie de la tâche, le temps restant devrait figurer dans l'état (:numref:`sec_mdp`). Soit un épisode comportant les pas $t = 0, \ldots, T-1$, soit $s_T$ l'état atteint par sa dernière action, et soit $\mathrm{term} \in \{0, 1\}$ l'indicateur précisant si cet état est terminal. La cible du pas $t$ devient

<!--en:ba2d4847-->
Lorsqu'un épisode s'est réellement terminé, rien n'est ajouté. Lorsqu'il a été tronqué, chaque pas reçoit en complément la valeur actualisée de l'état où l'enregistrement s'est arrêté, comme si l'épisode s'était poursuivi à partir de là. En $t = 490$ dans l'exemple précédent, la correction ajoute $0.99^{10} \cdot 100 \approx 90.4$, de sorte que $y_t \approx 100$ et que le poids revient au voisinage de $0$. L'objet `Batch` de la :numref:`sec_policygradient` consigne déjà tout le nécessaire : `next_obs` contient $s_{t+1}$ à chaque pas, et `term` signale une terminaison véritable mais jamais une troncature, conformément à la convention de la :numref:`sec_mdp`. `truncation_bootstrap` construit un vecteur nul partout sauf au dernier pas de chaque épisode, où il vaut $\gamma (1 - \mathrm{term}) \hat{V}(s_T)$, puis lui applique le balayage arrière $x_t + \gamma x_{t+1} + \gamma^2 x_{t+2} + \cdots$ de la :numref:`sec_baselines`, qui répercute cette valeur sur chaque pas antérieur affectée du facteur $\gamma^{T-t}$ :

<!--en:deb6ec62-->
## REINFORCE sur CartPole

<!--en:2d937d47-->
Le réseau de politique, le réseau de valeur et les cibles étant désormais en place, nous assemblons la boucle d'entraînement et l'exécutons sur le système chariot-tige.

<!--en:b53114de-->
### La boucle d'entraînement

<!--en:f4943bca-->
`train_reinforce` implémente REINFORCE muni d'une ligne de base apprise pour n'importe quel objet de politique : `make_agent(seed)` construit l'agent et `env_name` désigne l'environnement. Chaque mise à jour recueille huit épisodes au moyen de `rollout`, calcule les cibles $y_t$, effectue un pas sur la politique avec des poids calculés à partir de $y_t - \hat{V}(s_t)$, puis ajuste $\hat{V}$ aux cibles en quarante pas de régression. Outre l'usage de réseaux, quatre éléments distinguent cette boucle des expériences à ligne de base apprise de la :numref:`sec_baselines`. L'optimiseur est Adam, celui que possède chaque instance de `Policy`, au lieu de la SGD ordinaire. Les poids passent par `d2l.standardize`, qui retranche leur moyenne sur le lot et divise par leur écart-type sur le lot. La ligne de base est ajustée par régression globale et non entrée par entrée. Enfin, les épisodes tronqués font l'objet d'un bootstrapping.

<!--en:cc0a37c0-->
Sous Adam, diviser tous les poids par un même nombre strictement positif ne modifie pratiquement pas le pas effectué, car Adam divise déjà chaque coordonnée par une estimation mobile de sa propre échelle (l'exercice :exref:`ex_deep-rl-normalization-adam` précise ce point). La normalisation n'en conserve pas moins deux effets. Son centrage agit comme une seconde ligne de base, calculée sur le lot lui-même. Sa division maintient constante l'échelle des poids tandis que les retours augmentent au fil de l'entraînement, une dérive que la moyenne mobile lentement décroissante d'Adam ne suit qu'avec retard.

<!--en:e5d3005c-->
La mise à jour qui en résulte n'est pas le gradient de l'objectif $J(\theta)$. Pour un lot comptant $N$ pas et des poids normalisés $\tilde{w}_t$, le pas de politique suit

<!--en:69cecd9b-->
Quatre écarts séparent $\hat{g}$ de $\nabla_\theta J$. Le facteur $\gamma^t$ est omis, si bien que le score à un pas tardif pèse autant qu'à un pas précoce ; on retrouve l'estimateur par récompense future cumulée de la :numref:`sec_baselines`, qui n'est en général le gradient d'aucun objectif :cite:`Nota.Thomas.2020`. Les cibles $y_t$ d'un épisode tronqué renferment $\hat{V}(s_T)$, de sorte que l'erreur du critique au point de coupure s'introduit sous forme de biais dans les poids. Le centrage utilise la moyenne du lot courant, laquelle dépend faiblement des actions échantillonnées. Enfin, la division par $N$ et par l'écart-type du lot remet chaque lot à l'échelle selon ses propres données, après quoi Adam effectue un pas d'amplitude grossièrement constante. Aucun théorème d'approximation stochastique ne s'applique directement à cette combinaison : la preuve de l'efficacité de cette boucle repose donc sur l'expérience empirique plutôt que sur une démonstration de convergence.

<!--en:34634cf1-->
### CartPole

<!--en:5c1537e2-->
CartPole est le problème classique d'équilibrage de tige inversée :cite:`Barto.Sutton.Anderson.1983`. Son état est formé des quatre nombres présentés en ouverture, et ses deux actions poussent le chariot vers la gauche ou vers la droite. Chaque pas où la tige reste dressée rapporte une récompense de $1$. L'épisode se termine lorsque la tige s'incline excessivement ou que le chariot sort du rail, et il est tronqué au bout de 500 pas, ce qui plafonne le retour optimal à 500. Par rapport aux exécutions sur le lac, trois réglages changent : le constructeur est `ActorCritic.mlp(4, 2)` au lieu de `Policy.tabular(16, 4)`, l'environnement est `'CartPole-v1'` et le facteur d'actualisation vaut $0.99$, ce qui porte l'horizon effectif $1/(1-\gamma)$ de la :numref:`sec_mdp` de 20 à 100 pas. `d2l.run_seeds` (:numref:`sec_utils`) exécute le générateur d'entraînement une fois par graine aléatoire et empile les résultats produits. Nous entraînons trois graines sur 60 mises à jour :

<!--en:122ace41-->
La politique non entraînée maintient la tige en équilibre pendant environ 20 pas. Pour chaque graine, la moyenne du lot atteint le plafond de 500 pas vers la mise à jour 50 et s'y maintient l'essentiel du temps, même si certains lots isolés redescendent ponctuellement en dessous. Sur cette tâche, la correction de limite de temps n'a guère modifié le retour moyen lors de nos essais, car seuls les épisodes réussis subissent une troncature, mais en son absence la politique décrochait plus fréquemment du plafond en fin d'entraînement.

<!--en:22320d69-->
### La perte de substitution

<!--en:851c7442-->
À chaque mise à jour, `train_reinforce` produit un second nombre : la valeur `L` de la perte de substitution que minimise `policy_step` (:numref:`sec_policygradient`). Comme les frameworks d'apprentissage profond formulent toute mise à jour à partir d'une perte scalaire, plutôt que d'assembler explicitement $\hat{g}$, `policy_step` minimise

<!--en:71085d95-->
en maintenant les poids $\tilde{w}_t$ figés. Ceux-ci arrivent sous la forme d'un tableau NumPy dépourvu de graphe de calcul. Le gradient de $L$ vaut $-\hat{g}$, de sorte qu'un pas de descente sur $L$ équivaut bien à un pas selon $\hat{g}$. En revanche, la valeur numérique de $L$ ne mesure nullement la performance de la politique. $L$ est construite dans le seul but de posséder la bonne dérivée aux paramètres courants, rien de plus ; une baisse de $L$ ne traduit donc pas nécessairement une hausse du retour. Les exécutions sur CartPole ont enregistré ces deux grandeurs :

<!--en:4e34fe16-->
Tandis que le retour s'élève de 20 à 500, $L$ demeure proche de zéro, inférieure à $0.1$ en valeur absolue, et négative à presque chaque mise à jour après la première. Comme les poids normalisés sont de moyenne nulle et d'écart-type unité, $L$ est égale à l'opposé du produit entre l'écart-type des log-probabilités sur le lot et leur corrélation avec les poids (exercice :exref:`ex_deep-rl-surrogate-value`). Elle devient négative dès que les actions affectées d'un poids strictement positif jouissent déjà d'une probabilité supérieure à la moyenne, et son ordre de grandeur ne renseigne en rien sur le retour. Pour suivre l'entraînement, il convient d'observer le retour ainsi que des grandeurs décrivant la mise à jour elle-même, telles que l'amplitude du déplacement de la politique.

<!--en:2131d126-->
## Actions continues

<!--en:676b92e7-->
Un softmax suppose une liste finie d'actions. Or de nombreux problèmes de commande portent sur une action à valeurs réelles, telle qu'un couple moteur ou un angle de braquage. L'établissement de l'estimateur par fonction de score à la :numref:`sec_policygradient` n'a jamais fait appel à la finitude de l'ensemble d'actions ; il exige seulement que $\log \pi_\theta(a \mid s)$ soit différentiable par rapport à $\theta$. Une politique dont la densité sur des actions réelles vérifie cette propriété peut donc être entraînée par exactement la même boucle.

<!--en:43196153-->
### La politique gaussienne

<!--en:87ab5d6d-->
Revenons au pendule de la :numref:`sec_optimal_control` (`Pendulum-v1`). Un pendule est suspendu à un pivot motorisé, et l'action est un couple $u \in [-2, 2]$. Nous notons $\vartheta$ l'angle du pendule par rapport à la verticale haute, en réservant $\theta$ aux paramètres de la politique. Les planificateurs de la :numref:`sec_optimal_control` connaissaient les équations du mouvement et les différentiaient. L'agent à gradient de politique n'en sait rien : il ne perçoit que l'observation $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ et, à chaque pas, la récompense $-(\vartheta^2 + 0.1\,\dot{\vartheta}^2 + 0.001\,u^2)$ où $\vartheta$ est ramené dans $[-\pi, \pi]$, de sorte que le coût est minimal lorsque le pendule reste immobile au sommet. Chaque épisode démarre à un angle aléatoire et est tronqué après 200 pas. Un pendule non commandé recueille un retour voisin de $-1200$, tandis qu'un contrôleur capable de l'élancer puis de le stabiliser au sommet obtient environ $-200$ ou mieux.

<!--en:2fba39b6-->
Nous adoptons une politique gaussienne $\pi_\theta(a \mid s) = \mathcal{N}\big(a; \mu_\theta(s), \sigma^2\big)$, dont le réseau prédit l'action moyenne. `GaussianHead` constitue ce réseau. Un *tronc* calcule des caractéristiques cachées, par défaut à l'aide d'une couche tanh ; l'argument `trunk` permet de lui substituer n'importe quel module produisant `hidden` sorties. Une couche linéaire projette ces caractéristiques sur la moyenne $\mu_\theta(s)$ ; avec `zero_mean=True`, ses poids et son biais sont initialisés à zéro, option retenue pour les exécutions sur Pendulum ci-dessous. Le logarithme de l'écart-type $\log \sigma$ est par défaut un unique vecteur appris, si bien que $\sigma$ est identique en tout état. Avec `state_std=True`, il devient une seconde couche linéaire branchée sur les caractéristiques et bornée dans $[-5, 2]$, rendant $\sigma$ dépendant de l'état ; l'exercice :exref:`ex_deep-rl-gaussian-score` exploite cette option. Comme $\log \sigma$ appartient au module de politique, le pas sur la politique le met à jour conjointement avec la moyenne :

<!--en:4ee9aec1-->
`GaussianPolicy` hérite de `ActorCritic`, construit un `GaussianHead` ainsi qu'un réseau de valeur via `tanh_mlp` comme dans `mlp`, et redéfinit les trois méthodes propres à la loi de probabilité : `log_prob`, `act` et `act_greedy`. `rollout`, `policy_step`, `fit_value` et `train_reinforce` n'utilisent que cette interface et ne nécessitent aucune modification :

<!--en:640c5393-->
L'environnement écrête chaque couple échantillonné dans $[-2, 2]$, de sorte que `act` peut renvoyer directement le tirage gaussien non borné ; `log_prob` évalue l'échantillon avant écrêtage, et l'exercice :exref:`ex_deep-rl-gaussian-score` explique pourquoi l'estimateur demeure sans biais. La mise à jour ne sollicite `log_prob` qu'à travers son gradient, le score. En posant $z = (a - \mu)/\sigma$, le score d'une loi gaussienne s'écrit

<!--en:a6314f54-->
Affecté d'un poids strictement positif, un tirage supérieur à la moyenne tire $\mu$ vers le haut, un tirage éloigné de la moyenne d'un côté ou de l'autre tire $\sigma$ vers le haut, et un tirage proche de la moyenne tire $\sigma$ vers le bas. Nous vérifions `log_prob` par rapport à la formule de la densité gaussienne, ainsi que ses gradients par rapport à ces deux expressions, pour $\sigma = 0.5$ et cinq états et actions aléatoires. Le biais de la couche de moyenne intervenant dans $\mu$ avec une dérivée égale à $1$, son gradient est la somme des scores par rapport à $\mu$ sur les cinq échantillons :

<!--en:84a7ab02-->
Les trois vérifications affichent `True` : `log_prob` calcule bien la densité gaussienne, et ses gradients correspondent exactement au score utilisé par la mise à jour.

<!--en:658f23b4-->
### Pendulum

<!--en:8eedb550-->
Les courbes ci-dessous représentent le retour non actualisé sur 200 pas, tandis que la mise à jour actualise avec $\gamma = 0.95$, soit un horizon effectif de 20 pas. Ce facteur d'actualisation relève ici de notre choix d'algorithme et non de la définition de la tâche. Un couple exercé maintenant agit bien davantage sur les quelques dizaines de pas suivants que sur le coût subi cent pas plus tard, et cet horizon raccourci produit des cibles de plus faible variance au prix d'un léger biais vis-à-vis de l'objectif affiché ; $\gamma = 0.9$ a donné des résultats comparables lors de nos essais.

<!--en:4fc59dea-->
`pendulum_agent` initialise à zéro les poids et le biais de la couche de moyenne (`zero_mean=True`), afin que chaque graine démarre en $\mu = 0$ avec $\sigma = 1$, quel que soit le tirage aléatoire des couches précédentes. Une moyenne située hors de $[-2, 2]$ bloquerait l'apprentissage : l'environnement écrêterait presque tous les échantillons sur la même borne, la récompense ne dépendrait plus de l'échantillon tiré et le score serait multiplié par des poids dépourvus de toute information sur l'action. L'initialisation de nos couches maintient la moyenne initiale largement à l'intérieur des bornes, mais des initialisations de plus grande amplitude l'en font sortir sur certaines graines, qui restent alors bloquées. Munir la dernière couche de politique de poids très faibles ou nuls est une recommandation classique pour les méthodes sous la politique courante :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`. Comme la politique doit d'abord apprendre à élancer le pendule avant de pouvoir le stabiliser, nous menons l'entraînement sur 300 mises à jour de huit épisodes :

<!--en:8d9cf864-->
Les retours démarrent au voisinage de $-1200$. Chaque exécution apprend à balancer le pendule jusqu'au sommet et à l'y maintenir en équilibre. Sa moyenne sur dix mises à jour franchit $-200$ après environ 150 à 300 mises à jour, soit quelques centaines de milliers de pas d'environnement, et son meilleur niveau se stabilise entre environ $-150$ et $-200$. Les mises à jour ultérieures demeurent pour l'essentiel proches de ce palier, même si une exécution peut rechuter de plusieurs centaines de points pendant quelques itérations. Au cours de l'entraînement, $\sigma$ diminue d'environ moitié, dans le sens prédit par l'exercice :exref:`ex_deep-rl-gaussian-score` au voisinage d'une bonne action. Ici, la correction de limite de temps est déterminante : tous les épisodes de Pendulum sont tronqués, et sans cette correction seule la moitié environ des graines a atteint $-200$ dans le même budget lors de nos essais.

<!--en:c867eb8e-->
Quelques centaines de milliers de pas représentent un volume considérable d'expérience pour une tâche aussi simple. Chaque lot de 1600 pas alimente une unique mise à jour avant d'être jeté, et les poids proviennent de retours complets plutôt que d'une estimation apprise de la valeur de chaque action. L'acteur-critique souple (:numref:`sec_sac`) atteint $-200$ sur cette même tâche en environ 5000 à 11 000 pas. Comprendre comment une méthode parvient à extraire autant d'information supplémentaire de chaque échantillon est précisément l'objet du :numref:`chap_deep_rl`.

<!--en:abbb9e5f-->
### Gradients par fonction de score et par reparamétrisation

<!--en:70f42736-->
Une action continue ouvre également une seconde voie pour différentier une récompense espérée. Considérons un état unique, une politique gaussienne $a \sim \mathcal{N}(\mu, \sigma^2)$ et une récompense différentiable connue $Q(a)$. Le gradient de $\mathbb{E}[Q(a)]$ par rapport à $\mu$ admet deux écritures équivalentes :

<!--en:4cc68995-->
La première égalité est l'identité de la fonction de score utilisée tout au long de ce chapitre. La seconde effectue le changement de variable $a = \mu + \sigma z$, qui déplace $\mu$ de la loi de probabilité vers l'argument de $Q$, puis différentie à travers l'échantillon. C'est le gradient *trajectoriel* (pathwise gradient), ou gradient par reparamétrisation :cite:`Kingma.Welling.2014`, et la :numref:`fig_rl_score_vs_pathwise` illustre le cheminement du gradient dans chacun des deux estimateurs. Lorsque $Q$ est connue, tous deux sont sans biais. Comparons leur bruit sur $Q(a) = -(a - 1)^2$ en $\mu = 0$ et $\sigma = 0.5$, où le gradient exact vaut $2$ :

<!--en:6f749ca1-->
Les deux moyennes empiriques sont proches de $2$. Les variances exactes sur un échantillon valent $21.75$ pour la fonction de score contre $1.0$ pour l'estimateur trajectoriel, soit un rapport d'environ vingt, et l'ajout de la constante $10$ à $Q$ porte la variance de la fonction de score à $281.75$, puisque $Q$ multiplie directement le score. L'estimateur trajectoriel ne dépend que de $Q'$, de sorte qu'une constante additive ne l'affecte aucunement. L'exercice :exref:`ex_deep-rl-score-pathwise-variance` établit ces variances ; leur rapport dépend de $Q$, de $\sigma$ et du décalage constant. Le prix de cette variance réduite est la nécessité de disposer de $Q$ sous forme de fonction différentiable de l'action. En pratique, $Q$ est un critique appris $Q_w$, et toute erreur sur son gradient par rapport à l'action $\partial Q_w / \partial a$ se répercute alors en biais dans le gradient de politique.

<!--en:ac056aef-->
![Deux estimateurs d'un même gradient. (a) L'estimateur par fonction de score n'interagit avec l'environnement qu'à travers la récompense renvoyée, sans exiger que l'environnement soit différentiable. (b) L'estimateur trajectoriel écrit l'échantillon sous la forme $a = \mu_\theta(s) + \sigma_\theta z$, ici avec un unique $\sigma_\theta$ appris, et différentie à travers $\partial Q_w / \partial a$ et $\partial a / \partial \theta$. Le critique $Q_w$ doit être différentiable par rapport à l'action. Il peut être entraîné par régression sur des données rejouées, et son erreur sur $\partial Q_w / \partial a$ devient un biais dans le gradient.](../img/mdl-rl-score-vs-pathwise.svg)

<!--en:793da22d-->
La forme trajectorielle explique aussi comment la commande continue évite toute maximisation explicite sur les actions. Une méthode fondée sur la valeur agit en calculant $\max_a Q(s, a)$, simple recherche parmi quatre actions sur le lac mais véritable problème d'optimisation pour $a \in \mathbb{R}^d$ à chaque pas. Le gradient de politique déterministe entraîne au contraire un réseau acteur à produire directement une action de grande valeur, en suivant $\partial Q_w / \partial a$ à travers un critique appris :cite:`Silver.Lever.Heess.ea.2014`.

<!--en:500cbf8b-->
## Généralisation entre états

<!--en:99aeec88-->
L'introduction de cette section appelait de ses vœux une fonction attribuant des valeurs proches à des états proches. L':eqref:`eq_deeprl_kernel` indique qu'un pas de gradient se propage à travers l'espace d'états selon le noyau $k$. Mesurons à présent cette propagation sur un réseau de valeur fraîchement initialisé ayant l'architecture utilisée pour CartPole.

<!--en:d63ba7fb-->
### Une sonde du couplage entre états

<!--en:fb4097c1-->
La sonde relève $\hat{V}$ en l'un des 256 états tirés au hasard dans $[-1, 1]^4$ au moyen d'un unique pas de gradient dirigé vers une cible située une unité au-dessus de son estimation courante, puis relève la variation induite sur l'ensemble des 256 états. Elle répète ensuite l'opération sur une table de seize entrées. Chaque sonde remplace l'optimiseur Adam `opt_v` par la SGD ordinaire (`d2l.plain_sgd`, :numref:`sec_utils`) afin que ce pas unique obéisse exactement à l':eqref:`eq_deeprl_kernel`, là où Adam rééchelonnerait chaque paramètre par sa propre échelle mobile. Comme `fit_value` minimise l'erreur quadratique moyenne, dont le gradient est le double de celui de la demi-erreur quadratique, un pas de $0.25$ sur la table déplace son entrée de $0.5$. La cellule trie les 255 autres états sondés par distance croissante à l'état sollicité :

<!--en:77095610-->
L'état sollicité monte, et les dix sondes les plus proches montent presque autant, récupérant plus de 80 pour cent de sa variation. L'effet décroît ensuite avec la distance jusqu'à devenir quasi nul voire légèrement négatif sur les sondes les plus éloignées : certains états évoluent en sens inverse. La table, elle, déplace l'entrée sollicitée de $+0.50$ et ne modifie aucune autre entrée. L'amplitude du recul des sondes les plus lointaines, ainsi que le nombre d'états qui baissent, dépend de l'initialisation aléatoire du réseau, mais l'allure générale reste la même. La :numref:`fig_rl_table_vs_network` illustre ce même contraste sur un état unidimensionnel.

<!--en:1529d9e0-->
![Ce que touche une unique mise à jour de valeur. Une estimation de valeur sur un état unidimensionnel est ajustée d'une part sous forme de table à seize entrées et d'autre part sous forme de réseau à 64 unités tanh ; chacun effectue un pas de gradient vers une cible située une unité au-dessus de son estimation à l'état marqué $x_0$, avec une taille de pas $\eta_V$ choisie dans chaque cas pour déplacer $x_0$ de $+0.50$. (a) La table ne déplace qu'une seule entrée et rien d'autre. (b) Le réseau déplace toute sa courbe, car l'estimation en chaque état partage ses paramètres avec celle en $x_0$. (c) Les deux variations côte à côte. Au premier ordre, la variation du réseau vaut $\eta_V\,\big(y - \hat{V}(x_0)\big)\,k(x, x_0)$ pour la cible $y$, où $k$ est le produit scalaire des gradients par rapport aux paramètres en $x$ et en $x_0$ : une bosse autour de $x_0$ qui devient négative au-delà de $x \approx 0.7$ et atteint $-0.20$ à l'extrémité opposée.](../img/mdl-rl-table-vs-network.svg)

<!--en:f9d95612-->
La bosse positive correspond à la généralisation : l'expérience acquise en un état éclaire aussitôt les estimations aux états voisins, ce qui permet à un réseau d'apprendre CartPole sans découpage manuel de son espace d'états. La zone lointaine négative correspond à l'interférence : ajuster le réseau dans une région de l'espace d'états modifie ses estimations dans des régions absentes du lot. Une politique qui équilibre efficacement CartPole recueille des lots composés d'états presque verticaux, et leur ajustement déplace les estimations aux grands angles d'inclinaison que le lot ne visite jamais (l'exercice :exref:`ex_deep-rl-tangent-kernel` analyse ce phénomène). De tels déplacements à distance peuvent provoquer un creux temporaire sur une courbe d'entraînement alors même que chaque mise à jour ajuste fidèlement son propre lot.

<!--en:11872edd-->
### Limites de l'agent de Monte-Carlo

<!--en:650e4767-->
Le réseau de valeur de cette section est ajusté sur les retours observés, à la seule exception des coupures par limite de temps où la cible incorpore sa propre estimation $\hat{V}(s_T)$. Loin de la coupure, son ajustement se ramène à une régression ordinaire. Les méthodes qui recourent au *bootstrapping* à chaque pas, en injectant l'estimation à l'état suivant dans chaque cible, perdent cette propriété. Leur cible se déplace à chaque mise à jour, l'itération n'est plus le gradient d'un objectif fixe et, en présence d'approximateurs non linéaires ou de données issues d'une autre politique, elle peut diverger :cite:`Tsitsiklis.VanRoy.1997`.

<!--en:cf70873e-->
Nous sommes désormais en mesure d'entraîner un réseau de politique sur des états continus et des actions continues à l'aide de l'estimateur REINFORCE, d'une ligne de base ajustée et de la correction de limite de temps. Cet agent conserve néanmoins trois limites. Il attend la fin de chaque épisode, puisque ses cibles sont des retours complets ; la :numref:`sec_actorcritic` applique le bootstrapping pour apprendre plus tôt. Il n'utilise chaque lot que pour un seul pas avant de l'écarter ; la :numref:`sec_ppo` réutilise un lot sur quelques pas contrôlés, et la :numref:`sec_dqn` rejoue d'anciennes transitions. Enfin, il ne borne pas l'amplitude dont une mise à jour déplace la politique, alors qu'un déplacement excessif peut dégrader tant le retour courant que les données recueillies ensuite. Le :numref:`chap_deep_rl` s'attaque à ces trois verrous, et avec eux à l'écart qui sépare les quelques centaines de milliers de pas observés ici des dix mille pas suffisants à l'acteur-critique souple.

<!--en:337022ac-->
## Une carte des méthodes

<!--en:8ae0f72f-->
Ce chapitre et le suivant exposent de nombreuses méthodes. Deux questions suffisent à situer chacune d'elles : qu'apprend-elle, et quelles données peuvent alimenter sa mise à jour ? La :numref:`fig_rl_roadmap` dispose les méthodes selon ces deux axes.

<!--en:57bc259f-->
![Les méthodes de ce chapitre et du :numref:`chap_deep_rl`, classées selon ce qu'elles apprennent et selon les données pouvant alimenter leurs mises à jour. Les encadrés pleins regroupent les méthodes de ce chapitre ; les encadrés tiretés et les noms grisés relèvent du :numref:`chap_deep_rl`. Le clonage de comportement apprend à partir d'un jeu fixe de démonstrations, tandis que DAgger apprend sur les états visités par l'apprenant lui-même réétiquetés par un expert, ce qui le place dans la colonne sous la politique courante. L'itération sur les valeurs figure dans la colonne hors politique parce que sa mise à jour exploite le noyau de transition connu plutôt que les données d'une politique particulière. La flèche issue de la boîte des politiques sous la politique courante indique la réutilisation de lots récents, laquelle requiert une correction car la politique a évolué depuis leur collecte. Le modèle appris de la colonne hors politique est ajusté sur l'expérience mémorisée de l'agent, qui planifie ensuite en son sein (:numref:`sec_model_based`).](../img/mdl-rl-roadmap.svg)

<!--en:30a34358-->
Le :numref:`tab_rl_map` récapitule les algorithmes des deux chapitres en précisant ce que chacun estime, quelles données il peut exploiter et où il est présenté.

<!--en:67604796-->
:Carte des algorithmes de ces deux chapitres. « Mentionné dans » signale les méthodes que ce livre décrit sans les implémenter.

<!--en:20d47c76-->
| algorithme | ce qu'il estime | données pouvant alimenter la mise à jour | où |

<!--en:caff372e-->
| itération sur les valeurs, itération sur les politiques | $V^*$ exactement, par balayage de l'opérateur de Bellman ; $V^\pi$ par évaluation de politique | aucune : consomme le noyau $P$ et la récompense $r$ | la :numref:`sec_valueiter` |

<!--en:f5870ab4-->
| clonage de comportement | $\pi(a \mid s)$ par entropie croisée sur des démonstrations | un jeu de données d'expert fixe | la :numref:`sec_imitation` |

<!--en:cd81608c-->
| DAgger | le même ajustement | les propres états de l'apprenant, réétiquetés à la demande par un expert | la :numref:`sec_imitation` |

<!--en:895a3690-->
| LQR, iLQR, MPC à horizon glissant | coût restant quadratique exact $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ et rétroaction linéaire $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ via la récurrence de Riccati | aucune : différentie la dynamique connue $f(\mathbf{x}, \mathbf{u})$ et le coût quadratique | la :numref:`sec_optimal_control` |

<!--en:7376b8a4-->
| Q-learning (tabulaire) | $Q^*$ à partir de mises à jour de valeur échantillonnées | transitions de toute politique de comportement (hors politique) | la :numref:`sec_qlearning` |

<!--en:e15e4375-->
| SARSA | la fonction $Q$ de la politique suivie, exploration comprise | ses propres transitions (sous la politique courante) | la :numref:`sec_qlearning` |

<!--en:79ff0100-->
| planification par équivalence à la certitude | $Q^*$ du modèle estimé par comptage d'échantillons | transitions de toute politique, agrégées par comptage | la :numref:`sec_qlearning` |

<!--en:c5669b93-->
| UCB, échantillonnage de Thompson | moyennes des bras et leur incertitude | ses propres tirages (le bandit) | la :numref:`sec_exploration` |

<!--en:7f3a5650-->
| REINFORCE | $\nabla_\theta J$ par la fonction de score | trajectoires fraîches issues uniquement de la politique courante | la :numref:`sec_policygradient` |

<!--en:21691c52-->
| REINFORCE avec lignes de base, RLOO | le même gradient avec une variance réduite | trajectoires fraîches issues de la politique courante | la :numref:`sec_baselines` |

<!--en:20083d19-->
| GRPO | avantages normalisés par groupe, sans réseau de valeur | groupes frais par instruction, réutilisés sur quelques pas écrêtés | poids dans la :numref:`sec_baselines` ; mécanisme dans la :numref:`sec_rl_sequences` |

<!--en:b814f7bc-->
| REINFORCE avec ligne de base apprise, sur réseaux | $\pi_\theta$ et $\hat{V}$ sous forme de réseaux | trajectoires fraîches issues de la politique courante | la :numref:`sec_deeprl` |

<!--en:06547cc1-->
| acteur-critique (A2C) | $\pi_\theta$ accompagné d'un critique avec bootstrapping | trajectoires fraîches proches de la politique courante | la :numref:`sec_actorcritic` |

<!--en:3a8bba0e-->
| PPO | $\pi_\theta$ sous rapport de probabilités écrêté | un lot unique, réutilisé sur quelques pas | la :numref:`sec_ppo` |

<!--en:b8b95e96-->
| optimisation de politique régularisée par divergence KL (objectif sous-jacent au RLHF) | une politique inclinée par la récompense par rapport à une référence | déroulements évalués par un modèle de récompense appris | la :numref:`sec_regularized` ; le RLHF à grande échelle est approfondi dans la partie Modèles de langage |

<!--en:de6d416f-->
| DQN, Double DQN | $Q$ sous forme de réseau | un tampon de rejeu d'expériences passées | la :numref:`sec_dqn` |

<!--en:98732b82-->
| Rainbow | DQN enrichi de ses composantes évaluées | un tampon de rejeu d'expériences | mentionné dans la :numref:`sec_deep_rl-further-reading` |

<!--en:461666ee-->
| DDPG, TD3 | un critique et un acteur déterministe entraîné à le maximiser | un tampon de rejeu d'expériences (hors politique) | mentionné dans la :numref:`sec_sac` |

<!--en:19af135c-->
| SAC | deux critiques souples jumeaux et un acteur stochastique comprimé maximisant récompense et entropie | un tampon de rejeu d'expériences (hors politique) | la :numref:`sec_sac` |

<!--en:ef6cc582-->
| commande prédictive dans un modèle appris ; recherche distillée dans la politique | un modèle de la dynamique et de la récompense ajusté par régression, et des plans cherchés en son sein | la propre expérience mémorisée de l'agent, réajustée dans le modèle | la :numref:`sec_model_based` |

<!--en:55d843ff-->
| Dyna, MBPO | le même modèle, utilisé pour simuler des transitions supplémentaires au profit d'un apprenant hors politique | un tampon de rejeu complété par des déroulements du modèle | mentionné dans la :numref:`sec_model_based` |

<!--en:c5c0534f-->
| Q-learning hors ligne pessimiste, CQL | $Q$ pénalisée là où les données sont clairsemées | un jeu de données consignées fixe, sans aucune interaction | la :numref:`sec_offline` |

<!--en:6862cb7e-->
| Decision Transformer | un modèle séquentiel conditionné par le retour | un jeu de données consignées fixe | mentionné dans la :numref:`sec_offline` |

<!--en:3e447af2-->
| MuZero, Dreamer | un modèle appris de l'environnement servant à planifier ou simuler | ses propres interactions, rejouées à travers le modèle | mentionné dans la :numref:`sec_deep_rl-further-reading` |

<!--en:553da28d-->
| DPO | l'optimum régularisé directement à partir de préférences | un jeu de données de préférences fixe | la :numref:`sec_rl_sequences` ; l'optimisation sur préférences à grande échelle est approfondie dans la partie Modèles de langage |

<!--en:30ac03ff-->
## Résumé

<!--en:e121dd15-->
Une table indexée par des états continus exigerait une nouvelle ligne à chaque visite : la politique et l'estimation de valeur deviennent donc des réseaux, une table n'étant que le cas particulier d'un réseau linéaire sur des états one-hot. Comme l'établissement du gradient de politique ne requiert que le score, REINFORCE muni d'une ligne de base apprise se transpose aux réseaux au prix de trois ajouts pratiques : la ligne de base est ajustée par suffisamment de pas de régression pour suivre ses cibles, les poids sont normalisés, et les épisodes interrompus par une limite de temps font l'objet d'un bootstrapping à partir de la valeur de leur dernier état. La mise à jour exécutée par cette boucle correspond à la perte de substitution par pas plutôt qu'à un gradient sans biais de $J$, et la valeur scalaire de cette perte ne renseigne en rien sur la performance. Une politique gaussienne étend la boucle à un couple continu et permet à chaque exécution sur Pendulum d'élancer puis d'équilibrer le pendule en quelques centaines de milliers de pas. Une seule mise à jour déplace l'estimation en tous les états, relevant les états similaires et abaissant certains états éloignés. L'agent attend encore la fin d'épisodes complets, n'exploite chaque lot qu'une seule fois et ne borne pas l'amplitude de ses pas : c'est précisément là que commence le :numref:`chap_deep_rl`.

<!--en:2294243a-->
## Exercices

<!--en:bf1be588-->
1. **Actualisation à l'approche de la limite de temps.** `train_reinforce` renvoie le retour moyen non actualisé des épisodes de chaque lot, tandis que sa mise à jour pondère chaque pas par la récompense future cumulée calculée avec $\gamma = 0.99$. Chaque pas de CartPole rapporte une récompense de $1$, et l'environnement tronque tout épisode atteignant 500 pas.
    1. Montrez que le retour actualisé d'un épisode de longueur $T$ vaut $(1 - \gamma^T)/(1 - \gamma)$, et évaluez-le pour $T \in \{20, 100, 200, 500\}$. Déduisez-en que le retour non actualisé et le retour actualisé classent les épisodes exactement dans le même ordre. Par quel facteur chacun est-il multiplié lorsqu'un épisode s'allonge de 200 à 500 pas ?
    1. Sans la correction de limite de temps, calculez la récompense future cumulée $\hat{G}_t$ en $t \in \{0, 400, 450, 490\}$ le long d'un épisode qui atteint la limite. Le réseau de valeur ne voit que l'état, et les états de fin d'un épisode réussi ressemblent à ceux du début. Quel signe tendent à prendre les poids des derniers pas d'un épisode réussi, et quel effet la mise à jour de la politique a-t-elle sur les actions exécutées lors de ces pas ?
    1. `train_reinforce` ajoute `batch.truncation_bootstrap(gamma, ac.value_np)` à ces cibles. Supposons que $\hat{V}$ prédise $1/(1 - \gamma)$ en tout état où la tige est dressée. Montrez que la cible $y_t$ de chaque pas d'un épisode tronqué vaut alors $1/(1 - \gamma)$, quelle que soit sa distance à la limite. Pourquoi la cible d'un épisode qui s'achève par la chute de la tige continue-t-elle de diminuer vers la fin, et pourquoi est-ce légitime ?
    1. Tous les épisodes de Pendulum sont tronqués, alors que sur CartPole seuls les épisodes réussis le sont. Appuyez-vous sur ce constat pour expliquer pourquoi la suppression de la correction ralentit bien davantage Pendulum que CartPole.
   :exlabel:`ex_deep-rl-time-limit`

<!--en:e1c1382c-->
1. [code] **Score gaussien.** `GaussianHead` paramètre une action unidimensionnelle par sa moyenne $\mu$ et le logarithme de son écart-type $\ell = \log \sigma$, stocké dans `log_std`. Notez $z = (a - \mu)/\sigma$ pour une action échantillonnée $a$.
    1. Montrez que $\partial \log \pi / \partial \mu = z / \sigma$ et $\partial \log \pi / \partial \ell = z^2 - 1$, et que ces deux dérivées sont d'espérance nulle sous la politique.
    1. Soit $Q$ une fonction quadratique de l'action de dérivée seconde $Q''$. Montrez que $\mathbb{E}\big[Q(a)\,(z^2 - 1)\big] = \sigma^2 Q''$ en utilisant $\mathbb{E}[z^4] = 3$. Dans quel sens le pas espéré de gradient de politique déplace-t-il $\sigma$ au voisinage d'un maximum de $Q$ ? Qu'est-ce que cela implique pour l'exploration d'une politique dont la moyenne s'approche de la meilleure action ?
    1. Pendulum écrête chaque couple échantillonné dans $[-2, 2]$, tandis que `log_prob` évalue l'échantillon avant écrêtage. Expliquez pourquoi l'estimateur par fonction de score demeure sans biais pour le retour de l'environnement écrêté.
    1. Construisez l'agent de `pendulum_agent` à l'aide de `GaussianPolicy(3, 1, state_std=True)`, afin que $\sigma$ dépende de l'état, et entraînez trois graines aléatoires avec `train_reinforce` comme dans l'expérience sur Pendulum. Toutes les 25 mises à jour, relevez $\sigma$ à l'état pendant $(\cos\vartheta, \sin\vartheta, \dot{\vartheta}) = (-1, 0, 0)$ et à l'état vertical haut $(1, 0, 0)$. En lequel des deux états $\sigma$ se contracte-t-il en premier, et comment cela s'accorde-t-il avec la question b ? Comparez la courbe de retour obtenue avec `runs_p`.

    *Adapté de Richard S. Sutton et Andrew G. Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf), exercice 13.4.*
   :exlabel:`ex_deep-rl-gaussian-score`

<!--en:2a5a8454-->
1. [code] **Récompenses discontinues.** La seconde égalité de l':eqref:`eq_score_vs_pathwise` différentie à travers $Q$. Prenez $\mu = 0$ et $\sigma = 0.5$, comme lors du calcul de `g_score` et `g_path`, ainsi que la récompense à seuil $Q(a) = 1$ pour $a > 1$ et $Q(a) = 0$ sinon.
    1. Calculez le gradient exact $\nabla_\mu \mathbb{E}[Q(a)]$. Que renvoie l'estimateur trajectoriel sur chaque échantillon ? Quelle étape de la démonstration de la seconde égalité tombe en défaut ?
    1. Remplacez `Q` dans ce calcul par l'échelon lisse $Q_k(a) = 1 / \big(1 + e^{-k(a - 1)}\big)$ pour $k \in \{1, 10, 100, 1000\}$, et relevez la moyenne ainsi que la variance de `g_score` et de `g_path`. Les échantillons étant en simple précision, dès $k \geq 100$ le facteur $e^{-k(a - 1)}$ provoque un dépassement de capacité sur les plus petits échantillons et la dérivée écrite naïvement y vaut NaN ; implémentez $Q_k$ à l'aide d'une sigmoïde numériquement stable. Tracez les deux variances en fonction de $k$. Quel estimateur présente la plus faible variance pour $k$ grand ? Expliquez comment la variance de `g_path` dépend de $k$ à travers la hauteur et la largeur de $Q_k'$, et comment celle de `g_score` dépend de $k$ à travers $Q_k$.
    1. Pendulum écrête chaque couple échantillonné dans $[-2, 2]$. Que renvoie une estimation trajectorielle à travers le couple écrêté pour les échantillons situés hors de cet intervalle ? Pourquoi l'estimateur par fonction de score de la question :exref:`ex_deep-rl-gaussian-score`c ne perd-il pas ces échantillons ?

<!--en:4fa94afd-->
1. **Valeur de la perte de substitution.** `policy_step` évalue la perte de substitution de l':eqref:`eq_pg_surrogate_loss` sur le lot que la politique courante vient tout juste de recueillir. Les poids issus de `d2l.standardize` ont pour moyenne $0$ et pour écart-type $1$ sur les $N$ pas du lot.
    1. Montrez que $L(\theta) = -s\, c$, où $s$ est l'écart-type de $\log \pi_\theta(a_t \mid s_t)$ sur le lot et $c$ le coefficient de corrélation entre les poids et ces log-probabilités. Déduisez-en que $|L(\theta)| \leq s$.
    1. Pour `GaussianPolicy` avec une action de dimension un, montrez que $s \approx 1/\sqrt{2}$ quel que soit le réseau de moyenne et quel que soit $\sigma$. Qu'est-ce que cela implique pour la perte de politique lors des exécutions sur Pendulum ?
    1. Comment $s$ évolue-t-il sur CartPole à mesure que la politique devient quasi déterministe ? Qu'est-ce que cela implique pour la valeur de $L$ en fin d'entraînement ?
   :exlabel:`ex_deep-rl-surrogate-value`

<!--en:96643939-->
1. [code] **Normalisation sous Adam.** ● Sous SGD ordinaire, diviser les poids par leur écart-type modifie le taux d'apprentissage effectif (exercice :exref:`ex_baselines-step-size-confound-quantified` de la :numref:`sec_baselines`). `train_reinforce` effectue ses mises à jour avec Adam. Son pas sur chaque coordonnée vaut $-\eta\, \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon_0)$, où $\hat{m}_t$ et $\hat{v}_t$ sont les moyennes mobiles corrigées du biais du gradient $g_t$ et de $g_t^2$, de facteurs d'oubli $\beta_1 = 0.9$ et $\beta_2 = 0.999$.
    1. Montrez que pour $\epsilon_0 = 0$, multiplier tous les gradients par une même constante $c > 0$ laisse chaque pas d'Adam strictement inchangé.
    1. Montrez que

       $$\hat{v}_t = \frac{1 - \beta_2}{1 - \beta_2^t} \sum_{i=1}^{t} \beta_2^{t-i} g_i^2.$$

       Par quel facteur les poids du plus ancien et du plus récent gradient au carré diffèrent-ils en $t = 300$, durée des exécutions sur Pendulum ? Supposons que le gradient d'une coordonnée garde un signe constant et que son ordre de grandeur soit divisé par dix à mi-parcours d'une exécution de 300 mises à jour. Par quel facteur le pas en fin d'exécution est-il plus petit que le pas au début ?
    1. Conservez le centrage de `d2l.standardize` dans `train_reinforce` mais supprimez sa division, afin que les poids vaillent `A - A.mean()` avec `A = G - ac.value_np(batch.obs)` et que les deux variantes ne diffèrent que par l'échelle. Enregistrez l'écart-type des poids de chaque lot et entraînez trois graines des deux variantes sur CartPole et sur Pendulum. Comment l'échelle des poids évolue-t-elle sur chaque tâche ? Sur laquelle des deux tâches la question b prédit-elle que la suppression de la division modifiera le plus les courbes de retour ?
   :exlabel:`ex_deep-rl-normalization-adam`

<!--en:f9ec0418-->
1. **Variance du score face au gradient trajectoriel.** ● Les échantillons `g_score` et `g_path` estiment les deux expressions de l':eqref:`eq_score_vs_pathwise` pour $Q(a) = -(a - 1)^2$ en $\mu = 0$. Utilisez $\mathbb{E}[z^4] = 3$ et $\mathbb{E}[z^6] = 15$ pour $z \sim \mathcal{N}(0, 1)$.
    1. Montrez que la variance sur un échantillon de l'estimateur par fonction de score vaut $15\sigma^2 + 14 + 1/\sigma^2$ et que celle de l'estimateur trajectoriel vaut $4\sigma^2$. Évaluez-les toutes deux en $\sigma = 0.5$ et comparez-les aux variances affichées.
    1. Ajouter une constante $c$ à $Q$ revient à retrancher la ligne de base $b = -c$. En injectant le score $a/\sigma^2$ dans la formule de $b^*$ établie à l'exercice :exref:`ex_baselines-optimal-constant-baseline` de la :numref:`sec_baselines`, montrez que $b^* = -(1 + 3\sigma^2)$ et que la plus petite variance atteignable par fonction de score vaut $6\sigma^2 + 8$. Vérifiez la variance affichée pour $c = 10$ à l'aide de votre formule.
    1. Faites tendre $\sigma \to 0$. Comment se comportent les deux variances, avec et sans la ligne de base optimale ? Expliquez la limite $8$ de la variance par fonction de score à l'aide du développement de Taylor de $Q$ autour de $\mu$. Lequel des deux estimateurs demeure utilisable pour un acteur déterministe ?
   :exlabel:`ex_deep-rl-score-pathwise-variance`

<!--en:d347fef3-->
1. [code] **Noyau tangent.** ● La mesure `dV` relève $\hat{V}$ en un état sonde au moyen d'un unique pas de SGD ordinaire de `fit_value`. Notez $w$ les paramètres du réseau de valeur et

   $$k(s, s') = \nabla_w \hat{V}(s)^\top \nabla_w \hat{V}(s')$$

   son noyau tangent, comme dans l':eqref:`eq_deeprl_kernel`.
    1. Montrez qu'un pas de gradient de taille $\eta$ sur $\frac{1}{2}\big(y - \hat{V}(s_0)\big)^2$ modifie l'estimation en $s$ de $\eta\, \big(y - \hat{V}(s_0)\big)\, k(s_0, s) + O(\eta^2)$. `fit_value` minimise quant à elle $\big(y - \hat{V}(s_0)\big)^2$ ; comment cette prédiction est-elle modifiée ?
    1. Pour un réseau `net_probe` fraîchement construit, calculez les gradients $\nabla_w \hat{V}$ aux 256 états sondes `S` ainsi que les valeurs du noyau $k(s_0, s)$ pour $s_0$ = `S[0]`. Effectuez un pas de gradient ordinaire avec $\eta = 10^{-3}$ vers $y = \hat{V}(s_0) + 1$, sans Adam, et comparez en chaque sonde la variation mesurée à la prédiction théorique.
    1. Tracez $k(s_0, s) / k(s_0, s_0)$ en fonction de la distance $\|s - s_0\|$. Combien de sondes présentent une valeur de noyau strictement négative, et comment ce décompte se compare-t-il au nombre de sondes dont la cellule a signalé un recul ?
    1. Une politique qui équilibre bien CartPole recueille des lots composés principalement d'états quasi verticaux. À l'aide du noyau, expliquez comment l'ajustement d'un tel lot modifie l'estimation de valeur et la politique aux grands angles d'inclinaison qui ne figurent jamais dans le lot. Pourquoi cette modification peut-elle dégrader la politique à ces angles ?
   :exlabel:`ex_deep-rl-tangent-kernel`

<!--en:504906ed-->
[Discussions](https://d2l.discourse.group/t/36800)

<!--en:3120a937-->
Approximation de fonctions en apprentissage par renforcement<br>**tables comme réseaux linéaires one-hot · noyau tangent neuronal · MLP ActorCritic · bootstrapping des troncatures · politiques gaussiennes · gradients par score et gradients trajectoriels**

<!--en:f4dbbc9d-->
::: {.slide title="Pourquoi la commande continue exige l'approximation de fonctions"}

<!--en:b0445376-->
[Motivation et modèle mental]{.kicker}

<!--en:2e9e7f94-->
- **Zéro revisite d'état sur `CartPole-v1` :** comme $\mathbf{s}_t = (x_t, \dot{x}_t, \vartheta_t, \dot{\vartheta}_t)^\top \in \mathbb{R}^4$ est continu, un agent ne visite jamais deux fois exactement le même vecteur d'état sur $1{,}000$ épisodes.

<!--en:f5f8c63e-->
- **Généralisation par partage de poids :** une table de correspondance n'apprend rien en $\vartheta + 10^{-4}$ à partir d'une mise à jour en $\vartheta$, tandis qu'un réseau de neurones partage ses poids $\theta$ sur tout l'espace d'états.

<!--en:4b4d4682-->
::: {.slide title="Tables linéaires one-hot et noyau tangent"}

<!--en:d055dc30-->
[Comment une mise à jour se propage entre les états]{.kicker}

<!--en:5596b72b-->
- **Isolement tabulaire ($k(s, s_0) = \mathbf{1}(s = s_0)$) :** des caractéristiques one-hot $\nabla_w \hat{V}_w(s) = \mathbf{e}_s$ laissent intact tout état non visité.

<!--en:d61236e9-->
- **Couplage neuronal ($k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$) :** positif pour les états proches $s \approx s_0$ (généralisation), mais non nul voire négatif aux états éloignés (interférence).

<!--en:62573b8e-->
::: {.slide title="Le conteneur ActorCritic et les MLP Tanh"}

<!--en:5680b301-->
[Remplacer les tables de politique et de valeur par des réseaux]{.kicker}

<!--en:14863a98-->
- **MLP `tanh` distincts à 64 unités :** `ActorCritic` associe un réseau acteur (`opt_pi`) à un réseau critique servant de ligne de base (`opt_v`).

<!--en:ba6f27d0-->
- **Pourquoi l'activation `tanh` :** des surfaces d'activation lisses surpassent la ReLU sur les bancs d'essai de commande de faible dimension sous la politique courante (Andrychowicz et al., 2021).

<!--en:0fcd1bc1-->
::: {.slide title="Régression de valeur à plusieurs pas par lot"}

<!--en:d5fa5963-->
[Maintenir la précision du critique servant de ligne de base]{.kicker}

<!--en:4b55998c-->
Contrairement à la mise à jour tabulaire sur place ($\eta_V = 0.1$), un réseau de valeur ajuste des cibles $y_t \sim 100$ par des pas d'Adam de $10^{-2}$ :

<!--en:99050266-->
- **Pourquoi 1 seul pas de gradient par lot prend du retard :** sur Pendulum, effectuer `num_steps=1` par lot n'explique que $40\%$ – $80\%$ de la variance des retours ($1 - \textrm{Var}(y - \hat{V})/\textrm{Var}(y)$), laissant un bruit considérable dans les poids de la politique ; `num_steps=40` porte la variance expliquée à $\approx 99\%$.

<!--en:6bbae790-->
::: {.slide title="Bootstrapping des troncatures par limite de temps"}

<!--en:b89031a5-->
[Éviter les pénalités artificielles sur les épisodes longs]{.kicker}

<!--en:d0e01247-->
- **Ampleur numérique sur CartPole ($\gamma = 0.99$) :** au pas $t = 490$ d'un épisode réussi de 500 pas ($\hat{V} \approx 100$), la récompense future cumulée sans bootstrapping $\hat{G}_{490} \approx 9.6$ produit un avantage de $-90.4$ qui punit pourtant un maintien en équilibre exemplaire.

<!--en:76d2bffe-->
::: {.slide title="La boucle d'entraînement neuronale de REINFORCE"}

<!--en:22709e19-->
[Combiner déroulements, bootstrapping des troncatures et régression de valeur]{.kicker}

<!--en:34477627-->
`train_reinforce` recueille 8 épisodes par mise à jour, ajoute `truncation_bootstrap` à `reward_to_go`, centre-réduit les avantages empiriques $y_t - \hat{V}_w(s_t)$, met à jour l'acteur une fois et ajuste le critique sur 40 pas :

<!--en:9b1bb91c-->
- **Quatre écarts pratiques par rapport au gradient exact $\nabla_\theta J$ :** (1) l'abandon de $\gamma^t$ pondère également tous les pas ; (2) le bootstrapping en $s_T$ introduit le biais du critique aux coupures ; (3) le centrage sur le lot couple les échantillons ; et (4) la division par $\sigma$ du lot et par $N$ rééchelonne les gradients avant la normalisation par coordonnée d'Adam.

<!--en:7d327804-->
::: {.slide title="REINFORCE avec ligne de base apprise sur CartPole"}

<!--en:ed5fad26-->
[Atteindre le plafond de 500 pas]{.kicker}

<!--en:8d42676d-->
Entraîner 3 graines de `ActorCritic.mlp(4, 2)` sur `CartPole-v1` avec $\gamma = 0.99$ (horizon effectif de 100 pas) résout la tâche en 50 mises à jour ($\approx 120{,}000$ pas d'environnement) :

<!--en:f7c56124-->
- **Progression rapide depuis un jeu aléatoire :** les MLP non entraînés laissent tomber la tige après $\approx 20$ pas ; les 3 graines atteignent le plafond de $500$ pas dès la mise à jour 50.

<!--en:67e97ec8-->
- **Rôle du bootstrapping des troncatures :** sans `truncation_bootstrap`, les dernières mises à jour rechutent fréquemment sous $500$ car les trajectoires réussies pénalisent leurs derniers pas.

<!--en:aaa9e489-->
::: {.slide title="Pourquoi la valeur scalaire de la perte de substitution est muette"}

<!--en:6b4df173-->
[Suivre correctement un entraînement en apprentissage par renforcement]{.kicker}

<!--en:431f790d-->
Les frameworks d'apprentissage profond calculent le gradient de politique en différentiant la **perte de substitution** scalaire $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ avec $\tilde{w}_t$ détaché :

<!--en:80f5616d-->
- **Le gradient coïncide, pas la valeur scalaire :** pendant que le retour sur CartPole grimpe de $20$ à $500$, $L(\theta)$ oscille autour de $-0.05$ parce que les poids centrés-réduits $\tilde{w}_t$ sont de moyenne $0$ et de variance unité.

<!--en:cb27c277-->
- **Règle de diagnostic :** surveiller systématiquement les retours par épisode, la variance expliquée du critique et l'entropie de la politique, jamais la valeur scalaire de $L(\theta)$.

<!--en:0a594cb1-->
::: {.slide title="Actions continues : la politique gaussienne"}

<!--en:25522586-->
[Paramétrer des couples à valeurs réelles]{.kicker}

<!--en:2fec61b0-->
En commande continue (`Pendulum-v1`, couple $u \in [-2, 2]$), `GaussianPolicy` modélise $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ à l'aide d'une tête MLP pour la moyenne $\mu_\theta(s)$ et d'un paramètre apprenable $\log\sigma$ :

<!--en:b03d695d-->
où $z = (a - \mu_\theta(s))/\sigma$.

<!--en:7a73b2f1-->
- **Adaptation conjointe de $\mu$ et $\sigma$ :** un poids d'avantage positif $\tilde{w}_t > 0$ attire la moyenne $\mu_\theta(s)$ vers $a_t$ (via $z/\sigma$), élargit $\sigma$ lorsqu'un tirage atypique $|z| > 1$ réussit et contracte $\sigma$ lorsque des actions proches de la moyenne $|z| < 1$ réussissent.

<!--en:487644cf-->
::: {.slide title="Redresser le pendule avec REINFORCE neuronal"}

<!--en:1a97dd48-->
[Initialisation à moyenne nulle et complexité d'échantillonnage]{.kicker}

<!--en:973394ea-->
Entraîner `GaussianPolicy(3, 1, zero_mean=True)` sur `Pendulum-v1` pendant 300 mises à jour de 8 épisodes ($480{,}000$ pas au total) élance et stabilise le pendule sur toutes les graines :

<!--en:f8c4990f-->
- **Pourquoi `zero_mean=True` est essentiel :** initialiser la couche finale de moyenne à zéro ($\mu_0(s) = 0, \sigma_0 = 1$) évite que les premiers couples ne saturent les bornes d'écrêtage $[-2, 2]$, où le signal de récompense s'annule.

<!--en:d3fbf1b9-->
- **Coût en échantillons sous la politique courante face aux §{sec_optimal_control} et §{sec_sac} :** contrairement au planificateur iLQR de la §{sec_optimal_control} (qui différentiait directement la physique connue), REINFORCE sans modèle apprend uniquement à partir des observations trigonométriques $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ et des récompenses scalaires, mettant $150$ – $300$ mises à jour ($\sim 300{,}000$ pas) pour franchir le seuil d'équilibre $-200$ de la §{sec_optimal_control}, là où SAC hors politique (§{sec_sac}) le résoudra en $5{,}000$ – $11{,}000$ pas.

<!--en:e0f3214b-->
::: {.slide title="Gradients d'action par fonction de score et trajectoriels"}

<!--en:9c4c2a98-->
[Deux façons de différentier à travers des actions continues]{.kicker}

<!--en:3e5e5320-->
Lorsque le retour ou le critique $Q(a)$ est une fonction différentiable d'une action continue $a = \mu + \sigma z$ avec $z \sim \mathcal{N}(0, 1)$, on peut comparer le gradient par fonction de score au **gradient trajectoriel** (Kingma et Welling, 2014) :

<!--en:f09bbd6c-->
- **Variance 20× plus faible et invariance par translation :** sur $Q(a) = -(a-1)^2$ en $\mu = 0, \sigma = 0.5$, l'estimateur trajectoriel affiche une variance de $1.00$ contre $21.5$ pour la fonction de score (valeur exacte : $21.75$), et reste totalement invariant à l'ajout de $+10$ à $Q(a)$ (qui gonfle la variance de la fonction de score à $281$).

<!--en:4059089b-->
::: {.slide title="Flux d'information : fonction de score et critique trajectoriel"}

<!--en:5f909a7c-->
[Compromis entre récompenses boîte noire et biais du critique]{.kicker}

<!--en:6bf6657d-->
La comparaison des graphes de calcul éclaire pourquoi REINFORCE sous la politique courante recourt à la fonction de score tandis que les méthodes acteur-critique continues hors politique (DDPG, TD3, SAC) emploient des gradients trajectoriels :

<!--en:8874e5b1-->
- **Fonction de score (a) :** traite l'environnement comme une boîte noire non différentiable renvoyant des scalaires $R$, ce qui fonctionne pour des actions discrètes et une dynamique inconnue sans biais lié à la pente d'un critique.

<!--en:9093c6c4-->
- **Gradient trajectoriel (b) :** différentie $\partial Q_w / \partial a \cdot \partial a / \partial \theta$ à travers un critique neuronal appris $Q_w(s, a)$, échangeant une réduction massive de variance contre une sensibilité aux erreurs sur $\partial Q_w / \partial a$.

<!--en:3c9642fd-->
::: {.slide title="Mesurer le couplage entre états via le noyau tangent"}

<!--en:6ef0380c-->
[Généralisation et interférence dans un MLP de valeur]{.kicker}

<!--en:ff11e719-->
Appliquer un unique pas de SGD ordinaire relevant $\hat{V}_w(s_0)$ de $+0.50$ en un état $s_0 \in [-1, 1]^4$ permet de mesurer comment le MLP `tanh` à 64 unités déplace 255 autres états aléatoires triés par distance euclidienne $\|s - s_0\|$ :

<!--en:16c22031-->
- **Généralisation locale face à la dérive lointaine :** les 10 états les plus proches dans $\mathbb{R}^4$ montent de $+0.43$ à $+0.49$ (près de $90\%$ du déplacement de $+0.49$ à $+0.55$ en $s_0$), tandis que les 10 états les plus éloignés dérivent légèrement dans le négatif ($-0.01$ à $-0.06$, avec $6$ – $15$ états sur $255$ orientés *à la baisse*), là où la table de correspondance bouge de $+0.50$ en $s_0$ et de $0.000000$ partout ailleurs.

<!--en:bf381d44-->
::: {.slide title="Visualiser l'isolement d'une table face au couplage d'un réseau"}

<!--en:71a8d2a0-->
[L'arme à double tranchant de l'approximation de fonctions]{.kicker}

<!--en:2f69fceb-->
Tracer une coupe 1D de la fonction de valeur avant et après une unique mise à jour de $+0.50$ en $x_0$ illustre pourquoi l'apprentissage par renforcement neuronal est à la fois puissant et fragile :

<!--en:0eb726c9-->
- **Généralisation (la bosse positive autour de $x_0$) :** l'expérience acquise en $x_0$ renseigne aussitôt les états voisins sans avoir à les visiter.

<!--en:527fd6a1-->
- **Interférence et triade mortelle :** ajuster des lots d'états verticaux de CartPole modifie $\hat{V}_w(s)$ aux grands angles d'inclinaison ; combiné au bootstrapping et aux données hors politique (la **triade mortelle** de la §{sec_dqn} ; Tsitsiklis et Van Roy, 1997, en ont démontré la divergence), le couplage global des paramètres peut faire diverger l'apprentissage de valeur par bootstrapping.

<!--en:787fd309-->
::: {.slide title="Synthèse : feuille de route du chapitre §{num:chap_reinforcement_learning} et du chapitre §{num:chap_deep_rl}"}

<!--en:d9b3ea77-->
[Ce qu'apprend chaque méthode et quelles données elle consomme]{.kicker}

<!--en:dd11e162-->
Chaque algorithme des chapitres §{num:chap_reinforcement_learning} et §{num:chap_deep_rl} se positionne selon deux axes : **quel objet il paramètre** (valeurs, politique ou modèle de dynamique) et **quelle distribution de données alimente sa mise à jour** :

<!--en:cba37c25-->
- **Encadrés pleins (chapitre §{num:chap_reinforcement_learning}) :** programmation dynamique exacte sur $P$, différence temporelle tabulaire (Q-learning/SARSA), bandits (UCB/Thompson), imitation (BC/DAgger), commande optimale (LQR/iLQR/MPC) et gradients de politique de Monte-Carlo sous la politique courante (REINFORCE/RLOO/GRPO).

<!--en:906c2821-->
- **Encadrés tiretés (chapitre §{num:chap_deep_rl}) :** méthodes acteur-critique avec bootstrapping (A2C), réutilisation écrêtée de lots (PPO), réseaux de valeur sur tampon de rejeu (DQN, SAC), modèles de dynamique appris et RL hors ligne pessimiste.

<!--en:b54c51ac-->
::: {.slide title="Vérification des acquis : approximation de fonctions en RL"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:dc750f4d-->
Évaluer la maîtrise du bootstrapping des limites de temps, des scores gaussiens et des gradients trajectoriels :

<!--en:e4355598-->
1. **Bootstrapping des troncatures :** au pas $t = 490$ d'un épisode de CartPole de 500 pas ($\gamma = 0.99$) où $\hat{V}_w(s) \approx 100$ pour tous les états verticaux, que vaut la récompense future cumulée sans bootstrapping $\hat{G}_{490}$, et que vaut la cible corrigée $y_{490}$ ?

<!--en:005d1068-->
2. **Décroissance de l'exploration gaussienne :** sous le score gaussien $\partial_{\log\sigma} \log \pi_\theta(a \mid s) = z^2 - 1$, pourquoi $\sigma$ se contracte-t-il automatiquement à mesure que le réseau de moyenne $\mu_\theta(s)$ converge vers l'action optimale $a^*(s)$ ?

<!--en:c9c052eb-->
3. **Score face au gradient trajectoriel sur des récompenses discontinues :** si un vérificateur verse une récompense en échelon $Q(a) = \mathbf{1}(a > 1)$, quel gradient renvoie l'estimateur trajectoriel $\mathbb{E}[Q'(\mu + \sigma z)]$, et pourquoi l'estimateur par fonction de score fonctionne-t-il malgré tout ?

<!--en:557b98b6-->
**Réponses :**

<!--en:ff5d2be7-->
1. Sans bootstrapping, $\hat{G}_{490} = \sum_{k=0}^9 0.99^k = (1 - 0.99^{10})/0.01 \approx 9.56$, ce qui produit un avantage faussement négatif $9.56 - 100 = -90.44$. Ajouter $\gamma^{10}\hat{V}_w(s_{500}) = 0.99^{10}(100) \approx 90.44$ rétablit $y_{490} \approx 100.0$ et un avantage nul.

<!--en:709ee633-->
2. Dès que $\mu_\theta(s) \approx a^*(s)$, les échantillons proches de la moyenne ($|z| < 1$, où $z^2 - 1 < 0$) obtiennent le meilleur retour et reçoivent des poids d'avantage positifs $\tilde{w}_t > 0$, tandis que les tirages éloignés ($|z| > 1$) reçoivent des poids négatifs : ces deux effets poussent conjointement $\log\sigma$ à la baisse.

<!--en:d364c075-->
3. Comme $Q'(a) = 0$ partout hors du saut en $a = 1$, l'estimateur trajectoriel renvoie $0$ sur chaque échantillon et échoue totalement ; l'estimateur par fonction de score différentie $\log \pi_\theta(a)$ au lieu de $Q(a)$ et demeure sans biais même pour des récompenses discontinues.

<!--en:0158bb90-->
::: {.slide title="Résumé : du RL tabulaire à l'approximation de fonctions"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:bf227398-->
| Composant | Forme mathématique | Rôle et comportement système |

<!--en:76f449c9-->
| **Noyau tangent** | $k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$ | Régit la généralisation d'un pas en $s_0$ aux états proches $s$ et l'interférence à longue distance |

<!--en:c7c46193-->
| **Bootstrapping de troncature** | $y_t = \hat{G}_t + (1 - \textrm{term}_T)\gamma^{T-t}\hat{V}_w(s_T)$ | Restitue la valeur future non enregistrée lorsqu'un épisode atteint une limite d'horloge |

<!--en:e9e5ab22-->
| **Perte de substitution** | $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ | Engendre $-\hat{g}$ par autograd ; sa valeur scalaire $-s_{\log\pi}\textrm{corr}$ ne reflète pas le retour |

<!--en:d275f775-->
| **Politique gaussienne** | $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ | Évalue le score d'actions continues via $\partial_\mu \log\pi = z/\sigma$ et $\partial_{\log\sigma}\log\pi = z^2 - 1$ |

<!--en:687ab006-->
| **Gradient trajectoriel** | $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}_{z \sim \mathcal{N}(0, 1)}[Q'(\mu + \sigma z)]$ | Variance $20\times$ plus faible que la fonction de score, mais requiert un critique différentiable $Q_w$ |
