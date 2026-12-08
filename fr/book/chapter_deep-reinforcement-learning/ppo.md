<!--en:ce329911-->
# Régions de confiance et optimisation proximale de politique

<!--en:25d8cdf3-->
Les agents de la :numref:`sec_deeprl` et de la :numref:`sec_actorcritic` collectent huit épisodes, effectuent un unique pas de gradient, puis jettent le lot. Une fois que l'agent maintient bien le pendule en équilibre, ces huit épisodes représentent quatre mille pas d'expérience, et toute cette information ne sert qu'à une seule mise à jour. Ce pas est en outre sans garde-fou. Rien n'empêche une grande mise à jour de déplacer brutalement la politique, et le lot suivant est alors collecté par la politique issue de cette mise à jour. Pouvons-nous effectuer plusieurs pas sur un même lot, et jusqu'où peuvent-ils aller ?

<!--en:c14d7554-->
La réponse part d'un constat sur les paramètres. Une même variation des paramètres peut laisser le comportement d'une politique quasi inchangé ou le bouleverser du tout au tout selon son point de départ, de sorte qu'un pas dans l'espace des paramètres ne contrôle pas la grandeur qui compte réellement : le changement de comportement. En 2015, John Schulman et ses collègues ont fait de ce changement l'objet même du contrôle. L'optimisation de politique par région de confiance (trust region policy optimization, TRPO) borne la divergence entre l'ancienne et la nouvelle distribution d'actions aux états visités, guidée par un théorème quantifiant l'amélioration garantie par un tel pas :cite:`Schulman.Levine.Abbeel.ea.2015`. Deux ans plus tard, l'optimisation proximale de politique (proximal policy optimization, PPO) a remplacé cette contrainte par un objectif écrêté (clipped) que n'importe quel optimiseur par descente de gradient peut maximiser :cite:`Schulman.Wolski.Dhariwal.ea.2017`. PPO est devenue la méthode de gradient de politique par défaut, des robots simulés jusqu'au réglage fin des modèles de langage à partir de retours humains :cite:`ouyang2022training`.

<!--en:4bd21aa9-->
Cette section construit ces deux méthodes. Une politique à deux actions montre d'abord pourquoi la distance entre paramètres n'est pas la bonne mesure. Un changement de mesure permet ensuite à un lot collecté sous l'ancienne politique d'en évaluer une nouvelle, exactement mais au prix d'une variance qui croît avec la longueur de l'épisode, et ne conserver qu'un seul rapport par pas rend la réutilisation praticable. Un court lemme précise ce que cette approximation néglige ; TRPO en borne l'erreur et PPO l'écrête. Sur CartPole, nous mesurons alors combien de pas d'environnement la réutilisation économise, ce qui tourne mal sans l'écrêtage et quels indicateurs surveiller pendant l'entraînement d'une politique.

<!--en:3cf86ce2-->
`torch.set_num_threads(1)` évite que PyTorch ne répartisse sur de nombreux cœurs les petits produits matriciels de ces réseaux, ce qui ne ferait que les ralentir.

<!--en:f0b46d65-->
## Espace des paramètres et espace des politiques

<!--en:68a69362-->
Puisque nous mettons à jour les paramètres de la politique, demandons-nous ce qu'une mise à jour des paramètres produit sur la politique elle-même. Une famille de politiques à un seul paramètre $\theta$ et deux actions suffit à le voir ; l'exemple est emprunté au cours de Joshua Achiam sur l'optimisation de politique :cite:`Achiam.2017`. Posons

<!--en:06fce596-->
Prenons deux mises à jour de paramètres de même amplitude, $\Delta\theta = 2$, depuis deux points de départ distincts :

<!--en:41f12ca0-->
La première mise à jour fait passer l'agent d'une indifférence totale entre les deux actions à une nette préférence pour l'une d'elles. La seconde ne change rien qu'un observateur de l'agent puisse déceler. La pente de l'application reliant le paramètre à la politique explique pourquoi : $\sigma'(\theta)=\sigma(\theta)(1-\sigma(\theta))$ vaut $0.25$ en $\theta=0$ contre environ $0.0025$ en $\theta=6$. La :numref:`fig_rl-policy-vs-parameter` illustre ces deux mises à jour.

<!--en:439d7b8b-->
![Deux mises à jour de paramètres de même taille, $\Delta\theta = 2$. À gauche : l'application $\pi_\theta(a{=}1) = \sigma(\theta)$ avec les deux mises à jour et les pentes en leurs points de départ. À droite : les deux distributions d'actions avant et après chaque mise à jour.](../img/mdl-rl-policy-vs-parameter.svg)

<!--en:69ba2222-->
Cette disparité rend fragile l'entraînement sous la politique courante. Une grande mise à jour bruitée au voisinage de $\theta=0$ peut pousser la politique jusqu'à la saturation. Dans cette zone, l'action fréquemment choisie présente un score presque nul, $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(\theta) \approx 0.0025$ en $\theta = 6$, tandis que l'autre action a un score proche de $-1$ mais n'est échantillonnée qu'une fois sur quatre cents pas. Les lots ultérieurs collectés sous la politique courante contiennent alors trop peu d'observations pour inverser la mise à jour. Borner la norme euclidienne du pas sur les paramètres n'empêche pas ce phénomène, car une même longueur est anodine en $\theta = 6$ et radicale en $\theta = 0$.

<!--en:228f8a52-->
Une mise à jour doit donc limiter une distance entre politiques plutôt qu'entre paramètres. Sous une telle limite, l'optimiseur peut effectuer un grand pas dans l'espace des paramètres là où la politique varie peu et, comme nous le verrons, réaliser plusieurs pas sur le même lot.

<!--en:75835b54-->
## Échantillonnage préférentiel

<!--en:e8f55151-->
### Le changement de mesure

<!--en:cf9be377-->
Chaque estimateur depuis la :numref:`sec_policygradient` utilisait des trajectoires échantillonnées selon la politique courante, de sorte qu'un lot devenait inutilisable après un seul pas de gradient. Supposons au contraire que le lot ait été collecté par une politique antérieure $\pi_{\theta_{\textrm{old}}}$. Peut-il encore nous renseigner sur la qualité d'une politique mise à jour $\pi_\theta$ ?

<!--en:3430e6e4-->
L'échantillonnage préférentiel (importance sampling) fournit une réponse exacte. Pour toute fonction $f$ des trajectoires,

<!--en:c2e5ddd8-->
identité valide dès que toute trajectoire susceptible d'être produite par la nouvelle politique a une probabilité strictement positive sous l'ancienne. Les politiques softmax vérifient cette condition, puisqu'elles n'attribuent jamais une probabilité nulle à une action. Appliquée à $f = R$, le retour, cette identité réécrit l'objectif comme une espérance sous l'*ancienne* politique :

<!--en:76377c36-->
Ainsi, des données issues de l'ancienne politique, chaque trajectoire étant pondérée par son rapport de vraisemblance, estiment sans biais le retour de la nouvelle politique. La probabilité d'une trajectoire est le produit de la probabilité de l'état initial, des probabilités d'actions de la politique et des probabilités de transition de l'environnement, comme à la :numref:`sec_policygradient`. Dans le rapport, tout ce qui ne dépend pas de la politique se simplifie, si bien que le poids ne nécessite aucun modèle de l'environnement :

<!--en:f9631363-->
### L'explosion du produit

<!--en:1d382c4e-->
L'estimateur est sans biais, mais sa variance croît avec la longueur de l'épisode. Considérons une politique qui ignore l'état, collecte des données avec $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ et est évaluée en $\pi_\theta = (0.6, 0.4)$. Chaque facteur de l':eqref:`eq_traj_ratio` vaut $1.2$ ou $0.8$ avec probabilité égale ; sa moyenne vaut donc $1$ et son moment d'ordre deux vaut $(1.44 + 0.64)/2 = 1.04$. Les facteurs des différents pas étant indépendants, le poids de trajectoire $W_T$ d'un épisode de $T$ pas a pour moyenne $1$ et pour variance

<!--en:678133ff-->
soit environ $0.5$ pour $T = 10$, environ $50$ pour $T = 100$ et environ $3 \times 10^8$ pour les $500$ pas de CartPole. Une politique qui s'écarte de dix points de pourcentage par décision de la politique ayant généré les données ne peut donc pas être évaluée à partir d'épisodes complets de CartPole : une poignée de trajectoires aux poids démesurés dicte toute l'estimation.

<!--en:d612b3c6-->
### L'objectif de substitution par pas

<!--en:c1d6140a-->
La récompense au pas $t$ ne dépend que des actions prises jusqu'au pas $t$, de sorte que la correction exacte pour cette récompense ne fait intervenir que le produit des rapports $\rho_0 \cdots \rho_t$, où

<!--en:f159741f-->
Le produit $\rho_0 \cdots \rho_{t-1}$ des rapports antérieurs corrige la distribution des états : il transforme la distribution de $s_t$ sous l'ancienne politique en celle sous la nouvelle politique. En l'omettant pour ne conserver que $\rho_t$ associé à l'action prise en $s_t$, on obtient un poids dont la variance ne croît plus avec $t$. Cette unique approximation revient à évaluer les actions de la nouvelle politique sur les états visités par l'ancienne. Muni d'une estimation de l'avantage $\hat{A}_t^i$ au pas $t$ de la trajectoire $i$, l'*objectif de substitution* (surrogate objective) qui en résulte fait la moyenne sur l'ensemble des $N = \sum_i T_i$ pas d'un lot de $n$ trajectoires :

<!--en:501820c4-->
Cette moyenne sur les pas plutôt que sur les trajectoires correspond à ce que calcule le code, et elle fera de la contrainte de divergence ci-dessous une moyenne sur les états. En $\theta = \theta_{\textrm{old}}$, chaque rapport vaut un et $\nabla_\theta \rho_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$, de sorte que le gradient de $\hat{L}$ en ce point pointe dans la même direction que l'estimateur de la :numref:`sec_baselines` : chaque score pondéré par son avantage, sans le facteur $\gamma^t$, comme le font toutes les implémentations depuis lors. Lorsque les avantages sont centrés pour avoir une moyenne nulle, on a exactement $\hat{L}(\theta_{\textrm{old}}) = 0$. À mesure que l'on s'éloigne de $\theta_{\textrm{old}}$, l'objectif de substitution perd en exactitude, et la question suivante est de savoir jusqu'où on peut s'y fier.

<!--en:7422edf9-->
## Régions de confiance

<!--en:4d13198d-->
### Le lemme de différence de performance

<!--en:34b34a38-->
L'objectif de substitution évalue les actions de la nouvelle politique aux états de l'ancienne. Pour voir ce que change cette substitution, comparons exactement les deux retours. Notons $A^{\textrm{old}}(s,a)=Q^{\pi_{\theta_{\textrm{old}}}}(s,a)-V^{\pi_{\theta_{\textrm{old}}}}(s)$ l'avantage de l'ancienne politique : le gain apporté par l'action $a$ par rapport à la moyenne de l'ancienne politique en $s$, lorsque l'ancienne politique agit ensuite. Le lemme suivant vaut pour des épisodes qui se terminent en un état terminal ainsi que pour des tâches continues avec $\gamma < 1$. Nos exécutions sur CartPole amorcent la valeur à la limite de temps de 500 pas, comme à la :numref:`sec_deeprl`, de sorte que l'objectif qu'elles optimisent est l'objectif continu.

<!--en:5b04c238-->
**Proposition** (lemme de différence de performance, :citet:`Kakade.Langford.2002`).

<!--en:bd822cb5-->
**Démonstration.** Notons $V$ pour $V^{\pi_{\theta_{\textrm{old}}}}$. Le long de toute trajectoire, la somme $\sum_t \gamma^t \big( r_t + \gamma V(s_{t+1}) - V(s_t) \big)$ se télescope : les termes intérieurs en $V$ s'annulent deux à deux, et le dernier est nul en un état terminal ou tend vers zéro lorsque $t \to \infty$ pour $\gamma < 1$. Il reste $R(\tau) - V(s_0)$. Prenons maintenant l'espérance selon $\tau \sim P(\cdot;\, \theta)$. Conditionnellement à $(s_t, a_t)$, l'espérance de $r_t + \gamma V(s_{t+1})$ sur l'état suivant vaut $Q^{\pi_{\theta_{\textrm{old}}}}(s_t, a_t)$ d'après l'équation de Bellman de l'ancienne politique, de sorte que le terme au pas $t$ devient $\gamma^t\, \mathbb{E}\big[ A^{\textrm{old}}(s_t, a_t) \big]$. De l'autre côté, $\mathbb{E}[R(\tau)] = J(\theta)$, et $\mathbb{E}[V(s_0)] = J(\theta_{\textrm{old}})$ puisque les deux politiques tirent $s_0$ de la même distribution initiale. $\blacksquare$

<!--en:f63c44e4-->
Ce lemme affirme que l'amélioration de la nouvelle politique est égale à la somme des avantages de l'ancienne politique le long des propres trajectoires de la nouvelle politique. Regrouper ses termes par état rend la comparaison avec l'objectif de substitution exacte. Soit $d^{\pi}_\gamma(s) = (1 - \gamma) \sum_{t \geq 0} \gamma^t \Pr(s_t = s)$ la distribution actualisée d'occupation des états de la :numref:`sec_policygradient`, c'est-à-dire la distribution des états visités par une politique en pondérant le pas $t$ par $\gamma^t$. Alors

<!--en:48b5d6d8-->
L'objectif de substitution calcule cette somme avec la distribution d'occupation de l'ancienne politique $d^{\pi_{\theta_{\textrm{old}}}}_\gamma$ à la place de celle de la nouvelle ; cette substitution constitue sa seule erreur. L'erreur dépend de l'amplitude du déplacement de la distribution des états, laquelle dépend de l'ampleur du changement de la politique, et non de la distance parcourue par les paramètres.

<!--en:ca147fd1-->
### La borne d'amélioration monotone

<!--en:2baeefc1-->
En remplaçant la distribution d'occupation dans l'expression précédente, on définit la version en population de l'objectif de substitution,

<!--en:38aa694e-->
dont $\hat{L}$ est l'estimateur empirique, sans le facteur $\gamma^t$. Comme l'avantage de l'ancienne politique est de moyenne nulle en chaque état, on a $\bar{L}(\theta_{\textrm{old}}) = 0$. Jusqu'où $\theta$ peut-il se déplacer avant que $\bar{L}$ ne cesse de prédire l'amélioration ? La réponse est fournie par une borne fonction du plus grand changement de distribution d'actions en un état quelconque.

<!--en:a20fa4d2-->
**Proposition** (:citet:`Kakade.Langford.2002,Schulman.Levine.Abbeel.ea.2015`). *Pour $\gamma < 1$ et $A_{\max} = \max_{s, a} \lvert A^{\textrm{old}}(s, a) \rvert$,*

<!--en:0fc7cfe6-->
L'objectif de substitution est exact à une pénalité près, proportionnelle à la plus grande divergence de Kullback-Leibler entre l'ancienne et la nouvelle distribution d'actions en tout état. L'exercice :exref:`ex_ppo-monotonic-bound` établit cette borne en faisant évoluer les deux politiques côte à côte avec des actions couplées. Les deux membres de la borne valent $J(\theta_{\textrm{old}})$ en $\theta = \theta_{\textrm{old}}$, si bien que tout pas qui augmente le membre de droite augmente nécessairement le vrai retour : maximiser la borne garantit une amélioration monotone. La constante est toutefois trop grande pour être utilisée telle quelle. Pour $\gamma = 0.99$, elle vaut $4 \cdot 0.99 / 0.01^2 \approx 40{,}000$ fois $A_{\max}$, de sorte que les pas qu'elle certifie sont minuscules.

<!--en:0d569316-->
TRPO conserve la structure de cette borne mais remplace ses éléments par des quantités estimables sur un lot. Elle maximise l'objectif de substitution empirique sous un budget $\Delta_{\textrm{KL}}$ portant sur la divergence moyenne aux états du lot,

<!--en:eb80cf46-->
en substituant une moyenne au maximum sur tous les états et un budget choisi, typiquement $\Delta_{\textrm{KL}} = 0.01$, au coefficient théorique trop conservateur. Elle résout ce problème par une méthode du second ordre, que l'exercice :exref:`ex_ppo-trpo` construit à partir des briques de cette section. La :numref:`fig_rl_trust_region` illustre pourquoi la contrainte réside dans l'espace des politiques.

<!--en:31207e00-->
![Encadrement d'une mise à jour de politique. À gauche : l'objectif de substitution $L$ est tangent au vrai objectif $J$ en $\theta_{\textrm{old}}$, mais devient inexact après un grand changement de politique. Le maximiseur sans contrainte de $L$ fait chuter $J$ de $0.82$ à $-0.38$, tandis que le meilleur point à l'intérieur de la région de confiance grisée, $D_{\textrm{KL}} \leq \Delta_{\textrm{KL}}$ (un intervalle $\theta_{\textrm{old}} \pm \delta$ pour un seul paramètre), le porte à $1.52$. À droite : pour une politique softmax à trois actions, l'approximation du second ordre $\frac{1}{2}\Delta\theta^\top F \Delta\theta \leq 0.02$ de la contrainte de divergence, où $F$ désigne la hessienne de la divergence en $\theta_{\textrm{old}}$, est une ellipse dans l'espace des paramètres. Deux pas de même norme euclidienne sur les paramètres modifient la politique avec des divergences de $0.009$ et $0.062$ : une même distance dans l'espace des paramètres déplace la politique environ sept fois plus loin dans une direction que dans l'autre.](../img/mdl-rl-trust-region.svg)

<!--en:95644032-->
### L'objectif écrêté

<!--en:878c8786-->
PPO remplace le problème du second ordre sous contrainte par un objectif du premier ordre doté d'une limite intégrée. Elle n'écrête pas les rapports eux-mêmes ; elle cesse de récompenser un échantillon dès que son rapport sort d'une bande de demi-largeur $\epsilon_{\textrm{clip}}$ autour de un :

<!--en:53fcda75-->
Considérons un échantillon. Si $\hat{A}_t > 0$, sa contribution ne croît avec $\rho_t$ que jusqu'à $\rho_t = 1+\epsilon_{\textrm{clip}}$ ; au-delà, le terme écrêté est le plus petit des deux et son gradient est nul. Si $\hat{A}_t < 0$, le seuil est $1-\epsilon_{\textrm{clip}}$. Avec la valeur usuelle $\epsilon_{\textrm{clip}} = 0.2$ et une action que l'ancienne politique choisissait avec probabilité $0.5$, un échantillon d'avantage strictement positif cesse de récompenser la mise à jour dès que la nouvelle politique accorde à cette action la probabilité $0.6$ ; pour un avantage strictement négatif, dès que cette probabilité tombe à $0.4$. Le minimum rend la limite unilatérale : une variation qui diminue l'objectif est toujours prise en compte, tandis qu'une progression supplémentaire dans le sens favorable n'ajoute plus rien. La :numref:`fig_rl_ppo_clip` trace la contribution d'un échantillon pour les deux signes de l'avantage.

<!--en:743066ec-->
![Contribution d'un échantillon à l'objectif écrêté de l':eqref:`eq_ppo_clip` en fonction du rapport $\rho_t$. Pour un avantage strictement positif, elle cesse d'augmenter au-dessus de $1+\epsilon_{\textrm{clip}}$ ; pour un avantage strictement négatif, elle cesse d'augmenter en dessous de $1-\epsilon_{\textrm{clip}}$. De l'autre côté de un, le minimum conserve le terme non écrêté, si bien qu'une modification qui dégrade l'objectif n'est jamais masquée.](../img/mdl-rl-ppo-clip.svg)

<!--en:e2ff6f49-->
Comme le rapport lui-même n'est pas écrêté, il peut malgré tout sortir de la bande, pour deux raisons. Tous les échantillons partagent les paramètres du réseau, de sorte qu'un pas effectué pour un échantillon déplace les rapports des autres ; en outre, le momentum d'Adam continue à déplacer les paramètres pendant quelques pas après que le gradient d'un échantillon s'est annulé. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` ont mesuré que les rapports de PPO sortent bel et bien de la bande et que sa divergence par mise à jour n'est maintenue sous aucun budget fixe. L'écrêtage agit donc comme une incitation plutôt que comme une contrainte et, contrairement à l':eqref:`eq_trpo_bound`, il ne garantit aucune amélioration. Ce qu'il autorise, en revanche, c'est d'effectuer plusieurs passages d'optimisation sur un même lot sans récompenser des variations toujours plus amples des probabilités d'actions individuelles.

<!--en:726a1fb3-->
### Le bonus d'entropie

<!--en:a43e13bd-->
Les implémentations ajoutent souvent un léger *bonus d'entropie*, égal à un poids `entropy_coef` multiplié par l'entropie moyenne des distributions d'actions aux états du lot. Ce bonus éloigne les probabilités de zéro et de un, zones où, comme dans l'exemple à deux actions, l'action fréquemment choisie présente un score très faible et d'où il est lent de ressortir. L'entropie d'une distribution sur $K$ actions vaut $\log K$ moins sa divergence par rapport à la loi uniforme : le bonus équivaut donc à une pénalité sur la distance à la politique uniforme.

<!--en:aecbe0d2-->
## PPO en pratique

<!--en:36893fe2-->
### L'estimation de l'avantage

<!--en:ccf059a6-->
N'importe quelle estimation de l'avantage peut jouer le rôle de $\hat{A}$ dans l':eqref:`eq_ppo_clip`. Nous utilisons l'estimation généralisée de l'avantage (generalized advantage estimation, GAE) de la :numref:`sec_actorcritic` : `Batch.gae` somme à rebours le long de chaque épisode les erreurs TD $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ du critique avec les poids $(\gamma\lambda)^k$, où $\lambda$ règle l'horizon d'anticipation de chaque avantage. Cette section avait constaté que l'erreur de cet estimateur était minimale autour de $\lambda = 0.9$ à $0.95$ ; $0.95$ est également la valeur retenue dans l'article original de PPO. Les avantages sont calculés avec le critique dans son état précédant son ajustement au lot courant, selon l'ordre de l'article GAE :cite:`Schulman.Moritz.Levine.ea.2016`. La fonction `td_weight` de la :numref:`sec_actorcritic` suivait l'ordre inverse, car la pondération de son acteur était l'erreur TD à un pas, qui repose entièrement sur le critique. Pour $\lambda = 0.95$, l'avantage est constitué principalement des récompenses échantillonnées du lot lui-même et dépend peu du critique ; l'ordre des opérations ne modifie aucun résultat de cette section, et nous suivons l'article.

<!--en:fc2afe82-->
### L'implémentation

<!--en:0502771f-->
Nous conservons la configuration CartPole de la :numref:`sec_actorcritic`. L'agent est `ActorCritic.mlp(4, 2)` de la :numref:`sec_deeprl` : un réseau de politique et un réseau de valeur comportant chacun une couche cachée de 64 unités tanh et son propre optimiseur Adam au taux d'apprentissage de $10^{-2}$. Chaque mise à jour collecte un lot de huit épisodes, sur lequel le critique effectue `critic_steps = 20` passages de régression. Trois hyperparamètres sont nouveaux : `num_epochs = 20` passages de l'acteur sur chaque lot, la demi-largeur `epsilon_clip = 0.2` de la bande et le poids d'entropie `entropy_coef = 0.01`. Vingt passages correspondent aussi au réglage CartPole de RL Baselines3 Zoo :cite:`Raffin.Hill.Gleave.ea.2021`, mais le taux d'apprentissage y vaut $10^{-3}$, dix fois plus petit que le nôtre. À notre taux, chaque passage déplace fortement la politique, ce qui accélère l'entraînement et place précisément dans le régime où l'écrêtage est décisif ; l'étude d'ablation ci-dessous montre ce qu'il advient lorsqu'on le retire.

<!--en:7d59fd5a-->
L'objectif par échantillon est transmis à la mise à jour sous forme de fonction. `clipped_surrogate` implémente l':eqref:`eq_ppo_clip`, tandis que `plain_surrogate`, réduit au seul terme $\rho_t \hat{A}_t$, sert à l'ablation ci-dessous ; toutes deux acceptent la demi-largeur $\epsilon_{\textrm{clip}}$ de la bande, que seule la première utilise.

<!--en:2f629dc2-->
`ppo_epochs` reçoit les états et les actions d'un lot accompagnés des deux grandeurs figées avant toute réutilisation : les avantages et les log-probabilités `logp_old` de la politique de collecte. Elle exécute `num_epochs` pas de l'optimiseur `opt_pi` de l'acteur sur l'opposé de l'objectif de substitution moyen diminué du bonus d'entropie. Comme l'entropie requiert la distribution complète en chaque état, la mise à jour calcule une seule fois le log-softmax sur toutes les actions et y lit $\log\pi_\theta(a_t \mid s_t)$. Avant chaque passage, elle enregistre une ligne de diagnostics : la fraction des rapports hors de la bande, la moyenne empirique de $\log\pi_{\theta_{\textrm{old}}}-\log\pi_\theta$ et l'entropie moyenne. Le deuxième indicateur est appelé la *KL approchée* : son espérance sous l'ancienne politique est la divergence $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$ aux états visités, bien qu'elle puisse ressortir légèrement négative sur un lot fini. Comme la ligne est relevée avant le passage, la première ligne vaut toujours zéro, zéro et l'entropie de l'ancienne politique.

<!--en:cbb82714-->
`ppo_epochs` complète le lot par remplissage jusqu'à une longueur de compartiment fixe à l'aide de `d2l.padded` (:numref:`sec_utils`), qui renvoie également un masque des lignes réelles ; `_ppo_step` exclut les lignes de remplissage de toutes les moyennes, de sorte que le pas compilé est réutilisé d'un lot à l'autre malgré leurs longueurs différentes. L'objectif de substitution est un argument statique du pas compilé, si bien que chacun des deux objectifs n'est compilé qu'une seule fois. Les diagnostics demeurent sur l'accélérateur jusqu'à la fin de tous les passages.

<!--en:7545b5cc-->
La boucle d'entraînement reprend la boucle acteur-critique de la :numref:`sec_actorcritic` en remplaçant son unique pas d'acteur par `ppo_epochs` et en calculant les avantages avant les passages du critique. `rollout` joue huit épisodes dans un objet `Batch`. La boucle calcule ensuite les avantages avec `Batch.gae` et le critique courant, puis les centre et les réduit sur le lot via `standardize`. Elle relève également `logp_old` avec `log_prob_np`, qui renvoie $\log \pi(a \mid s)$ pour des états et des actions donnés sous forme de tableau NumPy. Le critique effectue alors ses passages de régression vers la cible de $\lambda$-retour à l'aide de `Batch.lambda_return` de la :numref:`sec_actorcritic` et de `fit_value` de la :numref:`sec_deeprl`, puis l'acteur effectue ses passages. Chaque mise à jour produit le nombre de pas d'environnement consommés jusque-là et le retour moyen du lot. Les diagnostics de chaque lot sont ajoutés à une liste `diag` fournie par l'appelant ; `CLIPPED`, `KL` et `ENTROPY` désignent ses trois colonnes.

<!--en:41160d5f-->
### Réutilisation et nombre de pas d'environnement

<!--en:6d439b61-->
Combien de pas d'environnement la réutilisation permet-elle d'économiser ? Nous entraînons PPO écrêté à raison d'un, quatre et vingt passages par lot, sur huit graines chacun, arrêtons chaque exécution dès qu'elle a dépensé 50 000 pas d'environnement et traçons le retour moyen du lot en fonction du nombre de pas consommés. Avec un seul passage, chaque rapport vaut un et l'écrêtage n'entre jamais en action : cette variante est proche du balayage en $\lambda$ de la :numref:`sec_actorcritic`, avec un bonus d'entropie, sans plafonnement du gradient et avec des avantages calculés avant les passages du critique. Comme dans cette section, `d2l.on_grid` projette chaque exécution sur une grille commune de pas. Ces exécutions n'ont pas besoin de diagnostics et reçoivent donc chacune une liste vide.

<!--en:9fc59f93-->
Tracer les courbes de retour interpolées de `reuse` en fonction de `grid` montre comment la réutilisation d'un lot échange des passages de gradient supplémentaires contre une réduction des interactions avec l'environnement :

<!--en:6af2adfb-->
Réutiliser chaque lot sur quatre époques permet d'atteindre le plafond en environ deux fois moins de pas d'environnement qu'avec une seule époque – environ 25 000 contre 50 000 ou davantage – et en moitié moins de mises à jour ; dans le budget de 50 000 pas, la médiane à une époque reste juste en dessous du plafond. Pousser jusqu'à vingt époques change peu de chose en comparaison, et aucune exécution écrêtée ne s'effondre. Le gain vient du lot lui-même : un lot de quelques milliers de pas renferme plus d'information qu'un seul pas de gradient ne peut en extraire, et l'écrêtage permet à l'optimiseur d'effectuer plusieurs pas sans déplacer excessivement aucune probabilité d'action.

<!--en:3dd76ef9-->
### L'étude d'ablation de l'écrêtage

<!--en:fdb1b83a-->
Quatre passages suffisent à recueillir l'essentiel du gain ; à notre taux d'apprentissage, vingt passages déplacent fortement la politique au sein d'un même lot. L'écrêtage y joue-t-il un rôle déterminant ? Nous entraînons PPO à vingt époques sur les mêmes huit graines avec l'écrêtage activé, en conservant les agents entraînés pour les vérifications ultérieures ainsi que les diagnostics complets pour la sous-section suivante :

<!--en:41a32367-->
Exécutons ensuite le témoin, identique ligne pour ligne à ceci près que l'objectif de substitution n'est pas écrêté. Les diagnostics de chaque branche sont ensuite redimensionnés sous la forme (graine, mise à jour, époque, colonne) :

<!--en:c32d54b3-->
Deux critères résument chaque exécution. Une exécution *maintient* la tâche si le retour de son lot, une fois atteint 475 pour la première fois, ne redescend plus jamais sous 250, soit la moitié du maximum. Une exécution se termine *morte* si la moyenne de ses dix dernières mises à jour reste inférieure à un retour de 100 :

<!--en:be8536fd-->
Le tracé des trajectoires de retour par lot `r[:, :, 1]` au fil des mises à jour met en regard le plateau stable de `'clipped (PPO)'` et l'effondrement de `'no clip'` :

<!--en:32c47d5b-->
À vingt époques et un taux d'apprentissage de $10^{-2}$, chaque graine écrêtée atteint le plafond et s'y maintient. Sans écrêtage, presque aucune graine ne tient la performance, et plusieurs finissent mortes. Sur 64 graines exécutées hors du notebook, environ une exécution sur vingt maintient la tâche et près de la moitié finissent mortes, la plupart autour d'un retour de 9, soit la durée d'un épisode où le chariot est poussé dans le même sens à chaque pas. Huit graines sont trop peu pour estimer ces proportions avec précision, et le nombre d'exécutions mortes affiché ci-dessus peut se situer nettement sous la moitié. La répétition de passages non écrêtés pousse la politique jusqu'à la saturation, zone où, comme dans l'exemple à deux actions, le gradient de la log-probabilité de l'action choisie est minuscule ; les lots suivants sont alors collectés par cette politique saturée et contiennent rarement les actions susceptibles d'inverser la tendance. L'étude d'ablation de l'article original de PPO dressait le même constat : sa variante dépourvue à la fois d'écrêtage et de pénalité était la pire de toutes celles testées :cite:`Schulman.Wolski.Dhariwal.ea.2017`. C'est le grand taux d'apprentissage qui rend l'écrêtage indispensable. Avec un taux d'apprentissage de l'acteur de $10^{-3}$, dix fois plus petit, PPO non écrêté ne s'effondre plus sur aucune de dix graines et atteint le plafond aussi vite que PPO écrêté, et à $3 \times 10^{-4}$ l'écrêtage n'intervient presque jamais. Ces deux taux sont toutefois plus lents que le nôtre : ils requièrent environ 35 000 à 40 000 pas et environ 85 000 à 90 000 pas pour atteindre le plafond, contre environ 24 000 ici. Le grand taux rend l'entraînement rapide, et l'écrêtage rend ce grand taux sûr.

<!--en:c01734a1-->
À quelle fréquence l'écrêtage intervient-il ? Chaque mise à jour vérifie chaque échantillon une fois par époque, et la première époque s'ouvre avec $\rho_t=1$ pour tout échantillon. Nous relevons la fraction de l'ensemble des vérifications par époque situées hors de la bande, ainsi que cette même fraction lors de la dernière époque de chaque lot :

<!--en:6abcccf9-->
Pour les exécutions écrêtées, ces deux proportions avoisinent une vérification sur vingt. Dans le témoin non écrêté, les rapports sortent de la bande plusieurs fois plus souvent, et plus souvent encore à la dernière époque d'un lot qu'en moyenne, puisque rien ne les empêche de s'éloigner davantage à chaque passage.

<!--en:b26fa1a6-->
### Diagnostics d'entraînement

<!--en:3da49be1-->
La :numref:`sec_deeprl` a montré que la valeur numérique d'une perte de gradient de politique ne renseigne en rien sur la progression : elle reste proche de zéro pendant que le retour grimpe de 20 à 500. Ce qu'il faut surveiller, ce sont les mesures de la mise à jour elle-même, et `diag` les contient déjà pour chaque branche, graine, mise à jour et époque. Faisons d'abord la moyenne sur les mises à jour pour observer les vingt époques d'un lot :

<!--en:dbdf75bd-->
Au sein d'un lot, la fraction hors de la bande est exactement nulle à la première époque, où chaque rapport vaut un. Elle croît jusqu'à un pic vers la cinquième ou sixième époque, puis redescend à environ la moitié de ce pic à la vingtième époque. Cette redescente s'explique par le minimum unilatéral. Un échantillon dont le rapport est sorti de la bande du côté défavorable conserve le gradient de son terme non écrêté, qui le ramène vers la bande, tandis qu'un échantillon sorti du côté favorable a un gradient nul et reste sur place. La KL approchée suit le même profil tout en étant environ dix fois plus petite ; la cellule affiche son pic. Sans écrêtage, la divergence ne cesse de croître à chaque passage et atteint typiquement, à la dernière époque d'un lot, plusieurs dizaines de fois celle de l'exécution écrêtée.

<!--en:262361be-->
Au fil des mises à jour, l'entropie des politiques écrêtées indique à quel point elles sont devenues tranchées :

<!--en:a69a026a-->
L'entropie des exécutions écrêtées descend d'environ $0.65$ nat à environ $0.25$ : la politique devient plus décidée à mesure qu'elle apprend, et le bonus d'entropie freine cette baisse sans l'empêcher. Les exécutions non écrêtées perdent leur entropie beaucoup plus rapidement, manifestation directe de la saturation qui scelle le sort des exécutions qui meurent.

<!--en:6b2ba619-->
Ces fractions résumées masquent la distribution complète des rapports. Prenons deux agents neufs identiques au tout début de l'entraînement, là où la dérive au sein d'un lot est la plus forte, donnons-leur le même lot avec les mêmes avantages et log-probabilités figés, et effectuons vingt passages avec écrêtage sur l'un et sans écrêtage sur l'autre, en relevant tous les rapports après chaque passage. Un troisième jumeau, `collector`, collecte le lot et demeure figé : il incarne l'ancienne politique de chaque rapport :

<!--en:df3e4797-->
`d2l.plot_hist` (:numref:`sec_utils`) superpose les histogrammes des deux ensembles de rapports après le dernier passage et matérialise les bords de la bande par des lignes tiretées :

<!--en:922a4952-->
Après vingt passages, les rapports de l'agent écrêté restent groupés près de un, avec une minorité au-delà des bords tiretés de la bande. Les rapports non écrêtés s'accumulent près de zéro, et la plupart des autres se situent bien au-dessus de la bande, jusqu'à deux ou trois environ. Un rapport de deux ou trois correspond à $1/\pi_{\theta_{\textrm{old}}}(a)$ pour une action que la politique initiale choisissait avec une probabilité d'un demi ou d'un tiers et que la nouvelle politique choisit presque toujours ; un rapport proche de zéro correspond à l'autre action. Que vaut encore un tel lot repondéré ? La *taille d'échantillon effective* de $n$ poids d'importance répond à cette question : $N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$, où $\bar{w}_j$ désigne le rapport du pas $j$ divisé par la somme de tous les rapports du lot. Elle vaut $n$ lorsque tous les poids sont égaux et un lorsqu'un seul poids écrase tous les autres.

<!--en:9aa572a9-->
Avec l'écrêtage, les poids restent presque égaux jusqu'à la vingtième époque. Sans lui, la taille d'échantillon effective tombe bien en dessous de celle de la branche écrêtée, à environ la moitié du lot. La saturation explique cette valeur. Supposons que la nouvelle politique choisisse une action $a^*(s)$ avec certitude. Un échantillon en $s$ reçoit alors le poids $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ si son action était $a^*$, ce qui arrive avec probabilité $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$, et le poids zéro sinon. Le poids moyen vaut un et la moyenne du carré du poids vaut $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$, de sorte que, lorsque le lot grandit, $N_{\textrm{eff}}/n$ tend vers la moyenne harmonique de $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ sur les états visités. Pour une politique initiale quasi uniforme sur deux actions, cette moyenne vaut environ un demi. Pour le vérifier, nous avons besoin des probabilités de toutes les actions, et non de la seule action échantillonnée ; `action_probs` les renvoie sous forme de tableau NumPy, et le jumeau non entraîné `collector` joue le rôle de la politique de collecte.

<!--en:454a9610-->
`action_probs` évalue la politique via `d2l.forward_np` (:numref:`sec_utils`), la passe avant compilée qu'utilise déjà `act`.

<!--en:baf909fd-->
La politique non écrêtée est quasi déterministe, et la moyenne harmonique se situe à moins d'un dixième environ de la taille d'échantillon effective de la branche non écrêtée, légèrement en dessous parce que la politique n'est pas tout à fait déterministe. La taille d'échantillon effective mesure l'uniformité de la répartition des poids ; elle ignore les avantages ainsi que les états que visiterait la nouvelle politique, et vient donc compléter la divergence et la fraction écrêtée plutôt que les remplacer.

<!--en:45a39582-->
Enfin, un agent écrêté entraîné, agissant de façon gloutonne selon l'action la plus probable pour supprimer le bruit d'échantillonnage, doit maintenir le pendule en équilibre jusqu'à la limite de temps :

<!--en:dd9691d3-->
### Collecte vectorisée et mini-lots

<!--en:1f63cb11-->
Notre boucle joue des épisodes entiers dans un seul environnement et effectue des passages sur le lot complet. Les implémentations de production telles que `cleanrl/ppo.py` :cite:`Huang.Dossa.Ye.ea.2022` font avancer $N$ copies de l'environnement en parallèle sur un horizon fixe $T$, produisant un rectangle de $N\times T$ transitions, et tronquent au bord du rectangle tout épisode encore en cours. Au point de coupure, le critique fournit la valeur du futur non enregistré, selon le même amorçage que celui utilisé par la :numref:`sec_deeprl` à la limite de temps de CartPole. Collectons un tel rectangle avec l'agent entraîné, sur huit environnements pendant 32 pas :

<!--en:59b6352b-->
L'agent entraîné ne chute pas en 32 pas : les huit trajectoires se terminent donc toutes à la coupure, et leurs valeurs avoisinent $1/(1-\gamma)=100$, la valeur actualisée d'un équilibre maintenu indéfiniment. Sans cet amorçage, GAE traiterait chaque coupure comme une chute et attribuerait aux dernières actions qui la précèdent de forts avantages négatifs. Les environnements vectorisés de Gymnasium réinitialisent en outre d'eux-mêmes tout épisode terminé : le pas qui suit la fin d'un épisode renvoie la première observation d'un nouvel épisode avec une récompense nulle et ignore l'action fournie, si bien que les implémentations masquent ce pas dans le calcul des avantages et de la perte. Enfin, les codes de production découpent le rectangle mélangé en mini-lots et effectuent quelques époques dessus, typiquement quatre, de sorte que chaque rapport est vérifié quatre fois plutôt que vingt ; ces pas plus petits consomment moins de mémoire et ajoutent du bruit de gradient. L'exercice :exref:`ex_ppo-standard-recipe` construit cette boucle complète.

<!--en:51d036ab-->
La collecte vectorisée modifie également le coût d'un échantillon. Ce chapitre compte les pas d'environnement, car sur un bras robotique réel chaque pas compte. Or un simulateur physique tournant sur le GPU fait avancer simultanément des milliers de copies d'un robot :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`, si bien qu'un rectangle large de plusieurs milliers d'environnements arrive en une fraction de seconde, et le coût pertinent devient le temps réel d'exécution. PPO convient particulièrement à ce régime, car un très grand lot rend précise chacune de ses rares mises à jour. En tirant aléatoirement les paramètres physiques du simulateur afin que la politique se transfère à la machine réelle – pratique appelée *randomisation de domaine* (domain randomization) :cite:`Tobin.Fong.Ray.ea.2017` –, des robots à pattes apprennent à marcher en quelques minutes d'entraînement :cite:`Rudin.Hoeller.Reist.ea.2022`. C'est pourquoi PPO reste la méthode de référence dans ce domaine, même si les méthodes des sections suivantes nécessitent bien moins de pas. Celles-ci l'emportent lorsque les pas sont réels.

<!--en:d1d23f16-->
PPO permet à un agent d'effectuer plusieurs pas sur chaque lot et, sur CartPole, quatre époques atteignent le plafond en moitié moins de pas d'environnement qu'une seule. Son écrêtage limite l'amplitude du déplacement des probabilités d'actions à chaque pas, mais il borne le chemin, non la destination. L'entropie des exécutions écrêtées descend tout de même de $0.65$ à $0.25$ nat, car l'objectif demeure le retour augmenté d'un faible bonus d'entropie, dont l'optimum est quasi déterministe. La :numref:`sec_regularized` modifie au contraire l'objectif lui-même : elle maintient la politique proche d'une référence fixe, ce qui déplace l'optimum et non plus seulement le chemin suivi.

<!--en:30ac03ff-->
## Résumé

<!--en:b1def804-->
Un lot collecté sous la politique courante et comptant des milliers de pas d'environnement devrait alimenter plus d'un seul pas de gradient, mais des pas de même taille dans l'espace des paramètres peuvent modifier une politique dans des proportions très différentes. L'échantillonnage préférentiel évalue exactement une nouvelle politique sur d'anciennes données, au prix d'une variance qui croît exponentiellement avec la longueur de l'épisode ; ne conserver qu'un seul rapport par pas supprime cette croissance et évalue à la place les actions de la nouvelle politique aux états visités par l'ancienne. Le lemme de différence de performance montre que cette substitution est la seule erreur de l'objectif de substitution, et TRPO la borne en contraignant la divergence entre l'ancienne et la nouvelle distribution d'actions. PPO écrête plutôt la contribution de chaque échantillon à l'objectif dès que son rapport quitte une bande autour de un, ce qui permet de réutiliser chaque lot sur quelques époques : sur CartPole, quatre époques atteignent le plafond en moitié moins de pas d'environnement environ qu'une seule, et l'écrêtage empêche un grand taux d'apprentissage de faire s'effondrer la politique. La fraction écrêtée, la KL approchée, l'entropie et la taille d'échantillon effective des rapports indiquent jusqu'où chaque mise à jour a déplacé la politique.

<!--en:2294243a-->
## Exercices

<!--en:8b65e204-->
1. **Limites de pas pour un logit unique.** ● Reprenez la politique à deux actions $\pi_\theta(a{=}1) = \sigma(\theta)$ de la :numref:`fig_rl-policy-vs-parameter` et trois façons de borner une mise à jour $\theta \to \theta + \Delta$ : une région de confiance sur la divergence, l'écrêtage de PPO et un plafond sur $|\Delta|$.
    1. Développez $D_{\textrm{KL}}\big(\pi_\theta \Vert \pi_{\theta+\Delta}\big)$ au second ordre en $\Delta$ et montrez qu'elle vaut $\frac{1}{2}\sigma'(\theta)\,\Delta^2$. Calculez la divergence exacte des deux mises à jour de taille $\Delta = 2$ représentées sur la figure, à partir de $\theta = 0$ et de $\theta = 6$. Laquelle reste à l'intérieur d'une région de confiance de budget $\Delta_{\textrm{KL}} = 0.02$ ?
    1. Utilisez l'approximation du second ordre pour déterminer le plus grand $|\Delta|$ autorisé par cette région de confiance en $\theta = 0$ et en $\theta = 6$. En $\theta = 6$, calculez la divergence exacte des deux pas de cette amplitude, l'un dans chaque sens. Pourquoi l'approximation du second ordre y est-elle beaucoup moins précise qu'en $\theta = 0$ ?
    1. Laissez maintenant l'écrêtage de l':eqref:`eq_ppo_clip` avec $\epsilon_{\textrm{clip}} = 0.2$ limiter le pas, pour un échantillon d'avantage strictement positif. La mise à jour augmente la probabilité de l'action échantillonnée, de sorte que $\Delta > 0$ lorsque l'échantillon est $a = 1$ et $\Delta < 0$ lorsqu'il s'agit de $a = 2$. Déterminez le plus grand $|\Delta|$ sur lequel l'objectif écrêté continue de croître, pour chacune des deux actions en $\theta = 0$ et en $\theta = 6$.
    1. Laquelle des trois limites autorise de grands pas sur les paramètres là où la politique est peu sensible à $\theta$ et n'autorise que de petits pas là où elle y est sensible ? En $\theta = 6$, pour quelle action échantillonnée l'écrêtage est-il plus permissif que la région de confiance, et pour laquelle est-il plus strict ?
   :exlabel:`ex_ppo-step-limits`

<!--en:36fddde2-->
1. **Explosion du produit des rapports.** Une politique qui ignore l'état collecte des épisodes sous $\pi_{\theta_{\textrm{old}}}$ et ces données servent à évaluer $\pi_\theta$. Notons $W_T$ le rapport de trajectoire de l':eqref:`eq_traj_ratio` pour un épisode de $T$ pas.
    1. Montrez que $\mathbb{E}[W_T] = 1$ et $\textrm{Var}[W_T] = (1 + \chi^2)^T - 1$ sous l'ancienne politique, où $\chi^2 = \sum_a \big(\pi_\theta(a) - \pi_{\theta_{\textrm{old}}}(a)\big)^2 / \pi_{\theta_{\textrm{old}}}(a)$. Vérifiez la valeur $1.04^T - 1$ du texte pour $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ et $\pi_\theta = (0.6, 0.4)$.
    1. Lorsque le nombre $n$ d'épisodes grandit, la taille d'échantillon effective des poids $W_T$ tend vers $n / \mathbb{E}[W_T^2]$. Pour les deux politiques de la partie (a), pour quelle valeur de $n$ cette limite vaut-elle un lorsque $T = 200$ ? Simulez un lot comportant ce nombre d'épisodes (le nombre de pas avec $a = 1$ dans un épisode suit une loi binomiale) et calculez sa taille d'échantillon effective. Pourquoi ce lot affiche-t-il une taille d'échantillon effective bien supérieure à la limite théorique ? Laquelle des deux grandeurs décrit la variance de l'estimateur par échantillonnage préférentiel ?
    1. L'objectif de substitution par pas de l':eqref:`eq_surrogate` pondère chaque pas par un unique rapport $\rho_t$. Quelle est ici la variance de ce poids, et quelle approximation dans l':eqref:`eq_surrogate` la rend indépendante de $T$ ?
   :exlabel:`ex_ppo-exploding-product`

<!--en:2acf163f-->
1. **Ce qu'estiment les diagnostics.** ● Fixez un état $s$, tirez $a \sim \pi_{\theta_{\textrm{old}}}(\cdot \mid s)$ et posez $\rho = \pi_\theta(a \mid s) / \pi_{\theta_{\textrm{old}}}(a \mid s)$.
    1. La KL approchée de `ppo_epochs` fait la moyenne de $k_1 = -\log \rho$ sur le lot. Montrez que $\mathbb{E}[k_1] = D_{\textrm{KL}}\big(\pi_{\theta_{\textrm{old}}}(\cdot \mid s) \Vert \pi_\theta(\cdot \mid s)\big)$. Montrez ensuite que $k_3 = (\rho - 1) - \log \rho$ possède la même espérance et est positif ou nul pour tout échantillon. Développez ces deux estimateurs au second ordre en $\rho - 1$. Pourquoi $k_3$ présente-t-il une variance bien plus faible que $k_1$ lorsque la politique varie peu ? `cleanrl/ppo.py` enregistre les deux.
    1. L'exercice :exref:`ex_ppo-exploding-product`b utilise la limite $n / \mathbb{E}[w^2]$ de la taille d'échantillon effective de $n$ poids indépendants $w$ vérifiant $\mathbb{E}[w] = 1$. Établissez cette limite à l'aide de la loi des grands nombres. Montrez ensuite que $\mathbb{E}[\rho^2] = 1 + \chi^2$, de sorte que la taille d'échantillon effective des poids $\rho$ divisée par $n$ tend vers $1 / (1 + \chi^2)$, où

       $$\chi^2 = \sum_a \frac{\big(\pi_\theta(a \mid s) - \pi_{\theta_{\textrm{old}}}(a \mid s)\big)^2}{\pi_{\theta_{\textrm{old}}}(a \mid s)}.$$

       Montrez que $\chi^2 \approx 2 D_{\textrm{KL}}$ au second ordre par rapport à la variation de la politique.
    1. Lorsque les états sont tirés d'un lot, $\chi^2$ devient sa moyenne sur les états visités. Quelles valeurs de $\chi^2$ impliquent les deux fractions `ess[name][-1]` de la :numref:`subsec_ppo_diagnostics` ? Quelle KL approchée la relation du second ordre de la partie (b) prédit-elle pour chacune ? Comparez chaque prédiction à l'estimation $k_1$ calculée sur les mêmes rapports, `(-np.log(rhos[arm][-1])).mean()` pour chaque `arm`. Pour quel agent la relation du second ordre tombe-t-elle en défaut ? Outre l'amplitude du changement de politique, quelle hypothèse de la partie (b) violent des rapports mesurés sur le lot même qui a servi à entraîner la politique ?

   *Adapté de John Schulman, [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html), estimateurs $k_1$ et $k_3$.*
   :exlabel:`ex_ppo-diagnostics-estimate`

<!--en:19bf5cb7-->
1. [code] **Arrêt anticipé sur la divergence KL.** ● En complément de l'écrêtage, une implémentation peut cesser de réutiliser un lot dès que la politique s'est suffisamment déplacée. L'implémentation PPO de Spinning Up calcule la KL approchée avant chaque passage et interrompt les passages sur un lot dès qu'elle dépasse $1.5$ fois `target_kl`, fixé par défaut à $0.01$.
    1. Remplacez l'appel à `ppo_epochs` dans `train_ppo` par une boucle de passages uniques, `ppo_epochs(..., 1, ...)`, sur le modèle de la boucle collectant `rhos` à la :numref:`subsec_ppo_diagnostics`. Avant chaque passage, calculez la KL approchée à partir de `log_prob_np` et appliquez la règle d'arrêt. Enregistrez le nombre de passages effectués sur chaque lot.
    1. Exécutez la variante non écrêtée avec arrêt anticipé sur les huit graines de l'étude d'ablation. La règle d'arrêt suffit-elle à elle seule à empêcher l'effondrement ? Comment le nombre de passages par lot évolue-t-il au cours de l'entraînement ?
    1. Exécutez également la variante écrêtée avec arrêt anticipé. Lequel des deux mécanismes limite le déplacement de la politique sur un lot dans cette exécution ? Qu'indique cette réponse sur le fait de présenter l'écrêtage comme une région de confiance ?

   *Adapté de Joshua Achiam, [Spinning Up in Deep RL](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py), implémentation de PPO, arrêt anticipé sur `target_kl`.*

<!--en:9216e3f5-->
1. [code] **La recette standard.** ●● Construisez la boucle décrite à la :numref:`subsec_ppo_vectorized` : huit environnements dans un `gym.vector.SyncVectorEnv` avancés de 32 pas par mise à jour, calcul de GAE sur le rectangle $32 \times 8$ avec la valeur du critique à chaque coupure et masquage du pas de réinitialisation automatique, puis quatre époques sur le rectangle découpé en mini-lots mélangés de taille 64, chaque mini-lot effectuant un passage de `ppo_epochs` avec ses propres avantages centrés-réduits et un pas de `fit_value` vers la cible de $\lambda$-retour calculée avant les époques. Utilisez un taux d'apprentissage de $10^{-3}$ pour les deux réseaux.
    1. Entraînez trois graines et relevez le nombre de pas d'environnement nécessaires avant que les huit derniers épisodes terminés n'atteignent une moyenne d'au moins 475. Une implémentation correcte demande environ 45 000 pas, entre 35 000 et 55 000 sur la plupart des graines : davantage que la branche à quatre époques de l'expérience de réutilisation de la :numref:`subsec_ppo_reuse`, qui en demande environ 25 000.
    1. Portez le taux d'apprentissage du critique à $10^{-2}$, la valeur de notre boucle, tout en maintenant celui de l'acteur à $10^{-3}$. Une implémentation correcte atteint désormais 475 en environ 15 000 à 20 000 pas, soit moins que n'importe quelle branche de l'expérience de réutilisation. Quel réseau freinait l'exécution de la partie (a) ? Notre boucle aux deux mêmes taux, sans vectorisation ni mini-lots, demande environ 35 000 à 40 000 pas. Que changent ces courts rectangles quant à la fréquence de mise à jour de la politique par pas d'environnement ?
    1. Supprimez le masque sur le pas de réinitialisation automatique. L'entraînement parvient-il encore à apprendre ? Quelles transitions la version non masquée ajoute-t-elle aux cibles du critique, et pourquoi CartPole s'en aperçoit-il à peine ?
   :exlabel:`ex_ppo-standard-recipe`

<!--en:b65e1265-->
1. **La borne d'amélioration monotone.** ●● Cet exercice établit l':eqref:`eq_trpo_bound` par l'argument de couplage proposé par :citet:`Schulman.Levine.Abbeel.ea.2015`. Considérez une tâche à horizon infini avec $\gamma < 1$ et posez $\pi = \pi_{\theta_{\textrm{old}}}$, $\tilde{\pi} = \pi_\theta$, $A = A^{\textrm{old}}$ et $\bar{A}(s) = \sum_a \tilde{\pi}(a \mid s)\, A(s, a)$. Soit $\Delta_{\textrm{TV}} = \max_s D_{\textrm{TV}}\big(\pi(\cdot \mid s), \tilde{\pi}(\cdot \mid s)\big)$, où la distance en variation totale est définie par $D_{\textrm{TV}}(p, q) = \frac{1}{2} \sum_a |p(a) - q(a)|$.
    1. Montrez à partir de l':eqref:`eq_perf_diff` que $J(\theta) - J(\theta_{\textrm{old}}) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \tilde{\pi}}\big[\bar{A}(s_t)\big]$ et que l'objectif de substitution en population de l':eqref:`eq_pop_surrogate` s'écrit $\bar{L}(\theta) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \pi}\big[\bar{A}(s_t)\big]$, où $s_t \sim \pi$ désigne la distribution de l'état à l'instant $t$ sous $\pi$.
    1. Deux distributions à distance en variation totale $\Delta_{\textrm{TV}}$ peuvent être couplées : il existe une loi conjointe de $(a, \tilde{a})$ de marginales $\pi(\cdot \mid s)$ et $\tilde{\pi}(\cdot \mid s)$ sous laquelle $P(a \neq \tilde{a}) \leq \Delta_{\textrm{TV}}$ en tout état. Utilisez $\mathbb{E}_{a \sim \pi}[A(s, a)] = 0$ pour montrer que $|\bar{A}(s)| \leq 2\Delta_{\textrm{TV}} A_{\max}$.
    1. Faites évoluer les deux politiques depuis le même état initial avec des actions couplées à chaque pas, et notez $m_t$ le nombre de pas strictement antérieurs à $t$ auxquels les deux actions diffèrent. Sur l'événement $m_t = 0$, les deux trajectoires coïncident jusqu'à l'instant $t$. Montrez que

       $$\big|\mathbb{E}_{s_t \sim \tilde{\pi}}[\bar{A}(s_t)] - \mathbb{E}_{s_t \sim \pi}[\bar{A}(s_t)]\big| \leq 4\Delta_{\textrm{TV}} \big(1 - (1 - \Delta_{\textrm{TV}})^t\big) A_{\max}.$$
    1. Sommez sur $t$ pour obtenir

       $$\big|J(\theta) - J(\theta_{\textrm{old}}) - \bar{L}(\theta)\big| \leq \frac{4 \Delta_{\textrm{TV}}^2 \gamma A_{\max}}{(1-\gamma)^2},$$

       puis achevez la démonstration à l'aide de $D_{\textrm{TV}}^2 \leq D_{\textrm{KL}}$.
    1. Évaluez le coefficient $4\gamma / (1-\gamma)^2$ pour $\gamma = 0.99$. Utilisez la partie (b) pour montrer que $\bar{L}(\theta) \leq 2\Delta_{\textrm{TV}} A_{\max} / (1-\gamma)$. À l'aide de l'inégalité de Pinsker $D_{\textrm{KL}} \geq 2 D_{\textrm{TV}}^2$, montrez que la borne ne certifie une amélioration que si $\Delta_{\textrm{TV}} < (1-\gamma) / (4\gamma)$. Quelle valeur maximale $\bar{L}(\theta)$ peut-il alors atteindre pour un pas certifié, en unités de $A_{\max}$ ? Comparez cette limite sur $\Delta_{\textrm{TV}}$ à la variation totale $\sqrt{\Delta_{\textrm{KL}} / 2}$ qu'autorise l'inégalité de Pinsker en un état dont la divergence atteint le budget $\Delta_{\textrm{KL}} = 0.01$ utilisé par :citet:`Schulman.Levine.Abbeel.ea.2015` dans toutes leurs expériences.
   :exlabel:`ex_ppo-monotonic-bound`

<!--en:0d6f9602-->
1. [extended] **Construire TRPO pièce par pièce.** ●● Remplacez l'appel à `ppo_epochs` dans `train_ppo` par une mise à jour TRPO :cite:`Schulman.Levine.Abbeel.ea.2015` sur le problème sous contrainte de l':eqref:`eq_trpo_constraint` avec $\Delta_{\textrm{KL}} = 0.01$, en laissant le critique et les avantages inchangés. Traitez les paramètres de `ac.policy` comme un unique vecteur aplati, et figez les probabilités d'actions de la politique de collecte, `action_probs(ac, b.obs)`, en même temps que `logp_old`.
    1. Calculez le gradient $\mathbf{g}$ de l'objectif de substitution de l':eqref:`eq_surrogate` en $\theta_{\textrm{old}}$. Écrivez une fonction renvoyant le produit matrice de Fisher-vecteur $F\mathbf{v}$, c'est-à-dire la hessienne de la divergence moyenne aux états du lot en $\theta_{\textrm{old}}$ appliquée à $\mathbf{v}$, en dérivant une seconde fois le gradient de cette divergence. Vérifiez le résultat par différences finies sur le gradient.
    1. Résolvez approximativement $F\mathbf{x} = \mathbf{g}$ au moyen de dix itérations de gradient conjugué, et mettez le pas à l'échelle $\xi\mathbf{x}$ avec $\xi = \sqrt{2\Delta_{\textrm{KL}} / \mathbf{x}^\top F \mathbf{x}}$. Divisez $\xi$ par deux jusqu'à ce que la divergence moyenne mesurée soit au plus $\Delta_{\textrm{KL}}$ et que l'objectif de substitution ait augmenté.
    1. Entraînez trois graines et comparez-les aux exécutions écrêtées de la :numref:`subsec_ppo_ablation` : courbes d'apprentissage, divergence mesurée à chaque mise à jour et nombre de réductions de pas de moitié. Combien de calculs de gradient et de produits Fisher-vecteur chaque méthode dépense-t-elle par lot ?
    1. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` ont constaté que PPO et TRPO offrent des performances similaires lorsque leurs choix d'implémentation au niveau du code sont alignés. Ici, les deux méthodes partagent tous leurs choix hormis la mise à jour de la politique. Votre comparaison confirme-t-elle ce constat ?
   :exlabel:`ex_ppo-trpo`

<!--en:fe4caa17-->
[Discussions](https://d2l.discourse.group/t/36802)

<!--en:345d6ff1-->
Régions de confiance et optimisation proximale de politique<br>**distance entre paramètres et entre politiques · échantillonnage préférentiel · lemme de différence de performance · TRPO · écrêtage PPO · diagnostics par lot**

<!--en:ec0e327f-->
::: {.slide title="Pourquoi un seul pas de gradient gaspille un lot de 4000 pas"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:71c5dd2b-->
- **Information sous-exploitée :** des milliers de transitions recèlent bien plus de signal qu'un unique pas du premier ordre ne peut en absorber.

<!--en:e95315d2-->
- **Échec de la réutilisation naïve sur plusieurs époques :** dès que $\theta$ est mis à jour une seule fois, le lot provient d'une politique antérieure $\pi_{\theta_{\textrm{old}}}$, et répéter des passages sans garde-fou pousse les probabilités d'actions vers un effondrement irréversible.

<!--en:e789a251-->
::: {.slide title="La distance sur les paramètres ne contrôle pas la distance entre politiques"}

<!--en:b45158bc-->
[Géométrie de l'espace des politiques]{.kicker}

<!--en:a48e41d5-->
- Soit une politique de Bernoulli à 1 paramètre $\pi_\theta(a{=}1) = \sigma(\theta) = (1 + e^{-\theta})^{-1}$ soumise à deux pas égaux $\Delta \theta = 2$ (Achiam, 2017) :
  - En $\theta = 0$ (pente $\sigma'(0) = 0.25$) : $\pi(a{=}1)$ bondit de **$0.50 \to 0.88$**.
  - En $\theta = 6$ (pente $\sigma'(6) \approx 0.0025$) : $\pi(a{=}1)$ bouge à peine de **$0.9975 \to 0.9997$**.

<!--en:d03d0cca-->
- **Piège de la saturation :** en $\theta = 6$, le score $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(6) \approx 0.0025$ s'annule presque tandis que $a{=}2$ n'est tirée qu'une fois sur $400$ essais, piégeant les apprenants sous la politique courante.

<!--en:f1f35ab3-->
::: {.slide title="Changement de mesure : évaluer une nouvelle politique sur d'anciennes données"}

<!--en:bf736773-->
[Échantillonnage préférentiel]{.kicker}

<!--en:0f6c722b-->
- **Simplification de la dynamique :** la distribution initiale $\mu_0(s_0)$ et la dynamique de transition $P(s_{t+1} \mid s_t, a_t)$ s'éliminent complètement dans $P(\tau; \theta) / P(\tau; \theta_{\textrm{old}})$, ne laissant que $\prod_{t=0}^{T-1} \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}$.

<!--en:ba7282ef-->
::: {.slide title="Pourquoi les poids d'importance sur trajectoires entières explosent"}

<!--en:e2fdd1e5-->
[La malédiction de l'horizon]{.kicker}

<!--en:6108d254-->
- **Croissance exponentielle de la variance :** même lorsque chaque rapport par pas $\rho_t \in \{0.8, 1.2\}$ a une variance minuscule de $0.04$, le produit $W_T = \prod_{t=0}^{T-1} \rho_t$ a pour variance $\textrm{Var}(W_T) = 1.04^T - 1$.

<!--en:078fd999-->
- **Effondrement sur CartPole à 500 pas :** pour $T = 500$, $\textrm{Var}(W_T) = 3.3 \times 10^8$, de sorte qu'une seule trajectoire domine tout le lot ; PPO ne conserve donc que le rapport à un pas $\rho_t(\theta)$.

<!--en:4b090456-->
::: {.slide title="L'objectif de substitution par pas"}

<!--en:1c1ddd02-->
[Approximation locale]{.kicker}

<!--en:303a02e5-->
Pour éliminer la croissance exponentielle avec l'horizon, on écarte le produit historique $\rho_0 \cdots \rho_{t-1}$ (qui corrige la distribution d'états à l'instant $t$) pour ne conserver que le **rapport de probabilités à un pas** $\rho_t(\theta)$ :

<!--en:c7c17a58-->
- **Cohérence au premier ordre :** en $\theta = \theta_{\textrm{old}}$, chaque rapport vaut $\rho_t(\theta_{\textrm{old}}) = 1$ et $\nabla_\theta \rho_t(\theta_{\textrm{old}}) = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$, si bien que $\nabla_\theta \hat{L}(\theta_{\textrm{old}})$ coïncide avec le gradient de politique standard.

<!--en:fde2f17d-->
- **Ce qui a été omis :** l'objectif de substitution $\hat{L}(\theta)$ évalue les probabilités d'actions de la *nouvelle* politique selon la distribution de visite d'états de l'*ancienne* politique.

<!--en:927b6f28-->
::: {.slide title="Le lemme de différence de performance"}

<!--en:55053c6f-->
[Décomposition exacte du retour]{.kicker}

<!--en:f6625ee6-->
- **Démonstration par télescopage (Kakade et Langford, 2002) :** la somme $\gamma^t(r_t + \gamma V^{\textrm{old}}(s_{t+1}) - V^{\textrm{old}}(s_t))$ se télescope en $R(\tau) - V^{\textrm{old}}(s_0)$.

<!--en:a3f8a8c0-->
- **Erreur de substitution :** l'objectif de substitution en population $\bar{L}(\theta)$ remplace simplement l'occupation des états de la nouvelle politique $d^{\pi_\theta}_\gamma(s)$ par celle de l'ancienne $d^{\pi_{\theta_{\textrm{old}}}}_\gamma(s)$.

<!--en:6b9d9925-->
::: {.slide title="Amélioration monotone et bornes de région de confiance (TRPO)"}

<!--en:414a73ea-->
[De la théorie à TRPO]{.kicker}

<!--en:2b62a928-->
- **Borne de Kakade-Langford et Schulman :** l'écart entre l'amélioration réelle $J(\theta) - J(\theta_{\textrm{old}})$ et $\bar{L}(\theta)$ est borné par la divergence KL dans le pire des états :
  $$J(\theta) \ge J(\theta_{\textrm{old}}) + \bar{L}(\theta) - \frac{4\gamma A_{\max}}{(1-\gamma)^2} \max_s D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$$

<!--en:1db3b538-->
- **TRPO (Schulman et al., 2015) :** comme $4\gamma/(1-\gamma)^2 \approx 40{,}000$ pour $\gamma=0.99$ est trop conservateur, TRPO maximise $\hat{L}(\theta)$ sous une contrainte de KL moyenne $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}} = 0.01$ par gradient conjugué.

<!--en:85da90ea-->
::: {.slide title="PPO : écrêtage du premier ordre dans l'espace des rapports de politique"}

<!--en:8437012b-->
[Optimisation proximale de politique]{.kicker}

<!--en:7a48b182-->
- **PPO (Schulman et al., 2017)** remplace la contrainte du second ordre par produit matrice de Fisher-vecteur de TRPO par un objectif de substitution écrêté du premier ordre ($\epsilon_{\textrm{clip}} = 0.2$) :
  $$L^{\textrm{CLIP}}(\theta) = \frac{1}{N} \sum_{i,t} \min\Big(\rho_t^i \hat{A}_t^i,\ \textrm{clip}(\rho_t^i, 1-\epsilon_{\textrm{clip}}, 1+\epsilon_{\textrm{clip}})\hat{A}_t^i\Big)$$

<!--en:33e2322e-->
- **Borne inférieure pessimiste :** lorsque $\hat{A}_t > 0$, l'objectif devient plat au-dessus de $\rho_t = 1 + \epsilon_{\textrm{clip}}$ (gradient nul) ; lorsque $\hat{A}_t < 0$, il devient plat en dessous de $1 - \epsilon_{\textrm{clip}}$, supprimant toute incitation à pousser les rapports hors de $[0.8, 1.2]$.

<!--en:7676fd1e-->
::: {.slide title="Pourquoi les rapports sortent encore de la bande et rôle du bonus d'entropie"}

<!--en:9a67a6d8-->
[Nuances d'optimisation]{.kicker}

<!--en:0f5dba15-->
- **Couplage du réseau partagé et momentum :** les transitions non écrêtées d'un lot déplacent les poids partagés $\theta$ pour celles déjà écrêtées, et l'accumulateur du premier moment $m_t$ d'Adam poursuit sur son élan.

<!--en:9592a239-->
- **Pente du côté défavorable et bonus d'entropie (`0.01`) :** les échantillons franchissant le côté défavorable ($\rho < 0.8$ pour $\hat{A} > 0$) conservent leur pente de rappel, tandis que $+\beta_H H(\pi_\theta)$ maintient les probabilités éloignées de $0$ et de $1$.

<!--en:ff52c79f-->
::: {.slide title="Implémenter les objectifs de substitution écrêté et non écrêté"}

<!--en:8f069e89-->
[Primitives de code]{.kicker}

<!--en:3c0edbb7-->
On implémente à la fois l'objectif PPO écrêté et l'objectif pondéré par l'importance non écrêté ($\rho_t \hat{A}_t$) afin que l'étude d'ablation les compare dans des conditions identiques :

<!--en:512336f8-->
Dans la configuration CartPole (`ActorCritic.mlp(4, 2)` avec couches `tanh` à 64 unités et taux d'apprentissage Adam de $10^{-2}$), on utilise GAE avec $\gamma = 0.99$, $\lambda = 0.95$, `critic_steps = 20` et `num_epochs = 20` passages de l'acteur par lot de 8 épisodes.

<!--en:9c4b97ae-->
::: {.slide title="Mises à jour multi-époques de l'acteur et diagnostics en direct" layout="tight" only="pytorch"}

<!--en:44740089-->
[La boucle interne sur les époques]{.kicker}

<!--en:b1cd7fb1-->
Avant chacun des `num_epochs` passages sur le lot figé `(obs, act, adv, logp_old)`, `ppo_epochs` enregistre trois scalaires de diagnostic : la **fraction écrêtée**, la **KL approchée** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$ et l'**entropie de la politique** :

<!--en:a60b7773-->
::: {.slide title="Mises à jour multi-époques de l'acteur et diagnostics en direct (suite)" layout="tight" only="pytorch"}

<!--en:44740089-2-->
[La boucle interne sur les époques]{.kicker}

<!--en:1c76b3f2-->
Chaque passage met à jour l'acteur sur l'objectif de substitution écrêté moyen augmenté d'un bonus d'entropie et enregistre les trois diagnostics :

<!--en:4553b26a-->
::: {.slide title="Mises à jour multi-époques de l'acteur et diagnostics en direct" layout="tight" only="jax"}

<!--en:44740089-3-->
[La boucle interne sur les époques]{.kicker}

<!--en:b1cd7fb1-2-->
Avant chacun des `num_epochs` passages sur le lot figé `(obs, act, adv, logp_old)`, `ppo_epochs` enregistre trois scalaires de diagnostic : la **fraction écrêtée**, la **KL approchée** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$ et l'**entropie de la politique** :

<!--en:e0b13df8-->
::: {.slide title="Mises à jour multi-époques de l'acteur et diagnostics en direct (suite)" layout="tight" only="jax"}

<!--en:44740089-4-->
[La boucle interne sur les époques]{.kicker}

<!--en:9474d9b5-->
Un pas compilé renvoie les diagnostics mesurés avant la mise à jour ; `ppo_epochs` en exécute `num_epochs` sur le lot complété par remplissage :

<!--en:297fc889-->
::: {.slide title="La boucle d'entraînement complète de PPO"}

<!--en:36914a72-->
[Boucle externe]{.kicker}

<!--en:1b2e0418-->
Chaque itération externe collecte 8 épisodes, fige les avantages GAE centrés-réduits (évalués avec le critique avant réajustement) et les anciennes log-probabilités, réajuste le critique sur 20 pas vers le $\lambda$-retour, puis exécute `ppo_epochs` :

<!--en:a43b5020-->
::: {.slide title="La boucle d'entraînement complète de PPO (suite)"}

<!--en:36914a72-2-->
[Boucle externe]{.kicker}

<!--en:d03c6635-->
À chaque itération : dérouler les épisodes, figer avantages et anciennes log-probabilités, réajuster le critique, puis exécuter les époques de l'acteur :

<!--en:d603e5e5-->
::: {.slide title="La réutilisation du lot réduit de moitié les pas d'environnement requis"}

<!--en:a7187495-->
[Efficacité d'échantillonnage]{.kicker}

<!--en:5e025b69-->
- Sur 8 graines plafonnées à $50{,}000$ pas d'environnement, effectuer **4 époques** par lot atteint le plafond de retour ($475+$) en **$\sim 25{,}000$ pas**, soit deux fois moins de pas et de déroulements qu'avec 1 époque ($\ge 50{,}000$ pas).

<!--en:106c4043-->
- À 1 époque par lot, chaque rapport vaut $\rho_t = 1$ et l'écrêtage ne s'active jamais, réduisant PPO à un acteur-critique GAE.

<!--en:09d7116d-->
- Passer de 4 à 20 époques n'apporte qu'une accélération supplémentaire mineure tout en restant parfaitement stable sous écrêtage.

<!--en:d87320f1-->
::: {.slide title="Ablation : que se passe-t-il sans écrêtage à 20 époques ?"}

<!--en:a4b31f09-->
[L'ablation de l'écrêtage]{.kicker}

<!--en:68c49a63-->
- Au taux d'apprentissage de $10^{-2}$ et 20 époques par lot, **toutes les graines de PPO écrêté (8/8)** atteignent 500 et maintiennent la tâche au-dessus de 250.

<!--en:220b0d08-->
- **Sans écrêtage**, la répétition de passages sans garde-fou pousse la politique à la saturation : sur 64 graines, seule $\sim 1$ sur $20$ maintient la tâche et **la moitié finissent mortes** à un retour $\sim 9$ (poussant le chariot d'un seul côté jusqu'à la chute).

<!--en:55b34704-->
- Réduire de $10\times$ le taux d'apprentissage de l'acteur à $10^{-3}$ évite l'effondrement sans écrêtage mais ralentit la convergence de $24\text{k}$ à $\sim 40\text{k}$ pas.

<!--en:8c2d6e88-->
::: {.slide title="Surveiller PPO : fraction écrêtée et KL approchée"}

<!--en:c43d1777-->
[Diagnostics d'entraînement]{.kicker}

<!--en:0979ecb9-->
- Comme la perte de gradient de politique reste proche de zéro quelle que soit la performance, on surveille la **fraction écrêtée** et la **KL approchée** au fil des 20 époques d'un lot.

<!--en:8d528925-->
- À l'époque 1, $\rho_t = 1$ donc toutes deux valent $0$. En PPO écrêté, la fraction hors bande culmine vers les époques 5 à 6 ($\sim 8$ à $10\%$) puis **redescend de moitié** à l'époque 20.

<!--en:d4b5f38f-->
- **Pourquoi redescend-elle ?** Les échantillons qui franchissent la bande du côté *défavorable* ($\rho < 0.8$ pour $\hat{A} > 0$) conservent leur gradient non écrêté et sont ramenés vers l'intérieur.

<!--en:e23b8b0d-->
::: {.slide title="Décroissance de l'entropie : exécutions écrêtées et non écrêtées"}

<!--en:0c7bed25-->
[Diagnostics de saturation]{.kicker}

<!--en:f5886b19-->
- **Décisivité maîtrisée :** PPO écrêté réduit progressivement l'entropie de la politique de $0.65$ à $0.25\text{ nats}$ en 60 mises à jour à mesure qu'il maîtrise CartPole, freiné par le bonus `entropy_coef = 0.01`.

<!--en:18353dab-->
- **Saturation sans écrêtage :** sans écrêtage, l'entropie de la politique chute brutalement vers $0\text{ nats}$ à mesure que les passages répétés poussent les probabilités d'actions vers $0$ et $1$.

<!--en:6c5dc029-->
::: {.slide title="Effondrement des rapports et taille d'échantillon effective" layout="tight"}

<!--en:57b01190-->
[Diagnostics des poids d'importance]{.kicker}

<!--en:8d819336-->
- Après 20 passages sur le même lot initial, les rapports écrêtés restent groupés autour de $1.0$, tandis que les rapports non écrêtés s'accumulent près de $0$ et de $2 \approx 1/\pi_{\theta_{\textrm{old}}}(a^*)$.

<!--en:80d07de8-->
::: {.slide title="Effondrement des rapports et taille d'échantillon effective (suite)" layout="tight"}

<!--en:57b01190-2-->
[Diagnostics des poids d'importance]{.kicker}

<!--en:8470dad8-->
- **Taille d'échantillon effective ($N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$) :** PPO écrêté conserve **$N_{\textrm{eff}}/N \approx 96\%$ à $97\%$** du lot à l'époque 20, tandis que la saturation sans écrêtage réduit $N_{\textrm{eff}}/N$ de moitié environ ($\approx 47\%$ à $55\%$, près de la moyenne harmonique de $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$).

<!--en:134ff6d0-->
::: {.slide title="PPO en production : déroulements vectorisés et amorçage aux coupures"}

<!--en:5012f40d-->
[Architecture système]{.kicker}

<!--en:361bdcc6-->
Les implémentations de production (`cleanrl/ppo.py`) font avancer $N = 8$ environnements parallèles sur un horizon fixe $T = 32$ pour former un rectangle de déroulement $32 \times 8$, amorcent la valeur au bord et s'entraînent sur des mini-lots mélangés :

<!--en:58ff8598-->
**Deux pièges en production :** (1) les épisodes inachevés au pas $T$ doivent amorcer la valeur sur $\hat{V}(s_T) \approx 100$ plutôt que sur zéro ; (2) `SyncVectorEnv` de Gymnasium réinitialise automatiquement au pas *suivant* la terminaison, si bien que cette transition doit être masquée dans GAE.

<!--en:f1135f78-->
::: {.slide title="Vérification des acquis : seuils d'écrêtage et coupures de troncature"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:7c8d0c29-->
Tester l'intuition sur trois calculs concrets :

<!--en:ac454583-->
1. **Identité au premier passage :** à l'époque 1 d'un nouveau lot où les avantages $\hat{A}_t$ sont centrés à moyenne $0$ et réduits à variance unité, que valent $\rho_t(\theta_{\textrm{old}})$, $L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ et $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ ?

<!--en:9c0f1fc1-->
2. **Largeur relative de la bande :** avec $\epsilon_{\textrm{clip}} = 0.2$ et $\hat{A}_t > 0$, jusqu'à quelle nouvelle probabilité $\pi_\theta(a_t \mid s_t)$ l'objectif récompense-t-il l'augmentation d'une action ayant $\pi_{\theta_{\textrm{old}}} = 0.01$ par rapport à $\pi_{\theta_{\textrm{old}}} = 0.60$ ?

<!--en:5e9dcf88-->
3. **Oubli de l'amorçage à la coupure :** lors d'une coupure de déroulement à 32 pas où $\hat{V}(s_T) = 100$, $\gamma = 0.99$ et $\lambda = 0.95$, de combien l'avantage GAE chute-t-il si la coupure est masquée à tort comme terminale ($\hat{V}(s_T) = 0$) au pas $T-1$ et au pas $T-11$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:e21ea8be-->
1. Chaque $\rho_t = 1$, d'où $L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t = 0$ et $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ (exactement le gradient de politique à un pas).

<!--en:f86e7d3e-->
2. Jusqu'à $1.2 \times 0.01 = \mathbf{0.012}$ (gain absolu $+0.002$) pour l'action rare, contre $1.2 \times 0.60 = \mathbf{0.72}$ (gain $+0.12$) pour l'action fréquente.

<!--en:0ae2a3f8-->
3. Au pas $T-1$, il chute de $\gamma \hat{V}(s_T) = \mathbf{99}$ ; dix pas plus tôt ($T-11$), il chute de $(\gamma\lambda)^{10} \cdot 99 \approx \mathbf{54}$, pénalisant à tort de bonnes actions avant la coupure.

<!--en:96fd4c8a-->
::: {.slide title="Résumé : l'optimisation de politique de REINFORCE à PPO"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:a33fcd14-->
| Méthode | Réutilisation par lot | Mécanisme de contrainte du pas | Coût d'optimisation | Comportement sur CartPole (budget $50\text{k}$) |

<!--en:be83de85-->
| **Acteur-critique + GAE** | $1$ passage ($\rho_t = 1$) | Écrêtage optionnel de la norme du gradient | $1$ pas du premier ordre | Atteint $\sim 450$ vers $50{,}000$ pas |

<!--en:c3da831d-->
| **Rapport d'importance non écrêté** | $K$ passages sur $\rho_t \hat{A}_t$ | Aucun (rapport sans garde-fou) | $K$ pas du premier ordre | S'effondre à un retour $\sim 9$ pour $K=20, \eta=10^{-2}$ |

<!--en:fd3944ad-->
| **TRPO** | $1$ pas avec recherche linéaire | KL moyenne stricte $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}}$ | Gradient conjugué ($F\mathbf{x}=\mathbf{g}$) | Progrès monotone, calcul par mise à jour plus coûteux |

<!--en:7a4ebd2a-->
| **PPO écrêté** | $4$ à $20$ époques sur $L^{\textrm{CLIP}}$ | Écrêtage unilatéral du rapport $1 \pm \epsilon_{\textrm{clip}}$ | $K$ pas d'Adam du premier ordre | Résout CartPole ($475+$) en $\sim 25{,}000$ pas |
