<!--en:6e4c07ac-->
# Acteur-critique souple

<!--en:36dcbe6a-->
À la fin de la :numref:`sec_deeprl`, un réseau de politique avait appris à redresser un pendule et à le maintenir en équilibre, mais seulement au terme de quelques centaines de milliers de pas d'environnement. Chaque lot de 1600 pas alimentait une unique mise à jour avant d'être jeté. Dans un simulateur, de tels pas coûtent peu. Sur un bras robotique réel, il en va autrement : chaque pas prend du temps réel, use le matériel et risque d'endommager le système. Cette section cherche comment un agent peut apprendre ce même contrôleur en quelques milliers de pas seulement.

<!--en:bb369864-->
Deux idées déjà rencontrées apportent l'essentiel du gain. Le rejeu d'expériences, ce tampon de transitions passées sur lequel s'entraînait la :numref:`sec_dqn`, permet à chaque transition d'alimenter de nombreuses mises à jour au lieu d'une seule, pourvu qu'un critique sache apprendre à partir d'actions choisies par une politique antérieure. Le gradient trajectoriel (pathwise gradient) de la :numref:`sec_deeprl` déplace alors l'acteur en dérivant ce critique directement à travers l'action elle-même. DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016` associait ces deux ingrédients à un acteur déterministe et s'est révélé fragile, car un acteur qui gravit son critique gravit du même coup les erreurs du critique. TD3 :cite:`Fujimoto.vanHoof.Meger.2018` a rattaché une grande part de cette instabilité au biais de maximisation de la :numref:`subsec_dqn-max-bias` et a entraîné deux critiques en se fiant au plus bas des deux. L'acteur-critique souple (soft actor-critic, SAC) :cite:`Haarnoja.Zhou.Abbeel.ea.2018,Haarnoja.Zhou.Hartikainen.ea.2018` conserve ces deux correctifs et y ajoute une troisième idée : la récompense d'entropie de la :numref:`sec_regularized`. La politique étant rémunérée pour rester aléatoire, un acteur entraîné face à son propre critique continue d'explorer au lieu de s'effondrer sur l'action que le critique préfère à cet instant.

<!--en:7d62f33b-->
En une phrase, SAC ajoute l'entropie de la politique à la récompense, apprend hors politique la fonction de valeur correspondante à partir de transitions rejouées et met à jour l'acteur en dérivant le critique à travers sa propre action échantillonnée. Deux points réclament un soin particulier. Un couple moteur confiné à $[-2, 2]$ exige une politique bornée dotée d'une densité exacte, puisque le gradient traverse désormais l'action. En outre, le poids accordé à l'entropie doit s'adapter à l'échelle des récompenses, si bien que SAC l'apprend au lieu de le fixer. Nous établissons d'abord les étapes d'évaluation et d'amélioration de l'objectif régularisé en entropie, construisons et vérifions la politique bornée, assemblons la mise à jour complète, puis mesurons combien de pas le pendule requiert et jusqu'où les prédictions du critique sont fiables.

<!--en:37de964a-->
Le fil conducteur est l'environnement Pendulum de la :numref:`sec_deeprl`. Un pendule est suspendu à un pivot motorisé. L'agent observe $(\cos\vartheta, \sin\vartheta, \dot\vartheta)$, où $\vartheta$ mesure l'angle par rapport à la verticale haute, et applique un couple $u \in [-2, 2]$. Chaque pas coûte $\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,u^2$, de sorte qu'un pendule immobile pendant vers le bas, $\vartheta = \pi$, coûte $\pi^2 \approx 9.9$ par pas, davantage que dans toute autre position de repos. Un épisode dure 200 pas. Des couples uniformément aléatoires rapportent environ $-1{,}200$, tandis qu'un contrôleur qui redresse et stabilise le pendule obtient environ $-200$ ou mieux. Chaque exécution ci-dessous consomme au plus 20 000 pas d'environnement et chaque configuration est entraînée sur trois graines ; $c = 2$ désigne l'échelle maximale d'action. Les fourchettes de pas et les fréquences d'apparition rapportées d'une exécution à l'autre ont été vérifiées sur vingt exécutions par configuration.

<!--en:c4abc28d-->
## L'objectif d'entropie maximale

<!--en:b2c3e389-->
### L'entropie comme récompense

<!--en:24fb225a-->
La :numref:`sec_regularized` maintenait une politique proche d'une politique de référence fixe $\pi_{\textrm{ref}}$ en retranchant $\beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ de la récompense espérée, où $\beta > 0$ pondère la divergence face à la récompense. Lorsque la référence est uniforme sur $|\mathcal{A}|$ actions, $D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log|\mathcal{A}| - H(\pi)$, où $H(\pi) = -\mathbb{E}_{a \sim \pi}[\log \pi(a)]$ désigne l'entropie de la politique. La pénalité se réduit alors à un bonus d'entropie augmenté d'une constante qu'aucune politique ne peut modifier. Il en va de même sur l'intervalle continu de couples de Pendulum : la densité uniforme sur $[-2, 2]$ a pour entropie $\log 4 \approx 1.39$ nat, la plus grande parmi toutes les densités sur cet intervalle, et $\log 4$ y tient le rôle de $\log|\mathcal{A}|$. SAC applique ce bonus à chaque pas :

<!--en:fa8bfbc3-->
L'agent perçoit $\beta$ unités de récompense par nat d'entropie en chaque état visité, si bien que la *température* $\beta$ s'exprime en unités de récompense par nat. Nous conservons la lettre $\beta$ de la :numref:`sec_regularized`. Les articles originaux de SAC notent cette grandeur $\alpha$, qui désigne dans ce livre le pas d'apprentissage par différence temporelle.

<!--en:26d25071-->
Contrairement au bonus d'entropie facultatif ajouté à la perte de l'acteur dans la :numref:`sec_ppo`, ce terme fait ici partie intégrante de l'objectif. Il déplace l'optimum, et la meilleure politique demeure aléatoire partout où plusieurs actions se valent presque. Pour des actions continues, $H$ est une entropie différentielle, intégrale de $-\pi \log \pi$ par rapport à la mesure de Lebesgue, qui devient négative dès que la densité se concentre sur un intervalle de longueur inférieure à un. L'apprentissage par renforcement à entropie maximale est antérieur à l'apprentissage profond :cite:`Ziebart.Maas.Bagnell.ea.2008` ; SAC en est l'acteur-critique hors politique.

<!--en:70fa3051-->
Comme les autres méthodes de ce chapitre, SAC alterne deux types d'étapes, selon le schéma de l'itération sur les politiques généralisée (:numref:`fig_rl_gpi`) : l'évaluation rapproche les estimations de valeur de celles de la politique courante, et l'amélioration déplace la politique vers les actions favorisées par ces estimations. L'entropie modifie ces deux étapes. Un état muni de deux actions suffit à le voir avant même d'introduire le moindre réseau.

<!--en:73554caf-->
### Deux actions traitées à la main

<!--en:d8bf959d-->
Considérons un état unique offrant deux actions de valeurs $Q = (1, 0)$ et fixons $\beta = 0.5$. La :numref:`sec_regularized` a établi que l'optimum régularisé par divergence KL multiplie la référence par $e^{Q/\beta}$ avant de renormaliser, et que sa valeur vaut $\beta \log Z$. Avec une référence uniforme,

<!--en:a0892825-->
Ici, $\pi^\star = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$. Son entropie vaut $0.37$ nat et $\mathbb{E}_{\pi^\star}[Q] = 0.88$, de sorte que la valeur souple s'élève à $0.88 + 0.5 \cdot 0.37 = 1.06$, quantité égale à $0.5 \log(e^2 + 1)$. Cette valeur souple dépasse le maximum strict $1$ : la politique inclinée cède $0.12$ de valeur espérée mais gagne $0.18$ en bonus d'entropie. Un second constat est capital pour la suite. La quantité entre crochets $Q(a) - \beta \log \pi^\star(a)$ prend exactement la même valeur pour les deux actions : $1 + 0.5 \cdot 0.13$ et $0 + 0.5 \cdot 2.13$, soit $1.06$ dans les deux cas. À l'optimum, une seule action échantillonnée restitue donc la valeur souple sans aucune erreur. La cellule suivante compare $\pi^\star$ à la politique uniforme et à une politique quasi gloutonne :

<!--en:2d7e293c-->
La politique inclinée atteint $\beta \log Z = 1.063$, tandis que les deux autres restent en deçà, à $1.018$ pour la politique quasi gloutonne et $0.847$ pour la politique uniforme. Sous ces dernières, l'expression entre crochets diffère d'une action à l'autre – d'une unité entière pour la politique uniforme –, si bien qu'une unique action tirée au hasard ne fournit qu'une estimation bruitée de leur valeur souple. Ce n'est qu'à l'optimum que cette estimation devient exacte.

<!--en:bcbbe7ee-->
### Évaluation de politique souple

<!--en:50a48faf-->
La valeur souple d'un état comptabilise l'entropie recueillie en cet état en sus des récompenses futures : $V^\pi(s) = \mathbb{E}_{a \sim \pi}\big[Q^\pi(s, a) - \beta \log \pi(a \mid s)\big]$, où $Q^\pi(s, a)$ intègre les bonus d'entropie de tous les états ultérieurs mais non celui de $s$ lui-même. Le critique de la :numref:`sec_actorcritic` effectuait une régression sur la cible à un pas $r + \gamma V(s')$, réduite à $r$ en un état terminal. Le critique de SAC apprenant directement $Q$, il doit exprimer la valeur de l'état suivant à l'aide de $Q$, ce que fournit l'identité précédente évaluée sur une unique action échantillonnée. Notons $Q_{w^-}$ une copie évoluant lentement du critique $Q_w$, c'est-à-dire le réseau cible de la :numref:`sec_dqn`, qui évite que la cible de régression ne se déplace à chaque mise à jour. La cible s'écrit

<!--en:b9a64894-->
L'unique terme nouveau, $-\beta \log \pi_\theta(\tilde{a}' \mid s')$, représente le bonus d'entropie en $s'$, estimé à travers l'action qui vient d'être tirée. La transition $(s, a, r, s')$ est extraite du tampon de rejeu, mais $\tilde{a}'$ est tirée à neuf selon la politique courante, puisque $V^\pi$ est une espérance sous la politique en cours d'évaluation. Le tampon fournit ce qui s'est produit ; la politique indique ce qu'elle ferait ensuite.

<!--en:496c6d05-->
Un seul tirage estimant sans biais la valeur souple de la politique courante, cette étape réalise bien une évaluation de politique souple. Il ne s'agit pas de la mise à jour en log-sum-exp de la :numref:`sec_regularized`, qui calcule la valeur de l'optimum incliné. Les deux ne coïncident que lorsque la politique courante est déjà cet optimum, là où l'expression entre crochets est constante sur toutes les actions, comme dans l'exemple à deux actions. L'évaluation souple n'étant rien d'autre qu'une évaluation de politique ordinaire pour une récompense augmentée du bonus d'entropie, l'argument de contraction de la :numref:`sec_valueiter` s'applique directement : chaque application de l'opérateur d'évaluation contracte la plus grande erreur d'un facteur $\gamma$, et son itération converge vers $Q^\pi$. L'argument requiert que les récompenses augmentées soient bornées, donc que les entropies le soient tout autant que les récompenses. C'est automatique pour un ensemble fini d'actions, ainsi que pour des politiques continues dont la densité demeure bornée, ce que nous supposerons.

<!--en:e534471b-->
### Amélioration de politique souple

<!--en:c738412e-->
L'étape d'amélioration découle elle aussi de la :numref:`sec_regularized`, qui a établi que l'objectif régularisé de toute politique s'écarte de la valeur optimale d'une divergence KL :

<!--en:76e2ad1a-->
où $\pi^\star \propto \pi_{\textrm{ref}}\, e^{r/\beta}$ désigne l'optimum incliné. En remplaçant $r$ par $Q(s, \cdot)$ avec une référence uniforme, maximiser $\mathbb{E}_\pi[Q] + \beta H(\pi)$ en un état équivaut exactement à minimiser $D_{\textrm{KL}}\big(\pi \Vert e^{Q/\beta}/Z\big)$, puisque les deux expressions ne diffèrent que de $\beta \log Z$, indépendant de $\pi$. Comme une famille paramétrique de politiques neuronales ne peut généralement pas représenter exactement la loi inclinée, SAC rapproche la politique de l'élément de sa famille le plus proche au sens de cette divergence : c'est la *projection par KL inverse*. Dans ce sens, la divergence pénalise lourdement toute masse placée là où $e^{Q/\beta}$ est faible, de sorte qu'en présence de deux modes séparés de la loi inclinée, une gaussienne se verrouille sur l'un des deux pics au lieu de s'étaler entre eux (:numref:`subsec_kl_direction`). En écrivant l'action comme une fonction différentiable d'un bruit auxiliaire, on obtient la perte de l'acteur

<!--en:ae6c4e07-->
avec $z \sim \mathcal{N}(0, I)$ et des états tirés du tampon de rejeu $\mathcal{D}$. Cette perte est l'opposé de la valeur souple évaluée en une action fraîchement échantillonnée : la diminuer accroît donc conjointement la valeur prédite par le critique et l'entropie ; la compression $c \tanh$, qui maintient l'action dans son intervalle admissible, fait l'objet de la sous-section suivante. Son gradient est le gradient trajectoriel de la :numref:`sec_deeprl`. Pour une action gaussienne $a = \mu + \sigma z$, ce gradient s'écrit $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}[Q'(\mu + \sigma z)]$ : il dérive à travers l'action au lieu de pondérer une fonction de score et, sur l'exemple de cette section, sa variance à un échantillon valait $1.0$, contre $21.75$ pour l'estimateur par fonction de score. Il exige un critique différentiable par rapport à l'action. Lorsque les actions sont discrètes, on calcule plutôt l'espérance exactement en sommant sur les actions.

<!--en:0e967b2c-->
Si la maximisation en chaque état était exacte, l'étape d'amélioration élèverait la valeur souple en tout état.

<!--en:d1c07b76-->
**Proposition.** Supposons les récompenses et les entropies bornées, et soit $\Pi$ une famille contenant $\pi_{\textrm{old}}$ et permettant de choisir indépendamment la politique en chaque état, à l'image d'une représentation tabulaire. Si $\pi_{\textrm{new}}(\cdot \mid s)$ maximise $\mathbb{E}_{a \sim \pi}\big[ Q^{\pi_{\textrm{old}}}(s, a) \big] + \beta H(\pi(\cdot \mid s))$ sur $\Pi$ en tout état $s$, alors $V^{\pi_{\textrm{new}}} \geq V^{\pi_{\textrm{old}}}$ partout.

<!--en:df01ce48-->
**Démonstration.** Notons $H_t$ l'entropie de $\pi_{\textrm{new}}$ en $s_t$. Comme $\pi_{\textrm{old}} \in \Pi$, l'optimalité en $s_0 = s$, suivie de la relation $Q^{\pi_{\textrm{old}}}(s, a) = r(s, a) + \gamma\, \mathbb{E}[V^{\pi_{\textrm{old}}}(s_1)]$, donne

<!--en:481a4431-->
En appliquant la même inégalité à $V^{\pi_{\textrm{old}}}(s_1)$, puis à $V^{\pi_{\textrm{old}}}(s_2)$, et ainsi de suite $n$ fois, on obtient $V^{\pi_{\textrm{old}}}(s) \leq \mathbb{E}_{\pi_{\textrm{new}}}\big[ \sum_{t < n} \gamma^t (r_t + \beta H_t) \big] + \gamma^n\, \mathbb{E}\big[V^{\pi_{\textrm{old}}}(s_n)\big]$. Les valeurs étant bornées, le dernier terme tend vers zéro lorsque $n \to \infty$, tandis que la somme converge vers $V^{\pi_{\textrm{new}}}(s)$. $\blacksquare$

<!--en:700227f8-->
SAC n'effectue qu'un seul pas de gradient sur chaque perte pendant que le critique continue d'apprendre : la proposition décrit donc l'algorithme idéalisé exact plutôt que la boucle approchée exécutée en pratique ; :citet:`Haarnoja.Zhou.Abbeel.ea.2018` en donnent la démonstration complète dans leur annexe B.

<!--en:757e46a5-->
## La politique gaussienne comprimée

<!--en:45adbc80-->
### Écrêtage et gradient trajectoriel

<!--en:32bbb7d0-->
La politique gaussienne de la :numref:`sec_deeprl` tirait un couple non borné et laissait l'environnement l'écrêter à $[-2, 2]$. Cela ne posait aucun problème à l'estimateur par fonction de score, qui ne dérive jamais à travers l'action. L'estimateur trajectoriel de SAC le fait, et l'écrêtage engendre alors deux problèmes. Hors de l'intervalle, la dérivée de l'écrêtage est nulle, si bien qu'un échantillon au-delà d'une borne ne transmet aucun gradient à l'acteur, même dans les états où le couple limite est la meilleure action. De plus, l'écrêtage reporte toute la probabilité excédant chaque borne sur la borne elle-même, de sorte que la loi écrêtée n'y admet aucune densité et que $\log \pi$ dans l':eqref:`eq_sac_target` et dans l':eqref:`eq_sac_actor` n'est pas défini. Une loi bornée obtenue par une transformation lisse et inversible d'une gaussienne lève ces deux difficultés. La :numref:`fig_rl_clip_vs_tanh` compare l'écrêtage à la transformation que nous emploierons, $2 \tanh u$.

<!--en:2c4fc1ea-->
![Écrêtage et compression d'un échantillon gaussien $u$ sur $[-2, 2]$. (a) L'écrêtage a une pente nulle au-delà des bornes, si bien qu'un échantillon dans cette zone ne donne aucun gradient à l'acteur ; $2 \tanh u$ a une pente strictement positive partout. (b) Pour $u \sim \mathcal{N}(0.7, 0.8^2)$, l'écrêtage reporte la probabilité excédant la borne supérieure, environ $0.05$, sur l'unique action $a = 2$, où la loi écrêtée n'admet pas de densité ; la compression fournit une densité sur tout l'intervalle.](../img/mdl-rl-clip-vs-tanh.svg)

<!--en:53ca4a82-->
### Le changement de variable par tangente hyperbolique

<!--en:b8dfebb7-->
Tirons $u \sim \mathcal{N}\big(\mu_\theta(s), \sigma_\theta(s)^2\big)$ et comprimons-le en posant $a = c \tanh u$. La transformation étant lisse et strictement croissante, un court intervalle autour de $u$ et son image autour de $a$ portent la même probabilité, et l'image est plus courte d'un facteur $da/du = c\,(1 - \tanh^2 u)$. La densité de $a$ s'obtient donc en divisant la densité gaussienne par ce facteur, coordonnée par coordonnée :

<!--en:ea588970-->
Chaque terme de la somme corrige la log-densité gaussienne de la compression subie par une coordonnée. La :numref:`fig_rl_squashed_density` illustre cet effet pour une moyenne et une dispersion données. Près de $a = 2$, la compression concentre toute la queue supérieure de $u$ dans un court intervalle d'actions, ce qui y relève la densité. Sans ce terme correctif, l'expression ignore cette compression et son intégrale vaut $1.13$ au lieu de $1$.

<!--en:155bcc5f-->
![La gaussienne comprimée. (a) Densité de $u \sim \mathcal{N}(0.7, 0.8^2)$. (b) Densité de l'action $a = 2\tanh u$. Avec le terme jacobien de l':eqref:`eq_tanh_logdet`, la densité est d'intégrale égale à 1 et remonte près de $a = 2$, où la compression resserre la queue supérieure de $u$ sur un court intervalle. Sans ce terme, l'expression se réduit à la densité gaussienne évaluée en $\operatorname{arctanh}(a/2)$, dont l'intégrale vaut 1,13 et qui manque cette accumulation.](../img/mdl-rl-squashed-density.svg)

<!--en:2ace714b-->
Le terme $\log c$ ne modifie pas le gradient de l'acteur, mais il décale chaque log-densité – et par là l'entropie rapportée ainsi que le terme $\beta \log \pi$ de la cible – de $\log 2 \approx 0.69$ nat. Nous le conservons afin que les entropies rapportées soient bien celles de la véritable loi des couples.

<!--en:be13197f-->
Le réseau de politique reprend le module `GaussianHead` de la :numref:`sec_deeprl`. Un *tronc* extrait des caractéristiques, une couche linéaire les projette vers la moyenne $\mu_\theta(s)$, et, avec `state_std=True`, une seconde couche linéaire produit $\log \sigma_\theta(s)$, borné par écrêtage à $[-5, 2]$. SAC a besoin d'une dispersion dépendant de l'état, car son bonus d'entropie est versé en chaque état : un pendule en équilibre au sommet exige une politique étroite, tandis qu'un pendule en phase d'élan peut s'accommoder d'une politique large, et un unique $\sigma$ partagé ne saurait offrir les deux. Pour le tronc, nous employons deux couches ReLU de 64 unités – l'architecture des critiques ci-dessous – au lieu de l'unique couche tanh de la :numref:`sec_deeprl` ; les implémentations publiées de SAC adoptent cette même architecture avec 256 unités. Ce bornage n'est jamais saturé dans nos expériences, où $\log \sigma$ demeure au-dessus d'environ $-3.5$, et sa suppression n'en change pas l'issue. Nous le gardons par sécurité : il maintient $\sigma$ à distance de zéro afin que $\log\pi$ dans la cible ne puisse pas exploser sous l'effet d'un effondrement de la dispersion. Il ne borne toutefois pas l'entropie de l'action comprimée, qu'une moyenne poussée loin dans la zone de saturation continue d'abaisser. Les implémentations courantes bornent cet intervalle à $[-20, 2]$.

<!--en:2f3ebfc4-->
`SquashedGaussianPolicy` encapsule cette tête. `sample` tire $u = \mu + \sigma z$ et renvoie l'action comprimée accompagnée de sa log-probabilité, toutes deux différentiables pour le calcul des pertes. `log_prob_u` évalue l':eqref:`eq_tanh_logdet` directement à partir de l'échantillon pré-compression $u$ conservé par l'échantillonneur, de sorte qu'aucune tangente hyperbolique réciproque n'intervient sur le chemin différentiable. `act` tire une action NumPy destinée à l'environnement, `act_logp` renvoie une telle action avec sa log-probabilité pour les mesures de fin de section, et toutes deux prélèvent leur échantillon $u$ via `_draw` ; `act_greedy` renvoie la moyenne comprimée $c \tanh \mu_\theta(s)$. La classe est enregistrée dans la bibliothèque car la section suivante la réutilise.

<!--en:579c1fce-->
`_draw`, que partagent `act` et `act_logp`, ainsi que `act_greedy` exécutent la tête via `d2l.forward_np`, qui compile une unique passe avant par réseau et lit les paramètres courants à chaque appel (:numref:`sec_utils`), de sorte qu'agir état par état n'impose aucune recompilation après une mise à jour.

<!--en:908645f6-->
Au sein de `log_prob_u`, le terme gaussien et le terme jacobien sont sommés sur les coordonnées de l'action avant toute moyenne sur le lot. Sommer l'un et moyenner l'autre donne le bon résultat pour l'unique coordonnée de Pendulum, mais un résultat erroné dès que l'espace d'actions est de dimension supérieure.

<!--en:95dc4a84-->
### Un log-déterminant numériquement stable

<!--en:9703249c-->
La forme directe `log(1 - tanh(u)**2)` soustrait deux nombres presque égaux dès que $\tanh u$ s'approche de $1$, et échoue lorsque le format float32 arrondit $\tanh u$ exactement à $1$. Comme $1 - \tanh^2 u = 4 e^{-2u} / (1 + e^{-2u})^2$, le passage au logarithme donne

<!--en:98ad3da1-->
identité valable pour tout $u$ et exempte de toute soustraction de nombres proches ; c'est elle qu'utilise `log_prob_u`. Le calcul en float32 ci-dessous compare la forme directe, une variante protégée courante qui ajoute $10^{-6}$, et la forme stable :

<!--en:afe5bd16-->
La forme directe s'écarte déjà légèrement en $u = 8$, où le format float32 ne conserve plus que quelques chiffres significatifs pour $1 - \tanh^2 u$, et vaut $-\infty$ à partir de $u = 10$. La garde évite l'infini, mais surestime la valeur de plus d'un nat en $u = 8$ et plafonne à $\log 10^{-6} = -13.8155$ à partir de $u = 10$, cessant ainsi d'enregistrer toute saturation supplémentaire. L'entropie rapportée et le terme d'entropie de l':eqref:`eq_sac_actor` deviennent alors faux alors même que la courbe de retour semble normale.

<!--en:6d8cd9de-->
La normalisation offre une seconde vérification indépendante du changement de variable. Nous évaluons la densité sur une grille fine d'actions, inversons la compression sur cette grille et intégrons l':eqref:`eq_tanh_logdet` par la méthode des trapèzes, avec et sans le terme jacobien :

<!--en:1354c8cb-->
Avec la correction, l'intégrale de la densité vaut $1.000000$ dans les deux configurations ; sans elle, les intégrales valent $1.65$ et $1.13$. Sur Pendulum, cette erreur modifierait à peine le retour tout en faussant chaque entropie rapportée, et ce test la détecte sans le moindre entraînement. La grille s'arrête à $10^{-6}$ de $\pm c$, où $\operatorname{arctanh}$ est infini, raison pour laquelle la vérification emploie une valeur modérée de $\sigma$.

<!--en:cb93618d-->
## L'algorithme

<!--en:359b81a7-->
### Critiques jumeaux et cibles de Polyak

<!--en:8afdde55-->
Le maximum d'estimations bruitées souffre d'un biais positif (:numref:`subsec_dqn-max-bias`) : deux estimations indépendantes d'une même valeur, chacune entachée d'un bruit centré d'écart-type $\sigma$, ont un maximum qui dépasse la vraie valeur d'environ $0.56\sigma$ en moyenne. Un acteur qui remonte le gradient de son critique reproduit ce phénomène en continu : il se déplace vers les actions dont le critique surestime fortuitement la valeur, et l'amorçage propage cette erreur dans la cible suivante. À la suite de TD3, SAC entraîne deux critiques $Q_{w_1}$ et $Q_{w_2}$ à partir d'initialisations distinctes et retient leur minimum ponctuel dans la cible,

<!--en:a1d4078b-->
ainsi que dans la perte de l'acteur de l':eqref:`eq_sac_actor`, où $\min_j Q_{w_j}$ remplace $Q_w$. Les deux critiques effectuent leur régression sur cette même cible $y$. Là où ils divergent, le minimum retient le plus bas des deux et constitue donc une estimation délibérément pessimiste. Nous mesurons en fin de section ce que coûte ce pessimisme et ce qu'il évite.

<!--en:f3f753b7-->
Chaque critique possède une copie cible $w_j^-$, comme dans DQN, mais cette copie n'est pas écrasée tous les 250 pas d'environnement comme dans la :numref:`sec_dqn`. Après chaque mise à jour, elle progresse d'une petite fraction $\nu$ vers les poids en ligne :

<!--en:aa298a67-->
Ce *moyennage de Polyak* est une moyenne mobile exponentielle de demi-vie $\ln 2/\nu \approx 139$ mises à jour, si bien que la cible de régression dérive lentement au lieu de rester figée avant de sauter brusquement. Seuls les critiques possèdent des copies cibles. L'action $\tilde{a}'$ figurant dans la cible provient de la politique courante, et la cible n'a besoin d'aucun lissage supplémentaire de cette action, car une politique stochastique moyenne déjà ses propres cibles sur toute sa dispersion. La :numref:`fig_rl_sac_update` montre comment s'articulent les éléments d'une mise à jour.

<!--en:81184639-->
![Une mise à jour de SAC. Ligne du haut : la cible souple $y$, calculée par les critiques cibles sur une action fraîche $\tilde a'$ tirée de l'acteur courant en $s'$ (le minimum des deux, diminué de $\beta \log \pi_\theta(\tilde a' \mid s')$). Ligne du milieu : les critiques ajustent $Q_{w_j}(s, a)$ sur $y$. Ligne du bas : la perte de l'acteur remonte jusqu'à l'acteur à travers les critiques et l'action fraîche $\tilde a$ (en rouge, le gradient trajectoriel), tandis que la température dispose de sa propre perte sur la même log-probabilité ; la flèche orange en tirets représente la mise à jour de Polyak, seule arête qui écrit dans les critiques cibles.](../img/mdl-rl-sac-update.svg)

<!--en:85cdf46e-->
### Température automatique

<!--en:ab4f4804-->
Un coefficient $\beta$ fixe impose un taux de change entre récompense et entropie, et le bon taux dépend des unités de la récompense. Multiplier chaque récompense par $10$ produit exactement le même effet sur la politique optimale que diviser $\beta$ par $10$ (exercice :exref:`ex_sac-quadratic-critic`), de sorte qu'une température réglée pour une tâche devient inadaptée à cette même tâche exprimée dans d'autres unités. Le second article de SAC :cite:`Haarnoja.Zhou.Hartikainen.ea.2018` fixe plutôt l'entropie : il recherche la meilleure politique dont l'entropie aux états visités est au moins égale à une cible $\bar H$,

<!--en:32564c77-->
et traite $\beta$ comme le multiplicateur de Lagrange associé à cette contrainte. Le choix usuel est $\bar H = -\dim \mathcal{A}$, soit ici $-1$ nat. Ce multiplicateur est appris par descente de gradient sur

<!--en:4ae23dac-->
dont la dérivée par rapport à $\log\beta$ vaut $\hat H - \bar H$, soit l'excès de l'entropie estimée sur le lot $\hat H = -\mathbb{E}[\log \pi_\theta]$ par rapport à la cible. Un pas abaisse donc $\beta$ tant que la politique est plus aléatoire que la cible – ce qui rend l'abandon d'aléa moins coûteux – et relève $\beta$ lorsqu'elle l'est moins. Nous apprenons $\log\beta$ afin que $\beta$ reste strictement positif, en partant de $\beta = 1$, valeur par défaut des implémentations courantes, avec Adam au même taux d'apprentissage que les réseaux, $3 \times 10^{-4}$. Comme Adam déplace un paramètre d'environ son taux d'apprentissage par pas tant que le gradient garde le même signe, $\log \beta$ décroît d'environ $3 \times 10^{-4}$ par mise à jour tant que l'entropie dépasse la cible. Après 6000 mises à jour, cela prédit $\beta \approx e^{-1.8} \approx 0.17$, valeur que nous confronterons à la trajectoire mesurée.

<!--en:47b7e476-->
Le premier article de SAC entraînait déjà deux critiques, conjointement avec un réseau distinct dédié à la valeur d'état. L'algorithme construit ici se passe de réseau de valeur d'état et apprend sa température, conformément au second article ; c'est la version retenue par les implémentations courantes.

<!--en:a22f4fb4-->
### Le pas de mise à jour et la boucle d'entraînement

<!--en:279d12c3-->
Le tampon de rejeu de la :numref:`sec_dqn`, `d2l.ReplayBuffer`, conserve les transitions $(s, a, r, s', \textrm{term})$ dans des tableaux préalloués. `add` enregistre une transition et écrase la plus ancienne une fois le tampon plein, tandis que `sample` tire uniformément un lot et le renvoie sous forme de `d2l.Batch`. Sa colonne d'actions contient des entiers. `ReplayBufferC` élargit cette colonne à des vecteurs flottants sans rien changer d'autre. Tout comme la politique, cette classe est enregistrée car la section suivante la réutilise.

<!--en:a3f33be1-->
SAC apprend hors politique sans rapports d'importance. La cible des critiques de l':eqref:`eq_sac_target_twin` ne dépend pas de la politique ayant collecté la transition, puisque l'action suivante est tirée à neuf, et la perte de l'acteur tire elle aussi ses propres actions. Le rejeu modifie néanmoins la loi des états sur lesquels les pertes sont moyennées, les états du tampon ayant été visités par d'anciennes politiques, et aucun rapport de probabilités d'actions ne corrige cet écart.

<!--en:deb748b4-->
Le conteneur `ActorCritic` de la :numref:`sec_deeprl`, qui associe une politique à un unique réseau de valeur d'état et à son optimiseur, ne convient pas à SAC, qui comporte des critiques état-action, leurs copies cibles et une température. `SoftActorCritic` regroupe l'acteur, une liste de critiques et une liste de copies cibles, $\log\beta$, ainsi qu'un optimiseur Adam distinct pour l'acteur, pour les critiques et pour $\log\beta$. Avec `beta=None`, la température est apprise à partir de $\beta = 1$ ; un nombre la fige. `beta` renvoie la température sous forme de tableau scalaire. `min_q` évalue le minimum sur une liste de critiques – ceux en ligne par défaut – et `q_np` fait de même sur des entrées NumPy pour les mesures finales.

<!--en:d213fd0f-->
`make_critic` construit un critique, réseau qui associe un scalaire à la concaténation de l'état et de l'action à travers deux couches ReLU de 64 unités. `make_sac` assemble un agent dont les copies cibles sont initialisées à l'identique de leurs critiques.

<!--en:3f9f2d09-->
Une mise à jour suit le schéma de la :numref:`fig_rl_sac_update`, et trois fonctions en expriment les pertes. `soft_target` calcule la cible de l':eqref:`eq_sac_target_twin` sur une action fraîche issue de la politique courante ; il s'agit d'une donnée fixe pour la régression, qu'aucun gradient ne traverse. `critic_loss` ajuste chaque critique sur cette cible commune, et `actor_loss` évalue l':eqref:`eq_sac_actor` à l'aide du minimum des critiques en une action fraîche reparamétrée ; elle renvoie également les log-probabilités, que réutilise la perte de la température.

<!--en:604d6f23-->
`sac_step` exécute la mise à jour. Les critiques effectuent un pas sur `critic_loss`, puis l'acteur effectue un pas sur `actor_loss`. Si l'agent apprend $\beta$, la température effectue un pas sur $J(\beta)$ à partir des log-probabilités de l'acteur. Enfin, les critiques cibles progressent d'un facteur $\nu$, nommé `polyak` dans le code. La fonction renvoie la moyenne sur le lot de $\log\pi_\theta$, dont l'opposé estime l'entropie de la politique, en la laissant sur l'accélérateur afin que la boucle d'entraînement n'attende pas la fin de chaque mise à jour.

<!--en:d9cbc8cc-->
`descend` effectue un pas d'optimiseur sur une perte ; `lerp_` déplace chaque poids cible d'une fraction `polyak` vers celui de son critique.

<!--en:7fdf2c2a-->
`sac_step` étant compilée avec `nnx.jit`, elle reçoit directement les tableaux du lot et une clé aléatoire plutôt qu'un `d2l.Batch`. `nnx.grad` dérive chaque perte par rapport à son premier argument, les critiques ou l'acteur ; la cible `y` entre dans la perte des critiques comme simple donnée. La forme du lot restant invariante, le pas n'est compilé qu'une seule fois. `optax.incremental_update` calcule la moyenne de Polyak entre les paramètres de chaque critique et ceux de sa copie.

<!--en:20dedf9d-->
`train_sac` entraîne un agent sur Pendulum. Les `warmup` premiers pas appliquent des couples uniformément aléatoires ; l'acteur prend ensuite le relais, et chaque pas d'environnement est suivi de `utd` mises à jour. Ce *ratio mises à jour / données* (update-to-data ratio) mesure le nombre de pas de gradient effectués par pas d'environnement. La boucle enregistre `terminated`, et non `truncated`. Comme Pendulum ne possède pas d'état terminal et que ses épisodes ne s'achèvent qu'à la limite de temps de 200 pas, l'indicateur stocké vaut toujours zéro et le critique amorce la valeur par-delà la coupure, comme l'exige une limite d'horizon (:numref:`sec_deeprl`). À la fin de chaque épisode, la boucle produit le nombre de pas écoulés, le retour de l'épisode, la moyenne de $-\log\pi_\theta$ sur les mises à jour de l'épisode en guise d'estimation de l'entropie, ainsi que la valeur courante de $\beta$. Le ratio de mise à jour et le tampon sont passés en arguments afin que toutes les expériences ci-dessous partagent cette même boucle, qui reprend la boucle hors politique de `train_dqn` de la :numref:`sec_dqn` avec des actions continues. `make_update` lie `sac_step` à l'agent et convertit un `d2l.Batch` échantillonné en tableaux. Elle initialise également la graine du bruit d'échantillonnage de l'exécution, de sorte qu'une exécution donne le même résultat qu'elle soit lancée isolément ou à la suite d'autres.

<!--en:90b2f004-->
`nnx.cached_partial` lie une seule fois l'agent au pas compilé, évitant à la boucle de parcourir les modules de l'agent à chaque appel.

<!--en:3f3d8ba7-->
`run_arm` entraîne une configuration sur plusieurs graines et conserve les agents en vue des mesures ultérieures. Son tampon garde l'intégralité des transitions d'une exécution. Nous commençons par deux configurations dotées de critiques jumeaux et d'une température apprise : une mise à jour par pas d'environnement durant 20 000 pas, et dix mises à jour par pas durant 4000 pas.

<!--en:9e1dbd17-->
## Efficacité d'échantillonnage et calibration

<!--en:f439845f-->
### Retour en fonction des pas d'environnement

<!--en:e83ebda9-->
La figure trace le retour de chaque épisode, moyenné sur les cinq derniers épisodes, en fonction du nombre de pas d'environnement, le seuil $-200$ repérant le niveau d'un contrôleur qui redresse et stabilise le pendule. `crossings` indique, pour chaque graine d'une configuration, le premier pas auquel la moyenne glissante sur cinq épisodes atteint ce seuil, déterminé par `d2l.steps_to` de la :numref:`sec_actorcritic` ; `inf` signalerait une exécution qui n'y parvient jamais.

<!--en:cd024928-->
À raison d'une mise à jour par pas d'environnement, chaque graine franchit $-200$ au bout d'environ cinq à onze mille pas d'environnement. Sur cette même tâche, REINFORCE muni d'une ligne de base apprise ne franchissait ce seuil qu'après quelques centaines de milliers de pas (:numref:`sec_deeprl`), soit un à deux ordres de grandeur de plus. Trois changements expliquent cet écart. Le rejeu permet à chaque pas d'environnement d'alimenter un pas de gradient, là où REINFORCE consommait 1600 pas pour une seule mise à jour. La cible amorcée permet au critique d'apprendre à partir de transitions individuelles plutôt que de retours complets. Enfin, le gradient trajectoriel transmet directement à l'acteur ce que sait le critique de la variation de la valeur avec le couple.

<!--en:f5188bbd-->
Avant de monter, les courbes commencent par creuser. Les épisodes effectués sous les couples aléatoires d'échauffement rapportent environ $-1{,}200$ ; dès que l'acteur prend le relais, les retours chutent vers $-1{,}600$ entre 1500 et 3000 pas – pire que le hasard – avant de remonter. Deux comportements pourraient coûter aussi cher : l'acteur pourrait faire tournoyer le pendule et payer le coût de vitesse, ou le maintenir immobile tout en bas et subir le coût angulaire maximal. Pour les départager, nous mesurons l'effet d'une politique sur le pendule : `behavior` exécute dix épisodes et rapporte le retour moyen, la moyenne de $\cos\vartheta$ – qui vaut $-1$ en bas et $1$ au sommet – ainsi que la vitesse moyenne $|\dot\vartheta|$. Trois contrôleurs fixes servent de repères : un couple nul, un contrôleur de rotation continue qui pousse toujours dans le sens du mouvement avec un couple $2\,\mathrm{sign}(\dot\vartheta)$, et un contrôleur d'amortissement $-2\tanh(2\dot\vartheta)$ qui s'oppose à tout mouvement.

<!--en:235802e8-->
Nous les comparons à l'acteur de chaque graine après 2000 pas, au cœur du creux, ainsi qu'à un agent entraîné. Chaque exécution initialisant sa propre graine, réentraîner une graine sur 2000 pas retrace exactement le début de sa trajectoire ci-dessus. Nous évaluons l'action moyenne de l'acteur $c \tanh \mu_\theta(s)$ :

<!--en:26768077-->
Après 2000 pas, chaque acteur maintient le pendule près du point bas, avec $\cos\vartheta$ voisin de $-0.9$, et presque immobile, à une vitesse d'environ un radian par seconde ou moins. Il se comporte comme le contrôleur d'amortissement, qui obtient le pire score des trois repères, tandis que l'agent entraîné maintient le pendule près du sommet. Le contrôleur de rotation continue obtient un retour comparable par un mouvement tout autre, rapide et avec $\cos\vartheta$ proche de zéro, qu'aucun acteur ne présente. Ainsi, l'acteur apprend d'abord à amortir l'oscillation, ce qui laisse le pendule pendre dans sa position la plus coûteuse, et n'apprend que plus tard à lui injecter de l'énergie pour le redresser. Sur l'ensemble des vingt exécutions, l'action moyenne de l'acteur à 2000 pas retenait le pendule en bas de la même manière. Une explication plausible, que nous n'avons pas testée séparément, est qu'un critique encore jeune n'a propagé les coûts que sur quelques pas d'avance : à si court terme, seuls les coûts de vitesse et de couple varient avec l'action, si bien que l'amortissement paraît optimal.

<!--en:bba4361e-->
La seconde courbe effectue dix mises à jour par pas d'environnement. Elle franchit $-200$ après 2400 à 4000 pas d'environnement, contre 5400 à 11 200 à une mise à jour par pas, soit environ 2,5 fois moins. Son creux survient plus tôt, vers 1200 pas, et se résorbe dès 1600 pas. Les pas d'environnement économisés se paient en calcul : jusqu'au franchissement, le ratio élevé effectue environ trois fois plus de pas de gradient, et l'exécution complète de 4000 pas en totalise 30 000, soit environ 1,6 fois les 19 000 de l'exécution de 20 000 pas. Un ratio de mise à jour plus élevé échange du calcul contre de l'interaction, exactement le compromis recherché pour un bras robotique. En deçà de 2400 pas, il ne reste guère à gagner par cette voie, puisque les 1000 premiers pas sont aléatoires et qu'une moyenne sur cinq épisodes ne peut atteindre $-200$ avant le pas 2000. Sur des tâches plus difficiles, cet échange se heurte à deux limites. La première est la surestimation étudiée plus loin. La seconde est un *biais de primauté* (primacy bias) : un réseau mis à jour de très nombreuses fois sur ses toutes premières transitions s'y ajuste si étroitement qu'il apprend mal à partir des données ultérieures, et réinitialiser périodiquement les réseaux tout en conservant le tampon constitue un remède classique :cite:`Nikishin.Schwarzer.DOro.ea.2022`.

<!--en:0698b6c4-->
### Entropie et température

<!--en:7fd7d762-->
Pour observer l'effet de la température apprise, nous la comparons à une température fixe $\beta = 0.2$, valeur retenue par de nombreuses implémentations, sur trois nouvelles exécutions à une mise à jour par pas d'environnement :

<!--en:0ea71f26-->
La température fixe franchit $-200$ dans la même plage de pas que la température apprise, sans qu'aucune des deux ne prenne systématiquement l'avantage. Les estimations d'entropie des deux configurations, rapportées à la cible de $-1$ nat, sont les suivantes :

<!--en:abf9f08e-->
Avec la température apprise, l'entropie descend régulièrement depuis plus d'un nat jusqu'à la cible et s'y maintient à partir d'environ 15 000 pas. À la température fixe $\beta = 0.2$, elle plonge de quelques dixièmes de nat sous zéro pendant l'apprentissage de l'élan avant de remonter. Une fois le pendule en équilibre, le critique est presque plat autour du meilleur couple, si bien que la dispersion coûte peu de valeur : pour un critique quadratique en l'action de courbure $h$, la meilleure gaussienne a pour variance $\beta/h$ (exercice :exref:`ex_sac-quadratic-critic`), et un critique plus plat autorise une politique plus large. À 20 000 pas, cette remontée se poursuit encore, de sorte que l'entropie finale à température fixe dépend du moment où l'on arrête l'exécution. La température des deux configurations, en échelle logarithmique, évolue ainsi :

<!--en:a9884e84-->
Jusqu'à environ 10 000 pas, le paramètre appris $\beta$ décroît depuis $1$ selon une droite en échelle logarithmique : c'est le pas d'Adam d'environ un taux d'apprentissage par mise à jour, effectué tant que l'entropie dépasse sa cible. Il avoisine $0.2$ lorsque les exécutions franchissent $-200$, non loin de la prédiction de $0.17$ après 6000 mises à jour. Dès que l'entropie rejoint la cible, la baisse ralentit et $\beta$ termine à quelques centièmes. En abaissant $\beta$ à mesure que le critique s'aplatit, la température apprise supprime le creux et le rebond de l'entropie, sans modifier la vitesse d'apprentissage sur le pendule.

<!--en:77760a16-->
Les retours d'entraînement proviennent de la politique stochastique, puisque l'entropie fait partie de ce qu'elle maximise. Nous évaluons également l'action moyenne $c\tanh\mu_\theta(s)$ de chaque agent entraîné, à raison de vingt épisodes chacun :

<!--en:03df6812-->
L'action moyenne de chaque agent rapporte entre environ $-120$ et $-190$, et échantillonner selon la politique modifie ce retour d'au plus une dizaine de points. La dispersion apprise dépendant de l'état maintient donc l'aléa de la politique pour un coût négligeable en retour.

<!--en:45c7d4a9-->
### Calibration du critique

<!--en:0ed24a86-->
L'acteur gravissant son critique, les erreurs du critique deviennent celles de l'acteur. Pour vérifier si le minimum de deux critiques remplit bien son rôle, nous comparons la prédiction au premier état d'un épisode à ce que la politique recueille effectivement ensuite. Pour chaque agent, nous exécutons vingt épisodes stochastiques et relevons $\min_j Q_{w_j}(s_0, a_0)$ en regard du retour souple actualisé réalisé, $r_0 + \sum_{t \geq 1} \gamma^t \big(r_t - \beta \log \pi_\theta(a_t \mid s_t)\big)$, qui est la grandeur prédite par un critique souple. Le retour réalisé comptabilise en outre $-\beta \log \pi_\theta(a_0 \mid s_0)$, dont la moyenne vaut $\beta$ fois l'entropie en $s_0$, soit moins de $0.1$ en valeur absolue pour ces agents. Il s'arrête au pas 200, alors que le critique amorce par-delà la limite d'horizon et prédit un retour à horizon infini ; la queue manquante vaut $\gamma^{200} \approx 0.13$ fois la valeur au pas 200, qui est quasi nulle pour un pendule en équilibre.

<!--en:adcf44e8-->
Pour disposer d'un critique dépourvu de minimum, nous entraînons des agents à critique unique à raison de dix mises à jour par pas d'environnement, le régime où les critiques jumeaux ci-dessus apprenaient le plus vite :

<!--en:4fb1bc40-->
À ce ratio, le critique unique atteint $-200$ dans la même plage de pas que les critiques jumeaux : le retour ne permet donc pas de les départager. La calibration, en revanche, le fait :

<!--en:c817f4b7-->
Le minimum des deux critiques se situe sous le retour réalisé sur presque toutes les exécutions, et au plus quelques points au-dessus sur les autres. Le critique unique prédit davantage que le minimum des critiques jumeaux sur chaque exécution, et davantage que le retour réalisé sur la plupart d'entre elles. Sur vingt exécutions par configuration, ces signes se sont maintenus tels qu'indiqués, tandis que l'amplitude des écarts variait de plusieurs dizaines de points d'une exécution à l'autre. Le minimum empêche donc bien la surestimation qu'accuse ici un critique unique, au prix d'une légère sous-estimation ; sur Pendulum, ni l'une ni l'autre ne modifie le retour final. Savoir si un ratio de mise à jour plus élevé aggrave la surestimation d'un critique unique fait l'objet de l'exercice :exref:`ex_sac-update-ratio`.

<!--en:229aaa71-->
Le contrôle du pendule s'apprend désormais en quelques milliers de pas d'environnement, et un ratio de mise à jour plus élevé permet d'échanger du calcul contre davantage encore de sobriété en interactions. Chaque transition n'enseigne toutefois au critique qu'un seul nombre – la cible d'une régression – et, même à dix mises à jour par pas, le redressement exigeait quelques milliers de transitions. Or quiconque a poussé une balançoire quelquefois sait prédire où elle ira à l'instant suivant. La :numref:`sec_model_based` examine si un agent qui apprend la physique du pendule à partir de ses transitions peut planifier son redressement en quelques centaines de pas seulement.

<!--en:30ac03ff-->
## Résumé

<!--en:3d809c0c-->
SAC maximise conjointement la récompense et l'entropie au moyen d'un acteur-critique hors politique. L'évaluation de politique souple ajoute $-\beta \log \pi$ à la cible d'amorçage du critique, et l'amélioration de politique souple déplace l'acteur vers la projection par KL inverse de $e^{Q/\beta}$ grâce à un gradient trajectoriel traversant le critique. Une compression par tangente hyperbolique maintient les actions bornées, et sa log-densité requiert le terme de changement de variable évalué sous une forme numériquement stable. Des critiques jumeaux associés à des copies moyennées à la Polyak préservent le critique de la surestimation, tandis qu'une température apprise maintient l'entropie à une valeur cible au lieu de figer un taux de change entre récompense et entropie. Sur Pendulum, SAC redresse le pendule en cinq à onze mille pas d'environnement environ à raison d'une mise à jour par pas, et en trois mille environ à dix mises à jour par pas, soit un à deux ordres de grandeur de moins que REINFORCE.

<!--en:2294243a-->
## Exercices

<!--en:06619925-->
1. **Entropie dans la cible.** Le terme $-\beta \log \pi_\theta$ dans
   l':eqref:`eq_sac_target` amène le critique à valoriser l'entropie recueillie
   aux états ultérieurs, alors que le bonus d'entropie de la :numref:`sec_ppo`
   n'agit que dans la perte de l'acteur. Considérez un état initial $s_0$ offrant
   deux actions, L et R, toutes deux de récompense $0$. L'action L mène à un
   état $s_L$ disposant d'une unique action admissible, et l'action R mène à un
   état $s_R$ disposant de $n$ actions admissibles. Toute action en $s_L$ comme
   en $s_R$ procure une récompense $0$ et met fin à l'épisode.
    1. Sous l':eqref:`eq_maxent_objective`, calculez les valeurs souples
       optimales de $s_L$ et de $s_R$ ainsi que la probabilité optimale de jouer
       R en $s_0$. Évaluez cette probabilité pour $n = 10$ et $\gamma = 0.99$.
       Comment dépend-elle de $\beta$ ?
    1. Supposons que la cible du critique omette $-\beta \log \pi_\theta$ tandis
       que la perte de l'acteur conserve $\beta \log \pi_\theta$. Vers quelle
       probabilité de jouer R l'acteur converge-t-il, et quel objectif cette
       variante optimise-t-elle ?
    1. La pénalité KL de la :numref:`sec_regularized` par rapport à une
       référence uniforme sur les actions disponibles en chaque état est égale
       au bonus d'entropie à une constante près. Reprenez la question a avec
       cette pénalité. Pourquoi cette constante modifie-t-elle ici la politique
       optimale, et pourquoi ne la modifie-t-elle pas sur Pendulum ?
   :exlabel:`ex_sac-entropy-in-target`

<!--en:35f1fb9f-->
1. [code] **Critique quadratique.** Au voisinage de sa meilleure action $a^\star$,
   supposons le critique quadratique par rapport à une action unidimensionnelle,
   $Q(s, a) = Q(s, a^\star) - \frac{h}{2} (a - a^\star)^2$ de courbure $h > 0$,
   et prenons pour politique la gaussienne non comprimée
   $\mathcal{N}(\mu, \sigma^2)$.
    1. Maximisez $\mathbb{E}_{a \sim \pi}[Q(s, a)] + \beta H(\pi)$ par rapport à
       $\mu$ et $\sigma$. Montrez que l'optimum est atteint par la loi inclinée
       $e^{Q(s, \cdot)/\beta}/Z$, de sorte que la projection par KL inverse de
       la :numref:`subsec_sac-soft-improvement` est exacte pour cette famille.
    1. Montrez que la politique optimale cède
       $Q(s, a^\star) - \mathbb{E}_{a \sim \pi}[Q(s, a)] = \beta/2$ quelle que
       soit la courbure $h$.
    1. L'exercice :exref:`ex_regularized-identifiability`c de la
       :numref:`sec_regularized` a montré, pour une décision unique, que
       changer l'échelle de la récompense produit le même effet que diviser le
       coefficient KL par ce même facteur. Montrez que, dans tout MDP,
       multiplier chaque récompense par $k > 0$ conduit à la même politique
       optimale sous l':eqref:`eq_maxent_objective` que diviser $\beta$ par $k$.
       Pourquoi un $\beta$ fixe doit-il être réglé à nouveau lorsque les unités
       de la récompense changent ?
    1. Faites tendre $\beta \to 0$. Que devient $\sigma$ ? En $\beta = 0$ et
       $\sigma_\theta = 0$, la perte de l':eqref:`eq_sac_actor` se réduit à
       $-Q_w\big(s, c \tanh \mu_\theta(s)\big)$, perte de l'acteur déterministe
       de DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016`. D'où doit alors provenir
       l'exploration d'un tel agent ? Quel lien cette limite entretient-elle
       avec le problème :exref:`ex_deep-rl-gaussian-score`b de la
       :numref:`sec_deeprl` ?
    1. Multipliez chaque récompense par $10$ avant son entrée dans le tampon,
       conservez le retour d'épisode rapporté sans changement d'échelle, puis
       entraînez une graine avec la valeur fixe $\beta = 0.2$ et une autre avec
       la température apprise. À l'aide de la question c, prédisez comment
       l'entropie de la première exécution et la valeur finale de $\beta$ dans
       la seconde se comparent aux exécutions de la
       :numref:`subsec_sac-entropy`, puis vérifiez-le expérimentalement.
       :citet:`Haarnoja.Zhou.Abbeel.ea.2018` illustrent la sensibilité de SAC à
       température fixe face à l'échelle des récompenses dans leur figure 3(b).
   :exlabel:`ex_sac-quadratic-critic`

<!--en:71252ca2-->
1. [code] **Entropie de la politique comprimée.** Soit
   $u \sim \mathcal{N}(\mu, \sigma^2)$ et $a = c \tanh u$ avec $c = 2$, comme
   dans `SquashedGaussianPolicy`.
    1. Utilisez l':eqref:`eq_tanh_logdet` pour montrer que

       $$H(\pi) = \tfrac{1}{2} \log(2 \pi e \sigma^2) + \mathbb{E}_u\big[\log(1 - \tanh^2 u)\big] + \log c.$$

       En $\mu = 0$, quel terme croît avec $\sigma$, et lequel décroît ?
    1. Évaluez $H$ en $\mu = 0$ pour $\sigma \in \{0.1, 0.3, 1, 3\}$ sous forme
       d'espérance sur $u$, par Monte-Carlo à l'aide de `log_prob_u` ou par
       quadrature en $u$. Au voisinage de quel $\sigma$ l'entropie $H$
       atteint-elle son maximum ? Comparez ce maximum à $\log 2c$, entropie de
       la loi uniforme sur $[-c, c]$ qu'aucune densité sur cet intervalle ne
       dépasse.
    1. Construisez une instance fraîchement initialisée de
       `SquashedGaussianPolicy` pour Pendulum. Estimez son entropie par
       Monte-Carlo avec `sample`, en moyennant sur $1{,}000$ états visités sous
       des couples uniformément aléatoires comme lors de l'échauffement de
       `train_sac`. À quel point cette estimation s'approche-t-elle de la valeur
       obtenue à la question b en $\mu = 0$ et $\sigma = 1$ ? Quelles sorties du
       réseau nouvellement initialisé sur ces états expliquent l'écart éventuel ?
       Si la perte de l'acteur ne conservait que son terme $\beta \log \pi_\theta$,
       vers quelle valeur tendrait la trajectoire d'entropie de la
       :numref:`subsec_sac-entropy` ?

    *Adapté du cours CS 285 de Berkeley,
    [Assignment 3](https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw3.pdf),
    section 3.3.*
   :exlabel:`ex_sac-squashed-entropy`

<!--en:59171369-->
1. **Apprentissage hors politique sans rapports d'importance.** Le tampon de
   `train_sac` conserve toutes les transitions d'une exécution, y compris les
   $1{,}000$ actions d'échauffement uniformément aléatoires, tandis que
   l':eqref:`eq_sac_target` et l':eqref:`eq_sac_actor` tirent des actions
   fraîches selon la politique courante.
    1. Une variante de `sac_step` remplace $\tilde{a}'$ par l'action que la
       politique de collecte a réellement exécutée au pas suivant, en $s'$. La
       valeur de quelle politique le critique estime-t-il alors, et que mesure
       le terme $-\beta \log \pi_\theta(a' \mid s')$ évalué en une telle action ?
       Quel rapport d'importance corrigerait la cible, et pourquoi ne peut-il
       pas être calculé à partir de ce tampon ?
    1. Les deux pertes prennent leur moyenne sur des états tirés du tampon
       plutôt que de la politique courante. La proposition de la
       :numref:`subsec_sac-soft-improvement` améliore la politique en chaque
       état. Pourquoi la pondération des états n'importe-t-elle pas pour une
       maximisation exacte état par état ? Pourquoi importe-t-elle pour un
       réseau acteur de capacité limitée ?
   :exlabel:`ex_sac-off-policy-without-ratios`

<!--en:e771d181-->
1. [code] **Force de rappel du jacobien.** ● Dans la perte de l'acteur de
   l':eqref:`eq_sac_actor`, le terme $\beta \log \pi_\theta$ contient
   $-\beta \log(1 - \tanh^2 u)$ pour chaque coordonnée d'action, avec
   $u = \mu_\theta(s) + \sigma_\theta(s) z$.
    1. À l'aide de l':eqref:`eq_tanh_logdet_stable`, montrez que ce terme
       apporte $2 \beta \tanh(u)\, \partial u / \partial \theta$ au gradient de
       la perte. Dans quel sens déplace-t-il $u$, et quelle intensité maximale
       cette poussée peut-elle atteindre ?
    1. Par différenciation automatique en float32, évaluez la dérivée par
       rapport à $u$ de la forme stable et de l'expression protégée
       `log(1 - tanh(u)**2 + 1e-6)` pour $u \in \{3, 5, 7, 10, 20\}$, puis
       comparez-les toutes deux à $-2 \tanh u$. Au-delà de quel $|u|$ un acteur
       entraîné avec l'expression protégée perd-il la force de rappel de la
       question a ?
    1. Supprimez `logdet` de `log_prob_u`. Montrez que le terme d'entropie
       restant fait varier la perte au taux $-\beta/\sigma$ par unité de
       $\sigma$ et ne dépend pas de $\mu$. Pourquoi le terme du critique dans la
       perte ne peut-il plus retenir $\sigma$ une fois que $u$ sature ? Quelle
       entropie la courbe rapporte-t-elle si $\sigma$ atteint la borne $e^2$, et
       comment cette valeur se compare-t-elle au majorant du problème
       :exref:`ex_sac-squashed-entropy`b ?
    1. Réentraînez une graine avec ce terme supprimé. Relevez la courbe de
       retour, la trajectoire d'entropie et la vérification par quadrature de
       `squashed_logp` appliquée à la densité modifiée. Lesquelles de ces trois
       mesures révèlent l'erreur ?
   :exlabel:`ex_sac-jacobian-force`

<!--en:8fd00e6d-->
1. [code] **Ratio de mise à jour.** Les exécutions de la
   :numref:`subsec_sac-sample-efficiency` effectuaient une et dix mises à jour
   par pas d'environnement.
    1. Entraînez trois graines avec `utd=20` sur 3000 pas d'environnement, avec
       critiques jumeaux puis avec critique unique. Le franchissement du seuil
       intervient-il plus tôt qu'à dix mises à jour par pas ? Recommencez avec
       `warmup=200`.
    1. Évaluez les agents de la question a avec `calibration`. L'écart du
       critique unique s'accroît-il en passant de dix à vingt mises à jour par
       pas ? Le minimum des critiques jumeaux reste-t-il inférieur ou égal au
       retour réalisé ?
    1. Comptez les pas de gradient effectués par chaque exécution avant de
       franchir $-200$, à une, dix et vingt mises à jour par pas. Qu'échange un
       ratio plus élevé contre des pas d'environnement, et qu'est-ce qui limite
       la portée de cet échange ?
   :exlabel:`ex_sac-update-ratio`

<!--en:be9a20d9-->
1. [extended] **Acteur-critique souple discret.** ● Lorsque l'ensemble d'actions
   est fini, le réseau de politique produit les probabilités
   $\pi_\theta(\cdot \mid s)$ via un softmax, et chaque critique produit une
   valeur par action, à l'image du réseau Q de la :numref:`sec_dqn`
   :cite:`Christodoulou.2019`.
    1. Écrivez la cible du critique et la perte de l'acteur en calculant
       exactement les espérances sur $\tilde{a}'$ et $\tilde{a}$ par sommation
       sur les actions. Quelles parties de `SquashedGaussianPolicy` deviennent
       inutiles ? Pourquoi le gradient de l'acteur n'exige-t-il plus un critique
       différentiable par rapport à l'action ?
    1. Pourquoi la cible $\bar{H} = -\dim \mathcal{A}$ de la température
       automatique de la :numref:`subsec_sac-temperature` est-elle dépourvue de
       sens pour une politique discrète, et dans quel intervalle une cible
       adaptée à $|\mathcal{A}|$ actions doit-elle se situer ?
    1. Implémentez la méthode sur CartPole avec critiques jumeaux et cibles de
       Polyak, puis comparez son retour en fonction des pas d'environnement à
       celui de `train_dqn` de la :numref:`sec_dqn` à budget et graines
       identiques.
   :exlabel:`ex_sac-discrete`

<!--en:e28a5f88-->
[Discussions](https://d2l.discourse.group/t/36805)

<!--en:dc7582ed-->
Commande continue : DDPG, TD3 et acteur-critique souple<br>**RL à entropie maximale · gradients trajectoriels · jacobien de la gaussienne comprimée · critiques jumeaux · température automatique · ratio mises à jour / données**

<!--en:1f6db362-->
::: {.slide title="Pourquoi la commande continue exige rejeu et gradients trajectoriels"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:6f63e2a0-->
- **Pourquoi DQN ne s'applique pas directement :** avec des couples continus $u \in [-2, 2]$, évaluer $\max_{u'} Q_w(s', u')$ dans chaque cible de Bellman imposerait une optimisation interne à chaque pas.

<!--en:6169a044-->
- **Acteur trajectoriel et rejeu :** on conserve le tampon de rejeu et les réseaux cibles de DQN, et on entraîne un acteur $\tilde{a}_\theta(s, z)$ à remonter directement $\partial Q_w(s, a)/\partial a$, réduisant le coût d'échantillonnage sur Pendulum de $\sim 300{,}000$ à $\sim 3{,}000$ pas.

<!--en:df56e321-->
::: {.slide title="De DDPG et TD3 à l'acteur-critique souple (SAC)"}

<!--en:ea151974-->
[Évolution algorithmique]{.kicker}

<!--en:211a39bd-->
- **DDPG (2016) :** acteur déterministe $\mu_\theta(s)$ + critique unique $Q_{w^-}$ ; fragile car l'acteur exploite les pics étroits d'erreur du critique.

<!--en:55a8cd3c-->
- **TD3 (2018) :** introduit des **critiques jumeaux** $\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}')$ pour éliminer le biais de surestimation, mais repose encore sur un bruit d'exploration ad hoc.

<!--en:ef4f305d-->
- **SAC (2018) :** associe les critiques jumeaux à un **acteur gaussien comprimé stochastique** et à une récompense d'entropie maximale $-\beta \log \pi_\theta$.

<!--en:2a328e2a-->
::: {.slide title="L'objectif d'apprentissage par renforcement à entropie maximale"}

<!--en:9b0446a6-->
[RL à entropie maximale]{.kicker}

<!--en:e39250ce-->
- **Température $\beta > 0$ :** fixe le taux de change en unités de récompense par nat d'entropie différentielle $H(\pi) = -\mathbb{E}[\log \pi(a \mid s)]$.

<!--en:b48f45ca-->
- **Crédit d'entropie future :** rémunérer $\beta H(\pi(\cdot \mid s'))$ dans la cible du critique favorise les actions menant à des états futurs riches en options et de haute entropie.

<!--en:fb0d5ed6-->
::: {.slide title="Deux actions à la main : valeurs souples exactes à un échantillon"}

<!--en:21490583-->
[Intuition concrète]{.kicker}

<!--en:2ce78d51-->
Considérons un état unique à deux actions de valeurs $Q = (1, 0)$ à la température $\beta = 0.5$. D'après §{sec_regularized}, l'optimum incliné vaut $\pi^\star \propto e^{Q/\beta} = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$ pour une valeur souple $\beta \log(e^2 + 1) = 1.063$ :

<!--en:ddd39126-->
**Propriété de variance nulle en $\pi^\star$ :** à l'optimum incliné $\pi^\star(a) = e^{Q(a)/\beta}/Z$, le crochet souple $Q(a) - \beta \log \pi^\star(a) = \beta \log Z = 1.063$ prend **exactement la même valeur pour toute action $a$**.

<!--en:a4494992-->
::: {.slide title="Évaluation souple : une action fraîche dans la cible"}

<!--en:aff7f43d-->
[Évaluation de politique souple]{.kicker}

<!--en:b94e2eb0-->
- **Aucun rapport d'importance requis :** la transition $(s, a, r, s')$ est tirée du tampon de rejeu, tandis que l'action suivante $\tilde{a}' \sim \pi_\theta(\cdot \mid s')$ est échantillonnée *à neuf* selon la politique courante.

<!--en:5cce934f-->
- **Garantie de contraction :** l'évaluation de politique souple exacte est une $\gamma$-contraction pour des récompenses et des entropies bornées.

<!--en:0a78767d-->
::: {.slide title="Amélioration souple par projection en divergence KL inverse"}

<!--en:6e8f02fe-->
[Amélioration de politique souple]{.kicker}

<!--en:76eb3867-->
En chaque état $s$, maximiser $\mathbb{E}_{a \sim \pi}[Q_w(s, a)] + \beta H(\pi(\cdot \mid s))$ équivaut à minimiser la **divergence KL inverse** vers la loi de Boltzmann $e^{Q_w(s, \cdot)/\beta} / Z(s)$ :

<!--en:72ad1e5b-->
- **Comportement de recherche de mode :** lorsque $Q_w(s, \cdot)$ présente deux pics séparés, minimiser la KL inverse $D_{\textrm{KL}}(\pi_\theta \Vert e^{Q/\beta}/Z)$ pénalise toute masse placée dans la vallée intermédiaire, de sorte qu'une politique unimodale se verrouille proprement sur un pic.

<!--en:52946d31-->
- **Reparamétrisation (gradient trajectoriel) :** écrire $\tilde{a}_\theta(s, z) = c \tanh\big(\mu_\theta(s) + \sigma_\theta(s) z\big)$ permet à $\nabla_\theta L_\pi(\theta)$ de remonter directement à travers $\partial Q_w(s, a) / \partial a$ par dérivation composée.

<!--en:a9e3f451-->
- **Théorème d'amélioration souple :** si la projection par KL inverse améliore $\pi_{\textrm{old}}$ en chaque état, alors $V^{\pi_{\textrm{new}}}(s) \ge V^{\pi_{\textrm{old}}}(s)$ en tout état $s$.

<!--en:d66c160e-->
::: {.slide title="Pourquoi un écrêtage brutal brise le gradient trajectoriel"}

<!--en:1a02c719-->
[Actions continues bornées]{.kicker}

<!--en:4f72deb8-->
- **Échec de l'écrêtage brutal :** pour $|u| > c$, $\frac{d}{du}\textrm{clip}(u, -c, c) = 0$ annule le gradient trajectoriel de l'acteur, et l'accumulation de masse aux bornes $\pm c$ rend la densité continue $\log \pi(a \mid s)$ non définie.

<!--en:35b3cbdc-->
- **Gaussienne comprimée lisse :** tirer $u \sim \mathcal{N}(\mu_\theta(s), \sigma_\theta(s)^2)$ et poser $a = c\tanh(u) \in (-c, c)$ maintient $da/du = c(1 - \tanh^2 u) > 0$ partout.

<!--en:f26f37a7-->
::: {.slide title="Le jacobien du changement de variable par tangente hyperbolique"}

<!--en:adc8d257-->
[Calcul de la densité]{.kicker}

<!--en:f135fbf4-->
- Comme $a_i = c \tanh(u_i)$ comprime les intervalles près des bords $\pm c$ d'un facteur jacobien $da_i / du_i = c(1 - \tanh^2 u_i)$, la conservation de la probabilité $\pi(a)\,da = \mathcal{N}(u; \mu, \sigma)\,du$ donne :
  $$\log \pi(a \mid s) = \sum_{i=1}^d \Big[\log \mathcal{N}(u_i; \mu_i, \sigma_i) - \log(1 - \tanh^2 u_i) - \log c\Big]$$

<!--en:699f940c-->
- Près de $a = \pm 2$, comprimer la queue supérieure de $u$ crée un pic de densité aux bords ; omettre le jacobien manque cette accumulation et donne une intégrale de $1.13 \neq 1$.

<!--en:0e9ec8e3-->
::: {.slide title="Implémenter la politique gaussienne comprimée"}

<!--en:927d2e90-->
[Implémentation de la politique]{.kicker}

<!--en:99758412-->
`SquashedGaussianPolicy` encapsule un tronc ReLU à 2 couches ainsi que des têtes de moyenne et de log-écart-type dépendant de l'état (`state_std=True`), évaluant $\log \pi(a \mid s)$ directement à partir du tirage pré-compression $u$ sans jamais appeler `arctanh` :

<!--en:cbfb6e63-->
::: {.slide title="Implémenter la politique gaussienne comprimée (suite)"}

<!--en:927d2e90-2-->
[Implémentation de la politique]{.kicker}

<!--en:4e5c3e98-->
Le changement de variable : `log_prob_u` évalue la log-probabilité du tirage pré-compression $u$, et `sample` tire une action reparamétrée accompagnée de sa log-probabilité :

<!--en:6f38d51d-->
::: {.slide title="Implémenter la politique gaussienne comprimée (interaction)"}

<!--en:927d2e90-3-->
[Implémentation de la politique]{.kicker}

<!--en:286a115b-->
L'action dans l'environnement opère sur des états NumPy : `_draw` échantillonne $u$ en sortie de la tête à l'aide du bruit de `rng`, puis `act` le comprime :

<!--en:503b5857-->
::: {.slide title="Implémenter la politique gaussienne comprimée (interaction, suite)"}

<!--en:927d2e90-4-->
[Implémentation de la politique]{.kicker}

<!--en:855b5fe8-->
`act_logp` renvoie également $\log \pi(a \mid s)$, tandis que `act_greedy` comprime la moyenne pour l'évaluation :

<!--en:e70decf0-->
::: {.slide title="Log-déterminant numériquement stable et vérification par quadrature"}

<!--en:16100594-->
[Précision numérique]{.kicker}

<!--en:3dbc339e-->
En `float32`, $\tanh(u)$ s'arrondit à $1.000000$ dès $|u| \ge 10$, ce qui rend $\log(1 - \tanh^2 u) = -\infty$ (tandis qu'une garde naïve $+10^{-6}$ se fige à $-13.82$ et annule le gradient de rappel $-2\tanh u$). Une réécriture algébrique élimine l'annulation catastrophique :

<!--en:6b9ddb5d-->
::: {.slide title="Critiques jumeaux et réseaux cibles moyennés à la Polyak"}

<!--en:5dd2ff1d-->
[Architecture du critique]{.kicker}

<!--en:b5770f1d-->
- **Double Q écrêté (critiques jumeaux) :** comme un acteur gravissant $\nabla_a Q_w(s, a)$ recherche systématiquement les actions surestimées, SAC entraîne deux critiques indépendants $Q_{w_1}, Q_{w_2}$ et prend leur **minimum ponctuel** tant dans la cible que dans la perte de l'acteur :
  $$y = r + \gamma(1 - \textrm{term})\Big(\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\Big)$$

<!--en:e060fc71-->
- **Moyennage de Polyak ($\nu = 0.005$) :** au lieu de sauts brusques tous les $250$ pas, les poids cibles glissent après chaque mise à jour selon $w_j^- \leftarrow \nu w_j + (1 - \nu) w_j^-$ (demi-vie $\ln 2 / \nu \approx 139$ mises à jour).

<!--en:15576e8a-->
::: {.slide title="Réglage automatique de la température par descente de gradient duale"}

<!--en:c830629f-->
[Contrainte d'entropie]{.kicker}

<!--en:3877a89e-->
- **Entropie cible $\bar{H} = -\dim(\mathcal{A})$ :** impose $-1.0\text{ nat}$ sur Pendulum indépendamment de l'échelle des récompenses.

<!--en:654b0ab0-->
- **Boucle de rétroaction automatique :** avec $\partial J / \partial \log\beta = \hat{H}_{\textrm{batch}} - \bar{H}$, un excès d'aléa ($\hat{H} > \bar{H}$) abaisse $\log\beta$, tandis qu'une entropie trop étroite ($\hat{H} < \bar{H}$) relève $\log\beta$.

<!--en:8be8012b-->
::: {.slide title="Le conteneur SoftActorCritic et les fonctions de perte"}

<!--en:d5663700-->
[Composants modulaires]{.kicker}

<!--en:2dcea2e4-->
`SoftActorCritic` regroupe l'acteur gaussien comprimé, les critiques jumeaux état-action $Q_{w_1}, Q_{w_2}$ (recevant la concaténation $[s, a] \in \mathbb{R}^4$), leurs copies cibles de Polyak et $\log \beta$ :

<!--en:556bceaf-->
::: {.slide title="Exécuter un pas complet de mise à jour SAC" layout="tight" only="pytorch"}

<!--en:61ab2693-->
[Le pas de mise à jour]{.kicker}

<!--en:51b6823b-->
Chaque appel à `sac_step` ajuste les deux critiques sur la cible souple commune $y$ issue du minimum des cibles, met à jour l'acteur via le gradient trajectoriel de $\beta \log \pi_\theta - \min_j Q_{w_j}$, ajuste $\log \beta$ pour que l'entropie suive $\bar{H} = -1$, et lisse les réseaux cibles d'un facteur $\nu = 0.005$ :

<!--en:291e231e-->
::: {.slide title="Exécuter un pas complet de mise à jour SAC (suite)" layout="tight" only="pytorch"}

<!--en:61ab2693-2-->
[Le pas de mise à jour]{.kicker}

<!--en:c495f3c8-->
Le pas de température ajuste $\log \beta$ afin de ramener l'entropie de la politique vers sa cible, puis le moyennage de Polyak fait glisser les critiques cibles :

<!--en:2dd30582-->
::: {.slide title="Exécuter un pas complet de mise à jour SAC" layout="tight" only="jax"}

<!--en:61ab2693-3-->
[Le pas de mise à jour]{.kicker}

<!--en:51b6823b-2-->
Chaque appel à `sac_step` ajuste les deux critiques sur la cible souple commune $y$ issue du minimum des cibles, met à jour l'acteur via le gradient trajectoriel de $\beta \log \pi_\theta - \min_j Q_{w_j}$, ajuste $\log \beta$ pour que l'entropie suive $\bar{H} = -1$, et lisse les réseaux cibles d'un facteur $\nu = 0.005$ :

<!--en:31bd7697-->
::: {.slide title="Exécuter un pas complet de mise à jour SAC (suite)" layout="tight" only="jax"}

<!--en:61ab2693-4-->
[Le pas de mise à jour]{.kicker}

<!--en:c495f3c8-2-->
Le pas de température ajuste $\log \beta$ afin de ramener l'entropie de la politique vers sa cible, puis le moyennage de Polyak fait glisser les critiques cibles :

<!--en:1b95cb3b-->
::: {.slide title="La boucle d'entraînement continu hors politique"}

<!--en:b0a65151-->
[Boucle d'entraînement]{.kicker}

<!--en:c1aad572-->
Après `warmup = 1000` pas uniformément aléatoires, `train_sac` exécute `utd` (**ratio mises à jour / données**) pas de gradient par pas d'environnement, ce qui permet d'échanger du calcul contre des interactions réelles :

<!--en:db5e9a83-->
::: {.slide title="La boucle d'entraînement continu hors politique (suite)"}

<!--en:b0a65151-2-->
[Boucle d'entraînement]{.kicker}

<!--en:d6de6c4d-->
Chaque pas d'environnement agit (uniformément durant l'échauffement), stocke la transition et lance `utd` mises à jour ; chaque fin d'épisode rapporte le retour, l'entropie et $\beta$ :

<!--en:87ff1839-->
::: {.slide title="Efficacité d'échantillonnage sur Pendulum : UTD 1 face à UTD 10"}

<!--en:a7187495-->
[Efficacité d'échantillonnage]{.kicker}

<!--en:b12ed616-->
- **1 mise à jour par pas (`UTD 1`) :** franchit $-200$ en **$5{,}400$ à $11{,}200$ pas** sur 20 graines (de $5{,}400$ à $6{,}600$ sur les trois illustrées), soit près de $50\times$ moins de pas que REINFORCE.

<!--en:d96b3565-->
- **10 mises à jour par pas (`UTD 10`) :** franchit $-200$ en **$2{,}400$ à $4{,}000$ pas** sur 20 graines (de $2{,}400$ à $2{,}600$ sur les trois illustrées, près du plancher de $2{,}000$ pas lié à l'échauffement et à la fenêtre), au prix de $\sim 3\times$ plus de pas de gradient jusqu'au franchissement.

<!--en:089ce766-->
::: {.slide title="Diagnostiquer le creux initial de retour : amortir avant d'élancer"}

<!--en:0ef4395b-->
[Analyse comportementale]{.kicker}

<!--en:3782b1e8-->
Pourquoi les retours chutent-ils de $-1{,}200$ sous la politique aléatoire jusqu'à $-1{,}700$ vers le pas $2{,}000$ avant de grimper à $-170$ ? Comparer l'acteur à $2{,}000$ pas à trois contrôleurs analytiques éclaire ce creux :

<!--en:0d4228ff-->
**Phase d'amortissement myope :** à $2{,}000$ pas, le jeune critique n'a propagé les récompenses que sur quelques pas d'avance, là où réduire le coût de vitesse angulaire $0.1\dot\vartheta^2$ domine. L'acteur **amortit donc le mouvement** ($|\dot\vartheta| < 1\text{ rad/s}$), laissant le pendule immobile tout en bas ($\cos\vartheta \approx -0.93$, pour un coût de $\pi^2 \approx 9.9$ par pas) jusqu'à ce que la valeur multi-pas du redressement se propage.

<!--en:3d5c2b80-->
::: {.slide title="Dynamique de l'entropie : température apprise face à température fixe"}

<!--en:9e35e966-->
[Trajectoire d'entropie]{.kicker}

<!--en:ff697da5-->
- **$\beta$ appris (bleu) :** ramène régulièrement l'entropie de la politique d'environ $+1.3\text{ nats}$ vers la cible $\bar{H} = -1.0\text{ nat}$ et l'y maintient à partir de $15{,}000$ pas.

<!--en:9c5bcf97-->
- **$\beta = 0.2$ fixe (orange) :** l'entropie plonge de quelques dixièmes de nat sous zéro durant l'apprentissage de l'élan, puis **rebondit à la hausse** une fois l'équilibre maîtrisé, car un critique stabilisé présente une faible courbure $h$ et la variance gaussienne optimale d'un critique quadratique varie en $\sigma^2 = \beta / h$.

<!--en:24f4b275-->
::: {.slide title="Trajectoire duale de la température et coût d'échantillonnage" layout="tight"}

<!--en:ebde68c7-->
[Température et évaluation]{.kicker}

<!--en:a8e6633d-->
- **Décroissance log-linéaire :** tant que $\hat{H} > -1$, Adam abaisse $\log \beta$ d'environ son taux d'apprentissage $\approx 3 \times 10^{-4}$ par mise à jour, rejoignant la valeur prédite $e^{-1.8} \approx 0.17$ à $6{,}000$ mises à jour ($7\text{k}$ pas d'environnement) avant de se stabiliser près de $0.03$.

<!--en:8a2dbc78-->
::: {.slide title="Trajectoire duale de la température et coût d'échantillonnage (suite)" layout="tight"}

<!--en:ebde68c7-2-->
[Température et évaluation]{.kicker}

<!--en:7d15b2bb-->
- **Exploration quasi gratuite à convergence :** comparer l'action moyenne déterministe $c\tanh\mu_\theta(s)$ à l'échantillonnage stochastique montre que la dispersion dépendant de l'état coûte au plus $\sim 10$ points de retour.

<!--en:69256d1a-->
::: {.slide title="Calibration du critique : minimum double face au critique unique"}

<!--en:b9106305-->
[Calibration de la valeur]{.kicker}

<!--en:6d78db23-->
Comparer la prédiction à l'état initial $\min_j Q_{w_j}(s_0, a_0)$ au retour souple actualisé réalisé sur 200 pas $\sum_{t=0}^{199} \gamma^t (r_t - \beta \log \pi_\theta(a_t \mid s_t))$ révèle ce qu'empêche le minimum des deux critiques :

<!--en:2ef729ed-->
Si les deux configurations atteignent $-200$ sur Pendulum, le **critique unique surestime systématiquement** le vrai retour souple sur presque chaque graine, tandis que le **minimum des critiques jumeaux** demeure sous le retour réalisé sur la quasi-totalité des exécutions (et au plus quelques points au-dessus).

<!--en:b104f0fc-->
::: {.slide title="Vérification des acquis : limites, courbure et forces du jacobien"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:29bcd7d9-->
Vérifier la maîtrise des mécanismes mathématiques de SAC :

<!--en:a43955d3-->
1. **Limite déterministe :** si l'on fixe à la fois la température $\beta = 0$ et l'écart-type de la politique $\sigma_\theta = 0$ dans la perte de l'acteur et la cible à critiques jumeaux de SAC, quel algorithme retrouve-t-on et comment doit-il explorer ?

<!--en:a1fcfdf0-->
2. **Changement d'échelle des récompenses :** si l'on multiplie toutes les récompenses de Pendulum par $10$, comment $\beta$ doit-il évoluer pour laisser inchangée la politique optimale exacte $\pi^\star$, et comment réagit le réglage automatique de la température ?

<!--en:f67053a0-->
3. **Force de rappel du jacobien :** à l'aide de $\log(1 - \tanh^2 u) = 2(\log 2 - u - \operatorname{softplus}(-2u))$, que vaut $\frac{\partial}{\partial u}\big[-\beta \log(1 - \tanh^2 u)\big]$ dans la perte de l'acteur, et que se passe-t-il lorsqu'on emploie la formule protégée $\log(1 - \tanh^2 u + 10^{-6})$ en $u = 12$ en `float32` ?

<!--en:557b98b6-->
**Réponses :**

<!--en:7ecb603d-->
1. La perte de l'acteur devient $-\min_{j=1,2} Q_{w_j}(s, c\tanh\mu_\theta(s))$ : c'est **DDPG muni des critiques jumeaux de TD3**. La politique étant déterministe, un bruit externe doit être ajouté aux actions lors de la collecte.

<!--en:aad6789f-->
2. Multiplier $r \to 10r$ impose **$\beta \to 10\beta$** afin que $r/\beta$ reste invariant ; le réglage automatique de la température converge spontanément vers un $\beta$ $10\times$ plus grand car $\partial J(\beta)/\partial \log\beta = \hat{H} - \bar{H}$ ne dépend que de l'entropie.

<!--en:a69fac6c-->
3. La dérivée exacte vaut **$+2\beta \tanh(u)$**, ce qui rappelle les pré-activations saturées $u$ vers $0$ ; en `float32` en $u = 12$, $1 - \tanh^2(12)$ subit un soupassement vers $0$, de sorte que la dérivée de la formule protégée s'annule à **$0$**.

<!--en:b0e32c95-->
::: {.slide title="Résumé : composants et rôles de l'acteur-critique souple"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:a0b98ceb-->
| Composant de SAC | Expression mathématique | Problème résolu | Effet mesuré sur Pendulum |

<!--en:1fe5cca1-->
| **Cible souple du critique** | $r + \gamma(1-\textrm{term})\big(\min_j Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\big)$ | Estimation de valeur hors politique sans rapports d'importance | Évalue récompense + entropie future à partir de 1 tirage frais $\tilde{a}'$ |

<!--en:946fa5b5-->
| **Perte trajectorielle de l'acteur** | $\mathbb{E}_{s, z}\big[\beta \log \pi_\theta(\tilde{a}_\theta \mid s) - \min_j Q_{w_j}(s, \tilde{a}_\theta)\big]$ | Forte variance des gradients par fonction de score | Pente directe $\partial Q / \partial a$ ; $\sim 50\times$ moins de pas que REINFORCE |

<!--en:cb175832-->
| **Log-déterminant jacobien tanh** | $-2\big(\log 2 - u - \operatorname{softplus}(-2u)\big) - \log c$ | Densité non définie et gradients nuls de l'écrêtage brutal | Densité d'intégrale égale à $1.000000$ sans soupassement en `float32` |

<!--en:3cf2f648-->
| **Critiques jumeaux + Polyak** | $\min(Q_{w_1^-}, Q_{w_2^-})$, $w_j^- \leftarrow 0.005 w_j + 0.995 w_j^-$ | Biais continu de maximisation lorsque l'acteur gravit $Q$ | Maintient les valeurs souples prédites au niveau ou sous les retours réalisés sur presque chaque exécution |

<!--en:55257f7e-->
| **Température duale ($\beta$)** | $\min_{\log\beta} -\log\beta\, \mathbb{E}[\log \pi_\theta(a \mid s) + \bar{H}]$ | Sensibilité d'un $\beta$ fixe à l'échelle des récompenses et à la courbure du critique | Verrouille l'entropie de la politique sur $\bar{H} = -1\text{ nat}$ quand le critique s'aplatit |
