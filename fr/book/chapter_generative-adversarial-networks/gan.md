<!--en:4c69064d-->
# Réseaux antagonistes génératifs

<!--en:46798c9f-->
:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` ont introduit les *réseaux antagonistes génératifs* (GAN) en associant un réseau générateur à un classifieur binaire, appelé *discriminateur* ou *critique*, qui apprend à distinguer les données réelles des échantillons générés, à la manière du classifieur de domaine employé pour corriger le décalage des covariables dans la :numref:`subsec_covariate-shift-correction`.

<!--en:7c902b45-->
Deux questions fondamentales se posent immédiatement :

<!--en:fcc1f072-->
1. Si un générateur trompe le discriminateur, a-t-il réellement appris à reproduire la distribution des données $p$ ?

<!--en:7f3a4c87-->
2. Lorsque le discriminateur sépare aisément les échantillons générés des données réelles, son gradient continue-t-il de guider le générateur vers $p$ ?

<!--en:e455afc8-->
Comme le discriminateur optimal associé à un générateur fixé peut être établi sous forme analytique, nous pouvons répondre analytiquement à ces deux questions. Nous vérifions ensuite notre analyse sur un problème gaussien 2D où les densités exactes et les divergences KL sont connues explicitement, avant d'entraîner un générateur à perceptron multicouche sur les images de Fashion-MNIST.

<!--en:6d75088a-->
## De la vraisemblance à la comparaison à deux échantillons

<!--en:de1afe1e-->
### Générateurs implicites

<!--en:b2409eaa-->
L'estimation par maximum de vraisemblance exige d'évaluer la log-densité $\log p_\theta(x)$ du modèle en chaque observation. À l'inverse, les générateurs étudiés dans ce chapitre sont *implicites* : ils tirent un vecteur latent $z \sim \mathcal{N}(0, I_{d_z})$ et le font passer à travers un réseau déterministe $x' = G(z)$. Lorsque la dimension latente $d_z$ est strictement inférieure à la dimension des données $d_x$, les échantillons générés reposent sur une variété de basse dimension et n'admettent pas de densité par rapport à la mesure de Lebesgue sur $\mathbb{R}^{d_x}$. Même lorsque $d_z = d_x$, calculer la densité induite par la formule de changement de variables impose que $G$ soit inversible et possède un déterminant jacobien calculable.

<!--en:0b2e14b3-->
Qui plus est, une log-vraisemblance élevée en test ne garantit nullement des échantillons réalistes :cite:`Theis.Oord.Bethge.2016`. Considérons un mélange de la vraie distribution des données avec un bruit uniforme ou gaussien :

<!--en:f4b7aae5-->
Comme $\tilde p(x) \geq 0.01\, p_{\textrm{data}}(x)$ partout, sa log-vraisemblance espérée s'écarte de celle de la vraie distribution des données d'au plus $\log 100 \approx 4.6$ nats, une différence négligeable pour des images dont les log-vraisemblances s'étendent sur des milliers de nats. Pourtant, 99 % des échantillons tirés de $\tilde p$ ne sont que du pur bruit. Évaluer un générateur d'échantillons impose donc d'examiner directement ses réalisations.

<!--en:26916f90-->
### Distinction entre échantillons réels et échantillons générés

<!--en:3fda64e0-->
Un *test à deux échantillons* vérifie si deux ensembles d'observations proviennent d'une même loi, et une façon naturelle d'en réaliser un consiste à entraîner un classifieur binaire à les séparer. Un GAN se sert de ce classifieur pour fournir des gradients au générateur. Soit $y \sim \textrm{Bernoulli}(\tfrac12)$ une étiquette de source équilibrée : si $y = 1$, nous tirons $x \sim p$ selon la loi des données ; si $y = 0$, nous tirons $x \sim q$ selon la loi du générateur. La loi marginale de $x$ est le mélange équilibré $m = (p + q)/2$.

<!--en:42b4cb5e-->
Le *critique* (ou *discriminateur*) est une fonction $D: \mathcal{X} \to \mathbb{R}$ qui produit un *logit de réalisme*, de sorte que $\sigma(D(x)) = 1/(1 + e^{-D(x)})$ estime la probabilité a posteriori $P(y = 1 \mid x)$. Conformément à :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014`, notre code emploie `net_D` et `update_D` pour le réseau discriminateur, tandis que le texte utilise également le terme *critique* afin d'englober les réseaux d'évaluation non probabilistes introduits plus loin dans le chapitre. (Remarquez qu'un critique de GAN se distingue du critique de fonction de valeur en apprentissage par renforcement acteur-critique, :numref:`sec_actorcritic`.)

<!--en:ccf16978-->
Comme l'illustre la :numref:`fig_gan`, l'entraînement alterne entre les deux réseaux : le discriminateur est mis à jour pour séparer les mini-lots réels des mini-lots générés, et le générateur est mis à jour à l'aide des gradients rétropropagés à travers le discriminateur afin de rendre ses échantillons plus difficiles à classer comme factices.

<!--en:42fe6a92-->
![Entraînement antagoniste. Le générateur $G$ transforme les tirages latents $z$ en échantillons générés, et le critique $D$ évalue aussi bien les échantillons générés que les échantillons réels. Le critique maximise son score sur les données réelles et le minimise sur les échantillons générés, tandis que le générateur exploite les gradients traversant $D$ pour rendre les deux distributions indiscernables.](../img/mdl-gan-architecture.svg)

<!--en:625509f0-->
## L'objectif de perte logarithmique

<!--en:67148fec-->
L'entraînement du discriminateur par entropie croisée binaire (perte logarithmique) sur des échantillons réels et générés équilibrés conduit à la fonction de valeur minimax introduite par :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` :

<!--en:2afd792c-->
Le discriminateur maximise $V(D)$, tandis que le générateur n'agit que sur le second terme et cherche à minimiser $V(D)$, ce qui aboutit au problème minimax $\min_G \max_D V(D)$.

<!--en:dbfd9dad-->
### Le critique optimal

<!--en:313ef184-->
Pour une distribution fixe $q$ du générateur, la maximisation de l':eqref:`eq_gan_V` se découple point par point en $x$. En chaque point $x$, l'intégrande vaut $p(x) \log \sigma(D(x)) + q(x) \log \sigma(-D(x))$. En posant $u = \sigma(D(x)) \in (0, 1)$, la maximisation de la fonction strictement concave $p \log u + q \log(1-u)$ par la condition du premier ordre $p/u = q/(1-u)$ fournit l'unique optimum :

<!--en:528a3953-->
Ainsi, le discriminateur optimal prédit la probabilité a posteriori de Bayes $P(y = 1 \mid x)$, et son logit $D^\star(x)$ est égal au *logarithme du rapport de densités* $\lambda(x) = \log \rho(x)$, où $\rho(x) = p(x)/q(x)$. Bien que $q(x)$ ne possède pas de densité analytique, la classification binaire estime directement $\log(p/q)$ à partir des échantillons. De plus, l'objectif de perte logarithmique fixe de manière unique la constante additive de $D^\star$ : décaler $D^\star$ de toute constante non nulle $b$ fait décroître strictement $V$ (exercice :exref:`ex_gan-log-loss-game-identifies`), de sorte que $D^\star(x) > 0$ exactement là où $p(x) > q(x)$.

<!--en:92e3c159-->
Par exemple, pour deux lois gaussiennes de variance unité $p = \mathcal{N}(0, 1)$ et $q = \mathcal{N}(\mu, 1)$, le logit optimal est affine en $x$ :

<!--en:607579a0-->
qui change de signe au point médian $\mu/2$. Lorsque $p$ et $q$ possèdent des matrices de covariance distinctes, $\lambda(x)$ est quadratique en $x$ et requiert un discriminateur non linéaire.

<!--en:96d3c188-->
### Lien avec la divergence de Jensen–Shannon

<!--en:26a94c3f-->
En reportant le discriminateur optimal $\sigma(D^\star) = p/(2m)$ et $\sigma(-D^\star) = q/(2m)$ dans l':eqref:`eq_gan_V`, on révèle la quantité que minimise le générateur face à un discriminateur optimal :

<!--en:0513edb9-->
D'après la définition de la divergence de Jensen–Shannon, $\mathrm{JS}(p, q) = \tfrac12 D_{\textrm{KL}}(p \,\|\, m) + \tfrac12 D_{\textrm{KL}}(q \,\|\, m)$, nous obtenons :

<!--en:071e6583-->
Comme $\mathrm{JS}(p, q) \geq 0$ avec égalité si et seulement si $q = p$, minimiser $\max_D V(D)$ restitue de manière unique la distribution des données $q = p$ au minimum global $-2\log 2$ (où $D^\star(x) = 0$ partout et où le discriminateur est réduit à tirer au hasard).

<!--en:48d04427-->
Développer $D_{\textrm{KL}}(p \,\|\, m)$ et $D_{\textrm{KL}}(q \,\|\, m)$ en fonction des entropies différentielles offre une interprétation issue de la théorie de l'information :

<!--en:6ddd18a6-->
Autrement dit, $\mathrm{JS}(p, q)$ est égale à l'information mutuelle $I(x; y)$ entre un échantillon $x \sim m$ et son étiquette de source binaire $y$. Comme une étiquette binaire véhicule au plus $\log 2$ nats d'information, on a $0 \leq \mathrm{JS}(p, q) \leq \log 2$, la borne $\log 2$ étant atteinte dès que $p$ et $q$ ont des supports disjoints.

<!--en:fde6e151-->
### Supports disjoints et disparition du gradient

<!--en:ba7ee6ef-->
Comme $\mathrm{JS}(p, q)$ sature à $\log 2$, l'objectif minimax devient constant dès que les supports de $p$ et de $q$ ne se chevauchent pas. Par exemple, si $p = \delta_0$ et $q_\theta = \delta_\theta$ sont des masses ponctuelles sur $\mathbb{R}$, alors $\mathrm{JS}(p, q_\theta) = \log 2$ pour tout $\theta \neq 0$, ce qui produit un gradient nul par rapport à $\theta$, aussi proche que soit $\theta$ de $0$. Même lorsque les supports se recouvrent dans leurs queues, comme pour $p = \mathcal{N}(0, 1)$ et $q = \mathcal{N}(\mu, 1)$, $\mathrm{JS}(p, q)$ vaut $0.11$, $0.34$ et $0.63$ nats en $\mu = 1, 2, 4$, et en $\mu = 8$ elle se situe à moins de $10^{-4}$ de $\log 2 \approx 0.6931$. La :numref:`fig_gan_js_saturation` trace l'ensemble de la courbe : celle-ci s'aplatit bien avant que les deux gaussiennes ne cessent de se chevaucher au sens formel.

<!--en:c7f727a2-->
![La divergence de Jensen–Shannon entre $p = \mathcal{N}(0, 1)$ et $q = \mathcal{N}(\mu, 1)$ en fonction du décalage $\mu$. La divergence atteint son plafond $\log 2$ en quelques écarts-types. Au-delà, la courbe est plate, et une courbe plate ne fournit aucun gradient au générateur.](../img/mdl-gan-js-saturation.svg)

<!--en:5a39a98c-->
En grande dimension, des supports disjoints constituent la norme plutôt que l'exception : tant les images naturelles que les sorties d'un générateur $G: \mathbb{R}^{d_z} \to \mathbb{R}^{d_x}$ avec $d_z \ll d_x$ se concentrent sur des variétés de basse dimension dont l'intersection est typiquement de mesure nulle :cite:`Arjovsky.Bottou.2017`. Lorsque le discriminateur les sépare parfaitement, la valeur minimax sature.

<!--en:b9cd5f81-->
Le remède le plus direct consiste à faire se recouvrir les supports. Supposons que nous ajoutions un bruit gaussien indépendant d'échelle $s$ à chaque échantillon réel et à chaque échantillon généré avant de les soumettre au discriminateur. Celui-ci compare alors deux densités lissées, qui sont strictement positives partout. Pour les masses ponctuelles ci-dessus, il s'agit de $\mathcal{N}(0, s^2)$ et $\mathcal{N}(\theta, s^2)$, et leur divergence correspond à la courbe de la :numref:`fig_gan_js_saturation` lue en $\mu = \theta/s$ : le générateur reçoit un gradient tant que $\theta$ reste à quelques multiples de $s$. C'est le *bruit d'instance* (instance noise) :cite:`Sonderby.Caballero.Theis.ea.2017,Arjovsky.Bottou.2017`. Malheureusement, le générateur reproduit alors les données floutées plutôt que les données elles-mêmes, de sorte qu'il faut réduire progressivement $s$ vers zéro au cours de l'entraînement. Cette idée revient dans la :numref:`sec_gan_beyond`, où les échantillons sont bruités par un modèle de diffusion.

<!--en:5bc537ed-->
## Le gradient du générateur

<!--en:67d51059-->
En pratique, le générateur effectue des pas de gradient face à un discriminateur $D$ fixé plutôt que de minimiser directement $\max_D V(D)$. Examinons le gradient de l'objectif du générateur.

<!--en:c9766b3d-->
### Poids saturants et poids non saturants

<!--en:685cac51-->
Dans la formulation minimax littérale, le générateur minimise $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ par rapport à ses paramètres $\theta$. En utilisant $\tfrac{d}{du} \log \sigma(-u) = -\sigma(u)$ et $x' = G(z)$, le gradient s'écrit :

<!--en:ba9fe15b-->
Chaque échantillon généré $x'$ est poussé dans la direction ascendante de $\nabla_\theta D(G(z))$, pondéré par $\sigma(D(x'))$, c'est-à-dire la probabilité estimée par le discriminateur que $x'$ soit réel. Lorsque le discriminateur rejette un échantillon avec une forte confiance ($D(x') \ll 0$), ce poids $\sigma(D(x')) \approx e^{D(x')}$ devient exponentiellement petit, ce qui fait *saturer* le gradient du générateur au moment précis où celui-ci a le plus besoin de progresser.

<!--en:49cba533-->
Pour éviter cette saturation, :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` ont entraîné le générateur à maximiser la log-probabilité que ses échantillons soient classés comme réels, en minimisant $-\mathbb{E}_z[\log \sigma(D(G(z)))]$. Comme $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$, son gradient vaut :

<!--en:de8bd813-->
Les deux objectifs poussent chaque échantillon dans la même direction $\nabla_\theta D(G(z))$ et ne diffèrent que par leur poids scalaire par échantillon :

<!--en:4baa81b8-->
Comme l'illustre la :numref:`fig_gan_weights`, le poids *non saturant* $w_{\textrm{ns}}(x')$ s'approche de $1$ pour les échantillons rejetés avec certitude ($D(x') \ll 0$), tandis que $w_{\textrm{sat}}(x')$ décroît en $e^{D(x')}$ (soit un rapport $w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$, c'est-à-dire $20\times$ en $D = -3$ et $148\times$ en $D = -5$).

<!--en:15f976fd-->
![Poids par échantillon du gradient du générateur en fonction du logit $D(x')$ du discriminateur, en échelle logarithmique. Pour les échantillons rejetés avec forte confiance ($D(x') \ll 0$), le poids saturant $\sigma(D)$ décroît exponentiellement, tandis que le poids non saturant $\sigma(-D)$ demeure proche de 1.](../img/mdl-gan-weights.svg)

<!--en:ef626eac-->
### Divergence effective de la perte non saturante

<!--en:4ab44761-->
Quelle divergence la perte non saturante du générateur descend-elle lorsque le discriminateur est maintenu à sa réponse optimale $D = \lambda = \log(p/q)$ ? À l'aide de l'identité $\log \sigma(-D) - \log \sigma(D) = -D$, nous pouvons décomposer l'objectif non saturant sous la forme :

<!--en:559927d0-->
Lorsque $D$ est fixé à $\lambda$, le premier terme du membre de droite possède le même gradient par rapport à $q$ que la divergence KL inverse $D_{\textrm{KL}}(q \,\|\, p) = \mathbb{E}_q[\log(q/p)]$, tandis que le second terme est l'opposé de la perte minimax, dont le gradient est, en vertu du théorème de l'enveloppe, celui de $2\,\mathrm{JS}(p, q) = D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m)$ :cite:`Arjovsky.Bottou.2017` (exercice :exref:`ex_gan-generator-weight-divergences`). En regroupant les intégrales grâce à $\log(q/p) - \log(q/m) = \log(m/p)$ et $p + q = 2m$, on obtient :

<!--en:ea30af27-->
Ainsi, face à un critique optimal, le générateur non saturant descend $2\,D_{\textrm{KL}}(m \,\|\, p)$, la *divergence KL inverse adoucie* :cite:`Shannon.Poole.Mariooryad.ea.2020`, qui partage l'unique minimum global $q = p$.

<!--en:a3b6bde0-->
L'examen de $2\,D_{\textrm{KL}}(m \,\|\, p)$ met en évidence une asymétrie dans la pénalisation des erreurs :

<!--en:97db6d1f-->
- Là où $q(x) > 0$ mais $p(x) = 0$ (échantillons parasites hors du support des données), on a $m(x) > 0 = p(x)$ et $D_{\textrm{KL}}(m \,\|\, p) = \infty$, ce qui pénalise lourdement les échantillons irréalistes.

<!--en:e6359f52-->
- Là où $p(x) > 0$ mais $q(x) = 0$ (modes omis des données), on a $m(x) = p(x)/2$ et l'intégrande n'apporte que $p(x) \log \tfrac12$, soit une faible pénalité finie.

<!--en:949b2087-->
### Abandon de modes

<!--en:4f425e59-->
Lorsqu'un générateur ne couvre qu'un sous-ensemble des modes d'une distribution multimodale $p$, il présente un *abandon de modes* (mode dropping), aussi appelé *effondrement de modes* (mode collapse). Supposons que $p$ soit un mélange équiprobable de deux modes disjoints et que $q$ reproduise parfaitement l'un des modes tout en omettant l'autre. Sur le mode couvert, $p = q/2$, de sorte que $D_{\textrm{KL}}(q \,\|\, p) = \log 2 \approx 0.69$ nats, $\mathrm{JS}(p, q) \approx 0.22$ nats et $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.26$ nats. Ignorer la moitié de la distribution des données ne coûte qu'environ un quart de nat. À l'opposé, le maximum de vraisemblance minimise la divergence KL directe $D_{\textrm{KL}}(p \,\|\, q)$, qui est infinie dès qu'une région de $p$ se voit attribuer une densité nulle.

<!--en:4e5f79e7-->
Pire encore, à la réponse optimale du discriminateur $D^\star(x) = \log(p(x)/q(x)) = -\log 2$ sur le mode couvert, $D^\star$ est constant sur tout le support de $q$, si bien que $\nabla_\theta D^\star(G(z)) = 0$ : le gradient local sur le mode couvert s'annule et ne fournit aucun signal orienté vers le mode manquant. Même avec un discriminateur imparfait qui attribuerait, disons, $D = 3$ aux échantillons générés sur le mode couvert et $D = 5$ aux échantillons réels sur le mode non couvert, chaque échantillon généré n'est pondéré que par rapport au seuil fixe zéro via $\sigma(-3) \approx 0.05$, et les scores plus élevés sur le mode réel non couvert n'interviennent jamais dans la mise à jour du générateur. La :numref:`sec_gan_relativistic` examine si la comparaison directe des scores générés aux scores réels permet d'y remédier.

<!--en:4fcf3ab3-->
## Vérification de la théorie sur une loi gaussienne 2D

<!--en:708f0735-->
Afin de tester quantitativement les prédictions théoriques, nous entraînons tout d'abord un générateur linéaire sur des données gaussiennes 2D, pour lesquelles $p$, $q$, $\lambda(x) = \log(p(x)/q(x))$ et $D_{\textrm{KL}}(q \,\|\, p)$ se calculent tous sous forme explicite.

<!--en:757ab12d-->
### Règles de mise à jour alternée

<!--en:0778f2d6-->
Nous définissons une fois pour toutes `update_D`, `update_G` ainsi que la boucle d'entraînement alterné `train_gan`, et les enregistrons dans `d2l` pour les réutiliser tout au long du chapitre. Tout d'abord, `update_D` effectue un pas du discriminateur maximisant l':eqref:`eq_gan_V` (en minimisant l'entropie croisée binaire avec l'étiquette $1$ pour les échantillons réels et $0$ pour les échantillons générés détachés du graphe). La division de la perte sommée par la taille du lot estime $-V(D)$, qui vaut $2\log 2 \approx 1.386$ lorsque $D = 0$.

<!--en:b347e687-->
Ensuite, `update_G` effectue un pas du générateur minimisant la perte non saturante $-\mathbb{E}[\log \sigma(D(G(z)))]$, implémentée sous la forme d'une entropie croisée binaire sur les scores recalculés du discriminateur `net_D(net_G(Z))` avec l'étiquette cible $1$, ce qui vaut $\log 2 \approx 0.693$ par échantillon lorsque $D = 0$ :

<!--en:5ae9e468-->
`train_gan` alterne `update_D` et `step_G` sur les mini-lots à l'aide d'Adam avec $\beta_1 = 0.5$ :cite:`Radford.Metz.Chintala.2015`, afin que le momentum s'adapte rapidement à l'évolution de l'objectif. La fonction prend également en charge une fonction de rappel optionnelle `on_epoch` à chaque époque ainsi qu'une moyenne mobile exponentielle `ema`.

<!--en:78d37663-->
### Un générateur linéaire à densités connues

<!--en:a6b25145-->
Nous générons 1000 points d'entraînement selon $x = z A + b$ avec $z \sim \mathcal{N}(0, I_2)$, de sorte que la vraie loi des données est la gaussienne elliptique inclinée $p = \mathcal{N}(b, A^\top A)$.

<!--en:14dd4b78-->
Le générateur est une unique couche linéaire $G(z) = z A_q + \mu_q$, qui induit la loi gaussienne $q = \mathcal{N}(\mu_q, A_q^\top A_q)$. Comme le logarithme du rapport de densités entre deux gaussiennes de covariances distinctes est quadratique, le discriminateur utilise un MLP à 3 couches comportant deux couches cachées de 16 unités leaky-ReLU (pente négative $0.2$ ; l'exercice :exref:`ex_gan-dead-critic` étudie ce qu'il advient lorsqu'on emploie à la place des activations saturantes $\tanh$).

<!--en:fa01cc25-->
Nous entraînons l'ensemble pendant 20 époques avec une taille du lot de 8, en fixant `lr_D=0.05` et `lr_G=0.005` afin que le discriminateur suive sa réponse optimale à mesure que le générateur se déplace.

<!--en:de4dea45-->
Nous traçons à présent les pertes par époque du critique et du générateur enregistrées dans `history` par rapport à leurs valeurs théoriques d'équilibre ($2\log 2$ et $\log 2$), aux côtés d'un nuage de points des échantillons réels (`data`) et générés (`fake`) :

<!--en:28609d7f-->
En moins de 10 époques, la perte du discriminateur remonte jusqu'à sa valeur d'équilibre $2\log 2$, la perte du générateur se stabilise à $\log 2$, et le nuage de points générés épouse l'ellipse cible.

<!--en:928e95f5-->
### Quantification de l'ajustement en nats

<!--en:246ab2e4-->
Comme $G(z) = z A_q + \mu_q$ définit une loi gaussienne $q = \mathcal{N}(\mu_q, \Sigma_q)$ de covariance $\Sigma_q = A_q^\top A_q$, nous pouvons évaluer la divergence KL exacte $D_{\textrm{KL}}(q \,\|\, p)$ en dimension $d_x$ :cite:`Kullback.1959` :

<!--en:8252d890-->
Sans jamais évaluer la densité de $q$, l'entraînement antagoniste réduit $D_{\textrm{KL}}(q \,\|\, p)$ d'environ $\sim 8$ nats à l'initialisation (dominée par la faible entropie des poids initiaux tirés selon $\mathcal{N}(0, 0.02^2)$) à quelques centièmes de nat.

<!--en:0cc2fdf4-->
### Vérification du logarithme du rapport de densités appris

<!--en:21d3aa49-->
Pour tester si un discriminateur entraîné restitue fidèlement $\lambda(x) = \log(p(x)/q(x))$ (:eqref:`eq_gan_dstar`), nous figeons un générateur $q$ défini par $A_q = [[1, 2], [-0.5, 0.5]]$ et $\mu_q = (1.5, 1.5)$ ($D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ nats), puis entraînons un nouveau discriminateur face à ce $q$ figé pendant 2000 pas.

<!--en:245493a6-->
Nous évaluons à la fois le logit $D(x)$ du discriminateur et le logarithme exact du rapport de densités $\lambda(x)$ sur 200 points réels et 200 points générés, en rapportant leur corrélation ainsi que la variance expliquée $R^2$.

<!--en:7e9cb07c-->
Le tracé des logits `D_out` du critique en fonction du logarithme exact du rapport de densités `lam` sur les 200 échantillons réels et les 200 échantillons générés permet de visualiser la précision avec laquelle $D(x)$ suit la droite d'identité $D = \lambda$ :

<!--en:d973174d-->
Les logits appris suivent de près le vrai logarithme du rapport de densités ($\text{correlation} \approx 0.98$, $R^2 > 0.90$). Des écarts n'apparaissent qu'aux valeurs négatives extrêmes de $\lambda$ (échantillons générés où $p(x) \approx 0$) : le réseau affine par morceaux à unités leaky-ReLU extrapole linéairement plutôt que quadratiquement dans les queues, et comme $\tfrac{d}{dD}[-\log \sigma(-D)] = \sigma(D) \ll 1$ lorsque $D \ll 0$, la perte logarithmique n'exerce pratiquement plus de gradient pour accentuer la pente du discriminateur une fois qu'il est déjà confiant.

<!--en:80930c98-->
### Perte saturante et perte non saturante du générateur

<!--en:e0e9eefc-->
Pour comparer les poids saturants et non saturants (:eqref:`eq_gan_weights`) lorsque le générateur démarre loin des données, nous décalons le biais initial du générateur de $(-6, 6)$ (à environ $\sim 8$ unités de la moyenne des données, soit $D_{\textrm{KL}}(q \,\|\, p) \approx 345$ nats) et comparons `update_G` à `update_G_saturating`, qui minimise directement $\mathbb{E}_z[\log \sigma(-D(G(z)))]$.

<!--en:af2089e1-->
Nous exécutons trois graines aléatoires pour chaque objectif du générateur à partir d'initialisations et de mini-lots identiques (`lr_G=0.01`, `lr_D=0.05`).

<!--en:1a31487c-->
Pour comprendre pourquoi les divergences KL finales diffèrent aussi nettement, nous traçons les nuages de points générés `snaps` aux époques 5 et 20 pour chaque objectif aux côtés des trajectoires de perte du critique :

<!--en:f7516e01-->
Au cours des deux premières époques, les deux discriminateurs séparent sans peine les points générés éloignés des données, faisant tendre la perte du discriminateur vers zéro et $D(x') \ll 0$. Comme $w_{\textrm{sat}}(x') = \sigma(D(x')) \approx 0$, le générateur saturant stagne complètement (restant à $335\text{--}340$ nats des données au bout de 20 époques). À l'inverse, le poids non saturant $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ préserve le gradient spatial du discriminateur $\nabla_\theta D(G(z))$, ramenant le générateur sur la distribution des données en 20 époques (avec une $D_{\textrm{KL}}(q \,\|\, p)$ de quelques centièmes de nat). Remarquez que $w_{\textrm{ns}}$ ne fait que redimensionner $\nabla_\theta D$ ; son efficacité repose sur le fait que le discriminateur à unités leaky-ReLU conserve une pente spatiale non nulle en $x'$.

<!--en:712bdfff-->
## Entraînement d'un GAN à MLP sur Fashion-MNIST

<!--en:7979783e-->
Sur des images, ni $p(x)$ ni $q(x)$ ne sont connues sous forme analytique ; il nous faut donc surveiller la qualité des échantillons et les pertes d'entraînement. En guise de première expérience sur des images, nous entraînons deux MLP à unités leaky-ReLU sur les 60 000 images en niveaux de gris $28 \times 28$ de Fashion-MNIST (:numref:`sec_fashion_mnist`), ramenées dans $[-1, 1]$. Le générateur projette un vecteur latent de dimension 100 à travers des couches cachées de 256 et 512 unités vers 784 pixels munis d'une activation de sortie $\tanh$ ; le discriminateur projette 784 pixels à travers 512 et 256 unités vers un unique logit. Nous enregistrons la fonction auxiliaire `make_mlp` afin de construire des MLP simples dans les sections suivantes.

<!--en:e2039d20-->
À l'aide de `make_mlp`, nous redimensionnons les 60 000 images d'entraînement de Fashion-MNIST en vecteurs de dimension $784$ à valeurs dans $[-1, 1]$, construisons le chargeur de mini-lots `image_iter`, et instancions le générateur `net_G_img` (terminé par `tanh`) ainsi que le discriminateur `net_D_img` :

<!--en:e8df3c9c-->
Nous entraînons les deux réseaux avec un taux d'apprentissage de $2 \times 10^{-4}$ et une taille du lot de 64 pendant 20 époques ($\sim 18{,}750$ pas).

<!--en:72ab68e3-->
Une fois l'entraînement achevé, nous tirons 30 vecteurs latents selon $\mathcal{N}(0, I_{100})$, les faisons passer par `net_G_img` et redimensionnons les sorties en images $28 \times 28$ pour inspecter les vêtements générés :

<!--en:d45ca2da-->
Nous traçons également les pertes par époque du critique et du générateur contenues dans `history_img` par rapport aux niveaux de référence $2\log 2$ et $\log 2$ :

<!--en:0132f524-->
Les images générées restituent des silhouettes reconnaissables de vêtements (chemises, pantalons, chaussures, sacs), quoique entachées d'un bruit granulaire au niveau des pixels car un MLP est dépourvu du biais inductif spatial des convolutions. Remarquez que, même au bout de 20 époques, la perte du discriminateur ($\sim 1.05$) demeure en deçà de sa valeur d'équilibre $2\log 2 \approx 1.39$ et la perte du générateur ($\sim 1.4$) au-dessus de $\log 2 \approx 0.69$. Contrairement au cadre gaussien 2D, les seules courbes de perte sur des images ne permettent ni de distinguer une génération imparfaite d'un surapprentissage du discriminateur (exercice :exref:`ex_gan-finite-sample-critic`), ni de savoir si toutes les catégories de vêtements sont couvertes uniformément (exercice :exref:`ex_gan-class-coverage`).

<!--en:30ac03ff-->
## Résumé

<!--en:89a0adac-->
Un réseau antagoniste génératif entraîne un générateur implicite $x' = G(z)$ sans vraisemblance explicite en l'associant à un discriminateur (ou critique) $D$ qui sépare les données réelles $x \sim p$ des échantillons générés $x' \sim q$. Sous la perte logarithmique binaire, le logit du discriminateur optimal restitue le logarithme du rapport de densités $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, et la fonction de valeur optimale se réduit à $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$, où $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ est l'information mutuelle entre un échantillon issu de $m = (p + q)/2$ et son étiquette de source. Lorsque les échantillons générés sont rejetés avec certitude ($D(x') \ll 0$), le poids minimax littéral du générateur $w_{\textrm{sat}}(x') = \sigma(D(x'))$ s'annule exponentiellement, tandis que la perte non saturante du générateur $-\mathbb{E}[\log \sigma(D(G(z)))]$ maintient un poids proche de l'unité $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$. Face à un discriminateur optimal, la perte non saturante descend $2\,D_{\textrm{KL}}(m \,\|\, p)$, qui pénalise lourdement les échantillons hors du support tout en n'infligeant qu'une pénalité bornée aux modes abandonnés.

<!--en:2294243a-->
## Exercices

<!--en:a8f99211-->
1. **Excès de perte et constante additive.** Posons $\eta = p / (p + q)$ et notons $D_{\textrm{b}}(a \,\|\, u)$ la divergence KL entre deux lois de Bernoulli de paramètres respectifs $a$ et $u$.
    1. Montrez que tout critique vérifie $V(D^\star) - V(D) = 2\, \mathbb{E}_{m}\big[D_{\textrm{b}}(\eta \,\|\, \sigma(D))\big]$, de sorte que $D^\star$ est l'unique maximiseur de l':eqref:`eq_gan_V` à un ensemble $m$-négligeable près.
    1. Déduisez-en que $V(D^\star + b) < V(D^\star)$ pour toute constante $b \neq 0$.
    1. Effectuez un développement au second ordre en $b$ pour établir que

       $$V(D^\star + b) - V(D^\star) = -\frac{b^2}{2} \int \frac{p q}{p + q}\, dx + O(b^3),$$

       avec un coefficient compris dans $[0, \tfrac12]$. Lorsque $p$ et $q$ sont presque disjointes, avec quelle précision un échantillon fini fixe-t-il la constante additive de $D$ ?
   :exlabel:`ex_gan-log-loss-game-identifies`

<!--en:df5e90a9-->
1. **Supports de mesure nulle.**
    1. Un générateur $G(z) = z v + \mu_q$ à variable latente 1D $z \in \mathbb{R}$ place ses échantillons sur une droite de $\mathbb{R}^2$. Montrez que $\mathrm{JS}(p, q) = \log 2$ face à la distribution gaussienne 2D des données $p = \mathcal{N}(\mu_p, A^\top A)$ quels que soient $v$ et $\mu_q$.
    1. Montrez que $\mathrm{JS}(\hat p, q) = \log 2$ pour la distribution empirique $\hat p$ des 1000 points d'entraînement et toute densité continue $q$ (y compris $q = p$).
    1. Pour un critique $\kappa$-lipschitzien $D$, utilisez la dualité de Kantorovich–Rubinstein (:numref:`sec_mdl-optimal-transport`) pour montrer que remplacer $p$ par $\hat p$ dans l':eqref:`eq_gan_V` modifie $V(D)$ d'au plus $\kappa\, W_1(\hat p, p)$. Pourquoi la restriction de la constante de Lipschitz rend-elle informatif l'entraînement sur des échantillons empiriques ?
   :exlabel:`ex_gan-measure-zero-supports`

<!--en:39a88df8-->
1. [code] **Activations saturantes dans le critique.** ● Remplacez les activations leaky-ReLU dans `make_nets` par des unités $\tanh$ et des largeurs cachées de 5 et 3.
    1. Relancez la branche non saturante de la :numref:`subsec_gan_saturation` sur cinq graines aléatoires et relevez la valeur finale de $D_{\textrm{KL}}(q \,\|\, p)$ ainsi que la perte du critique.
    1. Sur une exécution bloquée, inspectez les activations cachées et $\|\nabla_x D(x)\|$ sur les échantillons réels et générés. Pourquoi la saturation des unités cachées du critique empêche-t-elle la perte non saturante du générateur de converger ?
    1. Tant un générateur ayant convergé ($q = p$) qu'un critique constant ($D(x) = 0$) produisent une perte du critique égale à $2\log 2$. Quel outil de diagnostic de cette section permet de les distinguer ?
   :exlabel:`ex_gan-dead-critic`

<!--en:3a3e1670-->
1. [code] **Couverture des classes du générateur Fashion-MNIST.** ●
    1. Entraînez LeNet (:numref:`sec_lenet`) sur Fashion-MNIST, classez 1000 échantillons issus de `net_G_img` et comparez l'histogramme des classes prédites à la loi uniforme des données.
    1. Répétez l'opération pour des générateurs entraînés pendant 5 et 40 époques. Un entraînement prolongé rend-il la distribution des classes plus uniforme ?
    1. Comment la classification forcée en 10 classes biaise-t-elle l'histogramme lorsque certaines images générées sont floues ou ambiguës ? Reliez vos observations à l'abandon de modes (:numref:`subsec_gan_mode_dropping`).
   :exlabel:`ex_gan-class-coverage`

<!--en:ebbd189e-->
1. **Poids du générateur et divergences associées.** ●● Une perte du générateur $\mathbb{E}_z[g(D(G(z)))]$ face à un critique $D$ fixé admet pour gradient $-\mathbb{E}_z[w(D)\, \nabla_\theta D(G(z))]$, où $w = -g'$. Supposons $D$ maintenu au logarithme optimal du rapport de densités $\lambda = \log(p / q_{\theta_0})$ associé au générateur courant $q_{\theta_0}$, et posons $\rho = e^D = p / q_{\theta_0}$.
    1. À l'aide de $\int \nabla_\theta q_\theta = 0$, montrez que la perte non pondérée $\mathbb{E}_z[-D(G(z))]$ ($w = 1$) a pour gradient $\nabla_\theta D_{\textrm{KL}}(q_\theta \,\|\, p)$ en $\theta = \theta_0$.
    1. Pour la $f$-divergence $D_f(p \,\|\, q_\theta) = \mathbb{E}_{q_\theta}[f(p/q_\theta)]$ (:numref:`sec_mdl-f-divergences`), montrez que $\nabla_\theta D_f\big|_{\theta_0} = -\mathbb{E}_z\big[\rho^2 f''(\rho)\, \nabla_\theta D(G(z))\big]$, de sorte qu'une fonction de pondération $w$ correspond à la $f$-divergence vérifiant $\rho^2 f''(\rho) = w(\log \rho)$.
    1. Identifiez les divergences associées à $w_{\textrm{sat}}$, $w = 1$, $w(t) = e^t$ :cite:`Goodfellow.2016` et $w_{\textrm{ns}}$ (théorème 2.5 dans :citet:`Arjovsky.Bottou.2017`).
    1. Utilisez l':eqref:`eq_gan_ns_divergence` pour évaluer $2\,D_{\textrm{KL}}(m \,\|\, p)$ lorsque $p$ comporte $K$ modes disjoints équiprobables et que $q$ n'en couvre qu'un seul, puis comparez sa croissance en $K$ à celle de $D_{\textrm{KL}}(q \,\|\, p) = \log K$.

   *Adapté du cours de Stefano Ermon et Aditya Grover, [CS236: Deep Generative Models](https://cs236.stanford.edu).*
   :exlabel:`ex_gan-generator-weight-divergences`

<!--en:cf73283c-->
1. [extended] **Échantillons finis et capacité du critique.** ●● Lorsque la taille de l'échantillon dépasse le nombre de paramètres du critique d'un facteur $\tilde O(1/\epsilon^2)$, la valeur empirique du critique se concentre à $\epsilon$ près autour de sa valeur en population :cite:`Arora.Ge.Liang.ea.2017`. Fixez le générateur à la vraie loi des données ($G(z) = z A + \mu_p$, de sorte que $q = p$).
    1. Entraînez des critiques à 2 couches cachées de largeurs 4, 16, 128 et 1024 sur $n \in \{100, 1000, 10000\}$ points d'entraînement fixes tirés de $p$ (Adam à $10^{-3}$, 4000 pas avec une taille du lot de 256). Tracez l'écart de généralisation entre la perte d'entraînement et la perte en population sur de nouveaux tirages en fonction du nombre de paramètres.
    1. Le critique Fashion-MNIST de la :numref:`subsec_gan_fashion_mnist` compte $\sim 530{,}000$ paramètres et s'entraîne sur 60 000 images. Concevez et exécutez un test exploitant le jeu de test de Fashion-MNIST pour déterminer si sa perte inférieure à $2\log 2$ traduit une mémorisation du jeu d'entraînement ou un écart réel entre $p$ et $q$.
   :exlabel:`ex_gan-finite-sample-critic`

<!--en:e52af3d9-->
[Discussions](https://d2l.discourse.group/t/36808)

<!--en:a05054a7-->
Réseaux antagonistes génératifs : jeu minimax à deux joueurs<br>**générateurs implicites · critique à perte logarithmique binaire · logarithme optimal du rapport de densités · saturation de Jensen–Shannon · perte non saturante et abandon de modes**

<!--en:56791630-->
::: {.slide title="Générateurs implicites et limites de la vraisemblance"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:f664bbb6-->
L'estimation par maximum de vraisemblance impose d'évaluer $\log q_\theta(x)$ en chaque observation d'entraînement, tandis qu'un **générateur implicite** définit directement une distribution par un programme d'échantillonnage $x' = G_\theta(z)$ avec $z \sim \mathcal{N}(0, I_{d_z})$ :

<!--en:84b5fc0e-->
- **Support singulier ($d_z \ll d_x$) :** projeter $d_z = 100$ variables gaussiennes vers $d_x = 784$ pixels Fashion-MNIST concentre $q_\theta$ sur une variété de dimension $100$ dépourvue de densité sur $\mathbb{R}^{784}$ (et de déterminant jacobien calculable).

<!--en:6a399338-->
- **Forte vraisemblance $\neq$ échantillons réalistes (Theis et al., 2016) :** le mélange $\tilde{p}(x) = 0.01\,p_{\textrm{data}}(x) + 0.99\,p_{\textrm{noise}}(x)$ vérifie $\log \tilde{p}(x) \ge \log p_{\textrm{data}}(x) - \log 100$, restant à moins de **$4.6$ nats** de la vraie distribution tout en produisant **$99\%$ de bruit**.

<!--en:33c6ce76-->
::: {.slide title="Comparaison à deux échantillons par un classifieur binaire"}

<!--en:e6b8ea39-->
[L'architecture minimax]{.kicker}

<!--en:6b3b477e-->
Tout comme un classifieur de domaine détecte un décalage des covariables entre entrées d'entraînement et de test, un GAN entraîne un **discriminateur (critique)** binaire $D: \mathcal{X} \to \mathbb{R}$ à séparer les données réelles des échantillons générés :

<!--en:f8be1a3c-->
- **Protocole de mélange équilibré :** tirer l'étiquette de source $y \sim \textrm{Bernoulli}(\frac{1}{2})$. Si $y = 1$, échantillonner $x \sim p$ (données réelles) ; si $y = 0$, échantillonner $x' = G(z) \sim q$ (générateur). Les échantillons réunis suivent $m(x) = \frac{1}{2}(p(x) + q(x))$.

<!--en:ea56a1c0-->
- **Logit de réalisme $D(x)$ :** l'application de la sigmoïde logistique $\sigma(t) = 1/(1 + e^{-t})$ transforme le score non contraint $D(x)$ du critique en une estimation de la probabilité a posteriori $P(y = 1 \mid x)$.

<!--en:ab0ade6a-->
- **Mises à jour alternées :** $D$ ajuste ses poids pour classer les mini-lots réels et factices ; $G$ ajuste ses poids à l'aide des gradients rétropropagés à travers $D$.

<!--en:63b372d5-->
::: {.slide title="L'objectif minimax de perte logarithmique binaire"}

<!--en:9f50dd3b-->
[Formulation]{.kicker}

<!--en:38aec3d9-->
- **Discriminateur ($\max_D V(D)$) :** pousse $D(x) > 0$ sur les données réelles $x \sim p$ et $D(x') < 0$ sur les échantillons générés $x' \sim q$.

<!--en:0a9d0b37-->
- **Générateur ($\min_G \max_D V(D)$) :** déplace $x' = G(z)$ dans le sens croissant de $D$ pour rendre les tirages générés indiscernables des données réelles.

<!--en:d291b823-->
- **Référence aléatoire ($D = 0$) :** prédit $\sigma(0) = \frac{1}{2}$ partout, ce qui donne $V(0) = -2\log 2 \approx -1.386$.

<!--en:1b547b6c-->
::: {.slide title="Établir le critique optimal : logarithme du rapport de densités"}

<!--en:aa142bcf-->
[Optimalité ponctuelle]{.kicker}

<!--en:79a7bbe8-->
- **Découplage ponctuel :** en posant $u = \sigma(D(x)) \in (0, 1)$, la maximisation de $p(x)\log u + q(x)\log(1 - u)$ conduit à $\frac{p(x)}{u} = \frac{q(x)}{1 - u}$.

<!--en:4108d7a4-->
- **Logarithme exact du rapport de densités :** l'inversion de la sigmoïde logistique restitue $D^\star(x) = \log(p(x)/q(x)) = \lambda(x)$.

<!--en:3b68fbc6-->
- **Seuil nul fixé :** $D^\star(x) > 0 \iff p(x) > q(x)$, et $D^\star(x) = 0$ partout si et seulement si $q = p$.

<!--en:f4d569e0-->
::: {.slide title="Exemple résolu : critique optimal pour deux gaussiennes"}

<!--en:310792c1-->
[Intuition analytique]{.kicker}

<!--en:5ed205f8-->
- **Décalage à variances égales ($p = \mathcal{N}(0, 1)$, $q = \mathcal{N}(\mu, 1)$) :** les termes quadratiques en $x^2/2$ s'annulent, laissant un critique **affine** qui change de signe au point médian $x = \mu/2$.

<!--en:21d18887-->
- **Covariances distinctes ($\Sigma_p \neq \Sigma_q$) :** le logarithme du rapport de densités conserve le terme quadratique $-\frac{1}{2}x^\top(\Sigma_p^{-1} - \Sigma_q^{-1})x$, ce qui exige un réseau de neurones **non linéaire** (p. ex., un MLP à unités leaky-ReLU).

<!--en:002f7b06-->
::: {.slide title="Valeur minimax et divergence de Jensen–Shannon"}

<!--en:dc61838f-->
[Objectif en population]{.kicker}

<!--en:42b3708c-->
- **Substitution de $\sigma(D^\star) = \frac{p}{2m}$ :** avec le mélange $m = \frac{1}{2}(p + q)$, la fonction de valeur optimale se réduit à la **divergence de Jensen–Shannon** $\mathrm{JS}(p, q)$.

<!--en:d9e766ad-->
- **Équilibre global unique ($q = p$) :** puisque $\mathrm{JS}(p, q) \ge 0$ avec égalité si et seulement si $q = p$, minimiser $\max_D V(D)$ restitue de façon unique $q = p$ à la valeur $-2\log 2$.

<!--en:4a441158-->
::: {.slide title="Point de vue de la théorie de l'information et saturation de JS"}

<!--en:203f9717-->
[Écueil des supports disjoints]{.kicker}

<!--en:6151a0e5-->
- **Identité d'information mutuelle :** $\mathrm{JS}(p, q)$ est égale à l'information mutuelle $I(x; y)$ entre un tirage $x \sim m$ et son étiquette de source binaire $y \in \{0, 1\}$.

<!--en:dde14054-->
- **Pourquoi $\mathrm{JS}$ sature en grande dimension :** lorsque $p$ et $q$ reposent sur des variétés disjointes de basse dimension, chaque échantillon révèle avec certitude son étiquette $y$, figeant $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nats avec une pente nulle.

<!--en:9d7abb0f-->
::: {.slide title="Gradients du générateur : forme saturante face à la forme non saturante"}

<!--en:e20a71f9-->
[Repondération du gradient]{.kicker}

<!--en:2a48655e-->
En pratique, le générateur effectue un pas de gradient face à un critique $D$ fixé. Les deux pertes du générateur poussent chaque échantillon $x' = G_\theta(z)$ suivant la même direction spatiale $\nabla_\theta D(G_\theta(z))$ et ne diffèrent que par leur poids scalaire :

<!--en:35cfc4ae-->
- **Perte minimax saturante** ($\min_\theta \mathbb{E}_z[\log \sigma(-D(x'))]$) :
  $$\nabla_\theta \mathcal{L}_{\textrm{sat}} = -\mathbb{E}_z\Big[\underbrace{\sigma(D(x'))}_{w_{\textrm{sat}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  Lorsque $D$ rejette $x'$ ($D(x') \ll 0$), $w_{\textrm{sat}}(x') \approx e^{D(x')} \to 0$.

<!--en:b99296f0-->
- **Perte non saturante** ($\min_\theta -\mathbb{E}_z[\log \sigma(D(x'))]$) :
  $$\nabla_\theta \mathcal{L}_{\textrm{ns}} = -\mathbb{E}_z\Big[\underbrace{\sigma(-D(x'))}_{w_{\textrm{ns}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  Pour les échantillons rejetés, $w_{\textrm{ns}}(x') \to 1$ ($w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$, soit un poids $20\times$ supérieur en $D = -3$ et $148\times$ en $D = -5$).

<!--en:daae955c-->
::: {.slide title="Divergence effective de la perte non saturante"}

<!--en:e6be057a-->
[KL inverse adoucie]{.kicker}

<!--en:76ab0b59-->
- **Identité par le théorème de l'enveloppe :** à l'aide de $-\log\sigma(D) = -D - \log\sigma(-D)$ en $D = \lambda = \log(p/q)$, la perte non saturante du générateur descend la **divergence KL inverse adoucie** $2\,D_{\textrm{KL}}(m \,\|\, p)$.

<!--en:552f0a4f-->
- **Pénalité asymétrique :** les échantillons parasites ($q > 0$ là où $p = 0$) subissent un coût **infini** ($m\log(m/0) = \infty$), tandis que les modes de données omis ($q = 0$ là où $p > 0$) n'apportent qu'un intégrande fini $\tfrac{p}{2}\log\tfrac{1}{2}$, de sorte qu'abandonner un mode sur deux ne coûte qu'environ $\approx 0.26$ nats.

<!--en:8af4142d-->
::: {.slide title="Abandon de modes : pourquoi perdre la moitié des données coûte si peu"}

<!--en:596f0a96-->
[Analyse du mode de défaillance]{.kicker}

<!--en:9fb666c0-->
- **Abandon de 1 mode équiprobable sur 2 ($q = 2p$ sur le mode 1, $q = 0$ sur le mode 2) :**
  - Le maximum de vraisemblance $D_{\textrm{KL}}(p \,\|\, q) = \infty$ interdit strictement d'omettre un mode.
  - Le GAN non saturant ne facture que $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.262$ nats (et $\mathrm{JS} \approx 0.216$ nats) pour ignorer la moitié du jeu de données.

<!--en:597c5f0a-->
- **Gradient de rappel local nul :** sur le mode couvert, $D^\star(x) = \log(p/2p) = -\log 2$ est constant sur $\operatorname{supp}(q)$, si bien que $\nabla_x D^\star(G(z)) = \mathbf{0}$ n'exerce aucune attraction vers le mode manquant.

<!--en:7144e1dc-->
::: {.slide title="Implémenter les pas alternés du critique et du générateur" layout="tight"}

<!--en:873e9ee9-->
[Implémentation avec le framework]{.kicker}

<!--en:fc334844-->
`update_D` détache les échantillons générés afin qu'aucun gradient ne remonte dans `net_G`, tandis que `update_G` recalcule les scores du critique après le demi-pas de `net_D` et minimise l'entropie croisée non saturante avec l'étiquette cible $1$ :

<!--en:5b36c026-->
::: {.slide title="Implémenter les pas alternés du critique et du générateur (suite)" layout="tight"}

<!--en:873e9ee9-2-->
[Implémentation avec le framework]{.kicker}

<!--en:2b503990-->
::: {.slide title="La boucle d'entraînement alterné du GAN" only="pytorch"}

<!--en:d7e2024d-->
[Infrastructure d'entraînement]{.kicker}

<!--en:f84e15b8-->
`train_gan` alterne `update_D` et `step_G` sur les mini-lots à l'aide d'Adam avec un momentum réduit $\beta_1 = 0.5$ (Radford et al., 2015), afin que les estimations du premier moment s'adaptent rapidement à l'évolution de l'adversaire :

<!--en:3d9ecd5c-->
::: {.slide title="La boucle d'entraînement alterné du GAN (suite)" only="pytorch"}

<!--en:d7e2024d-2-->
[Infrastructure d'entraînement]{.kicker}

<!--en:c0087243-->
Chaque mini-lot tire de nouveaux vecteurs latents, effectue un pas du critique puis un pas du générateur, et cumule les pertes sur le périphérique de calcul :

<!--en:6908984b-->
::: {.slide title="La boucle d'entraînement alterné du GAN" only="jax"}

<!--en:d7e2024d-3-->
[Infrastructure d'entraînement]{.kicker}

<!--en:f84e15b8-2-->
`train_gan` alterne `update_D` et `step_G` sur les mini-lots à l'aide d'Adam avec un momentum réduit $\beta_1 = 0.5$ (Radford et al., 2015), afin que les estimations du premier moment s'adaptent rapidement à l'évolution de l'adversaire :

<!--en:9a58562a-->
::: {.slide title="La boucle d'entraînement alterné du GAN (suite)" only="jax"}

<!--en:d7e2024d-4-->
[Infrastructure d'entraînement]{.kicker}

<!--en:c0087243-2-->
Chaque mini-lot tire de nouveaux vecteurs latents, effectue un pas du critique puis un pas du générateur, et cumule les pertes sur le périphérique de calcul :

<!--en:39216bea-->
::: {.slide title="Banc d'essai 1 : générateur linéaire sur une gaussienne 2D inclinée"}

<!--en:e3a422f9-->
[Vérification analytique]{.kicker}

<!--en:1baf7ead-->
Pour tester quantitativement les prédictions théoriques, on génère $1{,}000$ points selon $x = zA + b$ ($z \sim \mathcal{N}(0, I_2)$) de sorte que $p = \mathcal{N}(b, A^\top A)$, et on entraîne une unique couche linéaire $G(z) = zA_q + \mu_q$ :

<!--en:4ab4f9f3-->
- **Loi gaussienne analytique exacte $q$ :** comme $G$ est linéaire, $q = \mathcal{N}(\mu_q, A_q^\top A_q)$ possède une moyenne et une covariance exactes à chaque pas d'entraînement, bien que l'entraînement n'évalue jamais $q(x)$.

<!--en:7761c022-->
- **Nécessité d'un critique non linéaire :** comme $\Sigma_p \neq \Sigma_q$, le vrai logarithme du rapport de densités $\lambda(x) = \log(p(x)/q(x))$ est quadratique en $x$, ce qui requiert un critique MLP à 3 couches et unités leaky-ReLU ($2 \to 16 \to 16 \to 1$, pente $0.2$).

<!--en:0627d10f-->
::: {.slide title="Convergence vers l'équilibre sur la gaussienne 2D"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:0246a421-->
Un entraînement sur $20$ époques avec une taille du lot de $8$ (`lr_D = 0.05`, `lr_G = 0.005` pour que le critique suive sa meilleure réponse) amène les deux pertes à leurs valeurs théoriques d'équilibre en moins de $10$ époques :

<!--en:515b310e-->
- **Niveaux de perte à l'équilibre :** la perte du critique $-V(D)$ remonte jusqu'à $2\log 2 \approx 1.386$ (tirage aléatoire), et celle du générateur se stabilise à $\log 2 \approx 0.693$.

<!--en:555f43b4-->
- **Ajustement exact en nats :** l'évaluation analytique de la divergence KL gaussienne multivariée confirme que $D_{\textrm{KL}}(q \,\|\, p)$ chute de $7.5\text{--}7.9$ nats à l'initialisation jusqu'à $0.02\text{--}0.06$ nats :

<!--en:e982d74e-->
::: {.slide title="Le critique entraîné restitue-t-il log(p/q) ?"}

<!--en:94749d80-->
[Vérification du rapport de densités]{.kicker}

<!--en:e9aef6fa-->
Figer un générateur perturbé $q$ ($D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ nats) et entraîner face à lui un nouveau critique à unités leaky-ReLU pendant $2{,}000$ pas permet de tester si $D(x)$ restitue le logarithme analytique du rapport de densités $\lambda(x) = \log(p(x)/q(x))$ :

<!--en:cb51a299-->
- **Forte exactitude là où les échantillons se recouvrent :** sur $200$ points réels et $200$ points générés, $D(x)$ suit $\lambda(x)$ avec une corrélation $\approx 0.98$ et une variance expliquée $R^2 > 0.90$ :

<!--en:a05c970d-->
- **Pourquoi les queues négatives extrêmes s'aplatissent ($\lambda \ll 0$) :** le réseau affine par morceaux à unités leaky-ReLU extrapole linéairement plutôt que quadratiquement dans les queues et, dès que $D(x') \ll 0$, le gradient de perte logarithmique du critique $\sigma(D(x')) \approx e^{D(x')}$ s'annule.

<!--en:4a7f9131-->
::: {.slide title="Perte saturante face à la perte non saturante loin des données"}

<!--en:337d8cee-->
[Ablation contrôlée]{.kicker}

<!--en:4cf9c11d-->
Décaler le biais initial du générateur de $(-6, 6)$ place $q$ à environ $8$ unités des données ($D_{\textrm{KL}}(q \,\|\, p) \approx 345$ nats). Exécuter trois graines par variante sur des mini-lots identiques isole l'effet de la pondération du générateur :

<!--en:f3f1e1fe-->
- Dès l'époque $2$, les deux critiques séparent aisément les nuages éloignés ($D(x') \ll 0$, perte du critique $\approx 0$).

<!--en:0bffb05a-->
- **Générateur saturant ($w_{\textrm{sat}} = \sigma(D(x')) \approx 0$) :** stagne complètement près de son point de départ (toujours à $335\text{--}340$ nats au bout de 20 époques).

<!--en:4649e9b3-->
- **Générateur non saturant ($w_{\textrm{ns}} = \sigma(-D(x')) \approx 1$) :** préserve la pente spatiale $\nabla_x D(x')$ du critique leaky-ReLU et converge à quelques centièmes de nat près.

<!--en:7891f162-->
::: {.slide title="Passage à l'échelle : GAN à MLP sur les images Fashion-MNIST"}

<!--en:70f46527-->
[Synthèse en grande dimension]{.kicker}

<!--en:1ba5b30c-->
Sur $60{,}000$ images Fashion-MNIST ($28 \times 28 = 784$ pixels ramenés dans $[-1, 1]$), entraînement de MLP à unités leaky-ReLU ($G$ : $100 \to 256 \to 512 \to 784$ avec $\tanh$ ; $D$ : $784 \to 512 \to 256 \to 1$) pendant $20$ époques (Adam $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$, taille du lot $64$) :

<!--en:8f3d8f35-->
- **Qualité visuelle :** le générateur à MLP saisit des silhouettes reconnaissables de vêtements (pantalons, chemises, chaussures, sacs), mais avec une texture pixelisée granuleuse car les couches denses ignorent la localité spatiale 2D.

<!--en:9c52226f-->
- **Écart persistant par rapport à l'équilibre :** au bout de $20$ époques, la perte du critique ($\sim 1.05$) reste sous $2\log 2 \approx 1.39$ et la perte du générateur ($\sim 1.4$) au-dessus de $\log 2 \approx 0.69$.

<!--en:44c64906-->
- **Ambiguïté diagnostique :** sans densités analytiques, les seules courbes de perte ne permettent pas de départager une génération imparfaite d'une mémorisation par le critique ou de classes de vêtements omises.

<!--en:443611b0-->
::: {.slide title="Vérification des acquis : critiques optimaux et poids de gradient"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:c0662d79-->
Vérifier la maîtrise de l'analyse classique du GAN minimax :

<!--en:5b39da61-->
1. **Rapport des poids de gradient :** un échantillon généré reçoit un logit du discriminateur $D(x') = -5$. Par quel facteur son poids de gradient par échantillon est-il plus grand sous la perte non saturante que sous la perte minimax saturante ?

<!--en:503d8f60-->
2. **Interprétation d'une perte du critique à l'équilibre :** à l'issue d'un entraînement, la perte du discriminateur affiche $2\log 2 \approx 1.386$. Cela garantit-il que la distribution $q$ du générateur coïncide avec la distribution $p$ des données ?

<!--en:bb3f1034-->
3. **Saturation des unités cachées du critique :** si l'on remplace les activations leaky-ReLU du critique par des unités $\tanh$ sur le problème gaussien à départ éloigné, pourquoi même le générateur non saturant stagne-t-il ?

<!--en:557b98b6-->
**Réponses :**

<!--en:e9aab23e-->
1. Le rapport des poids vaut $\frac{w_{\textrm{ns}}(x')}{w_{\textrm{sat}}(x')} = \frac{\sigma(-D(x'))}{\sigma(D(x'))}$ $= e^{-D(x')} = e^5 \approx \mathbf{148.4\times}$ (et $e^3 \approx 20.1\times$ en $D(x') = -3$).

<!--en:aa6408b7-->
2. **Non.** Tout critique identiquement nul $D(x) = 0$ (p. ex., un critique sous-entraîné, inactif ou fortement pénalisé) atteint la perte $2\log 2$, quel que soit l'éloignement entre $q$ et $p$. Il faut évaluer directement les échantillons ou les distances dans l'espace des caractéristiques.

<!--en:8b4e2c35-->
3. Le poids non saturant $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ ne fait que redimensionner le gradient spatial $\nabla_\theta D(G_\theta(z))$. Si les unités cachées internes $\tanh$ du critique saturent en $\pm 1$, alors $\nabla_x D(x') \approx \mathbf{0}$ et $1 \times \mathbf{0} = \mathbf{0}$.

<!--en:bd595cb9-->
::: {.slide title="Résumé : le cadre classique du GAN minimax"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:b2deb230-->
| Concept / Composant | Expression mathématique | Équilibre / Domaine | Rôle pratique et écueils |

<!--en:a5240a60-->
| **Fonction de valeur minimax** | $V(D) = \mathbb{E}_p[\log\sigma(D(x))] + \mathbb{E}_q[\log\sigma(-D(x'))]$ | $V(D^\star) = -2\log 2 \approx -1.386$ | Entropie croisée binaire sur des tirages équilibrés réels/factices |

<!--en:c4d5fb5c-->
| **Logit du critique optimal** | $D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$ | $D^\star(x) = 0 \iff q(x) = p(x)$ | Estime le logarithme du rapport de densités à partir des seuls échantillons |

<!--en:254f73a9-->
| **Divergence en population** | $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ | $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ | Sature à $\log 2$ dès que les supports sont disjoints |

<!--en:90e38f4d-->
| **Poids saturant de $G$** | $w_{\textrm{sat}}(x') = \sigma(D(x'))$ | $w_{\textrm{sat}} = \frac{1}{2}$ en $D = 0$ | Décroît en $e^{D(x')} \to 0$ lorsque $D(x') \ll 0$ ; stagne loin des données |

<!--en:28de8998-->
| **Perte non saturante de $G$** | $-\mathbb{E}_z[\log\sigma(D(G(z)))]$, $\;w_{\textrm{ns}}(x') = \sigma(-D(x'))$ | Descend $2\,D_{\textrm{KL}}(m \,\|\, p)$ en $D^\star$ | Conserve un poids unitaire lorsque $D(x') \ll 0$ ; standard en pratique |

<!--en:96f1a3b9-->
| **Abandon de modes** | $q$ couvre un sous-ensemble des modes de $p$ | Ne coûte qu'environ $\approx 0.26$ nats pour la moitié de $p$ | $\nabla_x D^\star = \mathbf{0}$ sur les modes couverts n'exerce aucune attraction vers les modes omis |
