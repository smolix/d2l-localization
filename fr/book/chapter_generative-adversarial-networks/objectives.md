<!--en:b0bebc98-->
# Objectifs antagonistes et divergences

<!--en:f7a226f3-->
La plupart des implémentations de GAN proposent plusieurs objectifs d'entraînement interchangeables : perte logistique non saturante, moindres carrés (LSGAN), perte charnière (hinge) et perte de Wasserstein. La :numref:`sec_basic_gan` a analysé l'objectif logistique, montrant que son discriminateur optimal restitue le logarithme du rapport de densités $\lambda(x) = \log(p(x)/q(x))$ et que sa valeur minimax est la divergence de Jensen–Shannon, une quantité qui sature dès que les supports de $p$ et de $q$ cessent de se recouvrir. Quelles divergences mesurent les autres objectifs ? Et lorsque les échantillons générés se trouvent loin des données, la disparition du gradient provient-elle de la fonction de perte, de l'architecture du critique ou de la divergence sous-jacente ?

<!--en:1f477316-->
Chaque objectif de cette famille modifie soit les fonctions de gain appliquées aux sorties du critique, soit la classe de fonctions $\mathcal{T}$ sur laquelle optimise le critique. Des critiques non contraints associés à des pertes de classification évaluent des $f$-divergences, qui ne dépendent que du rapport ponctuel des densités $p(x)/q(x)$. Contraindre à l'inverse le critique à une classe de fonctions régulières munie de gains linéaires conduit à des *métriques de probabilité intégrales* (IPM), telles que la divergence maximale en moyenne (MMD) et la distance de Wasserstein-1 ($W_1$), qui demeurent sensibles aux distances spatiales même lorsque les supports sont disjoints. Nous établissons ci-dessous ces deux familles et comparons leur comportement sur des gaussiennes 1D séparées ainsi que sur un mélange de gaussiennes 2D.

<!--en:7e9338cb-->
## Un schéma général

<!--en:e7777891-->
Dans la :numref:`sec_basic_gan`, le critique recevait $\log \sigma(D(x))$ sur les échantillons réels $x \sim p$ et $\log \sigma(-D(x'))$ sur les échantillons générés $x' \sim q$. En remplaçant ces termes de log-vraisemblance par des fonctions de gain générales $\ell_p$ et $\ell_q$ sur une classe de critiques $\mathcal{T}$, on obtient l'écart antagoniste général :

<!--en:3f48aaea-->
Poser $\ell_p(t) = \log \sigma(t)$ et $\ell_q(t) = \log \sigma(-t)$ avec $\mathcal{T}$ non contraint permet de retrouver $2\,\mathrm{JS}(p, q) - 2\log 2$. Dans toute cette section, le critique maximise la somme des gains espérés (ou, de manière équivalente, minimise l'opposé des gains, que nous appelons perte du critique).

<!--en:25de18c5-->
Le :numref:`tab_gan_objective_families` organise les objectifs étudiés dans ce chapitre selon deux axes : le fait que le critique évalue des échantillons individuels ou des paires réel–généré, et le caractère non contraint ou régularisé de la classe de critiques $\mathcal{T}$.

<!--en:8659ed60-->
:Taxonomie des objectifs antagonistes selon l'entrée du critique et la contrainte sur la classe de fonctions.

<!--en:75ec0b3e-->
| | critique non contraint | critique contraint ou pénalisé |

<!--en:e56c1697-->
| **critique par échantillon individuel** | pertes de classification (logistique, moindres carrés, charnière) $\to$ $f$-divergences de $p/q$ | gains linéaires sur une boule de RKHS (MMD) ou une boule lipschitzienne ($W_1$) ; perte charnière avec normalisation spectrale |

<!--en:5c5dbbe8-->
| **critique par paires** | perte d'appariement relativiste (RpGAN, :numref:`sec_gan_relativistic`) | perte d'appariement avec pénalités de gradient centrées en zéro $R_1 + R_2$ (R3GAN, :numref:`sec_gan_convergence`, :numref:`sec_dcgan`) |

<!--en:eced794a-->
Remarquez que pour tout critique fixé $T$, l'espérance figurant dans l':eqref:`eq_gan_template` est linéaire en la distribution $q$. Comme le supremum d'une famille de fonctionnelles linéaires est convexe, $d(p, q)$ est toujours convexe par rapport à la mesure de probabilité $q$ à $p$ fixé. Toutefois, l'ensemble des distributions $\{q_\theta\}$ paramétrées par un réseau de neurones $G_\theta$ n'étant pas convexe, la convexité dans l'espace des mesures n'entraîne pas la convexité par rapport aux paramètres $\theta$ du générateur (exercice :exref:`ex_objectives-convexity-parameterization`).

<!--en:88d4aba8-->
## Pertes de classification et $f$-divergences

<!--en:9947de54-->
### Un exemple à deux issues

<!--en:5eed8745-->
Considérons un espace à deux issues (pile et face) muni de la loi des données $p = (\tfrac34, \tfrac14)$ et de la loi du générateur $q = (\tfrac14, \tfrac34)$, tirées avec une probabilité a priori égale à $\tfrac12$. Sachant l'issue observée, la probabilité a posteriori de Bayes qu'elle provienne de $p$ vaut $\eta = p/(p + q)$, soit $\tfrac34$ pour pile et $\tfrac14$ pour face. Une prédiction aveugle ($D = 0$) prédit $\tfrac12$ quelle que soit l'issue. La réduction de perte espérée procurée par l'observation de l'issue dépend de la perte de classification choisie :

<!--en:0ff1989c-->
- *Perte logarithmique* : la prédiction optimale $\eta$ atteint l'entropie binaire $H_b(\tfrac34) = 0.562$ nats contre $\log 2 = 0.693$ nats pour un pronostic aveugle, soit un gain de $0.131\text{ nats} = \mathrm{JS}(p, q)$.

<!--en:edfdd385-->
- *Erreur quadratique* sur les probabilités : prédire $\eta$ donne une perte espérée de $\tfrac34 \cdot \tfrac14 = \tfrac{3}{16}$ contre $\tfrac14$ en prédisant $\tfrac12$, soit un gain de $\tfrac{1}{16}$.

<!--en:998eb833-->
- *Perte charnière* sur un score $t$ : les scores optimaux $t = +1$ (pile) et $t = -1$ (face) atteignent une perte espérée de $2 \cdot \tfrac14 = \tfrac12$ contre $1$ en $t = 0$, soit un gain de $\tfrac12 = \mathrm{TV}(p, q) = \tfrac12 \sum |p - q|$.

<!--en:c3cf71c3-->
Chaque perte attribue une divergence positive distincte au même couple $(p, q)$ à partir de la même probabilité a posteriori $\eta$. Montrons maintenant que toute perte de classification fondée sur la marge définit une $f$-divergence.

<!--en:470f8b73-->
### Le gain sur le risque de Bayes

<!--en:20c50e8f-->
Les pertes de classification symétriques appliquent une même fonction de gain sur la marge $\ell$ à $D(x)$ sur les échantillons réels et à $-D(x')$ sur les échantillons générés ($\ell_p(t) = \ell(t)$, $\ell_q(t) = \ell(-t)$) :

<!--en:28a91d63-->
Ici, le score signé $t$ ($+D(x)$ sur les données réelles, $-D(x')$ sur les données générées) représente la *marge* de classification. En chaque point $x$, on a $p(x)\ell(t) + q(x)\ell(-t) = 2m(x)\big[\eta(x)\ell(t) + (1 - \eta(x))\ell(-t)\big]$, où $m = (p+q)/2$ et $\eta(x) = p(x)/(p(x)+q(x))$. La perte espérée ponctuelle minimale pour la probabilité a posteriori $\eta$ est le *risque de Bayes conditionnel* :

<!--en:d1b97b41-->
En tant qu'infimum de fonctions affines de $\eta$, $L(\eta)$ est concave sur $[0, 1]$. Un critique constant ($t = 0$) atteint le risque $L(\tfrac12)$. La réduction de risque procurée par l'observation de $x$ est le *gain sur le risque de Bayes* :

<!--en:ebfced29-->
qui détermine la valeur optimale $\sup_D V_\ell(D) = 2\Delta_\ell(p, q) - 2L(\tfrac12)$. D'après l'inégalité de Jensen et $\mathbb{E}_m[\eta] = \tfrac12$, on a $\Delta_\ell(p, q) \geq 0$.

<!--en:0e2a300a-->
### Gains sur le risque de Bayes et $f$-divergences

<!--en:6fef01ab-->
Rappelons d'après la :numref:`sec_mdl-f-divergences` qu'une $f$-divergence calcule la moyenne sous $q$ d'une fonction convexe $f$ (vérifiant $f(1) = 0$) appliquée au rapport de densités $\rho(x) = p(x)/q(x)$ : $D_f(p \,\|\, q) = \mathbb{E}_{x \sim q}[f(\rho(x))]$.

<!--en:8f70fb36-->
**Proposition.** *Si le risque de Bayes conditionnel $L$ est fini sur $[0, 1]$, alors*

<!--en:23e6a157-->
*où $f$ est convexe sur $[0, \infty)$ et vérifie $f(1) = 0$.*

<!--en:d3aa66ae-->
**Démonstration.** En posant $u = \rho = p/q$, il vient $m = q\,(u+1)/2$ et $\eta = u/(u+1)$, d'où

<!--en:c8ed785d-->
et en intégrant $L(\tfrac12) = \int q\, L(\tfrac12)$ sous le signe somme, on obtient $\Delta_\ell(p, q) = \mathbb{E}_q[f(\rho)]$. Écrire la fonction concave $L(v) = \inf_j \{\alpha_j v + \beta_j\}$ comme l'enveloppe inférieure de ses tangentes montre que $(u+1)L(u/(u+1)) = \inf_j \{\alpha_j u + \beta_j(u+1)\}$ est concave en $u$ ; par conséquent $f(u)$ est convexe, et $f(1) = L(\tfrac12) - L(\tfrac12) = 0$. $\blacksquare$

<!--en:891a5aec-->
Ainsi, toute perte de classification symétrique associée à un critique non contraint évalue une $f$-divergence, et son critique optimal $D^\star(x)$ s'exprime comme une *fonction de lien* monotone du logarithme du rapport de densités $\lambda(x) = \log(p(x)/q(x))$.

<!--en:1c965359-->
### Divergences des pertes de classification usuelles

<!--en:0fa5b553-->
Le :numref:`tab_gan_loss_divergences` récapitule quatre pertes de classification standards, leurs risques de Bayes conditionnels $L(\eta)$, leurs gains sur le risque de Bayes $\Delta_\ell(p, q)$, les fonctions de lien optimales $D^\star(\lambda)$ du critique, ainsi que les pertes pratiques du générateur qui leur sont associées.

<!--en:aa607e3f-->
:Pertes de classification avec critique non contraint : perte sur la marge $-\ell(t)$, risque de Bayes $L(\eta)$, gain sur le risque de Bayes $\Delta_\ell(p, q)$, lien optimal du critique $D^\star(\lambda)$ et perte pratique du générateur en $D = D(x')$.

<!--en:e7af48ed-->
| perte | perte sur la marge $-\ell(t)$ | risque de Bayes $L(\eta)$ | gain $\Delta_\ell(p,q)$ | lien optimal du critique | perte du générateur |

<!--en:62955b4c-->
| logistique | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p,q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:6ddefe3f-->
| moindres carrés (LSGAN) | $\tfrac14 (1 - t)^2$, $t = 2D - 1$ | $\eta(1-\eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac12 (D - 1)^2$ |

<!--en:b68a0e1d-->
| charnière quadratique | $\max(0, 1 - t)^2$ | $4\eta(1-\eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda/2)$ | $-D$ |

<!--en:18a93d8b-->
| charnière | $\max(0, 1 - t)$ | $2\min(\eta, 1-\eta)$ | $\mathrm{TV}(p,q)$ | $\operatorname{sign} \lambda$ | $-D$ |

<!--en:6388f2dc-->
Dans LSGAN :cite:`Mao.Li.Xie.ea.2017`, le critique effectue une régression vers les cibles $1$ (réel) et $0$ (généré), ce qui sous le changement $t = 2D - 1$ correspond à la perte quadratique sur la marge $\tfrac14(1 - t)^2$ et évalue le quart de la divergence de Vincze–Le Cam $\chi^2(p \,\|\, m) = \tfrac12 \int (p-q)^2/(p+q)$. La perte charnière :cite:`Lim.Ye.2017` évalue la variation totale $\mathrm{TV}(p, q) = \tfrac12 \int |p - q|$, et son critique optimal renvoie $\operatorname{sign} \lambda$ (toute valeur dans $[-1, 1]$ étant optimale en $\eta = \tfrac12$). La perte charnière quadratique partage la marge charnière et l'objectif $-D(x')$ du générateur, mais sa fonction de lien régulière $\tanh(\lambda/2)$ préserve l'amplitude de $\lambda$. En pratique, chaque perte recourt à un objectif non saturant pour le générateur (dernière colonne) qui partage l'équilibre $q = p$.

<!--en:cc8ec623-->
### La borne variationnelle de Fenchel–Young ($f$-GAN)

<!--en:e84895f9-->
Comme l':eqref:`eq_gan_margin` applique le même gain à $D$ et à $-D$, son risque de Bayes vérifie $L(\eta) = L(1 - \eta)$, de sorte que tout gain de classification $\Delta_\ell(p, q)$ est symétrique en $p$ et $q$ et majoré par $L(\tfrac12)$ (exercice :exref:`ex_objectives-divergences-a-loss-can-reach`). Atteindre des $f$-divergences asymétriques ou non bornées telles que la divergence KL directe $D_{\textrm{KL}}(p \,\|\, q)$ requiert des gains asymétriques $\ell_p \neq \ell_q$.

<!--en:4a6bb0e7-->
Soit $f^*(t) = \sup_u \{ut - f(u)\}$ la *conjuguée convexe* d'une fonction de divergence convexe $f$. D'après l'inégalité de Fenchel–Young, $f(u) \geq ut - f^*(t)$ pour tous $u, t$, avec égalité lorsque $t = f'(u)$. En posant $u = \rho(x) = p(x)/q(x)$ et $t = T(x)$ puis en prenant l'espérance sous $q$ (à l'aide de $\mathbb{E}_q[\rho\, T] = \mathbb{E}_p[T]$), on obtient la borne inférieure variationnelle des $f$-GAN :cite:`Nowozin.Cseke.Tomioka.2016` (:numref:`sec_mdl-f-gan-dual`) :

<!--en:9e3d719f-->
Cela correspond à notre schéma général de l':eqref:`eq_gan_template` avec $\ell_p(t) = t$ et $\ell_q(t) = -f^*(t)$, la borne étant exacte au critique optimal $T^\star(x) = f'(\rho(x))$ (exercice :exref:`ex_objectives-variational-bound-eqref-eq`). Pour la divergence KL directe, $f(u) = u \log u$ admet pour conjuguée $f^*(t) = e^{t-1}$ et pour critique optimal $T^\star(x) = 1 + \log \rho(x) = 1 + \lambda(x)$.

<!--en:868e7e2f-->
### Vérification empirique des fonctions de lien du critique

<!--en:55a85e78-->
Vérifions à présent que des critiques entraînés sous les objectifs logistique, des moindres carrés, charnière et de divergence KL directe apprennent bien leurs fonctions de lien théoriques respectives de $\lambda(x)$ : $\lambda$, $\sigma(\lambda)$, $\operatorname{sign} \lambda$ et $1 + \lambda$. Nous définissons $p$ comme un mélange uniforme de trois gaussiennes 2D et construisons un mélange perturbé $q$ à 3 composantes de manière à connaître analytiquement $\lambda(x)$ en tout point.

<!--en:78b24c83-->
Sur une grille fixe, une quadrature numérique fournit $\mathrm{JS}(p, q)$ pour tout mélange $q$ de cette forme. Plus loin dans la section, la même fonction évalue un générateur entraîné après chaque pas.

<!--en:81188469-->
La loi $q$ fixée à la main ne s'écarte des données que de quelques centièmes de nat, un désaccord de l'ordre de celui que rencontre un générateur en fin d'entraînement. Le critique est un petit réseau à unités leaky-ReLU doté de deux couches cachées de 64 unités.

<!--en:48ec9dd4-->
Chaque perte est stockée sous la forme d'une paire réunissant la perte du critique et celle du générateur du :numref:`tab_gan_loss_divergences`, toutes deux exprimées en fonction des scores `r` du critique sur un lot réel et `f` sur un lot généré.

<!--en:b921cfd1-->
Une fonction de lien décrit la meilleure réponse à une loi $q$ fixée ; nous entraînons donc un nouveau critique face à cette loi $q$ fixée pour trois des pertes, ainsi qu'un quatrième maximisant la borne de divergence KL directe $\mathbb{E}_p[T] - \mathbb{E}_q[e^{T-1}]$.

<!--en:08179a25-->
Nous évaluons chaque critique entraîné en 300 points tirés de $p$ et 300 points tirés de $q$, en traçant sa sortie en fonction du vrai logarithme du rapport de densités $\lambda(x)$ aux côtés de la fonction de lien théorique (courbe en tirets).

<!--en:3b107ff7-->
Les quatre réseaux suivent fidèlement leurs fonctions de lien théoriques de $\lambda(x)$ : l'identité $\lambda$, la sigmoïde $\sigma(\lambda)$, la fonction échelon $\operatorname{sign} \lambda$ et l'identité décalée $1 + \lambda$. On notera la dispersion plus marquée du critique charnière au voisinage de $\lambda = 0$, où toute sortie comprise dans $[-1, 1]$ atteint le risque conditionnel minimal.

<!--en:6cad5a0b-->
## Métriques de probabilité intégrales

<!--en:ebe34999-->
Tandis que les $f$-divergences associent un critique non contraint à des gains non linéaires, les *métriques de probabilité intégrales* (IPM) emploient des gains linéaires $\ell_p(t) = t$ et $\ell_q(t) = -t$ tout en restreignant le critique à une classe symétrique de fonctions $\mathcal{F}$ (:numref:`sec_mdl-ipm-mmd`) :

<!--en:985bbdcf-->
En l'absence de contrainte sur $\mathcal{F}$, multiplier $T$ par une constante strictement positive arbitraire enverrait la différence des espérances vers $+\infty$ dès que $p \neq q$. Lorsque $\mathcal{F}$ est formée de fonctions régulières, $d_{\mathcal{F}}(p, q)$ dépend de la géométrie spatiale de $\mathcal{X}$ et non plus du seul rapport ponctuel $p(x)/q(x)$.

<!--en:237826fe-->
### Divergence maximale en moyenne (MMD)

<!--en:9ee89f9c-->
Étant donné un noyau défini positif $k(x, x')$, tel que le noyau gaussien RBF $k(x, x') = \exp(-\|x - x'\|^2/(2s^2))$ de largeur de bande $s$, choisir pour $\mathcal{F}$ la boule unité de l'espace de Hilbert à noyau reproduisant (RKHS) associé à $k$ définit la *divergence maximale en moyenne* (maximum mean discrepancy) :cite:`Gretton.Borgwardt.Rasch.ea.2012` (:numref:`sec_mdl-ipm-mmd`), dont le carré possède une expression analytique en fonction d'espérances de noyau par paires :

<!--en:77f3fd92-->
La fonction test optimale (à un facteur d'échelle près) est la *fonction témoin* $w(x) = \mathbb{E}_{\tilde x \sim p}[k(x, \tilde x)] - \mathbb{E}_{\tilde x' \sim q}[k(x, \tilde x')]$, qui mesure l'écart entre la similarité moyenne d'un point avec $p$ et sa similarité moyenne avec $q$. Comme l':eqref:`eq_gan_mmd2` ne nécessite aucun réseau critique, un générateur peut minimiser directement l'estimateur sans biais à échantillon fini `mmd2_unbiased` (également employé dans la :numref:`sec_dcgan` pour calculer la KID).

<!--en:3822fbdf-->
### Distance de Wasserstein-1 ($W_1$)

<!--en:730a3889-->
Choisir pour $\mathcal{F}$ la classe des fonctions *1-lipschitziennes* ($|T(x) - T(y)| \leq \|x - y\|$ pour tous $x, y$) conduit à la distance de *Wasserstein-1* (ou distance du *terrassier*, *Earth Mover's distance*) par la dualité de Kantorovich–Rubinstein (:numref:`sec_mdl-optimal-transport`) :

<!--en:58e2ba42-->
où $\Pi(p, q)$ désigne l'ensemble des plans de transport joints de lois marginales $p$ et $q$. Un critique 1-lipschitzien optimal (un *potentiel de Kantorovich*) possède un gradient de norme unité le long des rayons de transport optimal reliant $q$ à $p$. En 1D, $W_1(p, q) = \int_{-\infty}^\infty |F_p(t) - F_q(t)|\,dt$, de sorte que translater une distribution de $\mu$ donne $W_1(p, q) = |\mu|$, avec une pente constante égale à l'unité quel que soit l'éloignement.

<!--en:db599f66-->
En dimension supérieure, les GAN de Wasserstein (WGAN) approchent la contrainte 1-lipschitzienne sur un réseau de neurones critique $T$ au moyen de trois mécanismes principaux :

<!--en:1a69e02c-->
1. *Écrêtage des poids* (weight clipping) :cite:`Arjovsky.Chintala.Bottou.2017` : tronque les poids dans $[-c, c]$, imposant un caractère $\kappa$-lipschitzien pour une constante $\kappa$ dépendante de l'architecture, au prix d'une réduction de capacité.

<!--en:2fc08a11-->
2. *Pénalité de gradient* (WGAN-GP) :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017` : ajoute $\gamma\,\mathbb{E}[(\|\nabla_x T(\tilde x)\| - 1)^2]$ en des interpolants aléatoires $\tilde x = u x + (1-u)x'$ entre échantillons réels et générés.

<!--en:7f48a98e-->
3. *Normalisation spectrale* :cite:`Miyato.Kataoka.Koyama.ea.2018` : divise chaque matrice de poids par sa plus grande valeur singulière $\sigma_{\max}(W)$, majorant par $1$ la constante de Lipschitz de chaque couche linéaire.

<!--en:0191e76e-->
Remarquez que la perte charnière établit un pont entre les deux familles : lorsque $|D(x)| \leq 1$, ses gains sont linéaires, si bien qu'un critique charnière non contraint correspond à l'IPM sur les fonctions bornées par $|D(x)| \leq 1$ (évaluant $2\,\mathrm{TV}(p, q) - 2$). Associer la perte charnière à la normalisation spectrale (rendant $D$ à la fois borné et $\kappa$-lipschitzien, comme dans SAGAN et BigGAN) produit un critique dont la valeur croît linéairement comme $\kappa\,W_1$ jusqu'à un éloignement de $2/\kappa$ avant de saturer.

<!--en:2ffc5766-->
### Complexité d'échantillonnage en grande dimension

<!--en:63570ae4-->
La MMD à noyau fixe et la distance $W_1$ empirique diffèrent radicalement en complexité d'échantillonnage : l'estimateur sans biais de $\mathrm{MMD}^2$ converge à la vitesse indépendante de la dimension $O(n^{-1/2})$ :cite:`Gretton.Borgwardt.Rasch.ea.2012` (bien que la quantité estimée elle-même, c'est-à-dire la $\mathrm{MMD}^2$ associée à un décalage donné sous un noyau fixe, puisse diminuer lorsque la dimension augmente :cite:`Ramdas.Reddi.Poczos.ea.2015`), tandis que l'estimateur empirique par substitution de la distance $W_1$ en dimension $d_x > 2$ subit le fléau de la dimension à la vitesse $O(n^{-1/d_x})$ :cite:`Weed.Bach.2019`. Parallèlement, les estimateurs variationnels de $f$-divergences peuvent souffrir d'une forte variance lorsque $\rho = p/q$ est élevé : par exemple, dans la borne duale de la divergence KL directe, la variance de $e^{T^\star(x') - 1} = \rho(x')$ sous $q$ vaut $\chi^2(p \,\|\, q)$, qui peut diverger même lorsque $D_{\textrm{KL}}(p \,\|\, q) < \infty$ (exercice :exref:`ex_objectives-estimation-and-dimension`).

<!--en:fee94940-->
## Gradients loin et près des données

<!--en:f83e453c-->
### Pente des divergences selon l'éloignement

<!--en:8cdbd260-->
Pour observer le comportement des divergences en population lorsque deux distributions s'éloignent, considérons $p = \mathcal{N}(0, 1)$ et $q = \mathcal{N}(\mu, 1)$ en fonction de l'écart $\mu > 0$. Ici, $W_1(p, q) = \mu$ possède une dérivée constante égale à $1$, $\mathrm{JS}(p, q)$ s'intègre numériquement, et $\mathrm{MMD}^2(p, q)$ munie du noyau gaussien RBF de largeur de bande $s$ s'exprime par l'intégrale gaussienne exacte :

<!--en:26b9c8c2-->
dont la dérivée par rapport à $\mu$ atteint son maximum en $\mu = \sqrt{s^2 + 2}$ ($\approx 4.2$ pour $s = 4$) avant de décroître en $e^{-\mu^2/(2(s^2+2))}$.

<!--en:3a678a95-->
Comme l'illustrent le graphique et la :numref:`fig_gan_critics_separated`, la dérivée de $\mathrm{JS}(p, q)$ chute de plus de deux ordres de grandeur dès $\mu = 7$ ($0.0013$ contre $0.20$ en $\mu = 1$) et tombe à $1.5 \times 10^{-22}$ en $\mu = 20$. À l'inverse, $W_1$ conserve une pente unité à toute distance, et $\mathrm{MMD}^2$ maintient un fort gradient jusqu'à des séparations de l'ordre de la largeur de bande $s$ du noyau.

<!--en:edb4e05b-->
![Critiques optimaux lorsque $p$ (bleu) et $q$ (orange) ont des supports disjoints. À gauche : le critique JS optimal $\log(p/q)$ vaut $+\infty$ sur $\operatorname{supp}(p)$ et $-\infty$ sur $\operatorname{supp}(q)$, avec une pente nulle sur chacun d'eux. Au centre : le potentiel de Kantorovich de $W_1$ forme une rampe linéaire de pente unité. À droite : la fonction témoin MMD $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ est une différence régulière de bosses de noyau dont la queue est inclinée vers $p$.](../img/mdl-gan-critics-separated.svg)

<!--en:98df1a64-->
### Critiques entraînés à partir d'une initialisation éloignée

<!--en:77f76371-->
Les courbes théoriques de divergence supposent un critique optimal choisi parmi toutes les fonctions mesurables. En pratique, le critique est un réseau de neurones fini entraîné pendant quelques pas seulement à chaque mise à jour du générateur. Pour tester le comportement de critiques entraînés à partir d'une initialisation distante, nous ajustons un générateur de position 1D $q_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) initialisé en $\theta_0 = 6$ sur $p = \mathcal{N}(0, 1)$, en mettant à jour $\theta$ par SGD standard (de sorte que la taille des pas reflète directement l'amplitude du gradient) face à un critique ReLU à 2 couches cachées mis à jour 5 fois par pas du générateur.

<!--en:fcc72060-->
`train_shift` accorde au critique cinq pas d'Adam pour chaque pas du générateur, ce qui le maintient près de sa meilleure réponse. Le générateur effectue des pas de gradient simples au taux d'apprentissage $0.01$ : Adam ramènerait chaque pas à l'échelle de son taux d'apprentissage et masquerait l'amplitude du gradient, qui est précisément ce que nous souhaitons observer. La fonction enregistre $\theta$ et le gradient du générateur à chaque itération. Un paramètre `gp` strictement positif ajoute la pénalité de gradient à la perte du critique, et `one_sided=True` ne pénalise que les pentes strictement supérieures à un, $\max(0, |T'| - 1)^2$ ; lorsque `critic_loss` vaut `None`, le générateur minimise `gen_loss` directement sur les deux lots.

<!--en:7dc1085e-->
Nous comparons six configurations sur trois graines aléatoires chacune : logistique saturante, logistique non saturante, charnière, WGAN-GP ($\gamma = 10$, pénalité bilatérale $(|T'| - 1)^2$), WGAN-GP à pénalité unilatérale $\max(0, |T'| - 1)^2$, et MMD à largeur de bande médiane. Pour chaque exécution, nous rapportons l'amplitude médiane du gradient du générateur sur les 100 premiers pas, la trajectoire de $\theta$, le pas d'*arrivée* (premier pas où $|\theta| < 0.5$) et l'excursion *maximale* $\max |\theta|$ après l'arrivée.

<!--en:17eacacf-->
Ces résultats éclairent les différences entre critiques neuronaux pratiques et optima théoriques non contraints :

<!--en:6ddf4f87-->
- **Logistique saturante face à non saturante :** comme dans la :numref:`sec_basic_gan`, le gradient du générateur saturant est infime ($\sim 0.01$) et $\theta$ évolue à peine de $6.0$ à $5.76$, tandis que le générateur non saturant reçoit un fort gradient ($\sim 3$) et atteint la cible avant le pas 400.

<!--en:a555fb01-->
- **Critique charnière :** bien que le critique charnière optimal théorique $\operatorname{sign} \lambda$ ait une pente nulle à l'intérieur des deux nuages, un MLP ReLU fini interpole régulièrement à travers l'intervalle vide avec une pente de $1.1\text{--}1.7$, conduisant le générateur à la cible aux alentours des pas $700\text{--}950$.

<!--en:78404f8c-->
- **MMD à largeur de bande médiane :** hormis la branche saturante, c'est la seule qui ne soit pas encore arrivée au pas 1500, où $\theta \approx 1.3$. Le générateur y progresse lentement, mais sans stagner. Comme l'heuristique de la médiane maintient la largeur de bande comparable à l'écartement, le gradient ne s'annule jamais. Autour de $\sim 0.2$, il est environ six fois plus faible que la pente des critiques $W_1$ du point suivant, et des pas de gradient simples de taille $0.01$ demandent proportionnellement plus de temps.

<!--en:75587f3d-->
- **WGAN-GP bilatéral face à unilatéral :** les deux variantes $W_1$ ramènent le générateur vers l'origine avec une pente $\approx 1.26$ (minimiser $-ad + 10(a-1)^2$ donne $a = 1 + d/20$) et arrivent vers le pas 500. Après l'arrivée, toutefois, chaque exécution `W1 + GP` bilatérale dépasse fortement la cible (`farthest` $> 1$, jusqu'à $> 7$), alors qu'aucune exécution unilatérale ne s'éloigne jamais au-delà de son point d'arrivée (`farthest` $\le 0.5$), et dès le pas 1000 toutes se situent à moins de $0.06$ de l'origine. Pourquoi ? Dès que $\theta$ franchit $0$, le critique doit inverser le signe de sa pente, du négatif au positif. Comme la pénalité bilatérale $(|T'| - 1)^2$ pénalise un critique plat ($T' = 0$) d'un coût $\gamma$, elle crée une barrière de potentiel à pente nulle qui piège le critique sur l'ancien signe de pente ($1 - d/20$) ou éteint toutes les unités ReLU, comme le confirme ci-dessous l'inspection des pentes du critique et du nombre d'unités ReLU actives au pas 1500 :

<!--en:3b6d49b8-->
La pénalité unilatérale $\max(0, |T'| - 1)^2$ n'inflige aucun coût tant que $|T'| \leq 1$, ce qui laisse le critique franchir librement une pente nulle lorsque $\theta$ rejoint les données. La :numref:`sec_gan_convergence` analyse les pénalités centrées en zéro ($R_1$ et $R_2$) qui ramènent activement la pente du critique vers zéro à l'équilibre.

<!--en:c51cc6f3-->
### Comparaison de cinq objectifs sur un mélange de gaussiennes 2D

<!--en:07949ab4-->
Comparons ensuite cinq objectifs lorsque les supports du générateur et des données se recouvrent : logistique non saturante, moindres carrés, charnière, charnière quadratique et MMD à plusieurs largeurs de bande ($s \in \{0.5, 1.0, 2.0\}$). Le générateur `MixtureGenerator` paramètre un mélange de 3 gaussiennes initialisé avec des moyennes décalées `mu_0` et des échelles resserrées `A_0 = 0.4 * I` ($\mathrm{JS}(p, q_0) \approx 0.53$ nats).

<!--en:02efdecb-->
Le point de départ se situe à environ un demi-nat des données. La branche MMD minimise l'estimateur sans biais sur mini-lot de $\mathrm{MMD}^2$ associé à la somme de trois noyaux RBF de largeurs de bande $0.5$, $1$ et $2$, un noyau sensible à plusieurs échelles simultanément.

<!--en:2c7d4ef8-->
`train_toy` reçoit les deux pertes en arguments et alterne un pas du critique avec un pas du générateur. La branche MMD, enregistrée avec une perte du critique égale à `None`, n'exécute que le pas du générateur, calculé sur `mmd2_loss(X, fake)` au lieu des scores du critique. Tous les 200 pas, la fonction relève la valeur exacte de $\mathrm{JS}(p, q_t)$.

<!--en:1ac9d9d8-->
Pour chacune des trois graines par objectif, nous rapportons la médiane de $\mathrm{JS}(p, q_t)$ sur les 2000 derniers pas ainsi que le premier pas franchissant $\mathrm{JS}(p, q_t) < 0.1$ puis $< 0.01$ nat.

<!--en:e0236c73-->
Les cinq objectifs réduisent $\mathrm{JS}(p, q_t)$ de $0.53$ nats à quelques millièmes de nat ou moins. La minimisation directe de la MMD (qui n'a pas à suivre un critique mouvant) obtient l'ajustement final le plus précis ($0.0001$ nats), tandis que la perte charnière se stabilise légèrement plus haut ($0.003\text{--}0.007$ nats) que les objectifs à fonction de lien régulière (logistique, moindres carrés et charnière quadratique, tous $\leq 0.0024$ nats ; exercice :exref:`ex_objectives-plateaus-lag`). La :numref:`sec_gan_relativistic` étudie ensuite les critiques qui comparent les échantillons réels et générés par paires au lieu d'évaluer chaque échantillon isolément.

<!--en:30ac03ff-->
## Résumé

<!--en:c3d48236-->
Tout objectif antagoniste par échantillon individuel prend le supremum de gains espérés sur une classe de critiques $\mathcal{T}$ (:eqref:`eq_gan_template`), ce qui le rend convexe par rapport à la distribution $q$ bien qu'il demeure non convexe par rapport aux paramètres $\theta$ du générateur. Avec un critique non contraint, les pertes symétriques de classification sur la marge évaluent la $f$-divergence déterminée par leur gain sur le risque de Bayes $\Delta_\ell(p, q)$ (:numref:`tab_gan_loss_divergences`), leurs critiques optimaux prédisant des fonctions de lien monotones de $\lambda = \log(p/q)$, tandis que la borne variationnelle de Fenchel–Young (:eqref:`eq_gan_fgan_bound`) étend cette dualité aux $f$-divergences asymétriques. Remplacer les gains non linéaires par des espérances linéaires sur une classe contrainte de fonctions $\mathcal{F}$ définit au contraire des métriques de probabilité intégrales, notamment la divergence maximale en moyenne sur la boule unité d'un RKHS et la distance de Wasserstein-1 sur les fonctions 1-lipschitziennes. Lorsque les supports se séparent, les $f$-divergences saturent alors que $W_1$ maintient une pente unité et que $\mathrm{MMD}^2$ fournit des gradients informatifs jusqu'à l'échelle de la largeur de bande du noyau ; en pratique, des critiques neuronaux finis interpolent régulièrement à travers les intervalles vides dès lors qu'ils sont associés à une perte non saturante du générateur.

<!--en:2294243a-->
## Exercices

<!--en:f64d284f-->
1. [code] **Convexité dans l'espace des distributions face à l'espace des paramètres.** Tout objectif ayant la forme de l':eqref:`eq_gan_template` est convexe en $q$, mais un générateur paramétrique fait varier $\theta$ plutôt que $q$ directement. Utilisez `normal_pdf`, `js_1d` et `xs`.
    1. Soient $p = \mathcal{N}(0, 1)$ et $q_0 = \mathcal{N}(8, 1)$. Vérifiez par différences finies d'ordre deux que $\mathrm{JS}(p, q_t)$ est convexe en $t \in [0, 1]$ le long du chemin de mélange linéaire $q_t = (1 - t)\, q_0 + t\, p$.
    1. Posons maintenant $p = 0.7\, \mathcal{N}(-4, 1) + 0.3\, \mathcal{N}(4, 1)$ et $q_\theta = \mathcal{N}(\theta, 1)$. Tracez $\mathrm{JS}(p, q_\theta)$ pour $\theta \in [-6, 6]$ et identifiez ses minima et maxima locaux.
    1. Pourquoi ces reliefs non convexes en $\theta$ ne contredisent-ils pas la convexité en $q$ ?
   :exlabel:`ex_objectives-convexity-parameterization`

<!--en:fe1858c5-->
1. **Conjuguée convexe de Jensen–Shannon.** Le double de la divergence de Jensen–Shannon correspond à la fonction de divergence $f(u) = u \log u - (u + 1) \log \frac{u + 1}{2}$.
    1. Établissez sa conjuguée convexe $f^*(t) = -\log(2 - e^t)$ sur le domaine $t < \log 2$.
    1. Montrez que sous la reparamétrisation $T(x) = \log(2 \sigma(D(x)))$, le critique optimal $T^\star = f'(\rho)$ correspond à $D^\star = \lambda$, et la borne variationnelle de l':eqref:`eq_gan_fgan_bound` devient $2 \log 2 + V(D)$, où $V(D)$ est l'objectif classique de GAN à perte logarithmique de la :numref:`sec_basic_gan`.
   :exlabel:`ex_objectives-variational-bound-eqref-eq`

<!--en:d0822db7-->
1. [code] **Poids du générateur et retard du critique sur le mélange gaussien.** ● Utilisez `train_toy` et les cinq objectifs de la :numref:`subsec_gan_objectives_testbed`.
    1. Associez la perte logistique du critique à la perte linéaire $-D(x')$ du générateur (poids $w = 1$) et comparez-la à la perte non saturante $-\log \sigma(D(x'))$ sur trois graines aléatoires selon le premier pas où $\mathrm{JS}(p, q_t) < 0.1$ nats. Expliquez l'écart observé à l'aide de leurs poids par échantillon.
    1. Testez si la valeur finale légèrement supérieure de $\mathrm{JS}$ sous la perte charnière provient d'un retard du critique ou du bruit de mini-lot en exécutant deux expériences témoins sur trois graines : (i) 5 mises à jour du critique par mise à jour du générateur, et (ii) une taille du lot du critique $4\times$ plus grande.
   :exlabel:`ex_objectives-plateaus-lag`

<!--en:84b3b57e-->
1. [code] **Complexité d'échantillonnage et dimension.** ● Soient $p = \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_x})$ et $q = \mathcal{N}(\boldsymbol{\mu}, \mathbf{I}_{d_x})$ avec $\|\boldsymbol{\mu}\| = 1$, de sorte que $W_1(p, q) = 1$ en toute dimension $d_x$.
    1. Estimez $W_1$ à partir de deux échantillons de taille $n$ par affectation linéaire optimale (`scipy.optimize.linear_sum_assignment`) pour $d_x \in \{1, 2, 10, 50\}$ et $n \in \{100, 400, 1600\}$, puis tracez l'erreur relative en fonction de $n$ en échelle log–log. Comparez avec l'estimateur sans biais de $\mathrm{MMD}^2$ muni d'un noyau RBF de largeur de bande $s = \sqrt{d_x}$.
    1. Mesurez la distance $W_1$ empirique entre deux échantillons indépendants de taille $n = 256$ tirés de la *même* loi $p$ en dimension $d_x = 50$.
    1. Évaluez la borne variationnelle de divergence KL directe de l':eqref:`eq_gan_fgan_bound` pour `critics['forward KL']` par quadrature sur `grid_2d`, puis comparez-la à la vraie valeur $D_{\textrm{KL}}(p \,\|\, q) \approx 0.16$ nats ainsi qu'à des estimations sur mini-lots de taille 512. Pourquoi un mini-lot fini tiré de $q$ peut-il surestimer la borne lorsque $T(x')$ dépasse $1 + \lambda(x')$ dans des régions où $q(x')$ est faible ?
   :exlabel:`ex_objectives-estimation-and-dimension`

<!--en:c1e425da-->
1. **$f$-divergences symétriques issues de pertes de classification.** ●● Toute perte de classification sur la marge de l':eqref:`eq_gan_margin` possède un risque de Bayes symétrique $L(\eta) = L(1 - \eta)$ et évalue par conséquent une $f$-divergence symétrique. Réciproquement (:citet:`Nguyen.Wainwright.Jordan.2009`, corollaire 3), soit $f$ une fonction convexe sur $(0, \infty)$ vérifiant $f(1) = 0$, $f(u) = u f(1/u)$ et $f(0) = \lim_{u \to 0} f(u) < \infty$, et posons

   $$
   L(\eta) = 2 f(0) - 2 (1 - \eta)\, f\!\left( \frac{\eta}{1 - \eta} \right), \qquad 0 < \eta < 1.
   $$

    1. Montrez que $L(\eta)$ est concave, symétrique autour de $\tfrac12$, s'annule lorsque $\eta \to 0$ ou $1$, et admet pour gain sur le risque de Bayes $\Delta_\ell(p, q) = D_f(p \,\|\, q)$.
    1. Pour une fonction $L$ dérivable et $\hat\eta = \sigma(t)$, définissez la perte sur échantillon réel $-\ell(t) = L(\hat\eta) + (1 - \hat\eta) L'(\hat\eta)$. Montrez que $-\ell(-t) = L(\hat\eta) - \hat\eta L'(\hat\eta)$, que le risque conditionnel atteint son minimum en $\hat\eta = \eta$ avec pour valeur $L(\eta)$, et que $-\ell(t) \geq 0$.
    1. Vérifiez que l'application de cette construction à la divergence de Jensen–Shannon restitue la perte logistique.
   :exlabel:`ex_objectives-divergences-a-loss-can-reach`

<!--en:48fc4d1f-->
[Discussions](https://d2l.discourse.group/t/36809)

<!--en:c21b2e3b-->
Objectifs antagonistes et divergences<br>**gains de classification et $f$-divergences · fonctions de lien du critique optimal · dualité $f$-GAN de Fenchel–Young · IPM MMD et Wasserstein-1 · gradients sur supports séparés**

<!--en:f42e47c8-->
::: {.slide title="Pourquoi les bibliothèques de GAN offrent tout un menu d'objectifs"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:6023ceba-->
- **1. Saturation de la divergence en population :** lorsque les supports s'écartent (p. ex., $\mathcal{N}(0, 1)$ face à $\mathcal{N}(7, 1)$), $\mathrm{JS}(p, q)$ se situe à moins de $0.1\%$ de $\log 2$ avec une dérivée de $0.0013$.

<!--en:550fbd6c-->
- **2. Géométrie de la classe de fonctions du critique ($\mathcal{T}$) :** le critique $D \in \mathcal{T}$ saute-t-il de façon discontinue entre les supports, ou maintient-il un gradient spatial non nul $\nabla_x D(x')$ à travers l'intervalle vide ?

<!--en:6e0d21c7-->
- **3. Pondération de la perte du générateur :** la perte du générateur transmet-elle $\nabla_x D(x')$ (`w_ns ≈ 1`) ou le multiplie-t-elle par un poids qui s'évanouit exponentiellement (`w_sat ≈ e^D → 0`) ?

<!--en:16b48a87-->
::: {.slide title="Un schéma général pour les écarts antagonistes"}

<!--en:4b1803a3-->
[Formulation unificatrice]{.kicker}

<!--en:2906fe06-->
- **Gains de classification ($\mathcal{T}$ non contraint) :** des pertes de marge non linéaires $(\ell_p, \ell_q)$ estiment des fonctions de lien monotones de $\lambda(x) = \log(p/q)$ et évaluent des **$f$-divergences** (ou une divergence JS sur l'espace produit par appariement).

<!--en:cf5a4753-->
- **Métriques de probabilité intégrales ($\mathcal{T}$ contraint) :** gains linéaires $\ell_p(t) = t, \ell_q(t) = -t$ sur une boule de RKHS (**MMD**) ou une boule 1-lipschitzienne (**$W_1$**).

<!--en:7fd92f85-->
- **Convexité dans l'espace des mesures :** en tant que supremum d'espérances linéaires en $q$, $d(p, q)$ est toujours convexe en $q$ (bien que non convexe par rapport aux poids $\theta$ du générateur).

<!--en:e5372b4f-->
::: {.slide title="De la probabilité a posteriori aux gains sur le risque de Bayes"}

<!--en:ae898812-->
[Intuition sur deux états]{.kicker}

<!--en:6b488470-->
- **Exemple à deux états ($p = (\frac{3}{4}, \frac{1}{4}), q = (\frac{1}{4}, \frac{3}{4})$) :** toute perte de classification évalue exactement la même probabilité a posteriori de Bayes $\eta(x) = \frac{p(x)}{p(x) + q(x)}$ ($\frac{3}{4}$ sur pile, $\frac{1}{4}$ sur face) par rapport au pronostic aveugle $\eta = \frac{1}{2}$.

<!--en:3d73a8f6-->
- **Divergences induites par le gain sur le risque de Bayes $\Delta_\ell = L(\frac{1}{2}) - \mathbb{E}_m[L(\eta)]$ :**
  - **Logistique :** $\log 2 - H_b(\frac{3}{4}) \approx 0.131\text{ nats} = \mathrm{JS}(p, q)$.
  - **Quadratique (LSGAN) :** $\frac{1}{4} - \frac{3}{16} = \frac{1}{16} = \frac{1}{4}\chi^2(p \,\|\, m)$.
  - **Charnière :** $1 - \frac{1}{2} = \frac{1}{2} = \mathrm{TV}(p, q)$.

<!--en:2ac2aa22-->
::: {.slide title="Théorème : toute perte de classification définit une f-divergence"}

<!--en:bd11cf1b-->
[Le gain sur le risque de Bayes]{.kicker}

<!--en:6329130e-->
- **Risque de Bayes conditionnel concave :** $L(\eta) = \inf_t \{-\eta\,\ell(t) - (1 - \eta)\,\ell(-t)\}$ est concave sur $[0, 1]$ comme infimum de fonctions affines de $\eta$.

<!--en:01a22bf8-->
- **Générateur convexe de $f$-divergence :** passer au rapport de densités $u = p(x)/q(x)$ (où $\eta = u/(u+1)$) rend $f(u)$ convexe sur $[0, \infty)$ avec $f(1) = 0$.

<!--en:79ffb371-->
- **Lien monotone du critique $D^\star(\lambda)$ :** le critique optimal ponctuel est une fonction monotone du logarithme du rapport de densités $\lambda = \log(p/q)$.

<!--en:503e87d4-->
::: {.slide title="Pertes de classification standards et fonctions de lien du critique"}

<!--en:077f2737-->
[Taxonomie des pertes de marge]{.kicker}

<!--en:5c767302-->
Chaque perte de marge fournit un écart de divergence $\Delta_\ell$ et un critique optimal $D^\star$, **fonction de lien** monotone de $\lambda = \log(p/q)$ :

<!--en:bb2663a3-->
| Objectif | Perte sur la marge $-\ell(t)$ | Risque de Bayes $L(\eta)$ | Gain $\Delta_\ell(p, q)$ | Lien optimal $D^\star(\lambda)$ | Perte pratique de $G$ |

<!--en:e9743e23-->
| **Logistique** | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p, q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:453b95cb-->
| **Moindres carrés** | $\tfrac{1}{4}(1 - t)^2$ ($t = 2D - 1$) | $\eta(1 - \eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac{1}{2}(D - 1)^2$ |

<!--en:13da453b-->
| **Charnière quadratique** | $\max(0, 1 - t)^2$ | $4\eta(1 - \eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda / 2)$ | $-D$ |

<!--en:3feeb406-->
| **Charnière** | $\max(0, 1 - t)$ | $2\min(\eta, 1 - \eta)$ | $\mathrm{TV}(p, q)$ | $\operatorname{sign}(\lambda)$ | $-D$ |

<!--en:ea3091a9-->
::: {.slide title="La borne variationnelle de Fenchel–Young (f-GAN)"}

<!--en:12f3df2b-->
[Divergences asymétriques et non bornées]{.kicker}

<!--en:0989a0db-->
- **Pourquoi des gains asymétriques $\ell_p \neq \ell_q$ sont nécessaires :** toute perte de marge symétrique présente un gain borné $\Delta_\ell \le L(\frac{1}{2})$ et ne peut représenter des divergences asymétriques non bornées comme la divergence KL directe $D_{\textrm{KL}}(p \,\|\, q)$.

<!--en:f0b922d8-->
- **Conjuguée de Fenchel $f^*(t) = \sup_u \{ut - f(u)\}$ :** exacte en $T^\star(x) = f'(p(x)/q(x))$ ; pour la divergence KL directe ($f(u) = u\log u$), on a $f^*(t) = e^{t-1}$ et $T^\star(x) = 1 + \lambda(x)$.

<!--en:c6fe870e-->
::: {.slide title="Vérification empirique des fonctions de lien du critique"}

<!--en:dd69a946-->
[Banc d'essai sur mélange de gaussiennes 2D]{.kicker}

<!--en:2367903b-->
On entraîne de nouveaux critiques MLP à 3 couches et unités leaky-ReLU ($2 \to 64 \to 64 \to 1$) pendant $3{,}000$ pas face à un mélange fixe $q$ de 3 gaussiennes 2D ($\mathrm{JS}(p, q) = 0.033$ nats) pour lequel $\lambda(x) = \log(p(x)/q(x))$ est connu analytiquement :

<!--en:74aa0cea-->
- **Restitution exacte des fonctions de lien :** évalués sur $300$ tirages réels et $300$ tirages générés, les quatre réseaux entraînés suivent leurs fonctions de lien théoriques de $\lambda$ :
  - **Logistique :** identité $D^\star(\lambda) = \lambda$
  - **Moindres carrés :** sigmoïde $D^\star(\lambda) = \sigma(\lambda)$
  - **Charnière :** échelon $D^\star(\lambda) = \operatorname{sign}(\lambda)$ (avec une dispersion accrue près de $\lambda = 0$, où tout $D \in [-1, 1]$ atteint le risque optimal)
  - **KL directe :** droite décalée $T^\star(\lambda) = 1 + \lambda$

<!--en:29061718-->
::: {.slide title="Métriques de probabilité intégrales (IPM) et MMD"}

<!--en:a857ad5d-->
[Contraindre la classe du critique]{.kicker}

<!--en:8ca876e0-->
Alors que les $f$-divergences associent un critique non contraint à des gains non linéaires, les **métriques de probabilité intégrales (IPM)** emploient des gains linéaires $\ell_p(t) = t$ et $\ell_q(t) = -t$ sur une classe symétrique contrainte de fonctions $\mathcal{F}$ :

<!--en:4b68dbdf-->
- **Définition d'une IPM :**
  $$d_{\mathcal{F}}(p, q) = \sup_{T \in \mathcal{F}} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}$$

<!--en:bb9ab86c-->
- **Divergence maximale en moyenne (MMD ; Gretton et al., 2012) :** choisir pour $\mathcal{F}$ la boule unité d'un RKHS muni d'un noyau défini positif $k(x, x')$ (p. ex., RBF gaussien $e^{-\|x - x'\|^2 / (2s^2)}$) donne une distance au carré analytique ne nécessitant aucun réseau critique :
  $$\mathrm{MMD}^2(p, q) = \mathbb{E}_{p,p}[k(x, \tilde{x})] + \mathbb{E}_{q,q}[k(x', \tilde{x}')] - 2\mathbb{E}_{p,q}[k(x, x')]$$

<!--en:02e91377-->
::: {.slide title="Distance de Wasserstein-1 et critiques lipschitziens"}

<!--en:d8b43afd-->
[Dualité du transport optimal]{.kicker}

<!--en:539fbcd8-->
- **Dualité de Kantorovich–Rubinstein :** contraindre la classe témoin $\mathcal{F}$ de l'IPM aux **fonctions 1-lipschitziennes** ($|T(x) - T(y)| \le \|x - y\|$) restitue la distance du terrassier $W_1(p, q)$.

<!--en:ba61fc73-->
- **Trois mécanismes d'imposition neuronale :** écrêtage des poids (bride la capacité), pénalité de gradient WGAN-GP sur les rayons (la cible bilatérale de pente unité crée une barrière en $q = p$) et normalisation spectrale ($W \leftarrow W/\sigma_{\max}(W)$).

<!--en:d27f6b58-->
::: {.slide title="Complexité d'échantillonnage en grande dimension : MMD face à W₁"}

<!--en:e192f361-->
[Écueils statistiques de passage à l'échelle]{.kicker}

<!--en:fe432632-->
- **MMD à noyau fixe ($O(n^{-1/2})$ en toute dimension) :** l'estimateur sans biais par U-statistique `mmd2_unbiased` converge à la vitesse paramétrique $O(n^{-1/2})$ indépendante de $d_x$.

<!--en:1005b8a9-->
- **$W_1$ empirique ($O(n^{-1/d_x})$ pour $d_x > 2$) :** le véritable transport optimal empirique subit le fléau de la dimension (Weed et Bach, 2019) ; WGAN fonctionne en pratique parce que son architecture neuronale régulière agit comme témoin paramétrique.

<!--en:2e0aa962-->
- **Explosion de variance des $f$-GAN variationnels :** dans la borne duale de la divergence KL directe, $e^{T^\star(x')-1} = p(x')/q(x')$ a pour variance $\chi^2(p \,\|\, q)$, qui peut diverger même lorsque $D_{\textrm{KL}}(p \,\|\, q) < \infty$.

<!--en:2bdc7d7b-->
::: {.slide title="Pente des divergences en population selon l'éloignement" layout="tight"}

<!--en:05498b2f-->
[Gradients loin des données]{.kicker}

<!--en:a9f4b9f0-->
Comparer des gaussiennes 1D de variance unité $p = \mathcal{N}(0, 1)$ et $q = \mathcal{N}(\mu, 1)$ en fonction de l'écart $\mu > 0$ montre la réponse de chaque divergence en population lorsque les distributions s'éloignent :

<!--en:79ac491b-->
- **Wasserstein-1 ($W_1(p, q) = \mu$) :** maintient une dérivée constante égale à l'unité $\frac{d}{d\mu}W_1 = 1$ pour tout écart $\mu$.

<!--en:aba3f514-->
- **$\mathrm{MMD}^2$ à noyau gaussien (largeur de bande $s = 4$) :**
  $$\mathrm{MMD}^2(\mu) = \frac{2s}{\sqrt{s^2 + 2}}\!\left(1 - \exp\!\left(-\frac{\mu^2}{2(s^2 + 2)}\right)\right)$$
  Sa pente culmine en $\mu = \sqrt{s^2 + 2} \approx 4.2$ avant de décroître dans la queue gaussienne.

<!--en:d4bd543e-->
- **Jensen–Shannon $\mathrm{JS}(p, q)$ :** sa pente chute de $0.20$ en $\mu = 1$ à $0.0013$ en $\mu = 7$, puis à $1.5 \times 10^{-22}$ en $\mu = 20$.

<!--en:3833196c-->
::: {.slide title="Géométrie des critiques optimaux sur supports disjoints"}

<!--en:d618fbea-->
[Pourquoi les critiques réguliers fournissent des gradients]{.kicker}

<!--en:5dc8586a-->
- **À gauche (critique JS non contraint $\log(p/q)$) :** vaut $+\infty$ sur $\operatorname{supp}(p)$ et $-\infty$ sur $\operatorname{supp}(q)$, avec une pente spatiale nulle sur les deux nuages.

<!--en:cc11939a-->
- **Au centre (potentiel de Kantorovich de $W_1$) :** une rampe linéaire de pente unité reliant $q$ à $p$, fournissant un gradient de rappel constant à travers l'intervalle vide.

<!--en:46e988a7-->
- **À droite (témoin MMD $w(x) = \mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$) :** une différence régulière de bosses de noyau dont la queue est inclinée vers $p$ sur des distances comparables à la largeur de bande $s$.

<!--en:424bddb9-->
::: {.slide title="Implémenter la MMD et les pénalités de gradient WGAN-GP" layout="tight"}

<!--en:8f069e89-->
[Primitives de code]{.kicker}

<!--en:a64ac00c-->
`mmd2_loss` somme des noyaux RBF sur plusieurs largeurs de bande ; `mmd2_median` règle une largeur de bande sur la distance médiane par paires du mini-lot réuni :

<!--en:2fc319ff-->
::: {.slide title="Implémenter la MMD et les pénalités de gradient WGAN-GP (suite)" layout="tight"}

<!--en:8f069e89-2-->
[Primitives de code]{.kicker}

<!--en:11f31c51-->
`gradient_penalty` évalue soit la pénalité WGAN-GP bilatérale $(|D'(x)| - 1)^2$, soit la pénalité lipschitzienne unilatérale $\max(0, |D'(x)| - 1)^2$ en des interpolants aléatoires $\tilde{x} = uX + (1 - u)X'$ :

<!--en:7fa13243-->
::: {.slide title="Critiques neuronaux entraînés depuis un départ éloigné" layout="code"}

<!--en:eac50973-->
[Théorie et pratique neuronale]{.kicker}

<!--en:2ba39704-->
On ajuste un générateur de position 1D $q_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) initialisé en $\theta_0 = 6.0$ sur $p = \mathcal{N}(0, 1)$ par SGD standard sur $\theta$ (afin que la taille des pas reflète directement l'amplitude des gradients) face à un critique MLP ReLU à 2 couches mis à jour $5$ fois par pas du générateur :

<!--en:c705792e-->
**Pourquoi les critiques neuronaux finis progressent même sous perte logistique ou charnière :** bien que le critique charnière optimal *non contraint* $\operatorname{sign}(\lambda)$ soit plat sur les deux nuages, un MLP ReLU fini interpole linéairement à travers l'intervalle avec une pente de $1.1\text{--}1.7$. Un générateur éloigné progresse dès que son critique entraîné présente une pente non nulle en $x'$ **et** que la perte du générateur ne sature pas (`logistic, NS` arrive avant le pas $400$ ; `logistic, sat.` stagne à $5.76$).

<!--en:d37035a3-->
::: {.slide title="Pourquoi WGAN-GP bilatéral dépasse l'équilibre"}

<!--en:326ec756-->
[L'écueil de la barrière de pente unité]{.kicker}

<!--en:09522ae7-->
Les deux variantes $W_1$ amènent le générateur sous $|\theta| < 0.5$ vers le pas $500$, mais toutes les exécutions bilatérales `W1 + GP` dépassent ensuite largement la cible ($|\theta| > 1.1$, jusqu'à $> 7$), alors que toutes les exécutions unilatérales `W1 + 1-sided GP` se stabilisent à moins de $0.06$ de l'origine :

<!--en:0cef4424-->
- **La barrière à pente nulle :** dès que $\theta$ franchit $0$, le critique doit inverser sa pente $D'$ du négatif au positif. Comme la pénalité bilatérale $\gamma(|D'| - 1)^2$ inflige un coût $\gamma$ en $D' = 0$, le critique reste piégé sur son ancien signe de pente (repoussant $\theta$ vers l'extérieur) ou éteint toutes ses unités ReLU cachées (`active = 0`).

<!--en:663fe114-->
- **Remède unilatéral :** pénaliser $\gamma\max(0, |D'| - 1)^2$ n'inflige aucun coût lorsque $|D'| \le 1$, laissant la pente du critique traverser librement zéro lorsque $q$ rejoint $p$.

<!--en:2974f004-->
::: {.slide title="Comparer cinq objectifs sur un mélange de gaussiennes 2D" layout="tight"}

<!--en:0dddbda8-->
[Banc d'essai à supports chevauchants]{.kicker}

<!--en:f2c956ec-->
Lorsque le générateur initial chevauche déjà les données ($\mathrm{JS}(p, q_0) = 0.529$ nats sur le mélange de 3 gaussiennes 2D), on compare cinq objectifs sur $6{,}000$ pas alternés et trois graines chacun :

<!--en:b58391a0-->
- **Les cinq objectifs non saturants convergent :** chaque variante réduit $\mathrm{JS}(p, q_t)$ de $0.529$ nats à quelques millièmes de nat ou moins.

<!--en:77666b70-->
- **MMD directe à plusieurs largeurs de bande ($s \in \{0.5, 1, 2\}$) :** ne requiert aucun réseau critique et atteint l'ajustement final le plus serré ($0.0001$ nats).

<!--en:0ae626cc-->
- **Liens réguliers face au lien échelon charnière :** les pertes logistique, des moindres carrés et charnière quadratique atteignent toutes $\le 0.0024$ nats, tandis que le lien charnière discontinu ($\operatorname{sign}\lambda$) plafonne légèrement plus haut ($0.003\text{--}0.007$ nats).

<!--en:d14c936c-->
::: {.slide title="Comparer cinq objectifs sur un mélange de gaussiennes 2D (suite)"}

<!--en:0dddbda8-2-->
[Banc d'essai à supports chevauchants]{.kicker}

<!--en:a5830157-->
Pour chaque objectif et chaque graine, médiane de JS sur les 2000 derniers pas et premiers pas auxquels JS passe sous $0.1$ et $0.01$ :

<!--en:4e166d4c-->
::: {.slide title="Vérification des acquis : divergences, liens et critiques"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:8c29a79f-->
Vérifier la maîtrise des objectifs antagonistes et des métriques de probabilité intégrales :

<!--en:491bcea7-->
1. **Perte zéro–un face à la divergence KL directe :** la perte de classification $0\text{--}1$ admet pour risque de Bayes conditionnel $L(\eta) = \min(\eta, 1 - \eta)$. Quel est son gain sur le risque de Bayes $\Delta_\ell(p, q)$, et pourquoi aucune perte de classification symétrique positive ne peut-elle évaluer la divergence KL directe $D_{\textrm{KL}}(p \,\|\, q)$ ?

<!--en:92b810a9-->
2. **Distance de gradient maximal de la MMD :** pour des gaussiennes 1D de variance unité $p = \mathcal{N}(0, 1)$ et $q = \mathcal{N}(\mu, 1)$ sous un noyau gaussien RBF de largeur de bande $s = 4$, pour quel éloignement $\mu$ le gradient $\frac{d}{d\mu}\mathrm{MMD}^2(p, q)$ est-il maximal ?

<!--en:557b98b6-->
**Réponses :**

<!--en:88c853ef-->
1. $L(\frac{1}{2}) - \mathbb{E}_m[\min(\eta, 1 - \eta)]$ $= \frac{1}{2}\int |p - q|\,\frac{dx}{2}$ $= \mathbf{\frac{1}{2}\mathrm{TV}(p, q)}$ (la moitié du gain charnière). Toute perte positive vérifie $L(\eta) \ge 0$, si bien que son gain est majoré par $\Delta_\ell(p, q) \le L(\frac{1}{2}) < \infty$, tandis que $D_{\textrm{KL}}(p \,\|\, q)$ est non bornée et asymétrique.

<!--en:4ea948b9-->
2. Dériver $1 - \exp(-\mu^2 / (2(s^2 + 2)))$ par rapport à $\mu$ donne un terme proportionnel à $\propto \mu\exp(-\mu^2 / (2(s^2 + 2)))$, qui culmine en $\mu = \sqrt{s^2 + 2} = \sqrt{18} \approx \mathbf{4.24}$.

<!--en:1dd86c36-->
::: {.slide title="Vérification des acquis : divergences, liens et critiques (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:8c09a833-->
3. **Pourquoi un critique charnière déplace malgré tout un générateur séparé :** à l'optimum théorique $D^\star(x) = \operatorname{sign}(\lambda(x))$, le critique charnière a une dérivée égale à $0$ partout sauf sur la frontière de décision. Pourquoi le critique charnière entraîné a-t-il néanmoins ramené $\theta_0 = 6 \to 0$ ?

<!--en:23db34b8-->
**Réponse :**

<!--en:0484d819-->
3. Un réseau ReLU fini affine par morceaux entraîné en un nombre fini de pas ne saute pas de manière discontinue de $+1$ à $-1$ ; il interpole linéairement à travers l'espace séparant les deux nuages avec une pente $\approx 1.1\text{--}1.7$, et la perte linéaire $-D(x')$ du générateur transmet directement cette pente à $\theta$.

<!--en:015ad4df-->
::: {.slide title="Résumé : objectifs antagonistes et divergences"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:4872bde4-->
| Famille d'objectifs | Perte / Contrainte du critique | Écart en population | Critique optimal $D^\star$ | Comportement sur supports séparés |

<!--en:67097a0a-->
| **Logistique (non sat.)** | $\operatorname{softplus}(-D(x)) + \operatorname{softplus}(D(x'))$ | $\mathrm{JS}(p, q)$ ($G$ descend $2\,D_{\textrm{KL}}(m \,\|\, p)$) | $\lambda(x) = \log \frac{p(x)}{q(x)}$ | $\mathrm{JS}$ en population sature ; critique neuronal + $w_{\textrm{ns}}$ déplace $G$ |

<!--en:b0b5722e-->
| **Moindres carrés (LSGAN)** | $\frac{1}{2}(D(x) - 1)^2 + \frac{1}{2}D(x')^2$ | $\frac{1}{8}\int \frac{(p - q)^2}{p + q}$ ($\frac{1}{4}\chi^2(p \,\|\, m)$) | $\sigma(\lambda(x)) = \frac{p(x)}{p(x) + q(x)}$ | Le lien borné $\sigma(\lambda) \in (0, 1)$ s'aplatit loin dans les queues |

<!--en:879ac9d3-->
| **Charnière / Charnière quad.** | $\max(0, 1 - D(x)) + \max(0, 1 + D(x'))$ | $\mathrm{TV}(p, q)$ (ou $\chi^2(p \,\|\, m)$ pour charnière quad.) | $\operatorname{sign}(\lambda(x))$ (ou $\tanh \frac{\lambda}{2}$) | Pente linéaire jusqu'à $2/\kappa$ avec un critique $\kappa$-lipschitzien |

<!--en:8a648569-->
::: {.slide title="Résumé : objectifs antagonistes et divergences (suite)"}

<!--en:c5a222f8-2-->
[Points clés]{.kicker}

<!--en:4872bde4-2-->
| Famille d'objectifs | Perte / Contrainte du critique | Écart en population | Critique optimal $D^\star$ | Comportement sur supports séparés |

<!--en:5adb6d1a-->
| **Borne duale $f$-GAN** | $-\mathbb{E}_p[T(x)] + \mathbb{E}_q[f^*(T(x'))]$ | Toute $f$-divergence $D_f(p \,\|\, q)$ | $f'(p(x)/q(x))$ | Peut cibler la KL directe ($1 + \lambda$), mais forte variance d'estimation |

<!--en:f13db22c-->
| **MMD à noyau** | U-statistique analytique (sans critique) | $\mathrm{MMD}^2(p, q)$ dans la boule RKHS | Témoin $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ | $O(n^{-1/2})$ en toute dimension ; forte pente jusqu'à la largeur de bande $s$ |

<!--en:a339ef3e-->
| **Wasserstein-1 ($W_1$)** | $\mathbb{E}_q[T(x')] - \mathbb{E}_p[T(x)]$ + rég. de Lipschitz | $W_1(p, q)$ (distance du terrassier) | Potentiel de Kantorovich ($\|\nabla T^\star\| = 1$) | Pente unité à toute distance ; GP bilatérale dépasse l'équilibre en $q = p$ |
