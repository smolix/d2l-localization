<!--en:65379d98-->
# Objectifs relativistes

<!--en:5ea410fa-->
Un critique classifieur standard évalue chaque échantillon par rapport à un seuil fixe nul ($D(x') > 0$). Dans bien des situations, cependant, des comparaisons par paires sont plus naturelles que des scores absolus, à l'image des modèles de préférences de Bradley–Terry (:numref:`sec_regularized`), qui transforment l'écart de score entre deux candidats en probabilité de victoire. :citet:`Jolicoeur-Martineau.2019` a introduit des critiques de GAN *relativistes* qui reçoivent un échantillon réel $x \sim p$ et un échantillon généré $x' \sim q$, puis prédisent lequel des deux est réel à partir de leur différence de scores $D(x) - D(x')$.

<!--en:5045403a-->
Comme la recette R3GAN que nous construisons dans la :numref:`sec_gan_convergence` et utilisons dans toute la suite du chapitre repose sur cet objectif par paires, nous analysons ici trois questions :

<!--en:78595a6f-->
1. Le critique optimal de classement par paires restitue-t-il toujours le logarithme du rapport de densités $\lambda(x) = \log(p(x)/q(x))$ ?

<!--en:01ace11a-->
2. Quelle divergence l'objectif par paires mesure-t-il à l'optimum, et comment se compare-t-elle à $\mathrm{JS}(p, q)$ ?

<!--en:7537a329-->
3. Sous quelles conditions le classement par paires élimine-t-il les minima locaux d'abandon de modes ?

<!--en:f37648b9-->
## Évaluation par paires

<!--en:1d856b33-->
### Le critique d'appariement de Bradley–Terry

<!--en:40a9ff30-->
Étant donné une paire indépendante $(x, x')$ avec $x \sim p$ et $x' \sim q$, l'objectif d'*appariement relativiste* (RpGAN, :citet:`Jolicoeur-Martineau.2019,Jolicoeur-Martineau.2020`) modélise la probabilité que $x$ soit plus réaliste que $x'$ au moyen de la vraisemblance de Bradley–Terry $\sigma(D(x) - D(x'))$ :cite:`Bradley.Terry.1952` :

<!--en:e2056be1-->
Le critique maximise $\Phi(D)$ (c'est-à-dire minimise $-\Phi(D)$). Sur un mini-lot, `rpgan_loss_D` calcule la moyenne de $-\log \sigma(D(x_i) - D(x'_i)) = \operatorname{softplus}(D(x'_i) - D(x_i))$ sur des paires alignées $(x_i, x'_i)$, tandis que `rpgan_loss_G` implémente la perte non saturante du générateur en permutant les arguments :

<!--en:a71a9a67-->
### Invariance par translation et critique optimal

<!--en:25861b39-->
Contrairement à un classifieur par échantillon individuel dont le seuil nul est fixé par la perte logarithmique, un objectif de classement par paires ne dépend que des différences $D(x) - D(x')$ (:numref:`fig_gan_pairing`). Ajouter une constante quelconque $b$ à $D$ laisse $\Phi(D + b) = \Phi(D)$ inchangé. Par conséquent, le signe d'un score individuel $D(x')$ est arbitraire ; la métrique naturelle d'exactitude est l'exactitude de classement par paires $P(D(x) > D(x'))$.

<!--en:e53f715e-->
![Seuillage par échantillon individuel (à gauche) face à l'évaluation par différences de paires (à droite). Translater tous les scores du critique d'une constante $b$ modifie la classification individuelle par rapport à zéro, mais laisse invariantes les différences par paires $D(x) - D(x')$.](../img/mdl-gan-pairing.svg)

<!--en:2231494b-->
Dans l'objectif de perte logarithmique par échantillon individuel, la maximisation de $V(D)$ se découplait point par point en $x$. Dans l':eqref:`eq_gan_rp`, tous les points sont couplés par les différences $D(x) - D(x')$, mais la concavité fournit néanmoins un optimum analytique.

<!--en:2014a401-->
**Proposition.** *$\Phi(D)$ est concave en $D$ et, lorsque $p$ et $q$ partagent le même support, elle atteint son maximum en $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, de manière unique à une constante additive près.*

<!--en:e7405a75-->
**Démonstration.** Comme $D \mapsto D(x) - D(x')$ est linéaire et que $\log \sigma$ est strictement concave, $\Phi(D)$ est concave en $D$ et strictement concave par rapport aux différences de scores. En prenant la dérivée fonctionnelle de $\Phi(D)$ par rapport à $D(t)$ (où $t$ intervient à la fois comme échantillon réel $x$ et comme échantillon généré $x'$) et en utilisant $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$, on obtient :

<!--en:4714b0f3-->
L'évaluation en $D = \lambda = \log \rho$ (où $\rho = p/q$) donne $\sigma(\lambda(x') - \lambda(t)) = \rho(x')/(\rho(x') + \rho(t))$. À l'aide de $q\rho = p$, les deux termes de l':eqref:`eq_gan_rp_stationarity` valent $p(t) \int \frac{p(x)}{\rho(x) + \rho(t)}\,dx$, de sorte que $\frac{\delta \Phi}{\delta D(t)} = 0$ partout. Par stricte concavité de $\log \sigma$ en les différences de scores, $D^\star = \lambda + c$ est l'unique maximiseur à une translation constante $c$ près. $\blacksquare$

<!--en:2239329d-->
## La divergence d'appariement

<!--en:4c5af20e-->
### Un exemple à deux états

<!--en:0f51970b-->
Pour comprendre le lien entre la valeur optimale de $\Phi(D)$ et la divergence de Jensen–Shannon, considérons un espace à deux états $\{0, 1\}$ muni de $p = (0.8, 0.2)$ et $q = (0.2, 0.8)$. Un couple ordonné $(a_1, a_2)$ tiré avec l'échantillon réel en premier suit la loi produit $P(a_1, a_2) = p(a_1)q(a_2)$, tandis qu'un couple ayant l'échantillon réel en second suit $Q(a_1, a_2) = q(a_1)p(a_2)$ :

<!--en:6a711827-->
| couple $(a_1, a_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ | $(1, 0)$ |

<!--en:88b04e94-->
| $P = p \otimes q$ (réel en premier) | 0,16 | 0,16 | 0,64 | 0,04 |

<!--en:5a42dbbb-->
| $Q = q \otimes p$ (réel en second) | 0,16 | 0,16 | 0,04 | 0,64 |

<!--en:bbbc711f-->
Les paires ex aequo $(0, 0)$ et $(1, 1)$ n'apportent aucune information sur l'élément réel, tandis que les paires mixtes $(0, 1)$ et $(1, 0)$ identifient l'élément réel avec une probabilité a posteriori de $0.64/(0.64 + 0.04) = 16/17 \approx 0.94$ (contre $0.80$ à partir d'un seul échantillon). Pour la différence optimale de scores $d = D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$, le gain par rapport à un tirage au hasard ($\Phi(0) = -\log 2$) vaut $\sup_D \Phi(D) + \log 2 = 0.68\big(\log 2 - H_b(\tfrac{1}{17})\big) \approx 0.319$ nats, ce qui est $1.66\times$ plus élevé que $\mathrm{JS}(p, q) = \log 2 - H_b(0.8) \approx 0.193$ nats, et exactement égal à $\mathrm{JS}(P, Q)$ entre les deux lois de paires $P$ et $Q$ :

<!--en:88eff532-->
### Relèvement aux mesures produits

<!--en:aeadd9cd-->
Nous pouvons démontrer cette équivalence en toute généralité en interprétant le couple ordonné $(a_1, a_2) \in \mathcal{X} \times \mathcal{X}$ comme une unique observation tirée soit de $P = p \otimes q$ (réel en premier), soit de $Q = q \otimes p$ (réel en second), et en appliquant l'objectif standard de perte logarithmique de la :numref:`sec_basic_gan` sur $\mathcal{X} \times \mathcal{X}$ à un critique de paires $\mathcal{D}(a_1, a_2)$ :

<!--en:76b6ed17-->
**Lemme (relèvement à l'espace produit).** *Soient $P = p \otimes q$ et $Q = q \otimes p$. Alors :*

<!--en:a0795b87-->
1. *Le logarithme du rapport de densités sur l'espace produit se sépare additivement : $\log \frac{dP}{dQ}(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$.*

<!--en:e04eeeb6-->
2. *Tout critique antisymétrique par différence $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ vérifie $V_{P,Q}(\mathcal{D}) = 2\,\Phi(D)$.*

<!--en:35739379-->
3. *Restreindre $\mathcal{D}$ aux critiques par différence $D(a_1) - D(a_2)$ ne réduit pas le supremum : $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = \sup_{D} V_{P,Q}\big(D(a_1) - D(a_2)\big)$.*

<!--en:5f8c4f23-->
**Démonstration.** Le point (1) découle immédiatement de $\frac{dP}{dQ}(a_1, a_2) = \frac{p(a_1)q(a_2)}{q(a_1)p(a_2)} = \frac{\rho(a_1)}{\rho(a_2)}$. Pour (2), sous $Q$ nous avons $(a_1, a_2) \sim q \otimes p$ et $-\mathcal{D}(a_1, a_2) = D(a_2) - D(a_1)$, de sorte que les deux espérances composant $V_{P,Q}(\mathcal{D})$ valent $\Phi(D)$. Pour (3), le maximiseur non contraint de $V_{P,Q}(\mathcal{D})$ est $\mathcal{D}^\star(a_1, a_2) = \log \frac{dP}{dQ}(a_1, a_2)$, qui d'après (1) s'écrit déjà sous la forme d'une différence $\lambda(a_1) - \lambda(a_2)$. $\blacksquare$

<!--en:97417d08-->
(Remarquez que la propriété 3 repose spécifiquement sur la fonction de lien logarithmique du gain logistique ; pour d'autres gains tels que les moindres carrés, le critique de paires optimal est une fonction non linéaire de $\lambda(a_1) - \lambda(a_2)$ qui n'est pas additivement séparable ; voir l'exercice :exref:`ex_relativistic-separability-choice-loss-replace`.)

<!--en:37effc34-->
**Théorème.** *La divergence d'appariement étalonnée $d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2$ vérifie*

<!--en:e32df4d0-->
**Démonstration.** Combiner les points 2 et 3 du lemme de relèvement avec l'identité minimax de Jensen–Shannon $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$ (:numref:`sec_basic_gan`) donne $2\sup_D \Phi(D) = \sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$, ce qui établit la première égalité. L'application de l'identité d'écart d'entropie $\mathrm{JS}(P, Q) = H(\tfrac{1}{2}(P + Q)) - \tfrac{1}{2}(H(P) + H(Q))$ (:numref:`sec_basic_gan`) jointe à $H(p \otimes q) = H(q \otimes p) = H(p) + H(q)$ fournit la seconde égalité. $\blacksquare$

<!--en:c0e3aa8c-->
Reporter directement $D^\star = \lambda$ dans l':eqref:`eq_gan_rp` conduit également à l'expression explicite sous forme d'espérance :

<!--en:2d7c6be6-->
et l'identité d'information mutuelle $\mathrm{JS}(P, Q) = I((a_1, a_2); y)$ (:numref:`sec_basic_gan`) sur l'espace des paires montre que, pour un couple $(a_1, a_2)$ ordonné aléatoirement selon l'étiquette d'ordre $y \in \{0, 1\}$,

<!--en:efe739f7-->
### Bornes issues de la théorie de l'information

<!--en:85a970cb-->
À l'aide de l':eqref:`eq_gan_rp_mi`, nous pouvons relier directement $d_{\mathrm{Rp}}(p, q)$ à $\mathrm{JS}(p, q)$. Chaque coordonnée marginale $a_k$ de la paire ordonnée aléatoirement suit la loi $m = (p+q)/2$ et apporte $I(a_k; y) = \mathrm{JS}(p, q)$ nats d'information sur l'étiquette d'ordre $y$, tandis que $a_1$ et $a_2$ sont conditionnellement indépendantes sachant $y$ ($H(a_2 \mid a_1, y) = H(a_2 \mid y)$). D'après la règle de décomposition en chaîne de l'information mutuelle :

<!--en:df9aaac2-->
Comme $I(a_2; y \mid a_1) \geq 0$, $I(a_1; a_2) \geq 0$ et $d_{\mathrm{Rp}}(p, q) \leq \log 2$, nous obtenons l'encadrement fin :

<!--en:10136a66-->
Au voisinage de l'équilibre ($q \to p$), $I(a_1; a_2)$ est d'ordre quatre en $p - q$ tandis que $\mathrm{JS}(p, q)$ est d'ordre deux, si bien que $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$ (exercice :exref:`ex_relativistic-gap-twice-js`). Lorsque $p$ et $q$ ont des supports disjoints, tant $\mathrm{JS}(p, q)$ que $d_{\mathrm{Rp}}(p, q)$ saturent à $\log 2$.

<!--en:320e9bf1-->
## Classement et couverture des modes

<!--en:2426c181-->
### Le poids de rang relativiste

<!--en:6917859b-->
En dérivant $\Phi(D)$ par rapport aux paramètres $\theta$ du générateur à travers $x' = G(z)$, on obtient :

<!--en:bbf42228-->
Dans la formulation saturante à somme nulle (minimisation de $\Phi$), chaque échantillon généré est poussé selon $\nabla_\theta D(G(z))$ avec le poids $w_{\textrm{Rp}}(x')$, c'est-à-dire la probabilité adoucie que $x'$ surclasse un échantillon réel $x \sim p$ tiré au hasard. Dans la formulation non saturante (`rpgan_loss_G`, qui minimise $-\mathbb{E}[\log \sigma(D(x') - D(x))]$), ce poids devient $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x) - D(x'))]$. Contrairement aux poids par échantillon individuel $\sigma(\pm D(x'))$, qui ne comparent $D(x')$ qu'à zéro, le poids relativiste compare $D(x')$ à la distribution des scores réels $D(x)$ et demeure invariant par toute translation constante de $D$.

<!--en:64e667b5-->
### Paysages d'appariement fixe et de toutes les paires

<!--en:af38e704-->
Le classement par paires élimine-t-il les minima locaux d'abandon de modes ? :citet:`Sun.Fang.Schwing.2020` ont analysé le cadre discret de $n$ points réels distincts $x_1, \ldots, x_n$ et de $n$ points générés librement mobiles $x'_1, \ldots, x'_n$ évalués face au critique de meilleure réponse exacte $D$ :

<!--en:c88714c2-->
Ici, $\mathcal{E}_{\mathrm{GAN}}$ désigne l'objectif classique par échantillon individuel, $\mathcal{E}_{\mathrm{diag}}$ l'objectif à *appariement fixe* (où le point réel $x_i$ reste apparié en permanence au point généré $x'_i$), et $\mathcal{E}_{\mathrm{all}}$ la moyenne sur l'ensemble des $n^2$ paires réel–généré. Une configuration dans laquelle tous les $x'_i$ tombent sur des points réels mais où au moins deux d'entre eux coïncident (laissant au moins un point réel non couvert) est appelée une *collision*. :citet:`Sun.Fang.Schwing.2020` ont démontré que chaque collision (au nombre de $n^n - n!$) constitue un minimum local strict de $\mathcal{E}_{\mathrm{GAN}}$, tandis que $\mathcal{E}_{\mathrm{diag}}$ possède depuis toute collision un chemin de sortie croissant au plus nullement jusqu'au minimum global $-\log 2$.

<!--en:cf90bd07-->
Nous pouvons le vérifier directement pour $n = 2$ et $n = 3$. En notant $\hat p$ et $\hat q$ les lois empiriques, on a $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat p, \hat q) - \log 2$ et $\mathcal{E}_{\mathrm{all}} = \mathrm{JS}(\hat p \otimes \hat q, \hat q \otimes \hat p) - \log 2$, tandis que $\mathcal{E}_{\mathrm{diag}}$ vaut $-\log 2$ multiplié par la fraction d'arêtes orientées $i \to \text{gen}[i]$ appartenant à un cycle (exercice :exref:`ex_relativistic-random-repairing`).

<!--en:a052f601-->
Déplacer $x'_2$ de $0$ à $0.1$ accroît la perte classique ainsi que la perte sur toutes les paires (confirmant que la collision `[0, 0]` est un minimum local strict pour l'une comme pour l'autre), tout en laissant la perte à appariement fixe inchangée à $-\frac{1}{2}\log 2$. Pour inspecter systématiquement les $n^n$ configurations, `count_bad_minima(n)` teste chaque affectation face aux perturbations locales fournies par `small_moves(gen)` :

<!--en:351b1bc5-->
L'exécution de `count_bad_minima` pour $n \in \{2, 3\}$ compare le nombre de minima locaux stricts sous-optimaux de chaque objectif au nombre théorique de collisions $n^n - n!$ :

<!--en:108672dd-->
Point crucial, l'énumération montre que si la perte à couplage fixe $\mathcal{E}_{\mathrm{diag}}$ ne compte aucun minimum de collision, la perte sur toutes les paires $\mathcal{E}_{\mathrm{all}}$ possède l'intégralité des $n^n - n!$ minima de collision, exactement comme $\mathcal{E}_{\mathrm{GAN}}$. Or, comme l'entraînement standard par mini-lots rééchantillonne à chaque pas des mini-lots réels et générés indépendants, son objectif espéré sur les appariements aléatoires est $\mathcal{E}_{\mathrm{all}}$ et non $\mathcal{E}_{\mathrm{diag}}$ (exercice :exref:`ex_relativistic-random-repairing`). Ainsi, le théorème de paysage établi par :citet:`Sun.Fang.Schwing.2020` ne s'applique qu'à un couplage bijectif fixe, et tout bénéfice de RpGAN par mini-lots sur la couverture des modes doit être vérifié empiriquement (:numref:`sec_gan_convergence`).

<!--en:b7bf1cc2-->
### Appariement saturant et non saturant lors de l'entraînement

<!--en:24b2d63c-->
La perte saturante du générateur ($\Phi$) et sa perte non saturante (`rpgan_loss_G`) partagent toutes deux le minimum global $q = p$. Lorsque $p$ et $q$ se chevauchent déjà, comme sur le banc d'essai du mélange gaussien à 3 modes de la :numref:`subsec_gan_objectives_testbed`, les deux variantes convergent à quelques millièmes de nat près :

<!--en:2288bd7b-->
Les deux variantes s'ajustent aux données à quelques millièmes de nat ou moins. Les exécutions non saturantes franchissent 0,01 nat entre les pas 2200 et 2600, tout comme le faisait la perte logistique de la :numref:`sec_gan_objectives`, de sorte que l'appariement ne perd rien en qualité d'ajustement, et les exécutions saturantes, dont le poids n'est pas faible près des données, franchissent ce seuil en premier, au pas 1800 lors de chaque essai.

<!--en:2b05de8b-->
En revanche, lorsque le générateur démarre loin des données ($\theta_0 = 6$ dans `d2l.train_shift` de la :numref:`subsec_gan_objectives_separated_start`), chaque échantillon généré est classé bien en dessous de tous les échantillons réels ($D(x') \ll D(x)$), ce qui annule le poids de rang saturant $w_{\textrm{Rp}}(x')$ :

<!--en:b9dc8c9e-->
En partant de $\theta_0 = 6$, le générateur par appariement saturant présente un gradient médian inférieur à $5 \times 10^{-4}$ et demeure bloqué en $\theta \approx 6.00$ au bout de 1500 pas, tandis que le générateur par appariement non saturant (`rpgan_loss_G`) reçoit des gradients d'environ $\sim 3$ et atteint $|\theta| < 0.5$ vers le pas 330 sur toutes les graines. Nous utilisons donc la perte d'appariement non saturante dans tout le reste du chapitre.

<!--en:30ac03ff-->
## Résumé

<!--en:637dea50-->
L'objectif d'appariement relativiste (RpGAN) maximise la log-vraisemblance de Bradley–Terry $\Phi(D) = \mathbb{E}_{x \sim p, x' \sim q}[\log \sigma(D(x) - D(x'))]$ consistant à classer un échantillon réel au-dessus d'un échantillon généré, restituant ainsi le logarithme du rapport de densités $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ à une constante additive près. Le relèvement de $(a_1, a_2)$ à l'espace produit $\mathcal{X} \times \mathcal{X}$ montre que la valeur optimale étalonnée $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ est égale à $\mathrm{JS}(p \otimes q, q \otimes p) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$, qui vérifie $\mathrm{JS}(p, q) \leq d_{\mathrm{Rp}}(p, q) \leq \min(2\,\mathrm{JS}(p, q), \log 2)$. Bien qu'un couplage bijectif permanent $\mathcal{E}_{\mathrm{diag}}$ élimine les minima discrets de collision liés à l'abandon de modes face au critique de meilleure réponse, le rééchantillonnage indépendant par mini-lots revient en moyenne à l'objectif sur toutes les paires $\mathcal{E}_{\mathrm{all}}$ et conserve ces minima. Enfin, lorsque les échantillons générés se trouvent loin des données, le poids de rang saturant $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ s'annule, alors que le poids non saturant $1 - w_{\textrm{Rp}}(x')$ demeure proche de $1$ et préserve le gradient du générateur.

<!--en:2294243a-->
## Exercices

<!--en:d378be3e-->
1. [code] **Poids de rang saturants et non saturants.** Considérez un espace discret à 5 états muni de la loi des données $p = (0.35, 0.25, 0.20, 0.12, 0.08)$ et de la loi du générateur $q = (0.02, 0.05, 0.13, 0.30, 0.50)$.
    1. À l'aide de la fonction `js` de la cellule à deux états, calculez $\mathrm{JS}(p, q)$ et $d_{\mathrm{Rp}}(p, q)$, en vérifiant que $\mathrm{JS}(P, Q)$ sur les 25 états de paires coïncide avec $\sup_D \Phi(D) + \log 2$ en $D = \lambda$ ($\approx 0.234$ et $0.377$).
    1. Évaluez le poids saturant $w_{\mathrm{Rp}}$ (:eqref:`eq_gan_rp_weights`) et le poids non saturant $1 - w_{\mathrm{Rp}}$ en chaque état sous $D = \lambda$, puis comparez leurs espérances sous $q$.
    1. En $D = \lambda$, montrez que $\mathbb{E}_{x' \sim q}[w_{\mathrm{Rp}}(x')] = \iint \frac{P Q}{P + Q}\, da_1\, da_2 \leq \tfrac12$, avec égalité si et seulement si $q = p$, et que cette quantité tend vers zéro lorsque les supports de $p$ et de $q$ s'écartent.
    1. Exécutez `d2l.train_shift` avec le critique d'appariement et les deux pertes du générateur à partir de décalages initiaux `theta0` $\in \{1, 2, 3, 4\}$ (trois graines chacun) afin de déterminer l'éloignement à partir duquel le générateur saturant stagne.
   :exlabel:`ex_relativistic-zero-sum-weights`

<!--en:d3b008b1-->
1. **Écart entre $d_{\mathrm{Rp}}$ et $2\,\mathrm{JS}(p, q)$.** ● Considérez la paire $(a_1, a_2)$ ordonnée aléatoirement et son étiquette d'ordre $y$ introduites dans l':eqref:`eq_gan_rp_mi`.
    1. Montrez que $a_1$ et $a_2$ sont conditionnellement indépendantes sachant $y$ et que $I(a_k; y) = \mathrm{JS}(p, q)$ pour $k \in \{1, 2\}$.
    1. Lorsque $p$ et $q$ ont des supports disjoints, calculez directement $I(a_1; a_2)$ à partir du mélange de paires $\tfrac12(P + Q)$ et vérifiez que $I(a_1; a_2) = \mathrm{JS}(p, q) = \log 2$.
    1. Pour une perturbation locale $q = p\,(1 + \epsilon v)$ vérifiant $\mathbb{E}_p[v] = 0$, montrez que $\mathrm{JS}(p, q) = \Theta(\epsilon^2)$ tandis que $I(a_1; a_2) = \Theta(\epsilon^4)$, de sorte que $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) \to 2$ lorsque $\epsilon \to 0$.
    1. Vérifiez numériquement l'identité $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ sur la distribution à 5 états de l'exercice :exref:`ex_relativistic-zero-sum-weights`.
   :exlabel:`ex_relativistic-gap-twice-js`

<!--en:90c57ade-->
1. **Deux lois gaussiennes.** Soient $p = \mathcal{N}(0, I_d)$ et $q = \mathcal{N}(\mu, I_d)$ sur $\mathbb{R}^d$.
    1. Montrez que $\lambda(x)$ est affine en $x$ et que $u = \lambda(x') - \lambda(x)$ dans l':eqref:`eq_gan_rp_explicit` suit une loi gaussienne ; déterminez sa moyenne et sa variance.
    1. Exprimez $\mathrm{JS}(p, q)$ sous la même forme et trouvez la constante d'échelle $c$ telle que $\mathrm{JS}\big(p, \mathcal{N}(c\mu, I_d)\big) = d_{\mathrm{Rp}}(p, q)$ pour tout $\mu$.
    1. Évaluez $d_{\mathrm{Rp}}(p, q)$ et $\mathrm{JS}(p, q)$ par quadrature 1D pour $\|\mu\| \in \{0.1, 1, 2, 4\}$ et comparez leur rapport aux limites locale et de grand éloignement.
   :exlabel:`ex_relativistic-two-gaussians`

<!--en:56c1a17f-->
1. **Séparabilité du critique de paires.** ● Remplacez $\log \sigma$ dans l':eqref:`eq_gan_rp` par une fonction de gain concave générale $\ell$, ce qui donne $\Phi_\ell(D) = \mathbb{E}_{x \sim p, x' \sim q}[\ell(D(x) - D(x'))]$.
    1. Pour le gain des moindres carrés $\ell(t) = -(1 - t)^2$, montrez que le critique de paires optimal non contraint sur $\mathcal{X} \times \mathcal{X}$ vaut $2\eta - 1 = \tanh\big(\tfrac{\lambda(a_1) - \lambda(a_2)}{2}\big)$ avec $\eta = P/(P + Q)$, qui n'est pas additivement séparable sous la forme $D(a_1) - D(a_2)$.
    1. Sur l'exemple à 5 états de l'exercice :exref:`ex_relativistic-zero-sum-weights`, calculez l'écart entre l'optimum non contraint sur les paires et $\sup_{D \in \mathbb{R}^5} 2\,\Phi_\ell(D)$.
    1. Sous le gain logistique avec une probabilité a priori d'ordre déséquilibrée $\alpha \neq \tfrac12$, établissez le critique de paires optimal au sens de Bayes et montrez comment enrichir la classe des différences $D(a_1) - D(a_2)$ pour l'atteindre.
   :exlabel:`ex_relativistic-separability-choice-loss-replace`

<!--en:bc16e062-->
1. [code] **Couplage fixe face au réappariement aléatoire.** ●●
    1. Démontrez la règle des cycles employée dans `losses` pour $\mathcal{E}_{\mathrm{diag}}$ : sur toute arête orientée hors cycle, le critique peut faire tendre $D(x_i) - D(x'_i) \to +\infty$ de sorte que sa perte s'annule, tandis que le long d'un $k$-cycle la somme des différences est nulle et la concavité de $\log \sigma$ donne un maximum de $-k\log 2$ à scores égaux.
    1. Étendez `count_bad_minima` à $n = 4$ (256 configurations) et vérifiez les décomptes obtenus pour $\mathcal{E}_{\mathrm{GAN}}$, $\mathcal{E}_{\mathrm{all}}$ et $\mathcal{E}_{\mathrm{diag}}$.
    1. Définissez l'objectif de meilleure réponse moyenné sur les permutations $\frac{1}{n!} \sum_\pi \sup_D \frac{1}{n} \sum_i \log \sigma(D(x_i) - D(x'_{\pi(i)}))$ et comptez ses minima locaux stricts sous-optimaux pour $n = 3$. Comparez ce régime à celui d'un critique s'adaptant lentement au fil de nombreux mini-lots réappariés aléatoirement (qui fait face à $\mathcal{E}_{\mathrm{all}}$).
   :exlabel:`ex_relativistic-random-repairing`

<!--en:adb62eb1-->
[Discussions](https://d2l.discourse.group/t/36810)

<!--en:6b6051e4-->
Objectifs relativistes et classement par paires<br>**critique d'appariement de Bradley–Terry · invariance par translation · divergence JS sur mesures produits · bornes d'information · paysages d'appariement fixe et aléatoire**

<!--en:fa64a2ec-->
::: {.slide title="Des seuils absolus au classement par paires"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:1e28327e-->
Un discriminateur par échantillon individuel évalue chaque observation $x$ par rapport à un seuil nul fixe ($D(x) \gtrless 0$), tandis que les modèles de préférences par paires, comme les modèles de récompense de Bradley–Terry en RLHF, prédisent lequel de deux candidats l'emporte à partir de leur différence de scores :

<!--en:5088f224-->
- **Fragilité du seuil sous décalage des scores :** ajouter une constante $b$ à tous les scores du critique inverse les verdicts individuels par rapport à $0$, alors même que l'ordre relatif entre échantillons réels et générés n'a pas changé.

<!--en:a1121de6-->
- **Appariement relativiste (RpGAN ; Jolicoeur-Martineau, 2019) :** apparie un échantillon réel $x \sim p$ à un échantillon généré $x' \sim q$ et prédit lequel est réel à partir de leur différence $D(x) - D(x')$.

<!--en:0bfa90d6-->
- **Trois questions clés :** (1) Le classeur optimal estime-t-il toujours $\lambda(x) = \log(p(x)/q(x))$ ? (2) Quelle divergence mesure-t-il ? (3) Quand le classement par paires empêche-t-il l'effondrement de modes ?

<!--en:5720a4f4-->
::: {.slide title="L'objectif d'appariement de Bradley–Terry (RpGAN)"}

<!--en:4704b0ac-->
[Formulation et implémentation]{.kicker}

<!--en:c1ec06c7-->
Étant donné une paire indépendante $(x, x')$ avec $x \sim p$ et $x' \sim q$, l'objectif d'appariement relativiste modélise la probabilité que $x$ surclasse $x'$ par la **vraisemblance de Bradley–Terry** $\sigma(D(x) - D(x'))$ :

<!--en:e37eeb14-->
- Le critique maximise $\Phi(D)$ (minimise $-\Phi(D) = \mathbb{E}[\operatorname{softplus}(D(x') - D(x))]$ sur les paires alignées $(x_i, x'_i)$ du mini-lot), tandis que la perte non saturante pratique du générateur `rpgan_loss_G` permute les arguments :

<!--en:fd363a8e-->
::: {.slide title="Invariance par translation et critique d'appariement optimal"}

<!--en:8fc0c5eb-->
[Théorème d'optimalité]{.kicker}

<!--en:e8eaf26e-->
- **Invariance par translation :** pour toute constante $b \in \mathbb{R}$, $\Phi(D + b) = \Phi(D)$. Le signe d'un score individuel $D(x')$ est arbitraire ; on surveille l'**exactitude de classement par paires** $P(D(x) > D(x'))$.

<!--en:c123e5dc-->
- **Classeur optimal unique :** comme $\log \sigma$ est strictement concave, annuler la dérivée fonctionnelle $\delta \Phi / \delta D(t)$ identifie $D^\star(x) = \lambda(x) + c$ de façon unique à une translation additive $c$ près.

<!--en:384990e3-->
::: {.slide title="Exemple résolu : classement par paires sur deux états"}

<!--en:b1fd6283-->
[Calcul concret]{.kicker}

<!--en:b6177ede-->
Sur un espace à deux états $\{0, 1\}$ avec $p = (0.8, 0.2)$ et $q = (0.2, 0.8)$, comparaison de la loi produit $P = p \otimes q$ (échantillon réel en premier) à $Q = q \otimes p$ (échantillon réel en second) :

<!--en:5a7ad8de-->
| Couple ordonné $(a_1, a_2)$ | $(0, 0)$ (Ex aequo) | $(1, 1)$ (Ex aequo) | $(0, 1)$ (Mixte) | $(1, 0)$ (Mixte) |

<!--en:8ddcabeb-->
| **$P = p \otimes q$ (réel en premier)** | $0.16$ | $0.16$ | **$0.64$** | $0.04$ |

<!--en:84b72ec3-->
| **$Q = q \otimes p$ (réel en second)** | $0.16$ | $0.16$ | $0.04$ | **$0.64$** |

<!--en:eb156980-->
- Les paires ex aequo $(0, 0)$ et $(1, 1)$ n'apportent aucune information d'ordre, tandis que la paire mixte $(0, 1)$ identifie l'élément réel avec une probabilité a posteriori $\frac{0.64}{0.64 + 0.04} = \frac{16}{17} \approx 94.1\%$ (contre $80\%$ avec un seul échantillon).

<!--en:2a3ddb1d-->
- En $D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$, le gain $\sup_D \Phi(D) + \log 2 \approx 0.319$ nats est égal à $\mathrm{JS}(P, Q)$ (soit $1.66\times$ plus que $\mathrm{JS}(p, q) \approx 0.193$ nats) :

<!--en:22143f9d-->
::: {.slide title="Relèvement à l'espace produit : pourquoi les différences suffisent"}

<!--en:38fb7b94-->
[Le lemme de relèvement]{.kicker}

<!--en:07bca067-->
- **Jeu de perte logarithmique sur l'espace produit :** interpréter un couple ordonné $(a_1, a_2)$ comme un tirage unique issu de $P = p \otimes q$ (réel en premier) face à $Q = q \otimes p$ (réel en second).

<!--en:dfad0bd0-->
- **Absence d'écart de restriction :** comme le maximiseur non contraint sur les paires $\mathcal{D}^\star(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$ s'écrit déjà sous forme de différence, restreindre les critiques à $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ atteint exactement le supremum $V_{P,Q} = 2\,\Phi(D)$.

<!--en:b6f033e4-->
::: {.slide title="Théorème : la divergence d'appariement étalonnée"}

<!--en:fab0cf90-->
[Jensen–Shannon sur l'espace produit]{.kicker}

<!--en:1096a682-->
- **Formes entropique et par espérance explicite :** vaut $H(\frac{1}{2}(p \otimes q + q \otimes p)) - H(p) - H(q) = \log 2 - \mathbb{E}_{p,q}[\log(1 + \frac{q(x)p(x')}{p(x)q(x')})]$.

<!--en:d60f9f9b-->
- **Interprétation par l'information mutuelle :** pour un couple $(a_1, a_2)$ ordonné au hasard selon l'étiquette $y \in \{0, 1\}$, $d_{\mathrm{Rp}}(p, q) = I((a_1, a_2); y)$ mesure l'information que porte la paire sur l'identité de l'élément réel.

<!--en:ac634560-->
::: {.slide title="Bornes d'information : comparaison de d_Rp et JS"}

<!--en:63971820-->
[Décomposition en chaîne de l'information mutuelle]{.kicker}

<!--en:b25b22fe-->
- **Près de l'équilibre ($q \to p$) :** la redondance $I(a_1; a_2) = \Theta(\|p - q\|^4)$ s'annule plus vite que $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$, d'où $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$.

<!--en:80302fd1-->
- **Encadrement général :** $\mathrm{JS}(p, q) \le d_{\mathrm{Rp}}(p, q) \le \min(2\,\mathrm{JS}(p, q), \log 2)$, saturant toujours à $\log 2$ sur des supports disjoints.

<!--en:7f9bbdc9-->
::: {.slide title="Le poids de rang relativiste dans les mises à jour du générateur"}

<!--en:53d1dafc-->
[Pondération du gradient par échantillon]{.kicker}

<!--en:b00f11f1-->
- **Poids de rang saturant face à non saturant :** $w_{\textrm{Rp}}(x')$ est la probabilité espérée de victoire de $x'$ face aux données réelles $x \sim p$ ; `rpgan_loss_G` emploie $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x) - D(x'))] \approx 1$ lorsque $D(x') \ll D(x)$.

<!--en:39568240-->
- **Comparaison invariante par translation :** compare $D(x')$ à la distribution courante des scores réels $D(x)$ plutôt qu'à un seuil fixe nul.

<!--en:facbc8de-->
::: {.slide title="Paysages discrets de couverture de modes : trois objectifs"}

<!--en:987570b1-->
[Analyse de Sun, Fang et Schwing]{.kicker}

<!--en:ef6f19f6-->
- **Trois régimes de couplage :** $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat{p}, \hat{q}) - \log 2$ (échantillon individuel), $\mathcal{E}_{\mathrm{diag}}$ (couplage bijectif permanent 1 à 1 $x_i \leftrightarrow x'_i$) et $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$ (ensemble des $n^2$ paires).

<!--en:17c54863-->
- **Collisions ($n^n - n!$ configurations) :** chaque $x'_i$ repose sur un point réel $\{x_1, \ldots, x_n\}$ mais au moins deux coïncident, laissant un mode réel non couvert.

<!--en:a8a71a1b-->
::: {.slide title="Sortir d'une collision : appariement fixe face à toutes les paires"}

<!--en:19d5f5e9-->
[Règle des cycles sur graphes orientés]{.kicker}

<!--en:08e935b0-->
Sous l'appariement fixe $\mathcal{E}_{\mathrm{diag}}$, on trace une flèche orientée de chaque indice réel $i$ vers la position de son point généré apparié $x'_i$. Le long de tout cycle orienté, les différences de scores $\sum (D(x_i) - D(x'_i)) = 0$ s'annulent, si bien que la concavité de $\log\sigma$ impose des scores ex aequo ($-\log 2$ par arête du cycle) ; sur les flèches hors cycle, $D(x_i) - D(x'_i) \to +\infty$ atteint $0$ :

<!--en:7f3ea63d-->
- Lorsque les deux points générés entrent en collision sur $x_1$ (`[0, 0]`) et que $x'_2$ s'en écarte vers $x_2$ (`[0, 0.1]`), tant $\mathcal{E}_{\mathrm{GAN}}$ que $\mathcal{E}_{\mathrm{all}}$ **augmentent** strictement (passant de $-0.477$ et $-0.347$ à $-0.347$ et $-0.173$), piégeant $x'_2$ sur la collision.

<!--en:d7661e01-->
- Sous l'appariement fixe $\mathcal{E}_{\mathrm{diag}}$, la boucle $1 \to 1$ reste à égalité à $-\log 2$ tandis que l'arête hors cycle $2 \to x'_2$ demeure à $0$, de sorte que la perte reste **parfaitement plate** à $-0.5\log 2 \approx -0.347$ sur tout le trajet jusqu'à $x_2$.

<!--en:c7e13e66-->
::: {.slide title="Énumérer les minima sous-optimaux de collision"}

<!--en:ea5dd031-->
[Couplage fixe face au réappariement par mini-lots]{.kicker}

<!--en:a97188e2-->
Décompte, parmi toutes les affectations dans $\{0, \ldots, n-1\}^n$ ($n = 2, 3$), des collisions qui constituent des minima locaux stricts :

<!--en:d13cacf2-->
::: {.slide title="Pourquoi l'entraînement par mini-lots subit les collisions de toutes les paires"}

<!--en:e623fc07-->
[Piège pratique]{.kicker}

<!--en:8a452706-->
- **Ce qu'ont démontré Sun et al. (2020) :** l'objectif à couplage bijectif fixe $\mathcal{E}_{\mathrm{diag}}$ possède **$0$** minimum local sous-optimal de collision ($0$ contre $n^n - n!$), car tout point en collision $x'_i$ hors cycle orienté peut se déplacer vers $x_i$ le long d'un plateau plat.

<!--en:1dc1d638-->
- **Ce qui se produit sous réappariement par mini-lots :** tirer à chaque pas de nouveaux mini-lots indépendants selon $p$ et $q$ moyenne sur les appariements aléatoires et évalue l'**espérance sur toutes les paires** $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$ (qui conserve les $n^n - n!$ minima de collision).

<!--en:3bb4f5ae-->
- **À retenir :** dans §{sec_gan_convergence}, l'expérience $2 \times 2$ sur 25 gaussiennes confirme que ce sont les pénalités de gradient $R_1 + R_2$, plutôt que le seul appariement, qui assurent la couverture des modes.

<!--en:bb42fd8a-->
::: {.slide title="Appariement saturant face à non saturant près des données"}

<!--en:b06a0c81-->
[Banc d'essai sur mélange chevauchant]{.kicker}

<!--en:6a6444c0-->
Lorsque $p$ et $q$ se recouvrent déjà, comme sur le banc d'essai du mélange de 3 gaussiennes 2D ($\mathrm{JS}(p, q_0) = 0.529$ nats), tant la perte saturante d'appariement du générateur ($\min_G \Phi(D)$, poids $w_{\textrm{Rp}}$) que la perte non saturante d'appariement (`rpgan_loss_G`, poids $1 - w_{\textrm{Rp}}$) convergent à quelques millièmes de nat près :

<!--en:63532489-->
- Près de la distribution des données, les échantillons générés surclassent fréquemment les échantillons réels ($w_{\textrm{Rp}}(x') \approx \frac{1}{2}$), de sorte qu'aucun des deux poids ne sature, et la branche saturante franchit même $\mathrm{JS} < 0.01$ nats légèrement plus tôt (pas $1{,}800$ contre $2{,}200\text{--}2{,}600$).

<!--en:8b6caa9a-->
::: {.slide title="À six unités des données : l'appariement saturant stagne"}

<!--en:a50ee01c-->
[Banc d'essai à départ séparé]{.kicker}

<!--en:5e65481b-->
Lorsqu'il est initialisé loin des données en $\theta_0 = 6.0$ sur le problème de translation gaussienne 1D ($p = \mathcal{N}(0, 1)$, $q_\theta = \mathcal{N}(\theta, 1)$), chaque échantillon généré est classé bien en dessous de chaque échantillon réel ($D(x') \ll D(x)$), entraînant $w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x') - D(x))] \to 0$ :

<!--en:3e06eb82-->
**Pourquoi utiliser systématiquement `rpgan_loss_G` :** en $\theta_0 = 6.0$, le générateur par appariement saturant reçoit un gradient médian inférieur à $5 \times 10^{-4}$ et reste bloqué à $\theta = 6.00$ après $1{,}500$ pas, tandis que le générateur non saturant ($1 - w_{\textrm{Rp}} \approx 1$) reçoit un gradient $\approx 3.1$ et atteint $|\theta| < 0.5$ vers le pas $330$.

<!--en:c26da8a5-->
::: {.slide title="Vérification des acquis : critiques relativistes et appariements"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:b4df2e32-->
Vérifier la maîtrise des objectifs relativistes par paires :

<!--en:fcb90de7-->
1. **Comportement du rapport des divergences $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q)$ :** sur l'exemple à deux états, $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) = 0.319 / 0.193 \approx 1.66$. Vers quelle valeur tend ce rapport lorsque $q \to p$, et vers quelle valeur tend-il lorsque $p$ et $q$ ont des supports disjoints ?

<!--en:64c370cc-->
2. **Chemin de sortie sous appariement fixe :** pour $n = 2$ avec l'appariement fixe $x_1 \leftrightarrow x'_1$ et $x_2 \leftrightarrow x'_2$, si les deux points générés entrent en collision sur $x_1$ ($x'_1 = x'_2 = x_1$). Que vaut la perte appariée de meilleure réponse $\mathcal{E}_{\mathrm{diag}}$, et comment évolue-t-elle lorsque $x'_2$ se déplace continûment de $x_1$ vers $x_2$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:b401ae0b-->
1. D'après $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ : lorsque $q \to p$, on a $I(a_1; a_2) = \Theta(\|p - q\|^4)$ $\ll$ $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$, de sorte que le rapport tend vers **$2$**. Sur des supports disjoints, $d_{\mathrm{Rp}}$ et $\mathrm{JS}$ saturent toutes deux à $\log 2$, si bien que le rapport tend vers **$1$**.

<!--en:7e2c3354-->
2. En $x'_1 = x'_2 = x_1$, l'arête $1 \to 1$ forme un 1-cycle (contribuant $-\frac{1}{2}\log 2$) tandis que l'arête $2 \to 1$ est hors cycle (contribuant $0$), d'où $\mathcal{E}_{\mathrm{diag}} = -\frac{1}{2}\log 2 \approx -0.347$. Tandis que $x'_2$ traverse l'espace vide vers $x_2$, $\mathcal{E}_{\mathrm{diag}}$ reste **parfaitement constante** à $-\frac{1}{2}\log 2$, puis descend à $-\log 2$ dès que $x'_2$ atteint $x_2$ (refermant le second 1-cycle $2 \to 2$).

<!--en:461ab958-->
::: {.slide title="Vérification des acquis : critiques relativistes et appariements (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:aa55925c-->
3. **Interprétation des scores individuels du critique :** après avoir entraîné un critique RpGAN, on évalue $D(x') = +3.5$ sur une image générée. La condition $D(x') > 0$ signifie-t-elle que le critique juge $x'$ plus probablement réelle que générée ?

<!--en:23db34b8-->
**Réponse :**

<!--en:f14baebd-->
3. **Non.** Comme $\Phi(D + b) = \Phi(D)$ est invariant par translation, le niveau zéro de $D$ est arbitraire. Seules les différences par paires $D(x) - D(x')$ (ou l'exactitude de classement $P(D(x) > D(x'))$) ont un sens.

<!--en:d3cb3134-->
::: {.slide title="Résumé : objectifs d'appariement relativistes"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:68e3f327-->
| Concept / Propriété | Expression mathématique | Lien avec le GAN classique à perte log | Portée pratique |

<!--en:17f9a47a-->
| **Critique de Bradley–Terry ($\Phi$)** | $\Phi(D) = \mathbb{E}_{x \sim p,\, x' \sim q}[\log\sigma(D(x) - D(x'))]$ | Remplace le seuil $D(x) \gtrless 0$ par un classement par paires | Invariant aux translations constantes $D \mapsto D + b$ |

<!--en:de2935c3-->
| **Critique de classement optimal** | $D^\star(x) = \lambda(x) + c = \log \frac{p(x)}{q(x)} + c$ | Même logarithme du rapport de densités à $c$ près | Surveiller l'exactitude par paires $P(D(x) > D(x'))$, non les signes |

<!--en:1c4fdadb-->
| **Divergence d'appariement étalonnée** | $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ $= \mathrm{JS}(p \otimes q, q \otimes p)$ | $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ | $\mathrm{JS} \le d_{\mathrm{Rp}} \le \min(2\,\mathrm{JS}, \log 2)$ ; sature à $\log 2$ |

<!--en:1f62d369-->
| **Poids de rang relativiste** | $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ | Compare $D(x')$ à la distribution réelle $D(x)$ | Utiliser le poids non saturant $1 - w_{\textrm{Rp}}(x')$ (`rpgan_loss_G`) |

<!--en:d5857cf3-->
| **Paysage fixe ou toutes paires** | $\mathcal{E}_{\mathrm{diag}}$ ($x_i \leftrightarrow x'_i$ fixe) face à $\mathcal{E}_{\mathrm{all}}$ ($n^2$ paires) | $\mathcal{E}_{\mathrm{diag}}$ a $0$ minimum de collision ; $\mathcal{E}_{\mathrm{all}}$ en a $n^n - n!$ | Le réappariement aléatoire par mini-lots revient à $\mathcal{E}_{\mathrm{all}}$ |
