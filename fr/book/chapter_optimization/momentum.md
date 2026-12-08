<!--en:69ea020b-->
# Momentum

<!--en:8604647f-->
Dans la :numref:`sec_gd`, nous avons vu pourquoi la descente de gradient ordinaire peine dans une vallée mal conditionnée : la courbure la plus raide $\lambda_{\max}$ impose le plafond de stabilité $\eta < 2/\lambda_{\max}$, forçant la direction la plus plate $\lambda_{\min}$ à ne se contracter qu'au plus en $O(1/\kappa)$ par pas, où $\kappa = \lambda_{\max}/\lambda_{\min}$ est le nombre de conditionnement. La descente de gradient ordinaire est lente parce que chaque pas ne s'appuie que sur le gradient instantané $\mathbf{g}_t$. Or, l'historique des gradients récents recèle une information géométrique limpide : le long du fond de la vallée, les gradients successifs pointent de façon persistante dans la même direction, tandis qu'en travers des parois raides ils alternent de signe à mesure que l'itéré rebondit d'un bord à l'autre.

<!--en:06950f0c-->
:citet:`Polyak.1964` a proposé d'avancer selon une somme pondérée exponentiellement des gradients passés, appelée **vitesse**, afin que les composantes persistantes selon les directions plates s'accumulent tandis que les composantes oscillantes en travers des directions raides s'annulent. À l'image d'une bille lourde roulant au fond d'une gouttière en présence de frottements, le **momentum de la boule lourde** (heavy-ball momentum) ramène le nombre d'itérations au pire cas sur une cuvette quadratique de $O(\kappa)$ à $O(\sqrt{\kappa})$, au seul prix du stockage d'un accumulateur de vitesse par paramètre.

<!--en:36e5beac-->
Dans cette section, nous analysons la récurrence de vitesse, sa taille de pas effective et son échelle de temps de mémoire, ainsi que la loi d'accélération en $\sqrt{\kappa}$ par amortissement critique. Nous testons ensuite le momentum sur la régression softmax en lot complet et sur l'entraînement par mini-lots de `FashionCNN`, introduisons le momentum à anticipation de Nesterov et établissons des règles pratiques pour régler $\beta$ et $\eta$.

<!--en:dfc60fe6-->
## La méthode du momentum

<!--en:46752dd1-->
### Vitesse et taille de pas effective

<!--en:5b5be529-->
Étant donné le gradient $\mathbf{g}_t$ au pas $t$ (exact ou sur mini-lot), le momentum de la boule lourde maintient un vecteur de vitesse $\mathbf{v}_t$ initialisé à $\mathbf{v}_0 = \mathbf{0}$ et effectue la mise à jour :

<!--en:e4811ab0-->
où $\beta \in [0, 1)$ désigne le coefficient de momentum ($\beta = 0$ redonne la descente de gradient ordinaire). Dérouler la récurrence exprime la vitesse comme une somme pondérée exponentiellement de tous les gradients passés :

<!--en:7f63dedf-->
Observons l'effet de cette somme pondérée sur les deux coordonnées de la vallée $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4$) pour $\eta = 0.6$, valeur supérieure à la limite de stabilité $2/\lambda_2 = 0.5$ de la descente de gradient ordinaire, où celle-ci diverge le long de $x_2$ d'un facteur $1 - 4(0.6) = -1.4$ à chaque pas. L'ajout d'un momentum $\beta = 0.5$ stabilise la trajectoire et ramène les deux coordonnées à moins de $0.01$ de l'origine en $20$ pas :

<!--en:ae08f7d7-->
Deux cas limites expliquent pourquoi le momentum accélère simultanément la coordonnée plate tout en stabilisant la coordonnée raide :

<!--en:6c72fa63-->
* **Gradients persistants (fond plat) :** lorsque les gradients successifs demeurent presque constants ($\mathbf{g}_{t-k} \approx \mathbf{g}$), la vitesse s'accumule jusqu'à $\mathbf{v}_t \approx (1 + \beta + \beta^2 + \cdots)\mathbf{g} = \frac{1}{1-\beta}\mathbf{g}$, procurant la **taille de pas effective**
  $$\eta_\textrm{eff} = \frac{\eta}{1-\beta}.$$

<!--en:cb56143c-->
* **Gradients alternés (parois raides) :** lorsque les gradients successifs alternent de signe ($\mathbf{g}_{t-k} \approx (-1)^k \mathbf{g}$), la série géométrique a pour somme $1 - \beta + \beta^2 - \cdots = \frac{1}{1+\beta}$, amortie à une taille de pas effective de $\frac{\eta}{1+\beta}$.

<!--en:3436c174-->
La :numref:`fig_opt_momentum_gain` illustre ces deux régimes pour des gradients d'amplitude unitaire.

<!--en:4da29d1d-->
![La vitesse $v_t = \beta v_{t-1} + g_t$ (en bleu) pour des gradients unitaires $g_t$ (barres grises) à $\beta = 0.5$. À gauche : des gradients de même signe s'additionnent et $v_t$ tend vers $1/(1-\beta) = 2$. À droite : des gradients de signes alternés se compensent largement et $v_t$ s'établit dans une oscillation d'amplitude $1/(1+\beta) = 2/3$.](../img/mdl-opt-momentum-gain.svg)

<!--en:e013621c-->
Pour $\eta = 0.6$ et $\beta = 0.5$, le momentum amplifie la progression le long du fond de la vallée jusqu'à $\eta_{\text{eff}} = 0.6 / 0.5 = 1.2$ tout en amortissant les oscillations transversales entre les parois raides à $0.6 / 1.5 = 0.4 < 0.5$. Par conséquent, le plafond de stabilité associé à une courbure $\lambda$ passe de $\eta\lambda < 2$ à $\eta\lambda < 2(1 + \beta)$ (exercice :exref:`ex_momentum-stability`).

<!--en:4f710858-->
### Échelle de temps de $\beta$ et bruit de mini-lot

<!--en:97ad41ef-->
Comme la somme des poids $1, \beta, \beta^2, \ldots$ vaut $1/(1-\beta)$, la vitesse possède une fenêtre de mémoire effective de $\tau = 1/(1-\beta)$ pas et une demi-vie de $\log(1/2)/\log\beta$ pas :

<!--en:cec865dd-->
Faire passer $\beta$ de $0.9$ à $0.99$ multiplie par dix à la fois l'horizon de mémoire et la taille de pas effective $\eta_{\text{eff}} = \eta/(1-\beta)$ (de $10$ pas à $100$ pas).

<!--en:756f357f-->
En présence de gradients stochastiques $\mathbf{g}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t$, moyenner sur $1/(1-\beta)$ pas réduit-il la boule de bruit stationnaire de la :numref:`sec_sgd` ? Non : chaque perturbation aléatoire $\boldsymbol{\xi}_t$ entre dans $\mathbf{v}_t$ avec un poids $1$ puis décroît en $\beta^k$ au fil des pas suivants, apportant un déplacement cumulé égal à $\eta(1 + \beta + \beta^2 + \cdots)\boldsymbol{\xi}_t = \eta_{\text{eff}}\boldsymbol{\xi}_t$. Ainsi, à taille de pas effective égale $\eta_{\text{eff}} = \eta/(1-\beta)$, la SGD avec et sans momentum se stabilise dans des boules de bruit stationnaires de variance quasi identique (exercice :exref:`ex_momentum-momentum-under-minibatch-noise`). Lorsqu'on augmente $\beta$ dans un entraînement limité par le bruit, il convient donc de faire varier $\eta$ proportionnellement à $1 - \beta$ afin de maintenir $\eta_{\text{eff}}$ constant.

<!--en:3834eb8f-->
## Accélération et amortissement critique

<!--en:7ccb4310-->
Quel couple $(\eta, \beta)$ est optimal sur une forme quadratique de valeurs propres $\lambda_{\min} \le \cdots \le \lambda_{\max}$ et de nombre de conditionnement $\kappa = \lambda_{\max}/\lambda_{\min}$ ? :citet:`Polyak.1964` a démontré qu'en posant

<!--en:e5dcb3f6-->
on atteint le facteur de contraction au pire cas par pas

<!--en:fa1b1dbe-->
ramenant le nombre de pas requis pour atteindre une exactitude relative $\epsilon$ de $\frac{\kappa}{2}\log(1/\epsilon)$ à $\frac{\sqrt{\kappa}}{2}\log(1/\epsilon)$ (:numref:`subsec_mdl-momentum-acceleration`).

<!--en:997bd433-->
Pour comprendre pourquoi le facteur de contraction vaut $\sqrt{\beta^\star}$, substituons $\eta v_t = x_t - x_{t+1}$ dans la mise à jour 1D de la vitesse selon un vecteur propre de courbure $\lambda$ afin d'obtenir la récurrence linéaire d'ordre deux

<!--en:c97db829-->
dont le polynôme caractéristique s'écrit $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$. D'après les relations de Viète, le produit des deux racines vaut $z_1 z_2 = \beta$. Dès que le discriminant $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta$ est négatif ou nul (ce qui se produit pour tout $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$), les racines forment une paire de nombres complexes conjugués de même module $|z_1| = |z_2| = \sqrt{\beta}$, indépendant de la courbure $\lambda$ (:numref:`fig_opt_critical_damping`).

<!--en:4b4a7fe1-->
![Facteur de contraction par pas du momentum de la boule lourde selon une courbure $\lambda$ en fonction de $\beta$. La convergence est la plus rapide au seuil d'amortissement critique $\beta_\textrm{c} = (1 - \sqrt{\eta\lambda})^2$ ; en dessous de $\beta_\textrm{c}$ le mode est suramorti, tandis qu'au-dessus de $\beta_\textrm{c}$ il oscille avec un module $\sqrt{\beta}$.](../img/mdl-opt-critical-damping.svg)

<!--en:952b3f5a-->
Les paramètres optimaux de l':eqref:`eq_momentum-optimal` égalisent les seuils d'amortissement critique de la valeur propre la plus plate et de la plus raide, $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$, amortissant de façon critique les deux modes extrêmes tout en garantissant que chaque valeur propre intermédiaire $\lambda \in [\lambda_{\min}, \lambda_{\max}]$ réside dans le régime sous-amorti à racines complexes et se contracte au taux $\sqrt{\beta^\star}$.

<!--en:204174d9-->
Dans notre vallée ($\kappa = 20$), l':eqref:`eq_momentum-optimal` donne $\eta^\star \approx 0.668, \beta^\star \approx 0.403$, abaissant le facteur de contraction asymptotique de $0.905$ à $\sqrt{\beta^\star} \approx 0.635$ et réduisant le nombre de pas requis pour atteindre une erreur relative de $10^{-6}$ de $139$ à $40$ :

<!--en:9245e22c-->
Remarquez la quatrième ligne ($\eta = 0.3, \beta = 0.8$) : choisir $\beta$ nettement au-dessus du seuil critique $\beta_{\text{c}}$ laisse les deux coordonnées sous-amorties de module $\sqrt{0.8} \approx 0.894$, amenant la trajectoire à dépasser l'origine et à osciller longuement autour d'elle :

<!--en:0981e9c1-->
## Le momentum sur des données réelles

<!--en:2c4af4d7-->
Notre analyse prédit deux régimes distincts lors de l'entraînement sur des données :

<!--en:72ed1371-->
1. **Régime limité par la courbure (gradients précis, grand $\kappa$) :** le momentum autorise un pas effectif $\eta_{\text{eff}}$ nettement supérieur et réduit considérablement le nombre d'itérations requis.

<!--en:06afa5d5-->
2. **Régime limité par le bruit (petits mini-lots) :** le plancher de bruit stationnaire est gouverné par $\eta_{\text{eff}} = \eta/(1-\beta)$, de sorte qu'ajouter $\beta = 0.9$ abaisse le taux d'apprentissage optimal d'un facteur $1 - \beta = 0.1$ tout en procurant une vitesse de convergence comparable.

<!--en:d73ceef7-->
Nous vérifions ces deux régimes sur Fashion-MNIST en comparant $\beta = 0$ et $\beta = 0.9$ sur (1) la régression softmax en lot complet ($b = 60{,}000$, gradients exacts, mal conditionnée en raison des intensités positives des pixels) et (2) `FashionCNN` (:numref:`subsec_fashioncnn`) avec de petits mini-lots ($b = 32$). Préchargeons d'abord les tenseurs normalisés de Fashion-MNIST sur l'accélérateur au sein d'un chargeur en mémoire `Batches` :

<!--en:62d3802f-->
Nous définissons ensuite le modèle linéaire initialisé à zéro `softmax_regression` ainsi que le constructeur de SGD paramétré par le momentum `make_sgd(beta)` :

<!--en:e63032a0-->
Exécutons maintenant `d2l.lr_sweep` sur `grids` pour les deux modèles avec $\beta \in \{0.0, 0.9\}$, en relevant pour chaque configuration le meilleur taux d'apprentissage, le nombre de pas requis pour atteindre la perte cible et la perte finale :

<!--en:6f291a4e-->
Les deux prédictions se vérifient quantitativement :

<!--en:a42eefb1-->
* Sur la **régression softmax** en lot complet, l'ajout d'un momentum $\beta = 0.9$ porte le taux d'apprentissage optimal de $\eta = 0.125$ à $\eta = 0.4$ ($\eta_{\text{eff}} = 4.0$, soit un pas effectif $32\times$ plus grand), divisant par plus de $6\times$ le nombre de pas requis pour atteindre une perte de $0.5$ ($625 \to 100$ pas) et abaissant la perte finale de $0.472$ à $0.365$.

<!--en:25d3708d-->
* Sur **`FashionCNN`** en petits lots ($b = 32$), l'entraînement est limité par le bruit : le taux d'apprentissage optimal descend de $\eta \approx 0.1$–$0.2$ pour $\beta = 0$ à $\eta \approx 0.02$–$0.04$ pour $\beta = 0.9$ (un facteur $5$ à $10$ qui maintient le pas effectif $\eta_{\text{eff}}$ à moins d'un cran de la grille géométrique de raison deux par rapport à sa valeur en $\beta = 0$), et les deux configurations atteignent la perte $0.3$ ainsi que des pertes finales de $0.26$ à $0.30$ dans la marge de variabilité à une graine établie à la :numref:`sec_test_models`.

<!--en:b493bcd5-->
## Momentum de Nesterov

<!--en:768cf354-->
Dans l'exécution sous-amortie ($\eta = 0.3, \beta = 0.8$), le momentum de la boule lourde dépassait le minimum parce qu'il évaluait le gradient à la position courante $\mathbf{x}_t$ plutôt qu'au point vers lequel la vitesse s'apprêtait à l'entraîner. :citet:`Nesterov.1983` a proposé d'évaluer le gradient au **point d'anticipation** $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ (:numref:`fig_opt_nesterov_lookahead`) :

<!--en:65de7c87-->
![Un pas du momentum de la boule lourde comparé au momentum de Nesterov à partir du même itéré et de la même vitesse. La boule lourde évalue le gradient en $\mathbf{x}_t$ et dépasse le minimum ; Nesterov évalue le gradient au point d'anticipation $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$, appliquant une correction immédiate de rappel.](../img/mdl-opt-nesterov-lookahead.svg)

<!--en:814d3202-->
Évaluer le gradient au point d'anticipation introduit un amortissement anticipé qui supprime les oscillations selon les directions raides. Les garanties théoriques sont également plus larges que celles du momentum de la boule lourde. Avec la constante $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$, le momentum de Nesterov atteint le taux en $\sqrt{\kappa}$ sur toute fonction régulière fortement convexe, et non sur les seules formes quadratiques. Avec le calendrier croissant $\beta_t = (t-1)/(t+2)$, il atteint le taux de convergence optimal en $O(1/t^2)$ sur toute fonction convexe régulière générale :cite:`Nesterov.2018` (:numref:`subsec_mdl-momentum-acceleration`). Nous utilisons ici un coefficient $\beta$ constant :

<!--en:db0ef59f-->
En pratique, $\beta = 0.9$ constitue une valeur par défaut robuste pour la plupart des architectures, le taux d'apprentissage se réglant à travers le pas effectif $\eta_{\text{eff}} = \eta/(1-\beta)$. Le momentum n'en applique pas moins une unique taille de pas scalaire à l'ensemble des coordonnées. Lorsque les échelles de gradient diffèrent de plusieurs ordres de grandeur d'une couche à l'autre, comme dans les transformeurs, une mise à l'échelle adaptative par coordonnée devient indispensable (:numref:`sec_adam`).

<!--en:30ac03ff-->
## Résumé

<!--en:c05f895f-->
Le momentum de la boule lourde met les paramètres à jour selon une vitesse à décroissance exponentielle $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t$ d'horizon de mémoire $1/(1-\beta)$, amplifiant les directions persistantes du gradient jusqu'à un pas effectif $\eta_{\text{eff}} = \eta/(1-\beta)$ tout en amortissant les directions à signe alterné à $\eta/(1+\beta)$ et en relevant le plafond de stabilité à $\eta\lambda < 2(1+\beta)$. Sur une cuvette quadratique de nombre de conditionnement $\kappa$, amortir de façon critique les valeurs propres extrêmes en $(\eta^\star, \beta^\star)$ ramène la complexité en nombre d'itérations de $O(\kappa)$ à $O(\sqrt{\kappa})$. Le momentum de Nesterov évalue le gradient au point d'anticipation $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$, procurant un amortissement anticipé qui supprime les oscillations sous-amorties et étend l'accélération aux fonctions convexes régulières générales. Sous un bruit de mini-lot, le momentum conserve la boule de bruit stationnaire à pas effectif égal $\eta_{\text{eff}} = \eta/(1-\beta)$, offrant de fortes accélérations dans les régimes limités par la courbure tout en imposant $\eta \propto 1 - \beta$ dans les régimes limités par le bruit.

<!--en:2294243a-->
## Exercices

<!--en:7c83754d-->
1. [code] **Grille conjointe de momentum et de taux d'apprentissage.** Exécutez `momentum_2d` sur `f_valley` pour $\beta \in \{0, 0.25, 0.5, 0.8\}$ et $\eta \in \{0.1, 0.3, 0.6, 1.0\}$ pendant au plus $1{,}000$ pas. Récapitulez le nombre de pas requis pour atteindre $\|\mathbf{x}_t\| \le 10^{-3}$ (ou la divergence) et comparez l'optimum empirique obtenu pour chaque $\eta$ à la valeur $\beta^\star$ de l':eqref:`eq_momentum-optimal` ainsi qu'à $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$.
   :exlabel:`ex_momentum-momentum-learning-rate-together`

<!--en:41e3027e-->
1. **Rapport bruit sur signal de la vitesse.** Pour $\mathbf{g}_t = \mathbf{g} + \boldsymbol{\xi}_t$ avec un bruit i.i.d. centré de variance $\sigma^2$ par coordonnée, montrez que $\mathbf{v}_t$ dans l':eqref:`eq_momentum` admet pour moyenne stationnaire $\mathbf{g}/(1-\beta)$ et pour variance stationnaire $\sigma^2/(1-\beta^2)$, réduisant ainsi le rapport bruit sur signal de la vitesse d'un facteur $\sqrt{(1-\beta)/(1+\beta)}$.
   :exlabel:`ex_momentum-velocity-noise`

<!--en:1e1a713e-->
1. **Formes équivalentes du momentum de Nesterov et stabilité.**
    1. Montrez par récurrence que la formulation employée dans les bibliothèques $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{y}_t)$, $\mathbf{y}_{t+1} = \mathbf{y}_t - \eta(\nabla f(\mathbf{y}_t) + \beta\mathbf{v}_t)$ produit exactement les mêmes vitesses que l':eqref:`eq_nesterov` en posant $\mathbf{y}_t = \mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$.
       :exlabel:`ex_momentum-two-forms-nesterov-momentum`
    1. Démontrez à partir de l':eqref:`eq_momentum-recurrence` que les deux racines de $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ appartiennent strictement au disque unité ouvert pour $0 \le \beta < 1$ si et seulement si $0 < \eta\lambda < 2(1+\beta)$.
       :exlabel:`ex_momentum-stability`

<!--en:9dc3878e-->
1. **Formulation du momentum par moyenne mobile exponentielle.** Comparez l':eqref:`eq_momentum` à la formulation par EMA normalisée $\mathbf{m}_t = \beta\mathbf{m}_{t-1} + (1-\beta)\mathbf{g}_t$, $\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha\mathbf{m}_t$ employée dans Adam (:numref:`sec_adam`). Montrez que $\mathbf{m}_t = (1-\beta)\mathbf{v}_t$, de sorte que les deux trajectoires coïncident lorsque $\alpha = \eta/(1-\beta) = \eta_{\text{eff}}$.
   :exlabel:`ex_momentum-averaged-form`

<!--en:7487ec2a-->
1. [code] **Momentum sous bruit de mini-lot à différentes tailles du lot.** ●
    1. Sur $f(x) = \frac{\lambda}{2}x^2$ avec un gradient bruité $g_t = \lambda x_t + \xi_t$, comparez la variance stationnaire des itérés de la SGD ordinaire de taille de pas $\alpha$ à celle du momentum ($\beta = 0.9$) de pas $\eta = (1-\beta)\alpha$ pour $\alpha\lambda \in \{0.05, 0.2\}$.
    1. Entraînez `d2l.FashionCNN` pendant $1{,}000$ pas pour les tailles du lot $b \in \{32, 500, 6000\}$ avec $\beta \in \{0, 0.9\}$ à pas effectif égal $\eta/(1-\beta) = 0.2$, puis balayez $\eta$ en $b = 6000$ afin de vérifier que le momentum accélère l'entraînement dès que la taille du lot est assez grande pour entrer dans le régime limité par la courbure.
   :exlabel:`ex_momentum-momentum-under-minibatch-noise`

<!--en:e6b11b68-->
[Discussions](https://d2l.discourse.group/t/1070)

<!--en:3183d2d1-->
[Discussions](https://d2l.discourse.group/t/1071)

<!--en:93649e9b-->
Momentum et gradient accéléré de Nesterov<br>**récurrence de vitesse · taille de pas effective · échelle de temps de mémoire · amortissement critique et accélération en √κ · anticipation de Nesterov**

<!--en:67a6068e-->
::: {.slide title="Pourquoi la descente de gradient sans mémoire peine dans les vallées"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:f8aa5735-->
- **Goulot d'étranglement sans mémoire en $O(\kappa)$ :** sur $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\kappa = 20$), la descente de gradient ordinaire met $47$ pas pour atteindre $1\%$ d'erreur ($139$ pas pour $10^{-6}$) car elle ignore l'alignement temporel des gradients :
  - **Le long du fond plat ($x_1$) :** les gradients pointent **de façon persistante dans la même direction**.
  - **En travers des parois raides ($x_2$) :** les gradients **changent de signe** à chaque pas.

<!--en:f6ba3323-->
- **L'idée de la boule lourde de Polyak (1964) :** accumuler une somme de vitesse à décroissance exponentielle afin que les gradients longitudinaux se renforcent et que les oscillations transversales s'annulent.

<!--en:cbe9da60-->
::: {.slide title="Momentum de la boule lourde : la récurrence de vitesse"}

<!--en:90578f94-->
[Équations de mise à jour]{.kicker}

<!--en:6eb13c6c-->
- **Mise à jour de la vitesse ($\beta \in [0, 1)$, $\mathbf{v}_0 = \mathbf{0}$) :**
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\mathbf{v}_t$$

<!--en:e57229d9-->
- **Historique géométrique déroulé :**
  $$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$$

<!--en:6b6f9187-->
- **Analogie physique :** une bille pesante dévalant $f(\mathbf{x})$ avec une inertie $\beta$ et un frottement visqueux $1 - \beta$ sur une fenêtre de mémoire $\tau = \frac{1}{1-\beta}$.

<!--en:c0c59793-->
::: {.slide title="Le momentum stabilise un taux d'apprentissage divergent (η = 0,6)"}

<!--en:06892055-->
[Trajectoire dans la vallée]{.kicker}

<!--en:2751cbb9-->
- Pour $\eta = 0.6 > 2/\lambda_2 = 0.5$, la descente de gradient ordinaire diverge violemment entre les parois raides car $x_2$ est multiplié par $1 - 4(0.6) = -1.4$ à chaque pas ($1.4^{20} \approx 837$).

<!--en:c4df96af-->
- L'ajout du momentum de la boule lourde avec **$\beta = 0.5$** *exactement au même* taux $\eta = 0.6$ amortit l'oscillation transversale et ramène les deux coordonnées à moins de $1\%$ de l'origine en **$20$ pas**.

<!--en:28f1efb2-->
- **Paradoxe apparent :** additionner les gradients passés allonge le pas total le long du fond de la vallée ; comment cela peut-il simultanément *stabiliser* la paroi raide ?

<!--en:7f9bd9ad-->
::: {.slide title="Amplification persistante et annulation par alternance"}

<!--en:40756f41-->
[La taille de pas effective]{.kicker}

<!--en:3e80f0a4-->
- **Mode persistant du fond ($\mathbf{g}_{t-k} \approx \mathbf{g}$) :** la série géométrique $\sum_{k \ge 0}\beta^k = \frac{1}{1-\beta}$ produit le pas effectif **$\eta_{\text{eff}} = \frac{\eta}{1-\beta}$** ($1.2$ pour $\eta=0.6, \beta=0.5$).

<!--en:69850254-->
- **Mode alterné des parois ($\mathbf{g}_{t-k} \approx (-1)^k\mathbf{g}$) :** la série alternée $\sum_{k \ge 0}(-\beta)^k = \frac{1}{1+\beta}$ amortit le pas à **$\eta_{\text{alt}} = \frac{\eta}{1+\beta}$** ($0.4 < 0.5$, stable).

<!--en:fe9c9156-->
- **Plafond de stabilité élargi :** $\eta\lambda_{\max} < 2(1+\beta)$, ce qui autorise des pas le long du fond $\frac{1+\beta}{1-\beta}$ fois plus grands qu'en descente de gradient ordinaire.

<!--en:5edae217-->
::: {.slide title="Comment le momentum élargit le plafond de stabilité"}

<!--en:d67b5088-->
[Stabilité et accélération maximale]{.kicker}

<!--en:b5beaac6-->
Comme un mode à inversion de signe $x_t \propto (-1)^t$ subit la taille de pas amortie $\frac{\eta}{1+\beta}$, le seuil de stabilité $\frac{\eta}{1+\beta}\lambda < 2$ est relevé d'un facteur $1 + \beta$ :

<!--en:e9fabbcd-->
| Optimiseur | Pas en inversion de signe | Plafond de stabilité pour la courbure $\lambda$ | Plafond dans la vallée ($\lambda_{\max} = 4$) | Pas stable maximal au fond $\eta_{\text{eff}}$ |

<!--en:5e33461b-->
| **Descente de gradient ordinaire ($\beta = 0$)** | $\eta$ | $\eta\lambda < 2$ | $\eta < 0.50$ | $0.50$ |

<!--en:a3595806-->
| **Momentum de la boule lourde ($\beta$)** | $\frac{\eta}{1 + \beta}$ | **$\eta\lambda < 2(1 + \beta)$** | $\eta < 0.75$ (à $\beta = 0.5$) | **$\frac{2(1+\beta)}{(1-\beta)\lambda_{\max}} = 1.50$** (à $\beta = 0.5$) |

<!--en:38ec5240-->
- À $\beta = 0.5$, le momentum peut effectuer le long du fond de la vallée un pas effectif jusqu'à $\frac{1+\beta}{1-\beta} = 3\times$ plus grand que le pas maximal stable de la descente de gradient ordinaire.

<!--en:eb90c4db-->
::: {.slide title="L'échelle de temps de mémoire et la demi-vie de β"}

<!--en:69562191-->
[Horizon exponentiel]{.kicker}

<!--en:63e6d8af-->
- Comme la somme des poids géométriques $1, \beta, \beta^2, \ldots$ vaut $\frac{1}{1-\beta}$, la vitesse moyenne les gradients sur une **fenêtre de mémoire** caractéristique :
  $$\tau = \frac{1}{1 - \beta} \text{ steps}$$

<!--en:a0ba2b60-->
- **Demi-vie :** le poids $\beta^k$ d'un gradient tombe à $0.5$ au bout de $k_{1/2} = \frac{\ln 0.5}{\ln\beta} \approx 0.693\,\tau$ pas, et les $\tau$ premiers pas concentrent toujours $1 - \beta^{1/(1-\beta)} \approx 1 - e^{-1} \approx 63\text{--}75\%$ du poids total.

<!--en:1aa8dffe-->
- Faire passer $\beta$ de $0.9 \to 0.99$ multiplie **par dix** à la fois $\tau$ et $\eta_{\text{eff}}$ ($10 \to 100$ pas).

<!--en:02b8cece-->
::: {.slide title="Momentum sous bruit de mini-lot : même plancher de bruit"}

<!--en:9ba355d1-->
[Interaction avec le bruit stochastique]{.kicker}

<!--en:600f704d-->
- **Impulsion intégrée d'une perturbation isolée $\boldsymbol{\xi}_t$ :** persiste dans $\mathbf{v}_{t+k}$ avec le poids $\beta^k$, produisant un déplacement cumulé total égal à :
  $$-\eta\,(1 + \beta + \beta^2 + \cdots)\,\boldsymbol{\xi}_t = -\frac{\eta}{1 - \beta}\,\boldsymbol{\xi}_t = -\eta_{\text{eff}}\,\boldsymbol{\xi}_t$$

<!--en:bd79a7bc-->
- **Pas de réduction gratuite de la boule de bruit à $\eta_{\text{eff}}$ égal :** le momentum étale chaque impulsion de bruit sur $\tau = \frac{1}{1-\beta}$ pas et s'établit à la même variance stationnaire que la SGD ordinaire de pas $\eta_{\text{eff}}$.

<!--en:4b82e2b8-->
- **Règle de réglage :** lorsqu'on active $\beta = 0.9$ dans un entraînement limité par le bruit, réduire $\eta$ d'un facteur $1 - \beta = 0.1$.

<!--en:f346caa3-->
::: {.slide title="Accélération quadratique optimale : de O(κ) à O(√κ)"}

<!--en:b8b673ae-->
[Loi d'accélération de Polyak]{.kicker}

<!--en:e23f921f-->
- **Réglage optimal de Polyak (1964) :**
  $$\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2}, \qquad \beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2$$

<!--en:f4d030ad-->
- **De $O(\kappa)$ à $O(\sqrt{\kappa})$ pas :** la contraction passe de $\frac{\kappa-1}{\kappa+1} \approx 1 - \frac{2}{\kappa}$ (descente ordinaire) à **$\sqrt{\beta^\star} = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} \approx 1 - \frac{2}{\sqrt{\kappa}}$** ($37\times$ moins de pas pour $\kappa = 1{,}400$).

<!--en:6a7365e2-->
- **Pourquoi $\sqrt{\beta}$ ?** Pour $\beta \ge \beta_{\text{c}}(\lambda) = (1-\sqrt{\eta\lambda})^2$, les racines caractéristiques $z_1, z_2$ sont complexes conjuguées avec $z_1 z_2 = \beta \implies |z| = \sqrt{\beta}$.

<!--en:235f7ca8-->
::: {.slide title="Récurrence du second ordre et loi des racines complexes en √β"}

<!--en:8a09bacf-->
[Pourquoi la contraction vaut √β]{.kicker}

<!--en:b5780800-->
Pourquoi *tous* les modes propres intermédiaires se contractent-ils exactement au même taux $\sqrt{\beta^\star}$ indépendamment de leur courbure $\lambda$ ?

<!--en:72a44218-->
- Le long d'un vecteur propre de courbure $\lambda$ ($g_t = \lambda x_t$), substituer $\eta v_{t-1} = x_{t-1} - x_t$ dans $x_{t+1} = x_t - \eta(\beta v_{t-1} + \lambda x_t)$ donne une récurrence linéaire d'ordre deux :
  $$x_{t+1} - (1 + \beta - \eta\lambda)\,x_t + \beta\,x_{t-1} = 0$$

<!--en:ca33077d-->
- **Polynôme caractéristique :** chercher $x_t = z^t$ conduit à $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$, dont les deux racines vérifient la relation de Viète **$z_1 z_2 = \beta$**.

<!--en:28a82da9-->
- **Régime complexe conjugué :** dès que le discriminant vérifie $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta \le 0$ (ce qui a lieu pour tout $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$), les racines $z_1, z_2 = z_1^*$ sont complexes conjuguées de même module :
  $$|z_1| = |z_2| = \sqrt{z_1 z_2} = \sqrt{\beta}$$

<!--en:e212d813-->
::: {.slide title="Modes suramortis, amortis de façon critique et sous-amortis"}

<!--en:688a5219-->
[Géométrie de l'amortissement critique]{.kicker}

<!--en:17ef1ef4-->
- **Trois régimes d'amortissement pour un mode de courbure $\lambda$ :**
  - **Suramorti ($\beta < \beta_{\text{c}}$) :** deux racines réelles distinctes ; la plus grande rampe lentement vers zéro sans osciller.
  - **Amortissement critique ($\beta = \beta_{\text{c}} = (1 - \sqrt{\eta\lambda})^2$) :** les racines fusionnent en $z_1 = z_2 = \sqrt{\beta_{\text{c}}}$, procurant la contraction la plus rapide possible pour ce mode.
  - **Sous-amorti ($\beta > \beta_{\text{c}}$) :** les racines complexes oscillent et décroissent selon une enveloppe de taux $\sqrt{\beta}$.

<!--en:b6822252-->
- **Le réglage optimal de Polyak $(\eta^\star, \beta^\star)$** égalise les seuils critiques de $\lambda_{\min}$ et $\lambda_{\max}$ : $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$.

<!--en:6cf99f82-->
::: {.slide title="Vérification quantitative dans la vallée à κ = 20"}

<!--en:adf60e20-->
[40 pas contre 139 pas]{.kicker}

<!--en:64d83061-->
- Dans la vallée étudiée ($\lambda_1 = 0.2, \lambda_2 = 4.0, \kappa = 20$) :
  - Le réglage optimal donne $\eta^\star \approx 0.668$ et $\beta^\star \approx 0.403$.
  - Le facteur de contraction par pas descend de $0.905$ (descente ordinaire) à $\sqrt{\beta^\star} \approx 0.635$.
  - Le nombre de pas requis pour atteindre une erreur relative de $10^{-6}$ est divisé par **$3.5\times$**, passant de **$139$ pas à $40$ pas**.

<!--en:72f9cc3a-->
::: {.slide title="Oscillations sous-amorties lorsque β dépasse l'amortissement critique"}

<!--en:6c368af7-->
[Risque de dépassement]{.kicker}

<!--en:287e88b7-->
- Que se passe-t-il lorsqu'on pose $\beta = 0.8$ pour $\eta = 0.3$, bien au-dessus des seuils d'amortissement critique des deux coordonnées ($\beta_{\text{c}}(\lambda_1) = 0.57, \beta_{\text{c}}(\lambda_2) = 0.01$) ?

<!--en:aec81681-->
- Les deux coordonnées se trouvent profondément dans le régime sous-amorti à racines complexes de module $\sqrt{0.8} \approx 0.894$ (à peine plus rapide que le $0.905$ de la descente ordinaire).

<!--en:09ac7d43-->
- Comme la vitesse garde en mémoire $\tau = \frac{1}{1-0.8} = 5$ pas d'élan descendant, l'itéré dépasse l'origine et oscille d'avant en arrière le long des deux axes.

<!--en:8ff6b868-->
::: {.slide title="Deux régimes sur données réelles : courbure face au bruit"}

<!--en:eb9c79b3-->
[Test empirique sur Fashion-MNIST]{.kicker}

<!--en:5c602bb3-->
La théorie prédit deux comportements opposés lorsqu'on compare $\beta = 0$ et $\beta = 0.9$ sur Fashion-MNIST :

<!--en:7e278928-->
- **1. Régime limité par la courbure (régression softmax en lot complet, $b = 60{,}000$) :** gradients exacts, covariance des pixels mal conditionnée. Ajouter $\beta = 0.9$ multiplie le pas effectif optimal par $32\times$ ($\eta_{\text{eff}}: 0.125 \to 4.0$) et divise le nombre de pas vers la perte $0.5$ par **$6.25\times$** ($625 \to 100$ pas).

<!--en:19986031-->
- **2. Régime limité par le bruit (`FashionCNN`, petit lot $b = 32$) :** le taux optimal $\eta$ baisse d'un facteur $\sim 10\times$ ($0.2 \to 0.02$) pour conserver $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$, aboutissant à des nombres de pas et des pertes comparables.

<!--en:ead647db-->
::: {.slide title="Gradient accéléré de Nesterov : correction par anticipation"}

<!--en:f3f0260d-->
[Amortissement anticipé]{.kicker}

<!--en:8081036d-->
- Pourquoi le momentum sous-amorti de la boule lourde a-t-il dépassé la cible ? Parce qu'il évaluait $\nabla f(\mathbf{x}_t)$ à la position courante plutôt qu'à l'endroit où l'élan $-\eta\beta\mathbf{v}_{t-1}$ s'apprêtait à l'emmener.

<!--en:8ada0986-->
- **Le momentum de Nesterov (1983)** évalue le gradient au **point d'anticipation** $\tilde{\mathbf{x}}_t = \mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1}$ :
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1})$$

<!--en:3036a06c-->
- L'évaluation anticipée de la courbure freine la vitesse *avant* le dépassement et, avec le calendrier $\beta_t = (t-1)/(t+2)$, atteint le taux optimal en $O(1/t^2)$ sur les fonctions convexes régulières générales.

<!--en:3af6bc90-->
::: {.slide title="L'anticipation de Nesterov supprime les oscillations sous-amorties"}

<!--en:3f8bb317-->
[Boule lourde face à Nesterov]{.kicker}

<!--en:d454abae-->
- Exécuter le momentum de Nesterov exactement aux mêmes hyperparamètres sous-amortis ($\eta = 0.3, \beta = 0.8$) dans la vallée met immédiatement en évidence l'amortissement anticipé :
  - L'oscillation transversale selon $x_2$ décroît sous $|x_2| < 10^{-4}$ en $20$ pas (contre $-0.25$ pour la boule lourde).
  - Le dépassement longitudinal selon $x_1$ est réduit de près de moitié.

<!--en:48251e3d-->
- En pratique, $\beta = 0.9$ (avec boule lourde ou anticipation de Nesterov) constitue un choix standard par défaut, réglé via $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$.

<!--en:60ba1718-->
::: {.slide title="Vérification des acquis : pas effectif, échelles de temps et √κ"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:5cce3512-->
Déterminez la réponse quantitative associée à chaque scénario de momentum :

<!--en:44281f24-->
1. **Ajustement de $\eta$ lors d'un changement de $\beta$ :** un entraînement par SGD sur mini-lots fonctionne bien à $\eta = 0.02$ avec $\beta = 0.9$. Si l'on porte le momentum à $\beta = 0.98$, quel taux d'apprentissage $\eta$ préserve la taille de pas effective $\eta_{\text{eff}}$ ainsi que la boule de bruit stationnaire, et comment évolue la fenêtre de mémoire $\tau$ ?

<!--en:0e4a1be0-->
2. **Accélération en $\sqrt{\kappa}$ :** pour une forme quadratique de nombre de conditionnement $\kappa = 10{,}000$, que vaut le momentum optimal $\beta^\star$, et de quel facteur le momentum optimal réduit-il le nombre de pas requis pour diviser l'erreur par $10^{-2}$ par rapport à la descente de gradient ordinaire optimale ?

<!--en:9b831269-->
3. **Transition liée à la taille du lot :** pourquoi l'ajout de $\beta = 0.9$ a-t-il divisé le nombre de pas par $6\times$ sur la régression softmax en lot complet ($b = 60{,}000$) mais pas sur `FashionCNN` pour $b = 32$ ?

<!--en:a5a47016-->
::: {.slide title="Vérification des acquis : pas effectif, échelles de temps et √κ (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:50b29342-->
1. Pour $\beta = 0.9$, $\eta_{\text{eff}} = \frac{0.02}{1 - 0.9} = 0.2$ et $\tau = 10$ pas. Pour $\beta = 0.98$ ($1 - \beta = 0.02$), maintenir $\eta_{\text{eff}} = 0.2$ impose **$\eta = 0.2 \times 0.02 = 0.004$** ($5\times$ plus petit), tandis que la fenêtre de mémoire s'élargit d'un facteur **$5\times$, passant de $10 \to 50$ pas**.

<!--en:b4b6c3b9-->
2. Comme $\sqrt{\kappa} = 100$, **$\beta^\star = (99/101)^2 \approx 0.9608$**, ce qui divise le nombre de pas requis par **$\frac{\kappa}{\sqrt{\kappa}} = \sqrt{\kappa} = 100\times$** ($\approx 230$ pas contre $23{,}000$ pas).

<!--en:0dedd414-->
3. Pour $b = 32$, l'entraînement est **limité par le bruit** ($b \ll b_{\text{crit}}$), de sorte que $\eta_{\text{eff}}$ est plafonné par la boule de bruit ; en lot complet ($b = 60{,}000$), le bruit du gradient est nul et l'entraînement est **limité par la courbure**, libérant un $\eta_{\text{eff}}$ $32\times$ supérieur grâce au momentum.

<!--en:5126529b-->
::: {.slide title="Résumé : momentum de la boule lourde et de Nesterov"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:0382e49d-->
| Concept / règle | Expression mathématique | Propriété clé | Règle pratique |

<!--en:90440225-->
| **Vitesse de la boule lourde** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t,\; \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\mathbf{v}_t$ | Se déroule en $\sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$ | $\beta = 0.9$ par défaut ; ajoute 1 accumulateur par paramètre |

<!--en:71cf2ec9-->
| **Pas effectif et fenêtre** | $\eta_{\text{eff}} = \frac{\eta}{1-\beta},\quad \tau = \frac{1}{1-\beta}$ | Amortit les pas alternés à $\frac{\eta}{1+\beta}$ ; plafond $\eta\lambda < 2(1+\beta)$ | Adapter $\eta \propto (1-\beta)$ si $\beta$ varie en régime bruité |

<!--en:ce449060-->
| **Amortissement critique et $\sqrt{\kappa}$** | $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2,\; \rho^\star = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ | Les racines complexes pour $\beta \ge \beta_{\text{c}}$ ont pour module $|z| = \sqrt{\beta}$ | Réduit la complexité de $O(\kappa)$ à $O(\sqrt{\kappa})$ en régime de courbure |

<!--en:fc134325-->
| **Anticipation de Nesterov** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1})$ | Évalue la courbure à la position prédite $\tilde{\mathbf{x}}_t$ | Supprime les oscillations sous-amorties ; base de Muon (§{sec_muon}) |
