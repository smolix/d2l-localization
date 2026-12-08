<!--en:8fd1c5f0-->
# Descente de gradient stochastique et par mini-lots

<!--en:f655d9b5-->
Dans la :numref:`sec_gd`, chaque mise à jour des paramètres utilisait le gradient exact de la fonction objectif, ce qui oblige à évaluer la perte sur l'intégralité du jeu d'entraînement à chaque pas. En apprentissage profond, la descente de gradient sur lot complet est rédhibitoire sur le plan calculatoire : entraîner ResNet-50 sur les $1.28$ million d'images d'ImageNet pendant $90$ époques avec des mini-lots de $256$ images demande $450{,}000$ mises à jour :cite:`Goyal.Dollar.Girshick.ea.2017`, alors que $450{,}000$ pas sur lot complet exigeraient $450{,}000$ passages complets sur le jeu de données, soit $5{,}000$ fois plus de calculs.

<!--en:446ef162-->
À la place, la **descente de gradient stochastique** (SGD) estime le gradient à partir d'un seul exemple tiré au hasard ou d'un petit **mini-lot** de $b$ exemples (:numref:`subsec_linear-regression-minibatch-sgd`). Cet estimateur est sans biais et sa variance décroît en $1/b$, mais le bruit d'échantillonnage modifie en profondeur le comportement final de l'optimisation : à taux d'apprentissage constant $\eta$, les itérés ne convergent pas vers un minimum ponctuel mais fluctuent à l'intérieur d'une **boule de bruit** stationnaire.

<!--en:a96a3133-->
Dans cette section, nous combinons bruit du gradient et courbure anisotrope. À l'aide de la vallée bidimensionnelle de la :numref:`sec_optimization-intro`, nous établissons la variance stationnaire de la SGD à pas constant le long de chaque direction de courbure, testons la prédiction de perte excédentaire qui en découle sur un jeu de données réel de régression, examinons comment le tirage sans remise et le parallélisme matériel guident le choix de la taille des mini-lots, puis motivons la décroissance du taux d'apprentissage (:numref:`sec_scheduler`) et le momentum (:numref:`sec_momentum`).

<!--en:726e1d90-->
## Descente de gradient stochastique

<!--en:09ceefe5-->
### Gradients échantillonnés et vallée quadratique

<!--en:70986b6a-->
Pour un risque empirique $f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x})$ sur $n$ exemples d'entraînement, le gradient exact est la moyenne des gradients par exemple :

<!--en:8670e650-->
La SGD sur un seul exemple tire uniformément au hasard un indice $i \in \{1, \ldots, n\}$ à chaque pas et effectue la mise à jour

<!--en:6acd284e-->
Comme $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$, le gradient stochastique se décompose sous la forme $\nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x}) + \boldsymbol{\xi}$, où le bruit du gradient $\boldsymbol{\xi}$ est d'espérance nulle.

<!--en:baf9cd19-->
Pour observer comment $\boldsymbol{\xi}$ interagit avec la courbure, définissons d'abord `sgd_2d` afin d'ajouter un bruit gaussien indépendant centré et de variance unitaire aux deux coordonnées du gradient :

<!--en:48ddbe2b-->
Exécutons ensuite $300$ pas de `sgd_2d` sur la vallée $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ (:numref:`sec_optimization-intro`) à $\eta = 0.1$ en partant de $(-5, -2)$ :

<!--en:445a78a4-->
Durant les $\sim 100$ premiers pas, le gradient déterministe domine et l'itéré s'approche de l'origine. Une fois près de l'origine, $\|\nabla f(\mathbf{x})\|$ devient petit tandis que l'amplitude du bruit demeure constante, piégeant l'itéré dans un nuage allongé le long de l'axe plat $x_1$.

<!--en:1f96e2a1-->
### La boule de bruit

<!--en:53bc1bf4-->
Nous pouvons calculer analytiquement les dimensions de ce nuage. Le long d'un vecteur propre de courbure $\lambda > 0$, soumis à un bruit de gradient indépendant centré $\xi_t$ de variance $\sigma^2$, un pas de SGD évolue selon

<!--en:270b04d1-->
Élever les deux membres au carré et prendre l'espérance (en utilisant $\mathbb{E}[x_t \xi_t] = 0$) donne la récurrence du second moment

<!--en:1bbcbfde-->
Pour tout pas stable $0 < \eta < 2/\lambda$, l'espérance $\mathbb{E}[x_t]$ tend vers zéro et le second moment converge vers la variance stationnaire où la contraction déterministe équilibre l'injection de bruit, $\mathbb{E}[x_\infty^2] = (1 - \eta\lambda)^2 \mathbb{E}[x_\infty^2] + \eta^2 \sigma^2$ :

<!--en:c8f86ee2-->
L':eqref:`eq_sgd-noise-ball` caractérise la **boule de bruit** (la :numref:`subsec_mdl-stochastic-gradients` établit la trajectoire complète à horizon fini) :

<!--en:d5b94bb6-->
1. **Plafond de stabilité préservé :** lorsque $\eta \to 2/\lambda$, le dénominateur $(2 - \eta\lambda) \to 0$ et la variance diverge.

<!--en:130b7049-->
2. **Échelle inversement proportionnelle à la courbure :** la variance stationnaire est inversement proportionnelle à la courbure $\lambda$. Sur la vallée à $\eta = 0.1$ avec $\sigma^2 = 1$, la variance stationnaire vaut $0.1 / (0.2 \times 1.98) \approx 0.2525$ le long de la coordonnée plate $x_1$ ($\text{std} \approx 0.50$) et $0.1 / (4 \times 1.6) \approx 0.0156$ le long de la coordonnée raide $x_2$ ($\text{std} \approx 0.125$). Les directions plates sont doublement pénalisées : elles convergent lentement pendant la phase transitoire et fluctuent fortement en régime stationnaire.

<!--en:fc91a634-->
3. **Échelle linéaire avec le pas :** pour $\eta\lambda \ll 1$, diviser par deux le taux d'apprentissage $\eta$ divise par deux la variance stationnaire dans chaque direction, comme le confirme la simulation de $10{,}000$ trajectoires indépendantes :

<!--en:0affc5da-->
### Taux d'apprentissage décroissants

<!--en:0ee29bdd-->
La SGD à pas constant se heurte à un compromis fondamental : réduire le taux d'apprentissage $\eta$ rétrécit la boule de bruit $\propto \eta$, mais ralentit la convergence initiale en réduisant le taux de contraction par pas $\eta\lambda$. Éliminer le plancher de bruit exige de faire décroître le taux d'apprentissage $\eta_t$ au fil du temps. :citet:`Robbins.Monro.1951` ont établi que, pour des objectifs lisses et fortement convexes à variance de gradient bornée, la SGD converge vers le minimiseur exact si les pas vérifient

<!--en:8f847d8f-->
La première condition garantit que le budget cumulé de déplacement est infini afin que l'itéré puisse rejoindre l'optimum depuis n'importe quelle initialisation, tandis que la seconde assure que la variance cumulée du bruit injecté $\propto \sum_t \eta_t^2$ demeure finie. Des calendriers polynomiaux tels que $\eta_t = c / (t + t_0)$ avec $c > 1/(2\lambda_{\min})$ satisfont les deux conditions et réduisent l'erreur quadratique moyenne en $\mathbb{E}[\|\mathbf{x}_t - \mathbf{x}^\star\|^2] = O(1/t)$ (:numref:`subsec_mdl-step-size-decay` ; exercice :exref:`ex_sgd-one-over-t`). Sur un budget d'entraînement fixé de $T$ pas, l'apprentissage profond en pratique remplace les calendriers asymptotiques en $1/t$ par des calendriers cosinus, linéaires ou échauffement-plateau-décroissance (:numref:`sec_scheduler`).

<!--en:a300530f-->
## Mini-lots

<!--en:1232eb14-->
### Variance du gradient et taille du lot

<!--en:d3b8bee2-->
Au lieu d'un seul exemple, la SGD par mini-lots moyenne le gradient sur un sous-ensemble aléatoire $\mathcal{B}_t$ de $b$ exemples :

<!--en:179c1b29-->
Notons $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ la matrice de covariance des gradients par exemple, dont la trace $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ représente la variance totale du gradient par exemple. Pour $b$ exemples tirés indépendamment avec remise, le passage à la moyenne divise la covariance par $b$ :

<!--en:cddb18dc-->
En remplaçant $\sigma^2 \leftarrow \sigma^2 / b$ dans l':eqref:`eq_sgd-noise-ball`, nous obtenons la variance stationnaire par mini-lot le long d'une courbure $\lambda$ :

<!--en:7feea5a7-->
Dans le régime des petits pas $\eta\lambda \ll 1$, le taux d'apprentissage et la taille du lot gouvernent la boule de bruit stationnaire uniquement par l'intermédiaire de leur rapport **$\eta / b$** : doubler la taille du lot $b$ produit le même effet sur le plancher de bruit que diviser par deux le taux d'apprentissage $\eta$.

<!--en:480d07a3-->
### La perte excédentaire sur des données réelles

<!--en:b3dd1a58-->
De combien les fluctuations à l'intérieur de la boule de bruit élèvent-elles la perte d'entraînement au-dessus de son minimum $f(\mathbf{x}^\star)$ ? Le long du $k$-ième vecteur propre de la hessienne $\mathbf{H}$ (de valeur propre $\lambda_k$ et de variance de gradient par exemple $\sigma_k^2$), un écart stationnaire de variance $v_k \approx \frac{\eta \sigma_k^2}{2 \lambda_k b}$ apporte une contribution $\frac{1}{2}\lambda_k v_k$ à l'espérance de la perte quadratique :

<!--en:6c3053f2-->
Remarquons que la courbure $\lambda_k$ se simplifie : les directions plates fluctuent sur un rayon plus large ($\propto 1/\lambda_k$), mais un déplacement unitaire le long d'une direction plate élève moins la perte ($\propto \lambda_k$). En sommant sur les $d$ vecteurs propres orthogonaux ($\sum_{k=1}^d \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$), on obtient la **perte excédentaire** stationnaire :

<!--en:9671d8be-->
Nous testons l':eqref:`eq_sgd-excess-loss` sur le jeu de données de régression du bruit propre de profils aérodynamiques de la NASA ($n = 1{,}500$ mesures en soufflerie comprenant $5$ caractéristiques centrées réduites et $1$ cible centrée réduite de pression acoustique) :

<!--en:ff97bc25-->
Pour la régression linéaire à perte quadratique (en représentant le biais comme un $6$e poids associé à une caractéristique constante), nous calculons la hessienne exacte $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$, le minimiseur analytique $\mathbf{w}^\star$, la plus grande courbure $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$ et la variance du gradient par exemple $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$ :

<!--en:db43ec2e-->
Afin de confronter la perte excédentaire empirique à cette prédiction, `sgd_runs` simule `num_runs=400` trajectoires vectorisées de SGD par mini-lots tirés avec remise, et `excess_loss` évalue $\frac{1}{2}(\mathbf{w} - \mathbf{w}^\star)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\star)$ :

<!--en:e0c003da-->
En partant de $\mathbf{w}^\star$ avec une taille du lot $b = 10$, nous moyennons `excess_loss` sur la troisième époque ($150$ pas) pour $\eta \in \{0.05, 0.025\}$ et comparons le résultat à $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ :

<!--en:836db8ca-->
Pour $b = 10$, les pertes excédentaires mesurées (environ $0.004$ à $\eta = 0.05$ et $0.002$ à $\eta = 0.025$) correspondent étroitement à la prédiction $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$. Observons ce qui se produit dans le **régime d'interpolation**, lorsqu'un modèle dispose d'une capacité suffisante pour ajuster exactement chaque exemple d'entraînement de sorte que $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ pour tout $i$ : à cette limite, $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$, la boule de bruit s'évanouit à mesure que l'itéré s'approche de $\mathbf{x}^\star$ et la SGD à pas constant converge géométriquement vers le minimiseur exact. Les classifieurs surparamétrés entraînés sur de nombreuses époques s'approchent de ce régime d'interpolation, tandis que les grands modèles de langage entraînés en un seul passage sur d'immenses corpus demeurent dans le régime limité par le bruit où $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$.

<!--en:197bb3a8-->
### Échantillonnage sans remise

<!--en:48966da6-->
En pratique, les chargeurs de données ne tirent pas les mini-lots indépendamment avec remise ; ils permutent aléatoirement le jeu de données au début de chaque époque et le découpent en mini-lots disjoints de taille $b$. Tirer sans remise $b$ exemples distincts au sein d'une population finie de taille $n$ introduit une corrélation négative entre les erreurs de gradient par exemple (puisque $\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$), ce qui multiplie la variance du gradient par mini-lot de l':eqref:`eq_sgd-variance` par le facteur de correction pour population finie (exercice :exref:`ex_sgd-finite-population`) :

<!--en:d40c0ffd-->
Lorsque $b \ll n$ ($10$ sur $1{,}500$), ce facteur est très proche de l'unité ($0.994$) ; lorsque $b = n$, la variance s'annule comme attendu pour la descente de gradient sur lot complet. Sur l'ensemble d'une époque, le brassage aléatoire force également les erreurs de gradient des mini-lots sur les $n/b$ pas de l'époque à s'annuler au premier ordre, produisant une erreur stationnaire plus faible que l'échantillonnage avec remise aux petits taux d'apprentissage :cite:`Mishchenko.Khaled.Richtarik.2020`.

<!--en:beedd71c-->
### Taille du lot et débit matériel

<!--en:9ac2de5a-->
Lorsque $\eta\lambda \ll 1$ et que $\eta / b$ est maintenu constant, un unique pas sur un mini-lot de taille $b$ au taux d'apprentissage $\eta$ contracte l'erreur en espérance d'un facteur $(1 - \eta\lambda)$ et aboutit dans la même boule de bruit que $b$ pas sur exemples isolés au taux $\eta / b$, puisque $(1 - \eta\lambda / b)^b \approx 1 - \eta\lambda$. Compté uniquement en nombre d'évaluations de gradients par exemple, augmenter $b$ dans ce régime linéaire n'accélère ni ne ralentit l'apprentissage.

<!--en:d3283d1c-->
Ce qui rend les mini-lots indispensables, c'est l'**amortissement matériel**. Chaque mise à jour des paramètres paie un surcoût fixe d'ordonnancement Python et de lancement de noyaux indépendant de $b$, et les processeurs vectoriels (les CPU et les GPU) évaluent $b$ exemples en parallèle tout en ne lisant les poids du modèle en mémoire qu'une seule fois (:numref:`chap_performance`). Pour mesurer à la fois le temps réel par époque et la perte en fonction du nombre d'exemples traités sur le jeu de données aérodynamiques, `train_sgd` exécute la SGD par mini-lots sur la régression linéaire à partir du vecteur nul $\mathbf{w} = \mathbf{0}$ et renvoie la perte sur le jeu complet après chaque mise à jour ainsi que la durée en secondes par époque :

<!--en:6ab9e743-->
Exécutons maintenant `train_sgd` pour $b \in \{1, 10, 100\}$ à rapport fixe $\eta / b = 0.005$, aux côtés de la descente de gradient sur lot complet ($b = 1{,}500$ à $\eta = 0.9 < 2/L \approx 0.95$) :

<!--en:70bea9ba-->
Tracer la perte d'entraînement en fonction du nombre total d'exemples traités ($b \times \text{updates}$) superpose l'efficacité d'échantillonnage des quatre tailles du lot :

<!--en:3d53bde8-->
Une mise à jour sur $b = 100$ exemples prend à peu près le même temps réel qu'une mise à jour sur $b = 1$, rendant l'époque à $b = 100$ près de $50\text{--}100\times$ plus rapide tout en suivant exactement la même courbe de perte par exemple traité. Observons également où la mise à l'échelle linéaire $\eta \propto b$ se rompt : maintenir $\eta / b = 0.005$ porte le taux d'apprentissage pour $b = 100$ à $\eta = 0.5$, où $\eta L = 0.5 \times 2.10 = 1.05$ n'est plus petit devant $2$ (ce qui gonfle le facteur $(2 - \eta\lambda)^{-1}$ dans l':eqref:`eq_sgd-noise-ball`), et toute taille du lot au-delà de $b \approx 190$ viole le plafond de stabilité $\eta < 2/L \approx 0.95$. Nous analyserons méthodiquement cette transition de taille du lot critique à la :numref:`sec_batch_size`.

<!--en:30ac03ff-->
## Résumé

<!--en:73a77c60-->
La SGD par mini-lots estime le gradient à partir de $b$ exemples, réduisant la variance d'échantillonnage à $\operatorname{tr}(\boldsymbol{\Sigma})/b$ (multipliée par $(n-b)/(n-1)$ lors d'un tirage sans remise) tout en amortissant sur le mini-lot les coûts fixes d'ordonnancement et de bande passante mémoire à chaque pas. Sous un taux d'apprentissage constant $\eta$, les itérés convergent vers une **boule de bruit** stationnaire dont la variance par coordonnée le long d'une courbure $\lambda$ vaut $\frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$, maximale le long des directions les plus plates. Sommer les contributions quadratiques à la perte sur tous les modes simplifie $\lambda$, laissant une **perte excédentaire** stationnaire en espérance $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ qui ne s'annule que lorsque le modèle interpole exactement chaque exemple d'entraînement à l'optimum. Tant que $\eta L \ll 1$, la progression transitoire par exemple comme le plancher de bruit stationnaire ne dépendent de $\eta$ et de $b$ qu'à travers leur rapport $\eta/b$, jusqu'à ce que l'augmentation de $b$ selon $\eta \propto b$ approche le plafond de courbure déterministe $\eta < 2/L$.

<!--en:2294243a-->
## Exercices

<!--en:62bf73a2-->
1. **Le bruit vu comme un jeu de données aléatoire.** Montrez que `sgd_2d` sur $f(\mathbf{x}) = 0.1 x_1^2 + 2x_2^2$ avec un bruit de gradient gaussien de variance unitaire équivaut à la SGD sur un seul exemple appliquée à $f(\mathbf{x}, \mathbf{w}) = 0.1 (x_1 - w_1)^2 + 2 (x_2 - w_2)^2$ avec $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$, et déterminez la matrice de covariance $\mathbf{C}$.
   :exlabel:`ex_sgd-noise-dataset`

<!--en:7a1d1555-->
1. [code] **La constante d'un calendrier en $1/t$.** ● Pour une forme quadratique 1D de courbure $\lambda$ soumise à un bruit de gradient de variance $\sigma^2$ et à un taux d'apprentissage $\eta_t = c / (t + t_0)$ :
   :exlabel:`ex_sgd-one-over-t`
    1. Écrivez la récurrence exacte vérifiée par $e_t = \mathbb{E}[x_t^2]$ et substituez l'ansatz asymptotique $e_t \approx A/t$ pour montrer que $A = c^2 \sigma^2 / (2 c \lambda - 1)$ dès que $c > 1/(2\lambda)$. Quelle valeur de $c$ minimise $A$ ?
    1. Itérez la récurrence déterministe de $e_t$ pour $\lambda = 0.2, \sigma = 1$ à partir de $e_0 = 25$ avec $t_0 = 20$ et $c \in \{1, 2.5, 5, 10\}$ jusqu'à $t = 10^6$, en traçant $t\,e_t$ en fonction de $t$ en axes log-log, puis expliquez pourquoi aucun choix unique de $c$ n'est simultanément optimal pour $\lambda_1 = 0.2$ et $\lambda_2 = 4$.

<!--en:f290484c-->
1. [code] **Facteur de population finie et brassage par époque.**
    1. Posons $\mathbf{e}_i = \nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})$. En utilisant $\sum_{i=1}^n \mathbf{e}_i = \mathbf{0}$, montrez que $\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\operatorname{tr}\boldsymbol{\Sigma}/(n - 1)$ et établissez l':eqref:`eq_sgd-finite-population`. Vérifiez empiriquement cette formule sur les gradients par exemple `G` du jeu de données aérodynamiques pour $b \in \{10, 100, 500, 1000\}$ tirés avec et sans remise.
       :exlabel:`ex_sgd-finite-population`
    1. Tirez $n = 100$ vecteurs $\mathbf{w}_i$ selon la loi de l'exercice :exref:`ex_sgd-noise-dataset` et comparez sur 20 époques les trajectoires de SGD échantillonnées avec remise à celles obtenues par brassage à chaque époque pour $\eta \in \{0.1, 0.01\}$.
       :exlabel:`ex_sgd-reshuffling`

<!--en:2ed4333a-->
1. [code] **Variance du gradient au cours de l'entraînement.** ●
   :exlabel:`ex_sgd-variance-training`
    1. Sur le modèle linéaire aérodynamique, comparez $\operatorname{tr}\boldsymbol{\Sigma}$ en $\mathbf{w} = \mathbf{0}$ et en $\mathbf{w} = \mathbf{w}^\star$.
    1. Entraînez un MLP ReLU à deux couches ($64$ unités cachées) sur les données aérodynamiques pendant $10$ époques ($b = 10, \eta = 0.05$) et comparez $\operatorname{tr}\boldsymbol{\Sigma}$ (décomposée entre `W1`, `b1`, `W2`, `b2`) à l'initialisation et après l'entraînement.

<!--en:9477e62a-->
1. [code] **Mise à l'échelle conjointe de la taille du lot et du taux d'apprentissage.** ● Fixez $\eta = 0.05$ en $b = 10$ sur le modèle de régression linéaire aérodynamique et testez $b \in \{1, 10, 100, 1500\}$ à la fois sous la règle linéaire ($\eta \propto b$) et sous la règle en racine carrée ($\eta \propto \sqrt{b}$). Expliquez quelles configurations divergent à l'aide de $L = 2.10$, et calculez la perte excédentaire stationnaire exacte sur les $6$ vecteurs propres de `H` à partir de l':eqref:`eq_sgd-noise-ball` afin d'expliquer pourquoi le couple $b = 100, \eta = 0.5$ présente un plancher légèrement supérieur à celui de $b = 10, \eta = 0.05$.
   :exlabel:`ex_sgd-batch-lr`

<!--en:4f71e3ad-->
[Discussions](https://d2l.discourse.group/t/497)

<!--en:57b439c6-->
[Discussions](https://d2l.discourse.group/t/1067)

<!--en:b0d9b1a2-->
Descente de gradient stochastique et par mini-lots<br>**gradients échantillonnés · boule de bruit stationnaire · décroissance de Robbins-Monro · variance par mini-lot · perte excédentaire · débit matériel**

<!--en:f7d80d4e-->
::: {.slide title="Pourquoi la descente de gradient sur lot complet est prohibitive"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:ecfa25ed-->
- **Explosion du coût sur lot complet :** évaluer $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$ sur ImageNet ($n = 1.28\text{M}$) pendant $450{,}000$ mises à jour exigerait $450{,}000$ passages complets sur le jeu de données ($5{,}000\times$ plus de calculs que $90$ époques à $b = 256$).

<!--en:62baf0b6-->
- **Efficacité des mini-lots ($b = 256$) :** estime la direction de descente pour $1/5{,}000$ du coût par pas.

<!--en:bb8d9199-->
- **Le compromis fondamental :** échantillonner $b \ll n$ exemples injecte un **bruit du gradient** qui piège les itérés à taux constant dans une boule de bruit stationnaire.

<!--en:4d9a9224-->
::: {.slide title="Gradients échantillonnés sans biais et décomposition du bruit"}

<!--en:46ec1b9c-->
[Gradients stochastiques]{.kicker}

<!--en:b20edfdf-->
- **Estimateur sans biais :** tirer $i \sim \text{Uniform}\{1, \ldots, n\}$ donne $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$.

<!--en:4961d2a9-->
- **Décomposition signal plus bruit :**
  $$\nabla f_i(\mathbf{x}_t) = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t, \qquad \mathbb{E}[\boldsymbol{\xi}_t \mid \mathbf{x}_t] = \mathbf{0}$$

<!--en:36725e0a-->
- **Bruit non nul en $\mathbf{x}^\star$ :** même lorsque $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, les gradients individuels $\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$ dès que les exemples divergent, chassant continuellement de $\mathbf{x}^\star$ les itérés à taux constant.

<!--en:9e8359a3-->
::: {.slide title="La SGD sur la vallée : descente transitoire vers un nuage de bruit"}

<!--en:b6f5ea38-->
[Simulation sur la vallée]{.kicker}

<!--en:d2043201-->
- Ajouter un bruit gaussien indépendant de variance unitaire $\xi_1, \xi_2 \sim \mathcal{N}(0, 1)$ sur la vallée $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4.0$) à $\eta = 0.1$ pendant $300$ pas met en évidence deux phases :
  1. **Phase transitoire (pas 1–100) :** le gradient déterministe $\|\nabla f(\mathbf{x})\|$ domine $\boldsymbol{\xi}$ et conduit l'itéré de $(-5, -2)$ vers $(0, 0)$.
  2. **Phase stationnaire (pas 100+) :** près de l'origine, $\|\nabla f(\mathbf{x})\|$ descend au niveau du bruit, piégeant l'itéré dans un nuage allongé le long de l'axe plat $x_1$.

<!--en:267e1984-->
::: {.slide title="Établir la variance stationnaire de la boule de bruit"}

<!--en:d187213b-->
[Récurrence du second moment]{.kicker}

<!--en:8dfc6501-->
- **Évolution bruitée 1D ($x_{t+1} = (1 - \eta\lambda)x_t - \eta\xi_t$) :** élever au carré et prendre l'espérance ($\mathbb{E}[x_t\xi_t] = 0$) sépare la contraction déterministe de l'injection de bruit :
  $$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\,\mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2$$

<!--en:d0335cd1-->
- **Équilibre stationnaire ($0 < \eta < 2/\lambda$) :** poser $\mathbb{E}[x_{t+1}^2] = \mathbb{E}[x_t^2] = \mathbb{E}[x_\infty^2]$ donne la **boule de bruit** :
  $$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\,\sigma^2}{\lambda\,(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:0f26254b-->
::: {.slide title="Trois lois gouvernant la boule de bruit stationnaire"}

<!--en:f3086122-->
[Interprétation géométrique]{.kicker}

<!--en:ebec19d4-->
- **1. Plafond de stabilité préservé :** $(2 - \eta\lambda) \to 0$ quand $\eta \to 2/\lambda$ ; la variance explose à la limite déterministe ($\eta < 0.5$ sur la vallée).

<!--en:df1a209b-->
- **2. Échelle inversement proportionnelle à la courbure ($\propto 1/\lambda$) :** les directions plates subissent à la fois une décroissance transitoire plus lente ($\eta\lambda$) et des fluctuations stationnaires plus amples (variance $16\times$ plus élevée selon $\lambda_1 = 0.2$ que selon $\lambda_2 = 4.0$).

<!--en:48aa7909-->
- **3. Échelle linéaire en $\eta/b$ :** pour $\eta\lambda \ll 1$, la variance stationnaire varie en $\frac{\eta\sigma^2}{2\lambda b}$ ; diviser $\eta$ par deux ou doubler $b$ réduit de moitié la boule de bruit.

<!--en:bfa50525-->
::: {.slide title="Simuler 10 000 trajectoires confirme la formule de la boule de bruit"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:2c6eef42-->
- Simulation de $10{,}000$ trajectoires indépendantes de SGD sur la vallée ($\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$) pendant $2{,}000$ pas à $\eta = 0.1$ et $\eta = 0.05$ :
  - À $\eta = 0.1$ : les variances mesurées coïncident avec $\frac{\eta}{\lambda(2-\eta\lambda)} = (0.2525, 0.0156)$ à $1\%$ près.
  - À $\eta = 0.05$ : la variance plate diminue de moitié vers $0.1256$, tandis que la variance raide baisse d'un peu plus de moitié ($0.0156 \to 0.0069$) car $2 - \eta\lambda_2$ passe de $1.6 \to 1.8$.

<!--en:b85b14de-->
::: {.slide title="Éliminer le plancher de bruit : conditions de Robbins-Monro"}

<!--en:1ce1ae4f-->
[Pas décroissants]{.kicker}

<!--en:ca14110b-->
- **Conditions de Robbins-Monro (1951)** pour la convergence exacte $\mathbf{x}_t \to \mathbf{x}^\star$ en présence de bruit :
  $$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \text{and} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty$$

<!--en:95f182c6-->
- **Budget de déplacement infini ($\sum \eta_t = \infty$) :** atteint $\mathbf{x}^\star$ depuis toute initialisation (violé par une décroissance géométrique $\eta_0\gamma^t$, qui se fige trop tôt).

<!--en:fc1a40a4-->
- **Bruit cumulé fini ($\sum \eta_t^2 < \infty$) :** ramène la variance résiduelle à zéro (réalisé par $\eta_t = \frac{c}{t+t_0}$ avec décroissance de l'EQM en $O(1/t)$).

<!--en:f20670c4-->
::: {.slide title="Moyennage par mini-lot et loi de réduction de variance en 1/b"}

<!--en:9c96161c-->
[SGD par mini-lots]{.kicker}

<!--en:198e994a-->
La SGD par mini-lots moyenne le gradient sur $b$ exemples $\mathcal{B}_t$ tirés au pas $t$ :

<!--en:147ba75f-->
- **Covariance des gradients par exemple :** soit $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ de variance totale $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$.

<!--en:9688de18-->
- **La variance varie en $1/b$ :** pour $b$ tirages indépendants avec remise, la covariance est divisée par $b$ :
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}_t)}{b}$$

<!--en:d8e155e8-->
- **Invariance en $\eta / b$ de la boule de bruit :** remplacer $\sigma^2 \leftarrow \sigma^2 / b$ dans la boule de bruit donne $\mathbb{E}[x_\infty^2] \approx \frac{\eta}{b}\cdot\frac{\sigma^2}{2\lambda}$ pour $\eta\lambda \ll 1$ : **doubler $b$ et diviser $\eta$ par deux produisent exactement la même boule de bruit stationnaire**.

<!--en:87dbd50d-->
::: {.slide title="Perte excédentaire stationnaire : pourquoi la courbure se simplifie"}

<!--en:423e5cf1-->
[Où l'entraînement plafonne]{.kicker}

<!--en:7f25f273-->
- **Variance des coordonnées face à la courbure de la perte :** le long du vecteur propre $k$ (courbure $\lambda_k$, variance de bruit $\sigma_k^2$), la variance stationnaire des paramètres vaut $v_k \approx \frac{\eta\sigma_k^2}{2\lambda_k b}$.

<!--en:50224b03-->
- **Simplification exacte de $\lambda_k$ :** multiplier par $\frac{1}{2}\lambda_k$ dans la perte quadratique élimine $\lambda_k$ sur chaque mode : $\frac{1}{2}\lambda_k v_k = \frac{\eta\sigma_k^2}{4b}$.

<!--en:015bf6a1-->
- **Perte excédentaire totale indépendante de la courbure :** sommer sur les $d$ modes ($\sum_k \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$) donne :
  $$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$$

<!--en:ffc1f205-->
::: {.slide title="Tester la perte excédentaire sur le jeu de données NASA Airfoil"}

<!--en:c4757c7b-->
[Mesures exactes sur données réelles]{.kicker}

<!--en:c6d27dc6-->
- Sur le jeu de données centré réduit de bruit aérodynamique de la NASA ($n = 1{,}500$ mesures en soufflerie, $5$ caractéristiques $+ 1$ biais $= 6$ poids), la régression linéaire à perte quadratique admet une hessienne et un minimiseur $\mathbf{w}^\star$ analytiques exacts :
  $$\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$$

<!--en:df5be1be-->
- La plus grande valeur propre vaut $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$, et l'évaluation des $1{,}500$ gradients par exemple $\mathbf{g}_i = (\mathbf{x}_i^\top\mathbf{w}^\star - y_i)\mathbf{x}_i$ en $\mathbf{w}^\star$ donne $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$.

<!--en:4d263c37-->
::: {.slide title="La perte excédentaire mesurée coïncide avec η tr Σ / (4b)"}

<!--en:1915288f-->
[Théorie face à l'expérience]{.kicker}

<!--en:42cb59b7-->
- Pour une taille du lot $b = 10$ avec $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) = 3.24$, la formule prédit :
  - À $\eta = 0.05$ : $\frac{0.05 \times 3.24}{4 \times 10} \approx 0.0041$ au-dessus de $f(\mathbf{w}^\star) \approx 0.242$.
  - À $\eta = 0.025$ : $\frac{0.025 \times 3.24}{4 \times 10} \approx 0.0020$.

<!--en:6ae7b80d-->
- La moyenne sur $400$ exécutions indépendantes de SGD par mini-lots au cours de la troisième époque confirme l'accord à $2 \times 10^{-4}$ près.

<!--en:c57986b6-->
::: {.slide title="Régime d'interpolation face au régime limité par le bruit"}

<!--en:e1123082-->
[Quand la boule de bruit s'annule-t-elle ?]{.kicker}

<!--en:85d7b249-->
La formule de perte excédentaire $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ distingue deux régimes d'entraînement fondamentalement différents selon que les exemples s'accordent ou non en $\mathbf{x}^\star$ :

<!--en:bf8da6ba-->
| Régime d'entraînement | Gradients par exemple en $\mathbf{x}^\star$ | Trace du bruit $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | Comportement de la SGD à taux constant | Exemple en apprentissage profond |

<!--en:6dc0a6f1-->
| **Régime sous-paramétré / étiquettes bruitées** | Les exemples divergent ($\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$, seule $\frac{1}{n}\sum_i \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ | Plafonne à la perte excédentaire $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ ; **impose $\eta_t \to 0$** | Régression aérodynamique ; préentraînement de LLM en un seul passage |

<!--en:e7b9fa1b-->
| **Régime d'interpolation** | Le modèle ajuste exactement chaque exemple ($\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ pour tout $i$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ | La boule de bruit rétrécit d'elle-même quand $\mathbf{x}_t \to \mathbf{x}^\star$ ; **convergence géométrique** | Classifieurs surparamétrés entraînés jusqu'à perte nulle sur de nombreuses époques |

<!--en:a7f174fd-->
::: {.slide title="Échantillonnage sans remise et brassage aléatoire"}

<!--en:dfb30e84-->
[Chargeurs de données en pratique]{.kicker}

<!--en:ac1fa555-->
Les chargeurs de données réels ne tirent pas les mini-lots avec remise ; ils permutent aléatoirement les $n$ exemples à chaque époque et découpent des mini-lots disjoints de taille $b$ :

<!--en:e094aaa5-->
- **Correction de variance pour population finie :** comme la somme des $n$ erreurs de gradient par exemple est nulle ($\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$), des exemples distincts d'un même mini-lot sont légèrement corrélés négativement ($\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\frac{\operatorname{tr}\boldsymbol{\Sigma}}{n-1}$), ce qui multiplie la variance selon :
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\cdot\frac{n - b}{n - 1}$$

<!--en:db5bdb52-->
- **Cas limites :** pour $b = 10, n = 1{,}500$, le facteur vaut $0.994 \approx 1$ ; pour $b = n$, la variance s'annule ($0$) comme requis par la descente de gradient sur lot complet.

<!--en:107558b7-->
- **Compensation à l'échelle de l'époque :** sur un passage complet de $n/b$ pas, le brassage aléatoire force la somme des erreurs de gradient au premier ordre à s'annuler sur l'époque, contractant encore davantage la boule de bruit stationnaire à petit $\eta$ (Mishchenko et al., 2020).

<!--en:d3382b4a-->
::: {.slide title="Amortissement matériel : 100 exemples coûtent autant que 1 seul"}

<!--en:c3911eda-->
[Mesure de débit]{.kicker}

<!--en:90a213a1-->
- Chaque mise à jour de l'optimiseur paie un coût fixe d'ordonnancement Python, de graphe autograd, de lancement de noyaux et de lecture des poids en mémoire, indépendant de $b$.

<!--en:af3a9895-->
- Sur le jeu de données aérodynamiques à $1{,}500$ exemples à rapport fixe $\eta / b = 0.005$ :
  - $b = 1$ ($1{,}500$ mises à jour/époque) et $b = 100$ ($15$ mises à jour/époque) prennent chacun environ une milliseconde *par mise à jour*, ce qui rend $b = 100$ **$50\text{--}100\times$ plus rapide par époque**.

<!--en:7298dff2-->
::: {.slide title="Efficacité d'échantillonnage et rupture de la loi linéaire η ∝ b"}

<!--en:f1f4a44f-->
[Progrès par exemple]{.kicker}

<!--en:ac28137c-->
- **Pourquoi les courbes à petits lots se superposent :** à $\eta / b = 0.005$ fixé et $\eta\lambda \ll 1$, $b$ pas au taux $\eta/b$ contractent d'un facteur $(1 - \eta\lambda/b)^b \approx 1 - \eta\lambda$, égalant un seul pas de taille $\eta$ par exemple traité.

<!--en:bc88d1be-->
- **Rupture à l'approche du plafond de courbure $2/L$ :**
  - Pour $b = 100$, $\eta = 0.5$ donne $\eta L = 0.5 \times 2.10 = 1.05$, gonflant le facteur $(2 - \eta L)^{-1}$ de la boule de bruit et relevant légèrement la perte de dernière époque ($0.248$ contre $0.246$).
  - Au-delà de $b_{\max} = \frac{2/L}{0.005} \approx 190$, la règle linéaire viole $\eta < 2/L \approx 0.95$ et diverge.

<!--en:de4be7ab-->
::: {.slide title="Vérification des acquis : boule de bruit, perte excédentaire et taille du lot"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:fdbfa154-->
Calculer le résultat dans chaque scénario de SGD par mini-lots :

<!--en:31577dd3-->
1. **Quadrupler la taille du lot :** dans le régime des petits pas ($\eta\lambda \ll 1$), si l'on fait passer la taille du lot de $b = 16$ à $b = 64$ à $\eta$ fixé, par quel facteur change la perte excédentaire stationnaire ? Et si l'on multiplie également $\eta$ par $4\times$ ?

<!--en:f0898de7-->
2. **Boule de bruit anisotrope face à perte excédentaire isotrope :** sur la vallée ($\lambda_1 = 0.2, \lambda_2 = 4.0$) avec une même variance de bruit $\sigma_1^2 = \sigma_2^2 = 1$, quel est le rapport des variances stationnaires des coordonnées $\mathbb{E}[x_{\infty,1}^2] / \mathbb{E}[x_{\infty,2}^2]$ à petit $\eta$, et quel est le rapport de leurs contributions à la perte excédentaire ?

<!--en:9fba46c1-->
3. **Plafond de mise à l'échelle linéaire :** si une surface de perte a pour courbure maximale $L = 5.0$ et que l'on règle $\eta = 0.02$ pour $b = 8$ ($\eta/b = 0.0025$), à quelle taille du lot $b$ la mise à l'échelle linéaire $\eta = 0.0025\,b$ heurte-t-elle la limite de stabilité déterministe $2/L$ ?

<!--en:7715016c-->
::: {.slide title="Vérification des acquis : boule de bruit, perte excédentaire et taille du lot (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:3122394b-->
1. Maintenir $\eta$ fixe divise la perte excédentaire $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ par **$4\times$** ; multiplier $\eta$ par $4\times$ garde $\eta / b$ constant et laisse la perte excédentaire **inchangée** (tout en atteignant ce plancher en $4\times$ moins de mises à jour).

<!--en:e619d524-->
2. La variance par coordonnée varie en $1/\lambda$, donc $\mathbb{E}[x_{\infty,1}^2]/\mathbb{E}[x_{\infty,2}^2] \approx 4.0 / 0.2 =$ **$20\times$ plus large** selon $x_1$ ; dans la perte excédentaire $\frac{1}{2}\lambda_k \mathbb{E}[x_{\infty,k}^2] \approx \frac{\eta\sigma_k^2}{4b}$, $\lambda_k$ se simplifie et les deux axes contribuent **à parts égales ($1:1$)**.

<!--en:4cecfc85-->
3. La limite de stabilité vaut $2/L = 2/5.0 = 0.4$, que la règle linéaire atteint en **$b = 0.4 / 0.0025 = 160$ exemples**.

<!--en:faf2dff9-->
::: {.slide title="Résumé : descente de gradient stochastique et par mini-lots"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:65666ad7-->
| Grandeur / loi | Formule mathématique | Loi d'échelle | Conséquence pratique |

<!--en:c779ed4a-->
| **Variance du gradient par mini-lot** | $\mathbb{E}\|\mathbf{g}_t - \nabla f\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\frac{n-b}{n-1}$ | Variance $\propto 1/b$ ; écart-type $\propto 1/\sqrt{b}$ | Un lot $100\times$ plus grand divise par $10\times$ l'écart-type de l'erreur |

<!--en:190a72fa-->
| **Boule de bruit stationnaire** | $\mathbb{E}[x_\infty^2] = \frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$ | Proportionnelle à $\eta/b$ et inversement à la courbure $\lambda$ | Les directions plates fluctuent sur le plus grand rayon dans l'espace des paramètres |

<!--en:4f616e47-->
| **Perte excédentaire stationnaire** | $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ | La courbure $\lambda_k$ se simplifie ; proportionnelle à $\eta/b$ et $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | S'annule pour les modèles interpolants ($\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)=0$) ; impose sinon une décroissance du taux |

<!--en:fb727913-->
| **Conditions de Robbins-Monro** | $\sum_t \eta_t = \infty,\; \sum_t \eta_t^2 < \infty$ | $\eta_t = c/(t+t_0)$ donne $\mathbb{E}\|\mathbf{x}_t - \mathbf{x}^\star\|^2 = O(1/t)$ | Budget de déplacement infini + variance de bruit cumulée finie |

<!--en:1bb7e23e-->
| **Régime d'échelle linéaire** | $\eta(b) \propto b$ pour $\eta L \ll 2$ | Même progrès par exemple et même plancher de bruit à $\eta/b$ fixé | Amortit les coûts fixes par pas sur matériel parallèle jusqu'à $b_{\text{crit}}$ (§{sec_batch_size}) |
