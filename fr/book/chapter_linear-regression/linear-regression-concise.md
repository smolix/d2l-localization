<!--en:216c2dac-->
# Implémentation concise de la régression linéaire

<!--en:3cb13709-->
À la :numref:`sec_linear_scratch`, nous avons construit chaque pièce de la régression linéaire à partir de tenseurs bruts : l'allocation des paramètres, la passe avant affine, la perte quadratique, la différentiation en mode inverse, le générateur de mini-lots et le pas de mise à jour par SGD. À la :numref:`sec_oo-design`, nous avons organisé ces briques en classes de base réutilisables (`d2l.Module`, `d2l.DataModule` et `d2l.Trainer`) et vérifié que `LinearRegressionScratch` entraîné au moyen de `trainer.fit(model, data)` reproduisait nos résultats de référence.

<!--en:491c2121-->
Écrire et tester à la main des tenseurs de paramètres bruts et des règles de mise à jour était simple pour un modèle linéaire à 3 paramètres, mais des architectures modernes telles que ResNet-50 (:numref:`sec_resnet`) ou GPT (:numref:`sec_gpt`) gèrent des millions voire des milliards de paramètres répartis sur des dizaines de couches et s'entraînent à l'aide d'optimiseurs adaptatifs à état interne. Les frameworks d'apprentissage profond – PyTorch :cite:`Paszke.Gross.Massa.ea.2019`, JAX :cite:`Frostig.Johnson.Leary.2018` (avec Flax et Optax), TensorFlow :cite:`Abadi.Barham.Chen.ea.2016` et MXNet :cite:`Chen.Li.Li.ea.2015` – fournissent par conséquent des couches optimisées pour le matériel, des primitives de fonctions de perte éprouvées numériquement et des optimiseurs standard prêts à l'emploi. Dans cette section, nous voyons avec quelle concision la régression linéaire s'exprime lorsqu'on insère ces briques de haut niveau dans `d2l.Module` et `d2l.Trainer`.

<!--en:4d13c0fd-->
## La couche entièrement connectée

<!--en:64f7f409-->
Dans notre implémentation concise, une sous-classe `LinearRegression(d2l.Module)` encapsule une unique couche entièrement connectée intégrée dotée d'une seule unité de sortie, dont les poids sont initialisés selon $\mathcal{N}(0, 0.01^2)$ et le biais à zéro.

<!--en:a8c98ebc-->
La couche `nn.LazyLinear(1)` de PyTorch n'exige que la dimension de sortie à la construction et déduit automatiquement le nombre de caractéristiques d'entrée $d$ lors de la première passe avant.

<!--en:e7a2cb3c-->
De même, `nn.Dense(1)` dans Gluon déduit paresseusement sa dimension d'entrée lorsque le premier mini-lot la traverse.

<!--en:39b2baee-->
`layers.Dense(1)` dans Keras déduit également de façon paresseuse sa largeur d'entrée au premier appel.

<!--en:510d8f4e-->
Les couches Flax NNX allouent immédiatement leurs paramètres dès la construction ; `nnx.Linear` reçoit donc à la fois la dimension d'entrée (`num_inputs`, que nous fixons à `2`) et la dimension de sortie (`1`).

<!--en:0877220c-->
Remarquons que `LinearRegression` n'a même pas besoin de définir `forward` : elle hérite `Module.forward` de la :numref:`sec_oo-design`, qui délègue directement le calcul à `self.net(X)`.

<!--en:6f5e4337-->
## La fonction de perte

<!--en:94bd9db2-->
Au lieu d'écrire $(\hat{y} - y)^2 / 2$ à la main, nous déléguons `loss` à la primitive intégrée d'erreur quadratique moyenne du framework. L'erreur quadratique moyenne standard omet le facteur $\frac{1}{2}$ de notre perte à partir de zéro ; elle vaut donc le double de celle-ci et se stabilise en $\sigma^2 = 10^{-4}$ plutôt qu'en $\sigma^2 / 2$.

<!--en:0d66f2a1-->
`gluon.loss.L2Loss` dans MXNet inclut déjà le facteur $\frac{1}{2}$ ; nous la multiplions donc par $2$ pour correspondre à l'erreur quadratique moyenne standard.

<!--en:8aa0af9a-->
## L'optimiseur

<!--en:73e27925-->
De même, `configure_optimizers` renvoie l'optimiseur intégré de descente de gradient stochastique par mini-lots du framework, relié aux paramètres enregistrés du module et au taux d'apprentissage `self.lr` :

<!--en:ae027837-->
## Entraînement avec les composants du framework

<!--en:a5c1ad1c-->
Une fois `LinearRegression` définie, l'entraînement se résume à instancier le module de données, le modèle (avec un taux d'apprentissage $\eta = 0.015$, divisé par deux par rapport au taux $\eta = 0.03$ de notre version à partir de zéro afin de compenser le doublement du gradient de l'EQM) ainsi que `d2l.Trainer(max_epochs=10)`, puis à appeler `trainer.fit(model, data)` :

<!--en:0e49b824-->
La perte finale de validation atterrit à environ $3\%$ du plancher théorique de bruit $\sigma^2 = 10^{-4}$, à l'image de notre implémentation à partir de zéro. Ajoutons une petite méthode auxiliaire `get_w_b` permettant d'extraire le tenseur de poids et le biais appris dans la couche du framework afin de les comparer à $(\mathbf{w}^*, b^*)$ :

<!--en:89073002-->
Une fois encore, les erreurs sur $\hat{\mathbf{w}}$ et $\hat{b}$ demeurent de l'ordre du millième, comme dans notre exécution à partir de zéro, puisque les sources d'erreur dominantes (le bruit d'étiquetage sur $1{,}000$ exemples et l'écart résiduel après $10$ époques) sont identiques quel que soit l'auteur de la couche.

<!--en:632d52e1-->
Toutes les vérifications menées au cours des trois dernières sections s'appuyaient sur la connaissance des vrais paramètres générateurs, un luxe dont nous ne disposons jamais sur des jeux de données réels ; à la :numref:`sec_generalization_basics`, nous abordons la manière d'évaluer des modèles exclusivement à partir de données mises de côté.

<!--en:30ac03ff-->
## Résumé

<!--en:5350d0e0-->
Grâce aux API de haut niveau des frameworks, la régression linéaire se ramène à une unique couche dense placée dans une sous-classe de `d2l.Module` qui délègue `loss` à l'erreur quadratique moyenne intégrée et `configure_optimizers` à la descente de gradient stochastique intégrée. Comme l'erreur quadratique moyenne standard omet le facteur $\frac{1}{2}$ de notre fonction objectif à partir de zéro, tant la perte (qui plafonne en $\sigma^2 = 10^{-4}$) que son gradient doublent, si bien que diviser par deux le taux d'apprentissage à $\eta = 0.015$ reproduit exactement les mises à jour de paramètres de notre implémentation à partir de zéro. Comme `LinearRegression` respecte le contrat de `d2l.Module`, `d2l.Trainer` l'entraîne sans modifier une seule ligne du pipeline de données ni de la boucle d'entraînement.

<!--en:2294243a-->
## Exercices

<!--en:762c1537-->
1. [code] **Une couche sans biais.** Construisez `LinearRegression` à l'aide d'une couche dépourvue de biais (la couche dense de chaque framework possède un argument permettant de désactiver le biais), puis entraînez-la comme dans cette section.
    1. Avant l'entraînement, prédisez la valeur à laquelle la perte de validation va se stabiliser, à l'aide de la formule d'erreur quadratique espérée établie à la :numref:`sec_linear_scratch` (en tenant compte du facteur $2$ dans l'erreur quadratique moyenne). Vérifiez ensuite votre prédiction.
    1. Prédisez vers quelles valeurs convergent les poids et à quelle distance de $\mathbf{w}^*$ ils terminent. Comme les caractéristiques sont d'espérance nulle, l'absence de biais agit sur les poids comme un bruit d'étiquetage d'écart-type $b^* = 4.2$ ; il intervient à la fois dans l'erreur d'estimation de la :numref:`subsec_synthetic-regression-data-recovery` et dans la boule de bruit de la SGD par mini-lots (:numref:`sec_linear_regression`). Comparez votre prédiction aux erreurs des poids entraînés.
   :exlabel:`ex_linear-regression-concise-no-bias`

<!--en:ca87da4a-->
1. [code] **Plusieurs sorties.** Faites passer la largeur de sortie de la couche de `LinearRegression` de 1 à 2. Après avoir construit `data`, ajoutez à `data.y` une seconde colonne d'étiquettes $y_2 = \mathbf{x}^\top \mathbf{w}_2^* + b_2^* + \epsilon_2$, calculée à partir de `data.X` avec des paramètres générateurs de votre choix et un bruit de même amplitude.
    1. Montrez que la perte quadratique sommée sur les deux sorties se sépare en deux régressions linéaires indépendantes, une par sortie. Déduisez-en que les paramètres appris pour une sortie ne dépendent pas des étiquettes de l'autre.
    1. Les fonctions de perte des frameworks moyennent sur tous les coefficients de la matrice d'erreurs de taille $|\mathcal{B}| \times 2$ d'un mini-lot $\mathcal{B}$, et non uniquement sur ses exemples. Indiquez de quel facteur le gradient par rapport aux paramètres de chaque sortie est réduit relativement au modèle à une seule sortie, et quel taux d'apprentissage reproduit l'entraînement à sortie unique. Confirmez ce résultat en entraînant les deux modèles à partir des mêmes paramètres initiaux sur les mêmes mini-lots.

<!--en:7929096a-->
1. [code] **Échelle des caractéristiques et pas d'apprentissage.** Multipliez la première colonne de `data.X` par 100 après avoir construit `data`, en laissant `data.y` inchangé, de sorte que le poids générateur associé à cette caractéristique devienne $0.02$. Rappelez-vous de l'exercice :exref:`ex_linear-regression-scratch-stability` que la descente de gradient diverge dès que $\eta$ dépasse $2/\mu_{\max}$, où $\mu_{\max}$ désigne la plus grande valeur propre de la hessienne $\mathbf{H}$ de la perte.
    1. Calculez $\mathbf{H}$ pour `LinearRegression.loss` et estimez ses valeurs propres avant et après ce changement d'échelle.
    1. Prédisez le plus grand taux d'apprentissage pour lequel l'entraînement ne diverge pas, avant et après le changement d'échelle, puis vérifiez ces deux prédictions en entraînant le modèle pour des taux d'apprentissage voisins de ces seuils.
    1. Pour un taux d'apprentissage juste inférieur à la nouvelle limite, prédisez combien de mises à jour sont nécessaires au second poids pour réduire son erreur d'un facteur 100, et comparez cette prédiction à une mesure directe. Standardisez ensuite la caractéristique remise à l'échelle comme à la :numref:`sec_pandas`, et montrez que `lr=0.015` fonctionne de nouveau.

<!--en:532140ec-->
1. [code] **Erreur d'optimisation contre erreur d'estimation.** ● Entraînez `LinearRegression` avec `lr=0.015` et `max_epochs=10` sur `SyntheticRegressionData` en fixant successivement `num_train` à $5, 50, 500, 5{,}000$ et `batch_size=min(32, num_train)`. Pour chaque exécution, comparez la distance $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_2$ entre les poids entraînés et les poids générateurs $\mathbf{w}^*$ stockés dans `data.w` à cette même distance pour la solution des moindres carrés calculée sur les mêmes données d'entraînement, comme à la sous-section de recouvrement (:numref:`subsec_synthetic-regression-data-recovery`).
    1. Comptez le nombre de mises à jour des paramètres lors de chaque exécution, et expliquez le rapport entre ces deux erreurs pour chaque valeur de `num_train`.
    1. Déterminez le nombre d'époques au bout duquel l'exécution avec `num_train=5` s'approche à un facteur deux près de son erreur des moindres carrés.

<!--en:0b6a5df3-->
[Discussions](https://d2l.discourse.group/t/44)

<!--en:7b39ab9d-->
[Discussions](https://d2l.discourse.group/t/45)

<!--en:08464b8d-->
[Discussions](https://d2l.discourse.group/t/204)

<!--en:f95ef81b-->
[Discussions](https://d2l.discourse.group/t/17977)

<!--en:cbdf3032-->
Implémentation concise de la régression linéaire<br>
**couches de framework · inférence paresseuse des formes · échelle de la perte EQM · optimiseurs intégrés · réutilisation de Trainer**

<!--en:94d766df-->
::: {.slide title="Pourquoi passer d'un code à partir de zéro aux API concises d'un framework ?"}

<!--en:7b7950ad-->
[Passage à l'échelle des réseaux profonds]{.kicker}

<!--en:63979fb0-->
- **Couches optimisées pour le matériel :** remplacer l'allocation manuelle de `w, b` et `matmul(X, w) + b` par l'unique couche dense du framework.

<!--en:58ce7236-->
- **Pertes et optimiseurs éprouvés :** remplacer `squared_loss` et les boucles manuelles sur les paramètres par l'EQM et la `SGD` intégrées du framework.

<!--en:ec52a503-->
- **Aucune modification de Trainer :** réutilise exactement les mêmes classes `SyntheticRegressionData` et `d2l.Trainer` que la section de conception orientée objet.

<!--en:e139fa15-->
::: {.slide title="Modèle concis : une unique couche entièrement connectée" except="jax"}

<!--en:352e813a-->
[API de couche du framework]{.kicker}

<!--en:eb94e965-->
- **Méthode `forward` héritée et inférence paresseuse :** `d2l.Module.forward(X)` délègue directement à `self.net(X)` ; la couche dense du framework déduit automatiquement la dimension d'entrée $d = 2$ sur le premier mini-lot.

<!--en:8eac08be-->
::: {.slide title="Modèle concis : une unique couche entièrement connectée" only="jax"}

<!--en:352e813a-2-->
[API de couche du framework]{.kicker}

<!--en:ea7a10ee-->
- **Méthode `forward` héritée et formes immédiates :** `d2l.Module.forward(X)` délègue directement à `self.net(X)` ; `nnx.Linear` allouant ses paramètres dès la construction, la dimension d'entrée $d = 2$ lui est passée explicitement.

<!--en:1b8d75bb-->
::: {.slide title="Initialisation des paramètres : petits poids gaussiens, biais nul" only="pytorch"}

<!--en:eb1bfb15-->
[Initialisation des poids et du biais]{.kicker}

<!--en:ba3aa3e2-->
- **Couche paresseuse (`LazyLinear`) :** matérialiser les formes par un appel factice `model(data.X[:1])`, puis appliquer `normal_(0, 0.01)` aux poids et `zeros_` au biais.

<!--en:e2c9a444-->
::: {.slide title="Initialisation des paramètres : petits poids gaussiens, biais nul" only="tensorflow"}

<!--en:eb1bfb15-2-->
[Initialisation des poids et du biais]{.kicker}

<!--en:003ab0e4-->
- **Initialiseur différé (`Dense`) :** attacher `RandomNormal(stddev=0.01)` à la construction ; les poids se matérialisent au premier mini-lot et le biais démarre à zéro.

<!--en:3c42279e-->
::: {.slide title="Initialisation des paramètres : petits poids gaussiens, biais nul" only="mxnet"}

<!--en:eb1bfb15-3-->
[Initialisation des poids et du biais]{.kicker}

<!--en:f11542b9-->
- **Initialiseur différé (`Dense`) :** attacher `init.Normal(0.01)` à la construction ; les poids se matérialisent au premier mini-lot et le biais démarre à zéro.

<!--en:58574123-->
::: {.slide title="Initialisation des paramètres : petits poids gaussiens, biais nul" only="jax"}

<!--en:eb1bfb15-4-->
[Initialisation des poids et du biais]{.kicker}

<!--en:b35203da-->
- **Couche immédiate (`nnx.Linear`) :** alloue les tableaux dès la construction à l'aide de `num_inputs=2`, `kernel_init=normal(0.01)` et `rngs` ; le biais démarre à zéro.

<!--en:3ea06a6a-->
::: {.slide title="Perte EQM du framework et division par deux du taux d'apprentissage"}

<!--en:1f879c30-->
[Échelle de la perte et couplage des hyperparamètres]{.kicker}

<!--en:131b0402-->
- **Pourquoi diviser $\eta$ par deux de $0.03$ à $0.015$ :** l'EQM standard du framework omet le facteur $\frac{1}{2}$, doublant à la fois la valeur de la perte (plancher $\sigma^2 = 10^{-4}$) et son gradient ($2\mathbf{g}$) ; réduire le taux d'apprentissage à $\eta = 0.015$ rend $-\eta(2\mathbf{g}) = -0.03\mathbf{g}$ identique au pas à partir de zéro.

<!--en:bae01c36-->
::: {.slide title="Configurer l'optimiseur intégré du framework"}

<!--en:291636bc-->
[Abstraction de l'optimiseur]{.kicker}

<!--en:02937ffb-->
- **Découverte automatique des paramètres :** le framework collecte chaque paramètre enregistré en parcourant l'arborescence du module, de sorte que l'optimiseur n'a besoin d'aucune liste manuelle de tenseurs.

<!--en:aa09aa3b-->
::: {.slide title="Entraînement et recouvrement des paramètres avec les briques du framework"}

<!--en:ad59a9d8-->
[Exécution concise de bout en bout]{.kicker}

<!--en:1ec8b0dd-->
Ajuster `LinearRegression(lr=0.015)` avec `d2l.Trainer(max_epochs=10)` reproduit exactement la convergence d'un facteur $7\times$ par époque et le recouvrement des paramètres à environ $10^{-3}$ près :

<!--en:32f65357-->
- **Plancher en $\sigma^2 = 10^{-4}$ :** comme l'EQM du framework omet le facteur $\frac{1}{2}$, la perte se stabilise en $\sigma^2 = 10^{-4}$ (dont la racine carrée $\sqrt{10^{-4}} = 0.01 = \sigma$ donne l'erreur en moyenne quadratique de prédiction exprimée dans l'unité des étiquettes).

<!--en:e16d0b29-->
::: {.slide title="Extraire et vérifier les paramètres appris de la couche"}

<!--en:7d61e8cc-->
[Inspection des poids de la couche du framework]{.kicker}

<!--en:5f696322-->
- **Accord avec les vrais paramètres :** tant les poids que le biais coïncident avec $(\mathbf{w}^*, b^*)$ à quelques $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ près.

<!--en:482f8a71-->
::: {.slide title="Trois niveaux d'abstraction : à partir de zéro → OO → concis"}

<!--en:8ec5c9f8-->
[Progression pédagogique du chapitre]{.kicker}

<!--en:431354f0-->
- **Fonctions nues :** tenseurs bruts `w, b`, fonctions manuelles `linreg` et `squared_loss`, passe arrière manuelle et générateur `minibatches` à passage unique.

<!--en:34d4069e-->
- **OO à partir de zéro (`LinearRegressionScratch`) :** encapsule les tenseurs bruts et l'optimiseur personnalisé `SGD(lr=0.03)` dans `d2l.Module`, entraîné via `SyntheticRegressionData` et `d2l.Trainer`.

<!--en:8e0b237b-->
- **Concis (`LinearRegression`) :** substitue les couches denses du framework, l'EQM intégrée et l'optimiseur intégré `SGD(lr=0.015)` tout en réutilisant `DataModule` et `Trainer` tels quels.

<!--en:f0188e78-->
::: {.slide title="Vérification des acquis : échelle de la perte, absence de biais et sorties multiples"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:8a6cd163-->
Vérifier sa compréhension des conventions de couches et de pertes des frameworks à travers ces trois questions :

<!--en:8873dcbc-->
1. **Pourquoi la perte concise plafonne deux fois plus haut :** pourquoi l'exécution concise se stabilise-t-elle près de $10^{-4}$ alors que l'exécution à partir de zéro plafonnait près de $5 \times 10^{-5}$ sur exactement le même générateur synthétique ?

<!--en:3086bcab-->
2. **Omission du biais (`bias=False`) :** en désactivant le biais dans `LinearRegression` sur ce jeu de données ($b^* = 4.2$, caractéristiques centrées $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$), à quelle valeur l'EQM de validation plafonne-t-elle ?

<!--en:4fd74cfa-->
3. **Échelle de l'EQM à deux sorties :** si `LinearRegression` prédit $2$ sorties au lieu de $1$, l'EQM du framework moyenne sur l'ensemble des $2|\mathcal{B}|$ coefficients de la matrice des résidus. Quel est l'effet sur le gradient de chaque sortie et sur le taux d'apprentissage équivalent ?

<!--en:557b98b6-->
**Réponses :**

<!--en:468759fe-->
1. L'EQM du framework calcule $\frac{1}{|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ sans le facteur $\frac{1}{2}$ ; aux vrais paramètres, son espérance vaut donc $\mathbb{E}[\epsilon^2] = \sigma^2 = (0.01)^2 = 10^{-4}$ au lieu de $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$.

<!--en:11312eaf-->
2. Comme $\mathbb{E}[\mathbf{x}] = \mathbf{0}$, les poids convergent toujours près de $\mathbf{w}^* = (2, -3.4)^\top$, tandis que l'ordonnée à l'origine non modélisée $b^* = 4.2$ subsiste dans chaque résidu, portant le plancher de l'EQM à $(b^*)^2 + \sigma^2 = 4.2^2 + 10^{-4} \approx 17.64$.

<!--en:83067e78-->
3. Diviser par $2|\mathcal{B}|$ au lieu de $|\mathcal{B}|$ réduit de moitié le gradient par rapport aux paramètres de chaque sortie ; doubler le taux d'apprentissage à $\eta = 0.03$ rétablit donc le pas du modèle à sortie unique.

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:f6e8f2c0-->
| Composant | À partir de zéro | Version concise avec framework | Invariant clé / enseignement |

<!--en:a6b92315-->
| **Modèle et paramètres** | `LinearRegressionScratch` (`self.w`, `self.b`) | `LinearRegression` (couche dense du framework) | Hérite de `Module.forward(X) -> self.net(X)` |

<!--en:ddcf88cc-->
| **Fonction de perte** | $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | EQM intégrée | Omet $1/2 \implies$ perte et gradient $2\times$ plus grands |

<!--en:8b6518eb-->
| **Optimiseur et pas** | `SGD` personnalisé à $\eta = 0.03$ | `SGD` intégré à $\eta = 0.015$ | Diviser $\eta$ par deux conserve la mise à jour $-\eta\nabla L$ |

<!--en:91431fa0-->
| **Plancher de bruit et recouvrement** | Plancher $\sigma^2/2 = 5 \times 10^{-5}$ | Plancher $\sigma^2 = 10^{-4}$ ($\sqrt{\text{MSE}} = \sigma = 0.01$) | Les deux retrouvent $(\mathbf{w}^*, b^*)$ à $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ près |
