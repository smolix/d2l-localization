<!--en:dbe3d8d5-->
# Données synthétiques

<!--en:c9dd53f3-->
Les jeux de données réels sont désordonnés et, pire encore, ne sont jamais accompagnés d'un corrigé : lorsque vous entraînez un nouvel algorithme sur de vrais relevés immobiliers et obtenez un vecteur de poids $\hat{\mathbf{w}}$, vous n'avez aucun moyen de connaître les vrais paramètres générateurs $\mathbf{w}^*$ ni le plancher irréductible de bruit. Avant de lancer une implémentation sur des données réelles, un chercheur aguerri la met d'abord à l'épreuve sur des *données synthétiques* engendrées à partir d'un modèle connu dont il maîtrise la vérité terrain.

<!--en:007751a8-->
Sur un jeu de données synthétique, nous contrôlons la loi des caractéristiques, les vrais poids $\mathbf{w}^*$ et le vrai biais $b^*$, la taille d'échantillon $n$ ainsi que le niveau de bruit $\sigma$. Cela nous offre deux vérifications directes de notre code : nous pouvons contrôler si les paramètres appris $(\hat{\mathbf{w}}, \hat{b})$ s'approchent de $(\mathbf{w}^*, b^*)$, et comparer la perte finale au plancher théorique de bruit $\frac{1}{2}\sigma^2$. Dans cette section, nous construisons le jeu de données synthétique utilisé tout au long des trois sections suivantes, inspectons ses nuages de points et calculons l'ajustement des moindres carrés à titre de référence.

<!--en:ad7b0083-->
## Génération des données

<!--en:ef4135b1-->
Afin de conserver une visualisation immédiate tout en exerçant le calcul matriciel à plusieurs caractéristiques, nous engendrons $n = 1{,}000$ exemples d'entraînement comportant $d = 2$ caractéristiques. Nous tirons la matrice de design $\mathbf{X} \in \mathbb{R}^{1000 \times 2}$ à coefficients indépendants suivant une loi normale centrée réduite $X_{ij} \sim \mathcal{N}(0, 1)$, puis engendrons les étiquettes selon le modèle linéaire

<!--en:ceffe8eb-->
avec les vrais paramètres

<!--en:ddd6fb7a-->
et un bruit gaussien additif $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ d'écart-type $\sigma = 0.01$. Remarquons que le signal $(\mathbf{X}\mathbf{w}^* + b^*)$ varie à l'échelle de plusieurs unités, tandis que le bruit $\sigma = 0.01$ est plusieurs centaines de fois plus faible : tout optimiseur sain doit donc retrouver $\mathbf{w}^*$ et $b^*$ à quelques millièmes près.

<!--en:11e04bc9-->
Comme JAX recourt à des clés pseudo-aléatoires fonctionnelles explicites (:numref:`sec_ndarray`), notre générateur de données accepte un argument supplémentaire, `key`, que nous tirons à l'aide de l'utilitaire à état `d2l.get_key`.

<!--en:0f375d73-->
Tirons $2{,}000$ exemples avec $\mathbf{w}^* = (2, -3.4)$, $b^* = 4.2$ et $\sigma = 0.01$ : nous réserverons les $1{,}000$ premiers à l'entraînement et les $1{,}000$ suivants à la validation. Comme les exemples de validation proviennent exactement de la même distribution mais ne sont jamais consultés lors de l'ajustement, évaluer notre perte sur eux révèle la précision avec laquelle le modèle prédit des données inédites, distinction que nous étudions en détail à la :numref:`sec_generalization_basics`.

<!--en:5245bfbb-->
Chaque ligne de `X` stocke un vecteur de caractéristiques bidimensionnel et chaque ligne de `y` contient l'étiquette scalaire correspondante. Inspecter le premier exemple et en extraire le bruit réalisé $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$ fournit une vérification immédiate.

<!--en:3ad23f9c-->
Sur notre premier exemple, vérifiez le calcul à la main : $2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ coïncide avec $y^{(1)}$ à la minuscule perturbation $\mathcal{N}(0, 0.01^2)$ près.

<!--en:27181f46-->
## Inspection des données

<!--en:f9f75fac-->
Avant d'ajuster le moindre modèle, traçons l'étiquette $y$ en fonction de chacune des caractéristiques $x_1$ et $x_2$ prise séparément :

<!--en:91fc7890-->
Chaque nuage de points met en évidence une tendance linéaire nette du signe attendu : $y$ croît avec $x_1$ (pente $+2$) et décroît plus fortement avec $x_2$ (pente $-3.4$). Pourquoi chaque nuage de points 2D ressemble-t-il à une bande épaisse plutôt qu'à une droite effilée alors que $\sigma = 0.01$ est minuscule ? Parce que tracer $y$ en fonction de la seule coordonnée $x_2$ ignore la variation de chaque point selon $x_1$ : le terme non représenté $2 x_1$ a un écart-type égal à $2$, ce qui étale verticalement les points sur une bande large de plusieurs unités. Observer les projections marginales 2D d'une relation multivariée replie toujours les coordonnées non représentées dans une dispersion verticale apparente.

<!--en:afe3cea8-->
## Recouvrement des paramètres

<!--en:956882f2-->
Puisque nous avons établi l'expression analytique explicite des équations normales à la :numref:`subsec_linear-regression-analytic-solution`, calculons dès maintenant la solution exacte des moindres carrés $(\hat{\mathbf{w}}, \hat{b})$ sur nos 1000 exemples au moyen de `lstsq` appliquée à la matrice de design augmentée $[\mathbf{X}, \mathbf{1}]$. Nous obtenons ainsi l'ajustement de référence à échantillon fini que la SGD par mini-lots visera à reproduire à la :numref:`sec_linear_scratch` :

<!--en:7c381e18-->
Affichons à présent les erreurs réelles d'estimation en regard de notre erreur type prédite $\sigma / \sqrt{n}$.

<!--en:fd42669e-->
Même lorsque `lstsq` minimise la perte empirique à la précision machine, $(\hat{\mathbf{w}}, \hat{b})$ s'écarte des vraies valeurs $(2, -3.4, 4.2)$ dès la quatrième décimale. Ce léger écart est une *erreur statistique d'estimation*, et non une erreur numérique : les 1000 tirages de bruit $\boldsymbol{\epsilon}$ présentent par hasard une légère corrélation avec les colonnes de $\mathbf{X}$, inclinant le plan des moindres carrés d'une quantité d'ordre $\sigma / \sqrt{n} = 0.01 / \sqrt{1000} \approx 3 \times 10^{-4}$ (exercice :exref:`ex_synthetic-regression-data-recovery-under-noise`). C'est une limite intrinsèque des données, et non du solveur : aucun estimateur sans biais calculé à partir de ces 1000 points bruités ne possède une erreur quadratique espérée plus petite, selon la *borne de Cramér-Rao*, même si un tirage particulier peut tomber plus près par chance. Et comme l'explore l'exercice :exref:`ex_synthetic-regression-data-misspecified`, lorsque la vraie fonction génératrice des données est non linéaire, les moindres carrés trouvent sa meilleure approximation linéaire sur la loi des caractéristiques.

<!--en:30ac03ff-->
## Résumé

<!--en:80072e72-->
Engendrer des données synthétiques à partir d'un modèle linéaire connu $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ avec $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ et $\sigma = 0.01$ nous procure deux contrôles quantitatifs absents des données réelles : un plancher irréductible de perte égal à $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ et des paramètres vrais connus. Tracer $y$ en fonction d'une seule coordonnée $x_j$ replie la variation des caractéristiques non tracées dans la dispersion verticale, transformant un plan presque sans bruit en une large bande 2D. Même un solveur exact des moindres carrés s'écarte de $(\mathbf{w}^*, b^*)$ d'une erreur statistique d'estimation d'ordre $\sigma/\sqrt{n}$ ($\approx 3 \times 10^{-4}$ pour $n = 1{,}000$), fixant la cible d'exactitude de l'optimisation itérative étudiée à la section suivante.

<!--en:2294243a-->
## Exercices

<!--en:26bd0fb8-->
1. [code] **Recouvrement en présence de bruit.** ● Répétez l'ajustement des moindres carrés de la :numref:`subsec_synthetic-regression-data-recovery` sur 1000 jeux de données indépendants pour chaque configuration ci-dessous, et mesurez l'écart-type de l'erreur d'estimation $\hat{w}_1 - w_1^*$ sur le premier poids.
    1. Faites varier `noise` dans $\{0.001, 0.01, 0.1, 1\}$ avec 1000 exemples d'entraînement, puis le nombre $n$ d'exemples d'entraînement dans $\{10, 100, 1{,}000, 10{,}000\}$ avec `noise=0.01`. Tracez ces deux mesures en fonction de la prédiction $\sigma/\sqrt{n}$ en axes logarithmiques.
    1. Déterminez le plus petit $n$ pour lequel la mesure s'accorde avec $\sigma/\sqrt{n}$ à 10 % près, et précisez quelle approximation sous-jacente à cette prédiction tombe en défaut pour un nombre moindre d'exemples.
    1. Posez $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$, $\tilde{\mathbf{w}}^* = (\mathbf{w}^*, b^*)$ et $\hat{\tilde{\mathbf{w}}} = (\hat{\mathbf{w}}, \hat{b})$. Montrez à partir des équations normales que $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$, et déduisez-en $\textrm{Cov}(\hat{\tilde{\mathbf{w}}}) = \sigma^2(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$. Engendrez ensuite des caractéristiques corrélées $x_2 = \rho x_1 + \sqrt{1 - \rho^2}\, z$, avec $x_1$ et $z$ indépendantes suivant une loi normale centrée réduite, pour $\rho \in \{0, 0.9, 0.99\}$. Prédisez l'erreur type de $\hat{w}_1$ à l'aide de cette formule, vérifiez-la numériquement et expliquez pourquoi les prédictions $\hat{\tilde{\mathbf{w}}}^\top \tilde{\mathbf{x}}$, avec $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$, sur de nouveaux exemples tirés de la même distribution demeurent précises alors que les poids ne le sont plus.
   :exlabel:`ex_synthetic-regression-data-recovery-under-noise`

<!--en:7fb8973a-->
1. [code] **Un modèle mal spécifié.** ● Ajoutez le terme $c\,x_1^2$ avec $c = 0.5$ à chaque étiquette, de sorte que les étiquettes ne suivent plus une fonction linéaire des caractéristiques, puis ajustez le modèle linéaire par moindres carrés comme dans cette section.
    1. En utilisant $\mathbb{E}[x_1^2] = 1$ et $\mathbb{E}[x_1^3] = 0$, prédisez lesquels parmi $\hat{w}_1$, $\hat{w}_2$ et $\hat{b}$ s'écartent de leurs vraies valeurs, et d'environ combien.
    1. Vérifiez votre prédiction pour $n \in \{100, 1{,}000, 10{,}000\}$ exemples d'entraînement. Quelles erreurs d'estimation diminuent lorsque $n$ croît, lesquelles ne diminuent pas, et comment celles qui diminuent se comparent-elles à $\sigma/\sqrt{n}$ ?
    1. Un test signalant toute erreur sur les paramètres supérieure à $10^{-3}$, soit environ trois erreurs types, validerait une implémentation correcte sur les données de cette section. Déclarerait-il défectueuse une implémentation pourtant correcte sur ces nouvelles données ? Expliquez ce que la réussite ou l'échec d'un tel test permet de conclure lorsque le modèle ne correspond pas aux données.
   :exlabel:`ex_synthetic-regression-data-misspecified`

<!--en:b667324b-->
1. **Le plancher de perte et ses fluctuations.** La section suivante juge un entraînement d'après sa perte de validation, moyenne de $\frac{1}{2}(\hat{y} - y)^2$ sur les 1000 exemples de validation.
    1. Montrez qu'un modèle doté des vrais paramètres a pour perte espérée $\sigma^2/2$ sur un nouvel exemple, et qu'aucun autre choix de paramètres n'obtient une perte espérée inférieure. C'est le plancher auquel se stabilise un entraînement correct.
    1. Pour $\epsilon \sim \mathcal{N}(0, \sigma^2)$, on a $\mathbb{E}[\epsilon^4] = 3\sigma^4$. Calculez l'écart-type de la perte $\frac{1}{2}\epsilon^2$ d'un exemple individuel, et déduisez-en l'erreur type de la perte de validation aux vrais paramètres sur $n' = 1{,}000$ exemples, exprimée en fraction du plancher.
    1. [code] Vérifiez ces deux valeurs en évaluant les vrais paramètres sur de nombreux jeux de validation indépendants. Utilisez ensuite le résultat de la première question pour déterminer la plus petite erreur sur les paramètres qui relève la perte espérée d'une erreur type de la perte de validation, et comparez-la au seuil d'erreur sur les paramètres de $10^{-3}$ utilisé à l'exercice précédent.
   :exlabel:`ex_synthetic-regression-data-loss-floor`

<!--en:e071e12b-->
[Discussions](https://d2l.discourse.group/t/6662)

<!--en:be388e90-->
[Discussions](https://d2l.discourse.group/t/6663)

<!--en:6f0f1fa4-->
[Discussions](https://d2l.discourse.group/t/6664)

<!--en:b998e753-->
[Discussions](https://d2l.discourse.group/t/17975)

<!--en:2ed41750-->
Données synthétiques de régression : vérification par vérité terrain<br>
**paramètres connus · générateur gaussien · plancher de bruit · erreur statistique d'estimation**

<!--en:ff3e9dca-->
::: {.slide title="Pourquoi déboguer du code d'apprentissage automatique sur des données synthétiques ?"}

<!--en:66f66102-->
[Le dilemme du débogage]{.kicker}

<!--en:f6e6f2c3-->
- **Ambiguïté des données réelles :** lorsque la perte plafonne sur des données réelles, le modèle est-il mal spécifié, les étiquettes sont-elles corrompues ou le code renferme-t-il un bogue silencieux ?

<!--en:54e67ecc-->
- **Vérité terrain maîtrisée :** engendrer $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ avec $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ et $\sigma = 0.01$ rend le modèle linéaire et la perte quadratique statistiquement optimaux par construction.

<!--en:4d99c362-->
- **Oracle quantitatif de réussite ou d'échec :** tout échec à atteindre le plancher de perte $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ ou à retrouver $(\mathbf{w}^*, b^*)$ à $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ près met directement en cause le code.

<!--en:d7691e62-->
::: {.slide title="Le processus générateur des données de référence"}

<!--en:697851d4-->
[Spécification mathématique]{.kicker}

<!--en:4dc08b7b-->
- **Vrais paramètres et fort rapport signal sur bruit :** poids $\mathbf{w}^* = (2, -3.4)^\top$, biais $b^* = 4.2$ et écart-type du signal $\sqrt{2^2 + (-3.4)^2} \approx 3.94$ ($400\times$ supérieur au bruit $\sigma = 0.01$).

<!--en:e01df669-->
- **Découpage entraînement/validation :** tirer $2{,}000$ exemples i.i.d. fournit $1{,}000$ exemples d'entraînement pour l'ajustement et $1{,}000$ exemples de validation pour l'évaluation hors échantillon.

<!--en:820c5e2f-->
::: {.slide title="Implémenter le générateur synthétique"}

<!--en:88a2d6d8-->
[Génération vectorisée des données]{.kicker}

<!--en:b4b76810-->
- **Forme colonne explicite `(-1, 1)` :** redimensionner `w` en `(d, 1)` garantit que `matmul(X, w)` produit une colonne `(n, 1)` alignée sur `eps` de forme `(n, 1)`, évitant une somme extérieure `(n, n)` catastrophique par broadcasting.

<!--en:20fb2ed6-->
::: {.slide title="Division explicite des clés pseudo-aléatoires dans JAX" only="jax"}

<!--en:901bc94e-->
[Aléa sans état · JAX]{.kicker}

<!--en:0e314633-->
- **Pourquoi diviser les clés :** passer la *même* clé `key` à la fois pour `X` et pour `eps` tirerait des variables normales identiques ; `jax.random.split` dérive de façon déterministe deux sous-clés indépendantes `key1` et `key2`.

<!--en:c17ceb2e-->
::: {.slide title="Inspecter les tenseurs engendrés et le bruit réalisé"}

<!--en:0c466f91-->
[Vérification élémentaire des données]{.kicker}

<!--en:f25e1fa3-->
Tirage de $2{,}000$ exemples et inspection du premier couple d'entraînement $(\mathbf{x}^{(1)}, y^{(1)})$ accompagné de son bruit réalisé $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$ :

<!--en:4c44d0b0-->
Vérifier directement l'arithmétique : $2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ coïncide avec l'étiquette observée $y^{(1)}$ à la minuscule perturbation gaussienne $\epsilon^{(1)}$ d'ordre $\sigma = 0.01$ près.

<!--en:2fbb2298-->
::: {.slide title="Pourquoi les nuages de points marginaux 2D forment des bandes épaisses"}

<!--en:9914b045-->
[Intuition géométrique]{.kicker}

<!--en:458d70d1-->
Si $\sigma = 0.01$ est minuscule, pourquoi tracer $y$ en fonction de $x_1$ et de $x_2$ fait-il apparaître d'épais nuages verticaux larges de plusieurs unités plutôt que des droites fines ?

<!--en:149b790b-->
- **Projection omettant une variable :** dans l'espace 3D $(x_1, x_2, y)$, la quasi-totalité des $1{,}000$ points se situe à moins de $\pm 0.03$ ($3\sigma$) du plan incliné $y = 2x_1 - 3.4x_2 + 4.2$.

<!--en:7c7cd578-->
- **Variance de la caractéristique non tracée :** projeter sur $(x_2, y)$ replie la coordonnée omise $2x_1 \sim \mathcal{N}(0, 4)$ de chaque point dans la dispersion verticale ($\textrm{std} = 2.0$), tandis que projeter sur $(x_1, y)$ y replie $-3.4x_2$ ($\textrm{std} = 3.4$).

<!--en:93b1bc7d-->
Les nuages de points marginaux 2D d'une fonction multivariée replient toujours la variation des caractéristiques non tracées dans la dispersion verticale.

<!--en:7360c17c-->
::: {.slide title="Le plancher irréductible de perte aux vrais paramètres"}

<!--en:42df1fda-->
[Référence théorique]{.kicker}

<!--en:5ca1df46-->
- **Plancher irréductible de bruit :** comme les futurs tirages de bruit $\epsilon \sim \mathcal{N}(0, \sigma^2)$ sont indépendants de $\mathbf{x}$, *aucun* prédicteur ne peut obtenir une perte de validation espérée inférieure à $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$.

<!--en:15095610-->
- **Fluctuation à échantillon fini :** sur $n' = 1{,}000$ exemples de validation, la moyenne empirique de $\frac{1}{2}\epsilon^2$ fluctue autour de $5 \times 10^{-5}$ avec une erreur type $\sigma^2/\sqrt{2n'} \approx 2.2 \times 10^{-6}$.

<!--en:06a33aae-->
::: {.slide title="Recouvrement I : l'erreur d'estimation est linéaire par rapport au bruit"}

<!--en:58261667-->
[Analyse statistique du recouvrement]{.kicker}

<!--en:2eff2f8a-->
- **Simplification du signal :** reporter $\mathbf{y} = \tilde{\mathbf{X}}\tilde{\mathbf{w}}^* + \boldsymbol{\epsilon}$ dans les équations normales élimine le vrai vecteur de paramètres $\tilde{\mathbf{w}}^*$.

<!--en:1075f988-->
- **Absence de biais et limite sans bruit :** comme $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$, $\hat{\tilde{\mathbf{w}}}$ est sans biais ($\mathbb{E}[\hat{\tilde{\mathbf{w}}}] = \tilde{\mathbf{w}}^*$) et retrouve $\tilde{\mathbf{w}}^*$ à la précision machine lorsque $\sigma = 0$.

<!--en:95fa89b9-->
::: {.slide title="Recouvrement II : des caractéristiques isotropes donnent X̃ᵀX̃ ≈ nI"}

<!--en:e1feba22-->
[Loi des grands nombres sur la matrice de Gram]{.kicker}

<!--en:3168b44a-->
- **Concentration diagonale :** les variances empiriques $\frac{1}{n}\sum_{i=1}^n (x_j^{(i)})^2$ se concentrent étroitement autour de $\mathbb{E}[x_j^2] = 1$.

<!--en:9d5dac77-->
- **Découplage hors diagonale :** les produits croisés empiriques $\frac{1}{n}\sum_{i=1}^n x_j^{(i)} x_k^{(i)}$ se concentrent autour de $\mathbb{E}[x_j x_k] = 0$, découplant les trois erreurs sur les paramètres.

<!--en:7bea5ef7-->
::: {.slide title="Recouvrement III : le plancher d'erreur type σ/√n"}

<!--en:51037c3f-->
[La limite statistique]{.kicker}

<!--en:0933f563-->
- **Loi en racine carrée de la taille d'échantillon :** diviser l'erreur d'estimation par $10\times$ exige $100\times$ plus d'exemples d'entraînement ($n = 100{,}000$), tandis que diviser $\sigma$ par $10\times$ réduit immédiatement l'erreur d'un facteur $10\times$.

<!--en:ba157fba-->
- **Covariance exacte :** $\operatorname{Cov}(\hat{\tilde{\mathbf{w}}} \mid \tilde{\mathbf{X}}) = \sigma^2 (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$ gonfle lorsque les caractéristiques sont colinéaires.

<!--en:3cc55571-->
::: {.slide title="Vérifier en code l'ajustement de référence par moindres carrés"}

<!--en:bad5a28e-->
[Référence étalon]{.kicker}

<!--en:a6d08a77-->
Résolution des équations normales sur les $n = 1{,}000$ exemples d'entraînement avec `lstsq` et comparaison des erreurs réelles sur les paramètres à $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ :

<!--en:a571df4e-->
- **Tolérance d'acceptation :** tout optimiseur itératif ayant convergé dans ce chapitre doit atterrir à moins de $\sim 10^{-3}$ ($\approx 3\text{ SE}$) de $(\mathbf{w}^*, b^*)$.

<!--en:c26d20c4-->
::: {.slide title="Vérification des acquis : planchers de perte, taille d'échantillon et colinéarité"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:a53f3b8a-->
Prédire l'effet quantitatif de chacune de ces modifications apportées au banc d'essai synthétique :

<!--en:bf23bb97-->
1. **Taille d'échantillon et niveau de bruit :** quelle est l'erreur type de $\hat{w}_1$ lorsque (a) $n = 100, \sigma = 0.01$ et (b) $n = 1{,}000, \sigma = 0.1$ ?

<!--en:8c48b484-->
2. **Terme quadratique non modélisé :** supposons que les vraies étiquettes soient engendrées par $y = 2x_1 - 3.4x_2 + 4.2 + 0.5x_1^2 + \epsilon$ avec $x_1, x_2 \sim \mathcal{N}(0, 1)$, et que l'on ajuste le modèle linéaire $\hat{y} = w_1 x_1 + w_2 x_2 + b$. Quel paramètre absorbe le terme non modélisé $0.5x_1^2$ lorsque $n \to \infty$ ?

<!--en:628ea3a3-->
3. **Caractéristiques corrélées :** si $x_2 = 0.99 x_1 + \sqrt{1 - 0.99^2}\,z$, pourquoi les erreurs individuelles sur les poids $|\hat{w}_j - w_j^*|$ explosent-elles d'un facteur $\sim 7\times$ tandis que les prédictions $\hat{\mathbf{w}}^\top\mathbf{x}$ sur de nouveaux points de test issus de la même loi demeurent précises ?

<!--en:557b98b6-->
**Réponses :**

<!--en:ca2b99de-->
1. (a) $\sigma / \sqrt{n} = 0.01 / \sqrt{100} = 10^{-3}$ ; (b) $0.1 / \sqrt{1000} \approx 3.16 \times 10^{-3}$.

<!--en:b068f1be-->
2. Comme $\mathbb{E}[x_1^2] = 1$ et $\mathbb{E}[x_1 \cdot x_1^2] = \mathbb{E}[x_1^3] = 0$, le terme quadratique $0.5x_1^2$ est orthogonal à $x_1$ et $x_2$ mais décale la moyenne des étiquettes de $+0.5$, de sorte que $\hat{b} \to 4.2 + 0.5 = 4.7$ tandis que $\hat{\mathbf{w}} \to (2, -3.4)^\top$.

<!--en:b38b5dce-->
3. Lorsque $x_1 \approx x_2$, la direction différence $x_1 - x_2$ possède une variance infime ($1 - \rho = 0.01$), ce qui gonfle $\operatorname{Var}(\hat{w}_1 - \hat{w}_2)$, mais les nouveaux points de test issus de la même loi vérifient eux aussi $x_1 \approx x_2$ et ne sollicitent que la somme bien déterminée $\hat{w}_1 + \hat{w}_2$.

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:4f24074f-->
| Grandeur de référence | Formule / définition | Valeur sur l'exemple filé | Rôle diagnostique dans la suite |

<!--en:c31a22e8-->
| **Générateur de données** | $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ | $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$, $\sigma = 0.01$ | Banc d'essai linéaire à vérité connue ($n = 1{,}000$ entr., $1{,}000$ val.) |

<!--en:e3ccc6b9-->
| **Plancher irréductible de perte** | $\mathbb{E}[L(\mathbf{w}^*, b^*)] = \frac{1}{2}\sigma^2$ | $5 \times 10^{-5}$ (ou $\sigma^2 = 10^{-4}$ sans $\frac{1}{2}$) | Palier cible des courbes de perte d'entraînement et de validation |

<!--en:6b9d7afe-->
| **Erreur d'estimation** | $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$ | Exactement nulle lorsque $\sigma = 0$ | Distingue le plancher de bruit statistique de l'erreur d'optimisation |

<!--en:3e6f3f25-->
| **Erreur type sur les paramètres** | $\operatorname{SE}(\hat{w}_j) \approx \sigma / \sqrt{n}$ | $0.01 / \sqrt{1000} \approx 3.2 \times 10^{-4}$ | Fixe la tolérance $3\text{ SE} \approx 10^{-3}$ sur les poids retrouvés |
