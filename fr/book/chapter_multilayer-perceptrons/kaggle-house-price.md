<!--en:8b5b7d76-->
# Prédiction des prix immobiliers sur Kaggle

<!--en:86972bcd-->
Les bancs d'essai d'images propres tels que Fashion-MNIST se présentent sous la forme de grilles uniformes de pixels dans $[0, 1]$, sans la moindre valeur manquante. Les données tabulaires réelles sont rarement aussi ordonnées. Dans cette section de synthèse qui clôt le chapitre, nous abordons la compétition Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques), constituée par :citet:`De-Cock.2011` à partir des ventes immobilières d'Ames, dans l'Iowa (2006–2010) : $1{,}460$ maisons d'entraînement étiquetées et $1{,}459$ maisons de test non étiquetées, décrites chacune par $79$ attributs numériques et catégoriels hétérogènes dont les échelles couvrent cinq ordres de grandeur et qui comportent des valeurs manquantes dans $19$ colonnes.

<!--en:143bd6dc-->
Dérouler de bout en bout ce pipeline tabulaire rassemble les outils allant du :numref:`chap_preliminaries` au :numref:`chap_perceptrons` : prétraitement avec `pandas` sans fuite de données, transformation logarithmique de la cible, validation croisée à $K$ plis sur des plis partagés, références de régression linéaire et MLP initialisés selon He régularisés par décroissance des poids.

<!--en:0b0e4c29-->
## Le jeu de données et la métrique log-RMSE

<!--en:1ccd247b-->
Nous téléchargeons et mettons en cache les fichiers CSV d'entraînement et de test via `d2l.download`, puis nous les chargeons dans des DataFrames `pandas` (:numref:`sec_pandas`) :

<!--en:ea077454-->
L'appel `read_house_prices()` charge les deux tables dans `raw_train` et `raw_test`, dont les dimensions confirment $1{,}460$ maisons d'entraînement sur $81$ colonnes (y compris `SalePrice`) et $1{,}459$ maisons de test sur $80$ colonnes :

<!--en:7140d33c-->
L'examen des quatre premières lignes sur quelques colonnes de début et de fin de `raw_train` révèle un mélange représentatif de codes entiers (`Id`, `MSSubClass`), de catégories textuelles (`MSZoning`, `SaleType`, `SaleCondition`), de mesures continues (`LotFrontage`) et de la cible en dollars `SalePrice` :

<!--en:2f10f892-->
Parmi les $79$ attributs prédictifs (une fois écarté l'indice de ligne non informatif `Id`), $36$ sont stockés sous forme numérique et $43$ sous forme de chaînes de caractères, les valeurs manquantes traduisant souvent l'absence physique d'un équipement (comme `PoolQC = NaN` pour les maisons dépourvues de piscine).

<!--en:983b377c-->
Comme le prix des maisons s'étend de $\$34{,}900$ à $\$755{,}000$, une erreur de $\$50{,}000$ est catastrophique sur une petite maison d'entrée de gamme mais modeste sur une demeure de prestige. Kaggle évalue donc les prédictions selon leur *exactitude* relative, au moyen de la racine de l'erreur quadratique moyenne portant sur les *logarithmes* des prix :

<!--en:7d17b4be-->
Pour un petit écart $\delta = |\log \hat{y} - \log y|$, on a $\hat{y}/y = e^{\pm \delta} \approx 1 \pm \delta$, de sorte qu'une log-RMSE de $0.135$ correspond approximativement à une erreur relative typique de $13.5\%$. En entraînant nos modèles à prédire $\log y$ sous perte quadratique, nous optimisons directement le carré de la métrique de la compétition.

<!--en:89c3dba3-->
## Prétraitement sans fuite de données

<!--en:01737d51-->
Transformer les DataFrames bruts en matrices de caractéristiques en float32 exige quatre étapes soigneuses, implémentées ci-dessous dans `preprocess(train, *others)` :

<!--en:9c8615c1-->
1. **Reconvertir les codes catégoriels numériques en chaînes de caractères :** `MSSubClass` utilise des nombres ($20, 60, 90, \ldots$) pour désigner des types d'habitations (1 étage, 2 étages, duplex) ; le convertir en `str` empêche le modèle de traiter le code $90$ comme un multiple linéaire du code $20$.

<!--en:1412fb40-->
2. **Standardiser les caractéristiques numériques à l'aide des *seules statistiques du jeu d'entraînement* :** calculer les moyennes $\mu$ et les écarts-types $s$ exclusivement sur `train`, puis appliquer $(x - \mu)/s$ tant à la table d'entraînement qu'aux tables de validation ou de test place toutes les caractéristiques numériques à l'échelle unité pour la SGD et la décroissance des poids, tout en évitant toute *fuite de données* en provenance des lignes de validation ou de test.

<!--en:0ec41510-->
3. **Imputer les valeurs numériques manquantes par $0$ (la moyenne d'entraînement) :** remplacer par `0` les entrées `NaN` standardisées équivaut à remplacer les mesures numériques manquantes par leur moyenne sur le jeu d'entraînement (exercice :exref:`ex_kaggle-house-mean-imputation`).

<!--en:a86c491c-->
4. **Encoder en one-hot les variables catégorielles (`pd.get_dummies(..., dummy_na=True)`) :** développe chaque colonne catégorielle en variables indicatrices binaires (y compris une indicatrice explicite pour `NaN`) et aligne les colonnes de validation ou de test exactement sur le vocabulaire de colonnes de l'entraînement via `reindex(..., fill_value=0)` :

<!--en:668e94f2-->
Exécuter `preprocess(raw_train, raw_test)` sur les tables complètes de la compétition développe les $79$ attributs bruts en matrices de design `float32` alignées `X_train` et `X_test`, comportant $345$ caractéristiques par maison :

<!--en:27200e13-->
Enfin, `KaggleHouse(d2l.DataModule)` associe `preprocess` à un centrage logarithmique de la cible en retranchant de $\log(\textrm{SalePrice})$ le logarithme moyen des prix sur la partition d'entraînement `self.offset` ($\approx 12.02$), afin que le réseau démarre d'emblée au bon niveau de base dès le pas 1 (exercice :exref:`ex_kaggle-house-scaling`) :

<!--en:d2c4dcfb-->
## Sélection de modèles par validation croisée à $K$ plis

<!--en:ad827284-->
### Découpages partagés à 5 plis et référence linéaire

<!--en:cf5af55f-->
Avec seulement $1{,}460$ maisons étiquetées, un unique découpage de validation à $20\%$ ($292$ maisons) présente d'un pli à l'autre une erreur type de plusieurs centièmes en log-RMSE. Notre fonction auxiliaire `k_fold_data(raw, k)` partitionne `raw` en $K$ plis aléatoires et construit un module de données `KaggleHouse` distinct pour chaque tour afin que les plis de validation ne fuient jamais dans les statistiques des caractéristiques d'entraînement :

<!--en:0b94ae91-->
À partir d'une liste de plis préconstruits `folds` et d'une fabrique de modèles `make_model`, la fonction `k_fold` entraîne un nouveau modèle sur chaque pli pendant `max_epochs` époques, fait la moyenne de la perte quadratique sur les cinq dernières époques avant d'en prendre la racine carrée afin d'amortir les oscillations d'une époque isolée, puis affiche les log-RMSE moyennes d'entraînement et de validation sur l'ensemble des plis :

<!--en:09de5faa-->
Générons une fois pour toutes notre partition partagée à 5 plis `folds` afin que chaque modèle candidat ci-dessous soit évalué exactement sur les cinq mêmes découpages d'entraînement et de validation :

<!--en:002090af-->
Définissons d'abord `make_linear` pour notre référence `d2l.LinearRegression` ($100$ époques, taille du lot $64$, taux d'apprentissage $\eta = 0.02$) :

<!--en:26abd8a1-->
L'appel `k_fold(folds, make_linear)` entraîne la référence linéaire non régularisée sur les cinq plis et enregistre ses vecteurs de log-RMSE d'entraînement et de validation dans `linear` :

<!--en:93525c5e-->
La référence linéaire obtient une log-RMSE de validation à 5 plis de $\sim 0.15$ (soit $\sim 15\%$ d'erreur typique sur le prix) contre $\sim 0.11$ en entraînement.

<!--en:da553caa-->
### Un MLP avec décroissance des poids

<!--en:7d395a05-->
Construisons maintenant `HouseMLP` : un MLP à une couche cachée de $64$ unités ReLU ($\sim 22{,}000$ paramètres, soit $\sim 19$ paramètres par maison d'entraînement dans un pli), doté de poids initialisés selon He et d'une décroissance des poids $\ell_2$ `wd` appliquée exclusivement aux matrices de poids (à l'exclusion des biais) :

<!--en:7d0a3ca9-->
Balayons maintenant `wd` sur `wds = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]` à travers nos découpages partagés à 5 plis `folds` et traçons les RMSE moyennes d'entraînement et de validation face à la référence linéaire :

<!--en:8fa8c6bb-->
En retenant l'intensité de décroissance des poids `best` qui minimise la RMSE moyenne de validation sur les 5 plis, nous pouvons également examiner la différence appariée pli par pli `mlp[best][1] - linear[1]`, dans laquelle le bruit d'échantillonnage des plis s'élimine :

<!--en:2889386f-->
La courbe de validation croisée dessine une courbe en U d'école : une faible décroissance des poids (`wd = 0.001`) surapprend sur les plis d'entraînement (RMSE d'entraînement $\sim 0.09$, RMSE de validation $\sim 0.15$–$0.18$, pire que la régression linéaire), une décroissance intermédiaire (`wd = 0.03` ou `0.1`) atteint le point d'équilibre optimal avec une RMSE de validation de $\sim 0.13$–$0.14$ (battant la référence linéaire sur la plupart des plis), et une décroissance excessive (`wd = 0.3`) sous-apprend.

<!--en:6de16f63-->
## Soumission des prédictions

<!--en:9c921ce6-->
Une fois la meilleure décroissance des poids `best` sélectionnée par validation croisée à 5 plis, nous réentraînons `HouseMLP` sur l'ensemble des $1{,}460$ maisons étiquetées (ou nous formons un ensemble des 5 modèles issus des plis ; voir l'exercice :exref:`ex_kaggle-house-fold-ensemble`), rajoutons le logarithme moyen des prix d'entraînement `data.offset`, passons à l'exponentielle pour revenir aux prédictions en dollars et sauvegardons `submission.csv` :

<!--en:30ac03ff-->
## Résumé

<!--en:a3455337-->
En régression tabulaire réelle, tout repose sur un prétraitement rigoureux exempt de fuite de données : supprimer les identifiants de lignes arbitraires, reconvertir les codes catégoriels numériques en chaînes de caractères, standardiser les colonnes numériques à l'aide des moyennes et écarts-types de la partition d'entraînement avant d'imputer les entrées manquantes par zéro, encoder en one-hot les variables catégorielles avec une indicatrice explicite de valeur manquante et centrer les cibles transformées par logarithme autour de la moyenne d'entraînement. Évaluer tous les modèles candidats sur les mêmes $K = 5$ plis de validation croisée – chacun réajustant son propre préprocesseur sur ses quatre plis d'entraînement – annule le bruit d'échantillonnage des plis lors des comparaisons directes entre modèles. Sur Ames Housing, régler la décroissance des poids $\ell_2$ fait passer un MLP ReLU à 22 000 paramètres du surapprentissage ($\sim 0.15$–$0.18$ de log-RMSE) au-delà de la référence linéaire ($\sim 0.15$) jusqu'à $\sim 0.13$–$0.14$ de log-RMSE, bien que les arbres de décision dopés par gradient demeurent de redoutables concurrents sur les caractéristiques tabulaires hétérogènes (exercice :exref:`ex_kaggle-house-trees`).

<!--en:2294243a-->
## Exercices

<!--en:7d839c80-->
1. [code] **Imputation par la moyenne.** La fonction `preprocess` remplace chaque valeur numérique manquante par la moyenne de sa colonne sur le jeu d'entraînement. Son appel à `pd.get_dummies` avec `dummy_na=True` ajoute également une colonne indicatrice de valeur manquante pour chaque caractéristique catégorielle.
    1. Identifiez dans ce jeu de données une caractéristique numérique dont le caractère manquant n'est pas aléatoire vis-à-vis du prix de vente.
    1. Expliquez quel biais l'imputation par la moyenne employée seule introduirait pour cette caractéristique, et dans quel sens elle décalerait les prédictions pour les maisons concernées. Déterminez ensuite si les colonnes indicatrices que `preprocess` crée déjà permettent à un modèle linéaire d'éliminer ce biais.
    1. Remplacez l'imputation par la moyenne par une imputation par la médiane, et ajoutez séparément une colonne indicatrice binaire de valeur manquante pour chaque caractéristique imputée. Comparez les erreurs obtenues en validation croisée pour les trois variantes.

    *Adapté de Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), exercice 2.*
   :exlabel:`ex_kaggle-house-mean-imputation`

<!--en:0395dfd0-->
1. [code] **Mise à l'échelle des caractéristiques et de la cible.** Retirez la standardisation de `preprocess`. Comme `fillna(0)` n'impute la moyenne de la colonne que pour des colonnes standardisées, remplacez explicitement les valeurs numériques manquantes par les moyennes des colonnes sur le jeu d'entraînement.
    1. Relancez la validation croisée du modèle linéaire au taux d'apprentissage de la section égal à $0.02$, et décrivez l'évolution de la perte d'entraînement.
    1. Déterminez, à un facteur dix près, le plus grand taux d'apprentissage pour lequel le modèle linéaire non standardisé s'entraîne sans diverger. Comparez son erreur en validation croisée après $100$ époques à celle du pipeline standardisé, et expliquez ces deux observations.
    1. Rétablissez la standardisation, mais entraînez le modèle sur les logarithmes des prix sans retrancher leur moyenne. Comparez l'erreur en validation croisée après $100$ époques à celle obtenue avec les cibles centrées, et expliquez la différence.
    1. Avec le pipeline de la section, enregistrez à chaque époque la RMSE de validation du modèle linéaire ainsi que la moyenne de ses résidus sur le pli de validation. Lors des époques où la RMSE bondit, qu'est-ce qui s'est déplacé ? Chaque maison possède exactement 44 caractéristiques one-hot égales à 1 (soit 45 entrées égales à 1 en comptant le biais). Expliquez pourquoi un pas de SGD modifie la prédiction moyenne davantage qu'il ne modifie un poids pris isolément, et vérifiez si diviser le taux d'apprentissage par deux supprime ces sauts.
   :exlabel:`ex_kaggle-house-scaling`

<!--en:1aea780b-->
1. [code] **Arbres dopés par gradient.** Sur des données tabulaires de ce type, les ensembles d'arbres de décision prédisent souvent mieux que les réseaux de neurones :cite:`Grinsztajn.Oyallon.Varoquaux.2022,Shwartz-Ziv.Armon.2022`. Ajustez un modèle d'arbres dopés par gradient (par exemple `GradientBoostingRegressor` de scikit-learn, ou encore XGBoost ou LightGBM s'ils sont installés) sur les log-prix centrés des lignes d'entraînement de chaque pli de `folds`, et calculez sa RMSE de validation sur chaque pli. Comparez la moyenne obtenue à celles des modèles de cette section. Quelles propriétés des données avantagent les arbres ?
   :exlabel:`ex_kaggle-house-trees`

<!--en:592d3903-->
1. [code] **Fuite de la cible.** Une caractéristique qui n'est renseignée qu'après l'événement à prédire, ou en conséquence de celui-ci, gonfle artificiellement les scores de validation sans aider un modèle en production.
    1. Identifiez au moins une caractéristique brute de ce jeu de données susceptible de n'être renseignée qu'après la vente, et expliquez pourquoi la validation croisée ne détecte pas le problème.
    1. Vérifiez empiriquement ce mécanisme : ajoutez une caractéristique synthétique égale au logarithme du prix de vente augmenté d'un léger bruit gaussien, relancez la validation croisée et rapportez la variation de la RMSE de validation.

    *Adapté de Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), exercice 7.*

<!--en:c82b598b-->
1. [code] **Mise en ensemble des plis face au réentraînement.** La :numref:`subsec_kaggle_submission` réentraîne le MLP sélectionné sur l'ensemble des maisons. Une autre approche consiste à faire prédire les maisons de test par chacun des cinq modèles entraînés lors de la validation croisée, muni du prétraitement de son propre pli, puis à moyenner leurs prédictions de log-prix.
    1. Implémentez cet ensemble de plis et soumettez à la fois ses prédictions et celles du modèle réentraîné. Comparez les deux scores obtenus au classement entre eux ainsi qu'à la RMSE de validation croisée.
    1. Chaque modèle de l'ensemble n'a été entraîné que sur quatre cinquièmes des maisons. Pourquoi l'ensemble peut-il néanmoins prédire mieux que le modèle réentraîné sur la totalité d'entre elles ?
    1. Expliquez pourquoi l'erreur d'entraînement du modèle réentraîné ne peut pas remplacer l'estimation par validation croisée.
   :exlabel:`ex_kaggle-house-fold-ensemble`

<!--en:625aa578-->
1. [code] **Encodage par la cible.** ● L'*encodage par la cible* remplace chaque modalité d'une colonne catégorielle par le log-prix de vente moyen des lignes d'entraînement appartenant à cette modalité, de sorte que la caractéristique n'occupe plus qu'une seule colonne au lieu d'une colonne par modalité comme dans `preprocess`.
    1. Appliquez l'encodage par la cible à toute colonne catégorielle comptant plus de dix modalités au lieu de lui appliquer un encodage one-hot, en calculant les moyennes par modalité sur les lignes d'entraînement de chaque pli. Attribuez la moyenne globale à toute modalité absente de ces lignes, puis standardisez les colonnes ainsi encodées comme les caractéristiques numériques. Comparez l'erreur en validation croisée à celle de l'encodage one-hot.
    1. L'encodage ci-dessus calcule la valeur de chaque ligne d'entraînement à partir d'une moyenne qui inclut la propre étiquette de cette ligne. Encodez plutôt les lignes d'entraînement hors pli : découpez les lignes d'entraînement de chaque pli en cinq parties, et encodez chaque partie à l'aide des moyennes par modalité calculées sur les quatre autres parties. Comparez l'erreur en validation croisée à celle de l'encodage dans l'échantillon, et expliquez comment l'effectif d'une modalité influe sur l'écart entre les deux encodages.

<!--en:8f418750-->
1. **Moyenne géométrique.** ● Un ensemble de $K$ modèles prédisant les log-prix $z_1, \ldots, z_K$ d'une maison peut en faire la moyenne avant de passer à l'exponentielle, ce qui revient à calculer une moyenne géométrique dans l'espace des prix.
    1. Comparez $\exp\bigl(\frac{1}{K}\sum_{k=1}^K z_k\bigr)$ à la moyenne dans l'espace des prix $\frac{1}{K}\sum_{k=1}^K e^{z_k}$. Montrez laquelle des deux ne dépasse jamais l'autre et précisez quand elles coïncident.
    1. Notons $\log y$ le vrai log-prix de la maison. Montrez que la moyenne dans l'espace logarithmique vérifie

       $$\Bigl(\log y - \frac{1}{K}\sum_{k=1}^K z_k\Bigr)^2 \leq \frac{1}{K}\sum_{k=1}^K \left(\log y - z_k\right)^2.$$

       Déterminez si le logarithme de la moyenne dans l'espace des prix satisfait la même borne pour toutes les prédictions $z_1, \ldots, z_K$.

<!--en:5c2a5e24-->
[Discussions](https://d2l.discourse.group/t/106)

<!--en:cdb2dfd6-->
[Discussions](https://d2l.discourse.group/t/107)

<!--en:4deadd74-->
[Discussions](https://d2l.discourse.group/t/237)

<!--en:80443f51-->
[Discussions](https://d2l.discourse.group/t/17988)

<!--en:4de4134e-->
Prédire les prix immobiliers sur Kaggle : apprentissage tabulaire de bout en bout<br>**métrique log-RMSE · prétraitement sans fuite · validation croisée partagée à 5 plis · MLP avec décroissance des poids · soumission**

<!--en:9f443437-->
::: {.slide title="Des grilles d'images propres aux données tabulaires désordonnées"}

<!--en:f17369c6-->
[Le défi de synthèse]{.kicker}

<!--en:47da4bd0-->
- **Données rares et hétérogènes :** seulement $1{,}460$ maisons étiquetées à Ames ($+1{,}459$ maisons de test) décrites par $79$ colonnes mixtes ($35$ numériques couvrant $10^0$–$10^5$ et $44$ catégorielles après reconversion de `MSSubClass`, avec des `NaN` dans $19$ colonnes).

<!--en:d987567b-->
- **Métrique d'évaluation relative :** les prix de vente s'étendent de $\$34.9\textrm{k}$ à $\$755\textrm{k}$ (rapport de $22\times$) et sont évalués par la **log-RMSE**.

<!--en:95acc75a-->
- **Risque de surapprentissage ($\sim 19$ paramètres par maison) :** avec $345$ caractéristiques développées par encodage one-hot, un prétraitement sans fuite, une validation croisée à 5 plis et une décroissance des poids $\ell_2$ sont indispensables.

<!--en:8d47fe5d-->
::: {.slide title="Examiner la table brute Ames Housing"}

<!--en:7bfee4f9-->
[Anatomie des données brutes]{.kicker}

<!--en:607cfb81-->
Le chargement des tables CSV via `read_house_prices()` révèle $1{,}460 \times 81$ lignes d'entraînement (`Id`, $79$ caractéristiques, `SalePrice`) et $1{,}459 \times 80$ lignes de test :

<!--en:69a6a794-->
- **Valeurs numériques face aux codes catégoriels déguisés :** `LotFrontage` est une longueur physique en pieds (avec $259$ lignes `NaN`), tandis que `MSSubClass` emploie des entiers ($20, 60, 90, \ldots$) pour coder le type d'habitation (1 étage, 2 étages, duplex) et doit être converti en `str`.

<!--en:bafe2bf8-->
- **Valeurs manquantes informatives :** dans de nombreux attributs catégoriels (tels que `PoolQC` ou `Alley`), `NaN` n'est pas une erreur de saisie ; il code l'absence physique de piscine ou de ruelle.

<!--en:c2c492a8-->
- **Piège de l'identifiant de ligne :** la colonne `Id` ($1, 2, \ldots, 1460$) ne porte aucun signal prédictif et doit être supprimée avant l'entraînement afin que le modèle ne puisse pas mémoriser les indices de lignes.

<!--en:3d1d6b06-->
::: {.slide title="Pourquoi Kaggle évalue la log-RMSE plutôt que la RMSE en dollars"}

<!--en:802cbaba-->
[La métrique de la compétition]{.kicker}

<!--en:db193024-->
- **Interprétation en erreur relative :** puisque $\log(\hat{y}/y) \approx (\hat{y} - y)/y$, une log-RMSE de $0.135$ signifie que les prédictions se situent typiquement dans un facteur $e^{\pm 0.135} \approx \pm 14\%$ du prix réel dans toutes les tranches de prix.

<!--en:b0cc2d46-->
- **Alignement direct de la perte :** prédire $z_i = \log y_i$ sous erreur quadratique moyenne optimise exactement le carré de la métrique de la compétition.

<!--en:e396d7cc-->
::: {.slide title="Étapes 1 et 2 : standardisation et imputation par la moyenne"}

<!--en:e60639a6-->
[Prétraitement sans fuite de données]{.kicker}

<!--en:66f52119-->
- **Mise à l'échelle à variance unité :** standardiser chaque caractéristique numérique à moyenne nulle et variance unité place tous les poids $w_j$ sur un pied d'égalité vis-à-vis de $\frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$.

<!--en:6ad23529-->
- **Imputer par zéro équivaut à imputer par la moyenne :** après standardisation par $\hat{\mu}_j, \hat{s}_j$, remplacer les entrées manquantes (`fillna(0)`) impute exactement la moyenne du jeu d'entraînement sans fuite de données.

<!--en:ab0607e1-->
::: {.slide title="Étapes 3 et 4 : encodage one-hot avec colonne de valeur manquante"}

<!--en:e60639a6-2-->
[Prétraitement sans fuite de données]{.kicker}

<!--en:a52d5912-->
- **Préserver les `NaN` informatifs :** `pd.get_dummies(df, dummy_na=True)` crée des colonnes indicatrices binaires pour chaque catégorie observée ainsi qu'une colonne explicite `_nan` (p. ex. `PoolQC_nan = 1` pour les maisons sans piscine).

<!--en:728baa2e-->
- **Alignement du vocabulaire (`reindex`) :** toute catégorie du jeu de test jamais vue dans `train` est écartée, et toute catégorie de `train` absente de `test` est remplie par $0$ (`reindex(columns=train_cols, fill_value=0)`).

<!--en:7361cd56-->
::: {.slide title="Le pipeline complet de prétraitement sans fuite"}

<!--en:99e67f6c-->
[Code de prétraitement]{.kicker}

<!--en:0a7f1905-->
Les quatre étapes s'ajustent exclusivement sur `train` et transforment `*others` (`val` ou `test`) à l'identique, développant $79$ attributs bruts en $345$ caractéristiques `float32` :

<!--en:f09674d1-->
::: {.slide title="Centrage de la cible dans KaggleHouse"}

<!--en:ce8b981a-->
[Normalisation de la cible]{.kicker}

<!--en:6aed2a05-->
- **Pourquoi centrer $\log y \approx 12.02$ ?** Un réseau nouvellement initialisé produit des sorties proches de $0$. Si les cibles se situent autour de $12.02$, la MSE initiale vaut $12^2 = 144$, gaspillant les premières époques à décaler le biais de sortie.

<!--en:e4b119f9-->
- **Cibles centrées ($y_i - \bar{y}_{\textrm{train}}$) :** retrancher `self.offset` fait démarrer la RMSE au pas 0 vers $\approx 0.40$ ; au moment de la prédiction, on rajoute `self.offset` avant `np.exp(pred + data.offset)`.

<!--en:980c3863-->
::: {.slide title="Validation croisée partagée à 5 plis sans fuite de données"}

<!--en:984980b5-->
[Protocole de sélection de modèles]{.kicker}

<!--en:7b09ca11-->
Avec seulement $1{,}460$ maisons étiquetées, un unique découpage de validation à $20\%$ ($292$ maisons) présente une erreur type d'un pli à l'autre de plusieurs centièmes en log-RMSE, supérieure à l'écart entre modèles concurrents.

<!--en:525a5238-->
- **Partition à 5 plis (`k_fold_data`) :** mélange et découpe une seule fois `raw_train` en $K = 5$ plis de $292$ maisons chacun.

<!--en:afc241b9-->
- **Prétraitement propre à chaque pli :** chaque pli instancie son propre `KaggleHouse(train_4_folds, val_1_fold)`, réajustant $\hat{\mu}, \hat{s}$, les colonnes indicatrices et `offset` uniquement sur ses $1{,}168$ maisons d'entraînement.

<!--en:91644d16-->
- **Plis partagés pour comparaison appariée :** évaluer chaque modèle candidat sur *exactement les 5 mêmes plis* annule le bruit d'échantillonnage des plis lorsqu'on calcule les différences deux à deux.

<!--en:d2db4767-->
::: {.slide title="Évaluer la référence de régression linéaire"}

<!--en:74421b4b-->
[Modèle de référence]{.kicker}

<!--en:53f34ce9-->
Avant de régler un MLP, on évalue `d2l.LinearRegression` sur les $5$ plis ($100$ époques, taille du lot $64$, taux d'apprentissage $\eta = 0.02$, en moyennant les $5$ dernières époques pour lisser le bruit de SGD) :

<!--en:58669af3-->
- **Performances de référence :** atteint $\sim 0.11$ de log-RMSE d'entraînement et **$\sim 0.15$ de log-RMSE de validation** ($\sim 15\%$ d'erreur typique sur le prix), avec des plis individuels allant de $\sim 0.12$ à $\sim 0.19$ (en raison de quelques grandes demeures atypiques dans un pli).

<!--en:f385900e-->
::: {.slide title="Construire HouseMLP : 64 unités ReLU avec décroissance des poids"}

<!--en:8cdff7d2-->
[Architecture de MLP régularisé]{.kicker}

<!--en:aebf22db-->
`HouseMLP` ($345 \to 64 \to 1$, $\sim 22{,}200$ paramètres) : initialisation de He, décroissance des poids appliquée aux poids uniquement :

<!--en:8a9eaca4-->
::: {.slide title="Validation croisée de la décroissance des poids : la courbe en U"}

<!--en:cb824272-->
[Balayage d'hyperparamètres]{.kicker}

<!--en:a3775e69-->
- Le balayage de `wd` sur $\{0.001, \ldots, 0.3\}$ à travers les $5$ plis partagés trace une courbe en U classique :

<!--en:27e0649d-->
- **Sous-régularisé (`wd = 0.001`) :** surapprend sur les $1{,}168$ maisons d'entraînement (RMSE d'entraînement $\sim 0.09$), repoussant la RMSE de validation vers $\sim 0.15$–$0.18$, sans faire mieux que la régression linéaire.

<!--en:eeeacf0d-->
- **Zone optimale (`wd = 0.03` ou `0.1`) :** contraint la norme des poids et abaisse la RMSE de validation à **$\sim 0.13$–$0.15$**, battant la référence linéaire.

<!--en:1316d320-->
- **Sur-régularisé (`wd = 0.3`) :** comprime trop fortement les poids, provoquant un sous-apprentissage en entraînement comme en validation ($\sim 0.17$).

<!--en:576b81ad-->
::: {.slide title="Validation croisée de la décroissance des poids (suite)"}

<!--en:58e1e3ed-->
[Résultats affichés du balayage]{.kicker}

<!--en:c349da10-->
Pour chaque valeur de décroissance des poids : RMSE moyenne d'entraînement et de validation sur les $5$ plis, ainsi que l'étendue de la RMSE de validation pli par pli :

<!--en:f391de69-->
::: {.slide title="Comparaison appariée pli par pli face à la référence linéaire"}

<!--en:db51a481-->
[Vérification statistique]{.kicker}

<!--en:b9aa2924-->
Comme les deux modèles ont été évalués exactement sur les $5$ mêmes plis, on peut examiner la différence appariée $\textrm{RMSE}_{\textrm{MLP}} - \textrm{RMSE}_{\textrm{linear}}$ sur chaque pli :

<!--en:97193fd9-->
- **Réduction de variance par appariement :** bien que la RMSE de validation varie de $\pm 0.04$ d'un pli à l'autre (selon le pli qui met de côté des ventes de luxe atypiques), la différence appariée penche en faveur du MLP régularisé sur presque chaque pli, abaissant la RMSE moyenne de validation de $\sim 0.006$–$0.014$.

<!--en:10a37373-->
- **Confrontation à la réalité tabulaire :** si le MLP régularisé à 64 unités bat la régression linéaire de $\sim 0.01$ de log-RMSE en moyenne, les arbres de décision dopés par gradient (XGBoost / LightGBM) demeurent de rudes concurrents sur données tabulaires hétérogènes (voir les exercices).

<!--en:9cdc40e4-->
::: {.slide title="Réentraîner sur les 1460 maisons et écrire submission.csv"}

<!--en:b4b68a78-->
[Pipeline final de soumission]{.kicker}

<!--en:224293f9-->
Une fois que la validation croisée à 5 plis a retenu la meilleure décroissance des poids `best`, on ajuste un nouveau préprocesseur `KaggleHouse(raw_train, raw_test)` et l'on réentraîne `HouseMLP` sur **l'ensemble des $1{,}460$ maisons étiquetées** pendant $100$ époques :

<!--en:0b4e2d0f-->
- **Décentrage et passage à l'exponentielle :** rajouter `data.offset` aux log-prix centrés prédits puis appliquer `np.exp(...)` reconvertit les prédictions logarithmiques en dollars pour `submission.csv`.

<!--en:6fd28289-->
::: {.slide title="Vérification des acquis : fuite de données, log-RMSE et biais de sélection"}

<!--en:ffcb46a8-->
[Vérification]{.kicker}

<!--en:2859bf3b-->
Vérifier la maîtrise de la modélisation tabulaire de bout en bout :

<!--en:2f8f67a5-->
1. **Nature relative de la log-RMSE :** la maison A se vend $\$100{,}000$ et est prédite à $\$125{,}000$ ; la maison B se vend $\$400{,}000$ et est prédite à $\$500{,}000$. Comparer leurs erreurs quadratiques en dollars et leurs erreurs quadratiques sur les log-prix.

<!--en:7d9a3d92-->
2. **Bogue subtil de fuite de données :** lorsque `preprocess(raw_train)` est exécuté une seule fois sur l'ensemble des $1{,}460$ lignes *avant* le découpage en $5$ plis de validation croisée, quelles sont les deux statistiques qui fuient du pli de validation vers l'entraînement ?

<!--en:6aa8cfd3-->
3. **Malédiction du vainqueur en sélection de modèles :** lorsqu'on retient la plus petite RMSE de validation parmi $M$ candidats d'hyperparamètres sur les 5 plis, ce score gagnant est-il un estimateur sans biais de la RMSE sur le jeu de test ?

<!--en:557b98b6-->
**Réponses :**

<!--en:775ee339-->
1. **Erreur logarithmique identique :** les erreurs quadratiques en dollars diffèrent d'un facteur $16\times$ ($\$25\textrm{k}^2$ contre $\$100\textrm{k}^2$), mais les deux présentent le même rapport $\hat{y}/y = 1.25$, donnant exactement la même erreur quadratique logarithmique $(\log 1.25)^2 \approx 0.223^2 \approx 0.050$.

<!--en:d9ab4df1-->
2. **Statistiques divulguées :** les moyennes et écarts-types des caractéristiques du pli de validation ($\hat{\mu}_j, \hat{s}_j$ servant à la standardisation et à l'imputation par la moyenne) ainsi que le vocabulaire des catégories fuient dans chaque pli d'entraînement.

<!--en:c8a33cbd-->
3. **Biais de sélection vers le bas :** non : $\mathbb{E}[\min_{m=1\dots M} \hat{R}_m] \le \min_m \mathbb{E}[\hat{R}_m]$. Avec $M = 6$ candidats sur $5$ plis, le biais optimiste est minime, mais sur des centaines d'essais d'hyperparamètres un jeu de test distinct mis de côté est indispensable.

<!--en:998426d4-->
::: {.slide title="Résumé : pipeline tabulaire de bout en bout sur Kaggle"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:1d474969-->
| Étape du pipeline | Choix d'implémentation | Justification mathématique et statistique | Écueil évité |

<!--en:a5818245-->
| **Métrique et cible** | Prédire $z_i = \log y_i - \bar{z}_{\textrm{train}}$ sous MSE | $\sqrt{\textrm{MSE}(\log y, \log \hat{y})} = \textrm{log-RMSE}$ ($\approx \%$ d'erreur) | La MSE en dollars surpondère les villas ; $\log y \approx 12$ non centré ralentit l'époque 1 |

<!--en:3f645e4b-->
| **Hygiène des types** | Supprimer `Id` ; convertir `MSSubClass` en `str` | Les identifiants de lignes sont arbitraires ; les codes numériques sont nominaux | Évite de mémoriser l'ordre des lignes ou de traiter le code duplex $90 = 4.5 \times 20$ |

<!--en:392784c1-->
| **Mise à l'échelle numérique** | $x_{ij} \leftarrow (x_{ij} - \hat{\mu}_{\textrm{train}}) / \hat{s}_{\textrm{train}}$, puis `fillna(0)` | Égalise les échelles pour la SGD et la pénalité $\ell_2$ ; $0 =$ moyenne d'entraînement | Calculer $\hat{\mu}, \hat{s}$ sur toute la table divulgue la loi de validation ou de test |

<!--en:a15be92c-->
| **Catégorielles** | `get_dummies(dummy_na=True)` + `reindex` | Indicatrice binaire par catégorie + colonne explicite `_nan` ($345$ colonnes) | Préserve les absences informatives (p. ex. `PoolQC = NaN` signifie sans piscine) |

<!--en:30d66bd0-->
| **Sélection de modèles** | Validation croisée à 5 plis partagés (`k_fold`) | Moyenne $5$ découpages de validation ($292$ maisons chacun) ; écarts appariés | Un seul pli de $292$ maisons fluctue de plusieurs centièmes ; le MLP non régularisé surapprend ($0.16$) |

<!--en:390074be-->
| **Soumission** | Réentraîner avec `wd = best` sur les $1{,}460$ maisons | $\hat{y} = \exp(\hat{z} + \bar{z}_{\textrm{train}})$ restaure l'échelle en dollars | L'erreur d'entraînement du modèle réentraîné n'est pas une estimation valide de généralisation |
