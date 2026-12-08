<!--en:b65ff061-->
# Prétraitement des données

<!--en:ac629468-->
Jusqu'à présent, nous avons travaillé avec des données synthétiques qui arrivaient sous forme de tenseurs prêts à l'emploi, dotés exactement de la forme et du type de données demandés. Pour appliquer l'apprentissage profond en conditions réelles, nous devons cependant extraire des données désordonnées stockées dans des formats de fichiers arbitraires et les prétraiter afin d'obtenir des tenseurs numériques propres. Transformer une table brute d'enregistrements en tenseurs prêts pour un modèle exige davantage de discernement statistique que le modeste terme de *prétraitement* ne le laisse entendre.

<!--en:ce41a30d-->
Considérons notre exemple fil conducteur pour cette section : une petite table de dix ventes de maisons individuelles consignant le nombre de pièces (`NumRooms`), le matériau de toiture (`RoofType`), la surface habitable en pieds carrés (`Area`) et le prix de vente en dollars (`Price`). Aussi modeste soit-elle, cette table présente les trois obstacles qui empêchent d'injecter directement des données tabulaires brutes dans un réseau de neurones :

<!--en:aff6de83-->
1. **Valeurs manquantes :** le nombre de pièces manque pour trois des dix maisons, et le type de toiture manque pour quatre d'entre elles.

<!--en:c8d5ad2d-->
2. **Champs textuels catégoriels :** le type de toiture est enregistré sous forme de mot (`Slate` ou `Tile`), alors que les réseaux de neurones calculent exclusivement sur des nombres.

<!--en:aee723ce-->
3. **Échelles incommensurables :** la surface habitable en pieds carrés est numériquement environ $500$ fois plus grande que le nombre de pièces.

<!--en:466b0b25-->
Chaque obstacle impose un choix statistique : écarter les lignes incomplètes jetterait l'essentiel de la table, encoder des types de toiture non ordonnés par `0, 1, 2` inventerait un ordre fictif, et laisser la surface non mise à l'échelle lui permettrait de dominer les distances et les gradients. La bibliothèque [pandas](https://pandas.pydata.org/) :cite:`McKinney.2010` est l'outil standard de Python pour les données tabulaires ; nous parcourons ci-dessous le pipeline de prétraitement de la :numref:`fig_pandas_pipeline`, qui mène d'un fichier CSV brut à des tenseurs de caractéristiques et de cibles en `float32`.

<!--en:d1256220-->
![D'un fichier aux tenseurs. `read_csv` charge le fichier texte dans un DataFrame comportant des lacunes et des colonnes textuelles ; l'imputation, l'encodage et la mise à l'échelle transforment chaque élément en nombre ; `to_numpy` transmet le résultat au framework sous forme des tenseurs `X` et `y`.](../img/pandas-pipeline.svg)

<!--en:0bec74d9-->
Nous commençons par importer `pandas` sous son alias habituel `pd`, le module `os` de Python pour la gestion des chemins de fichiers, ainsi que notre framework d'apprentissage profond (nécessaire à l'étape finale lors de la conversion de la table nettoyée en tenseurs).

<!--en:40c8182f-->
Comme à la section précédente, le module de tableaux de MXNet est importé sous le nom `mnp` afin que `np` continue de désigner le NumPy standard.

<!--en:6377cb64-->
## Chargement et inspection

<!--en:8de79155-->
### Fichiers CSV

<!--en:85dceda1-->
Les fichiers à *valeurs séparées par des virgules* (CSV) stockent des données tabulaires en texte brut, avec les en-têtes de colonnes sur la première ligne et un enregistrement délimité par des virgules par ligne suivante. Nous écrivons notre jeu de données de dix maisons dans `../data/house_tiny.csv`, où des champs vides entre deux virgules consécutives (comme `,Tile,2100,290000`) indiquent des valeurs non relevées :

<!--en:ac8cad5e-->
L'appel à `pd.read_csv` analyse le fichier pour construire un *DataFrame* pandas, table bidimensionnelle de colonnes nommées et typées dotée d'un index de lignes ($0$ à $9$) dans la marge de gauche :

<!--en:1a5030b3-->
Remarquez que `pandas` a automatiquement remplacé chaque champ vide (ainsi que les jetons standard tels que `NA`) par `NaN` (not a number, « pas un nombre »), sa valeur sentinelle signalant une *valeur manquante*.

<!--en:e795d840-->
### Types de données et résumés statistiques

<!--en:10599656-->
Avant de modifier un jeu de données nouvellement chargé, inspectez son nombre de lignes et de colonnes, ses entrées non manquantes et ses types inférés à l'aide de `data.info()` :

<!--en:a16d9825-->
Sur les $10$ lignes, `Area` et `Price` sont complètes (`int64`), `NumRooms` comporte $7$ entrées observées (`float64`) et `RoofType` en comporte $6$ (`str`, ou `object` dans les versions plus anciennes de pandas). Notez que `NumRooms` compte un nombre entier de pièces mais a été promue en `float64` : selon la norme IEEE 754, `NaN` est un motif binaire à virgule flottante, si bien que les tableaux d'entiers standard ne peuvent pas représenter des entrées manquantes.

<!--en:d878a275-->
Pour les colonnes numériques, `data.describe()` indique l'effectif, la moyenne, l'écart-type empirique (`std`), le minimum, les quartiles et le maximum sur les entrées observées :

<!--en:4962ecbc-->
`NumRooms` varie de $2$ à $5$ (moyenne $3.29$), tandis que `Area` s'étend de $850$ à $2{,}600$ pieds carrés (moyenne $1{,}654$) et `Price` de $\$127{,}500$ à $\$375{,}000$.

<!--en:d133bad8-->
### Séparation des entrées et des cibles

<!--en:23501e3d-->
En apprentissage supervisé, nous prédisons une colonne *cible* (ou *étiquette*) désignée, ici `Price`, à partir des colonnes d'*entrée*, ou *caractéristiques*, restantes (`NumRooms`, `RoofType`, `Area`). Séparer d'emblée les caractéristiques de la cible évite que les transformations ultérieures des caractéristiques ne modifient la cible ou n'en laissent fuiter de l'information. Par découpage positionnel indexé à partir de $0$ via `.iloc`, `data.iloc[:, :3]` sélectionne les trois premières colonnes et `data.iloc[:, 3]` sélectionne la quatrième :

<!--en:f2898d23-->
Le découpage positionnel est concis, mais dans des pipelines en production, une colonne CSV insérée ou réordonnée amènerait `data.iloc[:, 3]` à récupérer silencieusement la mauvaise cible ; sélectionner par nom (`targets = data['Price']` et `inputs = data.drop(columns='Price')`) écarte ce risque (exercice 1).

<!--en:6f99219b-->
## Nettoyage et encodage

<!--en:5e41f017-->
### Valeurs manquantes

<!--en:bfbfb570-->
Les valeurs manquantes surviennent fréquemment lorsque des capteurs décrochent, que des répondants sautent des questions d'enquête ou que des archives historiques n'ont pas été renseignées. Enchaîner `.isna()` et `.sum()` compte les entrées manquantes de chaque colonne (`True` compte pour $1$) :

<!--en:46ff9ca1-->
Trois stratégies sont classiques, chacune présentant un compromis statistique distinct (:numref:`fig_pandas_missing`) :

<!--en:1512aa37-->
* **La suppression** écarte chaque ligne (ou colonne) contenant une valeur manquante. Elle est immédiate à mettre en œuvre, mais sacrifie des données et biaise l'échantillon restant dès que les valeurs ne manquent pas de façon complètement aléatoire (par exemple si les studios omettent de manière disproportionnée le nombre de pièces).

<!--en:b41df4a5-->
* **L'imputation** remplace chaque `NaN` par une estimation telle que la moyenne ou la médiane de la colonne, préservant chaque ligne au prix d'approximations qui réduisent la dispersion apparente de la colonne.

<!--en:34d313dd-->
* **Les indicateurs d'absence** associent à l'imputation une colonne binaire ($0/1$) supplémentaire indiquant *si* chaque entrée était initialement manquante, ce qui permet au modèle d'exploiter un caractère informatif de l'absence (par exemple si les nombres de pièces non déclarés concernent surtout des propriétés de prestige) au prix d'une caractéristique supplémentaire par colonne imputée.

<!--en:31a6c28a-->
![Trois traitements d'un nombre de pièces manquant sur les quatre premières lignes de `NumRooms`. La suppression écarte la ligne. L'imputation remplace la lacune par la moyenne des sept valeurs observées, $23/7 \approx 3.29$. Un indicateur d'absence inscrit cette même moyenne et ajoute une colonne qui garde la trace de l'emplacement de la lacune.](../img/pandas-missing.svg)

<!--en:39da6f9d-->
Sur notre table de dix maisons, la suppression de lignes (`inputs.dropna()`) ne laisse que très peu de données :

<!--en:da798ae3-->
L'élimination des lignes incomplètes écarte $6$ de nos $10$ maisons ($60\%$ du jeu de données) ; nous recourons donc à l'imputation. L'appel `inputs.fillna(inputs.mean(numeric_only=True))` remplace chaque `NaN` numérique par la moyenne des entrées observées de cette colonne (la médiane est préférable lorsque des valeurs aberrantes asymétrisent la moyenne), tout en laissant la colonne textuelle `RoofType` pour l'étape catégorielle suivante :

<!--en:70c74629-->
Les lignes $1$, $4$ et $8$ contiennent désormais $23/7 \approx 3.285714$, soit la moyenne des sept nombres de pièces observés. Aucune maison réelle ne possède $3.29$ pièces : la moyenne imputée sert de valeur de remplacement statistiquement neutre.

<!--en:787d4116-->
### Caractéristiques catégorielles

<!--en:8bb77bde-->
En comptant les entrées manquantes comme un état distinct, `RoofType` relève de trois catégories non ordonnées : `Slate`, `Tile` ou `NaN`. Attribuer de simples codes entiers tels que $\textrm{Slate} = 0$, $\textrm{Tile} = 1$ et $\textrm{missing} = 2$ forcerait toute combinaison linéaire des caractéristiques à traiter `Tile` comme située à mi-chemin entre `Slate` et un toit non renseigné, imposant une métrique et un ordre artificiels.

<!--en:8b5673cf-->
L'*encodage disjonctif complet* (one-hot encoding, ou *encodage par variables indicatrices*) évite ce piège en remplaçant une colonne à $k$ catégories par $k$ colonnes indicatrices binaires ($0/1$), en plaçant l'élément de la catégorie active à $1.0$ et les $k - 1$ autres éléments à $0.0$. Dans `pandas`, `pd.get_dummies` encode toutes les colonnes de chaînes ou catégorielles tout en laissant intactes les colonnes numériques ; `dummy_na=True` ajoute un indicateur d'absence explicite `RoofType_nan`, et `dtype=float` stocke des flottants $0.0/1.0$ plutôt que des booléens :

<!--en:cc29cb56-->
Dans chaque ligne, la somme de `RoofType_Slate`, `RoofType_Tile` et `RoofType_nan` vaut $1.0$ (ce qui rend une colonne redondante en présence d'un terme de biais ; de même, une colonne à deux états sans valeur manquante n'a besoin que d'un seul indicateur $0/1$). L'encodage one-hot convient à un nombre modeste de catégories, tandis que les colonnes comptant des dizaines de milliers de catégories (comme les codes postaux, les identifiants d'utilisateurs ou les mots d'un vocabulaire) sont plutôt projetées vers des *plongements* (embeddings) apprenables compacts (:numref:`sec_rnn`).

<!--en:17fe6280-->
## Mise à l'échelle et conversion

<!--en:06d1b556-->
### Standardisation

<!--en:93ec79f7-->
Bien que chaque colonne de `inputs` soit désormais numérique, `NumRooms` et `Area` vivent sur des échelles de mesure incompatibles : en unités brutes, un écart de $2$ pièces est numériquement plus petit que $3$ pieds carrés. Non mise à l'échelle, la surface dominerait les distances euclidiennes et les pénalités sur les poids ; en outre, comme nous le verrons à la :numref:`sec_linear_scratch` et au :numref:`chap_optimization`, des écarts d'échelle de plusieurs ordres de grandeur étirent la surface de perte en vallées étroites qui ralentissent la descente de gradient.

<!--en:bae88d00-->
La *standardisation*, ou *normalisation en score z*, place les caractéristiques continues sur une échelle commune en transformant chaque élément $x$ selon

<!--en:91bd0bce-->
où $\mu$ désigne la moyenne empirique de la colonne et $\sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$ son écart-type empirique (le dénominateur $n - 1$ de Bessel est établi à la :numref:`sec_prob`). Chaque colonne standardisée possède une moyenne $0$ et un écart-type $1$, mesurant les observations en écarts-types sans dimension, que la surface ait été relevée en pieds carrés ou en mètres carrés. Comme nos indicateurs one-hot appartiennent déjà à $\{0, 1\}$, nous ne standardisons que `['NumRooms', 'Area']` :

<!--en:6aa7ee4b-->
La ligne $6$ ($5$ pièces, $2{,}600$ pieds carrés) vaut désormais $(1.89, 1.70)$, soit environ $1.7$ à $1.9$ écart-type au-dessus de la moyenne sur les deux dimensions, tandis que les trois nombres de pièces imputés par la moyenne aux lignes $1$, $4$ et $8$ valent $0.0$. Remarquez l'effet secondaire illustré dans la :numref:`fig_pandas_imputation_spread` : placer trois lignes imputées en $\mu$ n'ajoute rien au numérateur de $\sigma$ tout en faisant passer $n$ de $7$ à $10$, ce qui réduit l'écart-type du nombre de pièces de $1.11$ à $0.91$ et gonfle les scores $z$ observés (de $1.54$ à $1.89$ à la ligne $6$).

<!--en:4b779329-->
![Le nombre de pièces avant et après imputation par la moyenne. Les trois valeurs imputées (en orange) tombent toutes sur la moyenne $\mu$ des sept valeurs observées, de sorte que la colonne est moins dispersée que les données dont elle provient : son écart-type passe de $1.11$ à $0.91$.](../img/pandas-imputation-spread.svg)

<!--en:d1b9fb70-->
Une règle méthodologique est primordiale chaque fois qu'un jeu de données est partagé en un *ensemble d'entraînement* et un *ensemble de test* : **toutes les statistiques de prétraitement, y compris les moyennes ou médianes d'imputation, les vocabulaires de catégories et les paramètres $(\mu, \sigma)$ de standardisation, doivent être ajustées exclusivement sur l'ensemble d'entraînement** puis appliquées telles quelles à l'ensemble de test (:numref:`fig_pandas_leakage`). Ajuster ces statistiques sur le jeu de données combiné fait fuiter de l'information de la partition de test mise de côté vers l'entraînement (*fuite de données*, ou data leakage) et gonfle artificiellement les scores de test ; nous appliquons rigoureusement cette règle sur un banc d'essai immobilier complet à la :numref:`sec_kaggle_house` (voir aussi l'exercice 4).

<!--en:ade36895-->
![L'ordre entre ajustement et découpage. (a) Des statistiques ajustées sur toutes les lignes ont déjà vu l'ensemble de test, si bien que le score de test ressort trop optimiste. (b) Des statistiques ajustées uniquement sur la partition d'entraînement sont appliquées sans modification aux deux partitions, et l'ensemble de test demeure inédit.](../img/pandas-leakage-split.svg)

<!--en:086d9872-->
### Conversion en tenseurs

<!--en:8ece07d9-->
Enfin, `.to_numpy(dtype='float32')` extrait les colonnes nettoyées sous forme de tableaux NumPy contigus en virgule flottante sur 32 bits (en abaissant la précision depuis le type `float64` par défaut de pandas), prêts pour le constructeur de tenseurs de notre framework (:numref:`sec_ndarray`) :

<!--en:d59833f0-->
La matrice de caractéristiques `X` a la forme `(10, 5)` ($10$ maisons fois $2$ caractéristiques numériques standardisées plus $3$ indicateurs de type de toiture) et le vecteur cible `y` a la forme `(10,)`, tous deux en `float32`. Les pipelines de production joignent souvent plusieurs tables relationnelles et filtrent les enregistrements corrompus ou les codes sentinelles (tels que `-9999` pour une coordonnée inconnue) avant d'atteindre cette étape ; une fois assemblées en une matrice de design $\mathbf{X}$, les données alimentent les opérations d'algèbre linéaire de la section suivante.

<!--en:30ac03ff-->
## Résumé

<!--en:ce69806d-->
Les jeux de données tabulaires réels comportent presque toujours des valeurs manquantes, des champs textuels catégoriels et des colonnes numériques mesurées à des échelles radicalement différentes, alors que les réseaux de neurones exigent des tenseurs `float32` propres. À l'aide de `pandas`, nous chargeons des fichiers CSV dans un DataFrame avec `read_csv`, inspectons les types des colonnes, le nombre de valeurs manquantes et la distribution des valeurs avec `info()` et `describe()`, et séparons dès le départ la colonne cible des caractéristiques d'entrée. Les valeurs manquantes peuvent être traitées par suppression, par imputation (par exemple en comblant les lacunes numériques avec la moyenne ou la médiane de l'ensemble d'entraînement) ou par des colonnes indicatrices d'absence. Les colonnes catégorielles non ordonnées sont converties en colonnes indicatrices binaires ($0/1$) par encodage one-hot (`get_dummies`) afin d'éviter de fabriquer un ordre numérique artificiel, et les colonnes numériques continues sont standardisées à moyenne nulle et variance unité ($x \mapsto (x - \mu)/\sigma$) à l'aide de statistiques calculées uniquement sur la partition d'entraînement. Enfin, `.to_numpy(dtype='float32')` relie directement le DataFrame nettoyé aux tenseurs des frameworks d'apprentissage profond.

<!--en:2294243a-->
## Exercices

<!--en:9dff5489-->
1. [code] **Sélectionner des colonnes par nom plutôt que par position.** Dans cette section, nous avons séparé `data` en caractéristiques et en cibles par position entière à l'aide de `data.iloc[:, :3]` et `data.iloc[:, 3]`. Supposons qu'une version mise à jour de `house_tiny.csv` insère une nouvelle colonne `YearBuilt` entre `Area` et `Price`.
    1. Que placeront respectivement les découpages positionnels `data.iloc[:, :3]` et `data.iloc[:, 3]` dans `inputs` et `targets` sur le fichier mis à jour ? Une ligne de code ultérieure de cette section lèvera-t-elle une exception, ou le pipeline entraînera-t-il silencieusement un modèle à prédire la mauvaise cible ?
    1. Réécrivez la séparation caractéristiques/cible à l'aide des noms de colonnes (par exemple via `data['Price']` et `data.drop(...)`) afin que `targets` extraie toujours `Price` et que `inputs` conserve toutes les autres colonnes, indépendamment de l'ordre des colonnes ou de l'ajout de nouvelles caractéristiques. Consultez le guide utilisateur de pandas consacré à [l'indexation et la sélection de données](https://pandas.pydata.org/docs/user_guide/indexing.html) pour plus de précisions.

<!--en:cf8fb6ba-->
1. [code] **Comparer des stratégies d'imputation.** Imputez les entrées manquantes de `NumRooms` selon trois schémas différents : (i) imputation par la moyenne, (ii) imputation par la médiane et (iii) imputation par la moyenne complétée d'une colonne indicatrice binaire `NumRooms_isna`.
    1. Pour l'imputation par la moyenne comme pour l'imputation par la médiane, calculez la moyenne empirique et l'écart-type empirique de la colonne `NumRooms` complétée, comparez-les à la moyenne et à l'écart-type des $7$ valeurs initialement observées, et expliquez pourquoi l'écart-type évolue dans ce sens.
    1. Supposons que, dans un jeu de données immobilier plus vaste, `NumRooms` ne soit pas renseignée principalement pour des demeures de luxe. Quel nombre de pièces le modèle voit-il pour ces demeures avec la seule imputation par la moyenne ? Expliquez comment un modèle linéaire (qui prédit le prix comme une somme pondérée des colonnes d'entrée plus un biais) peut exploiter la colonne indicatrice supplémentaire `NumRooms_isna` pour compenser cette sous-estimation systématique.
    1. Énoncez clairement quelle hypothèse statistique chacun des trois traitements (suppression, imputation par la moyenne seule et imputation avec indicateur) formule sur le mécanisme à l'origine des valeurs manquantes.

    *Adapté de Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), exercice 2.*

<!--en:ff4bddec-->
1. **Caractéristiques catégorielles à forte cardinalité.** L'encodage one-hot développe une colonne catégorielle comportant $k$ catégories distinctes en $k$ colonnes binaires (ou $k + 1$ avec `dummy_na=True`).
    1. Supposons qu'une table de $n = 10^6$ logements contienne une colonne `ZipCode` comportant $k = 10^4$ codes postaux distincts et aucune valeur manquante. Calculez combien de gigaoctets la matrice encodée en one-hot occupe si elle est stockée sous forme dense en virgule flottante sur 64 bits (`float64`), et indiquez quelle fraction de ses éléments est non nulle.
    1. Supposons que la table comporte également une colonne `ListingID` contenant une chaîne d'identifiant unique pour chaque ligne. Comparez trois manières possibles de traiter `ListingID` : (i) l'encodage one-hot, (ii) l'association de chaque identifiant à un vecteur de plongement apprenable et (iii) la suppression pure et simple de la colonne. Dans chacun des cas, que peut apprendre un modèle à partir de `ListingID` qui se généralise à une maison nouvellement mise en vente dont le `ListingID` n'est jamais apparu dans l'ensemble d'entraînement ? Quel traitement devez-vous retenir ?

    *Adapté de Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), exercice 3.*

<!--en:25e0610d-->
1. [code] **Quantifier la fuite de données.** Dans le texte principal, nous avons imputé les entrées manquantes de `NumRooms` et standardisé `NumRooms` et `Area` à l'aide de la moyenne empirique et de l'écart-type empirique calculés sur l'ensemble des $10$ lignes. Partagez maintenant `data` en un ensemble d'entraînement composé des $8$ premières lignes (`data.iloc[:8]`) et un ensemble de test composé des $2$ dernières lignes (`data.iloc[8:]`).
    1. Relancez le pipeline de prétraitement de sorte que la moyenne d'imputation et les paramètres de standardisation ($\mu$ et $\sigma$) soient calculés *exclusivement sur les $8$ lignes d'entraînement*, puis appliquez ces paramètres d'entraînement inchangés pour imputer et standardiser à la fois la partition d'entraînement et la partition de test. Comparez les lignes de test standardisées obtenues avec les valeurs calculées lorsque $\mu$ et $\sigma$ provenaient des $10$ lignes.
    1. Expliquez précisément quelle information concernant les maisons de test mises de côté a fuité dans les caractéristiques d'entraînement avec la recette appliquée à la table entière.
    1. Supposons qu'une caractéristique catégorielle ou numérique prenne une valeur constante sur toutes les lignes d'entraînement (de sorte que son écart-type d'entraînement vaut $\sigma = 0$), mais varie sur les lignes de test. Que produit la formule de standardisation ajustée sur l'entraînement $(x - \mu)/\sigma$ sur les partitions d'entraînement et de test, et comment un pipeline de prétraitement robuste doit-il gérer les caractéristiques de variance nulle ?

<!--en:c257ee4f-->
[Discussions](https://d2l.discourse.group/t/28)

<!--en:57ef34d9-->
[Discussions](https://d2l.discourse.group/t/29)

<!--en:0803c89b-->
[Discussions](https://d2l.discourse.group/t/195)

<!--en:f86cdb85-->
[Discussions](https://d2l.discourse.group/t/17967)

<!--en:c5c7fd28-->
Des données tabulaires brutes aux tenseurs propres<br>**inspection du schéma · mécanismes de données manquantes · encodage one-hot · standardisation en score z · fuite de données**

<!--en:23c7040f-->
::: {.slide title="Pourquoi des données tabulaires brutes ne peuvent pas entrer directement dans un réseau de neurones"}

<!--en:28312297-->
[Le pipeline de prétraitement]{.kicker}

<!--en:50bae54b-->
- **Types hétérogènes et lacunes :** les fichiers CSV réels mêlent des colonnes numériques (`int64`, `float64`), des chaînes catégorielles libres (`"Slate"`, `"Tile"`) et des entrées `NaN` non relevées, alors que les noyaux tensoriels exigent des tampons denses et homogènes en virgule flottante.

<!--en:c02a3a12-->
- **Échelles incommensurables :** dans le jeu de données immobilier, `Area` ($\sim 10^3\text{ sq ft}$) est environ $500\times$ plus grande que `NumRooms` ($\sim 10^0$), ce qui fausse les distances et les gradients en l'absence de mise à l'échelle.

<!--en:914ad08b-->
- **Un jugement statistique, pas une simple formalité :** chaque choix de prétraitement (supprimer ou imputer les `NaN`, encodage entier ou one-hot, mise à l'échelle sur la table entière ou sur la partition d'entraînement) impose une hypothèse statistique explicite sur ce que le modèle aval peut apprendre.

<!--en:154cefe4-->
::: {.slide title="Ingérer des enregistrements CSV bruts dans un DataFrame" layout="tall-output"}

<!--en:3f392d64-->
[Chargement de données tabulaires]{.kicker}

<!--en:943e21a3-->
- **Stockage tabulaire en texte brut :** les fichiers CSV (valeurs séparées par des virgules) stockent un enregistrement par ligne avec des champs délimités par des virgules ; les champs vides entre virgules consécutives (p. ex. `,Tile,2100,290000`) indiquent des mesures non relevées.

<!--en:324be320-->
- **Analyse automatique des sentinelles :** `pd.read_csv` convertit le fichier texte en un `DataFrame` 2D à colonnes nommées et typées, et remplace les entrées vides par `NaN`.

<!--en:c90e1699-->
- **Jeu de données fil conducteur (`house_tiny.csv`) :** 10 ventes de maisons individuelles consignant `NumRooms`, `RoofType`, la surface `Area` (en pieds carrés) et le prix de vente `Price` (en dollars).

<!--en:e8ae1235-->
::: {.slide title="Auditer les types du schéma et les statistiques descriptives"}

<!--en:7722b2cd-->
[Inspection exploratoire]{.kicker}

<!--en:862ac963-->
- **`data.info()` révèle un effet IEEE 754 :** bien que le nombre de pièces soit entier, `NumRooms` est promue en `float64` car les tableaux d'entiers standard ne peuvent pas représenter le motif binaire flottant `NaN`.

<!--en:7125bf5b-->
| Colonne | Non nulles | Dtype | Rôle dans le prétraitement |

<!--en:39fc4178-->
| `NumRooms` | 7 / 10 | `float64` | Caractéristique continue (3 `NaN`) |

<!--en:07564b2a-->
| `RoofType` | 6 / 10 | `str` | Caractéristique catégorielle (4 `NaN`) |

<!--en:a7c3cb0d-->
| `Area` | 10 / 10 | `int64` | Caractéristique continue (complète) |

<!--en:ec418802-->
| `Price` | 10 / 10 | `int64` | Étiquette cible supervisée $y$ |

<!--en:a9351fa4-->
- **`data.describe()` met en évidence les écarts d'échelle** sur les entrées observées ($\bar{x}_{\text{Area}} = 1{,}654\text{ sq ft}$ contre $\bar{x}_{\text{Rooms}} = 3.29$) :

<!--en:f2899e05-->
::: {.slide title="Séparer d'abord les caractéristiques d'entrée (X) des étiquettes cibles (y)"}

<!--en:16837912-->
[Hygiène du pipeline]{.kicker}

<!--en:1be0cf1d-->
- **Isoler $y$ avant de transformer $X$ :** séparer les caractéristiques de la cible `Price` *avant* toute imputation ou mise à l'échelle afin qu'aucune statistique de la cible ne fuite dans $\mathbf{X}$.

<!--en:1f4bdf0a-->
- **Sélectionner par nom de colonne, non par position :** `data.drop(columns='Price')` résiste aux changements de schéma en amont qui briseraient `.iloc[:, :3]`.

<!--en:f6a66b75-->
::: {.slide title="Diagnostiquer les valeurs manquantes : pourquoi la suppression de lignes est risquée"}

<!--en:029aa6b8-->
[Données manquantes]{.kicker}

<!--en:42124db4-->
- **Compter les lacunes (`isna().sum()`) :** somme le masque booléen d'absence par colonne (`NumRooms` : 3 manquantes, `RoofType` : 4 manquantes).

<!--en:97a15f12-->
- **Pourquoi `dropna()` échoue en pratique :**
  1. **Destruction de l'échantillon :** supprimer les lignes incomplètes (`inputs.dropna()`) ne conserve que **4 maisons sur 10**, écartant $60\%$ du jeu de données.
  2. **Biais de sélection :** dès que les valeurs ne manquent *pas* de manière complètement aléatoire (p. ex. studios ou propriétés de prestige omettant plus souvent le nombre de pièces), la suppression de lignes biaise l'échantillon restant.

<!--en:1897840c-->
::: {.slide title="Imputation numérique et caractéristiques indicatrices d'absence" layout="tall-output"}

<!--en:4346bc26-->
[Stratégies d'imputation]{.kicker}

<!--en:6c7ea474-->
- **Imputation par la moyenne ou la médiane :** remplace les `NaN` numériques par $\mu_{\text{Rooms}} \approx 3.29$, mais concentrer les lignes imputées en $\mu$ réduit la dispersion empirique $\sigma$ ($1.11 \to 0.91$).

<!--en:c4fe4c52-->
- **Indicateur d'absence (`is_na`) :** ajouter un drapeau binaire $0/1$ permet aux poids linéaires de décaler les prédictions lorsque l'absence de mesure porte un signal (p. ex. propriétés de prestige).

<!--en:cb211df0-->
::: {.slide title="Encoder les caractéristiques catégorielles en vecteurs one-hot orthogonaux"}

<!--en:5d81bef2-->
[Représentation catégorielle]{.kicker}

<!--en:66855c8b-->
- **Pourquoi les identifiants entiers échouent sur des catégories non ordonnées :** attribuer $\textrm{Slate}=0, \textrm{Tile}=1, \textrm{missing}=2$ force toute couche linéaire $\mathbf{x}^\top \mathbf{w}$ à placer `Tile` à mi-chemin entre `Slate` et un toit non relevé, inventant un ordre et une distance métrique fictifs.

<!--en:09097672-->
- **Vecteurs de base one-hot dans $\mathbb{R}^K$ :** `pd.get_dummies(..., dummy_na=True, dtype=float)` développe $K$ catégories en $K$ colonnes orthogonales $0/1$ (y compris `RoofType_nan` comme canal dédié à l'absence), plaçant chaque catégorie à la même distance euclidienne $\sqrt{2}$.

<!--en:82d11788-->
::: {.slide title="La table one-hot développée et les limites de la forte cardinalité"}

<!--en:5d81bef2-2-->
[Représentation catégorielle]{.kicker}

<!--en:bbab1b72-->
- **Invariant de somme par ligne :** dans chaque ligne, `Slate + Tile + nan = 1.0`, plaçant les catégories aux sommets orthogonaux de $\mathbb{R}^K$.

<!--en:26c8db4b-->
- **Limite de forte cardinalité :** pour $K = 50{,}000$ codes postaux ou jetons, les vecteurs one-hot contiennent $99.99\%$ de zéros ; utiliser plutôt des **plongements** appris $\mathbf{E} \in \mathbb{R}^{K \times d}$ ($d \ll K$).

<!--en:50b159e5-->
::: {.slide title="La table one-hot développée (suite)"}

<!--en:78544ca5-->
[Encodage one-hot en code]{.kicker}

<!--en:812643a6-->
`pd.get_dummies` avec `dummy_na=True` attribue à chaque catégorie de `RoofType`, y compris `NaN`, sa propre colonne $0/1$ :

<!--en:eedb1bec-->
::: {.slide title="Mise à l'échelle des caractéristiques : pourquoi des unités brutes déforment l'optimisation"}

<!--en:0cbb6873-->
[Standardisation]{.kicker}

<!--en:d80d0a60-->
- **Incompatibilité d'unités :** en unités brutes, $\Delta\text{Area} = 3\text{ sq ft}$ écrase $\Delta\text{NumRooms} = 2\text{ rooms}$, faussant les distances euclidiennes, la pénalisation $L_2$ des poids et les gradients.

<!--en:416262fe-->
- **Vallées mal conditionnées :** un écart d'échelle d'un facteur $500\times$ allonge la hessienne de la perte $\nabla^2 \mathcal{L}$, forçant la descente de gradient à zigzaguer avec un taux d'apprentissage minuscule.

<!--en:8bdbd096-->
- **La standardisation en score z** centre chaque colonne continue à une **moyenne $0$** et une **variance unité ($1$)** :
  $$z_i = \frac{x_i - \mu}{\sigma}, \qquad \sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$$

<!--en:15459e60-->
::: {.slide title="Standardiser les caractéristiques continues tout en préservant les indicateurs binaires"}

<!--en:bb0c84a3-->
[Standardisation en code]{.kicker}

<!--en:fdf2f195-->
- **Mettre à l'échelle uniquement les caractéristiques continues :** on standardise `['NumRooms', 'Area']` tout en laissant les colonnes one-hot `RoofType_*` intactes dans $\{0.0, 1.0\}$ afin de préserver la sémantique binaire de présence ou d'absence.

<!--en:51435f5d-->
- **Interprétation des scores $z$ :** la ligne 6 (5 pièces, $2{,}600\text{ sq ft}$) correspond à $(+1.89, +1.70)$, ce qui montre que la maison se situe à $\approx 1.7\text{--}1.9\sigma$ au-dessus de la moyenne sur les deux dimensions.

<!--en:c9a33a59-->
- **Les entrées imputées valent $0$ :** les lignes 1, 4 et 8 ayant été remplies avec $\mu_{\text{Rooms}}$, leur nombre de pièces standardisé est identiquement égal à $0.0$.

<!--en:2fbd5b98-->
::: {.slide title="Standardiser les caractéristiques continues (suite)"}

<!--en:e7dff884-->
[La table standardisée]{.kicker}

<!--en:e427e2e3-->
`NumRooms` et `Area` contiennent désormais des scores $z$ ; les indicateurs `RoofType_*` conservent leurs valeurs $0/1$ :

<!--en:74bfef84-->
::: {.slide title="La règle d'or du prétraitement : ajuster sur l'entraînement, appliquer au test"}

<!--en:f4309661-->
[Invariant méthodologique]{.kicker}

<!--en:f153de7e-->
- **Comment survient la fuite :** calculer les moyennes d'imputation, les schémas de catégories ou $(\mu, \sigma)$ sur la table complète avant le découpage fait fuiter des statistiques de la distribution de test dans les caractéristiques d'entraînement.

<!--en:b2a0f2ac-->
- **Ajuster uniquement sur $\mathcal{D}_{\text{train}}$ :** figer $(\mu_{\text{train}}, \sigma_{\text{train}})$ et les appliquer sans modification à $\mathcal{D}_{\text{val}}$ et $\mathcal{D}_{\text{test}}$.

<!--en:e553fc66-->
- **Garde-fou contre la variance nulle :** si $\sigma_{\text{train}} = 0$, borner $\sigma \leftarrow \max(\sigma, \epsilon)$ afin d'éviter une division par zéro.

<!--en:8c492ec8-->
::: {.slide title="Vérification des acquis : repérer les fuites de données et les bogues d'encodage"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:ff3db804-->
Identifier le bogue statistique ou système dans chaque extrait de prétraitement :

<!--en:8ae1abc8-->
1. **Extrait A :** standardiser le DataFrame complet `df[num] = (df[num] - df[num].mean()) / df[num].std()`, puis séparer `train, test = df.iloc[:800], df.iloc[800:]`.

<!--en:f41ce3e3-->
2. **Extrait B :** encoder `Neighborhood` (`"Downtown"`, `"Suburb"`, `"Rural"`) par les entiers `0, 1, 2` avant d'alimenter un modèle de régression linéaire $\hat{y} = \mathbf{x}^\top \mathbf{w} + b$.

<!--en:ab960894-->
3. **Extrait C :** appeler `pd.get_dummies(train_df)` et `pd.get_dummies(test_df)` indépendamment lorsque `"Slate"` apparaît dans `train_df` mais jamais dans `test_df`.

<!--en:557b98b6-->
**Réponses :**

<!--en:357fefc8-->
1. **Fuite de données :** les lignes de test $800\ldots N$ ont influencé $\mu$ et $\sigma$. Calculer `mu, sigma` sur `train` uniquement, puis transformer `train` et `test` avec ces paramètres d'entraînement.

<!--en:449bb554-->
2. **Ordre métrique fictif :** un poids unique $w_{\text{neigh}}$ impose $\hat{y}(\text{Suburb}) - \hat{y}(\text{Downtown}) = \hat{y}(\text{Rural}) - \hat{y}(\text{Suburb})$. Utiliser plutôt un encodage one-hot.

<!--en:c6f50498-->
3. **Désaccord de dimension des caractéristiques :** la colonne `RoofType_Slate` manquera dans `test_df`, provoquant une incompatibilité de forme (ou un mauvais alignement des poids) lors du produit matriciel. Aligner les colonnes de `test_df` sur celles de `train_df`.

<!--en:ee7b98bb-->
::: {.slide title="Relier des DataFrames propres à des tenseurs float32 contigus"}

<!--en:c7e41231-->
[Conversion en tenseurs]{.kicker}

<!--en:fe14a989-->
- **Abaissement `float64` $\to$ `float32` :** pandas utilise par défaut des flottants 64 bits (8 o) ou des colonnes mixtes `bool`/`object` ; `.to_numpy(dtype='float32')` divise la mémoire par deux (4 o) et s'accorde avec les poids GPU des couches.

<!--en:09027f43-->
::: {.slide title="Résumé : de tables désordonnées à des matrices de design prêtes pour le modèle"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:54c2f27e-->
| Étape de prétraitement | Primitive pandas / framework | Objectif statistique | Invariant de production et anti-fuite |

<!--en:a8e48da4-->
| **Audit du schéma et des échelles** | `df.info()`, `df.describe()` | Détecter la promotion flottante des `NaN`, les colonnes texte et les écarts d'échelle | Inspecter les distributions et les codes sentinelles avant la modélisation |

<!--en:29abff42-->
| **Isolation de la cible** | `df.drop(columns='Price')`, `df['Price']` | Séparer la matrice de design $\mathbf{X}$ des étiquettes cibles $\mathbf{y}$ | Sélectionner par nom de colonne, jamais par positions `.iloc` fragiles |

<!--en:92d5bde1-->
| **Valeurs numériques manquantes** | `fillna(train_mean)` + drapeau `isna()` | Préserver les lignes sans biais de sélection ; capter le signal d'absence | Ajuster moyenne ou médiane d'imputation sur **$\mathcal{D}_{\text{train}}$ uniquement** |

<!--en:31b2cb67-->
| **Catégories non ordonnées** | `pd.get_dummies(..., dummy_na=True)` | Projeter $K$ catégories sur des vecteurs de base orthogonaux de $\mathbb{R}^K$ | Figer le schéma catégoriel sur **$\mathcal{D}_{\text{train}}$** ; plongements si $K \gg 10^2$ |

<!--en:eba388f1-->
| **Mise à l'échelle continue** | $(x - \mu_{\text{train}}) / \sigma_{\text{train}}$ | Égaliser les unités ($\mu=0, \sigma=1$) ; conditionner la courbure de la perte | Ajuster $(\mu, \sigma)$ sur **$\mathcal{D}_{\text{train}}$ uniquement** ; laisser les $0/1$ one-hot tels quels |

<!--en:cdf9598c-->
| **Construction de tenseurs** | `tensor(df.to_numpy(dtype='float32'))` | Regrouper des colonnes hétérogènes dans un tampon `float32` contigu | Vérifier la forme `(N, D)` des caractéristiques et `(N,)` des cibles |
