<!--en:8386c2f6-->
# Conception orientée objet pour l'implémentation

<!--en:0b062db3-->
À la :numref:`sec_linear_scratch`, nous avons implémenté la régression linéaire à partir de tenseurs bruts et l'avons entraînée au moyen d'une fonction autonome `train` de douze lignes directement reliée à un seul modèle et à un seul jeu de données. À mesure que nous aborderons les perceptrons multicouches, les réseaux convolutifs, les réseaux récurrents et les transformeurs, réécrire dans chaque section des chargeurs de données, des boucles sur les époques, des accumulateurs de moyennes et des graphiques interactifs noierait les idées nouvelles sous une plomberie répétitive.

<!--en:5bbb8438-->
Pour garder toute notre attention sur la modélisation tout en laissant chaque ligne de l'infrastructure d'entraînement transparente et modifiable, nous organisons la bibliothèque `d2l` autour de trois abstractions orientées objet épurées (:numref:`fig_oo_design`), inspirées de frameworks tels que PyTorch Lightning :cite:`Falcon.ea.2019` :

<!--en:2af4f292-->
1. **`Module` (modèles) :** détient les paramètres entraînables, définit la passe avant `forward`, calcule la perte `loss`, spécifie `training_step` et `validation_step`, et renvoie son optimiseur via `configure_optimizers`.

<!--en:c0ea323f-->
2. **`DataModule` (données) :** encapsule le téléchargement, le prétraitement et le découpage du jeu de données, en exposant les itérables `train_dataloader()` et `val_dataloader()`.

<!--en:7565dc6c-->
3. **`Trainer` (boucle d'entraînement) :** relie n'importe quel `Module` à n'importe quel `DataModule`, exécute époque par époque les passes d'entraînement et de validation par mini-lots, moyenne les métriques sur les lots et trace en direct les courbes d'apprentissage sur un `ProgressBoard`.

<!--en:d9bad7a4-->
![Les trois classes fondamentales de l'infrastructure d'entraînement `d2l` : `DataModule` fournit les mini-lots d'entraînement et de validation, `Module` définit le modèle, la perte et l'optimiseur, et `Trainer` pilote les boucles d'entraînement et de validation.](../img/mdl-linreg-oo-classes.svg)

<!--en:e0ac1db6-->
## Utilitaires

<!--en:9605999e-->
Avant de construire ces trois classes fondamentales, nous introduisons deux petits utilitaires Python qui maintiennent les définitions lisibles et autonomes dans un notebook :

<!--en:1896af79-->
1. **`@add_to_class(Class)` :** dans un manuel ou un notebook, présenter d'un seul bloc une classe de 60 lignes rend difficile l'explication progressive de chaque méthode. Le décorateur `@add_to_class(Class)` nous permet de définir d'abord le squelette d'une classe, puis d'y attacher de nouvelles méthodes au fil des cellules de code suivantes.

<!--en:96adce25-->
2. **`HyperParameters` (`save_hyperparameters()`) :** écrire `self.a = a; self.b = b; ...` en tête de chaque méthode `__init__` n'est que du code répétitif. Hériter de `HyperParameters` et appeler `self.save_hyperparameters()` inspecte le cadre d'appel et lie automatiquement chaque argument de `__init__` (à l'exception de ceux figurant dans `ignore`) comme attribut de `self`.

<!--en:e994fee1-->
Essayons ce mécanisme sur une classe jouet `A` et une instance `a` déjà créée :

<!--en:edd11414-->
Attachons maintenant une nouvelle méthode `do` dans une cellule séparée. Comme Python résout les méthodes sur la classe au moment de l'appel, notre instance existante `a` accède immédiatement à `do` :

<!--en:54bd4e3f-->
Notre second utilitaire élimine le code répétitif dans les constructeurs, qui se remplissent sinon d'affectations redondantes telles que `self.lr = lr` et `self.batch_size = batch_size`. Comme la plupart des arguments d'un constructeur en apprentissage profond sont des hyperparamètres, nous héritons de `d2l.HyperParameters` et appelons `self.save_hyperparameters()`, qui attache automatiquement chaque argument du constructeur (hormis ceux énumérés dans `ignore`) comme attribut sur `self`. En coulisse, cet utilitaire inspecte la pile d'appels au moyen du module Python `inspect` ; son implémentation figure à la :numref:`sec_utils`.

<!--en:a7b9d20c-->
Toutes les classes que nous construisons dans la suite de cette section héritent de `HyperParameters`.

<!--en:0281e568-->
## Modèles

<!--en:ce374478-->
La classe `Module` est la classe de base de tous les modèles que nous implémentons. Elle hérite du conteneur de réseau de neurones intégré au framework ainsi que de `d2l.HyperParameters`. Par défaut :

<!--en:7667c9ac-->
- Appeler `model(X)` invoque `model.forward(X)`.

<!--en:8a22a3a6-->
- `training_step(batch)` fait passer les caractéristiques `batch[:-1]` à travers le modèle, compare les prédictions aux étiquettes `batch[-1]` et renvoie la perte moyenne sur le mini-lot (les modèles ultérieurs pourront renvoyer un dictionnaire de métriques incluant `'loss'`).

<!--en:e03db1cb-->
- `validation_step(batch)` calcule cette même perte sur un mini-lot de validation (et à la :numref:`sec_softmax_scratch`, `Classifier` redéfinira `validation_step` afin de renvoyer à la fois `'loss'` et `'acc'`).

<!--en:29615dca-->
- La fonction auxiliaire `as_metrics` normalise toute valeur de retour, scalaire isolé ou dictionnaire, en un dictionnaire de métriques afin que `Trainer` puisse journaliser uniformément des grandeurs nommées quelconques.

<!--en:9d0d26c2-->
Dans MXNet, ce conteneur est `nn.Block`.

<!--en:e5df3e7f-->
Dans PyTorch, ce conteneur est `nn.Module`.

<!--en:81762897-->
Dans TensorFlow, ce conteneur est `tf.keras.Model`.

<!--en:1ef8561b-->
Dans JAX, ce conteneur est `nnx.Module` de Flax.

<!--en:1646ff34-->
Par convention, chaque mini-lot est un n-uplet dont le dernier élément est le tenseur d'étiquettes et dont les éléments précédents sont les entrées du modèle. Tant `training_step` que `validation_step` dépaquettent `*batch[:-1]` dans `self(...)`, évaluent la perte par rapport à `batch[-1]` et se contentent de *renvoyer* le résultat, sans effectuer par elles-mêmes d'affichage, de tracé ni de journalisation. Maintenir les modèles dans l'ignorance totale de l'entraîneur est un choix de conception délibéré : n'importe quelle boucle personnalisée peut ainsi entraîner ou évaluer un `Module` sans effets de bord cachés.

<!--en:1973420a-->
Dans ce chapitre, chaque étape renvoie un simple scalaire : la perte moyenne sur le mini-lot. À partir de la :numref:`sec_softmax_scratch`, ces méthodes pourront renvoyer un dictionnaire associant des noms de métriques à leurs moyennes sur le mini-lot (en incluant toujours `'loss'`, aux côtés de grandeurs telles que `'acc'`). Notre minuscule fonction auxiliaire `as_metrics` convertit une perte scalaire nue en `{'loss': out}` afin que l'entraîneur traite les deux cas de façon uniforme.

<!--en:af9c78fb-->
### La régression linéaire sous forme de Module

<!--en:8be254f5-->
Pour voir comment `Module` fonctionne en pratique avant d'utiliser les couches intégrées des frameworks, encapsulons les paramètres $(\mathbf{w}, b)$ de notre régression linéaire à partir de zéro, sa passe avant, sa perte quadratique et son optimiseur `SGD` à partir de zéro dans `LinearRegressionScratch(d2l.Module)` :

<!--en:cda42036-->
Nous attachons ensuite `forward` et `loss`, identiques à `linreg` et `squared_loss` de la :numref:`sec_linear_scratch`, à ceci près qu'elles lisent `self.w` et `self.b` directement sur l'instance du modèle.

<!--en:a6686047-->
Ensuite, nous encapsulons notre règle de mise à jour par SGD sur mini-lots écrite à partir de zéro dans une classe réutilisable `SGD(d2l.HyperParameters)` et la renvoyons depuis `LinearRegressionScratch.configure_optimizers` :

<!--en:d89ef5f2-->
Enfin, `configure_optimizers` relie le modèle à notre optimiseur `SGD` :

<!--en:69e3dc6d-->
Nous passons à `SGD` les tableaux sous-jacents renvoyés par `.data()`, dont les attributs `.grad` reçoivent les gradients lors de la rétropropagation.

<!--en:864d49c6-->
## Données

<!--en:44c6f214-->
La classe de base `DataModule` est le pendant de `Module` pour les jeux de données. Chaque sous-classe concrète de jeu de données implémente `train_dataloader()` et `val_dataloader()` (en déléguant généralement les deux à `get_dataloader(train=True/False)`) :

<!--en:618e6ee5-->
Encapsulons notre générateur de régression synthétique de la :numref:`sec_synthetic-regression-data` dans `SyntheticRegressionData(d2l.DataModule)`. Il engendre d'emblée `num_train + num_val` exemples (1000 exemples d'entraînement et 1000 exemples de validation par défaut) afin que `Trainer` puisse suivre à la fois la perte d'entraînement et la perte de validation hors échantillon après chaque époque :

<!--en:0bf27647-->
### Un chargeur pour chaque époque

<!--en:1be1b249-->
À l'intérieur de `get_dataloader`, nous souhaitons disposer d'un objet que l'on puisse parcourir une fois par époque, qui remélange le jeu d'entraînement au début de chaque époque tout en lisant le jeu de validation dans un ordre déterministe. Une méthode `get_tensorloader` le construit à partir des tenseurs du sous-ensemble considéré.

<!--en:906a7b29-->
Nous écrivons cet objet à partir de zéro sous la forme d'une classe `ArrayLoader`, qui encapsule notre logique de permutation d'indices par tranches de la :numref:`sec_linear_scratch` :

<!--en:3f5404da-->
`TensorDataset` aligne les tenseurs le long de leur premier axe d'exemples, et `DataLoader` les découpe en mini-lots en les remélangeant automatiquement à chaque passage dès lors que `shuffle=True`.

<!--en:f3d180ce-->
`from_tensor_slices` associe les exemples entre tenseurs, `shuffle` tire dans un tampon (de la taille complète du sous-ensemble pour un mélange uniforme à l'entraînement, et égal à `1` pour préserver l'ordre en validation) et `batch` les regroupe en mini-lots.

<!--en:8a44c864-->
`get_tensorloader` extrait la tranche correspondant au sous-ensemble demandé et encapsule les tenseurs dans un `ArrayLoader`.

<!--en:0c2236b3-->
`get_tensorloader` extrait la tranche correspondant au sous-ensemble demandé et encapsule les tenseurs dans un `ArrayLoader` (contrairement au `DataLoader` de Gluon, qui assemble les mini-lots échantillon par échantillon, `ArrayLoader` récupère un lot entier en une seule opération vectorisée de découpage par tenseur).

<!--en:2fb4a44d-->
Dès lors, `SyntheticRegressionData.get_dataloader` tient en deux lignes : extraire le jeu d'entraînement ou le jeu de validation, puis déléguer à `get_tensorloader` :

<!--en:0e6b5e14-->
Instancions notre jeu de données synthétique et répétons le test à deux passages qui avait pris en défaut notre simple générateur précédemment :

<!--en:6b833440-->
Cette fois, les deux passages produisent bien les $32$ mini-lots (en terminant par le reliquat de $8$ exemples), et chaque passage démarre selon un nouvel ordre aléatoire. Mieux encore, nous pouvons interroger directement `len(loader)` sans parcourir tout le jeu de données :

<!--en:4723154f-->
## Entraînement

<!--en:0148ef68-->
### La boucle d'entraînement et l'historique

<!--en:f912df6a-->
Construisons à présent `Trainer`, le moteur qui relie ensemble un `Module` et un `DataModule`. Appeler `trainer.fit(model, data)` prépare les chargeurs de données, attache le modèle ainsi que son optimiseur et exécute `max_epochs` passages. À chaque époque, `fit_epoch` parcourt les mini-lots d'entraînement (en mettant à jour les paramètres et en moyennant les métriques d'entraînement), puis appelle `validate` sur les mini-lots de validation, en enregistrant les moyennes de l'époque dans `self.history` et en rafraîchissant en direct le graphique `ProgressBoard` :

<!--en:7bbf9706-->
Afin de prendre en charge les programmes de taux d'apprentissage étudiés à la :numref:`sec_scheduler`, `prepare_optimizer` dépaquette également un n-uplet optionnel `(optimizer, scheduler)` lorsqu'il est renvoyé par `configure_optimizers`.

<!--en:ff8d32c8-->
`prepare_model` crée deux vues du modèle partageant les mêmes paramètres – l'une pour l'entraînement et l'autre pour l'évaluation – afin que des couches telles que le dropout et la normalisation par lots adoptent le comportement approprié dans chaque mode. `prepare_optimizer` encapsule la transformation de gradient Optax dans `nnx.Optimizer`, mettant en mémoire cache la structure de transformation pour que des ajustements successifs réutilisent les noyaux compilés par JIT.

<!--en:14782a83-->
La méthode `fit(model, data)` implémente la même boucle externe que la fonction `train` de la :numref:`sec_linear_scratch`. Après avoir exécuté les trois méthodes de préparation, elle itère sur `max_epochs` époques : à chaque époque, `fit_epoch()` parcourt le chargeur d'entraînement et renvoie les métriques moyennes d'entraînement, `validate()` évalue le chargeur de validation (lorsqu'il est présent) et `record()` journalise et trace les deux résultats.

<!--en:31b6a56c-->
Remarquons que `fit` expose l'indice de l'époque courante dans `self.epoch` et ne renvoie rien directement : chaque courbe enregistrée réside dans `trainer.history`, un dictionnaire de listes indexé par le sous-ensemble et le nom de métrique (`'train_loss'`, `'val_loss'`, puis plus tard `'val_acc'`). Ainsi, `trainer.history['val_loss'][-1]` récupère immédiatement la perte finale de validation. Trier `'loss'` en tête garantit des couleurs de courbes cohérentes sur le tableau de progression d'un modèle à l'autre.

<!--en:05d75079-->
Les deux courbes ne sont pas tracées aux mêmes abscisses, et la :numref:`fig_oo_epoch_timeline` explique pourquoi. La perte d'entraînement de l'époque $e$ est une moyenne sur l'ensemble des pas de mini-lots de cette époque, effectués chacun avec des paramètres différents ; `fit` la place donc au milieu de l'époque, en $e + \frac{1}{2}$. La perte de validation est quant à elle évaluée une seule fois, avec les paramètres obtenus à la fin de l'époque, et tracée en $e + 1$.

<!--en:632290d1-->
![Une époque sur le tableau de progression. Les pertes des mini-lots individuels (en gris) diminuent à mesure que les paramètres s'améliorent ; leur moyenne constitue la perte d'entraînement, tracée en $e + \frac{1}{2}$. La perte de validation est évaluée avec les paramètres de fin d'époque et tracée en $e + 1$.](../img/mdl-linreg-epoch-timeline.svg)

<!--en:2c64989a-->
### Moyennes par époque

<!--en:28577fae-->
Comme le dernier mini-lot d'une époque est souvent plus petit que `batch_size` (par exemple $1{,}000 = 31 \times 32 + 8$), une moyenne non pondérée des pertes moyennes par lot accorderait aux 8 exemples du dernier lot exactement le même poids qu'aux 32 exemples de chacun des lots précédents. Notre classe auxiliaire `Averager` accumule la métrique de chaque lot pondérée par la taille du lot `n`, de sorte que `avg.mean()` renvoie toujours la moyenne exacte par exemple sur l'ensemble du sous-ensemble considéré :

<!--en:b55ca022-->
### Passes d'entraînement et de validation

<!--en:58703ff3-->
Ensuite, `validate` et `fit_epoch` exécutent les boucles de validation et d'entraînement lot par lot dans nos quatre frameworks (avec un écrêtage optionnel du gradient `gradient_clip_val` prêt pour les réseaux récurrents étudiés au :numref:`chap_rnn`) :

<!--en:b1645821-->
Comme cet entraîneur précis fera tourner tous les modèles du reste de l'ouvrage, il est légèrement plus long que ne l'exigerait la seule régression linéaire nue ; pourtant, son cœur algorithmique demeure exactement le cycle de SGD en quatre étapes de la :numref:`fig_linreg_sgd_cycle` (passe avant, perte, passe arrière et mise à jour des paramètres), complété par quelques points d'extension destinés aux chapitres ultérieurs qui restent inactifs ici.

<!--en:d6deb0fb-->
Les deux blocs `if` servent de points d'ancrage pour l'écrêtage du gradient et les ordonnanceurs de taux d'apprentissage. Appeler `.detach()` avant de transmettre les métriques à `Averager` évite que la somme cumulée des pertes ne retienne en mémoire le graphe de calcul de chaque mini-lot, tandis que `model.train()` et `model.eval()` basculent le mode de couches telles que le dropout et la normalisation par lots dès que nous les introduirons.

<!--en:d3592d43-->
`self.optim.step(1)` transmet une taille du lot égale à `1` puisque notre perte est déjà moyennée sur le mini-lot. Appeler `wait_to_read()` sur la perte du lot précédent maintient Python au plus un mini-lot en avance sur le moteur asynchrone de MXNet, bornant ainsi la consommation mémoire.

<!--en:afdeaf52-->
Comme l'exécution immédiate des opérations TensorFlow une par une depuis Python entraîne un lourd surcoût, cette redéfinition de `prepare_model` effectue une passe avant factice (afin que Keras matérialise toutes les variables des couches) et encapsule `train_step` et `val_step` dans `tf.function` pour les compiler en graphes fusionnés rapides.

<!--en:28744b54-->
Décorer `_trainer_train_step` et `_trainer_validation_step` avec `@nnx.jit` compile la passe avant, la perte, le gradient et la mise à jour de l'optimiseur en un unique calcul XLA fusionné. Passer `has_aux=True` permet à `nnx.grad` de dériver `out['loss']` tout en renvoyant le dictionnaire complet des métriques aux côtés des gradients.

<!--en:7a93eb4e-->
### Le tableau de progression

<!--en:66310bc6-->
Enfin, `ProgressBoard` trace en direct, époque après époque, les courbes d'apprentissage lors de l'exécution d'un notebook (et peut être rendu silencieux via `trainer.board.display = False` lors de balayages d'hyperparamètres sans affichage) :

<!--en:765b63c7-->
## Nouvel entraînement de la régression linéaire

<!--en:cc6c6283-->
Testons de bout en bout nos classes nouvellement assemblées `Module`, `DataModule` et `Trainer` en entraînant `LinearRegressionScratch` sur `SyntheticRegressionData` pendant 10 époques et en vérifiant les paramètres retrouvés :

<!--en:577e31cd-->
La perte de validation suit exactement la même trajectoire qu'à la :numref:`sec_linear_scratch`, chutant d'un facteur d'environ $7\times$ par époque jusqu'au plancher de bruit voisin de $5 \times 10^{-5}$, la courbe d'entraînement se superposant presque exactement à elle (avec seulement $3$ paramètres pour $1{,}000$ exemples, le modèle ne mémorise pratiquement aucun bruit d'étiquetage). Vérifions numériquement la perte finale de validation ainsi que les erreurs de recouvrement sur les paramètres :

<!--en:592cd636-->
Tant la perte d'entraînement que la perte de validation descendent régulièrement jusqu'au plancher de bruit $0.00005$, et les paramètres retrouvés coïncident avec $(\mathbf{w}^*, b^*)$ au millième près environ, confirmant que notre infrastructure orientée objet reproduit fidèlement notre boucle autonome à partir de zéro tout en libérant les chapitres suivants du code répétitif. À la :numref:`sec_linear_concise`, nous franchirons l'étape suivante en remplaçant nos tenseurs écrits à la main, notre perte quadratique et notre classe `SGD` par les couches, pertes et optimiseurs intégrés de chaque framework.

<!--en:30ac03ff-->
## Résumé

<!--en:9fc407f6-->
Afin que les chapitres suivants restent centrés sur la modélisation plutôt que sur une plomberie d'entraînement répétitive, la bibliothèque `d2l` sépare les modèles (`Module`), les jeux de données (`DataModule`) et les boucles d'optimisation (`Trainer`), appuyés par `@add_to_class`, `HyperParameters`, `Averager` et `ProgressBoard`. `DataModule` fournit des chargeurs réutilisables sur plusieurs époques qui remélangent les exemples d'entraînement à chaque passage sans s'épuiser après une seule époque, tandis que `Averager` pondère la métrique de chaque mini-lot par son nombre d'exemples afin que les derniers lots partiels ne biaisent jamais les moyennes par époque. Comme `Module` expose un contrat épuré fondé sur ses valeurs de retour (`training_step`, `validation_step` et `configure_optimizers`), tout modèle – qu'il soit bâti à partir de tenseurs bruts comme `LinearRegressionScratch` ou à partir des couches d'un framework – s'entraîne et se valide au moyen du même appel `trainer.fit(model, data)`.

<!--en:2294243a-->
## Exercices

<!--en:6a4b1d05-->
1. **Lecture des courbes d'entraînement.** L'entraîneur place la perte moyenne d'entraînement de chaque époque au milieu de l'époque et la perte de validation à la fin de celle-ci.
    1. En début d'entraînement, la courbe d'entraînement se situe souvent au-dessus de la courbe de validation, bien que les deux ensembles d'exemples proviennent de la même distribution. Expliquez ce phénomène à partir de la manière dont les deux moyennes sont calculées.
    1. Supposons que `fit` évalue la perte d'entraînement de la même manière que la perte de validation, avec les paramètres obtenus à la fin de chaque époque. Quel en serait le coût supplémentaire par époque, et que mesurerait alors l'écart entre les deux courbes ?

<!--en:624bce41-->
1. [code] **Arrêt anticipé.** Entraîner pendant un nombre fixé d'époques peut s'arrêter trop tôt ou trop tard. Écrivez une sous-classe de `d2l.Trainer` dont la méthode `fit` interrompt l'entraînement dès que la perte de validation n'a plus diminué pendant `patience` époques consécutives, en ne s'appuyant que sur `self.history`. Expliquez pourquoi aucune classe de modèle ni de jeu de données n'a besoin d'être modifiée. Testez votre entraîneur sur les données synthétiques de régression avec une grande valeur de `max_epochs`.

<!--en:2d23c93c-->
1. [code] **Loi de Planck.** ● Ces mêmes classes `Module` et `Trainer` permettent d'ajuster tout modèle dont la perte est dérivable, et pas uniquement un modèle linéaire. Utilisez la [loi de Planck](https://en.wikipedia.org/wiki/Planck%27s_law) pour déterminer la température d'un corps noir à partir de mesures de sa luminance énergétique spectrale à plusieurs longueurs d'onde. La luminance énergétique spectrale s'écrit

    $$B(\lambda, T) = \frac{2 hc^2}{\lambda^5} \cdot \left(\exp \frac{h c}{\lambda k T} - 1\right)^{-1},$$

    où $\lambda$ désigne la longueur d'onde, $T$ la température, $c$ la vitesse de la lumière, $h$ la constante de Planck et $k$ la constante de Boltzmann. Engendrez des mesures à une température connue $T$, puis écrivez une sous-classe de `d2l.Module` dont la méthode `forward` évalue $B(\lambda, T)$ avec $T$ pour seul paramètre, et ajustez-la à l'aide de `d2l.Trainer`. Choisissez des unités dans lesquelles $B$ et $T$ sont d'ordre un avant l'ajustement.

<!--en:5d2b6e53-->
1. **Un dernier mini-lot partiel.** Avec 1000 exemples par sous-ensemble et `batch_size=32`, chaque chargeur termine un passage par un mini-lot partiel de 8 exemples. `ArrayLoader` l'écarte lorsqu'on lui passe `drop_last=True`. Le chargeur d'entraînement remélange les données à chaque époque, tandis que le chargeur de validation les lit dans un ordre fixe. Pour chaque chargeur, indiquez quels exemples un mini-lot partiel écarté laisse de côté au fil de nombreuses époques, et déterminez pour quel chargeur cet abandon est acceptable.

<!--en:33781f8f-->
1. **Un dernier mini-lot partiel.** Avec 1000 exemples par sous-ensemble et `batch_size=32`, chaque chargeur termine un passage par un mini-lot partiel de 8 exemples. `DataLoader` l'écarte lorsqu'on lui passe `drop_last=True`. Le chargeur d'entraînement remélange les données à chaque époque, tandis que le chargeur de validation les lit dans un ordre fixe. Pour chaque chargeur, indiquez quels exemples un mini-lot partiel écarté laisse de côté au fil de nombreuses époques, et déterminez pour quel chargeur cet abandon est acceptable.

<!--en:cce5d52f-->
1. **Un dernier mini-lot partiel.** Avec 1000 exemples par sous-ensemble et `batch_size=32`, chaque chargeur termine un passage par un mini-lot partiel de 8 exemples. `Dataset.batch` l'écarte lorsqu'on lui passe `drop_remainder=True`. Le chargeur d'entraînement remélange les données à chaque époque, tandis que le chargeur de validation les lit dans un ordre fixe. Pour chaque chargeur, indiquez quels exemples un mini-lot partiel écarté laisse de côté au fil de nombreuses époques, et déterminez pour quel chargeur cet abandon est acceptable.

<!--en:4b4306cb-->
1. **Un dernier mini-lot partiel.** Avec 1000 exemples par sous-ensemble et `batch_size=32`, chaque chargeur termine un passage par un mini-lot partiel de 8 exemples. `ArrayLoader` l'écarte lorsqu'on lui passe `drop_last=True`.
    1. Le chargeur d'entraînement remélange les données à chaque époque, tandis que le chargeur de validation les lit dans un ordre fixe. Pour chaque chargeur, indiquez quels exemples un mini-lot partiel écarté laisse de côté au fil de nombreuses époques, et déterminez pour quel chargeur cet abandon est acceptable.
    1. Un pas compilé est recompilé une fois pour chaque nouvelle forme d'entrée. Comptez le nombre de compilations des pas d'entraînement et de validation qu'entraîne la conservation du mini-lot partiel sur dix époques, et comparez leur coût à celui de l'abandon de 8 exemples à chaque époque.

<!--en:3a961683-->
1. [code] **Génération à la volée.** Écrivez une sous-classe de `DataModule` qui ne stocke ni $\mathbf{X}$ ni $\mathbf{y}$. Son chargeur d'entraînement tire directement chaque nouveau mini-lot à partir du processus générateur de données au moment où le mini-lot est demandé.
    1. Un flux continu de nouveaux mini-lots n'a pas de fin naturelle, alors que `Trainer` ne clôt une époque que lorsqu'un passage sur le chargeur d'entraînement s'achève. Choisissez combien de mini-lots produit une époque, faites s'arrêter chaque passage à ce nombre et faites en sorte que `len` renvoie ce même nombre.
    1. Décidez si le chargeur de validation doit lui aussi tirer de nouveaux exemples à chaque passage, et implémentez votre choix. Justifiez-le au regard du rôle joué par la perte de validation.

<!--en:5dc98cd0-->
[Discussions](https://d2l.discourse.group/t/6645)

<!--en:739cd97c-->
[Discussions](https://d2l.discourse.group/t/6646)

<!--en:44c2b62f-->
[Discussions](https://d2l.discourse.group/t/6647)

<!--en:08edde1e-->
[Discussions](https://d2l.discourse.group/t/17974)

<!--en:e5b5c54b-->
Conception orientée objet pour l'apprentissage profond<br>
**Module · DataModule · Trainer · chargeurs de données réutilisables · moyennes par époque pondérées par la taille**

<!--en:24b7cb33-->
::: {.slide title="Pourquoi découpler les modèles, les jeux de données et les boucles d'entraînement ?"}

<!--en:2159915a-->
[Motivation d'architecture logicielle]{.kicker}

<!--en:d6119c66-->
- **Séparation des responsabilités :** factoriser chaque expérience en `DataModule`, `Module` et `Trainer` remplace $N \times M$ boucles dupliquées par une unique infrastructure réutilisable.

<!--en:95f8802d-->
::: {.slide title="Les trois abstractions fondamentales de l'infrastructure d2l"}

<!--en:3031be70-->
[Responsabilités et interfaces des classes]{.kicker}

<!--en:0015a5f9-->
- **`DataModule` (données) :** gère les tableaux ou fichiers bruts ainsi que les indices de découpage, et expose `train_dataloader()` et `val_dataloader()`.

<!--en:e7624856-->
- **`Module` (modèles) :** détient les paramètres entraînables et les couches, en définissant `forward(X)`, `loss(y_hat, y)`, `training_step(batch)` et `configure_optimizers()`.

<!--en:bef8dc3f-->
- **`Trainer` (boucle d'entraînement) :** connecte tout `Module` à tout `DataModule` via `fit(model, data)`, en pilotant `fit_epoch()`, `validate()` et `ProgressBoard`.

<!--en:382a5a0c-->
::: {.slide title="Utilitaires de notebook : add_to_class et HyperParameters"}

<!--en:bc5c4d5b-->
[Code pédagogique épuré]{.kicker}

<!--en:102beca0-->
- **Méthodes incrémentales et liaison automatique :** `@add_to_class(Class)` attache des méthodes d'une cellule à l'autre, tandis que `self.save_hyperparameters()` lie automatiquement les arguments de `__init__` sur `self`.

<!--en:6c275772-->
::: {.slide title="Le contrat de la classe de base Module"}

<!--en:b212bab0-->
[Abstraction du modèle]{.kicker}

<!--en:d7992e53-->
- **Passe avant et perte (`forward`, `loss`) :** `forward(X)` délègue par défaut à `self.net(X)` ; `loss(y_hat, y)` évalue l'objectif scalaire par mini-lot.

<!--en:33b56be3-->
- **Points d'entrée par pas (`training_step`, `validation_step`) :** dépaquettent `*batch[:-1]` et `batch[-1]`, puis renvoient une perte scalaire ou un dictionnaire de métriques (normalisé via `as_metrics`).

<!--en:e5f12b1c-->
- **Aucun couplage à l'entraîneur :** les modèles n'affichent rien, ne tracent rien et ne modifient jamais directement l'état de l'entraîneur.

<!--en:100fd718-->
::: {.slide title="Encapsuler la régression linéaire à partir de zéro dans un Module"}

<!--en:7bdb6108-->
[LinearRegressionScratch]{.kicker}

<!--en:24303e99-->
- **Enregistrement des paramètres :** enregistrer les tenseurs bruts comme paramètres du module les rend visibles pour le calcul des gradients et le transfert vers l'accélérateur.

<!--en:68c31b57-->
::: {.slide title="Encapsuler la mise à jour SGD à partir de zéro dans un optimiseur"}

<!--en:5f6c4845-->
[L'interface de l'optimiseur]{.kicker}

<!--en:7e42a01e-->
::: {.slide title="DataModule et chargeurs de données réutilisables sur plusieurs époques"}

<!--en:02d2af58-->
[Abstraction du pipeline de données]{.kicker}

<!--en:e65b50a9-->
- **Pourquoi un chargeur réutilisable surpasse un simple générateur :** un générateur Python à base de `yield` s'épuise après l'époque 1, alors que le chargeur renvoyé par `get_tensorloader` recrée un itérateur remélangé à chaque époque et prend en charge `len(loader)` en temps $O(1)$.

<!--en:faca8514-->
::: {.slide title="Vérifier le remélange sur plusieurs époques avec des données synthétiques"}

<!--en:d02844cd-->
[Comportement du chargeur]{.kicker}

<!--en:a3a581aa-->
Appeler `data.train_dataloader()` renvoie un chargeur réutilisable qui produit $32$ mini-lots (en terminant par le reliquat de $8$ exemples) à chaque passage, selon une nouvelle permutation aléatoire à chaque époque :

<!--en:bcb854fa-->
::: {.slide title="Écueil : des moyennes non pondérées par lot biaisent la moyenne de l'époque"}

<!--en:c009d88e-->
[Moyennes par époque pondérées par la taille]{.kicker}

<!--en:fdb261a1-->
- **Pondération exacte par exemple :** comme $1{,}000 = 31 \times 32 + 8$, une moyenne non pondérée surpondère d'un facteur $4\times$ les 8 derniers exemples ; `Averager` pondère chaque lot par son effectif $n_b$.

<!--en:edffc034-->
::: {.slide title="La boucle externe de Trainer et l'historique par époque"}

<!--en:1de2fa9e-->
[Pilotage du cycle d'entraînement]{.kicker}

<!--en:b7167d82-->
::: {.slide title="Où se placent les points d'entraînement et de validation"}

<!--en:1de2fa9e-2-->
[Pilotage du cycle d'entraînement]{.kicker}

<!--en:302be3c1-->
- **Coordonnées de milieu ou de fin d'époque :** `fit_epoch()` moyenne la perte d'entraînement au fil des mises à jour et la trace en $x = \text{epoch} + 0.5$, tandis que `validate()` évalue les poids de fin d'époque en $x = \text{epoch} + 1.0$.

<!--en:2f1fd1ab-->
::: {.slide title="Au cœur de fit_epoch et validate : le cycle en quatre étapes" only="pytorch"}

<!--en:8a0d2cde-->
[Exécution par mini-lot]{.kicker}

<!--en:6af99427-->
- **Détachement du graphe :** appeler `.detach()` sur les métriques journalisées libère immédiatement le graphe autograd de chaque lot.

<!--en:3d542247-->
::: {.slide title="Au cœur de fit_epoch et validate : le cycle en quatre étapes" only="tensorflow"}

<!--en:8a0d2cde-2-->
[Exécution par mini-lot]{.kicker}

<!--en:cb8e9d7a-->
- **Pas compilé :** `train_step` enregistre la passe avant sous `tf.GradientTape`, calcule les gradients et les applique ; `prepare_model` l'encapsule dans `tf.function`, de sorte que tout le pas s'exécute comme un unique graphe compilé.

<!--en:631dc0d5-->
- **Boucle externe légère :** `fit_epoch` se contente d'alimenter le pas compilé en mini-lots et d'ajouter chaque métrique renvoyée à `Averager` pondéré par la taille.

<!--en:5df5e3b0-->
::: {.slide title="Au cœur de fit_epoch et validate : le cycle en quatre étapes" only="jax"}

<!--en:8a0d2cde-3-->
[Exécution par mini-lot]{.kicker}

<!--en:84f6b25e-->
- **Pas compilé :** `_trainer_train_step` calcule la perte et les gradients avec `nnx.grad(..., has_aux=True)` puis met à jour l'optimiseur, le tout au sein d'un seul calcul XLA compilé par `@nnx.jit`.

<!--en:631dc0d5-2-->
- **Boucle externe légère :** `fit_epoch` se contente d'alimenter le pas compilé en mini-lots et d'ajouter chaque métrique renvoyée à `Averager` pondéré par la taille.

<!--en:a9f2a183-->
::: {.slide title="Au cœur de fit_epoch et validate : le cycle en quatre étapes" only="mxnet"}

<!--en:8a0d2cde-4-->
[Exécution par mini-lot]{.kicker}

<!--en:38b18b6b-->
- **Quatre étapes par mini-lot :** `fit_epoch` enregistre la passe avant et la perte sous `autograd.record()`, appelle `backward()` et applique `self.optim.step(1)` (la perte étant déjà une moyenne sur le mini-lot).

<!--en:af558fee-->
- **Asynchronisme borné :** attendre la perte du lot précédent (`wait_to_read()`) maintient Python au plus un mini-lot en avance sur le moteur asynchrone de MXNet.

<!--en:fcf6b2de-->
::: {.slide title="L'interface de tracé en direct ProgressBoard"}

<!--en:6db02ea3-->
[Visualiser la progression de l'entraînement]{.kicker}

<!--en:32e1a467-->
`ProgressBoard` rafraîchit sur place et en direct les courbes d'entraînement et de validation :

<!--en:93e741a1-->
::: {.slide title="ProgressBoard : abscisses de tracé et mode sans affichage"}

<!--en:6db02ea3-2-->
[Visualiser la progression de l'entraînement]{.kicker}

<!--en:08aecc6d-->
- **Entraînement à mi-époque et validation en fin d'époque :** tracer `'train_loss'` en $x = \text{epoch} + 0.5$ et `'val_loss'` en $x = \text{epoch} + 1.0$ aligne chaque courbe sur l'instant moyen d'évaluation de ses paramètres.

<!--en:7ed3a992-->
- **Mode sans affichage / balayage :** fixer `trainer.board.display = False` désactive le rendu graphique tout en remplissant `trainer.history` lors de balayages d'hyperparamètres.

<!--en:fa6aa5b5-->
::: {.slide title="Vérification de bout en bout : entraîner LinearRegressionScratch"}

<!--en:967cbd68-->
[Reproduction de la référence à partir de zéro]{.kicker}

<!--en:d9af4fa1-->
`Trainer(max_epochs=10)` appliqué à `LinearRegressionScratch(2, lr=0.03)` reproduit la convergence d'un facteur $7\times$ par époque et le recouvrement des paramètres à environ $10^{-3}$ près :

<!--en:800146c7-->
- **Courbes d'entraînement et de validation superposées :** avec seulement $3$ paramètres pour $1{,}000$ exemples, toute mémorisation est impossible et la perte de validation suit la perte d'entraînement jusqu'à $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:02706483-->
- **Prêt pour l'implémentation concise :** la section suivante substitue les couches, pertes et optimiseurs intégrés sans toucher à `SyntheticRegressionData` ni à `Trainer`.

<!--en:e68e959b-->
::: {.slide title="Vérification des acquis : calcul d'Averager, chronologie des courbes et conception"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:3ae10682-->
Vérifier sa maîtrise de l'infrastructure d'entraînement orientée objet à travers ces trois questions :

<!--en:9e3959c9-->
1. **Calcul pondéré dans `Averager` :** sur $1{,}000$ exemples de validation répartis en mini-lots de $32$ ($31$ lots de $32$ et $1$ lot de $8$), supposons que les $31$ lots complets aient chacun une perte moyenne de $0.010$ tandis que le dernier lot de $8$ exemples ait une perte moyenne de $0.050$. Quelle moyenne d'époque renvoie `Averager`, et que renverrait une moyenne non pondérée des $32$ moyennes par lot ?

<!--en:fba5f9f5-->
2. **Pourquoi la perte d'entraînement dépasse la perte de validation au début :** à l'époque 1, pourquoi la perte d'entraînement tracée se situe-t-elle souvent *au-dessus* de la perte de validation alors même que les deux sous-ensembles proviennent exactement de la même distribution ?

<!--en:47c1a7fb-->
3. **Où étendre l'architecture :** quelle classe et quelle méthode modifier pour (a) afficher l'exactitude de classification aux côtés de la perte, (b) passer de la SGD à Adam, ou (c) ajouter un arrêt anticipé lorsque la perte de validation plafonne ?

<!--en:557b98b6-->
**Réponses :**

<!--en:e6257a93-->
1. `Averager` renvoie $(992 \times 0.010 + 8 \times 0.050) / 1000 = 0.01032$. Une moyenne non pondérée des lots renvoie $(31 \times 0.010 + 1 \times 0.050) / 32 = 0.01125$, soit une surestimation de $9\%$ parce que les $8$ exemples bruités reçoivent $4\times$ leur poids réel.

<!--en:f59e697a-->
2. `fit_epoch()` moyenne la perte d'entraînement tout au long de l'époque (en partant d'une perte initiale élevée au pas 1, tracée en $x = 0.5$), tandis que `validate()` évalue le modèle *après* que les $32$ pas de gradient de l'époque ont déjà abaissé la perte (tracée en $x = 1.0$).

<!--en:4b7f4aae-->
3. (a) Redéfinir `Module.validation_step` pour renvoyer `{'loss': ..., 'acc': ...}` ; (b) modifier `Module.configure_optimizers` ; (c) spécialiser `Trainer.fit` une seule fois afin d'inspecter `self.history['val_loss']`, sans modifier aucune classe de modèle ni de jeu de données.

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:81abff0c-->
| Classe / utilitaire | Responsabilité principale | Écueil majeur évité | Contrat avec la suite de l'ouvrage |

<!--en:40fdfbb0-->
| **`@add_to_class` et `HyperParameters`** | Ajout incrémental de méthodes ; liaison automatique `self.<arg>` | Évite les cellules monolithiques de 60 lignes et le code répétitif des constructeurs | Hérité par tous les `Module`, `DataModule` et `Trainer` |

<!--en:259780c9-->
| **`d2l.Module`** | Contient paramètres, `forward`, `loss`, `training_step`, optimiseur | Un pur contrat de retour (`as_metrics`) découple les modèles de la journalisation | Classe de base de tous les réseaux de neurones de l'ouvrage |

<!--en:6c57f313-->
| **`d2l.DataModule`** | Encapsule les sous-ensembles et renvoie des chargeurs multi-époques | Évite l'épuisement silencieux d'un générateur à passage unique après l'époque 1 | Classe de base des jeux de données synthétiques, tabulaires, visuels et séquentiels |

<!--en:1ab03b7c-->
| **`d2l.Averager`** | Accumule $\sum_b n_b \bar{L}_b / \sum_b n_b$ sur l'accélérateur | Empêche les derniers mini-lots partiels ($n_B < |\mathcal{B}|$) de biaiser la moyenne de l'époque | Utilisé dans `fit_epoch` et `validate` pour toutes les tâches |

<!--en:e5735b51-->
| **`d2l.Trainer`** | Exécute les boucles d'époques, met à jour `history` et `ProgressBoard` | Empêche les métriques journalisées de retenir en mémoire le graphe de gradient | Ajuste tout `Module` sur tout `DataModule` via `trainer.fit(model, data)` |
