<!--en:b7e57356-->
# Données de classification d'images

<!--en:58c1a818-->
Pour entraîner et tester la régression softmax, nous avons besoin d'un banc d'essai de classification d'images suffisamment riche pour distinguer les modèles faibles des modèles performants, tout en restant assez compact pour s'entraîner en quelques secondes dans un notebook interactif. Le jeu classique de chiffres manuscrits [MNIST](https://en.wikipedia.org/wiki/MNIST_database) :cite:`LeCun.Bottou.Bengio.ea.1998` ($70{,}000$ images en niveaux de gris de taille $28 \times 28$ réparties en 10 classes de chiffres) a constitué une référence majeure dans les années 1990, mais aujourd'hui même des modèles triviaux dépassent $97\%$ d'exactitude et les réseaux de neurones convolutifs franchissent $99\%$, ne laissant pratiquement aucune marge pour observer l'effet d'améliorations architecturales. À l'extrême opposé, ImageNet :cite:`Deng.Dong.Socher.ea.2009` ($1.2$ million de photographies en couleur réparties en $1{,}000$ catégories) exige plusieurs heures de calcul sur GPU par expérience.

<!--en:8e26b233-->
*Fashion-MNIST* :cite:`Xiao.Rasul.Vollgraf.2017` offre le compromis idéal : il conserve l'empreinte de MNIST ($60{,}000$ images d'entraînement et $10{,}000$ images de test en niveaux de gris de taille $28 \times 28$, réparties en $10$ classes équilibrées) tout en remplaçant les chiffres par des articles vestimentaires (t-shirt, pantalon, pull, robe, manteau, sandale, chemise, basket, sac et bottine). Sur Fashion-MNIST, la régression softmax linéaire atteint environ $83\%$ d'exactitude, tandis que les réseaux convolutifs dépassent $90\%$. Dans cette section, nous construisons la classe `FashionMNIST(d2l.DataModule)` qui alimentera nos classifieurs d'images tout au long des prochains chapitres.

<!--en:b17ecc77-->
## Chargement du jeu de données

<!--en:176884aa-->
Fashion-MNIST contient $6{,}000$ images d'entraînement et $1{,}000$ images de test pour chacune de ses $10$ catégories de vêtements ($60{,}000$ et $10{,}000$ au total), stockées sous forme d'entiers non signés sur 8 bits dans $[0, 255]$ ($0$ = fond sombre). Conformément à notre conception orientée objet (:numref:`sec_oo-design`), `FashionMNIST` hérite de `d2l.DataModule` et accepte `batch_size` ainsi qu'un n-uplet optionnel de redimensionnement spatial `resize` (égal à $(28, 28)$ par défaut) :

<!--en:87d23308-->
`torchvision.datasets.FashionMNIST` télécharge le jeu de données et conserve toutes les images d'un sous-ensemble dans un unique tenseur `uint8`. Le chargeur de données que nous définissons ci-dessous lit ce tenseur et convertit des mini-lots entiers à la fois. Le pipeline `transforms.Compose` redimensionne une image individuelle et ramène ses intensités de pixels dans un tenseur float32 à valeurs dans $[0, 1]$. Il s'applique chaque fois que nous indexons directement le jeu de données, comme dans `data.train[i]`, ou que nous passons `data.train` à un chargeur personnalisé.

<!--en:ec960caa-->
Comme l'utilitaire Fashion-MNIST intégré de Gluon recourt à un découpage entraînement/test non standard, `FashionMNIST.read` télécharge et analyse directement les fichiers binaires officiels IDX compressés avec gzip (en ignorant l'en-tête d'image de 16 octets et l'en-tête d'étiquette de 8 octets), puis `to_dataset` ramène les pixels en float32 dans $[0, 1]$.

<!--en:39dafe97-->
`tf.keras.datasets.fashion_mnist.load_data()` renvoie les jeux officiels d'entraînement et de test sous forme de tableaux NumPy `(images, labels)`.

<!--en:34e29cd6-->
Instancions le jeu de données et vérifions la taille de chaque sous-ensemble.

<!--en:6bf891a9-->
Comme Fashion-MNIST n'est fourni qu'avec deux sous-ensembles, nous utilisons le jeu de test de $10{,}000$ images comme jeu de validation pendant l'entraînement (nous analyserons l'effet statistique d'évaluations répétées sur le jeu de test au :numref:`chap_classification_generalization`). Ajoutons également `text_labels` afin de traduire les indices entiers de classes $0, \ldots, 9$ en noms de vêtements lisibles :

<!--en:c7bbce38-->
## Lecture par mini-lots

<!--en:246f68c9-->
Dans les frameworks d'apprentissage profond, chaque image d'un mini-lot de taille $n$ comportant $c$ canaux ($c = 1$ en niveaux de gris, $c = 3$ en couleur RVB), une hauteur $h$ et une largeur $w$ est stockée soit selon la disposition *canaux en premier* (channel-first) $(n, c, h, w)$, soit selon la disposition *canaux en dernier* (channel-last) $(n, h, w, c)$, suivant le framework.

<!--en:78e754d8-->
MXNet stocke les images selon la disposition canaux en premier $(n, c, h, w)$.

<!--en:81fbd3bc-->
PyTorch stocke les images selon la disposition canaux en premier $(n, c, h, w)$.

<!--en:2becfc30-->
TensorFlow stocke les images selon la disposition canaux en dernier $(n, h, w, c)$.

<!--en:3977e682-->
JAX stocke les images selon la disposition canaux en dernier $(n, h, w, c)$. Nous encapsulons `tf.data.Dataset` dans un utilitaire léger `TensorFlowDataLoader` qui expose `.as_numpy_iterator()` et `__len__` afin que chaque époque produise directement des mini-lots NumPy :

<!--en:8b8388c8-->
Attachons maintenant `get_dataloader(self, train)` à `FashionMNIST`, en encapsulant le chargeur de données natif du framework pour qu'il remélange le jeu d'entraînement à chaque époque et conserve le dernier mini-lot partiel ($60{,}000 = 937 \times 64 + 32$), de sorte que chaque image soit parcourue exactement une fois par époque :

<!--en:14da29fe-->
Une fonction auxiliaire `batchify` redimensionne chaque mini-lot à mesure que le chargeur le lit.

<!--en:c7d69d37-->
Une fonction auxiliaire `batchify` convertit chaque mini-lot en float32 dans $[0, 1]$ et le redimensionne à mesure que le chargeur le lit. Une seule opération sur un mini-lot entier est bien moins coûteuse qu'une opération séparée sur chaque image, raison pour laquelle le chargeur ne passe pas par la transformation image par image.

<!--en:bf3b82c3-->
Récupérons un mini-lot `(X, y)` depuis `train_dataloader()` et inspectons à la fois la disposition d'une image individuelle ainsi que les formes et types de données des tenseurs du mini-lot complet :

<!--en:e7d36e8d-->
Empiler des exemples au sein d'un mini-lot ajoute en tête un axe de lot aux images, tandis que les étiquettes arrivent sous la forme d'un vecteur unidimensionnel comportant une entrée par image.

<!--en:c4629ba6-->
À raison de $64 \times 28 \times 28 \times 4 \approx 200\textrm{ KB}$ par mini-lot (et $\sim 190\textrm{ MB}$ pour l'ensemble des $60{,}000$ images d'entraînement en float32), tout le jeu de données tient aisément en mémoire vive. Néanmoins, mesurer les performances du chargeur de données isolément – en chronométrant un passage complet sur `train_dataloader()` sans aucun modèle attaché – est une habitude essentielle, car aucune époque d'entraînement ne peut s'exécuter plus vite que son pipeline de données.

<!--en:2683844a-->
## Inspection des images

<!--en:60b66265-->
Inspectez toujours visuellement un échantillon d'images étiquetées avant d'entraîner le moindre modèle : des étiquettes décalées, des intensités inversées ou un redimensionnement brouillé ruineront l'entraînement sans lever d'erreur à l'exécution. Nous attachons une méthode `visualize` à `FashionMNIST` qui supprime l'axe de canal de taille unité et trace une grille d'images en niveaux de gris surmontées de leurs étiquettes textuelles :

<!--en:a6c48d84-->
Affichons les trois premières images de validation de chaque classe, à raison d'une colonne par catégorie, en tirant parti du fait que le chargeur de validation renvoie toujours les images dans un ordre déterministe :

<!--en:1dc92377-->
Un simple coup d'œil laisse déjà entrevoir les difficultés auxquelles notre classifieur linéaire sera confronté : les pantalons et les sacs présentent des silhouettes indubitables, les sandales, baskets et bottines forment un groupe distinct de chaussures, et les quatre vêtements du haut du corps (t-shirt, pull, manteau et chemise) partagent presque le même contour rectangulaire de buste, ne différant que par de subtils détails de col, de manches et de boutons que la résolution $28 \times 28$ peine à distinguer.

<!--en:30ac03ff-->
## Résumé

<!--en:4ff99acb-->
Fashion-MNIST fournit $60{,}000$ images d'entraînement et $10{,}000$ images de test en niveaux de gris de taille $28 \times 28$ réparties en $10$ catégories équilibrées de vêtements, ce qui le rend assez riche pour départager les modèles linéaires ($\sim 83\%$) des réseaux convolutifs ($>90\%$) tout en restant assez léger pour s'entraîner en quelques secondes. Notre pipeline `FashionMNIST(d2l.DataModule)` ramène les pixels bruts `uint8` en `float32` dans $[0, 1]$, prend en charge un redimensionnement spatial optionnel et fournit des mini-lots remélangés accompagnés d'étiquettes entières selon la disposition native des canaux de chaque framework. Chronométrer le chargeur isolément fixe une borne inférieure sur la durée d'une époque, et inspecter une galerie étiquetée permet de détecter les incohérences silencieuses de forme ou d'étiquetage avant le début de l'entraînement.

<!--en:2294243a-->
## Exercices

<!--en:1e747f1f-->
1. [code] **Moyennes par classe.** Calculez l'image moyenne de chaque classe sur le jeu d'entraînement et affichez les dix moyennes sous forme de grille d'images.
    1. Calculez la distance euclidienne entre chaque paire de moyennes de classes et présentez ces distances dans un tableau $10 \times 10$. Quelles paires sont les plus proches, et quelle classe est la plus éloignée de toutes les autres ?
    1. Prédisez à partir de ce tableau quelles classes un classifieur linéaire confondra le plus souvent et lesquelles il ne confondra presque jamais. Conservez votre prédiction ; la :numref:`sec_softmax_scratch` calcule la réponse.
    1. Citez une paire de classes qu'un être humain distingue aisément bien que leurs moyennes soient proches, et précisez quels pixels portent la différence.

<!--en:b30b2618-->
2. [code] **Débit du chargeur.** La durée d'un passage sur le jeu d'entraînement dépend de la taille du mini-lot et de la part du pipeline exécutée en parallèle.
    1. Chronométrez un passage complet de `train_dataloader` pour `FashionMNIST` construit avec `batch_size` égal à 1, 16, 64, 256 et 1024, puis tracez le débit en images par seconde en fonction de `batch_size`. Expliquez l'allure de la courbe en termes de surcoût par lot et de travail par image.
    1. Le pipeline `tf.data` dans `get_dataloader` n'utilise pas l'attribut `num_workers` de `DataModule` ; son parallélisme est réglé étape par étape. Chronométrez un passage tel qu'écrit, puis en ajoutant `num_parallel_calls=tf.data.AUTOTUNE` dans l'appel à `map` ainsi qu'un `.prefetch(tf.data.AUTOTUNE)` final. Précisez dans quelles conditions un parallélisme accru cesse d'apporter un gain.

<!--en:b30b2618-2-->
2. [code] **Débit du chargeur.** La durée d'un passage sur le jeu d'entraînement dépend de la taille du mini-lot et de la part du pipeline exécutée en parallèle.
    1. Chronométrez un passage complet de `train_dataloader` pour `FashionMNIST` construit avec `batch_size` égal à 1, 16, 64, 256 et 1024, puis tracez le débit en images par seconde en fonction de `batch_size`. Expliquez l'allure de la courbe en termes de surcoût par lot et de travail par image.
    1. Le pipeline `tf.data` dans `get_dataloader` n'utilise pas l'attribut `num_workers` de `DataModule` ; son parallélisme est réglé étape par étape. Chronométrez un passage tel qu'écrit, puis en ajoutant `num_parallel_calls=tf.data.AUTOTUNE` dans l'appel à `map` ainsi qu'un `.prefetch(tf.data.AUTOTUNE)` final. Précisez dans quelles conditions un parallélisme accru cesse d'apporter un gain.

<!--en:2c202c24-->
2. [code] **Débit du chargeur.** La durée d'un passage sur le jeu d'entraînement dépend de la taille du lot et de la taille des images fournies par le chargeur.
    1. Chronométrez un passage complet de `train_dataloader` pour `FashionMNIST` construit avec `batch_size` égal à 1, 16, 64, 256 et 1024, puis tracez le débit en images par seconde en fonction de `batch_size`. Expliquez l'allure de la courbe en termes de surcoût par lot et de travail par image.
    1. `batchify` redimensionne chaque mini-lot à mesure que le chargeur le lit. Chronométrez un passage de `train_dataloader` pour `FashionMNIST(resize=(s, s))` avec $s$ = 28, 56, 112 et 224, puis tracez la durée en fonction du nombre de pixels par image. Quelle part du temps croît avec le nombre de pixels, et laquelle n'en dépend pas ?

<!--en:834d5fa5-->
3. [code] **Suréchantillonnage et modèles linéaires.** ● Considérez le redimensionnement de $28 \times 28$ à $32 \times 32$ comme une transformation linéaire $\mathbf{x}' = \mathbf{A}\mathbf{x}$ reliant les 784 pixels d'origine aux 1024 pixels redimensionnés, où les colonnes de $\mathbf{A} \in \mathbb{R}^{1024 \times 784}$ sont linéairement indépendantes.
    1. Montrez que la régression softmax sur $\mathbf{x}'$ peut représenter exactement les mêmes classifieurs que la régression softmax sur $\mathbf{x}$.
    1. Après la :numref:`sec_softmax_scratch`, entraînez `SoftmaxRegressionScratch` sur les données issues de `FashionMNIST()` et de `FashionMNIST(resize=(32, 32))`, avec `num_inputs` fixé au nombre de pixels par image. Comparez les exactitudes de validation et expliquez toute différence éventuelle à la lumière de la question précédente.

<!--en:303e9696-->
[Discussions](https://d2l.discourse.group/t/48)

<!--en:8ea5b6a1-->
[Discussions](https://d2l.discourse.group/t/49)

<!--en:e3e1e385-->
[Discussions](https://d2l.discourse.group/t/224)

<!--en:2445e033-->
[Discussions](https://d2l.discourse.group/t/17980)

<!--en:654df33f-->
Le jeu de données de classification d'images : Fashion-MNIST et pipelines de données<br>**Banc d'essai Fashion-MNIST · API `DataModule` · dispositions de tenseurs · chargeurs de mini-lots · débit du pipeline · inspection visuelle**

<!--en:242af7f7-->
::: {.slide title="Pourquoi Fashion-MNIST sert de banc d'essai de vision"}

<!--en:fb220909-->
[Choix du banc d'essai]{.kicker}

<!--en:6bcee1fe-->
Un banc d'essai de développement efficace doit séparer les modèles faibles des architectures performantes tout en tenant en mémoire et en s'entraînant en quelques secondes :

<!--en:a5a1209d-->
- **MNIST (1998) est trop facile :** les modèles linéaires atteignent $\approx 92\%$ et de petits CNN dépassent $99\%$, ne laissant presque aucune marge pour tester de nouvelles idées.

<!--en:5ee54d1d-->
- **ImageNet-1K (ILSVRC-2012) est trop lourd :** $1.2\text{M}$ de photos couleur sur $1{,}000$ classes exigent des heures de calcul multi-GPU par expérience.

<!--en:95042594-->
- **Fashion-MNIST (2017) offre le bon compromis :** même empreinte immédiate de $70{,}000$ images ($28\times 28$) où le softmax linéaire atteint $\sim 83\%$ et les CNN dépassent $90\%$.

<!--en:1f31cb57-->
::: {.slide title="Dix catégories équilibrées de vêtements"}

<!--en:bf1f79d1-->
[Taxonomie des classes]{.kicker}

<!--en:4365e2e5-->
Fashion-MNIST contient $6{,}000$ images d'entraînement et $1{,}000$ images de test pour chacune des $q = 10$ catégories vestimentaires (indices commençant à $0$, de $0, \ldots, 9$) :

<!--en:28263c77-->
- **Groupes de silhouettes :** $4$ hauts rectangulaires (`0, 2, 4, 6`), $3$ articles chaussants (`5, 7, 9`) et $3$ formes distinctes (`1` pantalon, `3` robe, `8` sac).

<!--en:eebb18ff-->
::: {.slide title="Encapsuler Fashion-MNIST dans un DataModule"}

<!--en:ab1af787-->
[Pipeline de données orienté objet]{.kicker}

<!--en:c905e05f-->
`FashionMNIST` hérite de `d2l.DataModule` ; `resize=(h, w)` modifie la résolution sans changer le code d'entraînement :

<!--en:daa6aa4a-->
::: {.slide title="Remettre les pixels à l'échelle dans le module de données"}

<!--en:ab1af787-2-->
[Pipeline de données orienté objet]{.kicker}

<!--en:5e2e9ef9-->
- **Normalisation en amont du modèle :** les pixels bruts sur 8 bits (`uint8` dans $[0, 255]$, fond sombre $= 0$) sont ramenés en `float32` dans $[0, 1]$ avant qu'un mini-lot ne quitte le chargeur.

<!--en:a3dc4c9b-->
- **Un seul endroit à modifier :** comme la mise à l'échelle réside dans le `DataModule`, chaque modèle chargeant Fashion-MNIST reçoit les mêmes entrées dans $[0, 1]$.

<!--en:5d22d1a4-->
::: {.slide title="Vérifier les jeux officiels d'entraînement et de validation"}

<!--en:7b706305-->
[Découpages du jeu de données et écueils]{.kicker}

<!--en:b7b0ad97-->
Instancier `FashionMNIST()` charge en mémoire le jeu officiel d'entraînement de $60{,}000$ images et le jeu d'évaluation de $10{,}000$ images :

<!--en:aa5474af-->
- **Empreinte mémoire compacte :** à $784$ pixels par image, $60{,}000$ images d'entraînement occupent $\approx 47\text{ MB}$ en `uint8` ou $\approx 188\text{ MB}$ en `float32`.

<!--en:d75004c7-->
- **Précaution sur la réutilisation du jeu de test :** Fashion-MNIST n'étant livré qu'avec deux sous-ensembles, `data.val` utilise le jeu de test de $10\text{k}$ images (§{chap_classification_generalization} quantifie le biais lié à cette réutilisation).

<!--en:0c406a0a-->
::: {.slide title="Pourquoi MXNet lit directement les fichiers binaires IDX bruts" only="mxnet"}

<!--en:2e837f54-->
[Reproductibilité entre frameworks]{.kicker}

<!--en:8ca07960-->
Pourquoi MXNet analyse-t-il directement les fichiers officiels `*-ubyte.gz` au lieu d'appeler `gluon.data.vision.FashionMNIST` ?

<!--en:2b5cce62-->
- **Découpage non standard dans l'utilitaire de Gluon :** l'utilitaire intégré de Gluon puise environ $80\%$ de ses $10{,}000$ images de « test » dans le jeu officiel d'**entraînement**.

<!--en:392e5ab8-->
- **Comparabilité entre frameworks :** analyser directement les fichiers binaires officiels IDX (en sautant l'en-tête d'image de $16$ octets et l'en-tête d'étiquette de $8$ octets) garantit des découpages identiques $60\text{k} + 10\text{k}$ dans tous les frameworks.

<!--en:75dae6bc-->
::: {.slide title="Construire le chargeur de mini-lots"}

<!--en:072b7a25-->
[Mélange et mise en lots]{.kicker}

<!--en:03c4cfa2-->
La méthode `get_dataloader(train)` encapsule le jeu de données dans un chargeur itérable de mini-lots :

<!--en:4e70ebd1-->
::: {.slide title="Remélange à chaque époque et dernier lot partiel"}

<!--en:072b7a25-2-->
[Mélange et mise en lots]{.kicker}

<!--en:b613bdf8-->
- **Remélange par époque (`shuffle=train`) :** l'entraînement remélange les $60{,}000$ indices à chaque époque ; la validation parcourt les exemples dans un ordre déterministe.

<!--en:c61d2324-->
- **Conservation du dernier mini-lot court :** pour `batch_size=64`, $60{,}000 = 937 \times 64 + 32$ produit $938$ lots par époque sans écarter aucun exemple.

<!--en:3ab9e463-->
::: {.slide title="Disposition d'une image : canaux en premier ou canaux en dernier" only="pytorch,mxnet"}

<!--en:89169841-->
[Conventions de tenseurs des frameworks]{.kicker}

<!--en:c59b6981-->
Une image individuelle en niveaux de gris ($c = 1$, $h = 28$, $w = 28$) est stockée sous forme de tenseur 3D dont la position de l'axe des canaux dépend du framework :

<!--en:2017e56d-->
- **Canaux en premier $(c, h, w) = (1, 28, 28)$ :** ce framework place l'axe des canaux en tête (`NCHW` pour un mini-lot).

<!--en:5f8d4a20-->
- **L'autre convention :** la disposition canaux en dernier $(h, w, c)$ (`NHWC`) regroupe les canaux de chaque pixel ; les deux s'aplatissent en ces mêmes $784$ caractéristiques.

<!--en:79ff072e-->
::: {.slide title="Disposition d'une image : canaux en premier ou canaux en dernier" only="tensorflow,jax"}

<!--en:89169841-2-->
[Conventions de tenseurs des frameworks]{.kicker}

<!--en:c59b6981-2-->
Une image individuelle en niveaux de gris ($c = 1$, $h = 28$, $w = 28$) est stockée sous forme de tenseur 3D dont la position de l'axe des canaux dépend du framework :

<!--en:5297f67f-->
- **Canaux en dernier $(h, w, c) = (28, 28, 1)$ :** ce framework place l'axe des canaux en fin de forme (`NHWC` pour un mini-lot).

<!--en:ee88cca1-->
- **L'autre convention :** la disposition canaux en premier $(c, h, w)$ (`NCHW`) stocke chaque canal comme un plan contigu ; les deux s'aplatissent en ces mêmes $784$ caractéristiques.

<!--en:45502e6e-->
::: {.slide title="Inspecter un mini-lot complet d'images et d'étiquettes"}

<!--en:250b91a1-->
[Tenseurs d'images 4D et vecteurs d'étiquettes 1D]{.kicker}

<!--en:dfc87e63-->
Empiler $n = 64$ images ajoute un premier axe de lot à `X` et l'associe à un vecteur entier 1D `y` :

<!--en:ec5ae56b-->
- **Empreinte d'un mini-lot :** $64 \times 1 \times 28 \times 28 \times 4\text{ B} \approx 200\text{ KB}$ ($\approx 803\text{ KB}$ pour $n = 256$).

<!--en:76a108cb-->
- **Aplatissement pour les modèles linéaires :** redimensionner `X` en `(-1, 784)` produit $\mathbf{X} \in \mathbb{R}^{n \times 784}$ aussi bien en `NCHW` qu'en `NHWC`.

<!--en:6778a1a6-->
::: {.slide title="Mesurer isolément le débit du chargeur"}

<!--en:be6df23a-->
[Analyse des goulets d'étranglement système]{.kicker}

<!--en:0e92e41a-->
Avant d'attacher un réseau de neurones, toujours chronométrer un passage complet sur `train_dataloader()` seul :

<!--en:88677add-->
- **Borne inférieure stricte sur la durée d'une époque :** comme le chargement des données et l'exécution du modèle forment un pipeline producteur-consommateur, aucune époque d'entraînement ne peut jamais s'exécuter plus vite que le chargeur seul.

<!--en:531fcaa9-->
::: {.slide title="Diagnostiquer les goulets d'étranglement du pipeline de données"}

<!--en:4449fc1d-->
[Recouvrement producteur-consommateur]{.kicker}

<!--en:ade3b69c-->
Lorsque des processus CPU d'arrière-plan préchargent le lot $b + 1$ pendant que le GPU calcule sur le lot $b$, le temps réel d'une époque vérifie :

<!--en:432b519e-->
- **Petite taille du lot ($n = 1$ ou $16$) :** le surcoût d'ordonnancement Python par lot domine (`T_load >> T_compute`), sous-alimentant le GPU.

<!--en:953472f5-->
- **Passage à l'échelle des processus :** `num_workers=0` bloque séquentiellement entre deux pas ; dès que $T_{\text{load}} < T_{\text{compute}}$, des processus ouvriers supplémentaires n'apportent plus aucune accélération.

<!--en:55577406-->
::: {.slide title="Visualiser des mini-lots étiquetés avant l'entraînement"}

<!--en:ed2a54a4-->
[Inspection défensive des données]{.kicker}

<!--en:0ed0c665-->
Les bogues silencieux dans les données – correspondances d'étiquettes décalées, axes spatiaux transposés ou canaux brouillés – ne lèvent jamais d'erreur de syntaxe. Toujours tracer d'abord une galerie étiquetée :

<!--en:c9708f00-->
- **Suppression du canal unitaire :** redimensionner `X` en `(-1, *self.resize)` retire l'axe des canaux de longueur $1$, que la forme soit `(n, 1, h, w)` ou `(n, h, w, 1)`.

<!--en:b3690aa4-->
::: {.slide title="Ce que les silhouettes de vêtements prédisent sur les erreurs du modèle"}

<!--en:a2cb3498-->
[Aperçu visuel des erreurs]{.kicker}

<!--en:b1db23f1-->
Afficher les trois premières images de validation de chaque catégorie (une colonne par classe) révèle immédiatement où un classifieur linéaire par gabarits sera mis en difficulté :

<!--en:6550ae41-->
**Groupes de silhouettes :** les pantalons (`1`) et les sacs (`8`) ont des contours indubitables ; les sandales (`5`), les baskets (`7`) et les bottines (`9`) forment un groupe de chaussures ; enfin, les quatre hauts (**t-shirt `0`, pull `2`, manteau `4`, chemise `6`**) partagent des silhouettes rectangulaires presque identiques à la résolution $28 \times 28$.

<!--en:12288d86-->
::: {.slide title="Vérification des acquis : formes, lots et inspection visuelle"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:33f6c107-->
Vérifier sa compréhension du pipeline `FashionMNIST` à travers trois questions pratiques :

<!--en:b16f38c9-->
1. **Nombre de mini-lots :** en passant à `batch_size=256` dans §{sec_softmax_scratch}, combien de mini-lots une époque d'entraînement ($60{,}000$ images) produit-elle, et combien d'images contient le dernier mini-lot ?

<!--en:0d67d6d5-->
2. **Bogues visuels ou numériques :** parmi ces quatre bogues, lesquels une galerie `data.visualize` révèle-t-elle immédiatement à l'œil nu, et lesquels lui échappent : *(a)* étiquettes décalées de $+1$, *(b)* images transposées $(h \leftrightarrow w)$, *(c)* pixels laissés non normalisés dans $[0, 255.0]$, *(d)* chaque image dupliquée deux fois par époque ?

<!--en:1602c854-->
3. **Invariance par suréchantillonnage :** en fixant `resize=(32, 32)` ($1{,}024$ pixels par interpolation bilinéaire $\mathbf{x}' = \mathbf{A}\mathbf{x}$), un classifieur softmax linéaire gagne-t-il en expressivité ?

<!--en:074c68ab-->
**Réponses :** **(1)** $60{,}000 = 234 \times 256 + 96$, soit $235$ mini-lots par époque avec $96$ images dans le dernier lot (la validation compte $39 \times 256 + 16 \to 40$ lots). **(2)** *(a)* et *(b)* sautent aux yeux (titres erronés, vêtements couchés sur le côté) ; *(c)* passe inaperçu car `imshow` recalibre automatiquement `[vmin, vmax]` ; *(d)* exige de vérifier `len(dataloader)`. **(3)** Non : tout score linéaire $\mathbf{w}'^\top(\mathbf{A}\mathbf{x}) + b = (\mathbf{A}^\top\mathbf{w}')^\top\mathbf{x} + b$ est déjà un score linéaire sur les $784$ pixels d'origine.

<!--en:604fe64c-->
::: {.slide title="Résumé : pipeline de données Fashion-MNIST"}

<!--en:27de615d-->
[Résumé de la section]{.kicker}

<!--en:a132a410-->
| Étape du pipeline | Spécification / forme | Enseignement système et modélisation |

<!--en:29bb5206-->
| **Découpage du jeu de données** | $60{,}000$ entraînement / $10{,}000$ validation ($6\text{k} / 1\text{k}$ par classe) | Parfaitement équilibré sur $10$ catégories vestimentaires ; $\approx 188\text{ MB}$ en `float32` |

<!--en:530280f7-->
| **Encodage des pixels** | `uint8` brut $\in [0, 255]$ $\to$ `float32` $\in [0, 1]$ | Fond sombre $= 0$ ; la mise à l'échelle maintient les logits linéaires initiaux $\mathbf{W}^\top\mathbf{x}$ proches de $0$ |

<!--en:afbfee75-->
| **Tenseur de mini-lot `X`** | `(n, 1, 28, 28)` (canaux en premier) ou `(n, 28, 28, 1)` (canaux en dernier), selon le framework | $n = 64 \to 200\text{ KB}$ ; $n = 256 \to 803\text{ KB}$ ; s'aplatit en `(n, 784)` pour les couches linéaires |

<!--en:9b179642-->
| **Vecteur d'étiquettes `y`** | Tenseur entier 1D `(n,)` à valeurs dans $\{0, \ldots, 9\}$ | Stocke directement l'indice de classe commençant à $0$ ; `text_labels` associe les indices aux noms de vêtements |

<!--en:9467e747-->
| **Itération par époque** | $938$ lots pour $n=64$ ($235$ pour $n=256$) | Mélange le jeu d'entraînement à chaque époque ; conserve le dernier lot partiel sans perte de données |

<!--en:afc26c27-->
| **Borne de débit** | $T_{\text{epoch}} \ge \max(T_{\text{load}}, T_{\text{compute}})$ | Toujours chronométrer le chargeur seul ; ajuster `batch_size` et le nombre de processus ouvriers |
