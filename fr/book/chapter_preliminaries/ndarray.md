<!--en:cb1cc458-->
# Manipulation des données

<!--en:5632b2b2-->
Pour accomplir quoi que ce soit en apprentissage automatique, nous avons besoin d'un moyen de stocker et de manipuler efficacement les données en mémoire. Nous commençons par les tableaux à $n$ dimensions, que l'on appelle en apprentissage profond des *tenseurs*.

<!--en:b52a1394-->
Pour comprendre pourquoi des conteneurs de tableaux spécialisés sont indispensables, considérons un seul *mini-lot* (minibatch) de $256$ photographies en niveaux de gris d'une résolution de $28 \times 28$ pixels, contenant $256 \times 28 \times 28 = 200{,}704$ nombres. Les fichiers d'image stockent chaque pixel sous la forme d'un entier dans $\{0, \ldots, 255\}$, que nous ramenons à $[0, 1]$ en divisant par $255$. En Python pur, trois boucles imbriquées exécuteraient $200{,}704$ divisions scalaires distinctes dans l'interpréteur. Dans une bibliothèque de tenseurs, la simple expression `images / 255` fait appel à des noyaux C++ ou CUDA compilés qui divisent les $200{,}704$ nombres en parallèle sur un CPU ou un GPU. Tout au long de l'apprentissage profond, nous opérons sur des tenseurs entiers d'un seul coup plutôt que d'itérer sur des éléments scalaires individuels dans des boucles Python.

<!--en:39c908fa-->
Dans tous les frameworks modernes d'apprentissage profond, la classe de tenseur reflète fidèlement la classe `ndarray` de NumPy :cite:`Harris.Millman.Walt.ea.2020`, avec deux ajouts décisifs :

<!--en:123e4041-->
1. **Accélération matérielle :** les tenseurs des frameworks s'exécutent sur des GPU et des accélérateurs d'IA spécialisés, tandis que NumPy s'exécute sur des CPU.

<!--en:445a944f-->
2. **Différenciation automatique :** les frameworks suivent les calculs effectués sur les tenseurs et calculent automatiquement les gradients par rétropropagation (:numref:`sec_autograd`).

<!--en:83fa9602-->
Dans MXNet, la classe de tenseur est `ndarray`. Nous importons le module de tableaux compatible NumPy de MXNet sous le nom `mnp` (en conservant `np` pour le NumPy standard) ainsi que `npx` (`numpy_extension`), et nous appelons `npx.set_np()` pour activer la sémantique de tenseurs compatible avec NumPy.

<!--en:32babc1e-->
Dans PyTorch, la classe de tenseur est `torch.Tensor`. Nous importons PyTorch (`torch`).

<!--en:c35bf960-->
Dans TensorFlow, la classe de tenseur est `tf.Tensor`. Nous importons TensorFlow sous son alias habituel `tf`.

<!--en:04efb4ec-->
Dans JAX, la classe de tenseur est `jax.Array`. Nous importons `jax` ainsi que son interface de tableaux compatible NumPy `jax.numpy` sous le nom `jnp`.

<!--en:7c5d99a4-->
## Création de tenseurs

<!--en:f0c15e8f-->
### Forme

<!--en:0e43cefb-->
Un tenseur organise des valeurs numériques le long d'un ou de plusieurs *axes*. Un tenseur à un seul axe est un *vecteur*, à deux axes une *matrice*, et à $k > 2$ axes un *tenseur* de $k^\textrm{th}$ *ordre* (son nombre d'axes est son *ordre*, exposé dans le code via `ndim`). Notre mini-lot fil conducteur d'images en niveaux de gris est un tenseur de $4^\textrm{th}$ ordre de forme $(256, 1, 28, 28)$ : l'axe $0$ indexe l'image dans le lot, l'axe $1$ le canal de couleur ($1$ pour les niveaux de gris, $3$ pour le RVB), l'axe $2$ la ligne verticale de pixels et l'axe $3$ la colonne horizontale de pixels.

<!--en:c9c043b0-->
L'appel à `arange(n)` crée un vecteur 1D de valeurs régulièrement espacées de $0$ (inclus) à $n$ (exclu). Les tenseurs nouvellement créés résident par défaut en mémoire centrale pour un calcul sur CPU ; ici, nous demandons des valeurs à virgule flottante sur 32 bits (`float32`) :

<!--en:aad7421d-->
Dans TensorFlow, cette fonction se nomme `tf.range`.

<!--en:06cf7339-->
Chaque valeur d'un tenseur est un *élément*. Nous pouvons interroger le nombre total d'éléments de `x` (sa *taille*) :

<!--en:0f848b6d-->
Dans PyTorch, le nombre total d'éléments est renvoyé par `numel()`.

<!--en:81342bbc-->
Ensuite, nous inspectons le n-uplet de *forme* (shape) du tenseur via `x.shape`, qui indique sa longueur le long de chaque axe (ici un 1-uplet `(12,)` pour notre vecteur à 12 éléments) :

<!--en:406bcdec-->
La :numref:`fig_ndarray_shapes` illustre des tenseurs d'ordres $0$ à $3$. Un nombre isolé, appelé *scalaire*, est un tenseur de $0^\textrm{th}$ ordre dont la forme est vide `()`. Pour tout tenseur, la taille est égale au produit des longueurs de son n-uplet de forme ($256 \times 1 \times 28 \times 28 = 200{,}704$ pour notre mini-lot d'images).

<!--en:3c284b12-->
![Tenseurs à zéro, un, deux et trois axes. La forme énumère la longueur de chaque axe, et la taille est le produit de ces longueurs : 1, 4, 12 et 24 éléments.](../img/ndarray-rank-ladder.svg)

<!--en:3abedce3-->
### Types de données

<!--en:38c45ac0-->
Chaque tenseur porte un *type de données* (`dtype`) qui précise la représentation binaire de chaque élément. Les modèles d'apprentissage profond effectuent l'essentiel de leurs calculs arithmétiques en virgule flottante sur 32 bits (`float32`, $4$ octets par élément, $\approx 7$ chiffres décimaux de précision) ou dans des formats sur 16 bits (`float16` / `bfloat16`, $2$ octets par élément ; voir la :numref:`sec_numerics`). Les pixels bruts d'une image sont généralement stockés sous forme d'entiers non signés sur 8 bits (`uint8`, $1$ octet par pixel pour $\{0, \ldots, 255\}$), de sorte que notre mini-lot de $200{,}704$ pixels occupe $0.2\textrm{ MB}$ en `uint8` et $0.8\textrm{ MB}$ en `float32`.

<!--en:73e23848-->
MXNet utilise `float32` par défaut ; convertissez le type avec `x.astype('int32')`.

<!--en:a05aa3d4-->
`torch.arange` utilise `int64` par défaut sur des arguments entiers ; convertissez le type avec `x.to(torch.int32)`.

<!--en:d7d18414-->
`tf.range` utilise `int32` par défaut sur des arguments entiers ; convertissez le type avec `tf.cast(x, tf.int32)`.

<!--en:80509d43-->
`jnp.arange` utilise `int32` par défaut sur des arguments entiers ; convertissez le type avec `x.astype(jnp.int32)`.

<!--en:a1451368-->
### Valeurs initiales

<!--en:a73dab82-->
Les fonctions `zeros` et `ones` construisent un tenseur de n'importe quelle forme rempli de $0$ ou de $1$ (utilisé pour les biais ou les tampons) :

<!--en:67eb9f20-->
Les poids d'un réseau de neurones sont généralement initialisés en échantillonnant leurs éléments indépendamment selon une distribution de probabilité (:numref:`sec_numerical_stability`). Ci-dessous, nous tirons une matrice $3 \times 4$ selon une loi normale centrée réduite (moyenne $0$, écart-type $1$) :

<!--en:9943c1e2-->
Les nombres aléatoires engendrés par ordinateur sont *pseudo-aléatoires* : un algorithme déterministe les calcule à partir d'une *graine* (seed) entière, si bien que repartir de la même graine reproduit exactement la même suite (`a` et `c` ci-dessous coïncident, contrairement à `b`) :

<!--en:f3a59237-->
MXNet réinitialise son générateur global via `mnp.random.seed`.

<!--en:7c122650-->
PyTorch réinitialise son générateur global via `torch.manual_seed`.

<!--en:019626e5-->
TensorFlow réinitialise son générateur global via `tf.random.set_seed`.

<!--en:847f739a-->
JAX est purement fonctionnel et ne possède pas d'état aléatoire global : chaque fonction aléatoire prend une *clé* PRNG explicite, et `jax.random.split` en déduit de nouvelles sous-clés indépendantes de manière déterministe. Ci-dessous, `c` réutilise `key_a` et reproduit donc `a`.

<!--en:2784729a-->
Lorsque nous connaissons à l'avance les éléments exacts d'un petit tenseur, nous pouvons le construire directement à partir de listes Python imbriquées (en créant ici une matrice $3 \times 4$ où la liste externe fournit les trois lignes et chaque liste interne fournit quatre colonnes) :

<!--en:d5df7d75-->
Enfin, nous construisons notre mini-lot synthétique fil conducteur `images` de forme `(256, 1, 28, 28)` et de type `uint8`, rempli d'entiers aléatoires dans $\{0, \ldots, 255\}$ :

<!--en:61162d7f-->
## Redimensionnement et indexation

<!--en:78c24351-->
### Redimensionnement

<!--en:09daef49-->
L'appel à `reshape` reconfigure les axes d'un tenseur tout en conservant son nombre d'éléments et son ordre ligne par ligne (row-major) en mémoire (:numref:`fig_ndarray_reshape`). Ici, nous redimensionnons notre vecteur `x` à 12 éléments en une matrice `X` de taille $3 \times 4$ :

<!--en:d9ea25c5-->
![Redimensionnement d'un vecteur de 12 éléments en une matrice $3 \times 4$. Les éléments conservent leur ordre et remplissent la matrice une ligne à la fois.](../img/ndarray-reshape.svg)

<!--en:b9d1a50b-->
Comme la taille totale est fixée, passer `-1` pour une dimension permet au framework d'en déduire automatiquement la longueur ; par exemple, nous pouvons aplatir notre mini-lot d'images $(256, 1, 28, 28)$ en une matrice $(256, 784)$ comportant une image par ligne :

<!--en:05c1e3a7-->
Dans TensorFlow, `reshape` est une fonction `tf.reshape(x, (-1, 4))`.

<!--en:ddcd8c3c-->
L'indexation avec `None` insère à cette position un nouvel axe singleton de longueur $1$, tandis que `squeeze` supprime un axe de longueur $1$ :

<!--en:dae7f07d-->
Dans PyTorch, `image.unsqueeze(0)` insère également un axe singleton à la position `0`.

<!--en:fef7814a-->
Dans TensorFlow, `squeeze` s'appelle via `tf.squeeze`.

<!--en:5f2e805b-->
Un redimensionnement conserve les éléments dans leur ordre et ne fait que les regrouper : il ne peut donc jamais échanger deux axes. Certaines bibliothèques attendent un mini-lot d'images avec l'axe des canaux en dernier, sous la forme $(256, 28, 28, 1)$. Pour y parvenir à partir de notre mini-lot $(256, 1, 28, 28)$, il faut déplacer l'axe $1$ à la fin. Il s'agit d'une *transposition* : nous énumérons les anciens axes dans leur nouvel ordre, ici $(0, 2, 3, 1)$. Une matrice ne possède qu'un seul réordonnancement de ce type, l'échange des lignes et des colonnes, noté `X.T`. Comparons-le avec un redimensionnement vers la même forme :

<!--en:7d9d078c-->
Dans PyTorch, la méthode qui réordonne tous les axes se nomme `permute` ; `transpose(i, j)` n'échange que les deux axes `i` et `j`.

<!--en:d3fb23c4-->
Dans TensorFlow, `tf.transpose(x, perm)` reçoit le nouvel ordre des axes via `perm`, et `tf.transpose(X)` remplace `X.T`.

<!--en:4cdf3ff5-->
Les deux matrices sont de taille $4 \times 3$, mais le redimensionnement lit toujours $0, 1, 2, \ldots$ le long de ses lignes, tandis que la transposition a transformé les lignes de `X` en colonnes. Comme les formes concordent, écrire un redimensionnement là où l'on voulait une transposition ne lève aucune erreur : cela transmet simplement les bons nombres aux mauvais endroits à la couche suivante.

<!--en:38f55b42-->
### Indexation et découpage en tranches

<!--en:48cffdf7-->
On accède aux éléments et aux sous-tenseurs par indexation entière commençant à $0$ (les indices négatifs comptent à rebours depuis la fin) et par tranches semi-ouvertes `start:stop` (`start` inclus, `stop` exclu), séparées par des virgules d'un axe à l'autre :

<!--en:9df70605-->
Remarquez la différence de forme (:numref:`fig_ndarray_index`) : un indice entier (`X[-1]`) réduit cet axe et renvoie un vecteur de forme `(4,)`, tandis qu'une tranche (`X[1:3]`) préserve l'axe et renvoie une matrice de forme `(2, 4)`.

<!--en:6db876ee-->
![Indexation d'une matrice $3 \times 4$. L'indice entier `X[-1]` sélectionne la dernière ligne et supprime l'axe 0, laissant la forme $(4,)$. La tranche `X[1:3]` sélectionne les lignes 1 et 2 et conserve l'axe 0, laissant la forme $(2, 4)$.](../img/ndarray-index-read.svg)

<!--en:2d211507-->
Sur notre mini-lot d'images de forme $(256, 1, 28, 28)$, `images[0]` extrait la première image $(1, 28, 28)$, `images[:32]` découpe les $32$ premières images $(32, 1, 28, 28)$ et `images[:, 0, 14, 14]` extrait le pixel central sur l'ensemble des $256$ images $(256,)$ :

<!--en:ed556481-->
Nous pouvons également indexer un tenseur à l'aide de *tenseurs d'indices entiers* (*collecte*, ou gather) : passer deux tenseurs entiers 1D `rows = (0, 1, 2)` et `cols = (3, 0, 2)` sélectionne les éléments `(0, 3)`, `(1, 0)` et `(2, 2)` :

<!--en:2d74d7e4-->
Dans TensorFlow, `tf.gather(X, cols, batch_dims=1)` collecte l'élément `cols[i]` dans chaque ligne `i` de `X` :

<!--en:5937e24b-->
De même, une comparaison élément par élément produit un *masque booléen* de valeurs `True`/`False` (combinables avec `&`, `|`, `~`). L'indexation `X[mask]` extrait tous les éléments où `mask` vaut `True` dans un vecteur 1D aplati :

<!--en:dcd81acb-->
Comme la longueur de sortie de `X[mask]` dépend des données, l'indexation par masque booléen ne fonctionne qu'en mode immédiat (eager) ; à l'intérieur de fonctions compilées avec `jax.jit`, utilisez `jnp.where`.

<!--en:bafd1481-->
Lorsque nous souhaitons au contraire préserver la forme $3 \times 4$ de `X`, `where(mask, X, 0)` sélectionne les valeurs de `X` partout où `mask` vaut `True` et remplit toutes les autres positions avec `0` :

<!--en:f0185de3-->
La :numref:`fig_ndarray_gather_mask` présente côte à côte ces trois modes de sélection. Ils se distinguent par la forme renvoyée : les tenseurs d'indices donnent un élément par ligne, un masque donne un vecteur dont la longueur dépend des données et `where` donne un tenseur de même forme que `X`.

<!--en:e717b5a8-->
![Sélection d'éléments de la matrice $3 \times 4$ `X`. (a) Les tenseurs d'indices `rows = (0, 1, 2)` et `cols = (3, 0, 2)` sélectionnent un élément dans chaque ligne. (b) Le masque `(X > 2) & (X < 8)` extrait sous forme de vecteur les cinq éléments compris entre $2$ et $8$, tandis que `where` conserve la forme de `X` et écrit $0$ partout ailleurs.](../img/ndarray-gather-mask.svg)

<!--en:57724fb4-->
### Écriture d'éléments

<!--en:b6598b00-->
La possibilité d'écraser un tenseur sur place dépend de la conception du framework :

<!--en:50b5bbc2-->
Les tenseurs MXNet sont *mutables* : `X[i, j] = val` écrase la mémoire sur place. Nous affectons `17` à `X[1, 2]` (indice plat $6$) et inspectons à la fois `X` et `x` :

<!--en:0b9633b1-->
Les tenseurs PyTorch sont *mutables* : `X[i, j] = val` écrase la mémoire sur place. De plus, `reshape` a renvoyé une *vue* (view) sans copie partageant le tampon d'origine, si bien que modifier `X` modifie également `x`. Nous affectons `17` à `X[1, 2]` (indice plat $6$) et inspectons à la fois `X` et `x` :

<!--en:0488a7c8-->
Les tenseurs TensorFlow sont *immuables*. Les paramètres apprenables résident dans des conteneurs `tf.Variable` mutables mis à jour via `.assign()` :

<!--en:eebb9866-->
Les tableaux JAX sont *immuables*. JAX fournit des mises à jour fonctionnelles `X.at[1, 2].set(17)`, qui renvoient un nouveau tableau tout en laissant `X` inchangé :

<!--en:11d7ab24-->
Dans MXNet, `x[6]` reste égal à `6.0` car `reshape` a alloué une copie.

<!--en:77417afe-->
Dans PyTorch, `x[6]` est passé à `17.` car `reshape` a renvoyé une vue partageant son stockage avec `x`.

<!--en:d835c242-->
Un découpage en tranche du côté gauche d'une affectation modifie tout un bloc d'un seul coup :

<!--en:b10e1541-->
## Opérations

<!--en:8b8c8f75-->
### Opérations élément par élément

<!--en:6bbaa75f-->
Les opérateurs arithmétiques binaires standard (`+`, `-`, `*`, `/`, `**`) étendent l'arithmétique scalaire pour agir indépendamment sur chaque paire d'éléments correspondants de deux tenseurs `x` et `y` de même forme :

<!--en:c562e2d2-->
Les fonctions mathématiques unaires telles que `exp` s'appliquent de même élément par élément, en calculant $e^{x_i}$ pour chaque élément de `x` :

<!--en:8ccf5103-->
La division de notre mini-lot `uint8` `images` par `255` remet à l'échelle les $200{,}704$ pixels d'un seul coup et promeut le résultat en `float32` :

<!--en:d729dbe7-->
Les opérateurs relationnels tels que `x == y` agissent eux aussi élément par élément, renvoyant un tenseur booléen valant `True` aux positions où `x` et `y` coïncident (ici uniquement à l'indice $1$, où tous deux valent `2.0`) :

<!--en:7a68e3f5-->
La somme d'un tenseur via `sum()` réduit tous ses éléments en un unique scalaire ($1 + 2 + 4 + 8 = 15$ pour `x`) ; comme `True` compte pour $1$ et `False` pour $0$, sommer le masque booléen `(x == y).sum()` compte le nombre d'éléments identiques :

<!--en:b24309b1-->
Dans TensorFlow, utilisez `tf.reduce_sum` (après avoir converti les booléens via `tf.cast`).

<!--en:2b732c2e-->
### Broadcasting

<!--en:3fe4c267-->
Nous combinons souvent des tenseurs de formes *différentes*, par exemple en ajoutant un vecteur de biais `v` à 4 éléments à chaque ligne d'une matrice `X` de taille $3 \times 4$ :

<!--en:d3423cf8-->
Plutôt que de matérialiser des copies physiques, les bibliothèques de tenseurs appliquent une règle de *broadcasting* (diffusion automatique des dimensions) en deux étapes :

<!--en:caf27bbf-->
1. **Aligner les formes par la droite :** ajouter des $1$ à gauche du n-uplet de forme du tenseur d'ordre inférieur jusqu'à ce que les deux formes aient la même longueur. Deux dimensions alignées sont compatibles si elles sont égales ou si l'une d'elles vaut $1$.

<!--en:7e123c16-->
2. **Étirer les axes singletons :** répliquer virtuellement tout axe de longueur $1$ pour atteindre la longueur $k > 1$ de l'autre tenseur sans copier la mémoire, puis appliquer l'opération élément par élément.

<!--en:8b7c4d65-->
Pour observer l'étirement simultané des deux tenseurs (:numref:`fig_ndarray_broadcasting`), construisons un vecteur colonne `a` de taille $3 \times 1$ et un vecteur ligne `b` de taille $1 \times 2$ :

<!--en:5a2b7ca2-->
![Le broadcasting étire les axes de longueur 1. La colonne `a` de forme $(3, 1)$ et la ligne `b` de forme $(1, 2)$ sont toutes deux étendues à la forme $(3, 2)$ (en tirets : copies virtuelles) avant l'addition élément par élément.](../img/ndarray-broadcasting.svg)

<!--en:4a389b60-->
L'addition `a + b` réplique virtuellement `a` sur deux colonnes et `b` sur trois lignes afin de produire la matrice $3 \times 2$ de toutes les sommes deux à deux $a_{i0} + b_{0j}$ :

<!--en:695f8011-->
Si une paire de dimensions alignées diffère sans qu'aucune ne vaille $1$ (comme `(3, 2)` et `(2, 3)`), le broadcasting lève une erreur :

<!--en:76ab211e-->
Nous affichons la dernière ligne récapitulative de l'exception de MXNet :

<!--en:72f2a96e-->
Nous affichons le nom de la classe d'exception :

<!--en:feb6393f-->
Ainsi, soustraire une image moyenne $(28, 28)$ de `images` de forme $(256, 1, 28, 28)$ s'étend proprement par broadcasting en $(1, 1, 28, 28)$, tandis qu'ajouter un vecteur par image de forme $(256,)$ à des images aplaties $(256, 784)$ échoue à moins de le redimensionner en colonne $(256, 1)$.

<!--en:e3d748fe-->
Un message d'erreur est l'issue la plus favorable. Soustraire des étiquettes de forme $(3,)$ à des prédictions de forme $(3, 1)$ est licite selon les mêmes règles et renvoie une matrice $3 \times 3$ de toutes les différences deux à deux là où nous voulions trois erreurs (:numref:`fig_ndarray_broadcast_bug`). Une perte moyennée sur cette matrice reste un simple nombre : rien ne paraît donc anormal jusqu'au moment où le modèle échoue à apprendre.

<!--en:348de320-->
![Broadcasting sans message d'erreur. (a) Les prédictions `y_hat` de forme $(3, 1)$ moins les étiquettes `y` de forme $(3,)$ produisent les neuf différences deux à deux ; seule la diagonale (trait plein) contient les trois erreurs recherchées. (b) Une fois `y` redimensionné en $(3, 1)$, la même soustraction renvoie ces trois erreurs et rien d'autre.](../img/ndarray-broadcast-bug.svg)

<!--en:51414c62-->
### Concaténation

<!--en:64c43707-->
`concatenate` (ou `cat` / `concat`) assemble des tenseurs bout à bout le long d'un axe *existant* (tous les autres axes doivent avoir la même longueur) : assembler deux matrices $3 \times 4$ `X` et `Y` le long de `axis=0` empile leurs lignes en une forme `(6, 4)`, tandis que `axis=1` accole leurs colonnes en une forme `(3, 8)` :

<!--en:a7c40ec8-->
À l'inverse, `stack` réunit des tenseurs de même forme le long d'un *nouvel* axe, regroupant `X` et `Y` en un tenseur de $3^\textrm{rd}$ ordre de forme `(2, 3, 4)` par défaut (`axis=0`) ou `(3, 4, 2)` lorsqu'on les empile le long de `axis=2` :

<!--en:b21e55fe-->
## Mémoire et conversion

<!--en:baec9e9b-->
### Allocation et mises à jour sur place

<!--en:e06c866f-->
Les expressions standard telles que `Y = Y + X` allouent un nouveau tampon et réassocient `Y` à la nouvelle adresse, comme le vérifie la fonction `id()` de Python :

<!--en:8904224b-->
Pour des modèles comptant plusieurs gigaoctets de paramètres, les allocations superflues gaspillent de la bande passante mémoire et peuvent laisser d'autres références pointer vers des tampons obsolètes (en revanche, lors des passes avant, vous ne devez pas écraser des activations encore nécessaires à la différenciation automatique ; voir la :numref:`sec_autograd`).

<!--en:bf156b68-->
Dans MXNet et PyTorch, l'affectation par tranche `Z[:] = X + Y` écrit le résultat dans un tampon préalloué existant `Z`, de sorte que `id(Z)` ne change jamais :

<!--en:3e69c8f9-->
Dans TensorFlow, `Z.assign(X + Y)` met à jour sur place un tampon `tf.Variable` mutable `Z`, de sorte que `id(Z)` demeure inchangé :

<!--en:50bc6933-->
Dans JAX, les tableaux sont immuables ; la réutilisation des tampons est gérée automatiquement par le compilateur XLA sous `@jax.jit`.

<!--en:b07ca996-->
Lorsque l'ancienne valeur de `X` n'est plus nécessaire, l'affectation augmentée `X += Y` demande que la somme soit écrite dans `X` lui-même ; `id(X)` indique si le framework a pu le faire :

<!--en:b2f311d8-->
`id(X) == before` vaut `True` : `X` a été mis à jour sur place.

<!--en:e8b95dcd-->
Comme `X` est un tenseur immuable, `id(X) == before` vaut `False`.

<!--en:8a0a218d-->
### Conversion vers d'autres objets Python

<!--en:9a9b9877-->
La conversion entre les tenseurs d'un framework et les tableaux NumPy est courante à l'interface avec les bibliothèques de tracé ou de données, mais les frameworks diffèrent selon que la conversion partage la mémoire ou effectue une copie :

<!--en:c84a8f6e-->
`X.asnumpy()` et `mnp.array(A)` allouent chacun une copie indépendante ; après l'écriture ci-dessous, `X[0, 0]` et `B[0, 0]` restent donc inchangés.

<!--en:9ea05b86-->
Sur le CPU, `X.numpy()` et `torch.from_numpy(A)` **partagent exactement le même tampon mémoire sous-jacent**, de sorte que modifier l'un sur place modifie immédiatement l'autre : après l'écriture ci-dessous, `X[0, 0]` et `B[0, 0]` passent tous deux à `100.0`.

<!--en:7c39c1e3-->
`X.numpy()` et `tf.constant(A)` allouent chacun une copie indépendante ; après l'écriture ci-dessous, `X[0, 0]` et `B[0, 0]` restent donc inchangés.

<!--en:4550f68d-->
`jax.device_get(X)` renvoie un tableau NumPy en lecture seule (potentiellement sans copie sur CPU), et `jax.device_put(A)` le retransfère. Comme la vue NumPy est en lecture seule, l'écriture ci-dessous lève une `ValueError`.

<!--en:7712ee82-->
Nous pouvons vérifier si `A`, `B` et `X` partagent la mémoire en écrasant `A[0, 0] = 100` dans le tableau NumPy puis en inspectant `X[0, 0]` et `B[0, 0]` :

<!--en:bd861d87-->
Pour extraire un tenseur à un seul élément (d'ordre $0^\textrm{th}$) vers un `float` ou un `int` Python (par exemple lors de la journalisation de la perte scalaire), appelez `.item()`, `float()` ou `int()`, en notant que cette opération oblige le CPU à se synchroniser avec tous les noyaux GPU en attente :

<!--en:d3669e77-->
Pour extraire un tenseur à un seul élément (d'ordre $0^\textrm{th}$) vers un `float` ou un `int` Python (par exemple lors de la journalisation de la perte scalaire), appelez `.numpy()`, `float()` ou `int()`, en notant que cette opération oblige le CPU à se synchroniser avec tous les noyaux GPU en attente :

<!--en:dd106620-->
> **Conseil : explorer les API des frameworks.** Chaque fois que vous rencontrez un module ou une fonction inconnus, utilisez `dir(obj)` (ou la complétion par la touche Tab) pour lister les attributs disponibles, `help(fn)` ou `fn?` dans Jupyter pour inspecter sa signature et sa chaîne de documentation (et `fn??` pour afficher son code source Python), puis vérifiez votre compréhension sur une minuscule entrée de test dont vous pouvez prédire la sortie attendue à la main.

<!--en:30ac03ff-->
## Résumé

<!--en:dbea8ceb-->
Les tenseurs stockent les entrées, les paramètres, les activations et les gradients sous forme de tableaux à $n$ dimensions caractérisés par un attribut `shape` et un attribut `dtype`. Le code d'apprentissage profond exprime les calculs sur des tenseurs entiers d'un seul coup, en remettant à l'échelle les $200{,}704$ pixels d'un mini-lot en une seule opération compilée (`images / 255`). Nous reconfigurons les axes avec `reshape`, extrayons ou modifions des sous-ensembles à l'aide d'indices entiers, de tranches et de masques booléens (`where`), assemblons des tenseurs avec `concatenate` et `stack`, et combinons des tenseurs de formes différentes par *broadcasting* (en alignant les formes par la droite et en étirant les axes singletons). Enfin, là où les tenseurs sont mutables, les mises à jour sur place (`Z[:] = ...`, `X += Y`) réutilisent la mémoire ; sinon, des conteneurs mutables ou le compilateur assurent ce rôle.

<!--en:2294243a-->
## Exercices

<!--en:04c3f832-->
1. [code] **Axes déduits lors d'un redimensionnement.** Supposons qu'un mini-lot de $n$ images en niveaux de gris de résolution $28 \times 28$ arrive sous la forme d'un tenseur de forme $(n, 1, 28, 28)$, et que chaque image doive être aplatie en un vecteur ligne de $784$ valeurs de pixels. Vérifiez chacune des prédictions ci-dessous en code :
    1. Prédisez la forme de sortie obtenue en redimensionnant le mini-lot en `(-1, 784)` par rapport à `(256, -1)`, d'abord pour un mini-lot complet de $n = 256$ images, puis pour le dernier mini-lot plus petit d'une époque contenant $n = 100$ images. Laquelle des deux formes cibles fonctionne de manière fiable pour *n'importe quelle* taille du lot $n$ ?
    1. Supposons que les images aient été chargées par erreur au format RVB à 3 canaux, de forme $(n, 3, 28, 28)$. Que se passe-t-il lorsque vous redimensionnez ce tenseur en `(-1, 784)` ? L'appel `reshape(-1, 784)` détecte-t-il l'erreur sur le nombre de canaux, ou brouille-t-il silencieusement la dimension du lot ?

<!--en:f62268d4-->
2. [code] **Formes obtenues par broadcasting et bogues silencieux.** Le broadcasting aligne deux n-uplets de forme par la droite.
    1. Construisez deux tenseurs `a` et `b` de $3^\textrm{rd}$ ordre dont les formes diffèrent sur chacun de leurs axes tout en restant compatibles pour le broadcasting. Prédisez la forme de `a + b` à la main, puis exécutez le code pour vérifier votre prédiction.
    1. Un modèle de régression produit une colonne de prédictions `y_hat` de forme $(5, 1)$ pour cinq exemples dont les cibles de vérité terrain `y` sont stockées sous forme d'un vecteur 1D de forme $(5,)$. Prédisez la forme du résidu `y_hat - y`. Ensuite, placez `[0.0, 1.0, 2.0, 3.0, 4.0]` dans `y` et posez `y_hat = y.reshape(5, 1)` afin que chaque prédiction soit strictement égale à sa vraie étiquette. Calculez la moyenne des carrés des éléments de `y_hat - y`, expliquez pourquoi cette « erreur quadratique moyenne » est non nulle alors même que les prédictions sont parfaites, et montrez comment redimensionner `y` (ou `y_hat`) pour que chaque prédiction ne soit comparée qu'à sa propre étiquette.

<!--en:dee00484-->
2. [code] **Formes obtenues par broadcasting et bogues silencieux.** Le broadcasting aligne deux n-uplets de forme par la droite.
    1. Construisez deux tenseurs `a` et `b` de $3^\textrm{rd}$ ordre dont les formes diffèrent sur chacun de leurs axes tout en restant compatibles pour le broadcasting. Prédisez la forme de `a + b` à la main, puis exécutez le code pour vérifier votre prédiction.
    1. Un modèle de régression produit une colonne de prédictions `y_hat` de forme $(5, 1)$ pour cinq exemples dont les cibles de vérité terrain `y` sont stockées sous forme d'un vecteur 1D de forme $(5,)$. Prédisez la forme du résidu `y_hat - y`. Ensuite, placez `[0.0, 1.0, 2.0, 3.0, 4.0]` dans `y` et posez `y_hat = tf.reshape(y, (5, 1))` afin que chaque prédiction soit strictement égale à sa vraie étiquette. Calculez la moyenne des carrés des éléments de `y_hat - y`, expliquez pourquoi cette « erreur quadratique moyenne » est non nulle alors même que les prédictions sont parfaites, et montrez comment redimensionner `y` (ou `y_hat`) pour que chaque prédiction ne soit comparée qu'à sa propre étiquette.

<!--en:7d1c39d7-->
3. [code] **Limites arithmétiques des types de données.** Les pixels bruts de `images` sont stockés sous forme d'entiers non signés sur 8 bits (`uint8`), tandis que les couches d'un réseau de neurones calculent en virgule flottante (`float32`).
    1. Prédisez le résultat numérique de l'ajout de `100` à un élément de tenseur `uint8` contenant la valeur `200`, et vérifiez votre prédiction en code. Expliquez pourquoi ce repliement modulo se produit, et montrez comment éclaircir la première image de `images` de $100$ niveaux d'intensité (par saturation ou par promotion de type) sans dépassement de capacité entier.
    1. Un nombre IEEE 754 `float32` alloue $24$ bits de précision à la mantisse (significande). Expliquez pourquoi `float32` peut représenter exactement tous les entiers consécutifs jusqu'à $2^{24} = 16{,}777{,}216$, et vérifiez en code que l'évaluation de `float32(2**24) + float32(1)` laisse le nombre inchangé à $16{,}777{,}216$. Si une boucle d'entraînement accumule le nombre total d'exemples ou de jetons traités dans un compteur scalaire `float32` (en l'incrémentant de $1$ à chaque fois), au bout de combien d'exemples le compteur se figera-t-il complètement, et quel type de données faut-il utiliser à la place ?

<!--en:b7e3d5e9-->
4. [code] **Composition sur place.** ● Évaluez `(A + B) * (-A / 2)` pour deux tenseurs `float32` `A` et `B` de même forme *sans allouer aucun tenseur intermédiaire*, en utilisant uniquement les méthodes sur place de PyTorch (`add_`, `div_`, `neg_`, `mul_`) ou les arguments nommés `out=`. Confirmez que `A.data_ptr()` et `B.data_ptr()` restent inchangés et que le résultat final correspond à l'expression hors place `(A + B) * (-A / 2)`. Expliquez pourquoi écrire `A[:] = A + B` ne respecterait *pas* l'exigence d'absence totale d'allocation temporaire.

    *Adapté de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problème 35.*

<!--en:82846945-->
4. [code] **Composition sur place.** ● Évaluez `(A + B) * (-A / 2)` pour deux tableaux `float32` `A` et `B` de même forme *sans allouer aucun tableau intermédiaire*, en utilisant uniquement les opérateurs d'affectation augmentée sur place `+=`, `*=` et `/=`. Confirmez que le résultat final correspond à l'expression hors place `(A + B) * (-A / 2)`, et expliquez pourquoi écrire `A[:] = A + B` ne respecterait *pas* l'exigence d'absence totale d'allocation temporaire.

    *Adapté de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problème 35.*

<!--en:1c47aae5-->
4. [code] **Composition sur place.** ● Comme les tenseurs ordinaires de TensorFlow sont immuables, chaque opérateur arithmétique alloue un nouveau tenseur. Enveloppez deux tenseurs `float32` `A` et `B` de même forme dans des conteneurs `tf.Variable` et calculez `(A + B) * (-A / 2)` de sorte que le résultat final soit stocké dans l'une des deux variables, à l'aide de `assign`, `assign_add` et des méthodes associées sur les variables. Énumérez chaque étape de votre calcul, identifiez quelles étapes allouent malgré tout un `Tensor` temporaire en exécution immédiate, et expliquez pourquoi l'exécution immédiate ne peut pas éliminer ces variables temporaires sans compilation de graphe via `@tf.function`.

    *Adapté de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problème 35.*

<!--en:75c3d141-->
4. [code] **Composition sur place et fusion par le compilateur.** ● Comme les tableaux JAX sont immuables, chaque opération arithmétique immédiate alloue un nouveau tableau. Écrivez `(A + B) * (-A / 2)` à l'intérieur d'une fonction Python `f(A, B)` et comptez combien de tableaux intermédiaires l'évaluation immédiate crée. Compilez ensuite `f` avec `jax.jit(f)` et inspectez le programme HLO abaissé via `jax.jit(f).lower(A, B).compile().as_text()` pour observer combien de noyaux fusionnés subsistent. Comparez cette exécution compilée à une implémentation NumPy mutable sur place qui écrase `A` : quelles allocations intermédiaires immédiates `jax.jit` élimine-t-il automatiquement, et dans quel cas la fonction compilée alloue-t-elle encore un tampon de sortie (sauf si `donate_argnums` est précisé) ?

    *Adapté de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problème 35.*

<!--en:3354eba6-->
5. [code] **Boucles Python contre broadcasting.** ● Soit un vecteur 1D `a` de $200$ éléments et un vecteur 1D `b` de $300$ éléments ; nous souhaitons calculer la matrice $200 \times 300$ des différences absolues deux à deux $D$ de coefficients $d_{ij} = |a_i - b_j|$.
    1. Calculez d'abord $D$ à l'aide de deux boucles Python `for` imbriquées, puis à l'aide d'une unique soustraction par broadcasting après avoir redimensionné `a` en `(200, 1)` et `b` en `(1, 300)`. Vérifiez que les deux matrices concordent numériquement, mesurez le temps réel d'exécution de chaque méthode et indiquez le facteur d'accélération obtenu.
    1. Même si le broadcasting évite de copier les entrées `a` et `b`, la matrice de sortie $D$ doit tout de même être matérialisée en mémoire. Combien de mégaoctets $D$ occupe-t-elle en `float32` si `a` et `b` contiennent chacun $10{,}000$ éléments ? Quel enseignement cela donne-t-il quant au pic d'empreinte mémoire des opérations externes par broadcasting ?

<!--en:04aaf7ed-->
[Discussions](https://d2l.discourse.group/t/26)

<!--en:217ad141-->
[Discussions](https://d2l.discourse.group/t/27)

<!--en:effab0b9-->
[Discussions](https://d2l.discourse.group/t/187)

<!--en:0bdbb840-->
[Discussions](https://d2l.discourse.group/t/17966)

<!--en:b99fff1d-->
Les tenseurs : mémoire contiguë, vues géométriques et calcul parallèle<br>**tampons de stockage · formes et dtypes · vues sans copie · broadcasting · gestion de la mémoire**

<!--en:778c16ef-->
::: {.slide title="Pourquoi des tenseurs ? Des pointeurs Python aux noyaux parallèles"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:14675fec-->
- **Échelle d'un lot :** un lot Fashion-MNIST de 256 images ($28 \times 28$) contient $200{,}704$ pixels ; les réseaux modernes mettent à jour des milliards de paramètres à chaque pas.

<!--en:a173f09f-->
- **Listes Python (`PyObject*`) :** suivre des pointeurs de 8 octets vers des boîtes de 24 octets dispersées sur le tas provoque des défauts de cache et un surcoût de boucle dans l'interpréteur.

<!--en:5d595ca8-->
- **Tampons de tenseurs contigus :** des valeurs non emballées (`uint8`, `float32`, `bfloat16`) se suivent côte à côte en RAM/HBM et alimentent un seul noyau CPU/GPU vectorisé avec différenciation automatique.

<!--en:e0196559-->
::: {.slide title="Le modèle mental unificateur : tampon de stockage + en-tête de métadonnées"}

<!--en:c5ccffef-->
[Vue système]{.kicker}

<!--en:0b79e11b-->
Chaque tenseur associe un **tampon de stockage 1D contigu** à un petit **en-tête de métadonnées** (`shape`, `strides`, `offset`, `dtype`) :

<!--en:27b4502e-->
- **Vues à pas d'indexation en $O(1)$** (tranches `X[1:3]`, transposition, broadcasting $s_r = 0$ et `reshape` contigu lorsque les vues sont prises en charge) : création d'un nouvel en-tête sur le *même* tampon.

<!--en:bba10d25-->
- **Allocations en $O(N)$** (`X + Y`, collecte, masque, `cat`) : écriture d'un tout nouveau tampon.

<!--en:505a1df8-->
::: {.slide title="Axes, ordre (rang) et forme"}

<!--en:d710c13a-->
[Géométrie]{.kicker}

<!--en:649036ed-->
- **L'ordre (rang)** est le nombre d'axes ; la **forme** énumère la longueur de chaque axe ; la **taille** est leur produit :
  - **Scalaire 0D `()`** (p. ex. perte $\mathcal{L}$) $\;\to\;$ **vecteur 1D `(d,)`** (biais $\mathbf{b}$) $\;\to\;$ **matrice 2D `(n, d)`** (poids $\mathbf{W}$).
  - **Lot d'images 4D `(N, C, H, W)` :** le mini-lot fil conducteur Fashion-MNIST `(256, 1, 28, 28)` contient $256 \times 1 \times 28 \times 28 = 200{,}704$ pixels.

<!--en:0239f042-->
::: {.slide title="Créer un tenseur et inspecter ses métadonnées"}

<!--en:e0590469-->
[Prise en main]{.kicker}

<!--en:78966a08-->
- `arange(n)` alloue un tenseur 1D de $n$ valeurs séquentielles $[0, 1, \ldots, n-1]$ dans un unique tampon contigu.

<!--en:d5a67abd-->
- Lors du débogage d'un modèle, vérifier `.shape` (longueurs des axes) et le nombre d'éléments (`.numel()` ou `.size`, toujours égal à $\prod_r d_r$).

<!--en:4bb85d14-->
::: {.slide title="Les types de données contrôlent précision, plage dynamique et empreinte mémoire"}

<!--en:f7d5e909-->
[Types de données]{.kicker}

<!--en:839cbf66-->
- **`float32` (4 o) :** type par défaut pour les poids principaux, les gradients et les réductions de perte ($4\text{ GB} / 10^9$ paramètres).

<!--en:2b63bbe6-->
- **`bfloat16` (2 o) :** conserve l'exposant sur 8 bits de `float32` (**même plage dynamique**, évitant le dépassement de capacité) tout en réduisant de moitié le trafic HBM pour les produits matriciels sur Tensor Cores.

<!--en:95e43866-->
- **`uint8` (1 o) et `int64` (8 o) :** pixels d'image bruts compacts ($0\ldots 255$) et indices exacts de classes ou de jetons.

<!--en:c2465420-->
::: {.slide title="Construction déterministe contre initialisation aléatoire des poids"}

<!--en:1580e77b-->
[Initialisation]{.kicker}

<!--en:991cb1e8-->
- **Constantes et littéraux :** `zeros` et `ones` allouent des tampons fixes pour les biais, les masques de remplissage et les accumulateurs ; les listes Python construisent de petites tables de correspondance.

<!--en:a87d0f07-->
- **Pourquoi les poids doivent être aléatoires :** si tous les neurones d'une couche partaient avec des poids identiques, chaque neurone calculerait exactement la même activation et recevrait exactement le même gradient. Échantillonner selon $\mathcal{N}(0, 1)$ (`randn`) brise la symétrie.

<!--en:b4a8e734-->
::: {.slide title="Aléa reproductible : graines et état du PRNG" except="jax"}

<!--en:0101bb1c-->
[Reproductibilité]{.kicker}

<!--en:f9f8aa19-->
- L'entraînement utilise l'aléatoire partout : initialisation des poids, mélange des mini-lots, masques de dropout et augmentation de données.

<!--en:f73a242e-->
- Les générateurs de nombres pseudo-aléatoires (PRNG) sont des automates déterministes : réinitialiser la **graine** reproduit la suite exacte des tirages pour des expériences répétables.

<!--en:3122909d-->
- **État global :** le framework fait avancer un générateur à état à chaque tirage, si bien qu'une graine fige toute la suite qui en découle.

<!--en:4a47b9ac-->
::: {.slide title="Aléa reproductible : graines et état du PRNG" only="jax"}

<!--en:0101bb1c-2-->
[Reproductibilité]{.kicker}

<!--en:f9f8aa19-2-->
- L'entraînement utilise l'aléatoire partout : initialisation des poids, mélange des mini-lots, masques de dropout et augmentation de données.

<!--en:f73a242e-2-->
- Les générateurs de nombres pseudo-aléatoires (PRNG) sont des automates déterministes : réinitialiser la **graine** reproduit la suite exacte des tirages pour des expériences répétables.

<!--en:0a430843-->
- **État explicite :** JAX divise une clé `PRNGKey` explicite au lieu de faire avancer un générateur global, de sorte que le code JIT parallèle reste pur.

<!--en:7bd087ed-->
::: {.slide title="Le redimensionnement réinterprète les axes dans l'ordre ligne par ligne"}

<!--en:ceb57638-->
[Redimensionnement]{.kicker}

<!--en:6b7323fd-->
- `x.reshape(3, 4)` remplace la forme `(12,)` par `(3, 4)` sans déplacer les 12 éléments (**ordre ligne par ligne** : pas de colonne $1$, pas de ligne $4$).

<!--en:3e65fa0e-->
- Sur les tenseurs mutables contigus, `reshape` ne met à jour que les métadonnées de forme et de pas en temps $O(1)$ (n'allouant une copie que lorsque les pas ne sont pas contigus ou que le moteur d'exécution effectue une copie).

<!--en:bdd8106a-->
::: {.slide title="Inférence automatique de dimension (-1) et axes singletons"}

<!--en:d6fe8036-->
[Redimensionnement dans les pipelines]{.kicker}

<!--en:89bad67a-->
- **Aplatissement avec `-1` :** `images.reshape(256, -1)` déduit la longueur de ligne $\textrm{size}/256 = 784$ ; `reshape(-1, 784)` déduit au contraire la taille du lot et supporte ainsi un dernier lot plus petit.

<!--en:7f97f90a-->
- **Axes singletons (`None` / `squeeze`) :** `None` insère un axe de longueur 1 pour la mise en lots ou le broadcasting ; `squeeze` supprime les axes de longueur 1.

<!--en:f77a7fcb-->
::: {.slide title="Indexation contre découpage en tranches : réduction ou préservation du rang"}

<!--en:ba434d5c-->
[Extraction de sous-ensembles]{.kicker}

<!--en:ed229995-->
- **L'indexation entière réduit un axe** (l'ordre diminue de 1) : `X[-1]` renvoie la dernière ligne sous forme de vecteur 1D `(4,)` ; `images[0]` renvoie une image `(1, 28, 28)`.

<!--en:e04a7045-->
- **Le découpage en tranches (`start:stop`) préserve l'axe** (l'ordre reste inchangé) : `X[1:3]` renvoie les lignes 1 et 2 sous forme d'une vue matricielle `(2, 4)` ; `images[:32]` prélève un sous-lot de 32 images.

<!--en:0dfef9e5-->
::: {.slide title="Vérification des acquis : prédire les formes et les vues sans copie"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:68661989-->
Soit `images` de forme `(256, 1, 28, 28)`. Prédire la forme de sortie et le comportement mémoire de chaque expression :

<!--en:ed758382-->
1. `images[5]` par rapport à `images[5:6]`

<!--en:d73dba95-->
3. `images.reshape(256, -1)` par rapport à `images.reshape(-1, 784)` sur un dernier lot d'époque de 100 images `(100, 1, 28, 28)`

<!--en:557b98b6-->
**Réponses :**

<!--en:e6c6443f-->
1. `images[5]` a la forme **`(1, 28, 28)`** (axe 0 supprimé) ; `images[5:6]` a la forme **`(1, 1, 28, 28)`** (axe 0 conservé avec la longueur 1). Les deux sont des vues sans copie en $O(1)$.

<!--en:d23bfc02-->
2. **`(64, 1, 14, 14)`** : prélève 64 images ainsi qu'une ligne et une colonne sur deux en doublant les pas spatiaux, ce qui reste une tranche à pas d'indexation.

<!--en:3e40284d-->
3. `reshape(256, -1)` **lève une erreur** ($100 \times 784$ n'est pas divisible par 256) ; `reshape(-1, 784)` déduit sans erreur **`(100, 784)`**.

<!--en:8232a43c-->
::: {.slide title="Collecte par indices entiers et masquage booléen en apprentissage automatique"}

<!--en:cd8888c4-->
[Indexation sélective]{.kicker}

<!--en:e50cf724-->
- **Collecte par indices entiers :** associe des indices de lignes et de colonnes, utilisée dans l'entropie croisée pour extraire le score de la vraie classe de chaque exemple.

<!--en:be526d20-->
- **Masque contre `where` :** le masquage réduit les éléments retenus en un **vecteur 1D**, tandis que `where(mask, X, 0)` préserve la forme 2D pour la fonction ReLU et les masques d'attention.

<!--en:be62489c-->
::: {.slide title="Vues et mutabilité : écrire à travers un tenseur redimensionné" only="pytorch"}

<!--en:d1c95dc0-->
[Vues et mutation]{.kicker}

<!--en:5a15ccae-->
- Comme `X = x.reshape(3, 4)` est une **vue** partageant le tampon de stockage de `x`, `X[1, 2] = 17` écrit sur place au décalage $1 \times 4 + 2 = 6$, modifiant également `x[6]` en `17`.

<!--en:fb7c25e6-->
::: {.slide title="Affectation sur place sur des tenseurs mutables" only="mxnet"}

<!--en:d1c95dc0-2-->
[Vues et mutation]{.kicker}

<!--en:a8143282-->
- L'indexation à gauche de `=` écrase les éléments dans le tampon de stockage de `X` (`X[1, 2] = 17`, `X[:2, :] = 12`). Dans MXNet, `reshape` copie le tampon, si bien que `x` reste inchangé.

<!--en:53369b52-->
::: {.slide title="Pureté fonctionnelle : tableaux immuables et .at[].set() dans JAX" only="jax"}

<!--en:d1c95dc0-3-->
[Vues et mutation]{.kicker}

<!--en:41758b1c-->
- Les tableaux JAX sont **immuables** afin que XLA puisse fusionner et différencier en toute sécurité des fonctions pures. Les mises à jour utilisent `X.at[1, 2].set(17)` et `X.at[:2, :].set(12)` (compilées en réutilisation sur place du tampon à l'intérieur de `@jax.jit`).

<!--en:52115b36-->
::: {.slide title="Tenseurs immuables contre état mutable tf.Variable" only="tensorflow"}

<!--en:d1c95dc0-4-->
[Vues et mutation]{.kicker}

<!--en:152e6e79-->
- Dans TensorFlow, les valeurs `tf.Tensor` sont **immuables**, tandis que les paramètres entraînables résident dans des conteneurs **`tf.Variable`** mutables mis à jour sur place via `.assign(...)`.

<!--en:8ab2a5ef-->
::: {.slide title="Opérations élément par élément vectorisées et promotion de type" except="tensorflow"}

<!--en:4823693b-->
[Calcul élément par élément]{.kicker}

<!--en:7fbbfad7-->
- Les opérateurs scalaires (`+`, `-`, `*`, `/`, `**`, `exp`) s'appliquent élément par élément : $c_i = f(x_i, y_i)$. À noter que `x * y` désigne le **produit de Hadamard** $\mathbf{x} \odot \mathbf{y}$, et non un produit matriciel.

<!--en:286a156e-->
- **Promotion de type :** diviser les pixels `uint8` de `images` par `255` promeut la sortie en `float32` dans $[0, 1]$ ($0.8\text{ MB}$), prête pour le calcul de gradients.

<!--en:74d3ac75-->
::: {.slide title="Opérations élément par élément vectorisées et promotion de type" only="tensorflow"}

<!--en:4823693b-2-->
[Calcul élément par élément]{.kicker}

<!--en:7fbbfad7-2-->
- Les opérateurs scalaires (`+`, `-`, `*`, `/`, `**`, `exp`) s'appliquent élément par élément : $c_i = f(x_i, y_i)$. À noter que `x * y` désigne le **produit de Hadamard** $\mathbf{x} \odot \mathbf{y}$, et non un produit matriciel.

<!--en:947549d3-->
::: {.slide title="Opérations élément par élément vectorisées et promotion de type (suite)" only="tensorflow"}

<!--en:4823693b-3-->
[Calcul élément par élément]{.kicker}

<!--en:286a156e-2-->
- **Promotion de type :** diviser les pixels `uint8` de `images` par `255` promeut la sortie en `float32` dans $[0, 1]$ ($0.8\text{ MB}$), prête pour le calcul de gradients.

<!--en:0324c883-->
::: {.slide title="Comparaisons booléennes et réductions selon des axes"}

<!--en:e2594c05-->
[Comparaisons et réductions]{.kicker}

<!--en:7e7d5d4b-->
- **Comparaisons élément par élément** (`x == y`, `x < y`, `x >= y`) : renvoient un tenseur de masque booléen ayant exactement la même forme.

<!--en:c3244691-->
- **Réductions** (`sum`, `mean`, `max`) : agrègent sur un axe ou sur tous les axes ; réduire tous les axes produit un **tenseur scalaire 0D** `()`.

<!--en:cb3e043e-->
- **Exactitude sur un lot en un seul appel :** comme `True` compte pour `1` et `False` pour `0`, `(predictions == labels).sum()` compte les prédictions correctes sans boucle.

<!--en:0d66d82d-->
::: {.slide title="Broadcasting : réplication virtuelle sans copie mémoire"}

<!--en:f09f2998-->
[Broadcasting]{.kicker}

<!--en:59a838df-->
Lorsque deux formes diffèrent, le **broadcasting** aligne et étend virtuellement les axes de longueur 1 en deux étapes :

<!--en:ae8e9fd0-->
1. **Aligner les formes à droite** et préfixer des axes de longueur `1` au tenseur d'ordre inférieur : `(3, 4)` et `(4,)` s'alignent en `(3, 4)` et `(1, 4)`.

<!--en:f9ea115e-->
2. **Faire correspondre ou étirer :** sur chaque axe, les longueurs doivent coïncider ou l'une d'elles doit valoir `1`.

<!--en:d681743b-->
**Astuce sans copie :** étirer un axe de longueur 1 à la longueur $n$ fixe son **pas d'indexation à `0`**, de sorte que le noyau lit $n$ fois la même adresse mémoire sans copier les données.

<!--en:7233882f-->
::: {.slide title="Quand le broadcasting échoue et quand il crée des bogues silencieux"}

<!--en:bafd8aa9-->
[Pièges du broadcasting]{.kicker}

<!--en:501f4648-->
- **Erreur explicite (`(3, 2)` + `(2, 3)`) :** les derniers axes $2 \neq 3$ ne coïncident pas et aucun ne vaut `1`.

<!--en:ce8e1df9-->
- **Bogue silencieux (`(B, 1)` − `(B,)` $\to$ `(B, B)`) :** l'alignement à droite traite `y: (B,)` comme `(1, B)`, transformant `y_hat - y` en l'ensemble des $B^2$ différences deux à deux.

<!--en:3e6228b0-->
::: {.slide title="Assembler des tenseurs : concaténation contre empilement"}

<!--en:0fc2794e-->
[Combinaison de tenseurs]{.kicker}

<!--en:fb823954-->
- **`concatenate` / `cat` assemble selon un *axe* existant** (ordre inchangé) :
  - `axis=0` empile les lignes : $(3, 4) + (3, 4) \to (6, 4)$ (fusion de lots).
  - `axis=1` accole les colonnes : $(3, 4) + (3, 4) \to (3, 8)$ (fusion de caractéristiques).

<!--en:6017a4db-->
- **`stack` crée un *nouvel* axe** (ordre $+1$) : empiler deux matrices $(3, 4)$ donne $(2, 3, 4)$ sur `axis=0` ou $(3, 4, 2)$ sur `axis=2`.

<!--en:64e7e7df-->
::: {.slide title="Contrôler l'allocation mémoire : réassociation contre mises à jour sur place" except="jax,tensorflow"}

<!--en:19590d36-->
[Efficacité mémoire]{.kicker}

<!--en:76991d5c-->
- **Réassociation (`Y = Y + X`) :** évalue `Y + X` dans un **nouveau tampon** et réassocie `Y` (`id(Y)` change ; coûte $4\text{ GB}$ par variable temporaire sur $10^9$ paramètres `float32`).

<!--en:f841321d-->
- **Sur place (`Z[:] = X + Y` ou `X += Y`) :** écrit directement dans le tampon existant (`id` inchangé). À utiliser pour les pas d'optimiseur, jamais sur des activations requises pour les gradients de la passe arrière.

<!--en:071fb042-->
::: {.slide title="Contrôler l'allocation mémoire : variables contre tenseurs immuables" only="tensorflow"}

<!--en:19590d36-2-->
[Efficacité mémoire]{.kicker}

<!--en:d8d48069-->
- **`tf.Tensor` immuable (`Y = Y + X` ou `X += Y`) :** alloue un nouveau tampon et réassocie le nom Python (`id` change).

<!--en:a24d3272-->
- **`tf.Variable` mutable (`Z.assign(X + Y)`) :** met à jour sur place les tampons de paramètres entraînables sans allouer de seconde copie.

<!--en:c2b4ad60-->
::: {.slide title="Contrôler l'allocation mémoire : tableaux immuables et réutilisation XLA" only="jax"}

<!--en:19590d36-3-->
[Efficacité mémoire]{.kicker}

<!--en:b0429661-->
- En Python immédiat, `Y = Y + X` et `X += Y` allouent tous deux un nouveau tableau JAX et réassocient le nom (`id` change).

<!--en:eb305b4f-->
- À l'intérieur de **`@jax.jit`**, le compilateur XLA fusionne les opérations et **cède ou réutilise les tampons d'entrée** automatiquement dès que les anciennes valeurs ne sont plus actives.

<!--en:70aaa0df-->
::: {.slide title="Interopérabilité sans copie avec NumPy et les scalaires Python" only="pytorch"}

<!--en:401c0022-->
[Pont vers l'écosystème]{.kicker}

<!--en:a0f317d9-->
- **Tampon CPU partagé (`X.numpy()` / `torch.from_numpy(A)`) :** partage le même tampon contigu en RAM (**zéro copie**), si bien que modifier `A` modifie `X` et `B`.

<!--en:d54609f6-->
- **Extraction scalaire (`.item()`, `float()`) :** convertit un tenseur à 1 élément en nombre Python (déclenche une barrière de synchronisation GPU–CPU : journaliser périodiquement).

<!--en:16897b32-->
::: {.slide title="Franchir la frontière framework–NumPy et extraire des scalaires" only="mxnet,tensorflow"}

<!--en:401c0022-2-->
[Pont vers l'écosystème]{.kicker}

<!--en:064f5956-->
- **Conversion vers NumPy (`X.asnumpy()` / `X.numpy()`) :** copie le tampon dans un `ndarray` NumPy indépendant pour le tracé, pandas ou SciPy (modifier `A` laisse `X` et `B` inchangés).

<!--en:0d9ad65e-->
- **Extraction scalaire (`.item()`, `float()`, `int()`) :** récupère un tenseur à 1 élément dans un scalaire Python (attend la fin des noyaux GPU en file d'attente).

<!--en:ab9b3cc5-->
::: {.slide title="Vues NumPy en lecture seule sans copie et extraction scalaire dans JAX" only="jax"}

<!--en:401c0022-3-->
[Pont vers l'écosystème]{.kicker}

<!--en:5dedeced-->
- **`jax.device_get(X)` / `np.asarray(X)` :** convertit un tableau JAX en `ndarray` NumPy. Sur CPU, la mémoire peut être partagée, aussi JAX marque-t-il la vue NumPy en **lecture seule** afin de préserver l'immuabilité.

<!--en:95f44065-->
- **Extraction scalaire (`.item()`, `float()`, `int()`) :** récupère un tableau à 1 élément dans un nombre Python (en synchronisant l'hôte et le périphérique).

<!--en:a3bc587f-->
::: {.slide title="Résumé : vues de métadonnées contre allocations mémoire"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:821bd817-->
| Opération | Exemple | Forme de sortie | Comportement mémoire | Rôle principal en apprentissage profond |

<!--en:d027a570-->
| **Redimensionner / aplatir** | `images.reshape(-1, 784)` | `(256, 784)` | **Vue** ($O(1)$ si contigu) ou copie | Relier des tenseurs spatiaux 4D à des couches linéaires 2D |

<!--en:e68a7ecb-->
| **Tranche / pas** | `images[:32]`, `X[1:3]` | `(32, 1, 28, 28)` | **Vue sans copie** ($O(1)$) | Micro-lots, recadrage, sous-échantillonnage à pas |

<!--en:52cb6a1e-->
| **Broadcasting** | `X + b` (`(3, 4) + (4,)`) | `(3, 4)` | **Pas virtuel $= 0$** | Biais par canal, normalisation par lots |

<!--en:3a95cfc1-->
| **Collecte / masque** | `X[rows, cols]`, `X[mask]` | `(3,)`, `(k,)` | **Nouveau tampon** (copie en $O(k)$) | Log-probabilités cibles d'entropie croisée, filtrage |

<!--en:e4936183-->
| **Concaténer / empiler** | `cat([X, Y], 0)`, `stack` | `(6, 4)`, `(2, 3, 4)` | **Nouveau tampon** (copie en $O(N)$) | Fusion de caractéristiques (`axis=1`), assemblage de mini-lots |

<!--en:32b5a32e-->
| **Mise à jour sur place** | `X += Y`, `Z[:] = X + Y` | Inchangée | **Réutilise le tampon** | Pas de paramètres de l'optimiseur ($W \leftarrow W - \eta \nabla \mathcal{L}$) |
