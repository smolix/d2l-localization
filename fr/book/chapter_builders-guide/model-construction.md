<!--en:986eb32f-->
# Modules et construction de modèles

<!--en:7d9b893f-->
Le perceptron multicouche de la :numref:`sec_mlp-implementation` ne comportait que quatre tableaux de paramètres, assez peu nombreux pour être gérés à la main. Les architectures réelles sont infiniment plus complexes. Un réseau résiduel moderne pour la vision par ordinateur empile des dizaines ou des centaines de couches, et un modèle de langage tel que Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024`, qui rassemble 8 milliards de paramètres répartis sur 32 blocs de transformeur identiques, étale ses poids sur 291 tableaux distincts. Chacun de ces tableaux sans exception doit parvenir à l'optimiseur, être écrit dans les points de contrôle et migrer sur le GPU. Pis encore, l'oubli d'un tableau ne déclenche aucune erreur de syntaxe : il reste simplement sur place, silencieusement non entraîné ou non sauvegardé.

<!--en:bf206375-->
Les frameworks d'apprentissage profond résolvent ce problème d'inventaire grâce à une unique abstraction récursive : le *module*. Un module peut représenter une couche isolée, un groupe de couches ou un modèle tout entier. Il détient des paramètres, possède des sous-modules enfants et définit un calcul de passe avant qui transforme des entrées en sorties. Comme les modules s'imbriquent dans d'autres modules, toute architecture forme un arbre de modules (:numref:`fig_blocks`). Chaque framework découvre l'intégralité des paramètres en parcourant cet arbre, à condition que chaque enfant soit correctement *enregistré* auprès de son parent.

<!--en:7d26260e-->
Cette section est résolument pratique, et les lecteurs ayant déjà construit des modules personnalisés peuvent survoler les bases. Ne sautez toutefois pas le mécanisme d'enregistrement ni la manière dont il échoue en silence, car ce bogue est notoirement facile à commettre. Nous montrons également comment écrire des passes avant personnalisées (telles que les connexions résiduelles), comment l'initialisation différée (lazy initialization) déduit les formes à la volée, et comment isoler les hyperparamètres architecturaux dans un objet de configuration compact. Les sections suivantes réutilisent ce même parcours d'arbre pour compter les paramètres (:numref:`sec_parameters`), initialiser les poids (:numref:`sec_init_param`), sauvegarder des points de contrôle (:numref:`sec_read_write`) et placer les modèles sur GPU (:numref:`sec_use_gpu`).

<!--en:3e7fa56c-->
![L'arbre de modules du perceptron multicouche résiduel construit à la fin de cette section. Chaque arête porte le nom sous lequel le parent a enregistré l'enfant, et le chemin de noms allant de la racine jusqu'à un paramètre forme le nom complet de ce paramètre, ici `1.body.0.weight`. Les blocs 2 à 4 répètent la structure du bloc 1.](../img/bg-module-names.svg)

<!--en:cda27237-->
## L'abstraction de module

<!--en:672f0b89-->
### Conteneurs séquentiels et registre

<!--en:66d0b2e9-->
Chaque modèle que nous avons écrit depuis la :numref:`sec_oo-design` était déjà un module : `d2l.Module` hérite de la classe de module de base propre à chaque framework. Le moyen le plus rapide d'assembler un pipeline de couches est un *conteneur séquentiel*, qui enchaîne ses enfants les uns après les autres. Ci-dessous, nous construisons un perceptron multicouche (MLP) doté d'une couche cachée de 256 unités linéaires rectifiées (ReLU) et de 10 sorties, identique à celui de la :numref:`sec_mlp-implementation`, puis nous lui passons un mini-lot de deux exemples comptant chacun 20 caractéristiques.

<!--en:47fb3413-->
Dans Gluon, la classe de base est `nn.Block`, `nn.Sequential` ajoute les couches via `add` et `initialize()` prépare les paramètres avant le premier appel (:numref:`sec_lazy_init`).

<!--en:ebd9ce5d-->
Dans PyTorch, la classe de base est `nn.Module` et `nn.Sequential` enchaîne les couches passées en arguments.

<!--en:9a79a46c-->
Dans Keras, la classe de base est `tf.keras.layers.Layer` (les méthodes d'entraînement figurant sur `tf.keras.Model`) et `tf.keras.Sequential` enchaîne une liste de couches.

<!--en:4b13f34e-->
Dans Flax NNX, la classe de base est `nnx.Module`, `nnx.Sequential` enchaîne ses arguments et les couches allouent leurs paramètres dès la construction à l'aide de `rngs`.

<!--en:52e05fa0-->
En coulisses, le conteneur conserve ses enfants dans un *registre* ordonné associant des noms aux sous-modules, et sa passe avant parcourt cette table selon l'ordre d'insertion.

<!--en:a044a938-->
L'affichage du bloc présente ses enfants indexés par position (`0`, `1`).

<!--en:57c6bea6-->
`named_children` produit des paires `(name, module)` (`'0'`, `'1'`, `'2'`).

<!--en:7b983492-->
Keras stocke les enfants dans `net.layers` sous des noms générés automatiquement.

<!--en:9cca1e43-->
`nnx.state(net, nnx.Param)` répertorie chaque paramètre par son chemin à travers `layers`.

<!--en:f5a977e9-->
Tout parcours d'arbre sur le modèle part de ce registre. Rassembler les paramètres pour l'optimiseur, sérialiser les poids sur disque et transférer les tenseurs vers un GPU descendent tous récursivement à travers les enfants enregistrés jusqu'à chaque paramètre feuille. Aux yeux de toutes ces opérations, une couche non enregistrée n'existe tout simplement pas.

<!--en:ada682c2-->
### Sous-classes de la classe de module

<!--en:89e15731-->
Un conteneur séquentiel gère élégamment les chaînes linéaires, mais nombre d'architectures comportent des embranchements, des fusions ou des réutilisations de composants. Pour tout graphe allant au-delà d'un simple enchaînement linéaire, nous définissons une sous-classe du module de base du framework et implémentons deux méthodes : un constructeur qui crée les sous-modules enfants et une méthode de passe avant qui précise comment les données circulent à travers eux.

<!--en:46046445-->
Dans Gluon, la méthode de passe avant se nomme `forward`.

<!--en:967a99bc-->
Dans PyTorch, la méthode de passe avant se nomme `forward`.

<!--en:f2c88f80-->
Dans Keras, la méthode de passe avant se nomme `call`.

<!--en:6c62ddea-->
Dans Flax NNX, la méthode de passe avant se nomme `__call__`.

<!--en:0feda807-->
Voici une nouvelle fois ce même MLP :

<!--en:1edf8555-->
L'instanciation de `MLP` et l'appel `net(X)` redirigent vers notre méthode de passe avant personnalisée et transforment le lot d'entrée `X` de taille $2 \times 20$ en un tenseur de sortie de forme `(2, 10)` :

<!--en:c1205484-->
Dans MXNet, `net.initialize()` crée d'abord les paramètres.

<!--en:e0cdcdc2-->
Dans JAX, le constructeur reçoit explicitement un objet `nnx.Rngs`.

<!--en:ca0193bc-->
Deux mécanismes accomplissent l'essentiel du travail en coulisses. Premièrement, l'affectation `self.hidden = ...` n'est pas un simple stockage d'attribut Python : le module de base intercepte l'affectation via `__setattr__`, détecte que la valeur est un module et l'enregistre sous le nom de l'attribut (`hidden` et `out`). Cet enregistrement automatique suffit à faire parvenir les paramètres des deux couches à l'optimiseur. Deuxièmement, nous n'avons jamais à écrire de méthode de passe arrière : la différenciation automatique (:numref:`sec_autograd`) déduit directement les gradients à partir des opérations exécutées lors de la passe avant.

<!--en:1f2852f2-->
Invoquez toujours un module sous la forme `net(X)`.

<!--en:f865e868-->
Appeler directement `forward` court-circuite les crochets exécutés par `__call__` (:numref:`sec_repro`).

<!--en:4e77c132-->
Appeler directement `call` court-circuite `__call__`, qui construit les variables différées lors du premier appel (:numref:`sec_lazy_init`).

<!--en:0f3eecde-->
## Conteneurs de modules

<!--en:4bc16e58-->
### Écriture d'un conteneur

<!--en:262ec370-->
Un conteneur séquentiel n'a que deux responsabilités : enregistrer chaque module enfant lors de son ajout, et faire passer l'entrée à travers eux dans l'ordre. En implémenter nous-mêmes une version minimale éclaire exactement le fonctionnement de l'enregistrement, ainsi que les endroits où il peut être pris en défaut.

<!--en:de02ee59-->
`register_child` ajoute un bloc au registre (lequel conserve des références faibles, de sorte que `self._layers` maintient les blocs en vie).

<!--en:582c835a-->
`add_module` enregistre chaque enfant sous un indice sous forme de chaîne de caractères, et `children()` parcourt le registre dans l'ordre d'insertion.

<!--en:e82d118f-->
La méthode `__setattr__` de Keras inspecte automatiquement l'intérieur des listes, n-uplets et dictionnaires Python, en suivant chaque couche dans `self.modules`.

<!--en:f4c97958-->
`nnx.List` encapsule une séquence de modules dans un conteneur suivi par le graphe sous `modules`.

<!--en:09aff31d-->
Notre classe personnalisée `MySequential` se comporte exactement comme le conteneur intégré :

<!--en:daa9bfc9-->
### Couches dans une simple liste

<!--en:324701e9-->
Que se passe-t-il si nous stockons des couches dans une simple liste Python `list`, comme le ferait naturellement quiconque ne connaît pas encore l'enregistrement des modules ? La passe avant peut toujours boucler sur la liste, mais une `list` ordinaire n'est pas un module. Le framework parvient-il encore à découvrir les couches qu'elle contient ?

<!--en:47823bc2-->
Le bloc ci-dessous conserve ses couches dans une simple liste. `net.initialize()` parcourt le registre et ne peut pas les atteindre ; nous initialisons donc chaque couche à la main afin de pouvoir au moins exécuter une passe avant :

<!--en:472bc7a3-->
Dans Keras, une simple liste constitue la façon habituelle de conserver un empilement de couches, car l'inspection des attributs explore l'intérieur des listes :

<!--en:6b853614-->
La passe avant aboutit, mais `collect_params()` est vide. Alors qu'un dictionnaire de paramètres entièrement vide fait échouer immédiatement `Trainer`, un modèle *partiellement* enregistré (où les couches externes sont des attributs et les couches internes résident dans une simple liste) échoue silencieusement pendant l'entraînement. Nous exécutons un pas de descente de gradient stochastique (SGD) sur un tel modèle et vérifions quels poids évoluent :

<!--en:07dcffb0-->
La passe avant aboutit, mais `net.parameters()` est vide car `__setattr__` traite une simple `list` Python comme un attribut ordinaire plutôt que comme un conteneur de modules. Pire qu'un modèle entièrement vide (que `torch.optim.SGD` rejette), un modèle *partiellement* enregistré dont les couches externes sont des attributs et les couches internes résident dans une simple liste échoue sans bruit. Nous exécutons un pas de SGD et vérifions quels poids évoluent :

<!--en:67d15464-->
Comme Keras inspecte l'intérieur des listes Python affectées aux attributs, l'ensemble des 7946 paramètres ($20 \cdot 256 + 256 + 256 \cdot 10 + 10$) est suivi automatiquement. En revanche, le bogue structurel que Keras interdit consiste à rattacher une nouvelle couche *après* que le modèle a déjà été construit :

<!--en:f5bd1f24-->
NNX lève immédiatement une `ValueError` dès la construction lorsqu'une simple liste Python contient des modules, en indiquant `nnx.List` comme correctif afin qu'un modèle partiellement enregistré ne puisse jamais être construit en silence :

<!--en:1e4fd6f0-->
Pour observer quelles couches évoluent réellement pendant l'entraînement, nous prenons un instantané des quatre matrices de poids de `PartlyRegisteredMLP` dans `before`, exécutons une passe arrière sur `net(X).sum()` suivie d'un pas de SGD, puis comparons les poids de chaque couche à `before` :

<!--en:73876837-->
Seuls les poids externes ont été mis à jour. La rétropropagation a bien traversé `self.blocks` pour atteindre `self.first`, mais `Trainer` n'a jamais reçu les paramètres de la liste (bien que `collect_params()` affiche un avertissement). Enregistrer chaque enfant via `register_child` corrige ce bogue :

<!--en:eda9f2e5-->
Seuls les poids externes ont été mis à jour, sans le moindre avertissement ni la moindre erreur. La rétropropagation a bien traversé `self.blocks` pour atteindre `self.first`, mais l'optimiseur n'a jamais vu les couches intermédiaires. Encapsuler la liste dans `nn.ModuleList` (ou `nn.ModuleDict` pour des dictionnaires) enregistre correctement chaque enfant :

<!--en:548bb7e4-->
Les 7946 paramètres sont désormais tous enregistrés. Dans Gluon, enregistrez les enfants par affectation d'attribut, avec `nn.Sequential` ou via `register_child`.

<!--en:75ce9400-->
Les 7946 paramètres sont désormais tous enregistrés. Utilisez `nn.Sequential` pour les chaînes linéaires, et `nn.ModuleList` ou `nn.ModuleDict` dès que votre méthode `forward` parcourt ou indexe manuellement les sous-modules.

<!--en:39321cce-->
Keras exige que toutes les couches soient rattachées dans `__init__` ou `build` ; toute couche accessible depuis un attribut (y compris à l'intérieur de listes ou de dictionnaires) est suivie automatiquement.

<!--en:864a3f69-->
Avec `nnx.List` (ou `nnx.Dict` pour des tables associatives), l'ensemble des 7946 paramètres est proprement enregistré.

<!--en:d9a91000-->
## Calcul de la passe avant

<!--en:5922c9a1-->
Comme la méthode de passe avant d'un module n'est autre que du code Python, elle peut invoquer des opérations tensorielles arbitraires, des boucles, des structures conditionnelles et des voies de contournement. Nous exploitons cette souplesse pour implémenter une connexion résiduelle, avant d'examiner les contraintes qui apparaissent lorsqu'un framework compile le pas d'entraînement.

<!--en:eac9140e-->
### Connexions résiduelles

<!--en:2a0a81d5-->
La brique architecturale non séquentielle la plus simple parmi celles qui sont largement employées est la *connexion résiduelle*, qui ajoute directement l'entrée d'un bloc à sa sortie :cite:`He.Zhang.Ren.ea.2016*1`. En notant $f$ le *corps* du bloc (ici deux couches entièrement connectées séparées par une unité linéaire rectifiée ReLU), le bloc calcule

<!--en:6e87a024-->
Chaque fois que $f(\mathbf{x}) = \mathbf{0}$, le bloc se réduit à l'application identité, ce qui laisse circuler les signaux sans dégradation à travers des empilements profonds tandis que chaque bloc n'apprend qu'une correction $f(\mathbf{x})$ au lieu de reconstruire la représentation de zéro. Les architectures ResNet de la :numref:`sec_resnet` reposent sur ce schéma. Aucun framework n'a besoin d'une couche intégrée spécifique pour les connexions résiduelles : dans un module personnalisé, cela tient en une seule ligne, `X + self.body(X)` :

<!--en:60de603c-->
![Un bloc résiduel. L'entrée se divise entre le corps (Linear, ReLU, Linear) et une branche identité, puis les deux voies se rejoignent par addition.](../img/bg-residual-block.svg)

<!--en:3c8ec42d-->
La :numref:`fig_bg_residual-block` en illustre le câblage. Additionner $\mathbf{x}$ et $f(\mathbf{x})$ exige que leurs formes coïncident ; un bloc résiduel prend donc une unique largeur cachée `num_hiddens`.

<!--en:5a3453b6-->
Keras déduit les largeurs d'entrée lors de la construction de la couche, de sorte que la contrainte incombe à l'appelant : une entrée dont le nombre de colonnes diffère de `num_hiddens` fait échouer l'addition.

<!--en:b3997517-->
Une méthode de passe avant peut également dépendre de grandeurs qui ne sont ni des entrées ni des paramètres entraînables. Une constante scalaire peut résider dans un attribut Python ordinaire, tandis qu'un tenseur estimé à partir des données (comme des statistiques glissantes sur les entrées) doit être sauvegardé dans les points de contrôle et transféré d'un périphérique à l'autre avec le modèle sans être mis à jour par l'optimiseur. Nous verrons comment enregistrer de tels *tampons* (buffers) non entraînables à la :numref:`subsec_params_buffers`.

<!--en:df0d8080-->
### Exécution immédiate et exécution compilée

<!--en:f4971e04-->
Jusqu'ici, nos passes avant se sont exécutées comme du code Python ordinaire, une opération après l'autre. Pour éliminer le surcoût de l'interpréteur Python et fusionner les opérations, les frameworks peuvent toutefois tracer un calcul une première fois puis rejouer le graphe compilé lors des appels suivants. Ce gain de vitesse s'accompagne d'une contrepartie : l'exécution compilée restreint le flot de contrôle Python dépendant des données à l'intérieur de la passe avant.

<!--en:0f653f04-->
Les classes `Block` de Gluon et `nn.Module` de PyTorch fonctionnent toutes deux par défaut en *exécution immédiate* (eager execution), en évaluant Python instruction par instruction, de sorte que le flot de contrôle dépendant des données s'écrit exactement comme en NumPy (nous traitons la compilation de graphes au :numref:`chap_performance`).

<!--en:fecd9d53-->
Les appels directs s'exécutent immédiatement, mais `d2l.Trainer` compile les pas d'entraînement avec `tf.function` en traçant `call` une seule fois sur des tenseurs symboliques dépourvus de valeurs concrètes. Comme Keras n'applique pas AutoGraph à l'intérieur de `Layer.call`, une boucle Python `while` conditionnée par la valeur d'un tenseur échoue lors du traçage :

<!--en:dd8fde7b-->
Les appels directs s'exécutent immédiatement, mais `d2l.Trainer` compile les pas d'entraînement avec `nnx.jit` en traçant `__call__` une seule fois sur des *traceurs* abstraits porteurs d'une forme et d'un dtype mais dépourvus de valeurs numériques. Effectuer un branchement sur un traceur dans une boucle Python `while` lève une erreur :

<!--en:0c994920-->
L'exécution immédiate fait tourner sans difficulté la boucle dépendant des données, tandis que le traçage refuse de convertir un tenseur symbolique ou un traceur en un `bool` Python (ce qui exige `tf.while_loop` ou `jax.lax.while_loop`). En revanche, les boucles portant sur la structure statique du modèle, telles qu'une itération sur `self.modules`, se déroulent proprement au moment du traçage.

<!--en:83ca1c82-->
## Initialisation différée

<!--en:e4682de1-->
### Formes déduites des données

<!--en:042109af-->
De nombreuses bibliothèques permettent à une couche de ne spécifier que sa dimension de sortie à la construction et d'inférer sa largeur d'entrée à partir du premier mini-lot reçu.

<!--en:67665810-->
Avant la première passe avant, `nn.Dense(256)` crée des emplacements réservés de paramètres dont la dimension d'entrée inconnue vaut `-1` :

<!--en:17f1dee5-->
Avant la première passe avant, `nn.LazyLinear(256)` détient un objet `UninitializedParameter` dépourvu de forme :

<!--en:d7e74594-->
Avant le premier appel, `Dense(256)` n'a encore alloué aucune variable :

<!--en:0463f247-->
Les couches NNX exigent des largeurs d'entrée et de sortie explicites et allouent immédiatement leurs paramètres dans `__init__`.

<!--en:58162174-->
Faire passer le premier mini-lot `X` à travers le réseau propage les formes d'une couche à la suivante et matérialise chaque tenseur de poids :

<!--en:ca5ee176-->
### Initialisation après une passe à blanc

<!--en:c9e15c74-->
Les couches à initialisation différée nous dispensent de propager manuellement les dimensions d'entrée d'une couche à l'autre, tâche rapidement sujette aux erreurs dans les modèles profonds. En contrepartie, les paramètres n'existent pas tant qu'aucune donnée n'a traversé le réseau : avant cette première passe, nous ne pouvons ni inspecter le nombre de paramètres ni appliquer des initialiseurs dépendant des formes tels que l'initialisation de Xavier (:numref:`subsec_xavier`). Un modèle différé doit par conséquent voir son initialiseur soit enregistré à l'avance, soit appliqué après une *passe à blanc* (dry run, une unique passe avant sur un mini-lot factice dont la sortie est jetée) qui matérialise toutes les formes.

<!--en:c69436d6-->
`net.initialize(init.Xavier())` enregistre l'initialiseur à l'avance et l'applique automatiquement lors de la première passe avant.

<!--en:9ed31f31-->
`d2l.Module.apply_init` exécute une passe avant sans suivi des gradients afin de matérialiser les formes différées, puis applique une fonction d'initialisation à tout l'arbre de modules via `self.apply` :

<!--en:bffe870b-->
Les couches Keras reçoivent `kernel_initializer` à la construction et l'appliquent lors de l'exécution de `build` (soit au premier appel sur des données, soit via `net.build((None, 20))`).

<!--en:76883333-->
`nnx.Linear` accepte `kernel_init` et tire immédiatement les poids dans le constructeur.

<!--en:6df1d75e-->
`nn.Module.apply(fn)` invoque `fn` sur chaque module de l'arbre, les enfants avant leurs parents : encore une tâche réalisée par un simple parcours d'arbre. Voici `apply_init` avec l'initialiseur uniforme de Xavier :

<!--en:bb4f3193-->
Quand faut-il privilégier les couches différées par rapport aux dimensions explicites ? Pour du prototypage rapide sur des jeux de données peu familiers, les couches différées sont précieuses. Pour des modèles en production dont nous souhaitons compter les paramètres, contrôler l'initialisation par programme ou instancier l'architecture à partir d'un fichier de configuration sans données factices, déclarer explicitement les largeurs d'entrée et de sortie est plus net ; c'est la convention que nous adoptons pour le reste de ce chapitre.

<!--en:7c2e446f-->
## Modèles construits à partir d'une configuration

<!--en:0109468f-->
### Configurations et constructeurs

<!--en:8d31b8df-->
Peut-on reconstruire un modèle entraîné à partir de ses seuls tenseurs de poids sauvegardés ? Pas entièrement. Un modèle entraîné se compose à la fois de tableaux numériques et du code qui les interprète. Toutes les largeurs et profondeurs écrites jusqu'ici étaient codées en dur directement dans les appels aux constructeurs ; un fichier de poids ne reflète ces choix qu'indirectement (la forme des tenseurs révèle la largeur des couches, mais rien dans les tableaux n'indique un choix sans paramètre tel que ReLU ou tanh).

<!--en:7b055e8e-->
Les hyperparamètres architecturaux susceptibles de varier d'une expérience à l'autre ont donc leur place dans un objet de *configuration* dédié (config) que l'on peut journaliser avec les métriques et sauvegarder aux côtés des points de contrôle, tandis que la topologie elle-même (ce que calcule chaque bloc et la manière dont les blocs s'assemblent) réside dans le code. Ci-dessous, une `dataclass` Python regroupe quatre champs architecturaux, et une fonction de construction `build` transforme n'importe quelle configuration en un arbre de modules complet :

<!--en:e0efcad6-->
Une unique configuration spécifie intégralement une instance de l'architecture : une projection d'entrée de `num_inputs` vers `num_hiddens`, `num_blocks` blocs résiduels et une tête de sortie. Remarquez que `blocks` commence comme une liste Python temporaire, ce qui est parfaitement sûr ici puisque son dépaquetage dans le conteneur séquentiel enregistre aussitôt chaque bloc. Comme chaque couche précise à la fois sa largeur d'entrée et sa largeur de sortie, nous pouvons inspecter et compter les paramètres immédiatement sans passe à blanc.

<!--en:53d792fa-->
Le modèle obtenu transforme un mini-lot de vecteurs de dimension 784 (tels que des images Fashion-MNIST aplaties) en 10 logits de sortie :

<!--en:5efeea02-->
### Décompte des paramètres

<!--en:ed901dd6-->
Une configuration nous permet également de calculer sur papier le nombre exact de paramètres d'un modèle avant d'allouer la moindre mémoire. La projection d'entrée compte $784 \cdot 256 + 256 = 200{,}960$ paramètres, chaque bloc résiduel contient deux couches denses totalisant $2 \cdot (256 \cdot 256 + 256) = 131{,}584$ paramètres, et la couche de sortie ajoute $256 \cdot 10 + 10 = 2{,}570$, soit

<!--en:d6c17477-->
paramètres en tout, dominés par les blocs résiduels. Faire monter le modèle en échelle ne demande plus dès lors que la modification de deux champs de configuration au lieu d'une réécriture du code du modèle, et un parcours de l'arbre des paramètres confirme notre calcul :

<!--en:00a3ae7f-->
Doubler la largeur cachée quadruple le nombre de paramètres à l'intérieur de chaque bloc, et doubler le nombre de blocs double encore ce total, si bien que la configuration élargie rassemble plus de six fois plus de paramètres. Les modèles de fondation réels suivent exactement le même principe : notre modèle de langage à 8 milliards de paramètres est décrit par une configuration compacte (par exemple 32 blocs, largeur cachée 4096) associée au code constructeur qui matérialise l'arbre de modules.

<!--en:f818133d-->
Gardez à l'esprit qu'une configuration stocke des hyperparamètres, et non du code d'implémentation. Restaurer un modèle à partir d'un point de contrôle exige la réunion des trois éléments : les poids, la configuration, ainsi que la fonction `build` et les définitions de blocs correspondantes. Dans la :numref:`sec_read_write`, nous sauvegardons conjointement les poids et la configuration, tandis que la gestion de versions prend soin du code.

<!--en:7bc672a3-->
Jusqu'à présent, nous nous sommes contentés de localiser et de compter les paramètres sans examiner ce qu'ils renferment. Dans la :numref:`sec_parameters`, nous ouvrons les tenseurs que possède un modèle, faisons le bilan de la mémoire consommée par l'entraînement et voyons comment lier ou figer des poids.

<!--en:30ac03ff-->
## Résumé

<!--en:132156e8-->
Trois idées directrices structurent la construction des modèles. Premièrement, tout réseau de neurones est un arbre de modules dans lequel chaque paramètre est identifié de manière unique par son chemin depuis la racine. Deuxièmement, les optimiseurs, les points de contrôle et les transferts entre périphériques opèrent tous en parcourant les enfants enregistrés, de sorte que dissimuler des couches dans un conteneur non enregistré les exclut silencieusement de l'entraînement comme de la sauvegarde. Troisièmement, isoler les dimensions variables dans un objet de configuration léger associé à une fonction `build` rend les architectures faciles à journaliser, à passer à l'échelle et à reproduire. Au-delà de ces principes fondamentaux, les méthodes de passe avant personnalisées nous offrent toute la souplesse de Python (sous réserve des contraintes de traçage en exécution compilée), tandis que les couches à initialisation différée facilitent les expérimentations rapides au prix d'un report de la création des formes jusqu'à une passe à blanc.

<!--en:2294243a-->
## Exercices

<!--en:41107b3c-->
1. [code] **Modules non enregistrés.** La simple liste utilisée dans `PlainListMLP` soustrait
   ses couches à `collect_params()`, `initialize()` et
   `save_parameters`, et `collect_params()` émet un avertissement à ce sujet. Prédisez, puis
   vérifiez, l'effet de deux autres opérations sur ce modèle.
    1. Faites passer un lot dans une nouvelle instance de `PlainListMLP`, appelez
       `net.cast('float64')`, vérifiez le dtype de
       `net.layers[0].weight.data()`, puis faites passer un lot en `float64` dans
       le modèle.
    1. La méthode `load_parameters` est l'inverse de `save_parameters` : elle
       relit dans un modèle un fichier de paramètres sauvegardé. Exécutez une passe avant
       sur un `RegisteredListMLP`, sauvegardez-le avec `save_parameters`, puis
       chargez ce fichier dans un nouveau `PlainListMLP` à l'aide de `load_parameters`.
    1. Lesquelles de ces défaillances sont silencieuses et lesquelles lèvent une erreur ? Expliquez
       les deux cas à partir du même défaut d'enregistrement.

<!--en:fc6800b8-->
1. [code] **Modules non enregistrés.** La simple liste utilisée dans `PlainListMLP` soustrait
   ses couches à `net.parameters()`, `net.to(device)` et
   `net.state_dict()`. Prédisez, puis vérifiez, l'effet de trois autres opérations
   sur ce modèle.
    1. Appelez `net.apply(init_xavier)` et vérifiez si les poids de
       `net.layers[0]` sont modifiés.
    1. Ajoutez `nn.Dropout(0.5)` après `nn.ReLU()` dans la liste, appelez
       `net.eval()`, puis faites passer deux fois la même entrée dans le modèle.
    1. La méthode `load_state_dict` est l'inverse de `state_dict` : elle
       copie un dictionnaire de tenseurs sauvegardés dans un modèle. Appelez
       `net.load_state_dict(ModuleListMLP().state_dict())`.
    1. Lesquelles de ces défaillances sont silencieuses et lesquelles lèvent une erreur ? Expliquez
       ces trois comportements à partir du même défaut d'enregistrement.

<!--en:895beafc-->
1. [code] **Modules non enregistrés.** Keras suit toute couche que le
   constructeur affecte à un attribut, mais pas une couche `Dense` créée
   *à l'intérieur* de `call`. Un tel modèle s'exécute pourtant sans protester. Écrivez-en un, vérifiez
   `len(net.trainable_variables)` après l'avoir appelé, expliquez ce qu'un
   optimiseur entraînerait et décrivez ce qu'il advient des poids de cette couche
   entre deux appels successifs.

<!--en:8d744c06-->
1. [code] **Conteneurs non enregistrés.** NNX rejette une simple liste Python contenant
   des modules et indique `nnx.List` ainsi que `nnx.data` comme solutions.
    1. Réécrivez `ListMLP` de deux manières : une première fois en plaçant ses deux couches dans un `nnx.Dict`
       indexé par `'hidden'` et `'out'`, et une seconde fois en encapsulant la simple liste
       dans `nnx.data`. Vérifiez que l'ensemble des 7946 paramètres apparaît bien dans
       `nnx.state(net, nnx.Param)` dans les deux versions.
    1. Comparez les chemins des paramètres des deux versions à ceux de
       `ListMLP`. Un point de contrôle enregistre l'état sous la forme d'une correspondance entre chemins et
       tableaux. Laquelle de ces deux réécritures permettrait de restaurer un point de contrôle sauvegardé
       à partir de `ListMLP`, et pourquoi ?

<!--en:04a352de-->
2. **Élargissement d'un bloc résiduel.** `ResidualBlock` exige que ses largeurs d'entrée et
   de sortie coïncident. Supposez qu'un bloc projette une largeur $d$ vers une largeur supérieure
   $d'$, de sorte que son corps se termine par une couche de largeur $d'$ et que la voie directe doive elle aussi
   produire une sortie de largeur $d'$. Proposez une manière de construire cette voie directe avec
   des paramètres et une autre sans paramètres. Dans chaque cas, comptez les paramètres supplémentaires et
   précisez quelles coordonnées de sortie reçoivent encore la voie identité.

<!--en:e4d31e2a-->
3. [code] **Un module construit de zéro.** ● En Python pur et NumPy, sans aucune
   classe de base d'un framework, écrivez une classe `Parameter` qui encapsule un tableau ainsi
   qu'une classe minimale `Module` dont la méthode `__setattr__` enregistre tout objet
   `Parameter` ou `Module` affecté à un attribut. Dotez `Module` d'une méthode `parameters()` qui
   parcourt récursivement les enfants enregistrés. Écrivez une sous-classe `Linear` de
   `Module` détenant une matrice de poids et un biais, construisez un MLP à deux couches à partir de deux
   instances de cette classe, et vérifiez que `parameters()` renvoie bien les quatre tableaux.
   Stockez ensuite les deux couches dans une simple liste, observez ce que renvoie `parameters()`,
   puis étendez `Module` afin que la version à base de liste retrouve elle aussi les quatre
   tableaux.

    *Adapté du cours CMU 10-714,
    [Homework 2](https://github.com/dlsyscourse/hw2), Question 2.*

<!--en:e7aab761-->
4. [code] **Largeur d'entrée différée.** Construisez un conteneur `nn.Sequential` contenant
   `nn.Dense(256, activation='relu')` et `nn.Dense(10)`, appelez
   `initialize()`, puis faites-lui traiter un lot à 20 caractéristiques suivi d'un
   lot à 30 caractéristiques. Expliquez le résultat à partir de ce que la première passe avant
   a effectué sur chaque couche. Décrivez ensuite un modèle capable d'accepter des entrées de
   l'une ou l'autre largeur tout en partageant toutes les couches situées après la première.

<!--en:f6963bdc-->
4. [code] **Largeur d'entrée différée.** Construisez
   `net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))`
   puis faites-lui traiter un lot à 20 caractéristiques suivi d'un lot à 30
   caractéristiques. Expliquez le résultat à partir de ce que la première passe avant a effectué sur
   chaque couche. Décrivez ensuite un modèle capable d'accepter des entrées de l'une ou l'autre largeur
   tout en partageant toutes les couches situées après la première.

<!--en:e598fbeb-->
4. [code] **Largeur d'entrée différée.** Construisez un conteneur `tf.keras.Sequential` contenant
   `tf.keras.layers.Dense(256, activation='relu')` et
   `tf.keras.layers.Dense(10)`, puis faites-lui traiter un lot à 20 caractéristiques suivi
   d'un lot à 30 caractéristiques. Expliquez le résultat à partir de ce que la
   première passe avant a effectué sur chaque couche. Décrivez ensuite un modèle capable d'accepter
   des entrées de l'une ou l'autre largeur tout en partageant toutes les couches situées après la première.

<!--en:550b8fd7-->
4. [code] **Sous-modules partagés.** Réutiliser un même module enfant en plusieurs emplacements
   transforme l'arbre de modules de la :numref:`fig_blocks` en un graphe orienté acyclique. Construisez un
   petit réseau qui emploie le même enfant à deux endroits distincts. Prédisez, puis
   vérifiez : le jeu de paramètres de l'enfant partagé apparaît-il une ou deux fois dans
   `nnx.state(net, nnx.Param)` ? La fonction `nnx.split(net)` sépare un
   module en une définition statique de graphe et son état, tandis que `nnx.merge`
   reconstruit un module à partir des deux. Après un tel aller-retour, les deux
   emplacements désignent-ils toujours le même objet au sens de l'opérateur `is` ?

<!--en:aa93c36f-->
[Discussions](https://d2l.discourse.group/t/36752)

<!--en:2f7264e4-->
Modules et construction de modèles<br>**arbres de modules · enregistrement des enfants · conteneurs · blocs résiduels · formes différées · configurations**

<!--en:b7c373ba-->
::: {.slide title="Pourquoi les modèles exigent une abstraction d'inventaire récursive"}

<!--en:cd4a7eba-->
[Motivation et changement d'échelle]{.kicker}

<!--en:e7fff520-->
- **Des centaines de tenseurs de poids répartis :** Llama 3 8B empile 32 blocs de transformeur comptant chacun 9 tableaux de paramètres ainsi que 3 tableaux externes, soit $32 \times 9 + 3 = 291$ tenseurs distincts.

<!--en:71cac550-->
- **Cycle de vie du tout-ou-rien :** chaque tenseur doit être découvert par l'optimiseur, sérialisé dans les points de contrôle, initialisé et transféré en mémoire GPU.

<!--en:62645375-->
- **Risque d'échec silencieux :** omettre un tableau de poids du registre du module ne lève aucune erreur lors d'une passe avant sur CPU ; ces poids restent simplement figés à leur valeur initiale.

<!--en:4a2b54c0-->
::: {.slide title="Un modèle est un arbre de modules adressé par chemin"}

<!--en:5cb42080-->
[L'arbre de modules]{.kicker}

<!--en:0471553d-->
- **Des modules à tous les niveaux :** chaque couche, chaque bloc composite et le réseau complet est un **module** qui détient des paramètres, enregistre des modules enfants et définit une passe avant.

<!--en:d311ca34-->
- **Chemins hiérarchiques :** chaque arête porte le nom d'attribut ou l'indice sous lequel le parent a enregistré l'enfant, si bien que chaque paramètre feuille est identifié de manière unique par son chemin depuis la racine (p. ex. bloc 1, couche 0, poids).

<!--en:cf1e22e5-->
::: {.slide title="Les conteneurs séquentiels enchaînent les enfants enregistrés"}

<!--en:4e6489ec-->
[L'abstraction de module]{.kicker}

<!--en:1ea22477-->
Lorsque les couches forment un pipeline linéaire, un conteneur séquentiel enregistre chaque enfant par indice entier et fait circuler les activations dans l'ordre d'insertion :

<!--en:0778c93d-->
::: {.slide title="Les sous-classes de module personnalisées enregistrent leurs attributs"}

<!--en:20141fff-->
[Sous-classer le module de base]{.kicker}

<!--en:0a1bc61c-->
- **Enregistrement automatique via `__setattr__` :** l'affectation `self.hidden = ...` insère l'enfant dans le registre du module ; toujours appeler `net(X)` afin d'exécuter les crochets et les constructeurs différés.

<!--en:b4337564-->
::: {.slide title="Toute opération globale sur le modèle parcourt le registre"}

<!--en:3ce9c1fb-->
[Pourquoi l'enregistrement est essentiel]{.kicker}

<!--en:885a4b19-->
- **Cinq parcours récursifs de l'arbre :** configuration de l'optimiseur, points de contrôle, transfert sur périphérique, initialisation et bascule de mode ou de crochets parcourent tous les enfants enregistrés.

<!--en:58cac2e5-->
- **Conséquence d'une couche non enregistrée :** ses poids ne sont jamais mis à jour, sont absents des points de contrôle, restent sur le CPU lorsque le modèle passe sur GPU et demeurent en mode entraînement (dropout, normalisation par lots) lors de l'évaluation.

<!--en:7523c68d-->
::: {.slide title="Au cœur d'un conteneur séquentiel : enregistrement et boucle" except="mxnet"}

<!--en:30c46ea7-->
[Construire un conteneur]{.kicker}

<!--en:01861dea-->
- Un conteneur séquentiel se contente d'enregistrer ses enfants dans `__init__` et de boucler sur eux dans `forward` :

<!--en:d7538afc-->
::: {.slide title="Au cœur d'un conteneur séquentiel : enregistrement et boucle" only="mxnet"}

<!--en:30c46ea7-2-->
[Construire un conteneur]{.kicker}

<!--en:e0090283-->
- Un conteneur séquentiel se contente d'enregistrer ses enfants dans `add` et de boucler sur eux dans `forward`.

<!--en:4ad2f89a-->
::: {.slide title="Un conteneur séquentiel en code" only="mxnet"}

<!--en:30c46ea7-3-->
[Construire un conteneur]{.kicker}

<!--en:5c9d74f5-->
::: {.slide title="Piège : les listes Python ordinaires cachent les couches à PyTorch" only="pytorch"}

<!--en:2676f33c-->
[Le piège de la simple liste]{.kicker}

<!--en:737ab418-->
- Stocker des couches dans une `list` Python ordinaire (`self.layers = [...]`) permet à `forward` de s'exécuter, mais `net.parameters()` reste vide (`0` paramètre au lieu de `7,946`) :

<!--en:b4dc338f-->
::: {.slide title="Piège : les listes Python ordinaires cachent les couches à Gluon" only="mxnet"}

<!--en:2676f33c-2-->
[Le piège de la simple liste]{.kicker}

<!--en:2cc63625-->
- Les couches placées dans une simple `list` Python échappent à `net.initialize()` et `net.collect_params()` (`0` paramètre au lieu de `7,946`) :

<!--en:5f768681-->
::: {.slide title="Un modèle partiellement enregistré fige silencieusement ses couches internes" only="pytorch,mxnet"}

<!--en:a403ba1f-->
[Le bogue silencieux à l'entraînement]{.kicker}

<!--en:85d9f12b-->
Couches externes en attributs, couches intermédiaires dans une simple liste : l'optimiseur accepte le modèle sans broncher.

<!--en:587095de-->
- **Les gradients passent, les poids restent figés :** `self.first` est mis à jour (`True`), mais l'optimiseur n'a jamais reçu `self.blocks`, de sorte que leurs poids ne changent jamais (`False, False`).

<!--en:60277e89-->
::: {.slide title="Keras inspecte les listes Python affectées aux attributs" only="tensorflow"}

<!--en:b6fc425e-->
[Enregistrement des conteneurs dans Keras]{.kicker}

<!--en:b38d91c8-->
- La méthode `__setattr__` de Keras inspecte automatiquement les listes, n-uplets et dictionnaires Python affectés aux attributs du modèle, assurant le suivi des $7{,}946$ paramètres :

<!--en:4a6a0e66-->
::: {.slide title="Flax NNX rejette les simples listes de modules dès la construction" only="jax"}

<!--en:a68cc404-->
[Enregistrement des conteneurs dans NNX]{.kicker}

<!--en:c5a46a49-->
- Flax NNX inspecte les attributs lors de `__init__` et lève immédiatement une `ValueError` si une simple liste Python contient un `nnx.Module` :

<!--en:7de00c86-->
::: {.slide title="Corriger l'enregistrement des listes avec des conteneurs de modules" only="pytorch"}

<!--en:a299d511-->
[Conteneurs de collections enregistrées]{.kicker}

<!--en:f4064094-->
- Encapsuler les collections dynamiques de couches dans `nn.ModuleList` (ou `nn.ModuleDict`) pour que les $7{,}946$ paramètres soient tous enregistrés dans l'arbre de modules :

<!--en:5c23b3b7-->
::: {.slide title="Corriger l'enregistrement des listes avec register_child" only="mxnet"}

<!--en:a299d511-2-->
[Conteneurs de collections enregistrées]{.kicker}

<!--en:93884adb-->
- Enregistrer chaque bloc d'une liste Python via `self.register_child(layer)` afin que les $7{,}946$ paramètres apparaissent tous dans `net.collect_params()` :

<!--en:8a043e9c-->
::: {.slide title="Keras interdit de rattacher des couches après la construction" only="tensorflow"}

<!--en:daeb14b0-->
[Intégrité structurelle dans Keras]{.kicker}

<!--en:7d1f0e4e-->
- Keras verrouille l'arbre de modules une fois les variables construites : rattacher une nouvelle couche ultérieurement lève immédiatement une `ValueError` :

<!--en:13947ed0-->
::: {.slide title="Corriger l'enregistrement des listes avec nnx.List" only="jax"}

<!--en:a299d511-3-->
[Conteneurs de collections enregistrées]{.kicker}

<!--en:7b7d3c1c-->
- Encapsuler la séquence de couches dans `nnx.List` (ou `nnx.Dict`) enregistre chaque sous-module enfant dans `nnx.state(net, nnx.Param)` :

<!--en:248c6e17-->
::: {.slide title="Passes avant personnalisées : la connexion résiduelle"}

<!--en:cebd09f3-->
[Câblage non séquentiel]{.kicker}

<!--en:3b4028d2-->
La méthode de passe avant d'un module peut exprimer des embranchements et des voies directes arbitraires, comme un **bloc résiduel** qui ajoute directement son entrée à une transformation à deux couches $f(\mathbf{x})$ :

<!--en:59ce64d9-->
- **Référence identité :** lorsque $f(\mathbf{x}) = \mathbf{0}$, le bloc réalise l'application identité $\mathbf{y} = \mathbf{x}$, permettant aux empilements profonds d'apprendre des corrections incrémentales.

<!--en:d90e2711-->
- **Invariant de forme :** l'addition élément par élément exige que $\mathbf{x}$ et $f(\mathbf{x})$ partagent exactement la même largeur de caractéristiques `num_hiddens`.

<!--en:8fe76e64-->
::: {.slide title="Implémenter un module ResidualBlock réutilisable"}

<!--en:a7eba2f1-->
[La passe avant n'est que du Python]{.kicker}

<!--en:bdf52681-->
Aucune primitive spéciale du framework n'est requise pour une connexion directe : la méthode de passe avant renvoie simplement `X + self.body(X)` :

<!--en:31234696-->
::: {.slide title="Exécution immédiate et compilée : contraintes de traçage" only="tensorflow,jax"}

<!--en:fa83dc38-->
[Limites de la compilation de graphes]{.kicker}

<!--en:38f183d1-->
- `d2l.Trainer` compile les pas d'entraînement en traçant `forward` une seule fois sur des tenseurs symboliques :

<!--en:ee85e00e-->
::: {.slide title="Exécution immédiate et traçage de graphe" only="pytorch,mxnet"}

<!--en:2c5d34c6-->
[Modes d'exécution de la passe avant]{.kicker}

<!--en:dbc205ea-->
- **Exécution immédiate (par défaut) :** évalue le code ligne par ligne sur des valeurs concrètes, de sorte que les structures `if`/`while` dépendant des données et le débogage par `print` fonctionnent directement.

<!--en:7a92b5da-->
- **Traçage de graphe compilé :** les boucles statiques sur les modules enregistrés (`for block in self.blocks:`) se déroulent proprement, tandis que les branchements dépendant des données exigent des primitives de contrôle symboliques.

<!--en:bbf5b9e4-->
::: {.slide title="Les couches différées déduisent les formes d'entrée au premier lot" except="jax"}

<!--en:b33592e8-->
[Inférence différée des formes]{.kicker}

<!--en:4e787cee-->
- Les couches différées ne précisent que leur largeur de sortie à la construction et matérialisent leurs matrices de poids lors de la première passe avant :

<!--en:4ef4c689-->
::: {.slide title="Flax NNX alloue des formes explicites dès la construction" only="jax"}

<!--en:a85c5454-->
[Allocation immédiate des paramètres]{.kicker}

<!--en:5e425922-->
- Les couches Flax NNX exigent à la fois la largeur d'entrée et la largeur de sortie (`nnx.Linear(20, 256, rngs=rngs)`) et allouent immédiatement leurs poids dans `__init__` :

<!--en:31e29cc0-->
::: {.slide title="Initialiser un modèle différé après une passe à blanc" except="jax"}

<!--en:ea9b63f7-->
[Matérialiser les formes avant l'entraînement]{.kicker}

<!--en:cf6054be-->
- Comme les initialiseurs à préservation de variance dépendent de $n_{\text{in}}$ et $n_{\text{out}}$, les couches différées doivent exécuter une passe avant factice (**passe à blanc**) avant toute initialisation personnalisée :

<!--en:081f8eff-->
::: {.slide title="Séparer la configuration d'architecture du code constructeur"}

<!--en:ee5e5887-->
[Configurations par dataclass]{.kicker}

<!--en:f23684f3-->
- En production, les hyperparamètres sont isolés dans une `@dataclass` sérialisable associée à une fonction `build`.

<!--en:fdacb501-->
::: {.slide title="Construire un modèle à partir d'une configuration"}

<!--en:ee5e5887-2-->
[Configurations par dataclass]{.kicker}

<!--en:6609d151-->
::: {.slide title="Comptabilité exacte des paramètres à partir de la configuration"}

<!--en:1ae01bc5-->
[Calcul analytique et parcours d'arbre]{.kicker}

<!--en:53383120-->
Avec des largeurs explicites dans `MLPConfig(num_inputs=784, num_hiddens=256, num_blocks=4, num_outputs=10)`, le nombre exact de paramètres se calcule sur papier et se vérifie sur tout l'arbre de modules :

<!--en:b34552a3-->
| Composant du module | Formule de forme ($W + b$) | Nombre de paramètres |

<!--en:3bde9471-->
| **Projection d'entrée (`0`)** | $784 \times 256 + 256$ | $200{,}960$ |

<!--en:cf8e2b33-->
| **4 blocs résiduels (`1..4`)** | $4 \times 2 \times (256 \times 256 + 256)$ | $526{,}336$ |

<!--en:b25b68da-->
| **Tête de sortie (`5`)** | $256 \times 10 + 10$ | $2{,}570$ |

<!--en:4353a49c-->
| **Réseau complet** | **10 couches linéaires (20 tenseurs de paramètres)** | **$729{,}866$** |

<!--en:04f1ab25-->
::: {.slide title="Vérification des acquis : arbres de modules et échelle des paramètres"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:3fc4d349-->
Résoudre ces deux questions à partir de l'architecture `MLPConfig` ($d_{\text{in}}=784$, $K$ blocs résiduels de largeur $d$, $d_{\text{out}}=10$) :

<!--en:117f79b5-->
1. Supposer qu'un programmeur stocke les 4 blocs résiduels (`d = 256`) dans une simple `list` Python (dans un framework qui n'inspecte pas les listes) tout en affectant les couches d'entrée et de sortie à `self.first` et `self.last`. Combien de paramètres l'optimiseur reçoit-il, et que se passe-t-il sur un GPU ?

<!--en:87edfa2f-->
2. Pourquoi le fait de doubler simultanément `num_hiddens` ($256 \to 512$) et `num_blocks` ($4 \to 8$) multiplie-t-il le nombre total de paramètres par plus de $6\times$ ($729{,}866 \to 4{,}609{,}546$) ?

<!--en:557b98b6-->
**Réponses :**

<!--en:17c6a71a-->
1. **Seulement $200{,}960 + 2{,}570 = 203{,}530$ paramètres** parviennent à l'optimiseur ; les $526{,}336$ paramètres des blocs restent figés. L'appel `.to(gpu)` ne déplace que les couches externes, ce qui provoque un échec dès la première passe avant par incompatibilité de périphérique CPU/GPU.

<!--en:c4164c9a-->
2. Les poids de chaque bloc résiduel croissent de façon **quadratique** avec la largeur ($2 d^2$) et linéaire avec la profondeur ($K$), ce qui multiplie les paramètres des blocs d'un facteur $2^2 \times 2 = 8\times$ ($526{,}336 \to 4{,}202{,}496$).

<!--en:dd3ba2d2-->
::: {.slide title="Résumé : modules et construction de modèles"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:d4235c82-->
| Concept | Mécanisme ou règle | Conséquence système pratique |

<!--en:218dbe90-->
| **Arbre de modules** | Hiérarchie récursive de couches et blocs ; les feuilles portent les paramètres | Chaque paramètre est désigné de façon unique par son chemin pointé depuis la racine |

<!--en:d70f46d6-->
| **Enregistrement** | `__setattr__` et conteneurs de modules enregistrés | Les simples listes non enregistrées cachent leurs couches à l'optimiseur, aux sauvegardes et au GPU |

<!--en:d32c19e2-->
| **`forward` sur mesure** | Code tensoriel Python arbitraire (p. ex. $\mathbf{x} + f(\mathbf{x})$) ; appeler `net(X)` | Les pas compilés interdisent les branchements Python sur la valeur des tenseurs |

<!--en:f3d500f0-->
| **Couches différées** | Infèrent $n_{\text{in}}$ au premier mini-lot ; initialiser après une passe à blanc | Pratiques pour prototyper ; préférer des largeurs explicites en production |

<!--en:fa2f20b7-->
| **Config + constructeur** | Hyperparamètres `@dataclass` sérialisables + fonction `build(cfg)` | Reconstruire un modèle exige les poids, la configuration et le code constructeur |
