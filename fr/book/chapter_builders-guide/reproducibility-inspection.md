<!--en:780fdc3f-->
# Reproductibilité et inspection

<!--en:8d1c4c05-->
Supposons que vous modifiiez une seule ligne dans un script d'entraînement et que l'exactitude de validation sur Fashion-MNIST progresse de 0,3 point de pourcentage. Avant de crier victoire, il vous faut savoir de combien varient spontanément deux exécutions du script *inchangé*. À la :numref:`subsec_seed_spread`, nous exécutons cinq fois une régression softmax en ne faisant varier que la graine aléatoire et observons les exactitudes finales s'étaler sur un à quatre points de pourcentage sous le seul effet de l'initialisation des poids et du brassage des lots, noyant complètement un gain de 0,3 point.

<!--en:413b2575-->
Déboguer un entraînement qui plante pose le problème symétrique : si la perte explose vers NaN après des heures de calcul, nous voulons reproduire la séquence exacte des pas ayant mené au plantage, puis observer l'intérieur du réseau en cours d'exécution afin d'identifier quelle couche a émis la première valeur non finie.

<!--en:79b67299-->
Cette section traite ces deux volets conjointement. Dans un premier temps, nous rendons les exécutions reproductibles en contrôlant les générateurs de nombres pseudo-aléatoires : graines globales, objets générateurs privés et processus ouvriers des chargeurs de données, avant d'aborder la subtilité plus délicate propre aux GPU, à savoir la non-associativité de la virgule flottante lors des réductions atomiques parallèles. Dans un second temps, nous inspectons des modèles en cours d'exécution sans modifier leur code à l'aide de *crochets* (hooks) et de leurs équivalents selon les frameworks afin de relever l'échelle des activations, de capturer la première couche produisant un NaN et de surveiller les normes des gradients. Les deux volets se renforcent mutuellement : des diagnostics internes ne sont comparables entre deux versions de code que si rien d'autre ne change d'une exécution à l'autre. En première lecture, n'hésitez pas à parcourir rapidement les sous-sections consacrées aux objets générateurs et aux ouvriers de chargement de données, quitte à y revenir lorsque vos pipelines appliqueront des augmentations aléatoires.

<!--en:b067c583-->
## Graines et générateurs de nombres aléatoires

<!--en:0127875f-->
L'aléatoire s'immisce dans un pipeline d'entraînement par bien plus d'endroits que ne l'imaginent la plupart des praticiens : initialisation des poids (:numref:`sec_init_param`), masques de dropout à chaque pas, brassage des mini-lots d'époque en époque, augmentations aléatoires de données (recadrages, retournements, variation aléatoire des couleurs) et processus ouvriers parallèles du chargeur de données. Chaque nombre aléatoire provient d'un *générateur de nombres pseudo-aléatoires* (PRNG), un algorithme déterministe dont toute la suite est fixée par sa *graine* initiale. Fixer la graine de chaque générateur sollicité par le pipeline verrouille par conséquent tous les tirages aléatoires.

<!--en:2ba98bfe-->
### Graines globales

<!--en:9d73e200-->
Les frameworks d'apprentissage profond tirent leurs nombres aléatoires soit d'un générateur global partagé, soit d'un état de générateur transmis explicitement en argument. Ci-dessous, nous illustrons l'usage des graines sur une petite boucle d'entraînement de cinq pas où les poids comme les entrées synthétiques proviennent d'une unique source initialisée par graine.

<!--en:cf3ba6fc-->
`mnp.random.seed(k)` initialise les générateurs globaux CPU et GPU du framework (notons que le module `random` de Python et `np.random` de NumPy doivent être initialisés séparément s'ils sont utilisés).

<!--en:53506c71-->
`torch.manual_seed(k)` initialise les générateurs globaux CPU et GPU du framework (notons que le module `random` de Python et `np.random` de NumPy doivent être initialisés séparément s'ils sont utilisés).

<!--en:68f19a14-->
`tf.keras.utils.set_random_seed(k)` initialise en un seul appel le module `random` de Python, le générateur global de NumPy et celui de TensorFlow.

<!--en:7fd5ff02-->
JAX ne possède aucun générateur aléatoire global : chaque fonction aléatoire reçoit une *clé* explicite (`jax.random.key(seed)`), dont on dérive des flux indépendants via `jax.random.split`.

<!--en:057b4195-->
Les deux exécutions avec `seed=0` coïncident *bit à bit* (chaque poids ainsi que la perte finale sont identiques) parce que des poids initiaux, des données et une arithmétique déterministe identiques produisent des gradients identiques (nous étudions l'ordre des opérations à la :numref:`subsec_deterministic_arithmetic`). Passer la graine à `1` produit une trajectoire et une perte distinctes.

<!--en:9c977d4e-->
Nous avons placé l'exécution TensorFlow sur le CPU. Sur un GPU, ce même code initialisé par graine donne des pertes égales mais, lors de certaines exécutions, des poids qui diffèrent sur leurs derniers bits.

<!--en:6090b59f-->
### Objets générateurs

<!--en:793e7e1e-->
S'appuyer sur un unique PRNG global couple entre eux tous les fragments de code qui y puisent : ajouter une seule couche supplémentaire ou un affichage aléatoire temporaire pendant le débogage décale tout le flux aval, modifiant silencieusement à la fois les découpages entraînement/validation, les initialisations de poids et les masques de dropout. Un *objet générateur* privé isole un flux derrière sa propre graine afin que des tirages sans rapport effectués ailleurs ne puissent jamais le perturber.

<!--en:e1f6826f-->
Comme MXNet ne dispose pas d'objets générateurs privés, nous réinitialisons la graine juste avant les tirages qui doivent rester fixes :

<!--en:d9fa398e-->
`torch.Generator().manual_seed(42)` crée un flux PRNG isolé insensible aux tirages globaux :

<!--en:30e176b6-->
`tf.random.Generator.from_seed(42)` crée un flux PRNG isolé insensible aux tirages globaux :

<!--en:1987db8e-->
Chaque clé JAX est déjà une valeur isolée sans état : des tirages effectués avec `key_other` n'affectent jamais `key_split` :

<!--en:819be5c3-->
### Processus ouvriers des chargeurs de données

<!--en:d0fdb1b0-->
Lorsque les chargeurs de données préparent les mini-lots dans des processus *ouvriers* parallèles, l'augmentation aléatoire des données introduit deux modes de défaillance silencieux. Si les ouvriers sont créés par l'appel système `fork` comme clones du processus principal sans réinitialisation de graine, chaque ouvrier hérite exactement du même état de générateur et produit des augmentations « aléatoires » identiques. Inversement, si chaque ouvrier s'initialise à partir de l'entropie du système d'exploitation, deux exécutions ne concorderont jamais.

<!--en:4c5a77d1-->
Le `DataLoader` de Gluon duplique par *fork* des processus ouvriers dotés de copies identiques de l'état global du générateur NumPy et n'accepte aucun `worker_init_fn`. Pour éviter des tirages identiques entre ouvriers, initialisez un générateur par exemple `np.random.default_rng([seed, i])` à l'intérieur de `__getitem__` (et appelez `np.random.seed` pour fixer l'ordre de brassage du chargeur) :

<!--en:40c42393-->
`DataLoader` initialise les générateurs PyTorch, `random` et NumPy global de chaque ouvrier à partir de `base_seed + worker_id`, mais un attribut privé `np.random.default_rng()` attaché au `Dataset` est cloné à l'identique dans les ouvriers issus de *fork* à moins d'être réinitialisé dans `worker_init_fn` à l'aide de `torch.utils.data.get_worker_info().seed` :

<!--en:ced52432-->
`tf.data` exécute des fils parallèles au sein d'un même processus et accepte des graines explicites (`Dataset.shuffle(buffer_size, seed=0)`), ce qui évite par construction toute duplication de générateur liée à *fork* :

<!--en:366eae85-->
Dans JAX, les ouvriers reçoivent des clés explicites dérivées via `jax.random.split(key, num_workers)` et `jax.random.fold_in(key, epoch)`, rendant tout partage accidentel d'état impossible sauf à transmettre la même clé à deux ouvriers.

<!--en:47ae25b0-->
Sans réinitialisation de graine par ouvrier ou par exemple, les deux ouvriers produisent des nombres « aléatoires » identiques à la première ligne ; une initialisation appropriée donne à la seconde ligne des tirages distincts et reproductibles.

<!--en:433648de-->
### L'aléatoire comme valeur

<!--en:abb71f5b-->
Tous les bogues d'ouvriers ci-dessus proviennent d'un état mutable caché de générateur, copié ou partagé implicitement en coulisses. Les interfaces aléatoires fonctionnelles éliminent tout état caché en traitant l'aléatoire comme une valeur explicite : chaque appel aléatoire reçoit une clé, l'appeler deux fois avec la même clé renvoie exactement les mêmes nombres, et les flux indépendants s'obtiennent en scindant explicitement les clés. Certes, vous pouvez encore réutiliser accidentellement une clé, mais cette réutilisation se lit directement dans le code. Le prix à payer consiste à faire circuler des clés à travers chaque fonction stochastique. Une graine globale n'est que le raccourci implicite de ce même contrat, et les objets générateurs privés rétablissent une isolation explicite partout où elle est nécessaire.

<!--en:79286e64-->
Le module `jax.random` de JAX fonctionne de cette manière.

<!--en:5bfdcc53-->
### La dispersion selon les graines

<!--en:b09ee08c-->
Mesurons à présent la variance d'une graine à l'autre évoquée en ouverture de section. Ci-dessous, nous entraînons une régression softmax (:numref:`sec_softmax_concise`) sur Fashion-MNIST pendant trois époques sur GPU pour cinq graines (de 0 à 4), en initialisant chaque générateur impliqué et en renvoyant pour chaque exécution l'exactitude finale en validation ainsi que les poids obtenus.

<!--en:0eba80b7-->
Bien que ces cinq exécutions utilisent strictement le même code et les mêmes hyperparamètres, leurs exactitudes finales s'étalent sur un à quatre points de pourcentage autour de 81 %, confirmant qu'un bond de 0,3 point observé sur un seul essai n'est que pur bruit. Toute comparaison empirique rigoureuse rapporte systématiquement la moyenne et la dispersion sur plusieurs graines.

<!--en:dfccefef-->
Pour vérifier que seul le choix de la graine expliquait ces écarts, nous relançons `seed=0` et comparons tant l'exactitude que chacun des poids à ceux de la première exécution :

<!--en:22f03a31-->
Cette nouvelle exécution retrouve exactement l'exactitude de validation du premier essai. Que chaque poids coïncide ou non jusqu'au dernier bit dépend de la question de savoir si le GPU additionne les nombres flottants dans un ordre fixe, ce que les graines seules ne contrôlent pas (:numref:`subsec_deterministic_arithmetic`).

<!--en:a3b12252-->
Sur un GPU, la réduction du gradient des biais dans TensorFlow additionne les termes selon un ordre de fils non déterministe, de sorte que deux exécutions GPU partageant la même graine peuvent différer de $\sim 10^{-6}$ sur leurs bits de poids faible.

<!--en:b5c89c5b-->
## Arithmétique déterministe

<!--en:d65803ff-->
Fixer les graines détermine *quels* nombres aléatoires une exécution tire, mais pas *comment* l'arithmétique à virgule flottante les combine. Comme chaque addition flottante arrondit son résultat à la valeur représentable la plus proche, l'addition à virgule flottante n'est *pas* associative : modifier l'ordre de sommation peut modifier le résultat.

<!--en:8521042d-->
Trois nombres float32 rendent cet effet flagrant. Au voisinage de $10^8$, deux nombres float32 adjacents sont espacés de 8 (:numref:`sec_numerics`), de sorte que $-10^8 + 1$ s'arrondit directement à $-10^8$ :

<!--en:4b435b31-->
Déplacer simplement les parenthèses fait passer le résultat de `1.0` à `0.0`. Dans les longues réductions, l'écart est plus subtil mais omniprésent : additionner un million de flottants de gauche à droite ou de droite à gauche diffère couramment sur les bits de poids faible.

<!--en:53fd63a2-->
Sur un CPU utilisant un nombre fixe de fils d'exécution, l'ordre de réduction demeure généralement constant, de sorte que les exécutions initialisées par graine se répètent fidèlement. Sur un GPU, des milliers de fils s'exécutent en concurrence, et plusieurs noyaux rapides (notamment les gradients de plongement, les additions dispersées, certaines passes arrière de convolution et diverses réductions) accumulent leurs résultats partiels au moyen d'*additions atomiques* qui s'appliquent selon l'ordre dans lequel les fils terminent. Deux exécutions partageant exactement la même graine sur le même GPU peuvent par conséquent diverger sur leurs derniers bits, écart que la dynamique chaotique des pas de gradient finit par amplifier jusqu'à produire des courbes de perte visiblement distinctes. Chaque framework propose un mode déterministe (ou un noyau de remplacement) imposant un ordre de sommation fixe, généralement au prix d'un léger surcoût en temps de calcul. Ci-dessous, nous observons directement ce phénomène sur une *addition dispersée* (scatter-add) sur GPU qui répartit et additionne deux fois de suite un million de nombres aléatoires dans dix compartiments.

<!--en:b25f296d-->
`MXNET_ENFORCE_DETERMINISM=1` restreint les algorithmes de convolution cuDNN mais laisse `npx.index_add` non déterministe sur GPU ; réécrire l'addition dispersée sous la forme d'une multiplication matricielle par codage disjonctif complet utilise une réduction cuBLAS à ordre fixe :

<!--en:2fa8700c-->
`torch.use_deterministic_algorithms(True)` bascule des opérations telles que `index_add_` vers des noyaux déterministes (ou lève une `RuntimeError` s'il n'en existe aucun) :

<!--en:382a8f91-->
`tf.config.experimental.enable_op_determinism()` impose des noyaux GPU déterministes (tels que `tf.math.unsorted_segment_sum`) pour toute la durée restante du processus :

<!--en:3ca14d76-->
Passer `compiler_options={'xla_gpu_deterministic_ops': True}` à `jax.jit` (ou définir `XLA_FLAGS=--xla_gpu_deterministic_ops=true`) force des réductions GPU XLA déterministes :

<!--en:bd0d194f-->
Sans mode déterministe, deux additions dispersées consécutives sur strictement les mêmes données GPU diffèrent de quelques millièmes sur des sommes de quelques centaines ; avec un noyau déterministe, les deux appels coïncident bit à bit.

<!--en:eb43d523-->
Une fois cette option activée, toute opération aléatoire doit recevoir une graine, puisqu'une opération qui s'initialise elle-même à partir du système d'exploitation est elle aussi non déterministe. Nous pouvons illustrer cette règle en effaçant la graine globale :

<!--en:b227241b-->
Gardons à l'esprit la portée exacte de la reproductibilité bit à bit : elle ne vaut que sur une même machine, une même pile logicielle et une même configuration matérielle ; aucun framework ne garantit des bits identiques d'une version de bibliothèque à l'autre, entre architectures GPU différentes ou entre CPU et GPU. Le déterminisme bit à bit constitue un précieux outil de *débogage* pour isoler par dichotomie le pas exact où deux exécutions divergent. La reproductibilité scientifique est à la fois plus souple et plus exigeante : toute amélioration réelle (« cette modification architecturale améliore l'exactitude ») doit se vérifier de manière robuste sur plusieurs graines, présentée sous forme de moyenne et de dispersion comme à la :numref:`subsec_seed_spread` (environ 81 %, s'étalant sur 1 à 4 points). Tout comme avec les formats sur 16 bits (:numref:`sec_numerics`), toute conclusion qui s'inverse lorsqu'on change de graine ou d'arrondi sur le dernier bit réclame des preuves plus solides.

<!--en:7a4c3dc7-->
## Inspection des modèles par crochets

<!--en:1dab14a0-->
Reproduire un bogue de manière fiable prouve son existence, mais n'indique pas *où* il prend naissance à l'intérieur du réseau. Insérer des instructions d'affichage dans la méthode `forward` de chaque couche est maladroit, voire impraticable pour des modèles issus de bibliothèques tierces dont vous ne souhaitez pas dupliquer le code source. Un *crochet* résout élégamment ce problème : il s'agit d'une fonction de rappel enregistrée depuis l'extérieur du modèle et invoquée automatiquement par le framework avant ou après l'exécution d'une couche.

<!--en:94e3a019-->
`block.register_forward_hook(f)` exécute `f(block, inputs, output)` à l'intérieur de `__call__` après `forward` (et `register_forward_pre_hook` s'exécute avant).

<!--en:85a52851-->
`module.register_forward_hook(f)` exécute `f(module, inputs, output)` à l'intérieur de `__call__` après `forward` (et renvoyer un nouveau tenseur remplace la sortie).

<!--en:0059043d-->
Keras ne propose pas d'interface externe de crochets ; à la place, nous construisons un `tf.keras.Model` secondaire exposant les tenseurs symboliques intermédiaires d'un graphe fonctionnel, ou nous enregistrons les tenseurs au sein d'une méthode `call` personnalisée.

<!--en:93fd9ace-->
`nnx.capture(net, nnx.Intermediate, method_outputs=nnx.Intermediate)(X)` capture la valeur de retour de chaque sous-module en un seul appel fonctionnel sans modifier le code du modèle.

<!--en:110a38bd-->
![L'enveloppe `__call__` vue comme un pipeline : l'entrée traverse les pré-crochets, puis la passe avant, puis les crochets, jusqu'à la sortie, les deux étapes de crochets apparaissant en orange pointillé face au bleu plein de la passe avant, avec une flèche latérale reliant l'étape des crochets à un observateur capable de capturer, vérifier ou modifier le flux.](../img/bg-hooks.svg)

<!--en:eadf3c9b-->
Pour nos exemples d'inspection, nous construisons un empilement résiduel de huit blocs de largeur 64 placé entre une couche à 20 entrées et une tête à 10 sorties (:numref:`sec_model_construction`), chaque bloc calculant $\mathbf{h} = \mathbf{x} + \textrm{body}(\mathbf{x})$ avec des poids initialisés selon Xavier (:numref:`subsec_xavier`) et des biais nuls. Nous laissons délibérément ce réseau sans graine fixée afin que chaque exécution tire de nouveaux poids aléatoires, raison pour laquelle les mesures diagnostiques ci-dessous sont données sous forme de plages typiques.

<!--en:6c29c95f-->
Les exécutions initialisées par graine qui précèdent ont laissé le générateur global de MXNet dans un état déterminé qui fixerait également les poids de ce modèle ; la cellule commence donc par réinitialiser le générateur à partir de l'entropie du système d'exploitation.

<!--en:9337b795-->
Les exécutions initialisées par graine qui précèdent ont laissé le générateur global de PyTorch dans un état déterminé qui fixerait également les poids de ce modèle ; la cellule commence donc par réinitialiser le générateur à partir de l'entropie du système d'exploitation avec `torch.seed()`.

<!--en:ea90c59f-->
### Statistiques d'activation

<!--en:17ec0ccf-->
À la :numref:`sec_init_param`, nous avions bouclé manuellement sur les blocs pour mesurer l'écart-type des activations selon la profondeur. Grâce aux crochets, nous pouvons recueillir exactement ce même profil sur un modèle non modifié en quelques lignes seulement, sur un mini-lot de 256 entrées tirées selon la loi normale centrée réduite :

<!--en:1972d24e-->
L'écart-type des activations croît régulièrement avec la profondeur, passant d'environ 0,7 juste après la couche d'entrée à environ 3 à 4,5 après le huitième bloc, en étroit accord avec la théorie. L'initialisation de Xavier confère aux poids de la couche d'entrée $20 \to 64$ une variance de $2/84$, ce qui produit en sortie une variance de $20 \cdot 2/84 \approx 0.48$ (soit un écart-type de 0,69). Chaque bloc résiduel ajoute ensuite une sortie de branche approximativement non corrélée dont la variance vaut la moitié de sa variance d'entrée (la première couche linéaire préserve la variance, ReLU divise par deux le carré moyen et la seconde couche linéaire préserve cette moitié), multipliant la variance totale par $1.5$ (et l'écart-type par $\sqrt{1.5} \approx 1.22$) à chaque bloc. Sur huit blocs, $0.69 \times 1.5^4 \approx 3.5$, valeur située en plein milieu de nos mesures. On retrouve exactement l'analyse de croissance de la variance de la :numref:`sec_init_param` (avec ici un facteur $1.5$ au lieu de $2$ sous initialisation de He), ce qui souligne pourquoi les branches résiduelles profondes gagnent à réduire l'échelle de leurs projections de sortie.

<!--en:bed2233b-->
Deux règles garantissent des crochets exempts de fuites mémoire : appelez systématiquement `.detach()` sur tout tenseur conservé dans un crochet (faute de quoi tout le graphe de différenciation automatique reste retenu en mémoire d'un pas à l'autre), et retirez toujours le descripteur du crochet (`h.detach()`) une fois l'inspection terminée.

<!--en:9f53bf92-->
Deux règles garantissent des crochets exempts de fuites mémoire : appelez systématiquement `.detach()` sur tout tenseur conservé dans un crochet (faute de quoi tout le graphe de différenciation automatique reste retenu en mémoire d'un pas à l'autre), et retirez toujours le descripteur du crochet (`h.remove()`) une fois l'inspection terminée.

<!--en:839d6c17-->
`probe(X)` n'attache aucun état persistant au modèle ; rien n'a donc besoin d'être détaché ni retiré par la suite.

<!--en:d7b15839-->
`nnx.capture` n'attache aucun état persistant au modèle ; rien n'a donc besoin d'être détaché ni retiré par la suite.

<!--en:9070aa22-->
### Un détecteur de NaN

<!--en:2686433e-->
Lorsqu'une perte d'entraînement bascule soudainement à NaN au pas 40 000, votre première question de diagnostic est : *quelle couche a émis la première valeur non finie ?* Attacher un crochet de contrôle de finitude à chaque couche feuille désigne immédiatement la couche fautive en une seule passe avant, puisque les crochets se déclenchent dans l'ordre exact d'exécution avant. Pour tester notre détecteur, nous injectons délibérément un NaN dans un poids du troisième bloc résiduel (indice 3) :

<!--en:bfe1cfc8-->
Le crochet identifie aussitôt la couche corrompue au sein du bloc 3 sans ajouter la moindre instruction d'affichage dans les classes de couches. Bien entendu, intercepter un NaN introduit volontairement constitue le cas de démonstration idéal ; lors d'un véritable plantage d'entraînement, le détecteur désigne le premier *symptôme*, tandis que la cause sous-jacente (telle qu'une croissance incontrôlée des activations aboutissant à un dépassement de capacité) peut prendre racine plusieurs couches en amont.

<!--en:d4ae7e59-->
### Inspection des gradients

<!--en:7ae18d83-->
Nous pouvons surveiller la passe arrière avec la même précision. Puisque les activations avant croissaient au fil de nos huit blocs résiduels, les gradients croissent-ils en sens inverse ? En prenant pour perte la moyenne des carrés des sorties sur 256 entrées issues de la loi normale centrée réduite, nous relevons la norme du gradient à la sortie de chaque bloc résiduel ainsi que les normes des gradients des poids et du biais de la première couche linéaire du bloc 3.

<!--en:e54545bf-->
Pour inspecter les gradients des sorties intermédiaires sans crochets arrière, nous ajoutons un tenseur nul `Z` à la sortie de chaque bloc et dérivons par rapport à `Z` :

<!--en:d9dc6213-->
`module.register_full_backward_hook(f)` invoque `f(module, grad_input, grad_output)` pendant `backward()` (en se déclenchant selon l'ordre topologique inverse, du dernier bloc vers le premier) :

<!--en:762f5296-->
`tape.gradient(loss, [acts[1:], net.trainable_variables])` calcule en un seul appel les gradients à la fois par rapport aux sorties fonctionnelles intermédiaires et par rapport aux variables entraînables :

<!--en:32df3dcf-->
En remontant du huitième bloc vers le premier, la norme du gradient de sortie croît d'environ $1.2\times$ à $1.4\times$ par bloc (soit d'un facteur cinq à six sur tout l'empilement), reflétant la croissance avant en $1.22\times$ exactement pour la même raison : lors de la passe arrière, chaque bloc résiduel rajoute le gradient de la branche au gradient de la connexion directe. Prises isolément, les normes des gradients des paramètres disent peu de chose, mais les comparer selon la profondeur ou suivre leur évolution au fil des pas d'entraînement révèle immédiatement toute dynamique de disparition ou d'explosion (voir les exercices).

<!--en:3580cd70-->
Rappelons ce que ces outils de débogage résolvent et ce qu'ils ne résolvent pas : ils ne peuvent pas forcer deux machines distinctes à concorder bit à bit, et une exécution unique ne saurait trancher si un gain expérimental est réel (pour cela, il faut comparer les distributions sur plusieurs graines). Néanmoins, combinés aux points de contrôle reprenables (:numref:`sec_read_write`), ils vous donnent toutes les briques nécessaires pour rejouer une tâche défaillante jusqu'au seuil du plantage et y attacher un crochet de diagnostic isolant la couche exacte en cause.

<!--en:f37062da-->
Le modèle de langage à 8 milliards de paramètres qui ouvrait ce chapitre n'a pas rétréci (il pèse toujours 32 GB en fp32), mais plus rien dans la manière dont les frameworks le manipulent ne relève désormais d'une boîte noire. Construire des architectures pilotées par configuration, auditer paramètres et tampons, initialiser des empilements profonds, écrire des couches et des gradients personnalisés, entraîner en précision mixte, sauvegarder des points de contrôle résistants aux pannes, gérer la mémoire GPU et inspecter des exécutions en direct : toutes ces opérations agissent sur un seul et même arbre de modules. Munis de cette boîte à outils d'ingénierie, nous sommes prêts à aborder les architectures conçues autour de la structure des données réelles, à commencer par les réseaux de neurones convolutifs dans le :numref:`chap_cnn`.

<!--en:30ac03ff-->
## Résumé

<!--en:36926a5c-->
Chaque choix aléatoire de l'entraînement (initialisation, brassage, dropout et augmentation de données) remonte à des générateurs de nombres pseudo-aléatoires pilotés par des graines, tandis que des objets générateurs privés ou des clés explicites empêchent du code extérieur de perturber un flux donné. Comme l'addition à virgule flottante n'est pas associative et que les opérations atomiques parallèles sur GPU somment dans un ordre arbitraire des fils, la répétabilité bit à bit requiert également des noyaux déterministes et ne vaut que sur une machine et une pile logicielle données : le déterminisme bit à bit constitue ainsi un outil de débogage, tandis que les conclusions scientifiques doivent se vérifier sur plusieurs graines. Enfin, les crochets avant et arrière (ainsi que leurs équivalents selon les frameworks) permettent d'inspecter l'échelle des activations, les normes des gradients et la première apparition de NaN au cœur de modèles non modifiés.

<!--en:2294243a-->
## Exercices

<!--en:3d307450-->
1. [code] **Bilan de variance résiduelle.** Notons $\mathbf{x}_k$, $\mathbf{b}_k$ et $\mathbf{h}_k$ l'entrée, la sortie du corps et la sortie du bloc $k$ de `net`, chaque variance étant prise sur l'ensemble des coefficients. Sur un lot, relevez pour chaque `ResidualBlock` la variance de $\mathbf{x}_k$ avec `register_forward_pre_hook` (le pré-crochet reçoit le n-uplet d'arguments, pensez donc à le dépaqueter), celle de $\mathbf{h}_k$ avec `register_forward_hook` et celle de $\mathbf{b}_k$ à l'aide d'un crochet avant placé sur son sous-module `body`. Les écarts-types du tableau de la :numref:`subsec_activation_stats` croissent parce que chaque bloc ajoute la sortie de son corps au flux principal. Mesurez avec quelle précision la relation

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   est vérifiée pour chaque bloc, et nommez le terme que cette équation omet.

<!--en:25edcc03-->
2. [code] **Graines et chargement de données.** ● Étendez `train_once` afin qu'elle charge ses données via le `DataLoader` de Gluon avec `shuffle=True` et `num_workers=4`, en conservant l'unique appel `mnp.random.seed(seed)` au début. Comme MXNet ne dispose pas d'objets générateurs, le jeu de données utilise NumPy : il ajoute du bruit à chaque exemple dans `__getitem__`, tiré d'un objet `np.random.default_rng()` créé dans le constructeur du jeu de données.
    1. Prédisez si deux exécutions partageant la même graine s'accordent sur l'ordre de brassage et sur le bruit, et si les quatre ouvriers tirent le même bruit. Justifiez chaque prédiction d'après la source d'où est tiré cet aléa, puis vérifiez ces trois points.
    1. Initialisez la graine du bruit à partir de l'indice de l'exemple comme dans cette section, figez l'ordre de brassage et vérifiez que deux exécutions concordent désormais. Un même exemple reçoit alors le même bruit à chaque époque, ce qui va à l'encontre de l'objectif d'augmentation. Modifiez l'initialisation afin que le bruit varie d'une époque à l'autre tout en restant reproductible d'une exécution à l'autre.

<!--en:e3708223-->
3. [code] **Moniteur de divergence.** ● Transformez le contrôle de finitude de la :numref:`subsec_nan_finder` en un moniteur d'entraînement pas à pas. Reconstruisez `net` et entraînez-le par SGD au taux d'apprentissage 1 sur l'erreur quadratique moyenne entre sa sortie et des cibles suivant la loi normale centrée réduite, à l'aide d'un lot fixe de 256 entrées issues de la loi normale centrée réduite. Indiquez le premier pas auquel la sortie d'une couche devient non finie, ainsi que la première couche concernée selon la profondeur. Surveillez également la perte à chaque pas et précisez si elle devient non finie avant la moindre sortie de couche.

<!--en:c6c3cc80-->
4. [code] **Normes des gradients.** ● Reconstruisez `net`, multipliez par 3 les poids de chaque couche `Dense` située dans ses blocs résiduels, et prenez pour perte la moyenne des carrés de la sortie sur un lot fixe.
    1. Calculez la norme du gradient de sortie de chaque bloc comme dans cette section, ainsi que la norme du gradient des paramètres de chaque bloc à partir de `net.collect_params()`. Tracez ces deux familles de normes en fonction de la profondeur.
    1. Exprimez le gradient des poids d'une couche linéaire en fonction de l'entrée de la couche et de son gradient de sortie. Servez-vous de cette expression pour expliquer pourquoi les deux profils selon la profondeur diffèrent, et indiquez quelle famille surveiller pour détecter l'explosion du signal rétropropagé.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:495717cf-->
1. [code] **Bilan de variance résiduelle.** Notons $\mathbf{x}_k$, $\mathbf{b}_k$ et $\mathbf{h}_k$ l'entrée, la sortie du corps et la sortie du bloc $k$, chaque variance étant prise sur l'ensemble des coefficients. Sur un lot, relevez pour chaque `ResidualBlock` la variance de $\mathbf{x}_k$ avec `register_forward_pre_hook` (le pré-crochet reçoit le n-uplet d'arguments, pensez donc à le dépaqueter), celle de $\mathbf{h}_k$ avec un crochet avant sur le bloc, et celle de $\mathbf{b}_k$ avec un crochet avant sur son sous-module `body`. Les écarts-types du tableau de la :numref:`subsec_activation_stats` croissent parce que chaque bloc ajoute la sortie de son corps au flux principal. Mesurez avec quelle précision la relation

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   est vérifiée pour chaque bloc, et nommez le terme que cette équation omet.

<!--en:3bf3b774-->
2. [code] **Graines et chargement de données.** ● Étendez `train_once` afin qu'elle charge ses données via un `DataLoader` avec `shuffle=True` et `num_workers=4`, en conservant l'unique appel `torch.manual_seed(seed)` au début. Le jeu de données ajoute du bruit à chaque exemple dans `__getitem__`, tiré d'un objet `np.random.default_rng()` créé dans le constructeur du jeu de données. Exécutez le code sous forme de script autonome, car des processus ouvriers lancés avec `spawn` (le mode par défaut sous macOS et Windows) ne peuvent pas importer une classe de jeu de données définie dans un notebook.
    1. Prédisez si deux exécutions partageant la même graine s'accordent sur l'ordre de brassage et sur le bruit, et si les quatre ouvriers tirent le même bruit. Justifiez chaque prédiction d'après la source d'où est tiré cet aléa, puis vérifiez ces trois points.
    1. Ajoutez la fonction `seed_worker` de cette section ainsi qu'un `generator` initialisé par graine au chargeur, et vérifiez que deux exécutions concordent désormais et que les ouvriers tirent un bruit différent. Un même exemple reçoit-il le même bruit à la deuxième époque qu'à la première ? Expliquez votre réponse d'après le moment où le chargeur tire sa graine de base et appelle la fonction d'initialisation.

    *Adapté de la documentation PyTorch
    [Multi-process data loading](https://docs.pytorch.org/docs/stable/data.html#randomness-in-multi-process-data-loading).*

<!--en:e3708223-2-->
3. [code] **Moniteur de divergence.** ● Transformez le contrôle de finitude de la :numref:`subsec_nan_finder` en un moniteur d'entraînement pas à pas. Reconstruisez `net` et entraînez-le par SGD au taux d'apprentissage 1 sur l'erreur quadratique moyenne entre sa sortie et des cibles suivant la loi normale centrée réduite, à l'aide d'un lot fixe de 256 entrées issues de la loi normale centrée réduite. Indiquez le premier pas auquel la sortie d'une couche devient non finie, ainsi que la première couche concernée selon la profondeur. Surveillez également la perte à chaque pas et précisez si elle devient non finie avant la moindre sortie de couche.

<!--en:3edb5371-->
4. [code] **Normes des gradients.** ● Reconstruisez `net`, multipliez par 3 les poids de chaque couche linéaire située dans ses blocs résiduels, et prenez pour perte la moyenne des carrés de la sortie sur un lot fixe.
    1. Relevez la norme du gradient de sortie de chaque bloc comme dans cette section. Après la passe arrière, calculez la norme du gradient des paramètres de chaque bloc, et tracez ces deux familles en fonction de la profondeur.
    1. Exprimez le gradient des poids d'une couche linéaire en fonction de l'entrée de la couche et de son gradient de sortie. Servez-vous de cette expression pour expliquer pourquoi les deux profils selon la profondeur diffèrent, et indiquez quelle famille surveiller pour détecter l'explosion du signal rétropropagé.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:1ef20436-->
1. [code] **Bilan de variance résiduelle.** Redéfinissez `call` dans `ResidualBlock` afin qu'elle mémorise la variance de son entrée, de la sortie de son corps et de sa propre sortie, puis exécutez un modèle `Checked` fraîchement construit sur un lot. Notons $\mathbf{x}_k$, $\mathbf{b}_k$ et $\mathbf{h}_k$ ces trois tenseurs pour le bloc $k$, chaque variance étant prise sur l'ensemble des coefficients. Les écarts-types du tableau de la :numref:`subsec_activation_stats` croissent parce que chaque bloc ajoute la sortie de son corps au flux principal. Mesurez avec quelle précision la relation

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   est vérifiée pour chaque bloc, et nommez le terme que cette équation omet.

<!--en:46d521a5-->
2. [code] **Graines et chargement de données.** ● Travaillez dans un processus neuf, car cette section a déjà appelé `enable_op_determinism`, opération irréversible. Construisez un pipeline `tf.data` sur `Dataset.range(64)` qui brasse les éléments avec `shuffle(64, seed=0)` et ajoute du bruit à chaque élément dans un `map` avec `num_parallel_calls=4`, en commençant chaque exécution par `tf.keras.utils.set_random_seed(0)`.
    1. Tirez le bruit depuis le générateur global de NumPy via `tf.numpy_function`. Prédisez si deux exécutions associent le même bruit au même élément sous le réglage par défaut `deterministic=True`, et justifiez votre prédiction d'après la source de cet aléa. Vérifiez-le sur cinq exécutions.
    1. Répétez ces cinq exécutions à deux reprises : une fois en appelant `tf.config.experimental.enable_op_determinism()` dès le démarrage du programme, et une fois sans cet appel mais en tirant le bruit par `tf.random.stateless_normal`, initialisé à partir de la valeur de l'élément. Expliquez chacun des deux résultats.

<!--en:8f0cfda3-->
3. [code] **Moniteur de divergence.** ● Transformez le contrôle de finitude de la :numref:`subsec_nan_finder` en un moniteur d'entraînement pas à pas. Reconstruisez le modèle `Checked` et entraînez-le par SGD au taux d'apprentissage 1 sur l'erreur quadratique moyenne entre sa sortie et des cibles suivant la loi normale centrée réduite, à l'aide d'un lot fixe de 256 entrées issues de la loi normale centrée réduite. Indiquez le premier pas auquel la sortie d'une couche devient non finie, ainsi que la première couche concernée selon la profondeur. Surveillez également la perte à chaque pas et précisez si elle devient non finie avant la moindre sortie de couche.

<!--en:8dcf6dd6-->
4. [code] **Normes des gradients.** ● Reconstruisez `net`, multipliez par 3 le noyau de chaque couche `Dense` située dans ses blocs résiduels, et prenez pour perte la moyenne des carrés de la sortie sur un lot fixe.
    1. Calculez la norme du gradient de sortie de chaque bloc comme dans cette section, ainsi que la norme du gradient des paramètres de chaque bloc à partir des gradients des variables entraînables. Tracez ces deux familles de normes en fonction de la profondeur.
    1. Exprimez le gradient du noyau d'une couche linéaire en fonction de l'entrée de la couche et de son gradient de sortie. Servez-vous de cette expression pour expliquer pourquoi les deux profils selon la profondeur diffèrent, et indiquez quelle famille surveiller pour détecter l'explosion du signal rétropropagé.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:5da3ef2e-->
1. [code] **Bilan de variance résiduelle.** Notons $\mathbf{x}_k$, $\mathbf{b}_k$ et $\mathbf{h}_k$ l'entrée, la sortie de le corps et la sortie du bloc $k$, chaque variance étant prise sur l'ensemble des coefficients. Recueillez la sortie de chaque couche et celle de chaque corps en un seul appel à `nnx.capture` avec `method_outputs=nnx.Intermediate`. L'entrée du bloc $k$ est la sortie de la couche qui le précède. Les écarts-types du tableau de la :numref:`subsec_activation_stats` croissent parce que chaque bloc ajoute la sortie de son corps au flux principal. Mesurez avec quelle précision la relation

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   est vérifiée pour chaque bloc, et nommez le terme que cette équation omet.

<!--en:58d803dc-->
2. [code] **Graines et chargement de données.** ● Simulez un pipeline d'entrée à quatre ouvriers en Python pur : découpez un jeu de données de 64 exemples à 20 caractéristiques en quatre tranches, une par ouvrier, et faites ajouter par chaque ouvrier un bruit gaussien à ses exemples à l'aide de `jax.random.normal`.
    1. Construisez les clés de bruit en scindant une clé de base en clés par ouvrier avec `jax.random.split(key, 4)`, puis en incorporant le numéro d'époque dans chacune avec `jax.random.fold_in`. Vérifiez que deux exécutions issues de la même clé de base produisent un bruit identique. Réduisez ensuite le nombre d'ouvriers à deux et vérifiez si chaque exemple reçoit toujours le même bruit.
    1. Construisez au contraire la clé de chaque exemple en incorporant d'abord le numéro d'époque dans la clé de base, puis l'indice de l'exemple. Répétez les deux vérifications et expliquez quelle construction rend le bruit d'un exemple indépendant de la répartition des exemples entre les ouvriers.

<!--en:e3708223-3-->
3. [code] **Moniteur de divergence.** ● Transformez le contrôle de finitude de la :numref:`subsec_nan_finder` en un moniteur d'entraînement pas à pas. Reconstruisez `net` et entraînez-le par SGD au taux d'apprentissage 1 sur l'erreur quadratique moyenne entre sa sortie et des cibles suivant la loi normale centrée réduite, à l'aide d'un lot fixe de 256 entrées issues de la loi normale centrée réduite. Indiquez le premier pas auquel la sortie d'une couche devient non finie, ainsi que la première couche concernée selon la profondeur. Surveillez également la perte à chaque pas et précisez si elle devient non finie avant la moindre sortie de couche.

<!--en:3864c825-->
4. [code] **Normes des gradients.** ● Reconstruisez `net`, multipliez par 3 le noyau de chaque couche linéaire située dans ses blocs résiduels, et prenez pour perte la moyenne des carrés de la sortie sur un lot fixe.
    1. Calculez la norme du gradient de sortie de chaque bloc comme dans cette section, ainsi que la norme du gradient des paramètres de chaque bloc à partir de l'arbre renvoyé par `nnx.grad`. Tracez ces deux familles de normes en fonction de la profondeur.
    1. Exprimez le gradient du noyau d'une couche linéaire en fonction de l'entrée de la couche et de son gradient de sortie. Servez-vous de cette expression pour expliquer pourquoi les deux profils selon la profondeur diffèrent, et indiquez quelle famille surveiller pour détecter l'explosion du signal rétropropagé.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:62210101-->
[Discussions](https://d2l.discourse.group/t/36759)

<!--en:85e9f461-->
Reproductibilité, débogage et inspection des modèles<br>**graines et clés PRNG · ouvriers de chargement · opérations atomiques GPU non associatives · crochets avant et arrière**

<!--en:8be70322-->
::: {.slide title="Pourquoi reproductibilité et inspection des modèles vont de pair"}

<!--en:bd549f17-->
[Validité scientifique et chasse aux bogues]{.kicker}

<!--en:4f5024a3-->
- **Un gain d'exactitude de 0,3 point est-il réel ou dû au bruit aléatoire ?** Cinq exécutions du *même* script d'entraînement Fashion-MNIST ne différant que par la graine aléatoire s'étalent sur $1\text{--}4$ points de pourcentage.

<!--en:fdc66a5a-->
- **Pourquoi la perte est-elle devenue `NaN` au pas 40 000 ?** Déboguer des plantages tardifs exige de reproduire la trajectoire exacte et d'inspecter les activations et gradients des couches via des crochets non intrusifs.

<!--en:004f2dfe-->
::: {.slide title="Où l'aléatoire s'introduit dans un pipeline d'apprentissage profond"}

<!--en:26be0852-->
[Cinq points d'entrée stochastiques]{.kicker}

<!--en:0f1d1f3b-->
- **Aléatoire du modèle et des couches :** initialisation des poids ($\mathbf{W}_0$) et masques stochastiques de passe avant (dropout $\boldsymbol{\xi}_j$).

<!--en:cd7f5dd4-->
- **Aléatoire des données et des ouvriers :** brassage des mini-lots par époque, augmentations aléatoires des données et processus ouvriers clonés par *fork* (qui dupliquent le même état NumPy s'ils ne sont pas réinitialisés par ouvrier).

<!--en:84402ff4-->
::: {.slide title="Fixer les graines reproduit une trajectoire d'entraînement bit à bit" except="tensorflow"}

<!--en:82b483f9-->
[Graines globales et clés explicites]{.kicker}

<!--en:3fce1fb4-->
Lorsque chaque PRNG sollicité par la boucle reçoit une graine, deux exécutions avec `seed=0` produisent des pertes et des poids identiques jusqu'au dernier bit :

<!--en:466a80ed-->
- **Limite de couverture :** une graine de framework n'initialise **pas** le module `random` de Python ni `np.random` de NumPy ; si le jeu de données utilise NumPy, lui attribuer aussi une graine explicite.

<!--en:18e48e18-->
::: {.slide title="Fixer les graines reproduit une trajectoire d'entraînement bit à bit" only="tensorflow"}

<!--en:82b483f9-2-->
[Graines globales et clés explicites]{.kicker}

<!--en:3fce1fb4-2-->
Lorsque chaque PRNG sollicité par la boucle reçoit une graine, deux exécutions avec `seed=0` produisent des pertes et des poids identiques jusqu'au dernier bit :

<!--en:e7c619d6-->
- **Limite de couverture :** `tf.keras.utils.set_random_seed` initialise simultanément `random` de Python, `np.random` de NumPy et TensorFlow ; un simple appel à `tf.random.set_seed` ne couvre que TensorFlow.

<!--en:b5aa835d-->
::: {.slide title="Les objets générateurs privés évitent le couplage des flux"}

<!--en:f364e56d-->
[Isoler les flux stochastiques]{.kicker}

<!--en:6f3d7085-->
- Un **objet générateur** privé (ou une clé scindée) isole un flux aléatoire de sorte que l'ajout d'un appel de débogage ne décale jamais les poids ni les lots en aval :

<!--en:58685406-->
::: {.slide title="Le bogue de duplication par fork des ouvriers DataLoader" only="pytorch,mxnet"}

<!--en:b4aa8ff4-->
[Pourquoi les ouvriers clonés dupliquent les tirages aléatoires]{.kicker}

<!--en:7301e811-->
Lorsqu'un `DataLoader` lance `num_workers=2` processus via `fork`, chaque ouvrier hérite d'un clone identique de tout attribut `np.random.default_rng()` présent sur le jeu de données :

<!--en:afbee469-->
- **Lots identiques entre ouvriers (ligne 1) :** sans réinitialisation par ouvrier, l'ouvrier 0 et l'ouvrier 1 engendrent exactement les mêmes nombres « aléatoires », rendant identiques les deux lots de la première ligne.

<!--en:6c6a6905-->
- **Le correctif (ligne 2) :** réinitialiser le générateur de chaque ouvrier dans `worker_init_fn` avec `get_worker_info().seed` (ou indexer la graine par exemple `[base_seed, i]`).

<!--en:28be3484-->
::: {.slide title="Brassage déterministe dans les pipelines de données multifils" only="tensorflow"}

<!--en:09dc5457-->
[Initialiser les pipelines tf.data]{.kicker}

<!--en:a3ebe9f9-->
- Dans TensorFlow, `tf.data` exécute des fils ouvriers parallèles au sein d'un seul processus et reçoit un argument `seed=` explicite dans `.shuffle(buffer_size, seed=0)` :

<!--en:d5aafd68-->
::: {.slide title="Les clés PRNG explicites éliminent l'état caché des ouvriers" only="jax"}

<!--en:a41ade9b-->
[L'aléatoire comme valeur pure]{.kicker}

<!--en:16ad29af-->
- **Clés fonctionnelles sans état :** dans JAX, `jax.random.normal(key, shape)` est une fonction pure et déterministe de `key`.

<!--en:e9d84f5c-->
- **Flux indépendants par ouvrier :** scinder une clé de base via `jax.random.split(base_key, num_workers)` ou `jax.random.fold_in(base_key, idx)` rend toute duplication accidentelle de flux impossible.

<!--en:a26ddd2f-->
::: {.slide title="Mesurer la variance entre graines sur cinq exécutions"}

<!--en:866c5107-->
[Reproductibilité statistique]{.kicker}

<!--en:fa09763d-->
Entraîner une régression softmax sur Fashion-MNIST durant 3 époques selon cinq graines (`0..4`) avec un code et des hyperparamètres identiques met en évidence la variance naturelle de l'optimisation stochastique :

<!--en:ace2554f-->
- **Ne jamais se fier à un écart sur une seule graine :** les exactitudes finales en validation s'étalent sur $1\text{--}4$ points de pourcentage selon la graine ; toujours rapporter **moyenne $\pm$ écart-type** sur plusieurs graines.

<!--en:f97b51cf-->
::: {.slide title="Pourquoi l'addition à virgule flottante n'est pas associative"}

<!--en:227aefdc-->
[La subtilité arithmétique]{.kicker}

<!--en:41b09298-->
- Comme chaque addition flottante arrondit le résultat à la valeur représentable la plus proche, $(a + b) + c \neq a + (b + c)$ :

<!--en:195b0ccd-->
- **Absorption vers $10^8$ :** au voisinage de $10^8$, deux nombres `float32` adjacents sont distants de $8.0$, de sorte que $10^8 + (-10^8 + 1.0) = 0.0$ tandis que $(10^8 - 10^8) + 1.0 = 1.0$.

<!--en:e40de096-->
::: {.slide title="Réductions atomiques sur GPU et options de noyaux déterministes"}

<!--en:7bf655ce-->
[Pourquoi deux exécutions GPU de même graine divergent]{.kicker}

<!--en:81fab9ba-->
Sur un GPU, des milliers de fils accumulent des sommes partielles dans des compartiments partagés (lors de `scatter_add`, `index_add_`, des passes arrière de plongement et des convolutions) via des **additions atomiques** appliquées selon l'ordre de fin des fils :

<!--en:e52aa650-->
- **Activer le déterminisme GPU bit à bit :** activer les noyaux déterministes impose un arbre de réduction fixe afin que des exécutions GPU consécutives coïncident bit à bit.

<!--en:8664cc57-->
::: {.slide title="Déterminisme bit à bit et reproductibilité scientifique"}

<!--en:ce624784-->
[Portée de la répétabilité bit à bit]{.kicker}

<!--en:51ff27ba-->
- **Le déterminisme bit à bit est un outil de débogage local :** garantit des bits identiques sur **une machine, une architecture GPU et une version logicielle données** afin d'isoler le pas exact où surgit un bogue ou un `NaN`.

<!--en:9e71e198-->
- **La reproductibilité scientifique est statistique :** toute amélioration réelle d'un modèle doit tenir sur plusieurs graines aléatoires ($N \ge 5$) et résister à de légères réassociations flottantes d'un matériel à l'autre.

<!--en:c48b7b58-->
::: {.slide title="Inspection non intrusive des modèles par crochets d'exécution"}

<!--en:e00a8fa3-->
[Observer les couches depuis l'extérieur]{.kicker}

<!--en:45516778-->
Pour déboguer un réseau profond ou un modèle issu d'une bibliothèque tierce verrouillée, éditer la méthode `forward` de chaque couche pour y insérer des `print` est maladroit. Les **crochets** enveloppent `__call__` autour de l'exécution de chaque sous-module depuis l'extérieur :

<!--en:471c5590-->
- **Pipeline autour de `forward` :** appeler `net(X)` exécute les pré-crochets enregistrés, lance `forward(X)`, puis transmet `(module, inputs, output)` aux crochets avant enregistrés.

<!--en:a372e4ec-->
::: {.slide title="Construire un empilement résiduel à 8 blocs pour l'inspection"}

<!--en:e829c7c5-->
[Empilement résiduel Xavier sans mise à l'échelle]{.kicker}

<!--en:eb11f34b-->
- Construction d'un MLP résiduel à 8 blocs ($20 \to 64 \to 8\text{ blocks of width } 64 \to 10$) initialisé selon la loi uniforme de Xavier avec biais nuls.

<!--en:5fa35b14-->
::: {.slide title="L'empilement résiduel à 8 blocs en code"}

<!--en:e829c7c5-2-->
[Empilement résiduel Xavier sans mise à l'échelle]{.kicker}

<!--en:3a3c44c9-->
::: {.slide title="Profiler l'écart-type des activations selon la profondeur"}

<!--en:c53f9012-->
[Diagnostic par crochets avant]{.kicker}

<!--en:2bbaf4b9-->
Attacher un crochet avant à chaque module de premier niveau capture le profil de croissance des activations sur les 10 couches en une seule passe avant sur 256 entrées issues de la loi normale centrée réduite :

<!--en:db1b7ed0-->
- **Croissance régulière de bloc en bloc :** l'écart-type de sortie démarre à $\approx 0.7$ après la couche d'entrée $20 \to 64$ et grimpe régulièrement jusqu'à $\approx 3.2\text{--}4.5$ après le huitième bloc résiduel.

<!--en:02967725-->
- **Aucune modification du modèle :** capturer les sorties intermédiaires depuis l'extérieur relève proprement l'échelle de chaque bloc sans toucher aux définitions de couches.

<!--en:6f6cf73d-->
::: {.slide title="Pourquoi les blocs résiduels Xavier croissent de √1,5 ≈ 1,22 par bloc"}

<!--en:3d6d2933-->
[Vérification analytique des mesures par crochets]{.kicker}

<!--en:cdfc798c-->
- **Pourquoi la branche apporte $\frac{1}{2}\text{Var}[\mathbf{x}_k]$ :** la première couche Xavier $64 \to 64$ préserve la variance ($1\times$), ReLU divise par deux le carré moyen ($\frac{1}{2}\times$) et la seconde couche Xavier préserve cette moitié ($\frac{1}{2}\times$).

<!--en:8f638193-->
- **Accord exact avec les crochets :** en partant de $\approx 0.69$, multiplier par $\sqrt{1.5} \approx 1.225$ sur 8 blocs prédit $0.69 \times 1.5^4 \approx 3.5$.

<!--en:37f9a4f5-->
::: {.slide title="Deux règles d'or pour des crochets sans fuite mémoire" only="pytorch,mxnet"}

<!--en:895e3c36-->
[Prévenir les fuites mémoire du graphe autograd]{.kicker}

<!--en:7b218dd3-->
1. **Toujours appeler `.detach()` sur les tenseurs stockés (ou extraire des scalaires via `.item()`) :** ajouter directement un tenseur d'activation actif `output` à une liste Python retient tout le graphe de calcul arrière en mémoire GPU d'un pas à l'autre.

<!--en:1bc33552-->
2. **Toujours retirer les descripteurs de crochets en fin d'usage (`h.remove()` / `h.detach()`) :** désenregistrer les rappels dans un bloc `finally` afin qu'ils ne persistent pas lors des passes avant suivantes.

<!--en:050aae61-->
::: {.slide title="Localiser la première couche NaN en une seule passe avant"}

<!--en:fc2b1478-->
[Pièges automatisés à NaN]{.kicker}

<!--en:79a88a35-->
Comme les crochets avant se déclenchent selon l'ordre exact d'exécution, attacher un test de finitude (`isfinite(output).all()`) à chaque couche feuille arrête immédiatement le calcul et nomme la première couche qui émet `inf` ou `NaN` :

<!--en:b284d278-->
::: {.slide title="Surveiller les normes des gradients arrière selon la profondeur"}

<!--en:a287f550-->
[Crochets arrière et flux de gradient]{.kicker}

<!--en:1cf206ab-->
Inspecter les normes des gradients à la sortie de chaque bloc résiduel pendant la rétropropagation révèle le symétrique exact de la croissance avant des activations :

<!--en:5e0d0375-->
- **Amplification arrière ($\times 1.2\text{--}1.4$ par bloc) :** comme la passe arrière de chaque bloc résiduel additionne la jacobienne de la branche à la connexion directe, la norme du gradient de sortie croît d'un facteur $5\text{--}6\times$ en remontant du bloc 8 au bloc 1.

<!--en:0ee8c46f-->
::: {.slide title="Vérification des acquis : déterminisme, croissance de variance et crochets"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:50a73e0a-->
Mettre à l'épreuve le diagnostic sur ces trois questions :

<!--en:1daec1f8-->
1. Un script d'entraînement initialise le PRNG du framework avec `0` au départ. Dans `__getitem__` du jeu de données, il ajoute un bruit gaussien via `self.rng = np.random.default_rng()` créé dans `__init__`. Deux exécutions monoprocessus coïncideront-elles ? Que se passe-t-il avec 4 ouvriers de chargement créés par `fork` ?

<!--en:bcceb214-->
2. Dans l'empilement résiduel initialisé selon Xavier, l'écart-type des activations croît de $\sqrt{1.5} \approx 1.225$ par bloc. Après combien de blocs $k$ l'écart-type des activations dépasse-t-il $100\times$ sa valeur après la couche d'entrée ?

<!--en:86d9f588-->
3. Qu'advient-il de la mémoire GPU pendant l'entraînement si un crochet avant exécute `history.append(output)` à chaque pas sans appeler `.detach()` ?

<!--en:557b98b6-->
**Réponses :**

<!--en:9de27530-->
1. **Les exécutions monoprocessus diffèrent** car `np.random.default_rng()` puise une entropie système neuve sans tenir compte de la graine du framework. **Avec 4 ouvriers issus d'un fork, tous les 4 héritent de clones identiques** de `self.rng` et appliquent le même bruit.

<!--en:b49f938b-->
2. **$1.5^{k/2} \ge 100 \implies k \ge \frac{2 \ln 100}{\ln 1.5} \approx 22.7$ (23 blocs).**

<!--en:ac6ecb24-->
3. **Plantage par dépassement mémoire (OOM) :** chaque `output` maintient indéfiniment en vie dans `history` tout son graphe autograd et ses activations intermédiaires.

<!--en:777330a2-->
::: {.slide title="Résumé : reproductibilité, débogage et inspection"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:27af68a7-->
- **Graines PRNG et statistiques :** initialiser le framework, NumPy, `random` de Python et les ouvriers de chargement ; rapporter moyenne $\pm$ écart-type sur $N \ge 5$ graines.

<!--en:84835d37-->
- **Déterminisme bit à bit :** activer les noyaux GPU déterministes pour remplacer les additions atomiques parallèles non associatives par des réductions à ordre fixe lors de la recherche d'un bogue.

<!--en:3ea0da55-->
- **Crochets d'exécution :** capturer activations avant et gradients arrière depuis l'extérieur (en détachant les tenseurs conservés et en retirant les descripteurs en fin d'usage) pour profiler les échelles et intercepter la première couche `NaN`.
