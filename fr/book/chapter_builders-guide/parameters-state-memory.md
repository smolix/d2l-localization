<!--en:24d92728-->
# Paramètres, état et mémoire

<!--en:7cb5c687-->
Dans la section précédente, nous avons organisé les modèles sous forme d'arbres de modules afin que les frameworks retrouvent automatiquement chaque paramètre. Jusqu'ici, nous pouvions laisser le framework gérer ces tenseurs en coulisses sans nous demander ce qu'un modèle contient d'autre ni quelle quantité de mémoire exige l'entraînement. À petite échelle, ces détails posent rarement problème. À grande échelle, ils gouvernent chaque décision d'ingénierie. Considérons un modèle à 8 milliards de paramètres tel que le modèle Llama 3 de la :numref:`sec_model_construction`. Stocker ses poids en virgule flottante sur 32 bits occupe 32 GB, mais l'*entraîner* en exige quatre fois plus (128 GB) avant même de traiter le moindre exemple : chaque paramètre a besoin d'un gradient de même taille, et l'optimiseur Adam (:numref:`sec_adam`) maintient deux tenseurs supplémentaires de taille identique pour les moyennes mobiles des gradients et de leurs carrés. Cela dépasse déjà la mémoire d'un GPU de 80 GB.

<!--en:dbc26eb2-->
Calculer avec exactitude de tels budgets suppose de connaître chaque tenseur détenu par un modèle ainsi que le rôle qu'il joue. Les opérations courantes reposent exactement sur ce même inventaire : les points de contrôle doivent capturer tous les tenseurs persistants dont dépend la passe avant, les transferts vers GPU doivent les déplacer ensemble, et le réglage fin doit spécifier proprement quels tenseurs l'optimiseur est autorisé à mettre à jour.

<!--en:34b9b7d8-->
Les frameworks unifient toutes ces opérations grâce à l'*enregistrement* (:numref:`sec_model_construction`) : chaque couche enregistre ses tenseurs dans l'arbre de modules sous des noms structurés, ce qui permet aux optimiseurs, aux gestionnaires de points de contrôle et aux routines de transfert vers périphérique de parcourir cet arbre unique. Cette section explore cet arbre d'état en trois volets. Premièrement, nous distinguons les *paramètres* entraînables des *tampons* (buffers) non entraînables. Deuxièmement, nous comptabilisons la mémoire d'entraînement en octets par paramètre et montrons comment dénombrer les paramètres sans allouer leur stockage. Troisièmement, nous étudions deux schémas récurrents, la liaison des poids et le gel de paramètres, omniprésents en modélisation du langage et en apprentissage par transfert.

<!--en:330a3214-->
## L'arbre d'état

<!--en:311b5f0f-->
### Accès par chemin

<!--en:02979e9b-->
Notre fil conducteur est un MLP résiduel compact : une couche d'entrée projetant 20 caractéristiques vers 64 unités cachées, deux blocs résiduels de largeur 64 et une couche de sortie à 10 unités. Nous redéfinissons ici `ResidualBlock` issu de la :numref:`sec_model_construction` afin que le notebook soit autonome : chaque bloc ajoute directement la sortie d'un *corps* à deux couches à son entrée.

<!--en:3564ac78-->
Les paramètres résident aux feuilles de l'arbre de modules. Le chemin séparé par des points menant à une feuille (:numref:`fig_blocks`) reflète la manière dont nous l'indexons en Python, ce qui s'avère commode pour inspecter une couche isolée lors du débogage. Les optimiseurs et les outils d'écriture de points de contrôle ont toutefois besoin de *toutes* les feuilles à la fois ; chaque framework propose donc un parcours complet de l'arbre fournissant l'ensemble des paramètres accompagnés de leur chemin.

<!--en:bf2c2cc9-->
Dans Gluon, il s'agit de `collect_params()`, un dictionnaire indexé par chemin. Chaque valeur est un objet `Parameter` qui regroupe le tableau de valeurs, `.data()`, et son gradient, `.grad()`, rempli de zéros jusqu'à ce que la rétropropagation y écrive.

<!--en:97108842-->
Dans PyTorch, il s'agit de `named_parameters()`. Chaque paramètre est un `nn.Parameter`, un tenseur qui s'enregistre automatiquement auprès du système de modules comme entraînable, et dont le gradient `.grad` demeure à `None` tant que la rétropropagation ne l'a pas renseigné.

<!--en:e34e1123-->
Dans Keras, il s'agit de `net.weights`, une liste de variables portant chacune leur chemin. Les variables ne stockent pas leurs gradients : un `tf.GradientTape` les renvoie sous la forme d'une seconde liste parallèle aux variables.

<!--en:9bc10387-->
Dans NNX, il s'agit de `nnx.state(net, nnx.Param)`, dont la vue aplatie livre chaque tableau muni de son chemin. Les paramètres ne stockent pas leurs gradients : `nnx.grad` les renvoie sous la forme d'un second arbre d'état partageant les mêmes chemins.

<!--en:86982b1a-->
Ce MLP résiduel contient 12 tenseurs de paramètres au total. Ci-dessous, nous inspectons ce décompte total ainsi que les quatre tenseurs appartenant au premier bloc résiduel :

<!--en:43c38c68-->
Un nom tel que `1.body.0.weight` retrace le chemin allant de l'enfant `1` de `net` (le premier bloc résiduel) jusqu'à `weight` en passant par `body` et sa première couche `0` (`net[1].body[0].weight`). Dans Gluon, `grad_req == 'write'` signale les paramètres entraînables ; dans PyTorch, les clés de `state_dict()` coïncident avec celles de `named_parameters()` dès lors que le modèle ne possède aucun tampon :

<!--en:cfd24575-->
Un chemin tel que `sequential_2/residual_block/sequential/dense_1/kernel` suit les noms de couches jusqu'à `kernel` (`net.layers[1].body.layers[0].kernel`). Comme les noms de couches par défaut incluent un compteur de création, passez des arguments `name=` explicites lorsque les chemins doivent concorder d'un script à l'autre. En l'absence de tampons, `net.weights` coïncide avec `net.trainable_weights` :

<!--en:5b687299-->
Un n-uplet de chemin tel que `('layers', 1, 'body', 'layers', 0, 'kernel')` reflète `net.layers[1].body.layers[0].kernel`. En présence des seuls paramètres entraînables, `nnx.state(net)` coïncide avec `nnx.state(net, nnx.Param)` :

<!--en:1e3501e8-->
Tous les utilitaires du framework parcourent ce même arbre d'état selon ces chemins. L'égalité ci-dessus ne vaut que parce que chaque tenseur de notre MLP résiduel se trouve être entraînable, ce qui n'est pas le cas de toutes les couches.

<!--en:3cef9221-->
### Paramètres et tampons

<!--en:d6a5287e-->
Supposons qu'un modèle standardise ses entrées à l'aide d'une moyenne et d'un écart-type par caractéristique calculés une fois pour toutes sur le jeu d'entraînement. Ces statistiques doivent être enregistrées dans les points de contrôle (sans elles, les prédictions au moment de l'inférence seraient fausses) et transférées sur le GPU aux côtés des poids, mais l'optimiseur ne doit *jamais* les mettre à jour par descente de gradient, car il s'agit de statistiques sur les données et non de poids appris. Les stocker comme de simples attributs Python échoue, puisque les parcours de modules ignorent les attributs ordinaires (:numref:`sec_model_construction`). La normalisation par lots (:numref:`sec_batch_norm`, :cite:`Ioffe.Szegedy.2015`) repose exactement sur cette même catégorie d'état : des moyennes et variances mobiles mises à jour durant les passes avant d'entraînement et réutilisées lors de l'inférence.

<!--en:506c29b7-->
Ces tenseurs persistants non entraînables sont communément appelés *tampons*, et chaque framework permet de les enregistrer afin que les points de contrôle et les transferts de périphérique les incluent tandis que les optimiseurs les ignorent. On en tire une règle tripartite simple pour tout tenseur au sein d'une couche : enregistrez-le comme *paramètre* si l'optimiseur doit le mettre à jour, enregistrez-le comme *tampon* si les points de contrôle et les transferts de périphérique en ont besoin sans gradient, et laissez-le sous forme de simple variable locale s'il ne vit que le temps d'une passe avant et d'une passe arrière (comme les activations intermédiaires mises en cache par la rétropropagation à la :numref:`sec_backprop`). Les constantes architecturales telles que la largeur des couches demeurent de simples attributs Python. Le :numref:`tab_bg_tensor_kinds` récapitule ces règles à titre de référence.

<!--en:b2e86ac2-->
:Les quatre catégories de valeurs dans une couche, et le traitement que leur réservent l'optimiseur, un point de contrôle et un transfert vers un périphérique.

<!--en:60ea31b7-->
| Catégorie | Exemple | Mis à jour par l'optimiseur | Sauvegardé dans les points de contrôle | Déplacé avec le modèle |

<!--en:4fbfdd09-->
| paramètre | poids, biais | oui | oui | oui |

<!--en:0459e847-->
| tampon | statistiques d'entrée, moyennes mobiles BatchNorm | non | oui | oui |

<!--en:47a5e7b8-->
| attribut ordinaire | largeurs de couches | non | non | non |

<!--en:cc581807-->
| variable locale | activations intermédiaires | non | non | non |

<!--en:c8a72812-->
Pour illustrer ce principe, nous construisons un module `Standardizer` qui normalise ses entrées à l'aide d'une moyenne et d'un écart-type précalculés par caractéristique avant d'appliquer une couche linéaire.

<!--en:406e90ea-->
`gluon.Constant` enregistre un `Parameter` avec `grad_req='null'`.

<!--en:e22e9762-->
`self.register_buffer(name, tensor)` enregistre un tampon non entraînable.

<!--en:0341451a-->
`self.add_weight(..., trainable=False)` enregistre une variable non entraînable.

<!--en:e716533b-->
Sous-classer `nnx.Variable` (ici `class Buffer(nnx.Variable)`) distingue les tampons de `nnx.Param`.

<!--en:a1f62349-->
L'inspection de l'état entraînable par rapport à l'état non entraînable confirme que les points de contrôle voient bien les quatre tenseurs, tandis que les optimiseurs ne voient que les poids et le biais de la couche linéaire :

<!--en:6a84e3c8-->
L'enregistrement régit bien plus que la sauvegarde de points de contrôle et l'optimisation : les opérations à l'échelle du modèle complet telles que la conversion de dtype (:numref:`sec_numerics`) et les transferts sur GPU (:numref:`sec_use_gpu`) parcourent exactement ce même arbre d'état, déplaçant paramètres et tampons tout en laissant de côté les attributs ordinaires non enregistrés.

<!--en:bb77a0cb-->
## Mémoire d'entraînement

<!--en:bfae2228-->
### Octets par paramètre

<!--en:d092542b-->
Quelle quantité de mémoire faut-il pour entraîner notre MLP résiduel ? En ne considérant que l'état du modèle et de l'optimiseur, la mémoire croît avec trois composantes par paramètre : le paramètre lui-même, son gradient et l'éventuel état par paramètre de l'optimiseur. La SGD par mini-lots ordinaire ne conserve aucun état ; en virgule flottante sur 32 bits (fp32, 4 octets par nombre), elle consomme donc 8 octets par paramètre. Adam ajoute deux tenseurs fp32 par paramètre : les moyennes mobiles exponentielles du gradient et du carré du gradient. Comme la quasi-totalité des entraînements à grande échelle utilisent Adam ou une variante proche, ce chiffre de 16 octets constitue la référence pratique :

<!--en:86093fbf-->
| État d'entraînement                  | Précision | Octets par paramètre |

<!--en:39040850-->
| Poids                                | fp32      | 4                    |

<!--en:70fae526-->
| Gradients                            | fp32      | 4                    |

<!--en:409651a0-->
| Moyenne des gradients d'Adam         | fp32      | 4                    |

<!--en:f1717012-->
| Moyenne de leurs carrés dans Adam    | fp32      | 4                    |

<!--en:21a418b7-->
| Total                                |           | 16                   |

<!--en:aaf2653c-->
Ces 16 octets par paramètre représentent une borne inférieure stricte. Ils excluent les *activations* intermédiaires conservées lors de la passe avant en vue de la rétropropagation (qui croissent avec la taille du lot et la longueur de séquence), les espaces de travail temporaires des noyaux et la fragmentation de l'allocateur, autant de postes que nous mesurons directement sur GPU à la :numref:`sec_use_gpu`. Pour notre MLP résiduel, ce plancher s'établit à :

<!--en:e83de5d8-->
Nous pouvons recouper ce décompte à la main : la couche d'entrée apporte $20 \times 64 + 64 = 1344$ paramètres, chaque bloc résiduel en apporte $2 \times (64 \times 64 + 64) = 8320$, et la couche de sortie en ajoute $64 \times 10 + 10 = 650$, soit un total de 18 634 paramètres. L'état de l'optimiseur Adam n'est pas une simple ligne théorique dans un tableau : c'est de la mémoire bien réelle allouée tenseur par tenseur, ajoutant deux copies complètes du modèle :

<!--en:496fc5b7-->
Le `Trainer` de Gluon détient cet état sans offrir d'interface publique pour le parcourir : lors de la première mise à jour de chaque paramètre, sa routine de mise à jour crée deux tableaux de zéros de même forme que les poids. Il propose en revanche `save_states`, qui sérialise cet état ; à un léger empaquetage près, le fichier contient donc les deux moyennes mobiles d'Adam : 8 octets par paramètre, soit deux copies supplémentaires du modèle.

<!--en:e77e1c59-->
`Adam` alloue les deux moments de chaque paramètre lors de son premier appel à `step()`.

<!--en:94e00082-->
L'optimiseur `Adam` de Keras alloue les deux moments de chaque poids lors de son premier appel à `apply_gradients`.

<!--en:9772a5b2-->
`nnx.Optimizer` alloue les deux moments dès sa construction, avant toute mise à jour.

<!--en:9d83423d-->
Pour notre minuscule MLP, ce plancher ne représente qu'un négligeable 0,28 MiB, raison pour laquelle la question de la mémoire nous a à peine effleurés dans les chapitres précédents. Appliquez toutefois exactement le même calcul à un modèle de 8 milliards de paramètres et vous atteignez aussitôt 128 GB, quelle que soit la taille du lot. Vous pourriez espérer que l'entraînement en *précision mixte* sur 16 bits (:numref:`sec_numerics`) divise ce plancher statique par deux. De façon surprenante, il n'en est rien : la précision mixte conserve des copies maîtresses des poids en fp32 ainsi que des moments d'Adam en fp32 afin que les minuscules mises à jour ne disparaissent pas par arrondi :cite:`Micikevicius.Narang.Alben.ea.2018`, et les valeurs sur 16 bits utilisées par la passe avant sont converties à partir d'elles.

<!--en:fcc3daab-->
### Compter sans allouer

<!--en:1d1d7bd4-->
Tous les décomptes de paramètres qui précèdent inspectaient des tenseurs déjà alloués. Pour un modèle 8B, cela prend le problème à l'envers : vérifier si 32 GB de poids tiennent en mémoire vive ne devrait pas exiger d'allouer d'abord 32 GB. Heureusement, compter des paramètres ne requiert que leurs formes et leurs dtypes, tous deux entièrement déterminés par les arguments du constructeur. Considérons la projection de sortie de Llama 3 8B, qui envoie un état caché de dimension 4096 vers des logits couvrant un vocabulaire de 128 256 *jetons*. Sa matrice de poids possède $4096 \times 128{,}256 = 525{,}336{,}576$ coefficients (2,1 GB en fp32). Ci-dessous, nous instancions et dénombrons cette couche sans allouer son stockage.

<!--en:d8fe077c-->
Une couche `Dense` construite avec `in_units` enregistre immédiatement les formes de ses paramètres mais n'alloue aucune mémoire tant que `initialize()` n'est pas exécuté :

<!--en:0a21df63-->
Construire un module à l'intérieur d'un bloc `with torch.device('meta'):` crée des tenseurs *méta* porteurs de formes et de dtypes sans aucune allocation mémoire :

<!--en:32b688e3-->
Une couche `Dense` non encore construite n'alloue aucune variable ; la forme `(inputs, units)` de son noyau découle directement de la largeur d'entrée et de `head.units` :

<!--en:c7b5488b-->
`nnx.eval_shape` trace abstraitement le constructeur et renvoie des feuilles `jax.ShapeDtypeStruct` dotées de leurs formes et dtypes mais sans aucun tableau alloué :

<!--en:fe93aee7-->
Pour matérialiser un modèle créé sur périphérique méta sans gaspiller de temps en initialisation aléatoire avant le chargement d'un point de contrôle, appelez `to_empty(device=...)` puis `load_state_dict` :

<!--en:ee1b0f35-->
Exécuter cette même inspection abstraite sur toutes les couches d'un modèle 8B livre son décompte exact de 8 milliards de paramètres ainsi que son plancher d'entraînement de 128 GB, sans allouer le moindre octet de mémoire tensorielle.

<!--en:a842436e-->
## Paramètres partagés et figés

<!--en:e7b27be3-->
### Paramètres liés

<!--en:e080ed5f-->
Un même tenseur de paramètres peut jouer plusieurs rôles au sein d'un réseau. L'exemple classique provient de la modélisation du langage (:numref:`sec_language-model`), où un modèle lit des jetons issus d'un vocabulaire $V$ et prédit le jeton suivant. Son *plongement* d'entrée est une table de correspondance de taille $|V| \times d$ dont la $v^\textrm{th}$ ligne est la représentation en dimension $d$ du jeton $v$, tandis que sa tête de sortie reprojette un état caché de dimension $d$ vers $|V|$ logits de jetons : une seconde table $|V| \times d$ dotée exactement de la même géométrie et de la même interprétation sémantique. *Lier* les deux couches à une unique matrice de poids partagée élimine $|V| \times d$ paramètres et améliore souvent la généralisation :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017` : des jetons interchangeables en entrée méritent naturellement des scores voisins en sortie, et la *liaison des poids* (weight tying) impose une géométrie unifiée des jetons. L'économie mémoire peut être considérable : dans GPT-2 small :cite:`Radford.Wu.Child.ea.2019`, la table liée de taille $50257 \times 768$ représente environ 38,6 millions des 124 millions de paramètres du modèle, soit près d'un tiers du réseau entier.

<!--en:28cd6960-->
![Une seule matrice de poids W, deux points d'appel : le plongement extrait une ligne selon l'identifiant du jeton, tandis que la tête de sortie multiplie par sa transposée pour produire les logits. La liaison fait pointer les deux opérations vers le même tenseur, de sorte que les gradients issus des deux usages s'additionnent au même endroit.](../img/bg-weight-tying.svg)

<!--en:cb8eb939-->
La :numref:`fig_bg_weight-tying` illustre ces deux points d'appel. Vérifions ce mécanisme sur un modèle de langage miniature, `ToyLM`, doté d'un vocabulaire de 100 jetons et d'une largeur cachée $d = 16$.

<!--en:0e2a3b98-->
Comme Gluon stocke les poids de `Dense` sous la forme `(outputs, inputs)`, `head` et `emb` partagent exactement la forme $(|V|, d)$, et `share_parameters` les fait pointer vers un unique objet `Parameter` :

<!--en:75eb7faf-->
L'affectation `self.head.weight = self.emb.weight` fait pointer les deux couches vers le même tenseur `nn.Parameter` :

<!--en:40bf8159-->
Une couche légère `TiedHead` multiplie les états cachés par `tf.transpose(self.emb.embeddings)` sans créer de seconde variable :

<!--en:b702d691-->
`nnx.Embed.attend(h)` projette directement les états cachés à l'aide de la transposée de la table de plongement de `self.emb` :

<!--en:52edd459-->
La matrice partagée est-elle comptée une fois ou deux ? Comparons le modèle lié à son homologue non lié.

<!--en:48908716-->
`collect_params()` répertorie les deux noms pointant vers le même objet `Parameter`, de sorte qu'une déduplication par `id(p)` (telle que `Trainer` l'effectue en interne) ne compte la table qu'une seule fois :

<!--en:fdb45b9a-->
Le modèle lié contient $1600 + 272 = 1872$ paramètres (une table de plongement plus la couche interne), tandis que la version non liée ajoute une seconde table $100 \times 16$, soit 3472 paramètres au total.

<!--en:e6c3ce55-->
Tant `collect_params()` que `state_dict()` conservent les deux clés (`emb.weight` et `head.weight`) pointant vers le stockage partagé (`named_parameters()` de PyTorch, affiché ci-dessous, ne liste le tenseur partagé qu'une seule fois) :

<!--en:be63bf18-->
Que se passe-t-il lors de la rétropropagation lorsqu'un tenseur est utilisé deux fois ? D'après la règle de dérivation en chaîne à plusieurs variables, chaque point d'appel apporte son propre terme de gradient, et les deux contributions s'additionnent dans le gradient du tenseur partagé. En notant $\mathbf{W}_\textrm{emb}$ et $\mathbf{W}_\textrm{head}$ les deux tables du modèle non lié initialisées aux mêmes valeurs que la matrice liée $\mathbf{W}$, les deux modèles calculent exactement la même fonction et vérifient

<!--en:e69cbd33-->
Nous vérifions numériquement cette identité en copiant les poids liés dans le modèle non lié et en comparant les gradients sur un même lot :

<!--en:47020512-->
### Paramètres figés

<!--en:98d5332c-->
Lors du réglage fin d'un réseau préentraîné sur une nouvelle tâche (:numref:`sec_fine_tuning`), une stratégie courante consiste à maintenir fixe le tronc préentraîné et à n'entraîner qu'une nouvelle tête de sortie, ce qui réduit drastiquement à la fois les besoins en données et la mémoire de l'optimiseur. Verrouiller des paramètres contre les mises à jour par gradient s'appelle le *gel* de paramètres. Ci-dessous, nous figeons toutes les couches à l'exception de la tête de sortie d'un nouveau MLP résiduel, ne laissant que 650 paramètres entraînables sur ses 18 634 paramètres.

<!--en:e6889522-->
`finetune[:-1].setattr('grad_req', 'null')` désactive le calcul de gradient sur tout le sous-arbre du tronc :

<!--en:9c44c289-->
Fixer `p.requires_grad = False` sur les paramètres du tronc les exclut de l'accumulation des gradients :

<!--en:75c4e510-->
Fixer `layer.trainable = False` déplace les variables de la couche de `trainable_weights` vers `non_trainable_weights` :

<!--en:6c733ce8-->
Dans NNX, un filtre `trainable` sélectionne la tête de sortie (`layers[3]`) et est transmis à la fois à `nnx.grad` et à `nnx.Optimizer(..., wrt=trainable)` :

<!--en:bcc5d4e7-->
Effectuer un pas d'Adam ne doit désormais mettre à jour que la tête de sortie tout en laissant intactes toutes les couches antérieures. Vérifions chaque paramètre avant et après le pas.

<!--en:155034f3-->
Seuls les poids et le biais de la tête de sortie ont changé, et l'optimiseur n'a alloué de moments d'Adam que pour ces 650 paramètres entraînables. Le gel de paramètres comporte toutefois deux pièges subtils dont aucun ne lève d'erreur. Premièrement, figer un paramètre ne libère *pas* l'état de l'optimiseur déjà alloué. Si un optimiseur Adam a été construit sur l'ensemble des paramètres et a déjà effectué un pas, il continue de retenir 8 octets par paramètre de moments mobiles même pour des couches figées ultérieurement : c'est anodin pour 18 634 paramètres, mais très coûteux à l'échelle de 8 milliards de paramètres (comme l'explorent les exercices).

<!--en:91a3b37f-->
Le second piège passe encore plus facilement inaperçu : le gel bloque les gradients, mais certains états de couche mutent *sans* gradient. En particulier, la normalisation par lots (:numref:`sec_batch_norm`) met à jour sa moyenne et sa variance mobiles durant la *passe avant* chaque fois que la couche s'exécute en mode entraînement, en contournant totalement l'optimiseur. Savoir si le gel des poids entraînables d'une couche BatchNorm verrouille aussi ses statistiques mobiles dépend donc du framework. Ci-dessous, nous faisons passer un lot décalé à travers une couche BatchNorm figée mais laissée en mode entraînement, sans aucun pas d'optimiseur, et vérifions si sa moyenne mobile dérive.

<!--en:a5d3cf4b-->
La moyenne mobile a bougé. Figer les gradients des paramètres (`grad_req='null'`) est indépendant du passage de la couche en mode évaluation (`use_global_stats=True`). Verrouiller complètement une couche BatchNorm lors d'un réglage fin impose d'activer les deux options.

<!--en:3635bd34-->
La moyenne mobile a bougé. Figer les gradients des paramètres (`requires_grad=False`) est indépendant du passage de la couche en mode évaluation (`bn.eval()`). Verrouiller complètement une couche BatchNorm lors d'un réglage fin impose d'activer les deux options.

<!--en:e9f18f51-->
La moyenne mobile a bougé. Figer les gradients des paramètres (via un filtre `nnx.Param`) est indépendant du passage de la couche en mode évaluation (`use_running_average=True`). Verrouiller complètement une couche BatchNorm lors d'un réglage fin impose d'activer les deux options.

<!--en:b8eb9763-->
Keras traite `BatchNormalization` comme un cas particulier où `bn.trainable = False` force également le mode inférence sur ses statistiques mobiles, bien que pour d'autres couches à état (telles que le dropout) `trainable` et `training=False` demeurent deux réglages indépendants.

<!--en:45cd7ff3-->
Chacun des paramètres inspectés dans cette section (liés, figés ou moyennés) est parti de valeurs initiales fournies par le framework. Dans la section suivante, nous examinerons comment ces valeurs initiales sont choisies et comment maîtriser l'initialisation sur l'ensemble de l'arbre de modules.

<!--en:30ac03ff-->
## Résumé

<!--en:3f7df26c-->
L'état persistant d'un modèle forme un arbre de tenseurs nommés, et l'enregistrement détermine quelles opérations du framework voient chaque tenseur : les optimiseurs mettent à jour les *paramètres*, tandis que les points de contrôle et les transferts de périphérique incluent également les *tampons* (tenseurs persistants sans gradient, tels que les statistiques mobiles), et les attributs non enregistrés sont silencieusement ignorés. L'entraînement en fp32 avec Adam requiert un plancher de 16 octets par paramètre avant prise en compte des activations (poids, gradients et deux moments d'Adam, soit 128 GB pour un modèle 8B), et l'inspection abstraite des formes permet de calculer de tels budgets sans allouer de mémoire. La liaison des poids associe un même tenseur à plusieurs rôles afin qu'il ne soit compté qu'une fois et reçoive la somme des gradients issus de tous ses points d'appel ; le gel interrompt les mises à jour par gradient mais ne libère pas l'état d'optimiseur déjà existant et n'arrête pas nécessairement la mise à jour des statistiques mobiles de BatchNorm lors de la passe avant.

<!--en:2294243a-->
## Exercices

<!--en:9935faae-->
1. [code] **Statistiques mobiles.** Cet exercice n'utilise qu'une seule propriété de la couche de normalisation par lots de la :numref:`sec_batch_norm`, la règle de mise à jour ci-dessous. En mode entraînement, la couche normalise à l'aide de la moyenne $\hat{\boldsymbol{\mu}}_\mathcal{B}$ et de la variance du mini-lot, et chaque pas d'entraînement met à jour la moyenne mobile $\bar{\boldsymbol{\mu}}$ selon

   $$\bar{\boldsymbol{\mu}} \leftarrow \rho\, \bar{\boldsymbol{\mu}} + (1 - \rho)\, \hat{\boldsymbol{\mu}}_\mathcal{B}.$$

    1. Une couche nouvellement créée démarre à $\bar{\boldsymbol{\mu}} = \mathbf{0}$. Prédisez $\bar{\boldsymbol{\mu}}$ après le passage de $k$ lots en mode entraînement ayant chacun une moyenne de mini-lot égale à 3 sur chaque caractéristique. Vérifiez votre prédiction pour $k = 1, 5, 20$ sur une couche neuve à 4 caractéristiques, sans effectuer aucun pas d'optimiseur, et déduisez-en la valeur de $\rho$ utilisée par défaut par la couche.
    1. Supposez que vous enregistriez $\bar{\boldsymbol{\mu}}$ comme paramètre entraînable et supprimiez la mise à jour ci-dessus. Quel gradient la perte d'entraînement envoie-t-elle à $\bar{\boldsymbol{\mu}}$ ? Comment la perte d'entraînement et l'exactitude en évaluation se comparent-elles alors à celles d'un modèle non modifié ?
    1. Trouvez une perte ne dépendant que de $\bar{\boldsymbol{\mu}}$ dont le pas de gradient au taux d'apprentissage $\eta$ sur chaque mini-lot reproduit la mise à jour supprimée, et précisez la valeur de $\eta$ correspondant à $\rho$.

<!--en:525b1351-->
2. [code] **Empreinte mémoire.** Écrivez une fonction auxiliaire indiquant, pour chaque bloc de premier niveau de `net`, son nombre d'éléments d'état ainsi que sa taille en octets lors d'un entraînement fp32 avec Adam où tous les paramètres sont entraînés.
    1. Quel bloc domine ? À partir de quelle largeur de sortie la couche de sortie dépasserait-elle un bloc résiduel ?
    1. Insérez une couche de normalisation par lots sur les 64 caractéristiques cachées entre les deux blocs résiduels. Étendez votre fonction auxiliaire afin qu'elle comptabilise correctement le coût des statistiques mobiles de cette couche, et indiquez pour chaque bloc le nombre d'octets par élément. Pour quels blocs la part du total d'octets est-elle supérieure à la part du total d'éléments, et pour lesquels est-elle inférieure ? Expliquez les deux cas.

<!--en:31348f9f-->
3. [code] **Liaison et gel.** Considérez le modèle lié `ToyLM` de cette section.
    1. Fixez `lm.emb.weight.grad_req = 'null'`. Qu'est-il arrivé à la tête, et combien de paramètres entraînables reste-t-il ? Que révèle cette expérience sur l'interaction entre liaison des poids et gel ?
    1. En partant des valeurs de `lm`, construisez un modèle dont le plongement demeure fixe tandis que sa tête s'adapte, et vérifiez ces deux propriétés après un pas d'optimiseur. Combien de paramètres stocke-t-il et combien en entraîne-t-il, par comparaison avec un `lm` entièrement entraînable ?

<!--en:17323102-->
3. [code] **Liaison et gel.** Considérez le modèle lié `ToyLM` de cette section.
    1. Figez `lm.emb.weight` sans toucher à `lm.head`. Combien de paramètres entraînables reste-t-il, et que révèle cette expérience sur l'interaction entre liaison des poids et gel ?
    1. En partant des valeurs de `lm`, construisez un modèle dont le plongement demeure fixe tandis que sa tête s'adapte, et vérifiez ces deux propriétés après un pas d'optimiseur. Combien de paramètres stocke-t-il et combien en entraîne-t-il, par comparaison avec un `lm` entièrement entraînable ?

<!--en:8a32b50c-->
3. [code] **Liaison et gel.** Considérez le modèle lié `ToyLM` de cette section.
    1. Fixez `lm.emb.trainable = False` sans toucher à `lm.head`. Combien de paramètres entraînables reste-t-il, et la tête peut-elle encore s'adapter ? Que révèle cette expérience sur l'interaction entre liaison des poids et gel ?
    1. En partant des valeurs de `lm`, construisez un modèle dont le plongement demeure fixe tandis que sa tête s'adapte, et vérifiez ces deux propriétés après un pas d'optimiseur. Combien de paramètres stocke-t-il et combien en entraîne-t-il, par comparaison avec un `lm` entièrement entraînable ?

<!--en:e0ec51bf-->
3. [code] **Liaison et gel.** Considérez le modèle lié `ToyLM` de cette section.
    1. Excluez la table de plongement du filtre entraînable, par exemple avec `nnx.All(nnx.Param, nnx.Not(nnx.PathContains('emb')))`, et passez ce filtre à `nnx.grad` et `nnx.Optimizer`. Combien de paramètres sont entraînés, et la tête peut-elle encore s'adapter ? Que révèle cette expérience sur l'interaction entre liaison des poids et gel ?
    1. En partant des valeurs de `lm`, construisez un modèle dont le plongement demeure fixe tandis que sa tête s'adapte, et vérifiez ces deux propriétés après une mise à jour. Combien de paramètres stocke-t-il et combien en entraîne-t-il, par comparaison avec un `lm` entièrement entraînable ?

<!--en:10da8964-->
4. **Mémoire en réglage fin.** Un modèle de langage possède 8 milliards de paramètres. Sa couche de sortie est une matrice $4096 \times 128{,}256$, non liée au plongement. Tout l'état est en fp32 et l'optimiseur est Adam.
    1. Combien d'octets occupent les poids, les gradients et les moyennes mobiles d'Adam lorsque tous les paramètres sont entraînés ? Combien de GPU de 80 GB cet état suffit-il à remplir à lui seul ?
    1. Figez tout à l'exception de la couche de sortie, et construisez l'optimiseur uniquement sur cette couche de sortie. Combien d'octets l'état persistant occupe-t-il désormais, et tient-il sur un seul GPU de 80 GB ?
    1. Supposez au contraire qu'un optimiseur construit sur l'ensemble des paramètres ait effectué un pas avant le gel et soit conservé ensuite. Combien d'octets restent alloués, et l'état tient-il encore sur ce GPU ?

<!--en:933ea121-->
[Discussions](https://d2l.discourse.group/t/36753)

<!--en:05d8b31f-->
Paramètres, état et mémoire<br>**arbre d'état · paramètres entraînables et tampons · plancher Adam à 16 o/param · liaison des poids · gel**

<!--en:eed1a964-->
::: {.slide title="Pourquoi un modèle 8B exige 128 GB avant même un lot de taille 1"}

<!--en:bb0d7688-->
[Le budget mémoire système]{.kicker}

<!--en:131071cd-->
- **Quatre copies pleine précision ($16\text{ B/param}$) :** Adam en `fp32` stocke les poids $\mathbf{w}$ ($4\text{ B}$), les gradients $\mathbf{g}$ ($4\text{ B}$), le premier moment $\mathbf{m}$ ($4\text{ B}$) et le second moment $\mathbf{v}$ ($4\text{ B}$).

<!--en:9050b697-->
- **Plancher statique pour 8B paramètres :** $8 \times 10^9 \times 16\text{ B} = 128\text{ GB}$, ce qui dépasse un GPU de `80 GB` avant même le chargement d'un seul lot d'entrée.

<!--en:1412900b-->
- **Pourquoi maîtriser l'arbre d'état est essentiel :** budgéter la mémoire, sauvegarder des points de contrôle et figer des couches imposent de suivre chaque tenseur de l'arbre d'état.

<!--en:878e63b4-->
::: {.slide title="Fil conducteur : un MLP résiduel à deux blocs"}

<!--en:3332c652-->
[Construire l'arbre d'état]{.kicker}

<!--en:fc97bf03-->
- Inspection du parcours d'état sur un MLP résiduel compact ($20 \to 64 \to \text{ two } 64\text{-wide residual blocks } \to 10$) comportant 6 couches linéaires et 12 tenseurs de paramètres :

<!--en:6b8d577e-->
::: {.slide title="Accéder aux paramètres par leur chemin dans l'arbre d'état" except="tensorflow"}

<!--en:6a04f6f8-->
[Parcours de l'arbre]{.kicker}

<!--en:a0b8cca7-->
- Un itérateur sur l'arbre complet fournit chaque feuille accompagnée de son chemin dans l'arbre :

<!--en:4b5543d5-->
::: {.slide title="Accéder aux paramètres par leur chemin dans l'arbre d'état" only="tensorflow"}

<!--en:6a04f6f8-2-->
[Parcours de l'arbre]{.kicker}

<!--en:a0b8cca7-2-->
- Un itérateur sur l'arbre complet fournit chaque feuille accompagnée de son chemin dans l'arbre :

<!--en:0fe480ac-->
::: {.slide title="Classification tripartite des tenseurs d'une couche"}

<!--en:a7113e9f-->
[Paramètres et tampons]{.kicker}

<!--en:5f95cc59-->
- **Paramètres :** mis à jour par l'optimiseur, sauvegardés dans les points de contrôle et transférés sur GPU ($\mathbf{W}, \mathbf{b}, \mathbf{g}$).

<!--en:352f0bd8-->
- **Tampons enregistrés :** ignorés par l'optimiseur, mais sauvegardés dans les points de contrôle et déplacés ou convertis avec le modèle (statistiques $\boldsymbol{\mu}, \boldsymbol{\sigma}$, moyennes mobiles BatchNorm).

<!--en:6fcd6476-->
- **Attributs ordinaires :** invisibles pour les points de contrôle et les transferts de périphérique ; ne jamais stocker de tenseurs persistants dans de simples attributs Python.

<!--en:58e03158-->
::: {.slide title="Enregistrer des tampons non entraînables dans un Standardizer"}

<!--en:02fa69c4-->
[Les tampons en code]{.kicker}

<!--en:b898cd1a-->
- Une couche `Standardizer` enregistre les statistiques du jeu d'entraînement $\boldsymbol{\mu}$ et $\boldsymbol{\sigma}$ comme tampons non entraînables.

<!--en:01fa7488-->
::: {.slide title="Une couche Standardizer dotée de deux tampons"}

<!--en:02fa69c4-2-->
[Les tampons en code]{.kicker}

<!--en:75c2624b-->
::: {.slide title="Les points de contrôle incluent les tampons ; les optimiseurs les ignorent"}

<!--en:45954bfc-->
[Filtrer l'arbre d'état]{.kicker}

<!--en:b6a4ccbc-->
- Comparer l'arbre d'état complet aux seuls paramètres entraînables confirme que `mean` et `std` sont copiés sur disque et sur GPU tandis que l'optimiseur ne met à jour que `weight` et `bias` :

<!--en:accf2b96-->
::: {.slide title="Comptabilité des paramètres et des octets dans le MLP résiduel"}

<!--en:692a63b4-->
[Arithmétique mémoire]{.kicker}

<!--en:ee8c291c-->
On peut vérifier analytiquement le nombre de paramètres du MLP résiduel et le convertir en octets selon la règle des 16 octets par paramètre d'Adam en `fp32` :

<!--en:07c7fb3a-->
| Groupe de couches | Formule des paramètres ($W + b$) | Nombre de paramètres | État Adam `fp32` ($16\text{ B/param}$) |

<!--en:50543dff-->
| **Couche d'entrée (`0`)** | $20 \times 64 + 64$ | $1{,}344$ | $21{,}504\text{ B}$ |

<!--en:3411905a-->
| **Blocs résiduels (`1`, `2`)** | $2 \times [2 \times (64 \times 64 + 64)]$ | $16{,}640$ | $266{,}240\text{ B}$ |

<!--en:efe3eef9-->
| **Tête de sortie (`3`)** | $64 \times 10 + 10$ | $650$ | $10{,}400\text{ B}$ |

<!--en:b3fdb72e-->
| **Réseau complet** | **12 tenseurs de paramètres** | **$18{,}634$** | **$298{,}144\text{ B}$ ($0.28\text{ MiB}$)** |

<!--en:4415c3c7-->
::: {.slide title="Vérifier qu'Adam alloue deux copies complètes du modèle" except="jax"}

<!--en:fb200a8b-->
[Allocation de l'état de l'optimiseur]{.kicker}

<!--en:b95f62bf-->
- Adam maintient les premier et second moments mobiles ($\mathbf{m}$ et $\mathbf{v}$) pour chaque paramètre, ajoutant $2 \times 18{,}634 = 37{,}268$ flottants ($8\text{ B/param}$) :

<!--en:815a4e91-->
::: {.slide title="Vérifier qu'Adam alloue deux copies complètes du modèle" only="jax"}

<!--en:fb200a8b-2-->
[Allocation de l'état de l'optimiseur]{.kicker}

<!--en:b95f62bf-2-->
- Adam maintient les premier et second moments mobiles ($\mathbf{m}$ et $\mathbf{v}$) pour chaque paramètre, ajoutant $2 \times 18{,}634 = 37{,}268$ flottants ($8\text{ B/param}$) :

<!--en:72fd9a33-->
::: {.slide title="Compter abstraitement les paramètres sans allouer de RAM"}

<!--en:73057fa5-->
[Périphériques méta et traçage de formes]{.kicker}

<!--en:b2739b17-->
- Les frameworks tracent abstraitement les constructeurs à partir des seules formes et dtypes : audit de la tête de sortie à $525.3\text{M}$ paramètres (`2.1 GB`) de Llama 3 8B avec **zéro octet** alloué :

<!--en:c08dfb44-->
::: {.slide title="Matérialiser un modèle méta sur le matériel cible" only="pytorch"}

<!--en:b570816f-->
[Chargement de point de contrôle sans gaspillage]{.kicker}

<!--en:3c50e318-->
- Construire sur `torch.device('meta')` puis appeler `to_empty(device=...)` avant `load_state_dict` évite une initialisation aléatoire inutile sur CPU :

<!--en:d92628dd-->
::: {.slide title="Liaison des poids : un même tenseur de paramètres dans plusieurs rôles"}

<!--en:9b492fef-->
[Paramètres partagés]{.kicker}

<!--en:46d7d2f9-->
Les modèles de langage associent les identifiants de jetons d'entrée à des vecteurs de taille $d$ via une table de plongement $|V| \times d$, puis reprojettent les vecteurs finaux de taille $d$ vers $|V|$ logits via une tête de sortie $|V| \times d$ :

<!--en:905abeda-->
- **Géométrie sémantique partagée :** lier les deux couches au **même** tenseur $|V| \times d$ impose une représentation unifiée des jetons et élimine $|V| \times d$ paramètres.

<!--en:aa609e04-->
- **Économie massive de mémoire :** dans GPT-2 small ($|V|=50{,}257, d=768$), la table liée regroupe $38.6\text{M}$ des $124\text{M}$ paramètres ($31\%$ du réseau entier).

<!--en:63509aeb-->
::: {.slide title="Implémenter la liaison des poids dans un modèle de langage miniature"}

<!--en:bd586db3-->
[La liaison des poids en code]{.kicker}

<!--en:b4f21f95-->
- Dans `ToyLM` ($|V| = 100, d = 16$), la projection de sortie est un alias de la table de plongement d'entrée, de sorte que la table n'est stockée qu'une seule fois :

<!--en:8c5021cd-->
::: {.slide title="Les tenseurs liés sont dédupliqués et comptés une seule fois"}

<!--en:9616e62c-->
[Déduplication des paramètres]{.kicker}

<!--en:7645d4f3-->
- Les parcours d'arbre dédupliquent le stockage partagé afin que la table de plongement $100 \times 16 = 1{,}600$ ne soit comptée qu'une fois ($1{,}872$ avec liaison contre $3{,}472$ sans liaison) :

<!--en:888bb8e1-->
::: {.slide title="Les gradients de tous les points d'appel s'additionnent sur un tenseur lié"}

<!--en:27498137-->
[Règle de dérivation en chaîne multivariée]{.kicker}

<!--en:0d6bafee-->
::: {.slide title="Figer des paramètres pour l'apprentissage par transfert"}

<!--en:17c30c21-->
[Optimisation sélective]{.kicker}

<!--en:b0151c57-->
Lors du réglage fin d'un tronc préentraîné sur un petit jeu de données, on **fige** les poids du tronc pour n'entraîner que la tête de sortie ($650$ paramètres sur $18{,}634$ dans ce MLP résiduel) :

<!--en:7176889a-->
::: {.slide title="Après le gel, seule la tête s'entraîne" layout="tall-output"}

<!--en:17c30c21-2-->
[Optimisation sélective]{.kicker}

<!--en:5e42eb37-->
::: {.slide title="Deux pièges silencieux du gel de paramètres"}

<!--en:b6d8e59a-->
[Pièges système du gel]{.kicker}

<!--en:40c60b82-->
- **Piège 1 :** les moments d'Adam ($8\text{ B/param}$) restent en mémoire à moins que l'optimiseur ne couvre que les paramètres non figés.

<!--en:0f1e1ab1-->
- **Piège 2 :** en mode entraînement, les couches BatchNorm continuent de mettre à jour leurs tampons de moyenne et variance mobiles lors de la passe avant tant qu'elles ne sont pas basculées en mode évaluation.

<!--en:788c7409-->
::: {.slide title="Vérification des acquis : budgets mémoire et partage de paramètres"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:a10993aa-->
Vérifier ces principes sur le modèle de langage à 8 milliards de paramètres (`fp32`, Adam, tête de sortie de $4096 \times 128{,}256 \approx 525\text{M}$ paramètres) :

<!--en:b616b0f0-->
1. En figeant tout le tronc de 8B à l'exception de la tête de sortie à $525\text{M}$ paramètres et en construisant Adam sur cette seule tête, quelle mémoire d'état persistant est requise en `fp32`, et tient-elle sur un seul GPU de `80 GB` ?

<!--en:11313ecb-->
2. Que se passe-t-il si Adam est au contraire construit sur l'ensemble des 8B paramètres, exécuté sur 1 pas d'échauffement, *puis* que le tronc est figé sans recréer l'optimiseur ?

<!--en:60d141fa-->
3. Si deux couches partagent une matrice de poids $\mathbf{W}$ et que $\mathbf{W}$ est figée via la couche de plongement, `self.head` peut-elle encore s'adapter ?

<!--en:557b98b6-->
**Réponses :**

<!--en:a4f3296c-->
1. **$\approx 38.3\text{ GB}$ (tient sur un GPU de 80 GB) :** l'ensemble des 8B poids requiert $32\text{ GB}$, tandis que les gradients et les moments d'Adam de la tête à $525\text{M}$ paramètres n'exigent que $12 \times 0.525\text{B} = 6.3\text{ GB}$.

<!--en:3779bc16-->
2. **$\approx 98.1\text{ GB}$ (dépassement mémoire sur 80 GB) :** Adam conserve les $64\text{ GB}$ de moments alloués au pas 1 ($32\text{ GB weights} + 64\text{ GB moments} + 2.1\text{ GB head grad}$).

<!--en:51587e2b-->
3. **Non :** comme `self.emb.weight` et `self.head.weight` référencent exactement le même tenseur de paramètres, figer l'un fige les deux rôles.

<!--en:d2ab6585-->
::: {.slide title="Résumé : paramètres, état et mémoire"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:a9ff9a0d-->
- **Paramètres et tampons :** tous deux sont inclus dans les points de contrôle et transférés sur GPU, tandis que les optimiseurs ne mettent à jour que les paramètres entraînables.

<!--en:3d7d486a-->
- **Mémoire statique et comptage méta :** Adam en `fp32` coûte $16\text{ B/param}$ (`128 GB` pour 8B) ; les périphériques méta auditent le budget exact en octets sans aucune allocation physique.

<!--en:52a1af7b-->
- **Liaison des poids et gel :** les tenseurs partagés sont comptés une seule fois et additionnent les gradients de tous leurs points d'appel ; le gel impose de filtrer l'optimiseur et de basculer BatchNorm en mode évaluation.
