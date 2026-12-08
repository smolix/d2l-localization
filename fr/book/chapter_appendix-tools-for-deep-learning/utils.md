<!--en:b3547dfe-->
# Fonctions et classes utilitaires

<!--en:716ee7e7-->
Cette section regroupe les implémentations des fonctions et classes utilitaires employées tout au long de cet ouvrage. Toute cellule marquée par `#@save` est automatiquement recopiée dans le paquet `d2l`, de sorte que n'importe quelle section peut appeler ses fonctions sous la forme `d2l.plot`, `d2l.set_figsize`, et ainsi de suite.

<!--en:d31c7403-->
## Utilitaires d'hyperparamètres

<!--en:2152a294-->
## Suivi de progression et tracé graphique

<!--en:b4b4870b-->
La plupart des graphiques de ce livre proviennent de `d2l.plot`, qui trace une ou plusieurs courbes sur un même système d'axes. La première cellule configure le format d'affichage et les dimensions d'une figure (`use_svg_display`, `set_figsize`) ainsi que les intitulés, les bornes et les échelles de ses axes (`set_axes`). Sur un axe logarithmique, `set_log_ticks` étiquette toutes les graduations principales selon un format homogène.

<!--en:eecf68ce-->
L'essentiel du code de `plot` consiste à normaliser ses entrées sous la forme d'une liste uniforme de courbes.

<!--en:99808721-->
La classe `ProgressBoard` de la :numref:`sec_oo-design` dessine directement sur le fil d'exécution appelant. Sa méthode `show` trace l'ensemble des courbes dans une nouvelle figure et remplace le cadre précédent du même tableau de bord dans la sortie du notebook. Lors de la compilation automatisée sans interface du livre, seul le dernier appel effectue le rendu, si bien qu'un notebook compilé n'enregistre qu'une unique figure finale par tableau de bord. Les pertes sont portées sur l'axe de gauche et les exactitudes sur un axe secondaire à droite ; dans ce cas, la légende se place au-dessus du graphique afin de ne masquer aucun des deux faisceaux de courbes. Les points de validation, ainsi que toute courbe réduite à un seul point, sont matérialisés par un marqueur circulaire afin qu'un entraînement d'une seule époque reste bien visible.

<!--en:f857136c-->
`show_trace_2d` trace la trajectoire des itérés d'une règle de mise à jour bidimensionnelle, tels que les renvoie `d2l.train_2d` dans la :numref:`sec_gd`, par-dessus les lignes de niveau de la fonction objectif `f`. La fenêtre couvre le point de départ $(-5, -2)$ ainsi que le minimum à l'origine, et s'élargit automatiquement pour englober toute la trajectoire. Les deux axes partagent la même échelle, sauf lorsque la trajectoire a divergé le long de l'un d'eux.

<!--en:5d93bf09-->
`plot_intervals` trace des estimations accompagnées de leurs intervalles d'incertitude, par exemple des exactitudes munies de barres de rééchantillonnage (bootstrap). L'argument `series` associe à chaque étiquette trois séquences de même longueur que `x` : les estimations ponctuelles ainsi que les bornes inférieure et supérieure de leurs intervalles ; une valeur `nan` omet le point correspondant. Avec `kind='errorbar'`, chaque estimation apparaît sous la forme d'un marqueur muni d'une barre verticale, et les séries sont légèrement décalées côte à côte en chaque abscisse `x` afin qu'aucune barre n'en masque une autre ; avec `kind='band'`, chaque série forme une courbe entourée d'une bande translucide. `x` contient des valeurs numériques ou des noms de catégories. `reference` trace une ligne horizontale en tirets – par exemple le niveau du hasard ou zéro – et `xscale` accepte `'linear'`, `'log'` ou `'log2'`. La série $i$ est tracée dans la couleur `Ci`, et la fonction renvoie l'objet axes pour permettre à l'appelant d'y superposer d'autres tracés assortis. Enfin, `marks` superpose des points supplémentaires aux séries, tels qu'un second estimateur : il associe un nom à un style matplotlib (`'--'`, `'D'`) et, pour chaque étiquette de série, les coordonnées `(xs, ys)` tracées dans la couleur de cette série et mentionnées une seule fois en noir dans la légende.

<!--en:8c7c700c-->
## Utilitaires pour l'apprentissage par renforcement

<!--en:699fc9ea-->
`run_seeds` exécute un générateur d'entraînement une fois par graine aléatoire et empile les courbes produites dans un tableau unique de forme (graine, pas, ...), exactement au format attendu par `plot_curves`. Les agents hors politique (off-policy) produisent un relevé à la fin de chaque épisode, et différentes graines terminent un nombre variable d'épisodes ; `on_grid` projette ces relevés par épisode sur une grille commune de pas d'environnement afin qu'ils puissent eux aussi être empilés et tracés.

<!--en:896c846c-->
Les implémentations JAX des agents d'apprentissage par renforcement agissent un état à la fois et se mettent à jour sur des lots dont la longueur varie d'une mise à jour à la suivante. Comme le code compilé est indexé par la structure du réseau, les formes de ses entrées et l'instance d'optimiseur, trois fonctions auxiliaires limitent le nombre de recompilations. `forward_np` compile une unique passe avant par structure de réseau et lit à chaque appel les paramètres courants du réseau, évitant ainsi toute recompilation après un pas d'optimiseur. `_pad` et `_bucket` complètent un lot jusqu'à la puissance de deux immédiatement supérieure (avec un plancher de 64 lignes), afin qu'une même mise à jour compilée soit réutilisée pour des lots de longueurs différentes ; `padded` complète conjointement plusieurs tableaux d'un même lot et leur adjoint un masque binaire repérant les lignes réelles, de sorte que la mise à jour exclue le remplissage de ses moyennes. `shared_adam` conserve une seule instance de `optax.adam` par taux d'apprentissage afin que les agents partageant ce même taux réutilisent leurs mises à jour compilées, et `plain_sgd` fait de même pour la SGD simple utilisée à la place d'Adam dans certaines expériences.

<!--en:5c6c9a8f-->
## Réseaux d'extraction de caractéristiques pour l'évaluation d'images

<!--en:614c641d-->
Les chapitres consacrés aux modèles génératifs évaluent les images produites dans l'espace de caractéristiques d'un petit classifieur CIFAR-10 (:numref:`sec_dcgan`). `load_cifar10_arrays` renvoie les images d'entraînement et de test de CIFAR-10, ramenées dans l'intervalle $[-1, 1]$, accompagnées de leurs étiquettes. `FeatureCNN` est un classifieur composé de trois blocs convolutifs comportant chacun une normalisation par lots, une unité linéaire rectifiée (ReLU) et un max-pooling $2 \times 2$, suivis d'un pooling moyen global et d'une tête linéaire ; sa méthode `features` renvoie le vecteur de caractéristiques agrégées, et son argument `resolution` fixe la taille à laquelle les entrées sont d'abord redimensionnées, avec filtrage passe-bas en cas de réduction. `train_feature_cnn` l'entraîne avec Adam selon un programme de taux d'apprentissage à cycle unique (one-cycle), avec retournements horizontaux aléatoires et, en option, décalages spatiaux aléatoires.

<!--en:65ea0bc6-->
## Utilitaires d'entraînement

<!--en:5cefc575-->
Les fonctions auxiliaires historiques suivantes sont conservées par souci de rétrocompatibilité :

<!--en:6d02b03e-->
`show_heatmaps` représente des matrices sous forme de grilles de cellules colorées, à raison d'un panneau par matrice. Son argument possède la forme (lignes de panneaux, colonnes de panneaux, hauteur, largeur). Par défaut, tous les panneaux partagent une même échelle de couleurs et une barre d'échelle unique ; `cbar='each'` attribue à chaque panneau sa propre échelle et sa propre barre, tandis que `cbar=False` n'en affiche aucune. Les graduations repèrent les indices entiers de lignes et de colonnes, que `xticklabels` et `yticklabels` permettent de nommer, par exemple à l'aide des *jetons* (tokens). Cette fonction affiche notamment la matrice de confusion de la :numref:`sec_softmax_scratch` ainsi que les poids d'attention du :numref:`chap_attention`.

<!--en:8ef60936-->
## Utilitaires de séquences et d'attention

<!--en:d129838e-->
### Gradients de plongement pour petits vocabulaires

<!--en:1ef3045b-->
Le gradient d'une table de *plongement* (embedding) ajoute le gradient reçu en chaque position à la ligne correspondant au jeton présent à cette position, et XLA réalise ces additions au moyen d'opérations atomiques. Or, dans un mini-lot de texte, des milliers de positions contiennent les quelques mêmes jetons très fréquents, tels que les octets de l'espace ou de la lettre `e`. Leurs additions concurrentes sur une même ligne s'attendent alors mutuellement et, sur GPU, cette accumulation peut prendre plusieurs dizaines de fois plus de temps que sur des jetons uniformément aléatoires. Pour les vocabulaires comptant jusqu'à 1024 jetons, `Embed` calcule exactement la même somme sous la forme d'un unique produit matriciel entre les lignes encodées en one-hot des jetons et les gradients. Pour tout le reste, la classe se comporte comme `nnx.Embed`, et les modèles JAX de l'ouvrage l'utilisent pour leurs tables de jetons.

<!--en:d06b6a5e-->
## Note sur la couverture des frameworks

<!--en:f2d42956-->
Les fonctions auxiliaires historiques de cette section (`train_ch6`, `train_seq2seq`, `predict_seq2seq`, `MaskedSoftmaxCELoss`) sont maintenues pour assurer la parité avec l'implémentation originelle de D2L, antérieure à la classe unifiée `d2l.Trainer` introduite dans cette édition. Elles ne sont pas fournies pour JAX : si vous suivez l'onglet JAX, les chapitres correspondants emploient `d2l.Trainer.fit(model, data)` de bout en bout, la logique par lot étant implémentée dans `Trainer.fit_epoch` et dans les extensions `@d2l.add_to_class` définies au fil du texte. La fonction `evaluate_accuracy` existe quant à elle dans les quatre frameworks : PyTorch et JAX définissent `evaluate_accuracy(model, batches)` dans la :numref:`sec_test_models`, tandis que les onglets MXNet et TensorFlow conservent la version historique `evaluate_accuracy(net, data_iter)` présentée plus haut.

<!--en:756f8ff0-->
[Discussions](https://d2l.discourse.group/t/36849)

<!--en:7d8a4697-->
Fonctions et classes utilitaires : les rouages internes du paquet `d2l`<br>**HyperParameters · plot et ProgressBoard · bandes d'incertitude · agrégation multi-graines RL et paliers JIT JAX · FeatureCNN · Embed à custom_vjp**

<!--en:ac41e0bf-->
::: {.slide title="Pourquoi la bibliothèque d2l existe et comment elle est construite"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:ec2b78d6-->
- **Aucune magie cachée :** chaque utilitaire de `d2l` (`plot`, `ProgressBoard`, `Trainer`, `FeatureCNN`, `Embed`) est défini dans une cellule exécutable du livre marquée par `#@save`.

<!--en:12f8cbb3-->
- **Extraction automatique (`make lib`) :** génère directement `d2l/torch.py`, `d2l/jax.py`, `d2l/tensorflow.py` et `d2l/mxnet.py` à partir des sources des chapitres.

<!--en:b8f09b09-->
- **Utilitaires actifs et historiques :** §{sec_utils} rassemble les outils principaux PyTorch/JAX de tracé, de RL et de vision aux côtés des boucles historiques MXNet/TF (`train_ch6`).

<!--en:5b76091b-->
::: {.slide title="Introspection automatique des constructeurs : HyperParameters"}

<!--en:c834f204-->
[Mécanisme de la classe de base]{.kicker}

<!--en:ba9c4cc4-->
Chaque classe `d2l.Module`, `d2l.DataModule` et `d2l.Trainer` hérite de `d2l.HyperParameters` afin que les sous-classes lient automatiquement les arguments de leur constructeur sans répéter de code passe-partout `self.x = x` :

<!--en:82a4415a-->
- **Inspection du cadre de pile (`inspect.currentframe().f_back`) :**
  - Lit le dictionnaire des variables locales du `__init__` appelant via `inspect.getargvalues(frame)`.
  - Écarte `'self'`, les noms privés commençant par `'_'` ainsi que tout nom figurant dans `ignore`.
  - Enregistre le dictionnaire filtré dans `self.hparams` et attache chaque clé comme attribut d'instance via `setattr(self, k, v)`.

<!--en:229da384-->
::: {.slide title="Tracés de qualité éditoriale : d2l.plot et graduations logarithmiques"}

<!--en:d365bbe0-->
[Primitives de visualisation]{.kicker}

<!--en:e38d1696-->
- **Normalisation souple des courbes (`d2l.plot`) :** diffuse une abscisse `X` partagée sur plusieurs courbes `Y`, déduit un axe d'indices lorsque `Y is None` et étend les 4 styles de traits par défaut sur `C0`–`C9` à partir de 5 courbes.

<!--en:8da75a69-->
- **Graduations logarithmiques sur plage étroite (`set_log_ticks`) :** place des graduations principales en **$1, 2, 5$ par décade** dès que $\text{hi} < 100 \cdot \text{lo}$, évitant qu'un axe logarithmique étroit ne se réduise à une seule étiquette.

<!--en:5a8c1cba-->
::: {.slide title="Courbes en temps réel : ProgressBoard.show et _plot"}

<!--en:df56dac6-->
[Télémétrie d'entraînement]{.kicker}

<!--en:f7e294a5-->
- **Double axe perte et exactitude (`_plot`) :** trace les pertes sur l'axe gauche (`ax`) et toute série se terminant par `'acc'` sur un axe secondaire à droite (`ax.twinx()`), avec une légende commune placée au sommet.

<!--en:b2003c72-->
- **Marqueurs ponctuels et filtrage à la compilation (`show`) :** applique `marker='o'` aux séries à 1 point ou préfixées par `val_*`, et ignore les rafraîchissements intermédiaires lorsque `D2L_NB_CAPTURE=1` afin que le livre compilé ne conserve que l'image finale.

<!--en:1143ae47-->
::: {.slide title="Trajectoires d'optimisation 2D et grilles d'images ou de cartes thermiques" only="pytorch,jax"}

<!--en:e3a4d4a8-->
[Visualisation spatiale]{.kicker}

<!--en:2f14ccf6-->
- **`show_trace_2d(f, results)` :** évalue `f` sur une grille de lignes de niveau $100 \times 100$ élargie automatiquement avec un rapport d'aspect égal (`set_aspect('equal')`), de sorte que les gradients apparaissent bien orthogonaux aux courbes de niveau.

<!--en:f7f0b5bd-->
- **`show_images` et `show_heatmaps` :** convertit les tenseurs via `d2l.numpy` et verrouille les grilles 4D `(rows, cols, H, W)` sur une **échelle colorimétrique partagée `Normalize(min, max)`** munie d'une barre unique (`cbar=True`).

<!--en:c6e3e1d3-->
::: {.slide title="Représentation de l'incertitude statistique : plot_intervals" only="pytorch"}

<!--en:23d58a44-->
[Barres et bandes de confiance]{.kicker}

<!--en:77b9e6e4-->
- **Contrôle d'encadrement et deux modes (`kind`) :** vérifie $\text{lo} \le \text{mean} \le \text{hi}$ ; affiche des enveloppes translucides `fill_between` (`kind='band'`) ou des barres d'erreur décalées horizontalement en échelle linéaire ou logarithmique (`kind='errorbar'`).

<!--en:c44b361c-->
- **Références et estimateurs secondaires :** prend en charge les lignes horizontales `reference` en tirets, la rotation automatique des étiquettes catégorielles et la superposition de repères `marks`.

<!--en:1b576db0-->
::: {.slide title="Visualisation RL et agrégation multi-graines" only="pytorch,jax"}

<!--en:53350ec9-->
[Utilitaires du chapitre RL]{.kicker}

<!--en:f17039da-->
- **Chaîne multi-graines (`run_seeds` $\to$ `on_grid` $\to$ `plot_curves`) :** exécute $K$ graines indépendantes, interpole les épisodes de longueur variable sur une grille commune de pas avec lissage causal, puis trace la **médiane inter-graines** entourée de l'**écart interquartile (25–75 %)** ou de l'enveloppe **min–max**.

<!--en:6dab85d5-->
- **Distributions et mondes-grilles :** `plot_hist` superpose des histogrammes de rendements cumulés et `show_grid` affiche les cartes de valeur $V(s)$ munies des flèches d'actions gloutonnes $\pi(s)$.

<!--en:160241a2-->
::: {.slide title="Éviter les tempêtes de recompilation XLA en RL sous JAX" only="jax"}

<!--en:9626b84e-->
[Ingénierie JIT sous JAX]{.kicker}

<!--en:2b0f28ac-->
- **Inférence NumPy sans recompilation (`forward_np`) :** sépare une seule fois le `nnx.Module` en `(graph, tree)` et relit directement les feuilles actives `get_raw_value()` à chaque pas.

<!--en:393009bd-->
- **Regroupement par puissances de deux (`_bucket`, `padded`) :** complète par des zéros les lots d'épisodes de taille variable vers $\{64, 128, 256, 512, 1024\}$ avec un `mask` binaire float32, de sorte qu'**au plus 5 noyaux XLA** couvrent toutes les longueurs $1\dots 1{,}024$.

<!--en:0280ddcc-->
::: {.slide title="FeatureCNN : évaluation perceptuelle d'images sur CIFAR-10" only="pytorch,jax"}

<!--en:c4160b29-->
[Évaluation des modèles génératifs]{.kicker}

<!--en:870baa3f-->
- **Jeu de données GPU vérifié (`load_cifar10_arrays`) :** contrôle les empreintes SHA-1, ramène les pixels dans $[-1, 1]$ et place directement CIFAR-10 sur le GPU dans la disposition mémoire propre au framework.

<!--en:331fb100-->
- **Caractéristiques perceptuelles en dimension 128 (`FeatureCNN`) :** redimensionne les entrées en $32 \times 32$ à travers 3 blocs Conv-BN-ReLU-MaxPool ($[32, 64, 128]$) et s'entraîne durant 15 époques avec Adam à cycle unique sur des flux pseudo-aléatoires locaux isolés.

<!--en:f3935fd8-->
::: {.slide title="Gradients de plongement à VJP personnalisé pour petits vocabulaires" only="jax"}

<!--en:7b6efe39-->
[Contention de noyau GPU résolue]{.kicker}

<!--en:2b8f960b-->
- **Le goulet d'étranglement des additions atomiques dispersées :** dans les modèles par octets ou caractères ($V \le 1{,}024$), des milliers de jetons `' '` ou `'e'` entrent en contention atomique sur la même ligne de plongement lors de `backward()`, ralentissant le calcul des gradients d'un facteur $10\text{--}50\times$.

<!--en:02a0f8cf-->
- **VJP personnalisé par produit matriciel dense (`d2l.Embed`) :** pour $V \le 1{,}024$, remplace les additions atomiques par une contraction matricielle dense sur cœurs tensoriels (`einsum`), et rebascule sur `nnx.Embed` dès que $V > 1{,}024$.

<!--en:243bd110-->
::: {.slide title="Cache de données, masquage de séquences et parité historique"}

<!--en:d4ed1d1e-->
[Entrées-sorties et couverture logicielle]{.kicker}

<!--en:bd9e0394-->
- **Cache de jeu de données atomique SHA-1 (`download_extract`) :** écrit les téléchargements par blocs de 1 MB vers `tempfile.mkstemp`, vérifie l'empreinte SHA-1 issue de `DATA_HUB`, bascule de manière atomique via `os.replace` et pose un marqueur `.extracted`.

<!--en:9a0bc8f2-->
- **Masquage et boucles historiques :** `sequence_mask` et `MaskedSoftmaxCELoss` annulent la contribution des jetons de remplissage, tandis que les fonctions historiques (`train_ch6`, `train_seq2seq`) maintiennent la compatibilité des onglets MXNet et TensorFlow.

<!--en:5e0c30b8-->
::: {.slide title="Vérification des acquis : fonctionnement interne des utilitaires d2l" only="jax"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:c15f1f46-->
Vérifier la compréhension des mécanismes systèmes et numériques internes à `d2l` :

<!--en:0c2f1323-->
1. Dans `d2l.ProgressBoard.show()`, pourquoi la méthode teste-t-elle `os.environ.get('D2L_NB_CAPTURE') == '1'` et ignore-t-elle le rendu graphique tant que `final=False` ?

<!--en:7a4580ad-->
2. En apprentissage par renforcement sous JAX, un agent appelle `d2l.padded(states, actions, rewards)` sur trois lots d'épisodes consécutifs de longueurs $n = 19$, $n = 47$ et $n = 58$. Combien de formes distinctes de tableaux complétés sont produites, et pourquoi le `mask` renvoyé doit-il impérativement être transmis à la fonction de perte ?

<!--en:d0f6a0a6-->
3. Pourquoi `d2l.Embed` repasse-t-il du produit matriciel en encodage one-hot vers l'addition dispersée standard de `nnx.Embed` lorsque la taille du vocabulaire dépasse $1{,}024$ ?

<!--en:034be31e-->
::: {.slide title="Vérification des acquis : utilitaires internes de d2l (suite)" only="jax"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:80b52324-->
1. En exécution interactive dans un notebook, `show(final=False)` rafraîchit la figure SVG en direct tous les quelques mini-lots. Lors de la construction automatisée du livre (`D2L_NB_CAPTURE=1`), ignorer ces tracés intermédiaires évite d'invoquer matplotlib des centaines de fois par époque et garantit que la sortie enregistrée ne conserve **qu'une seule figure finale propre par tableau de bord**.

<!--en:b4e1bc19-->
2. **1 seule forme (`size = 64`).** Comme `_bucket(n) = 1 << max(6, (n - 1).bit_length())` arrondit tout $n \in [1, 64]$ à $64$, XLA ne compile le pas de mise à jour **qu'une unique fois**. Le masque binaire `mask` (1 sur les lignes réelles $0 \dots n-1$, 0 sur les lignes de remplissage $n \dots 63$) empêche les lignes factices nulles de fausser la moyenne du lot ou la perte de différence temporelle.

<!--en:3fc327ed-->
3. Matérialiser un tenseur one-hot $\mathbf{O}$ de forme `(B, T, V)` coûte $O(BTV)$ en mémoire et $O(BTVd)$ en FLOPs : négligeable pour $V = 256\text{--}1024$ (là où la contention atomique est maximale), mais prohibitif pour $V = 32{,}000\text{--}128{,}000$ (où les fréquences de jetons sont en outre bien plus dispersées entre les lignes).

<!--en:6d3f6571-->
::: {.slide title="Vérification des acquis : fonctionnement interne des utilitaires d2l" except="jax"}

<!--en:929b7671-3-->
[Vérification des acquis]{.kicker}

<!--en:c15f1f46-2-->
Vérifier la compréhension des mécanismes systèmes et numériques internes à `d2l` :

<!--en:ea8bb0fd-->
Dans `d2l.ProgressBoard.show()`, pourquoi la méthode teste-t-elle `os.environ.get('D2L_NB_CAPTURE') == '1'` et ignore-t-elle le rendu graphique tant que `final=False` ?

<!--en:b09bdd3e-->
**Réponse :** en exécution interactive dans un notebook, `show(final=False)` rafraîchit la figure SVG en direct tous les quelques mini-lots. Lors de la construction automatisée du livre (`D2L_NB_CAPTURE=1`), ignorer ces tracés intermédiaires évite d'invoquer matplotlib des centaines de fois par époque et garantit que la sortie enregistrée ne conserve **qu'une seule figure finale propre par tableau de bord**.

<!--en:9bf3fd5a-->
::: {.slide title="Résumé : utilitaires fondamentaux de la section §{num:sec_utils}"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:14d9315f-->
| Catégorie | Symboles clés (`d2l.*`) | Mécanisme principal d'ingénierie |

<!--en:292e2397-->
| **Introspection** | `HyperParameters.save_hyperparameters` | Inspecte le cadre d'appel `f_back` pour lier les arguments de `__init__` dans `self.hparams` |

<!--en:e830811c-->
| **Tracés et axes** | `plot`, `set_axes`, `set_log_ticks`, `ProgressBoard` | Rendu SVG, graduations log $1,2,5$ sur plages étroites, double axe perte/exactitude, filtrage à la compilation |

<!--en:e3cb32ee-->
| **Spatial et intervalles** | `show_trace_2d`, `show_images`, `show_heatmaps`, `plot_intervals` | Normes de couleurs partagées, grilles de contours adaptatives, barres et bandes d'erreur linéaires ou log |

<!--en:7c6a2c5d-->
| **RL et JIT JAX** | `run_seeds`, `on_grid`, `plot_curves`, `show_grid`, `forward_np`, `padded` | Bandes médiane/IQR multi-graines, flèches de politique sur grille, paliers en puissance de deux pour XLA |

<!--en:c6bbed7a-->
| **Vision et TAL** | `FeatureCNN`, `Embed`, `sequence_mask`, `download_extract` | Caractéristiques perceptuelles CIFAR-10, passe arrière de plongement one-hot `@jax.custom_vjp`, cache atomique SHA-1 |
