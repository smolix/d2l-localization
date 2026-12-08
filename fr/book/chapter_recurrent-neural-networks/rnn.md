<!--en:2e3dfeff-->
# Réseaux de neurones récurrents

<!--en:9010c297-->
Les modèles de langage fondés sur le comptage de la :numref:`sec_language-model` prédisent chaque jeton à partir d'une courte fenêtre de prédécesseurs immédiats. Un modèle trigramme ne dépend que des deux jetons précédents ; tout ce qui figure plus tôt dans le document n'exerce aucune influence sur sa prédiction. Se contenter d'élargir la fenêtre se heurte vite à un mur : une table d'effectifs couvrant 20 jetons BPE devrait suivre $1024^{20} \approx
10^{60}$ contextes, et même un réseau de neurones lisant une fenêtre fixe de $m$ plongements de jetons concaténés :cite:`Bengio.Ducharme.Vincent.ea.2003` reste aveugle à tout jeton situé $m + 1$ pas en arrière tout en voyant son nombre de paramètres croître linéairement avec $m$.

<!--en:c144152d-->
Dans la :numref:`sec_sequence`, nous avons introduit une approche fondamentalement différente : un modèle autorégressif *à variables latentes* qui comprime l'intégralité de l'historique dans un vecteur d'*état caché* $\mathbf{h}_{t-1}$ de taille fixe et prédit le jeton suivant à partir de ce résumé,

<!--en:41496a8b-->
Sous cette récurrence, le coût de calcul par pas demeure constant quelle que soit la longueur atteinte par le préfixe. Un *réseau de neurones récurrent* (RNN) paramètre la fonction de transition $g$ au moyen d'une couche de réseau de neurones dont les poids sont partagés à travers tous les pas de temps :cite:`elman1990finding`. (Notons qu'un *état caché* propagé d'un pas de temps à l'autre diffère d'une *couche cachée* à propagation avant placée entre l'entrée et la sortie au sein d'un même pas.) Dans cette section, nous formulons le modèle de langage à RNN, dressons le bilan de ses paramètres et de son coût de calcul, puis l'implémentons à la fois de zéro et à l'aide des couches de haut niveau des frameworks sur *The Time Machine*.

<!--en:f018dd4c-->
## Réseaux de neurones récurrents à états cachés

<!--en:12c00de7-->
La façon la plus simple de comprendre un RNN consiste à partir d'un MLP à une seule couche cachée (:numref:`sec_mlp`) et à lui ajouter une connexion récurrente. Étant donné un mini-lot de $b$ exemples comportant chacun $d$ caractéristiques, $\mathbf{X} \in \mathbb{R}^{b \times d}$ (nous notons $b$ la taille du lot tout au long de ce chapitre car $n$ désigne l'ordre des $n$-grammes), une couche cachée ordinaire munie d'une fonction d'activation $\phi$ calcule

<!--en:cf3f1e54-->
avec $\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ et $\mathbf{b}_\textrm{h} \in \mathbb{R}^{1 \times h}$, suivie d'une projection de sortie $\mathbf{O} = \mathbf{H} \mathbf{W}_{\textrm{hq}} +
\mathbf{b}_\textrm{q}$ produisant $q$ logits.

<!--en:84910a69-->
Supposons maintenant que nous recevions une séquence d'entrées par mini-lots $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ indexée par le pas de temps $t$. Afin que la représentation cachée garde trace des pas antérieurs, nous réinjectons l'état caché précédent $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ dans la couche par l'intermédiaire d'une matrice de poids récurrents $\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$ :

<!--en:fffc2b34-->
Comme les cinq mêmes tenseurs de paramètres ($\mathbf{W}_{\textrm{xh}}$, $\mathbf{W}_{\textrm{hh}}$, $\mathbf{b}_\textrm{h}$ dans la couche récurrente et $\mathbf{W}_{\textrm{hq}}$, $\mathbf{b}_\textrm{q}$ dans la couche de sortie) sont réutilisés à chaque pas (à partir de $\mathbf{H}_0 = \mathbf{0}$), le nombre de paramètres est totalement indépendant de la longueur de séquence (:numref:`fig_rnn`). Vu sous forme déroulée, un RNN exécuté sur $T$ pas équivaut à un réseau à propagation avant de $T$ couches partageant toutes les mêmes poids.

<!--en:f8fdb8bc-->
![Un RNN muni d'un état caché, déroulé sur trois pas de temps adjacents. Les mêmes poids sont réutilisés à chaque pas.](../img/mdl-rnn-unfolded.svg)

<!--en:fbe99ae0-->
Remarquez que la somme des deux produits matriciels de l':eqref:`rnn_h_with_state` est égale à un unique produit entre les entrées concaténées horizontalement et les poids empilés verticalement :

<!--en:cc9a3656-->
Les bibliothèques conservent néanmoins ces deux produits séparés, car pendant l'entraînement toutes les entrées $\mathbf{X}_1, \ldots, \mathbf{X}_T$ sont connues d'avance, ce qui permet de regrouper par lots le calcul de $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ sur l'ensemble des $T$ pas en dehors de la boucle temporelle séquentielle (exercice :exref:`ex_rnn-input-product`).

<!--en:6077e457-->
Qui plus est, un état récurrent peut résoudre des tâches impossibles pour *n'importe quel* modèle à fenêtre fixe, comme indiquer à chaque pas si le nombre cumulé de uns dans un flux binaire est pair ou impair (parité) : inverser un bit plus ancien que toute fenêtre fixe de taille $m$ inverse la vraie parité tout en laissant les $m$ derniers bits inchangés, alors qu'un état récurrent à deux unités suit la parité sur une longueur arbitraire.

<!--en:b147e31d-->
### Mémoire constante par pas

<!--en:429d7ff0-->
Comme le calcul de $\mathbf{H}_t$ n'exige que $\mathbf{H}_{t-1}$ et $\mathbf{X}_t$, la mémoire comme le coût de calcul par pas demeurent constants quelle que soit la longueur de séquence : avec $h = 128$ unités cachées en `float32`, l'état d'une séquence n'occupe que 512 octets, que le modèle ait lu dix jetons ou un million. Cette empreinte constante constitue simultanément un goulot d'étranglement intrinsèquement *avec perte* : chaque détail retenu du préfixe doit transiter par ces 512 octets, contrairement à l'*attention* (:numref:`chap_attention`), qui conserve des représentations de chaque jeton passé pour un coût croissant avec la longueur de la séquence.

<!--en:4279b8d5-->
### Modèles de langage à RNN et forçage par enseignant

<!--en:3389c387-->
Un modèle de langage à RNN consomme un identifiant de jeton par pas et prédit une distribution sur le jeton suivant parmi l'ensemble des $q = |\mathcal{V}|$ entrées du vocabulaire (:numref:`fig_rnn_train`). Au pas $t$, les $b$ identifiants de jetons du mini-lot extraient leurs lignes correspondantes dans une table de plongements (embeddings) apprise $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ pour former $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ (opération mathématiquement identique à la multiplication d'une matrice d'encodage one-hot de taille $b \times |\mathcal{V}|$ par $\mathbf{E}$, sans matérialiser ni multiplier de zéros). La couche récurrente met à jour $\mathbf{H}_t$, et $\textrm{softmax}(\mathbf{O}_t)$ définit $P(x_{t+1} \mid x_{\leq t})$ dans la factorisation par la règle de la chaîne $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$ (:numref:`sec_language-model`).

<!--en:b0e9b03b-->
![Un modèle de langage à RNN entraîné sous forçage par enseignant sur les jetons BPE de *The Time Machine*. La séquence cible correspond à l'entrée décalée d'un jeton vers l'avant, de sorte que chaque pas apprend à prédire le jeton suivant.](../img/mdl-rnn-lm-shift.svg)

<!--en:203596c9-->
Où résident les paramètres et les opérations en virgule flottante ? Pour notre vocabulaire BPE de $|\mathcal{V}| = 1{,}027$ identifiants (1024 jetons BPE plus trois jetons spéciaux), une dimension du plongement $d = 64$ et une taille cachée $h = 128$ :

<!--en:807410e2-->
| composant | forme | paramètres |

<!--en:9e14a303-->
| table de plongements $\mathbf{E}$ | $1{,}027 \times 64$ | 65 728 |

<!--en:d1984a18-->
| poids d'entrée $\mathbf{W}_\textrm{xh}$ | $64 \times 128$ | 8192 |

<!--en:85ba896f-->
| poids récurrents $\mathbf{W}_\textrm{hh}$ | $128 \times 128$ | 16 384 |

<!--en:2d30135b-->
| biais caché $\mathbf{b}_\textrm{h}$ | $128$ | 128 |

<!--en:ce6928fb-->
| poids de sortie $\mathbf{W}_\textrm{hq}$ | $128 \times 1{,}027$ | 131 456 |

<!--en:6f1afec4-->
| biais de sortie $\mathbf{b}_\textrm{q}$ | $1{,}027$ | 1027 |

<!--en:d15b68cc-->
| total | | 222 915 |

<!--en:0b77848c-->
La couche récurrente ne représente que 24 704 paramètres (11 % du modèle) et $24{,}576$ multiplications-additions par jeton, tandis que les couches de plongement et de sortie indexées sur le vocabulaire concentrent 89 % des paramètres et que la seule projection de sortie coûte $128 \cdot 1{,}027 = 131{,}456$ multiplications-additions.

<!--en:7d5acca7-->
Pendant l'entraînement, l'entrée fournie à chaque pas est le jeton de *vérité terrain* issu du corpus, indépendamment de ce que le modèle a prédit au pas précédent : c'est le régime de *forçage par enseignant* (teacher forcing). Comme toutes les entrées de vérité terrain d'une fenêtre sont connues d'avance, la perte d'entropie croisée de toute la fenêtre (logarithme de la perplexité) s'évalue en une seule passe avant. Lors de la génération, en revanche, chaque jeton échantillonné ou choisi de façon gloutonne est réinjecté comme entrée suivante, exposant la séquence générée à ses propres erreurs tout comme notre prévision sinusoïdale multi-pas dans la :numref:`sec_sequence`.

<!--en:6e98ae08-->
## Un modèle de langage à RNN construit de zéro

<!--en:8dfc2025-->
Nous implémentons à présent de zéro les trois briques de ce modèle de langage : la cellule récurrente, la consultation des plongements et la couche de sortie.

<!--en:a5af1e41-->
### La cellule récurrente

<!--en:d8506adb-->
La classe `RNNScratch` stocke les paramètres de l':eqref:`rnn_h_with_state` avec $\phi = \tanh$. Nous tirons $\mathbf{W}_{\textrm{xh}}$ et $\mathbf{W}_{\textrm{hh}}$ selon $\mathcal{N}(0, \sigma^2)$ avec $\sigma = 0.01$ et initialisons $\mathbf{b}_\textrm{h}$ à zéro. À cette échelle, le rayon spectral de $\mathbf{W}_{\textrm{hh}}$ vaut environ $\sigma\sqrt{h} \approx 0.11$, si bien qu'une cellule non entraînée amortit rapidement son état passé et laisse à l'entraînement le soin de faire croître les poids récurrents là où c'est utile.

<!--en:cc37ae95-->
Chaque matrice de poids reçoit son propre objet d'initialisation. Un initialiseur Keras sans graine fixe renvoie les mêmes valeurs à chaque appel ; partager un même initialiseur ferait donc des premières lignes de $\mathbf{W}_{\textrm{hh}}$ une copie de $\mathbf{W}_{\textrm{xh}}$.

<!--en:5dff0e62-->
La passe avant parcourt le premier axe temporel de `inputs`, de forme (`num_steps`, `batch_size`, `num_inputs`), en initialisant l'état caché à zéro lorsqu'aucun état n'est fourni, et renvoie la liste de tous les états cachés par pas accompagnée de l'état final.

<!--en:243cb09c-->
La version MXNet lit la valeur des paramètres au moyen de `data()`, ici comme dans le modèle de langage ci-dessous.

<!--en:e8fdd30b-->
Lorsque le pas d'entraînement est compilé, la boucle Python est déroulée à raison d'une copie de la cellule par pas de temps, de sorte que le temps de compilation croît avec le nombre de pas. L'implémentation concise présentée en fin de section utilise `nnx.RNN`, qui exécute la cellule sous `jax.lax.scan` et ne la compile qu'une seule fois.

<!--en:90fb5dcf-->
Afin de vérifier les dimensions de la cellule récurrente, exécutons d'abord la passe avant de `RNNScratch` sur un mini-lot factice `X` de forme `(num_steps, batch_size, num_inputs)`.

<!--en:0690ee4a-->
Définissons maintenant une fonction auxiliaire `check_shape` (réutilisée dans les chapitres suivants) pour confirmer que l'empilement de `outputs` produit la forme `(num_steps, batch_size, num_hiddens)` et que `state` a pour forme `(batch_size, num_hiddens)`.

<!--en:6cc5196a-->
### Les couches de plongement et de sortie

<!--en:4bf033dd-->
`RNNLMScratch` encadre une cellule récurrente `rnn` par une table de plongements `E` et une projection de sortie (`W_hq`, `b_q`), complétées par des taux facultatifs de dropout sur les plongements et sur les états cachés. Les lignes de plongement sont initialisées selon la loi normale centrée réduite $\mathcal{N}(0, 1)$ (ce qui correspond à des entrées one-hot d'échelle unitaire) tandis que les poids de sortie utilisent l'échelle $\sigma = 0.01$ avec un biais nul, de sorte qu'un modèle non entraîné produit des logits proches de zéro et une perplexité initiale voisine de $|\mathcal{V}|$. Hériter de `d2l.Classifier` fournit la perte moyenne d'entropie croisée, et redéfinir `validation_step` enregistre directement cette perte afin que son exponentielle donne la perplexité de validation.

<!--en:3dc8aab1-->
Comme le chargeur de données produit des mini-lots de forme (`batch_size`, `num_steps`), `embedding` transpose les identifiants de jetons avant d'indexer `E`, renvoyant un tenseur de forme (`num_steps`, `batch_size`, `num_inputs`) dont le premier axe est le temps.

<!--en:53e82fb3-->
`output_layer` empile les états de chaque pas sous la forme (`batch_size`, `num_steps`, `num_hiddens`) et applique la projection de sortie partagée en un seul produit matriciel par lots, tandis que `forward` enchaîne la consultation des plongements, le dropout, la cellule récurrente et la projection de sortie.

<!--en:5a7fd894-->
Faire passer un mini-lot factice d'indices de jetons de forme `(batch_size, num_steps)` à travers `RNNLMScratch` confirme que le tenseur de logits renvoyé `outputs` possède bien la forme `(batch_size, num_steps, vocab_size)`.

<!--en:603cdb6a-->
## Écrêtage du gradient

<!--en:22d48032-->
Comme un RNN déroulé applique la même matrice jacobienne de transition sur $T$ pas, les gradients peuvent décroître ou croître exponentiellement avec $T$ (:numref:`sec_bptt`). Un pic soudain de gradient déplace les paramètres d'une distance euclidienne $\eta\|\mathbf{g}\|$, dépassant la région locale où l'approximation de Taylor du premier ordre est valide et ruinant des dizaines de mises à jour en un seul pas. Plutôt que de réduire $\eta$ uniformément, l'*écrêtage du gradient* plafonne la norme globale du gradient (calculée conjointement sur tous les paramètres du modèle) à un seuil $\theta$ en projetant $\mathbf{g}$ sur la boule de rayon $\theta$ :

<!--en:39f3c49c-->
Un gradient de norme supérieure à $\theta$ est ramené à la longueur $\theta$ sans changer de direction, tandis qu'un gradient plus court demeure inchangé (:numref:`fig_grad-clipping`).

<!--en:4b7d5c77-->
![L'écrêtage du gradient vu comme projection sur la boule de rayon $\theta$. Le long gradient $\mathbf{g}$ est ramené à la longueur $\theta$ le long de sa propre direction, tandis que le gradient $\mathbf{g}'$ situé à l'intérieur de la boule reste inchangé.](../img/mdl-rnn-grad-clipping.svg)

<!--en:456e09f6-->
Dès que `gradient_clip_val` est strictement positif, `d2l.Trainer` (:numref:`sec_oo-design`) applique l':eqref:`eq_grad_clipping` immédiatement après la rétropropagation et avant le pas de l'optimiseur.

<!--en:3b9ad0e3-->
La méthode ci-dessous rééchelonne sur place le gradient de chaque paramètre.

<!--en:e02a2032-->
La méthode ci-dessous renvoie les gradients (éventuellement rééchelonnés), et le pas d'entraînement compilé les transmet à l'optimiseur.

<!--en:d1945d90-->
L'entraîneur JAX met à jour les paramètres à l'aide d'une transformation optax au sein de son pas d'entraînement compilé ; l'écrêtage y prend donc place également : `prepare_optimizer` convertit `clip_gradients` en une transformation optax et l'enchaîne en amont de l'optimiseur du modèle.

<!--en:e1f67b84-->
## Entraînement et évaluation

<!--en:cfd7668e-->
`d2l.TimeMachine` (:numref:`sec_language-model`) encode les 65 741 jetons BPE du roman et fournit des mini-lots de fenêtres chevauchantes de longueur $T = 32$ : 50 000 pour l'entraînement et 5000 pour la validation, séparées par un intervalle tampon de 32 fenêtres afin qu'aucun jeton de validation n'apparaisse comme cible d'entraînement. Comme chaque fenêtre part de $\mathbf{H}_0 = \mathbf{0}$, la rétropropagation est *tronquée* à 32 pas (:numref:`sec_bptt`).

<!--en:f721ac6e-->
### Un modèle simple et le rôle de l'écrêtage

<!--en:c57174fa-->
Instancions tout d'abord notre modèle de référence à 222 915 paramètres ($d = 64$, $h = 128$, sans dropout) avec un taux d'apprentissage SGD $\eta = 4$.

<!--en:ee526c68-->
Avant le début de l'entraînement, nous enregistrons dans `E_init` une copie NumPy de la matrice initiale aléatoire de plongements `model.E` afin de pouvoir mesurer l'amplitude du déplacement opéré par la SGD.

<!--en:5d567f25-->
Évaluons ensuite la perplexité initiale de validation `ppl_init` du modèle non entraîné, puis entraînons `model` pendant 10 époques avec écrêtage du gradient à `gradient_clip_val=1`.

<!--en:949ad032-->
Prendre l'exponentielle de la perte finale d'entropie croisée en validation `trainer.history['val_loss'][-1]` donne la perplexité de validation `ppl_plain` du modèle de référence entraîné.

<!--en:24a5e874-->
La perplexité initiale de validation se situe au voisinage de $|\mathcal{V}| = 1{,}027$, et après dix époques le modèle avec écrêtage atteint une perplexité de validation comprise entre environ 85 et 100, même si sa perte bondit souvent bien au-dessus de sa valeur de départ au cours de la première époque (tandis que la perplexité d'entraînement descend à moins de la moitié de cette valeur à mesure que les 222 915 paramètres entrent en surapprentissage sur les 50 000 jetons d'entraînement).

<!--en:ec1de8a8-->
Pour comprendre pourquoi l'écrêtage du gradient est indispensable à $\eta = 4$, définissons une fonction auxiliaire `unclipped_model()` qui construit une nouvelle instance de référence dotée exactement de la même architecture et du même taux d'apprentissage.

<!--en:f550ae6b-->
Entraînons maintenant trois instances indépendantes sans graine fixe ni écrêtage du gradient, en enregistrant époque par époque les perplexités de validation de chaque exécution dans `ppl_runs` et en indiquant leurs valeurs maximale et finale.

<!--en:f22ae1c6-->
Tracer sur un axe logarithmique les trois trajectoires sans écrêtage de `ppl_runs` face à la référence écrêtée `ppl_clipped` rend l'instabilité manifeste.

<!--en:0a3bc933-->
Sans écrêtage, les pics de gradient font bondir violemment la perplexité de validation, parfois bien au-delà du niveau non entraîné de 1027 et la plupart des exécutions s'achèvent à plus du double de la perplexité du modèle avec écrêtage. Convertir notre perplexité de validation avec écrêtage en bits par octet (:numref:`subsec_bits-per-byte`) consiste à diviser $\log_2 \textrm{ppl}$ par le nombre moyen d'octets UTF-8 par jeton BPE ($\approx 2.8$) :

<!--en:f07d3772-->
### Les plongements sous SGD et un modèle élargi avec dropout

<!--en:a1eb4ecc-->
Examiner la distance parcourue par chaque ligne de $\mathbf{E}$ au cours des dix époques de SGD met au jour un second goulot d'étranglement. Extrayons d'abord la table de plongements entraînée dans un tableau NumPy `E_final`.

<!--en:1fa5b557-->
Calculer le déplacement euclidien relatif `change` entre `E_final` et `E_init` sur toutes les lignes du vocabulaire révèle à quel point chaque vecteur de jeton a peu bougé.

<!--en:4e7ea808-->
Comme la ligne $i$ ne reçoit un gradient qu'aux positions où apparaît le jeton $i$, et que la perte effectue une moyenne sur l'ensemble des $1{,}024 \times 32 = 32{,}768$ jetons d'un mini-lot, les jetons rares ou de fréquence modérée ne reçoivent que des gradients infimes sous un taux d'apprentissage SGD uniforme, laissant $\mathbf{E}$ presque figée. Bien que des optimiseurs adaptatifs tels qu'Adam (:numref:`sec_adam`) rééchelonnent la taille du pas coordonnée par coordonnée pour déplacer beaucoup plus nettement les plongements (point exploré dans les exercices), nous pouvons aussi y remédier directement au sein de la SGD : élargir les plongements de $d = 64$ à $d = 512$ offre à la matrice d'entrée densément mise à jour $\mathbf{W}_{\textrm{xh}}$ une base aléatoire de caractéristiques bien plus riche, tandis que l'ajout de dropout (0,1 sur les plongements et 0,5 sur les états cachés) freine le surapprentissage.

<!--en:46865f07-->
Nous entraînons ce modèle élargi et régularisé pendant 10 époques avec le même taux d'apprentissage `lr=4` et le même seuil d'écrêtage `gradient_clip_val=1`.

<!--en:58e26265-->
À partir de la perte finale de validation, nous calculons à la fois la perplexité de validation `ppl_scratch` et le taux de compression correspondant en bits par octet.

<!--en:dc7aad2b-->
La perplexité de validation descend de 85–100 jusqu'aux environs de 60, abaissant les bits par octet de 2,3–2,4 à environ 2,1.

<!--en:62e01890-->
### Comparaison avec Kneser-Ney et horizon de contexte effectif

<!--en:a77bfe1a-->
Comment ce taux de 2,1 bits par octet se situe-t-il face au lissage de Kneser-Ney interpolé (:numref:`subsec_kneser-ney`) ? Les $1.9$ bits par octet atteints par le trigramme de Kneser-Ney dans la :numref:`sec_language-model` ne sauraient servir d'étalon : cette valeur avait été mesurée sur un texte mis en minuscules et réduit aux seules lettres et espaces, alors que la présente section modélise le roman brut avec ses majuscules, sa ponctuation et ses retours à la ligne. Nous ajustons donc des $n$-grammes de Kneser-Ney ($n = 2, 3, 4$) sur exactement les mêmes 50 000 jetons BPE d'entraînement et les évaluons sur `val[32:]`, où chaque jeton est évalué en tant que dernière cible de sa fenêtre de validation de 32 jetons.

<!--en:dff26740-->
Pour évaluer notre RNN entraîné sur exactement les mêmes jetons réservés `val[32:]`, nous sélectionnons la tranche `[start:stop]` des fenêtres de validation dont la cible finale recouvre `val[32:]`.

<!--en:576dfbc0-->
L'exécution de `model` en mode évaluation sur `data.X[start:stop]` par lots de 1024 fenêtres rassemble la matrice `logp` des log-probabilités cibles par position sur les 32 pas de la fenêtre.

<!--en:dedd5c8c-->
Le RNN et le trigramme parviennent à une moyenne quasi identique. Font-ils pour autant les mêmes prédictions ? La dernière colonne de `logp` évalue les mêmes jetons `val[32:]` que `lp_kn`, ce qui nous permet de comparer les deux modèles jeton par jeton. Nous évaluons également leur mélange équipondéré $0.5\, P_\textrm{RNN} + 0.5\, P_\textrm{KN}$, façon classique de combiner un modèle de langage neuronal et un modèle par comptage :cite:`Mikolov.Kombrink.Burget.ea.2011`.

<!--en:5cbd35b8-->
Les deux modèles font jeu égal en moyenne, mais pas jeton par jeton. Le RNN attribue une probabilité plus élevée sur environ la moitié des jetons et le trigramme sur l'autre moitié, tandis que leur mélange descend environ 0,06 bit par octet sous le trigramme, devançant chacun de ses deux composants.

<!--en:7b751c7f-->
Un mélange ne pouvant gagner que là où ses composants sont en désaccord, les deux modèles ont appris des propriétés en partie différentes du texte. Voilà qui rend cette égalité plus intrigante encore. Pourquoi un réseau récurrent lisant 32 jetons d'historique aboutit-il au même score d'environ $\approx 2.1$ bits par octet qu'un trigramme de Kneser-Ney qui ne regarde que deux jetons en arrière ? Pour mesurer quelle longueur de contexte le RNN entraîné exploite réellement, nous traçons sa moyenne de bits par octet en validation à chaque position de fenêtre $1, \ldots, 32$ face à la référence du trigramme de Kneser-Ney.

<!--en:4c72dc90-->
La courbe diagnostique explique cette égalité. Presque tout le gain provient du deuxième jeton de contexte, qui abaisse la perte d'environ 0,15 en la faisant passer d'environ 2,3 à environ 2,14 bits par octet. Le troisième jeton n'apporte qu'un ou deux centièmes supplémentaires, puis de la position 4 à la position 32 la courbe reste plate. Bien que l'état caché *puisse* dépendre des 32 jetons lors de la passe avant, le modèle entraîné n'exploite que les deux ou trois derniers.

<!--en:d949a1e6-->
Pourquoi si peu ? Une première explication tient à l'optimisation : le gradient susceptible d'apprendre à la cellule à exploiter un jeton lointain se contracte à chaque pas lors de sa remontée, comme nous le mesurons dans la :numref:`sec_bptt`. La seconde tient aux données : 50 000 jetons d'entraînement ne recèlent peut-être guère d'information apprenable au-delà de deux ou trois positions en arrière. Les modèles de Kneser-Ney affichés ci-dessus plaident en faveur de cette seconde explication. Ajustés par simple comptage, sans aucun gradient susceptible de disparaître, ils saturent pourtant au même endroit : le trigramme améliore le bigramme de 0,15 bit par octet, et le 4-gramme n'améliore le trigramme que de 0,01. Notre expérience ne permet pas de trancher entre ces deux explications. Un test décisif exige un modèle dont les gradients survivent sur de longs décalages, entraîné sur ces mêmes jetons ; c'est précisément ce que construit le :numref:`chap_modern_rnn`.

<!--en:6aa8a5c8-->
## Génération de texte

<!--en:b410e663-->
Une fois entraîné, notre modèle de langage procède à la génération de texte de manière autorégressive via `predict` : il amorce d'abord l'état caché sur les jetons du préfixe fourni par l'utilisateur, puis génère `num_tokens` jetons de suite en réinjectant chaque jeton choisi comme entrée suivante (par argmax glouton lorsque `temperature=0.0`, ou par échantillonnage dans le softmax mis à l'échelle par la température sinon ; voir :numref:`sec_decoding`).

<!--en:d510cc22-->
Testons `model.predict` avec un décodage glouton (`temperature=0.0`) en générant une suite de 50 jetons à partir de l'instruction générative (prompt) `'The Time Traveller'`.

<!--en:d85ce0df-->
Comme le décodage glouton est déterministe, dès que l'état caché repasse par une tournure récente, il boucle indéfiniment sur ce cycle : c'est un mode de défaillance que nous étudions et corrigeons à la :numref:`sec_decoding`.

<!--en:d52bb9d8-->
## Implémentation concise

<!--en:682f888a-->
Les couches récurrentes fournies par les frameworks fusionnent le pas récurrent et la boucle temporelle au sein de noyaux bas niveau optimisés. Le module `RNN` ci-dessous reprend l'interface et l'initialisation de `RNNScratch`, et `RNNLM` hérite de `RNNLMScratch` en y substituant des couches intégrées de plongement et de projection linéaire.

<!--en:609d0f40-->
La couche récurrente de Gluon conserve deux vecteurs de biais, l'un pour le terme d'entrée et l'autre pour le terme récurrent. Leur somme joue le rôle de $\mathbf{b}_\textrm{h}$, et tous deux sont initialisés à zéro. L'activation par défaut de Gluon étant la ReLU, nous spécifions tanh.

<!--en:ad602df2-->
`nn.RNN` conserve deux vecteurs de biais, l'un pour le terme d'entrée et l'autre pour le terme récurrent. Leur somme joue le rôle de $\mathbf{b}_\textrm{h}$, et tous deux sont initialisés à zéro.

<!--en:db30b25a-->
`SimpleRNN` attend des entrées avec la dimension de lot en premier ; `forward` effectue donc une transposition à l'entrée et à la sortie. Comme dans `RNNScratch`, chaque matrice de poids reçoit son propre objet d'initialisation.

<!--en:33109d39-->
Flax NNX fournit `SimpleCell` pour représenter une cellule récurrente élémentaire. Elle consomme un seul pas de temps ainsi qu'un état caché explicite, et `nnx.RNN` la déploie par balayage sur la séquence d'entrée. La projection d'entrée de la cellule porte le biais tandis que sa projection récurrente n'en a pas, de sorte que la cellule ne possède qu'un seul vecteur de biais, tout comme `RNNScratch`.

<!--en:2a748ce1-->
Par défaut, `nn.Embedding` tire ses lignes selon $\mathcal{N}(0, 1)$ ; les poids de `nn.Linear` sont quant à eux initialisés explicitement.

<!--en:0cf1b81e-->
Pour vérifier notre implémentation de haut niveau, nous instancions `RNN` et `RNNLM` avec les mêmes hyperparamètres ($d = 512$, $h = 128$ et du dropout).

<!--en:814872c1-->
Entraînons maintenant `RNNLM` pendant 10 époques avec `gradient_clip_val=1`, ce qui exécute le noyau récurrent fusionné en une fraction du temps réel de l'implémentation de zéro.

<!--en:c5c17e00-->
Enfin, nous affichons la perplexité de validation `ppl_concise` du modèle concis ainsi qu'une suite gloutonne de 30 jetons à partir de `'The Time Traveller'`.

<!--en:30ac03ff-->
## Résumé

<!--en:3a785703-->
Un réseau de neurones récurrent met à jour un état caché de taille fixe à partir de l'entrée courante et de l'état précédent à l'aide de poids partagés sur tous les pas de temps, atteignant un coût mémoire et de calcul constant par pas au prix de la compression de l'historique dans un vecteur d'état avec perte. Un modèle de langage à RNN associe une table de plongement, une cellule récurrente $\tanh$ et une projection de sortie de la taille du vocabulaire (où résident 89 % des paramètres de notre modèle de référence), le tout entraîné par forçage par enseignant afin de minimiser l'entropie croisée par jeton. L'écrêtage du gradient global (:eqref:`eq_grad_clipping`) empêche les pics d'explosion du gradient de faire dérailler l'entraînement à des taux d'apprentissage élevés. Sur *The Time Machine*, un plongement plus large combiné au dropout amène le RNN entraîné par la SGD à $\approx 2.1$ bits par octet, faisant jeu égal avec un trigramme de Kneser-Ney interpolé : le RNN élémentaire entraîné n'exploite en pratique que les deux ou trois derniers jetons de contexte. La :numref:`sec_bptt` mesure jusqu'où portent ses gradients.

<!--en:2294243a-->
## Exercices

<!--en:fe189bae-->
1. **Séparation du produit d'entrée.** Soient $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ et $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ l'entrée et l'état dans l':eqref:`rnn_h_with_state`.
    1. Lors de l'entraînement, les entrées $\mathbf{X}_1, \ldots, \mathbf{X}_T$ d'une fenêtre sont toutes connues avant le calcul du premier pas de temps. Lequel des deux produits $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ et $\mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}$ peut être calculé pour l'ensemble des $T$ pas en une seule multiplication matricielle, et quelles sont les formes de ses facteurs ? Lequel doit rester à l'intérieur de la boucle séquentielle sur les pas de temps, et pourquoi ?
    1. Comparez la quantité de calcul par pas restant dans la boucle à celle de la forme concaténée $[\mathbf{X}_t, \mathbf{H}_{t-1}]$. Lors de la génération, l'entrée au pas $t$ est le jeton généré au pas $t-1$. L'avantage de la forme séparée subsiste-t-il dans ce cas ?
   :exlabel:`ex_rnn-input-product`

<!--en:f74cda98-->
1. **Biais d'exposition.** Le forçage par enseignant (:numref:`subsec_teacher-forcing`) conditionne chaque pas d'entraînement sur le préfixe réel, tandis que la génération conditionne chaque pas sur les sorties antérieures du modèle lui-même. Le décalage qui en résulte est appelé *biais d'exposition* :cite:`Ranzato.Chopra.Auli.ea.2016`.
    1. Supposons que la génération échantillonne chaque jeton selon la loi du jeton suivant prédite par le modèle, et que le modèle attribue une probabilité $1 - \epsilon$ au bon jeton suivant chaque fois que son préfixe est exact. Quelle est la probabilité que $T$ jetons générés ne contiennent aucune erreur ? Évaluez-la pour $\epsilon = 0.01$ et $T = 100$.
    1. L'*échantillonnage programmé* :cite:`Bengio.Vinyals.Jaitly.ea.2015` expose le modèle à ses propres sorties pendant l'entraînement : à chaque pas, avec une certaine probabilité, l'entrée est un jeton échantillonné à partir de la prédiction du modèle au pas précédent au lieu du jeton réel. À quelle propriété du forçage par enseignant exploitée dans la :numref:`subsec_teacher-forcing` renonce-t-on ainsi, et comment cela modifie-t-il le calcul sur une fenêtre d'entraînement ?

<!--en:33a7f09f-->
1. **Une fenêtre au sein d'une récurrence.** Le $n$-gramme neuronal lit une fenêtre fixe composée des $m$ derniers plongements d'entrée. Prenez pour $\phi$ l'identité et $\mathbf{b}_\textrm{h} = \mathbf{0}$ dans l':eqref:`rnn_h_with_state`, et donnez à l'état $h = md$ unités.
    1. Choisissez $\mathbf{W}_{\textrm{xh}}$ et $\mathbf{W}_{\textrm{hh}}$ de sorte qu'en partant de $\mathbf{H}_0 = \mathbf{0}$, l'état soit la concaténation $\mathbf{H}_t = [\mathbf{X}_t, \mathbf{X}_{t-1}, \ldots, \mathbf{X}_{t-m+1}]$ pour tout $t \geq m$.
    1. Montrez que $\mathbf{W}_{\textrm{hh}}^m = \mathbf{0}$, et expliquez pourquoi cela signifie qu'aucune entrée antérieure de plus de $m$ pas n'affecte $\mathbf{H}_t$.
    1. Pour $d = 256$ et $m = 20$, de combien d'unités d'état cette construction a-t-elle besoin ? Expliquez ce qu'un RNN dont l'état ne compte que 256 unités doit faire au lieu de mémoriser toute la fenêtre.

<!--en:39513a7a-->
1. [code] **Extraction de plongements sous forme de produit.** Soit $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ une table de plongement, et soit $\mathbf{x}$ le vecteur des identifiants d'un mini-lot de $b$ jetons.
    1. Calculez les entrées d'une part en sélectionnant les lignes de $\mathbf{E}$ indexées par $\mathbf{x}$, et d'autre part comme le produit de la matrice one-hot de taille $b \times |\mathcal{V}|$ associée à $\mathbf{x}$ par $\mathbf{E}$, puis vérifiez que les deux résultats coïncident. Chronométrez les deux méthodes pour $|\mathcal{V}| \in \{10^3, 10^4, 10^5\}$ avec $d = b = 256$, et précisez comment le temps d'exécution de chacune croît avec $|\mathcal{V}|$.
    1. Différentiez la somme de tous les éléments des lignes sélectionnées par rapport à $\mathbf{E}$ par différentiation automatique. Quelles lignes du gradient sont non nulles, et que contient une ligne lorsque son jeton apparaît plusieurs fois dans le mini-lot ? Pour $|\mathcal{V}| = 10^4$ et $b = 256$ identifiants tirés uniformément au hasard, estimez la fraction des lignes qui reçoivent un gradient non nul.

<!--en:4d502de9-->
1. **Parité au-delà de toute fenêtre.** ● Soit $x_1, x_2, \ldots$ une séquence de bits, et soit la sortie souhaitée au pas $t$ la parité de $x_1 + \cdots + x_t$.
    1. Montrez qu'aucun modèle ne lisant que les $m$ dernières entrées ne peut produire la sortie exacte à chaque pas d'une séquence de longueur supérieure à $m$, quel que soit l'entier fini $m$.
    1. Soit $\phi$ une fonction d'activation à seuil. Construisez un RNN de la forme de l':eqref:`rnn_h_with_state` doté de deux unités cachées dont la sortie est égale à la parité à chaque pas, quelle que soit la longueur de la séquence. Donnez les poids et montrez qu'une seule unité cachée ne suffit pas.
    1. Combien de bits d'information sur $x_1, \ldots, x_t$ l'état caché doit-il conserver pour que les sorties à tous les pas ultérieurs soient exactes ? Reliez ce constat à la description de l'état comme résumé de taille fixe avec perte à la :numref:`subsec_rnn-constant-memory`.

<!--en:b449ffe5-->
1. [code] **Étude d'ablation sur l'écrêtage du gradient.** `d2l.Trainer` applique la projection de l':eqref:`eq_grad_clipping` dès que `gradient_clip_val` est strictement positif.
    1. Enregistrez la norme du gradient avant écrêtage à chaque mise à jour de la première époque et tracez-la. À quelle fréquence l'écrêtage intervient-il, et à quels moments ?
    1. La plupart des exécutions sans écrêtage de cette section ont divergé à `lr=4`. Divisez le taux d'apprentissage par deux jusqu'à ce que trois exécutions consécutives sans écrêtage s'entraînent sans saut brusque de la perplexité de validation. Comment leur perplexité de validation au bout de dix époques se compare-t-elle à celle de l'exécution avec écrêtage à `lr=4` ? Que rend donc possible l'écrêtage ?
    1. Remplacez $\tanh$ par ReLU dans `RNNScratch` et relancez l'entraînement, avec et sans écrêtage. L'écrêtage est-il toujours nécessaire ? Expliquez la différence par rapport à la cellule $\tanh$ en termes de domaine de valeurs de l'état caché.

<!--en:cc145ae6-->
1. [code] **Historique exploitable.** Chaque fenêtre d'entraînement part d'un état nul, si bien que le modèle n'est jamais entraîné à exploiter plus de `num_steps` jetons de contexte, et la perte par position a montré qu'il en utilise bien moins. `predict`, en revanche, propage l'état sur tout le préfixe et sur chaque jeton généré. Évaluez le modèle entraîné sur 512 jetons de validation consécutifs de deux manières : en réinitialisant l'état à zéro tous les 32 jetons comme à l'entraînement, et en propageant l'état sur l'ensemble des 512 jetons. Comparez l'entropie croisée moyenne dans les deux cas. La propagation de l'état aide-t-elle, nuit-elle ou ne change-t-elle rien, et qu'indique ce résultat quant aux états atteints par le modèle au-delà de son horizon d'entraînement ?

<!--en:afee1e6d-->
1. [code] **Adam.** Entraînez le modèle à plongement élargi avec l'optimiseur Adam de la :numref:`sec_adam` au lieu de la SGD : créez une sous-classe de `RNNLMScratch`, redéfinissez `configure_optimizers` pour renvoyer Adam avec un taux d'apprentissage de 0,003 et conservez le seuil d'écrêtage à 1.
    1. Avec `emb_dropout=0.2`, évaluez les jetons `val[32:]` comme dans la comparaison ci-dessus, et comparez le nombre de bits par octet obtenu à celui du modèle entraîné par la SGD, du trigramme et du 4-gramme de Kneser-Ney, ainsi que du mélange entre le RNN et le trigramme pour $\lambda = 0.5$.
    1. Enregistrez la perte de validation après chaque époque, avec `emb_dropout=0.1` puis avec 0,2. À quelle époque est-elle minimale, et que se passe-t-il ensuite ?
    1. Mesurez à nouveau le déplacement des lignes de la table de plongement au cours de l'entraînement. Pourquoi Adam les déplace-t-il davantage que la SGD ?

<!--en:03c85530-->
1. [code] **Taille du vocabulaire et bits par octet.** ● Réentraînez le modèle à plongement élargi pour des tailles `vocab_size` de 512, 1,024, 2,048, et 4096 dans `d2l.TimeMachine`. Le nombre de fenêtres dépend de la taille du vocabulaire ; découpez donc le corpus selon une proportion fixe : construisez chaque jeu de données une première fois pour relever `n = len(data.X)`, puis reconstruisez-le avec `num_train=int(0.8 * n)` et `num_val=n - int(0.8 * n)`. (Modifier `data.num_train` après coup sauterait l'étape qui exclut les jetons de validation des cibles d'entraînement.) Chaque modèle s'entraîne ainsi et est validé sur approximativement la même portion de texte. Leurs perplexités par jeton n'étant pas comparables, comparez-les en bits par octet.
    1. Quelle taille de vocabulaire donne le plus faible nombre de bits par octet ?
    1. Comment le nombre de paramètres de la table de plongement et de la couche de sortie, ainsi que la longueur du corpus en jetons, évoluent-ils avec la taille du vocabulaire ? Lequel de ces effets explique le mieux la tendance mesurée ?

<!--en:3b35e499-->
1. [code] **Généralisation d'un livre à l'autre.** ● Créez une sous-classe de `d2l.TimeMachine` et redéfinissez `_download` pour renvoyer le texte d'un autre roman de H. G. Wells, tel que *The War of the Worlds* (livre numérique 36 du projet Gutenberg). Entraînez-y le segmenteur et le modèle.
    1. Évaluez le modèle sur une portion mise de côté de son propre roman ainsi que sur *The Time Machine*, en encodant les deux textes avec le segmenteur du nouveau roman. Indiquez la perplexité et le nombre de bits par octet dans les deux cas.
    1. Notez $s = \log_2(\textrm{ppl})$ la surprise par jeton et $b$ le nombre d'octets par jeton d'un texte évalué, de sorte que le nombre de bits par octet vaut $s / b$. Le rapport du nombre de bits par octet sur *The Time Machine* (TM) au nombre de bits par octet sur le texte mis de côté du nouveau roman (own) se factorise sous la forme
       $$\frac{s_\textrm{TM}}{s_\textrm{own}} \cdot \frac{b_\textrm{own}}{b_\textrm{TM}}.$$
       Le premier facteur reflète les prédictions du modèle et le second la compression du segmenteur. Mesurez ces deux facteurs. Lequel s'écarte le plus de un ?

<!--en:f1f28c08-->
[Discussions](https://d2l.discourse.group/t/336)

<!--en:f55f9823-->
[Discussions](https://d2l.discourse.group/t/486)

<!--en:a25c74e6-->
[Discussions](https://d2l.discourse.group/t/1052)

<!--en:63d2c5d7-->
[Discussions](https://d2l.discourse.group/t/18014)

<!--en:6096a66f-->
Réseaux de neurones récurrents<br>**récurrence de l'état caché · partage des poids · mémoire constante · forçage par enseignant · écrêtage du gradient · comparaison avec Kneser-Ney · API des frameworks**

<!--en:c90cea75-->
::: {.slide title="Pourquoi les modèles neuronaux à fenêtre fixe butent sur un mur d'horizon"}

<!--en:726403da-->
[Motivation et état autorégressif latent]{.kicker}

<!--en:9ad13ba0-->
- **Croissance linéaire des paramètres et coupure stricte :** concaténer $m$ plongements de largeur $d$ ajoute $d \times h$ poids par décalage ($+8{,}192$ pour $d=64, h=128$) tout en restant aveugle au jeton $t - m - 1$.

<!--en:a79209c3-->
- **État récurrent à poids partagés :** un **RNN** comprime le préfixe dans un vecteur de taille fixe $\mathbf{h}_t \in \mathbb{R}^h$ mis à jour avec des poids partagés à chaque pas, maintenant en $O(1)$ le nombre de paramètres et le calcul par pas à toute longueur $T$.

<!--en:1a8e05db-->
::: {.slide title="D'une couche cachée de MLP à un état récurrent"}

<!--en:bac143a7-->
[Formulation de la couche récurrente]{.kicker}

<!--en:6cfe2fa3-->
- **Conventions par mini-lots :** taille du lot $b$, largeur de plongement $d$, taille de l'état caché $h$, taille du vocabulaire $q = |\mathcal{V}|$ et non-linéarité $\phi = \tanh$.

<!--en:53298d65-->
- **Cinq tenseurs de paramètres partagés :** $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}}, \mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ sont réutilisés à chaque pas de temps à partir de $\mathbf{H}_0 = \mathbf{0}$.

<!--en:c1c8cb39-->
::: {.slide title="Dérouler un RNN dans le temps avec partage des poids"}

<!--en:73cb4c60-->
[Déroulement temporel et persistance de l'état]{.kicker}

<!--en:6b010e92-->
Déroulé sur $T$ pas de temps, un RNN équivaut à un réseau profond à propagation avant de $T$ couches partageant toutes des poids identiques $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}})$ :

<!--en:4cdc5a39-->
- **Trace impulsionnelle scalaire 1D :** soit $h_t = \tanh(x_t + 0.5\,h_{t-1})$ avec $h_0 = 0$ et l'impulsion $(x_1, x_2, x_3) = (1, 0, 0)$ :
  - Pas $t = 1$ : $h_1 = \tanh(1 + 0) = 0.76$ ;
  - Pas $t = 2$ : $h_2 = \tanh(0 + 0.5 \times 0.76) = 0.36$ ;
  - Pas $t = 3$ : $h_3 = \tanh(0 + 0.5 \times 0.36) = 0.18$.

<!--en:ab60d366-->
- **Persistance de la mémoire récurrente :** même une fois l'entrée revenue à $0$, l'impulsion initiale persiste au fil du temps, en décroissant à un rythme gouverné par $\mathbf{W}_{\textrm{hh}}$.

<!--en:49847cd2-->
::: {.slide title="Entrées concaténées ou projections d'entrée groupées par lots"}

<!--en:951915fb-->
[Algèbre linéaire et optimisation système]{.kicker}

<!--en:63e0fdcd-->
- **Pourquoi séparer les deux produits :** lors de l'entraînement sous forçage par enseignant, les $T$ entrées de la fenêtre $\mathbf{X}_1, \ldots, \mathbf{X}_T$ sont toutes connues d'avance.

<!--en:9f36cd84-->
- **Extraire $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ hors de la boucle :** les frameworks regroupent les $T$ projections d'entrée en une unique GEMM GPU de taille $(Tb \times d) \times (d \times h)$, ne laissant que $\mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$ dans la boucle séquentielle sur $t$.

<!--en:d3a520fb-->
::: {.slide title="Pouvoir d'expression et goulot d'étranglement de l'état de 512 octets"}

<!--en:777f701a-->
[Puissance théorique et goulot d'étranglement système]{.kicker}

<!--en:9f931c92-->
Remplacer une fenêtre finie par un état caché récursif instaure un compromis fondamental entre **portée d'horizon non bornée** et **capacité finie de l'état** :

<!--en:3843e6a1-->
- **Tâches impossibles pour toute fenêtre finie $m$ (parité) :** soit un modèle devant indiquer à chaque pas $t$ si la somme cumulée de bits $x_1 + \cdots + x_t$ est paire ou impaire. Inverser le bit $x_{t-m}$ inverse la vraie parité au pas $t$ sans modifier les $m$ derniers bits $(x_{t-m+1}, \ldots, x_t)$, de sorte que *tout* modèle à fenêtre $m$ échoue sur les séquences de longueur $T > m$. Un RNN à seuil à 2 unités résout la parité pour tout $T$.

<!--en:3e085b58-->
- **Empreinte mémoire constante de 512 octets :** comme $\mathbf{H}_t$ ne dépend que de $(\mathbf{H}_{t-1}, \mathbf{X}_t)$, les activations plus anciennes peuvent être libérées à l'inférence. Avec $h = 128$ unités `float32`, l'état complet d'une séquence occupe **$128 \times 4 = 512$ octets**, que le préfixe compte 10 jetons ou $10^6$ jetons.

<!--en:a36e095e-->
- **Le goulot de compression avec perte :** chaque détail retenu de tout le passé doit tenir dans ces 512 octets ; inscrire une nouvelle information écrase inévitablement des dimensions d'état plus anciennes (contrairement à l'attention, dont le cache KV croît en $O(T)$).

<!--en:932be8f3-->
::: {.slide title="Architecture d'un modèle de langage à RNN et forçage par enseignant"}

<!--en:0f5dca6b-->
[Pipeline complet du modèle de langage]{.kicker}

<!--en:46e1b6a8-->
Un modèle de langage à RNN encadre la cellule récurrente entre une table de plongements d'entrée $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ et une couche de sortie à la taille du vocabulaire $(\mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ :

<!--en:7b93c8b3-->
- **Pipeline de la passe avant pas à pas :**
  1. **Consultation des plongements :** les identifiants de jetons $\mathbf{x}_t \in \{0, \ldots, |\mathcal{V}|-1\}^b$ sélectionnent les lignes $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] \in \mathbb{R}^{b \times d}$ (équivalent au produit one-hot $\textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ en $O(1)$ sans multiplier de zéros).
  2. **Mise à jour de l'état récurrent :** $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}) \in \mathbb{R}^{b \times h}$.
  3. **Distribution du jeton suivant :** $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}) \in \mathbb{R}^{b \times |\mathcal{V}|}$.

<!--en:517d60a2-->
- **Forçage par enseignant :** pendant l'entraînement, le pas $t$ reçoit toujours le **jeton de vérité terrain** $x_t$ issu du corpus, ce qui permet d'évaluer en une seule passe les $T$ pertes d'entropie croisée d'une fenêtre.

<!--en:31bbf4e0-->
::: {.slide title="Où se concentrent réellement les paramètres et les FLOP ?"}

<!--en:e96758c3-->
[Bilan des paramètres et du calcul]{.kicker}

<!--en:19362e71-->
- **Modèle de référence ($|\mathcal{V}| = 1{,}027, d = 64, h = 128$) :** total de $222{,}915$ paramètres et $156{,}032$ multiplications-additions (MAC) par jeton.

<!--en:6698858e-->
- **La cellule récurrente est minuscule ($11.1\%$ des paramètres) :** $\mathbf{W}_{\textrm{xh}}$ ($8{,}192$) et $\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}$ ($16{,}512$) ne représentent que $24{,}704$ paramètres et $15.8\%$ du calcul.

<!--en:7e7dfc01-->
- **Les couches liées au vocabulaire dominent ($88.9\%$ des paramètres) :** la table de plongements $\mathbf{E}$ ($65{,}728$ paramètres, indexation en $O(1)$) et la projection de sortie $\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$ ($132{,}483$ paramètres, $84.2\%$ des FLOP) absorbent l'essentiel du budget.

<!--en:ffed11ca-->
::: {.slide title="Implémenter la cellule récurrente de zéro"}

<!--en:c8bf2621-->
[Implémentation de zéro]{.kicker}

<!--en:9115e713-->
`RNNScratch` initialise $\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}} \sim \mathcal{N}(0, \sigma^2)$ avec $\sigma = 0.01$ (de sorte que le rayon spectral initial $\rho(\mathbf{W}_{\textrm{hh}}) \approx \sigma\sqrt{h} \approx 0.11$ assure une décroissance initiale stable) et parcourt le premier axe temporel de `inputs` de forme `(num_steps, batch_size, num_inputs)` :

<!--en:70f8ce36-->
::: {.slide title="Implémenter la cellule récurrente de zéro (suite)"}

<!--en:c8bf2621-2-->
[Implémentation de zéro]{.kicker}

<!--en:e10119c5-->
::: {.slide title="Consultation des plongements et projection de sortie par lots"}

<!--en:e1ca47f7-->
[Module englobant du modèle de langage de zéro]{.kicker}

<!--en:d7067204-->
`RNNLMScratch` transpose les identifiants de jetons `X` de `(b, T)` vers un axe temporel premier `(T, b)` avant d'indexer `self.E` ($\mathcal{N}(0, 1)$), exécute `self.rnn` et projette tous les états cachés empilés `(b, T, h)` en logits `(b, T, |V|)` au moyen d'un unique produit matriciel par lots :

<!--en:21d77543-->
::: {.slide title="Consultation des plongements et projection de sortie par lots (suite)"}

<!--en:e1ca47f7-2-->
[Module englobant du modèle de langage de zéro]{.kicker}

<!--en:c9f625f4-->
**Vérification de cohérence de la perplexité initiale :** comme $\mathbf{W}_{\textrm{hq}} \sim \mathcal{N}(0, 0.01^2)$ et $\mathbf{b}_{\textrm{q}} = \mathbf{0}$, un modèle non entraîné produit des logits quasi nuls, soit des probabilités uniformes $1/|\mathcal{V}|$, une entropie croisée de $\approx \log(1{,}027) = 6.93$ nats et une perplexité initiale de $\approx 1{,}027$.

<!--en:0b186194-->
::: {.slide title="L'écrêtage global de la norme du gradient stabilise les mises à jour"}

<!--en:757b4dd3-->
[Garde-fou d'optimisation]{.kicker}

<!--en:2d773ca4-->
- **Projection radiale sur une boule :** plafonne la norme euclidienne globale du gradient $\|\mathbf{g}\|$ à $\theta$ sans déformer la direction de mise à jour, empêchant les rares pics jacobiens de catapulter les poids hors du bassin d'attraction.

<!--en:5aa28271-->
::: {.slide title="Entraîner le RNN de référence simple avec écrêtage"}

<!--en:8bdc3a27-->
[Entraînement de référence et évaluation en bits par octet]{.kicker}

<!--en:1acf68fb-->
Entraînement du modèle de référence à 222 915 paramètres ($d = 64, h = 128$, sans dropout) sur $50{,}000$ fenêtres chevauchantes de 32 jetons (`batch_size = 1024`) pendant 10 époques de SGD à $\eta = 4$ avec écrêtage global du gradient à $\theta = 1$ :

<!--en:0f733eff-->
- **États tronqués par fenêtre :** chaque fenêtre de 32 jetons initialise $\mathbf{H}_0 = \mathbf{0}$, plafonnant la rétropropagation à 32 pas.

<!--en:16056a85-->
- **Convergence :** la perplexité de validation descend de $1{,}027$ à environ $85$–$100$ après une première époque agitée ; une perplexité de $95$ correspond à $\log_2(95) / 2.78 \approx 2.36$ bits par octet (tandis que la perte d'entraînement baisse plus vite lorsque les 223k paramètres surapprennent les 50k jetons).

<!--en:dd764c09-->
::: {.slide title="Ablation : instabilité catastrophique sans écrêtage"}

<!--en:041e3e39-->
[Pourquoi l'écrêtage du gradient est indispensable]{.kicker}

<!--en:fcd810ea-->
Pour isoler l'effet de l'écrêtage du gradient, entraînement de trois nouvelles instances sans écrêtage d'exactement le même modèle à $\eta = 4$ et tracé de leurs trajectoires de perplexité de validation face à la référence écrêtée :

<!--en:7da81cf4-->
- **Pics violents :** sans écrêtage à $\theta = 1$, les pas de gradient explosifs projettent les paramètres hors du bassin, faisant parfois bondir la perplexité de validation bien au-delà du niveau non entraîné de $1{,}027$.

<!--en:da3e44c7-->
- **Convergence finale peu fiable :** la plupart des exécutions sans écrêtage à $\eta = 4$ terminent à plus du double de la perplexité du modèle écrêté.

<!--en:0d4aa0ef-->
::: {.slide title="Pourquoi les lignes creuses de plongements bougent à peine sous SGD"}

<!--en:d4759d1a-->
[Diagnostic du goulot des plongements sous SGD]{.kicker}

<!--en:03bb7cbf-->
Mesurer la distance euclidienne relative $\|\mathbf{E}_{i,\textrm{final}} - \mathbf{E}_{i,\textrm{init}}\| / \|\mathbf{E}_{i,\textrm{init}}\|$ sur les 1027 lignes de $\mathbf{E}$ après 10 époques de SGD révèle un goulot d'étranglement frappant de l'optimisation :

<!--en:988550c2-->
- **Accumulation creuse contre accumulation dense du gradient :** les poids denses $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{W}_{\textrm{hq}})$ accumulent les contributions de gradient des $b \times T = 1{,}024 \times 32 = 32{,}768$ positions de jetons d'un mini-lot, tandis que la ligne de plongement $\mathbf{E}_i$ ne reçoit un gradient *que* des rares positions où apparaît le jeton $i$.

<!--en:2d97b70a-->
- **Pourquoi la SGD à pas uniforme stagne sur $\mathbf{E}$ :** la division par $32{,}768$ ne laisse aux lignes de jetons rares ou de fréquence moyenne que des mises à jour minuscules (une ligne se déplace en moyenne d'environ $4\%$ de sa norme en 10 époques), de sorte que $\mathbf{E}$ agit essentiellement comme une projection aléatoire figée (des optimiseurs adaptatifs tels qu'Adam rééchelonnent la variance par coordonnée pour déplacer rapidement $\mathbf{E}$).

<!--en:f86eaf3c-->
- **Remède sous SGD :** élargir la base aléatoire de plongements de $d = 64 \to 512$ afin d'offrir à $\mathbf{W}_{\textrm{xh}}$ des caractéristiques $8\times$ plus riches à lire, et ajouter du dropout (`emb_dropout = 0.1`, `dropout = 0.5`) pour contenir le surapprentissage.

<!--en:fdbb9a50-->
::: {.slide title="Plongements élargis et dropout atteignent environ 2,1 bits/octet"}

<!--en:7263ceb7-->
[Modèle élargi régularisé]{.kicker}

<!--en:56062106-->
L'entraînement de `RNNLMScratch` avec $d = 512$, $h = 128$, `emb_dropout = 0.1` et `dropout = 0.5` ($740{,}355$ paramètres) selon exactement le même protocole SGD ($\eta = 4, \theta = 1$, 10 époques) réduit d'un tiers la perplexité de validation :

<!--en:8b74c607-->
- **Surapprentissage maîtrisé :** contrairement à la référence non régularisée en $d = 64$, le dropout maintient les courbes d'entraînement et de validation proches : après 10 époques, l'écart entre pertes n'est que d'environ $0.3$ nat au lieu d'environ $1$.

<!--en:6a0ce83a-->
- **Gain en validation :** la perplexité de validation passe de $85\text{--}100$ à $\sim 60$, abaissant les bits par octet de $2.3\text{--}2.4$ à $\mathbf{\approx 2.1\text{ bpb}}$.

<!--en:f5b49679-->
::: {.slide title="Évaluer le RNN face aux n-grammes de Kneser-Ney"}

<!--en:eb709ea0-->
[Références neuronales et par comptage classique]{.kicker}

<!--en:7cd6c4d9-->
Comment le RNN entraîné ($\approx 2.1$ bpb) se compare-t-il aux $n$-grammes de Kneser-Ney interpolés ($n = 2, 3, 4$) entraînés sur exactement les mêmes 50 000 jetons BPE et évalués sur `val[32:]` ?

<!--en:9bbd125c-->
- **Quasi-égalité à $\approx 2.1$ bpb :** le RNN à fenêtre de 32 jetons atterrit juste au niveau du trigramme ($2.09$ bpb) et du 4-gramme ($2.08$ bpb) de Kneser-Ney qui ne regardent que 2 ou 3 jetons en arrière.

<!--en:869ade2a-->
- **Erreurs complémentaires (Mikolov et al., 2011) :** même à score global quasi égal, le RNN (représentations sémantiques continues) et Kneser-Ney (spécificité lexicale exacte) se surpassent mutuellement sur $\approx 50\%$ des jetons de validation ; un mélange $50/50$, $0.5\,P_{\textrm{RNN}} + 0.5\,P_{\textrm{KN}}$, améliore le trigramme seul de $\approx 0.06$ bpb.

<!--en:3429193f-->
::: {.slide title="Diagnostiquer l'horizon de contexte effectif du RNN"}

<!--en:73a61aa9-->
[Pourquoi le RNN fait jeu égal avec le trigramme]{.kicker}

<!--en:e5c35f8b-->
Pour découvrir pourquoi un réseau récurrent recevant 32 jetons d'historique n'a pas distancé un 3-gramme, tracé des bits par octet de validation séparément à chaque position de fenêtre $k \in \{1, \ldots, 32\}$ (où la position $k$ dispose de $k$ jetons de contexte) :

<!--en:583234c1-->
- **Chute nette de $k = 1 \to 2$, puis plateau :** la perte de validation descend de $\approx 2.3$ bpb avec 1 jeton de contexte à $\approx 2.14$ bpb avec 2 jetons, gagne encore $0.01$ à $0.02$ à 3 jetons, puis **reste plate à $\approx 2.12$ bpb de la position 4 à la position 32**.

<!--en:f6962e48-->
- **Deux causes candidates, non départagées ici :** *optimisation* : les gradients s'atténuent à chaque pas vers l'arrière (§{sec_bptt}) ; *données* : les effectifs de Kneser-Ney, qui n'utilisent aucun gradient, saturent au même endroit ($2.24 \to 2.09 \to 2.08$ bpb pour $n = 2, 3, 4$), si bien que 50 000 jetons contiennent peut-être peu de signal à plus longue portée.

<!--en:16b90f70-->
::: {.slide title="Génération autorégressive de texte et boucles gloutonnes"}

<!--en:7ef1b2c5-->
[Inférence et comportement en déploiement]{.kicker}

<!--en:fda9e23c-->
La méthode `predict` exécute d'abord une **boucle d'amorçage sur le préfixe** qui injecte un à un les jetons de l'instruction de l'utilisateur pour construire $\mathbf{H}_t$, puis une **boucle de génération autorégressive** qui réinjecte chaque nouveau jeton choisi comme entrée du pas suivant :

<!--en:59633459-->
::: {.slide title="Génération autorégressive de texte et boucles gloutonnes (suite)"}

<!--en:7ef1b2c5-2-->
[Inférence et comportement en déploiement]{.kicker}

<!--en:ed338989-->
**Pourquoi le décodage glouton (`temperature=0.0`) boucle :** comme la mise à jour récurrente et $\operatorname*{argmax}_i o_i$ sont toutes deux des fonctions déterministes, dès que l'état caché $\mathbf{H}_t$ repasse au voisinage d'un état associé à une expression antérieure, la trajectoire s'enferme dans un cycle périodique infini (§{sec_decoding}).

<!--en:1bfd8d04-->
::: {.slide title="Implémentation concise avec les noyaux RNN du framework"}

<!--en:c8e3e606-->
[API de haut niveau des frameworks]{.kicker}

<!--en:951e58f9-->
La couche RNN intégrée du framework remplace la boucle Python `for X in inputs:` par un noyau fusionné :

<!--en:aca3e9b6-->
::: {.slide title="Implémentation concise avec les noyaux RNN du framework (suite)"}

<!--en:c8e3e606-2-->
[API de haut niveau des frameworks]{.kicker}

<!--en:6239515a-->
`RNNLM` y substitue les couches intégrées de plongement et les couches denses :

<!--en:734a4434-->
::: {.slide title="Vérification de l'entraînement et de la perplexité de RNNLM concis"}

<!--en:748522a6-->
[Équivalence et accélération]{.kicker}

<!--en:c98e6cbc-->
En alignant l'initialisation des poids ($\mathcal{N}(0, 0.01^2)$ pour les poids de la cellule et de sortie, $\mathcal{N}(0, 1)$ pour les plongements), on reproduit la perplexité de validation ($\sim 60$) et le déploiement glouton cyclique en une fraction du temps d'exécution de la boucle Python :

<!--en:371888f4-->
::: {.slide title="Vérification des acquis : formes, passage à l'échelle et horizon de contexte"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:4c864519-->
Évaluer la maîtrise du passage à l'échelle des paramètres d'un RNN, des projections par lots et de la combinaison de modèles :

<!--en:c7ca82ea-->
1. **Doublement de la dimension de l'état caché ($h: 128 \to 256$) :** si l'on double $h$ de $128$ à $256$ en gardant $d = 64$ et $|\mathcal{V}| = 1{,}027$, par quel facteur exact ($1\times, 2\times, 4\times$) le nombre de paramètres de (a) $\mathbf{E}$, (b) $\mathbf{W}_{\textrm{xh}}$ et $\mathbf{W}_{\textrm{hq}}$, et (c) $\mathbf{W}_{\textrm{hh}}$ est-il multiplié ?

<!--en:c37d0441-->
2. **Projection d'entrée par lots à l'entraînement face à l'inférence :** lors d'un entraînement par forçage par enseignant sur une fenêtre de $T = 32$ pas, on peut calculer $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ pour les 32 pas en un seul produit matriciel avant la boucle temporelle. Pourquoi cette optimisation ne s'applique-t-elle *pas* lors de 32 pas de génération autorégressive de texte ?

<!--en:197be394-->
3. **Pourquoi un mélange équiprobable 50/50 borne la surprise :** soit un jeton $A$ où $P_{\textrm{RNN}}(A) = 0.50$ et $P_{\textrm{KN}}(A) = 0.02$, et un jeton $B$ où $P_{\textrm{RNN}}(B) = 0.02$ et $P_{\textrm{KN}}(B) = 0.50$. Comparer la surprise totale en bits $-\log_2 P(A) - \log_2 P(B)$ de chaque modèle pris isolément à celle de leur mélange linéaire $P_{\textrm{mix}} = \frac{1}{2}P_{\textrm{RNN}} + \frac{1}{2}P_{\textrm{KN}}$.

<!--en:3e03515d-->
::: {.slide title="Vérification des acquis : formes, passage à l'échelle et horizon de contexte (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:5d07996c-->
1. **(a) $1\times$** ($\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ est indépendant de $h$) ; **(b) $2\times$** ($\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ et $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ croissent linéairement avec $h$) ; **(c) $4\times$** ($\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$ croît quadratiquement en $h^2$ : $16{,}384 \to 65{,}536$).

<!--en:41ccc705-->
2. **Dépendance causale séquentielle :** lors de la génération, le jeton d'entrée $x_{t+1}$ n'est connu qu'une fois que le pas $t$ a terminé de calculer $\mathbf{H}_t$, de projeter $\mathbf{O}_t$ et d'échantillonner $x_{t+1}$.

<!--en:201bf774-->
3. **Modèle isolé :** $-\log_2(0.50) - \log_2(0.02) \approx 1.00 + 5.64 = 6.64\text{ bits}$ pour chaque modèle. **Mélange :** $P_{\textrm{mix}}(A) = P_{\textrm{mix}}(B) = 0.26$, soit un coût de $2 \times (-\log_2 0.26) \approx 3.89\text{ bits}$ ($2.75$ bits économisés, car $\frac{1}{2}(p+q) \ge \frac{1}{2}\max(p,q)$ ne coûte jamais plus de $1$ bit de plus que le meilleur expert).

<!--en:a7226355-->
::: {.slide title="Résumé : les modèles de langage à RNN en un coup d'œil"}

<!--en:408fcbdb-->
[Points clés de la section]{.kicker}

<!--en:85e4e35f-->
| Composant / mécanisme | Forme mathématique | Formes ($b, T, d, h, \lvert\mathcal{V}\rvert$) | Enseignement système et statistique clé |

<!--en:6420688d-->
| **Extraction de plongements** | $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] = \textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ | $\mathbf{E}: (\lvert\mathcal{V}\rvert, d)$, $\mathbf{X}: (T, b, d)$ | Collecte de lignes en $O(1)$ ; les gradients creux sous la SGD déplacent lentement les lignes rares |

<!--en:a53d8398-->
| **Mise à jour de l'état récurrent** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{W}_{\textrm{xh}}: (d, h)$, $\mathbf{W}_{\textrm{hh}}: (h, h)$, $\mathbf{H}_t: (b, h)$ | $11\%$ des paramètres de référence ; état de $512$ octets par séquence pour toute longueur $T$ |

<!--en:d2353111-->
| **Projection de sortie** | $\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$, $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{O}_t)$ | $\mathbf{W}_{\textrm{hq}}: (h, \lvert\mathcal{V}\rvert)$, $\mathbf{O}: (b, T, \lvert\mathcal{V}\rvert)$ | $59\%$ des paramètres de référence et $84\%$ des opérations MAC par jeton croissent avec $\lvert\mathcal{V}\rvert$ |

<!--en:fc9ff7c6-->
| **Écrêtage global du gradient** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | Norme globale $\|\mathbf{g}\|$ sur tout $\Theta$ | Empêche les pics d'explosion de la matrice jacobienne de détruire les poids à $\eta = 4$ |

<!--en:89b1cd36-->
| **Horizon effectif de contexte** | Perte à la position $k \in \{1, \ldots, 32\}$ de la fenêtre | Plate à $\approx 2.12$ bpb pour $k \ge 4$ | Le RNN $\tanh$ élémentaire égale le 3-gramme de Kneser-Ney : il n'exploite que les 2 à 3 derniers jetons (atténuation du gradient, données limitées, ou les deux) |
