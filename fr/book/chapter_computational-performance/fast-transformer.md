<!--en:919572c4-->
# Étude de cas : optimisation d'un transformeur

<!--en:10bac504-->
Chaque section de ce chapitre a isolé une cause de lenteur d'un pas d'entraînement ainsi que la modification qui l'élimine : le surcoût de lancement côté hôte, le trafic mémoire induit par une multitude de petits noyaux, les formats numériques larges et les limites d'un seul GPU. En pratique, un pas d'entraînement réel cumule plusieurs de ces facteurs à la fois, et supprimer l'un d'eux déplace le goulet d'étranglement vers les suivants. Nous prenons ici un modèle unique, comme le ferait un praticien, et nous nous demandons dans quelle mesure son pas d'entraînement peut être accéléré – et dans quel ordre appliquer ces modifications.

<!--en:5f655c8f-->
Le modèle retenu est le GPT de la :numref:`sec_gpt` dont la largeur a été doublée à 512 (19 millions de paramètres). Un pas d'entraînement sur 64 fenêtres de 128 octets ($8{,}192$ jetons) effectue environ $6 \times 1.9 \times 10^{7} \times 8{,}192 \approx 9 \times 10^{11}$ FLOP : 2 par paramètre et par jeton lors de la passe avant et 4 lors de la passe arrière. Sur une RTX 4090 ($165\text{ TFLOP/s}$ en bf16), l'arithmétique pure requiert moins de $6\text{ ms}$. Or un pas standard en fp32 avec AdamW prend environ $25\text{ ms}$. Le format numérique explique à lui seul environ $6\text{ ms}$ de cet écart de $19\text{ ms}$ (les cœurs tensoriels en tf32 tournent à la moitié de la cadence bf16, ce qui exige $11\text{ ms}$) ; les quelque $13\text{ ms}$ restants correspondent au temps durant lequel les cœurs tensoriels fonctionnent sous leur régime de crête ou demeurent inactifs.

<!--en:372e98c0-->
Nous suivons la méthode de la :numref:`sec_perf_model` : compter, prédire, mesurer et expliquer l'écart. Avant chaque modification, le profil du pas précédent borne le gain maximal espéré ; après coup, nous comparons la mesure à cette prédiction. Chaque modification est évaluée de manière cumulative par-dessus les précédentes. La section s'achève en vérifiant que le pas le plus rapide entraîne toujours correctement le modèle et en établissant le décompte précis du temps restant.

<!--en:b189bb62-->
## Protocole expérimental

<!--en:e48e6dae-->
Chaque modification de cette section étant jugée à l'aune de la même mesure, le modèle, les données et le banc d'essai de débit restent figés d'un bout à l'autre.

<!--en:7cd743b6-->
### Modèle et données

<!--en:22c84e42-->
Nous entraînons `d2l.GPT` (:numref:`sec_gpt`) : 6 blocs à pré-normalisation dotés chacun de 8 têtes d'attention, des plongements positionnels rotatifs, RMSNorm, SwiGLU et un *plongement* (embedding) d'entrée partagé avec la couche de sortie. Les données consistent en des fenêtres de 128 octets de WikiText-103 tirées à des positions aléatoires sur le vocabulaire de 256 octets (`d2l.WikiText103`, :numref:`sec_test_models`).

<!--en:b619a793-->
Nous doublons la largeur de 256 à 512 afin que les produits matriciels se situent franchement dans le régime limité par le calcul (:numref:`sec_perf_model`). Multiplier une matrice d'activations $n \times d$ par une matrice de poids $d \times d'$ effectue $2ndd'$ FLOP et déplace $b(nd + dd' + nd')$ octets ($b$ octets par élément). Pour $n = 8{,}192$ jetons à la largeur $d = 512$, les projections des blocs atteignent une intensité arithmétique de $125\text{--}185\text{ FLOP/byte}$ en tf32 ($b = 4$) et de $250\text{--}370\text{ FLOP/byte}$ en bf16 ($b = 2$), bien au-dessus des points de crête du modèle roofline de la RTX 4090 ($82\text{ FLOP/byte}$ en tf32 et $164\text{ FLOP/byte}$ en bf16). Un format numérique plus rapide raccourcit donc directement ces produits. À la largeur 256, ils chevauchent le point de crête (exercice :exref:`ex_ft-width`).

<!--en:88dd9141-->
Le corpus d'entraînement de 270 Mo tient intégralement dans la mémoire du GPU sous la forme d'un tableau plat d'octets. La cellule suivante le place sur le GPU, définit `windows` pour échantillonner les mini-lots directement sur le périphérique sans transferts depuis l'hôte, puis construit le modèle.

<!--en:d3da2a04-->
À raison de 16 octets par paramètre (poids, gradient et les 2 moments d'Adam), l'état d'entraînement des 19 millions de paramètres n'occupe que $0.3\text{ GiB}$, ce qui ne nécessite ni accumulation de gradients ni *partitionnement* (sharding) (:numref:`sec_memory_precision`, :numref:`sec_sharding`). Conserver le corpus sur le GPU isole également le pas d'entraînement du pipeline d'entrée (:numref:`sec_hardware`).

<!--en:48bb432b-->
### Mesure du débit

<!--en:f2f7d6b5-->
Nous mesurons le débit d'entraînement de bout en bout en jetons par seconde, en incluant l'échantillonnage du mini-lot, la passe avant et la passe arrière, ainsi que la mise à jour de l'optimiseur :

<!--en:dc883e31-->
| paramètre | valeur |

<!--en:8ce23b56-->
| matériel | 1 sur 4 GPU RTX 4090 (2 et 4 pour le parallélisme de données) |

<!--en:23c950f8-->
| modèle | `d2l.GPT` : 6 blocs, largeur 512, 8 têtes, vocabulaire d'octets, contexte 128 |

<!--en:286470b8-->
| données | fenêtres aléatoires de 128 octets de WikiText-103 tirées sur le GPU à chaque pas |

<!--en:cb5dd6bc-->
| optimiseur | AdamW ($\text{lr} = 10^{-3}$, décroissance des poids $0.01$) |

<!--en:c1181ceb-->
| précision | fp32 avec produits matriciels tf32 jusqu'à l'introduction de bf16 |

<!--en:db43d119-->
| chronométrage | `d2l.Benchmark` : 20 pas d'échauffement, puis 3 fenêtres de 50 pas entre synchronisations du périphérique |

<!--en:563919d3-->
| résultat | médiane des jetons/s sur les 3 fenêtres, rapport à la configuration conservée précédente et dispersion relative |

<!--en:ba0fd0f2-->
`tokens_per_second` applique ces règles via `d2l.Benchmark` (:numref:`sec_perf_model`). `record` enregistre chaque résultat et affiche son accélération par rapport à la configuration conservée précédente, ainsi que la dispersion relative sur les 3 fenêtres de mesure ($\text{range} / \text{median}$). Les configurations passées avec `kept=False` sont enregistrées comme des branches latérales sur lesquelles les configurations suivantes ne s'appuient pas.

<!--en:0edb1c45-->
Les pas qui effectuent un travail important côté hôte sont sensibles à l'activité d'arrière-plan du système et présentent une dispersion inter-fenêtres plus large que les pas compilés ou capturés sous forme de graphe. Comme la charge de l'hôte varie davantage d'un jour à l'autre qu'entre fenêtres consécutives d'une même exécution, nous lisons les facteurs d'accélération à une décimale près et n'accordons foi aux gains modestes de quelques pour cent que lorsque le profil les prédit.

<!--en:64e136d2-->
## Sur un seul GPU

<!--en:ac4893f1-->
Nous optimisons d'abord le pas d'entraînement sur un seul GPU, une modification à la fois, en partant de l'implémentation de référence de la :numref:`sec_gpt`.

<!--en:004cc0c6-->
### Référence

<!--en:e2521df9-->
La configuration de référence est le pas d'entraînement standard de la :numref:`sec_gpt` avec AdamW : passe avant, perte d'entropie croisée, passe arrière et mise à jour des paramètres.

<!--en:0cb5b086-->
Le pas s'exécute en mode immédiat (eager) : Python et autograd émettent chaque opération des passes avant et arrière sous forme de lancements de noyaux individuels, tandis qu'AdamW (`fused=True`) met à jour l'ensemble des paramètres et des moments en quelques noyaux fusionnés. `make_step` encapsule le pas d'entraînement ; ses arguments `forward` et `bf16` prennent en charge les modifications des sous-sections suivantes.

<!--en:ca239df1-->
`train_step` est compilé avec `nnx.jit` comme dans `d2l.train_steps` (:numref:`sec_test_models`). Il prend le modèle et l'optimiseur en arguments et calcule la perte d'entropie croisée à partir de logits en fp32.

<!--en:add6011f-->
Comme prévu, les fenêtres de mesure de la référence présentent une dispersion environ 10 fois plus large que les configurations ultérieures en raison du travail effectué par l'hôte à chaque pas. Pour observer où le pas consomme son temps, `profile` enregistre 5 pas avec `d2l.kernel_times`, affiche la répartition avec `d2l.show_profile` (:numref:`subsec_perf-profiler`) (temps cumulé des noyaux sur le périphérique rapporté au temps réel du pas, part prise par les produits matriciels y compris les noyaux d'attention fusionnés, et principaux noyaux), puis sauvegarde ce profil en vue du bilan final.

<!--en:e7b580e3-->
Le périphérique exécute des noyaux pendant la quasi-totalité du pas, les produits matriciels occupant environ les deux tiers du temps. Comme l'hôte parvient globalement à suivre la cadence, le pas est limité par le travail sur le périphérique.

<!--en:4ee7e692-->
Le tiers restant, en dehors des produits matriciels, est fragmenté entre de nombreux noyaux courts (SwiGLU, plongements positionnels rotatifs, additions résiduelles et RMSNorm), dont chacun lit et écrit dans la mémoire du périphérique et se trouve donc limité par la bande passante mémoire (:numref:`subsec_comp-fusion`).

<!--en:4ffed5a8-->
Comme `nnx.jit` compile l'intégralité du pas, XLA a déjà fusionné les opérations élément par élément dans les noyaux environnants. Le tiers du temps périphérique extérieur aux produits matriciels est consacré à ces noyaux fusionnés, qui demeurent limités par le volume d'octets déplacés.

<!--en:6e21ac95-->
### Surcoût de l'hôte et petits noyaux

<!--en:64ec4c6f-->
Deux remèdes ciblent le temps passé en dehors des produits matriciels, et le profil borne ce que chacun peut rapporter. Cette borne est la *loi d'Amdahl* :cite:`Amdahl.1967` : si une modification accélère une fraction $f$ du pas d'un facteur $s$, le pas dans son ensemble est accéléré d'un facteur $1/(1 - f + f/s)$, qui reste inférieur à $1/(1 - f)$ aussi grand que soit $s$. Appliquée aux deux remèdes :

<!--en:e9d55357-->
1. *La réduction du surcoût de l'hôte* cible les temps morts durant lesquels le périphérique attend l'hôte (:numref:`sec_perf_model`) ; son accélération est bornée par la fraction d'inactivité du pas.

<!--en:b48edb4d-->
2. *La fusion de noyaux* regroupe les chaînes de noyaux élément par élément limités par la bande passante mémoire afin que les tableaux intermédiaires restent sur la puce ; son accélération est bornée par le temps périphérique hors produits matriciels.

<!--en:50679eec-->
Notre référence se situe dans le second régime : le GPU n'est inactif que pendant quelques pour cent du pas, tandis que les noyaux hors produits matriciels consomment $8.8\text{ ms}$ sur $24.5\text{ ms}$ de temps périphérique. Même si la compilation éliminait tous les noyaux hors produits matriciels ainsi que les temps morts, le pas ne pourrait descendre sous les $15.6\text{ ms}$ des produits matriciels, soit au mieux une accélération de $1.6\times$. `torch.compile` (:numref:`sec_compilation`) fusionne les opérations élément par élément à travers la passe avant et la passe arrière tout en laissant intacts les produits matriciels et la mise à jour fusionnée de l'optimiseur. Passer `mode='reduce-overhead'` et `dynamic=False` capture également des graphes CUDA à formes statiques (:numref:`subsec_comp-overhead`), supprimant dès maintenant les quelques pour cent d'inactivité liés à l'hôte et empêchant le lancement côté hôte de redevenir un goulet d'étranglement lorsque l'exécution sur le périphérique raccourcira par la suite. Vérifions d'abord que les logits du modèle compilé coïncident avec ceux du mode immédiat.

<!--en:95653a90-->
Notre pas est déjà fusionné par XLA et le GPU n'attend que pendant 2 % du pas ; réduire le travail de l'hôte ne peut donc rapporter au plus que 2 % dans l'immédiat. Nous l'éliminons malgré tout, car il s'agit d'un coût fixe par pas qui finirait par émerger dès que les optimisations suivantes raccourciront l'exécution sur le périphérique. À chaque appel, `nnx.jit` parcourt les objets Python du modèle et de l'optimiseur pour en extraire et mettre à jour les tableaux. Ci-dessous, nous mesurons ce surcoût de parcours sur une fonction vide à l'aide de `nnx.jit` standard, de `nnx.jit(..., graph=False)` (mode arborescent) et de `nnx.jit_partial(..., graph=False)` (qui lie une seule fois l'état du modèle et de l'optimiseur de sorte que chaque pas ne transmette plus que le mini-lot).

<!--en:efbe0e70-->
Les logits compilés concordent jusqu'à quatre chiffres significatifs (les légers écarts proviennent du réordonnancement des arrondis fp32 au sein des noyaux fusionnés, amplifié par les produits matriciels en tf32). Le débit progresse de plus de 10 %, bien à l'intérieur de la borne supérieure de $1.6\times$.

<!--en:ef5be11b-->
Un appel à vide via `nnx.jit` prend près de $9\text{ ms}$ de temps hôte, soit plus du tiers du temps périphérique du pas. Ce coût n'est masqué que tant que l'hôte conserve son avance sur le périphérique ; le passage au parcours d'arbre en supprime l'essentiel, et la liaison par `nnx.jit_partial` élimine presque tout le reste. Vérifions ensuite que `nnx.jit_partial` produit exactement la même perte et les mêmes mises à jour des poids que `nnx.jit`.

<!--en:806378e2-->
Les poids mis à jour coïncident exactement et le débit augmente d'environ 1 %, ce qui reste compris dans la borne de 2 % et dans la marge de bruit de la référence.

<!--en:31c0eecb-->
Un deuxième profil montre comment le pas a évolué :

<!--en:a3c71f7b-->
Le périphérique demeure occupé pendant la quasi-totalité du pas, et les produits matriciels représentent désormais environ les deux tiers ou davantage du temps périphérique.

<!--en:9b24db13-->
Le temps périphérique par pas est passé de $24.5\text{ ms}$ à $22.3\text{ ms}$ et les intervalles entre noyaux ont disparu : la fusion d'Inductor a retranché $2.2\text{ ms}$ (un quart du temps hors produits matriciels), tandis que le rejeu du graphe CUDA a résorbé environ $1\text{ ms}$ de latence de lancement par l'hôte.

<!--en:87e85438-->
Les durées des noyaux sur le périphérique sont inchangées, car `nnx.jit_partial` n'a réduit que le surcoût de lancement côté hôte.

<!--en:71b3041c-->
### Précision réduite

<!--en:7b0effe6-->
Maintenant que le GPU est pleinement occupé et que les produits matriciels dominent le temps périphérique, l'étape suivante consiste à accélérer ces produits matriciels. Passer de tf32 à bf16 double le débit de crête des cœurs tensoriels de la RTX 4090 à $165\text{ TFLOP/s}$ et divise par deux l'empreinte mémoire des activations en bf16 (:numref:`sec_memory_precision`). Si les produits matriciels occupent une fraction $f \in [2/3, 0.7]$ du pas et qu'eux seuls doublent de vitesse, la durée du pas est ramenée à une fraction $1 - f/2$ de sa valeur initiale, soit une accélération d'environ $1.5\times$ (pouvant tendre vers $2\times$ si les noyaux hors produits matriciels déplacent eux aussi deux fois moins d'octets).

<!--en:42c8a73f-->
Nous appliquons la recette de précision mixte de la :numref:`subsec_mp-mixed` : les produits matriciels (attention comprise) et les opérations intermédiaires élément par élément s'exécutent en bf16, tandis que les poids maîtres, les gradients, les moments d'Adam, les normalisations, la perte et le flux résiduel restent en fp32 (maintenir le flux résiduel en fp32 évite que les petites mises à jour de bloc ne soient annulées par arrondi dans la mantisse de 8 bits du format bf16). Comme bf16 possède la même plage d'exposants que fp32, aucune mise à l'échelle de la perte n'est requise. Avant le chronométrage, nous vérifions que la passe avant en bf16 reproduit les logits fp32 à la précision bf16 près (environ 1 %).

<!--en:257a48f7-->
`torch.autocast` applique la précision mixte opération par opération (:numref:`sec_numerics`), convertissant en bf16 les entrées des produits matriciels et de l'attention tout en conservant en fp32 les plongements, les normalisations, le flux résiduel et le softmax de la perte.

<!--en:15fe7903-->
`d2l.to_bf16` (:numref:`subsec_mp-mixed`) fixe `dtype=jnp.bfloat16` sur les couches linéaires tout en laissant en fp32 `param_dtype` ainsi que toutes les autres couches (plongements, normalisations et projection de sortie partagée).

<!--en:b3a4b55f-->
Les logits en bf16 concordent avec ceux en fp32 à moins de 1 % près.

<!--en:30c686b4-->
Le débit est multiplié par environ $1.75\times$, dépassant le facteur $1.55\times$ prédit par la seule division par deux de la part de 71 % des produits matriciels, car les GEMM en bf16 atteignent un meilleur taux d'utilisation que ceux en tf32 et les noyaux intermédiaires fusionnés déplacent des activations bf16 sur 2 octets au lieu de flottants sur 4 octets. Notons que `F.scaled_dot_product_attention` utilisait déjà un noyau FlashAttention fusionné dès la référence.

<!--en:1e5b2b97-->
Le débit est multiplié par $1.45\times$, juste en deçà du facteur $1.48\times$ prédit par la seule réduction de moitié de la part de 65 % des produits matriciels, ce qui indique que les noyaux hors produits matriciels n'ont pas accéléré. L'un des responsables est l'attention : par défaut, `jax.nn.dot_product_attention` emploie l'implémentation de XLA, qui matérialise la matrice d'attention complète dans la mémoire du périphérique (:numref:`sec_attention-at-scale`). Maintenant que les activations sont en précision 16 bits, nous pouvons basculer vers le noyau FlashAttention fusionné de cuDNN (`implementation='cudnn'`), qui conserve les scores d'attention sur la puce.

<!--en:999eb9ad-->
Nous instancions `model16` à partir de `FusedGPT` avec les mêmes paramètres convertis en bf16, vérifions que ses logits concordent toujours à moins de 1 % avec la référence fp32 `high`, puis évaluons le pas d'entraînement :

<!--en:a19098d0-->
Le passage à l'attention fusionnée de cuDNN accroît le débit d'un tiers supplémentaire tout en préservant une concordance des logits à 1 % près, portant l'accélération combinée bf16 + attention fusionnée au voisinage de $2\times$.

<!--en:6b78e7c5-->
### Mini-lots plus grands

<!--en:ec0b5f63-->
Augmenter la taille du mini-lot amortit les coûts fixes par pas sur un plus grand nombre de jetons. Comme le périphérique est déjà occupé tout au long du pas, seul le travail périphérique proportionnel au nombre de paramètres plutôt qu'au nombre de jetons peut être amorti :

<!--en:a2b4f68a-->
- AdamW lit les poids, les gradients et deux moments, puis réécrit les poids et les deux moments ($28\text{ bytes/param}$ en fp32).

<!--en:811c3291-->
- La précision mixte convertit les poids maîtres fp32 en bf16 lors de la passe avant et reconvertit les gradients des poids de bf16 en fp32 lors de la passe arrière ($12\text{ bytes/param}$).

<!--en:0daa2ff8-->
Ensemble, ces opérations déplacent $40\text{ bytes/param}$, soit $0.76\text{ GB/step}$. Avec une bande passante mémoire de $1.0\text{ TB/s}$, ce travail fixe prend environ $0.75\text{ ms}$, soit grosso modo $1/16$ d'un pas bf16 de $12\text{--}13\text{ ms}$ pour une taille du lot de 64. Multiplier le mini-lot par $8\times$, de 64 à 512 fenêtres ($65{,}536$ jetons), amortit les $7/8$ de ce coût fixe, ce qui prédit un gain de débit d'environ 5 %.

<!--en:e03485ba-->
Même un gain modeste sur un seul GPU vaut la peine, car le parallélisme de données ne passe efficacement à l'échelle que lorsque la durée d'un pas par GPU est nettement supérieure au temps du all-reduce des gradients (:numref:`subsec_ft-dp`). Gardons toutefois à l'esprit que des lots plus grands réduisent l'efficacité d'échantillonnage dès que la taille du lot dépasse la taille critique du lot (:numref:`sec_batch_size`, exercice :exref:`ex_ft-target`). Comme la mémoire des activations croît linéairement avec la taille du lot, nous relevons également le pic de mémoire au-delà des poids et de l'état de l'optimiseur (:numref:`subsec_mp-measuring`).

<!--en:a236c7f5-->
Pour une taille du lot de 512, la mémoire des activations occupe environ un tiers des $24\text{ GiB}$ du GPU et le débit augmente de quelques pour cent (l'exercice :exref:`ex_ft-fixed` sépare le coût fixe par pas du coût par jeton selon la taille du lot). Un troisième profil détaille la répartition obtenue pour une taille du lot de 512 :

<!--en:08549914-->
Le périphérique est occupé pendant toute la durée du pas : les produits matriciels (attention fusionnée incluse) absorbent un peu moins de 60 % du temps, tandis que les noyaux fusionnés limités par la bande passante mémoire pour RMSNorm, SwiGLU, les plongements positionnels rotatifs et les conversions fp32/bf16 occupent le reste.

<!--en:d3e5e3e9-->
### Sauvegarde sélective des activations

<!--en:388405c0-->
La sauvegarde sélective des activations (:numref:`subsec_mp-checkpointing`) économise la mémoire en ne stockant que l'entrée de chaque bloc lors de la passe avant et en recalculant ses activations internes lors de la passe arrière. Comme une taille du lot de 512 n'utilise qu'un tiers de la mémoire du GPU, cette technique n'est pas nécessaire ici et ne peut que ralentir le pas. Nous pouvons prédire ce ralentissement de deux manières :

<!--en:3a5cc03e-->
1. *Par comptage des FLOP* : recalculer la passe avant porte l'arithmétique par jeton d'un bloc de $6$ à $8\text{ FLOPs/param}$, ce qui prédit une fraction $6/8 = 0.75$ du débit sans recalcul.

<!--en:aafccd39-->
2. *Par chronométrage de la passe avant* : ci-dessous, nous chronométrons une passe avant isolée $t_{\text{fwd}}$ pour une taille du lot de 512 et calculons $1 / (1 + t_{\text{fwd}} / t_{\text{step}})$.

<!--en:37418439-->
Comparer `t_forward` à la durée complète du pas `t_step` pour une taille du lot de 512 prédit la fraction de débit `1 / (1 + t_forward / t_step)` conservée lorsque la passe avant de chaque bloc est répétée :

<!--en:280ca79a-->
Les deux estimations concordent : la passe avant prend environ un tiers du pas, si bien que sa répétition devrait préserver au moins les trois quarts du débit (et un peu plus, puisque les plongements et la projection de sortie ne font pas l'objet d'un recalcul). Nous enveloppons maintenant chaque bloc dans `Checkpointed`, vérifions l'égalité des logits et mesurons à la fois le débit (`kept=False`) et la mémoire des activations.

<!--en:218b5197-->
`Checkpointed` appelle `torch.utils.checkpoint.checkpoint`.

<!--en:62cdf357-->
`Checkpointed` appelle `nnx.remat`.

<!--en:de8f8c35-->
La sauvegarde sélective des activations réduit d'environ deux tiers la mémoire des activations tout en préservant une part du débit supérieure à ce que prédisait la durée d'une passe avant isolée.

<!--en:e5cedc44-->
Le débit descend à $0.85\times$ (au-dessus de la borne de $0.77\times$). Comme le révèle la décomposition par noyaux, le recalcul des produits matriciels des blocs ajoute $14\text{ ms}$ (proche des $17\text{ ms}$ de l'ensemble des produits de la passe avant, projection de sortie incluse), tandis que le recalcul des noyaux hors produits matriciels n'ajoute que $3\text{ ms}$ au lieu de $13\text{ ms}$ : Inductor fusionne les opérations élément par élément recalculées directement dans les noyaux de la passe arrière qui les consomment, rendant leur recalcul quasi gratuit en trafic mémoire.

<!--en:89a12121-->
Le débit descend à $0.79\times$ (au-dessus de la borne de $0.76\times$), car XLA fusionne de manière analogue le travail élément par élément recalculé au sein de la passe arrière (exercice :exref:`ex_ft-remat`).

<!--en:42d40006-->
La sauvegarde sélective des activations est indispensable lorsqu'un modèle ou la taille du lot dépasserait autrement la mémoire du périphérique, mais la mémoire étant ici abondante, nous ne la retenons pas dans les configurations qui suivent.

<!--en:51b150e0-->
## Parallélisme de données

<!--en:2a9c3ff4-->
Notre pas le plus rapide sur un seul GPU laisse inactives 3 des 4 cartes RTX 4090 de la machine. Avant de passer à plusieurs GPU, utilisons le modèle de coût de la :numref:`subsec_mg-accounting` pour prédire l'accélération procurée par le parallélisme de données.

<!--en:88d16aaa-->
### Accélération prédite

<!--en:bde51d0f-->
Dans le parallélisme de données (:numref:`sec_multi_gpu`), chacun des $k$ GPU détient une réplique du modèle, calcule les gradients sur son propre mini-lot et additionne les gradients au moyen d'un all-reduce de taille $S$ octets réparti en $c$ compartiments (buckets) :

<!--en:aed69938-->
Sur notre machine PCIe dépourvue d'accès pair-à-pair direct, les transferts entre GPU transitent par la mémoire hôte avec une bande passante effective d'environ $2.4\text{ GB/s}$ (:numref:`sec_multi_gpu_concise`), soit $\beta_{\textrm{link}} \approx 0.42\text{ ns/byte}$. En passage à l'échelle faible (taille du lot par GPU fixée), la latence cumulée des compartiments $c\,\alpha$ est inférieure à la milliseconde et négligeable devant un pas de plusieurs dizaines de millisecondes, ce qui simplifie la durée du pas sans recouvrement à :

<!--en:55ffa62c-->
d'où un multiplicateur de débit égal à $k\, t_{\textrm{step}}(1) / (t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k))$. L'ajout d'un deuxième GPU n'augmente le débit que si $t_{\textrm{allreduce}}(2) < t_{\textrm{step}}(1)$.

<!--en:1ec601a0-->
Pour notre GPT de 19 millions de paramètres, les gradients en fp32 occupent $S = 76\text{ MB}$, ce qui donne $t_{\textrm{allreduce}}(2) \approx S\beta_{\textrm{link}} \approx 31\text{ ms}$ sur 2 GPU et $t_{\textrm{allreduce}}(4) \approx 1.5\,S\beta_{\textrm{link}} \approx 47\text{ ms}$ sur 4 GPU :

<!--en:213a189d-->
- *fp32 compilé avec lot de 64 par GPU* ($t_{\textrm{step}}(1) \approx 22\text{ ms}$) : le all-reduce dure plus longtemps que le pas lui-même. L':eqref:`eq_ft-dp` prédit un *ralentissement* sur 2 GPU ($\sim 0.85\times$) et un gain limité à $\sim 1.3\times$ sur 4 GPU.

<!--en:6a721c0d-->
- *bf16 compilé avec lot de 512 par GPU* ($t_{\textrm{step}}(1) \approx 90\text{--}100\text{ ms}$) : le pas est nettement plus long que le all-reduce, ce qui prédit $\sim 1.5\times$ sur 2 GPU et $2.6\text{--}2.7\times$ sur 4 GPU.

<!--en:fce541e2-->
Comme les frameworks recouvrent les compartiments de all-reduce des gradients avec la passe arrière (:numref:`fig_ddp_overlap`), l':eqref:`eq_ft-dp` constitue généralement une borne inférieure de l'accélération, et la marge au-dessus de cette valeur mesure la part des communications masquée derrière le calcul de rétropropagation. Cette borne inférieure n'est toutefois pas garantie : les noyaux de copie de NCCL entrent en concurrence avec la passe arrière pour les ressources du même GPU (:numref:`subsec_mgp-scaling`), et cette contention peut rogner la marge.

<!--en:6d8d56d0-->
### Accélération mesurée

<!--en:c0f81e82-->
`data_parallel(k, bf16, batch_size)` mesure le débit d'entraînement sur $k$ GPU parallèlement à la durée d'un all-reduce isolé sur un tampon de gradients de $76\text{ MB}$ entre ces mêmes GPU.

<!--en:602ec740-->
`DistributedDataParallel` exécute un processus par GPU via `d2l.torchrun` (:numref:`sec_multi_gpu_concise`), en recouvrant les all-reduce compartimentés avec la passe arrière. Il compile sans graphes CUDA (l'exécution sur le périphérique est assez longue pour masquer le lancement hôte) et évalue $k = 1$ dans des conditions identiques.

<!--en:e596b4bf-->
JAX pilote l'ensemble des $k$ GPU depuis un processus unique (:numref:`sec_multi_gpu_concise`), en répliquant le modèle, l'optimiseur et le corpus sur un maillage `Auto` tout en partitionnant chaque mini-lot de taille $k \times \text{batch\_size}$ le long de l'axe `'data'`. XLA insère automatiquement le all-reduce des gradients et le recouvre avec la passe arrière grâce à l'ordonnanceur de masquage de latence activé dans la première cellule.

<!--en:be9d7406-->
Exécutons maintenant `data_parallel` à la fois pour le pas court en fp32 (`batch_size=64`) et pour le pas long en bf16 (`batch_size=512`) sur $k \in \{1, 2, 4\}$ GPU, en comparant la prédiction sans recouvrement de l':eqref:`eq_ft-dp` à l'accélération mesurée :

<!--en:63110679-->
Le all-reduce isolé prend $31\text{ ms}$ sur 2 GPU et $48\text{ ms}$ sur 4 GPU, ce qui correspond à notre estimation fondée sur le débit de liaison à une milliseconde près. Les deux prédictions de signes opposés se vérifient : pour un lot de 64, 2 GPU sont plus lents que 1 GPU et 4 GPU gagnent moins de $1.5\times$ ; pour un lot de 512 en bf16, 4 GPU atteignent environ $3\times$ le débit d'un seul GPU (la plus forte accélération procurée par une modification isolée dans cette section), le recouvrement des communications hissant l'accélération mesurée au-dessus du plancher sans recouvrement de l':eqref:`eq_ft-dp`. (Sur une machine équipée de NVLink à $900\text{ GB/s}$ par direction, un all-reduce de $76\text{ MB}$ ne prend qu'une fraction de milliseconde et passe presque linéairement à l'échelle même pour un lot de 64.)

<!--en:003645d0-->
## Résultats

<!--en:252c39a3-->
Récapitulons maintenant côte à côte toutes les optimisations mono-GPU, vérifions que le pas final entraîne toujours convenablement le modèle et détaillons la répartition du temps restant.

<!--en:2027c912-->
### Comparaison cumulative

<!--en:3e1a2793-->
Le tableau ci-dessous énumère dans l'ordre les configurations sur un seul GPU. Chaque rapport `step` est mesuré relativement à la ligne qui le précède, `total` indique l'accélération cumulée par rapport à la référence, et la sauvegarde sélective des activations figure sous la ligne de séparation en tant que branche non conservée. `TFLOP/s` convertit le débit en cadence arithmétique à raison de $6\text{ FLOPs}$ par paramètre et par jeton, et `MFU` divise cette cadence par la crête bf16 de $165.2\text{ TFLOP/s}$ de la RTX 4090 (*taux d'utilisation des FLOP du modèle* (model FLOPs utilization), :citet:`chowdhery2022palm` ; l'exercice :exref:`ex_ft-mfu` y ajoute les FLOP des scores d'attention).

<!--en:45c016b6-->
Cumulées, les optimisations sur un seul GPU doublent le débit d'entraînement, atteignant environ 50 % de la crête bf16 de la RTX 4090. La quasi-totalité du gain provient de l'accélération des produits matriciels (bf16) et de la réduction du trafic mémoire qui les entoure (fusion de noyaux), tandis que la suppression du surcoût de l'hôte et l'agrandissement du mini-lot n'apportent chacun que quelques pour cent, exactement comme les profils le prédisaient.

<!--en:2913e8a1-->
Notons que chaque facteur d'accélération dépend de sa position dans la séquence (exercice :exref:`ex_ft-order`) ainsi que de l'équilibre matériel : sur un GPU plus rapide (ou avec un modèle plus petit), l'exécution sur le périphérique est plus brève, ce qui rend l'élimination du surcoût de lancement côté hôte nettement plus déterminante.

<!--en:e4b7c04f-->
### Vérification de l'entraînement

<!--en:9b5dbffe-->
Un débit supérieur ne sert à rien si une optimisation compromet silencieusement l'apprentissage. Nous vérifions l'exactitude de l'entraînement en formant deux modèles initialisés à l'identique (l'un avec le pas de référence, l'autre avec le pas final compilé en bf16) sur les mêmes 200 mini-lots de 512 fenêtres ($\sim 13\text{M}$ de jetons), avec un échauffement linéaire du taux d'apprentissage sur 50 pas afin d'éviter les pics tardifs de perte d'AdamW (:numref:`sec_gpt`). Nous vérifions que les deux modèles concordent à moins de $0.15\text{ nats/byte}$ sur la perte moyenne des 20 derniers pas ainsi que sur la perte de validation (`d2l.lm_perplexity`, :numref:`sec_test_models`), et que tous deux battent la référence bigramme de $2.45\text{ nats/byte}$ établie à la :numref:`sec_gpt`.

<!--en:f5256a3c-->
Comparons maintenant les trajectoires de perte d'entraînement aux pas 1, 50, 100 et 200 ainsi que la moyenne sur les 20 derniers pas (`late`) et la log-perplexité de validation (`validation`), en vérifiant par assertion que les deux exécutions passent sous le seuil bigramme de $2.45\text{ nats/byte}$ et concordent à moins de $0.15\text{ nats/byte}$ :

<!--en:93c33b05-->
Les deux courbes partent de $\log 256 \approx 5.55$, restent étroitement superposées tout au long des 200 pas et atteignent des pertes de validation quasi identiques, nettement inférieures au seuil du modèle bigramme. Remarquons toutefois que 200 pas avec une taille du lot de 512 ($13\text{M}$ de jetons) aboutissent à une perte plus élevée que 1000 pas avec décroissance cosinus et une taille du lot de 64 ($8\text{M}$ de jetons) à la :numref:`sec_gpt` : le débit brut en jetons ne se confond pas avec le temps nécessaire pour atteindre une perte cible (exercice :exref:`ex_ft-target`).

<!--en:cc8329d4-->
### Bilan du pas final

<!--en:0ea6bf23-->
Enfin, `account` normalise les profils initial et final en millisecondes pour $8{,}192$ jetons, mettant en regard le temps réel total, le temps arithmétique idéal à la puissance de crête, le temps effectif des noyaux de produits matriciels et celui des noyaux hors produits matriciels.

<!--en:4eba1428-->
Pour $8{,}192$ jetons, le pas final consacre environ $7\text{ ms}$ aux produits matriciels (qui tournent à plus de 80 % de l'idéal bf16 de $5.7\text{ ms}$) et $5\text{ ms}$ aux noyaux limités par la bande passante mémoire qui les séparent : c'est un partage roofline classique où les contractions matricielles exécutent plus de 99 % des FLOP mais n'occupent qu'environ 60 % du temps :cite:`Ivanov.Dryden.Ben-Nun.ea.2021`. Comme ni une arithmétique plus rapide à elle seule (par exemple fp8) ni la suppression totale du trafic mémoire hors produits matriciels à elle seule ne peut diviser par deux un pas partagé entre $7\text{ ms}$ et $5\text{ ms}$, un nouveau doublement de vitesse ($2\times$) exigerait les deux simultanément.

<!--en:30ac03ff-->
## Résumé

<!--en:95040ba4-->
Un profil de noyaux identifie le goulet d'étranglement d'un pas d'entraînement et borne le gain de chaque optimisation candidate avant même son application : réduire le surcoût de lancement côté hôte économise au plus le temps d'inactivité du périphérique, la fusion de noyaux économise au plus le temps périphérique hors produits matriciels, et doubler le débit des cœurs tensoriels par réduction de précision procure une accélération comprise entre $1/(1 - f/2)$ et $2$ lorsque les produits matriciels occupent une fraction $f$ du pas. Comme l'élimination d'un goulet redistribue les parts restantes du pas, chaque optimisation doit faire l'objet d'une vérification d'équivalence numérique et d'une mesure cumulative. Sur une seule RTX 4090, le pas de notre GPT de 19 millions de paramètres a doublé de vitesse pour atteindre 45 à 50 % de MFU, porté presque entièrement par les produits matriciels en bf16 et la fusion de noyaux, laissant un pas final partagé à environ 60/40 entre des contractions matricielles proches de la crête et des noyaux limités par la bande passante mémoire. Enfin, le modèle de coût du parallélisme de données $t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k)$ a prédit aussi bien le ralentissement sur 2 GPU pour le pas court en fp32 ($22\text{ ms}$ de calcul face à $31\text{ ms}$ de all-reduce PCIe) que l'accélération d'environ $3\times$ sur 4 GPU pour le pas bf16 en lot de 512 ($90\text{--}100\text{ ms}$ de calcul face à $48\text{ ms}$ de all-reduce).

<!--en:2294243a-->
## Exercices

<!--en:94c0ab12-->
1. [code] **Taux d'utilisation des FLOP du modèle.** Le GPT de la :numref:`subsec_ft-subject` comporte $L = 6$ blocs de largeur $d = 512$ et une longueur de contexte $T = 128$. Aux arrondis de SwiGLU près, chaque bloc contient $12d^2$ poids dans ses produits matriciels, et l'entraînement coûte environ $6\text{ FLOPs}$ par poids et par jeton.
    1. Le produit des scores d'attention $\mathbf{Q}\mathbf{K}^\top$ et l'agrégation des valeurs sont des produits matriciels sans poids appris. Comptez leurs FLOP d'entraînement par jeton et par bloc (en prenant une passe arrière égale au double de la passe avant et en incluant les entrées masquées). Montrez que leur rapport aux FLOP liés aux poids vaut $T/(6d)$, puis évaluez ce rapport pour $T = 128$ et $T = 1{,}024$.
    1. Recalculez les colonnes `TFLOP/s` et `MFU` du tableau cumulatif en incluant les FLOP de l'attention, ainsi que la fraction de la crête native du format de chaque configuration ($165\text{ TFLOP/s}$ en bf16, $83\text{ TFLOP/s}$ en tf32).
    1. Citez 2 configurations ou noyaux de la :numref:`subsec_ft-rungs` pour lesquels les FLOP théoriques du modèle diffèrent des FLOP réellement exécutés par le matériel, et précisez le sens de chaque écart.
   :exlabel:`ex_ft-mfu`

<!--en:060568ca-->
1. [code] **Coût fixe d'un pas.** Modélisez la durée d'un pas bf16 pour une taille du lot de $B$ fenêtres par $t(B) = a + bB$, avec un coût fixe par pas $a$ et un coût par fenêtre $b$.
    1. Mesurez la durée du pas pour $B = 32, 64, 128, 256, 512$, ajustez $a$ et $b$ par moindres carrés et indiquez la fraction du pas à $B = 64$ expliquée par $a$.
    1. Le texte a estimé les mises à jour d'AdamW et les conversions de poids fp32/bf16 à $\sim 0.75\text{ ms/step}$. Quelle fraction de $a$ cela explique-t-il ? Identifiez d'autres travaux indépendants de $B$ et vérifiez-les à l'aide d'un profil à $B = 32$.
    1. Utilisez votre ajustement linéaire pour prédire le débit à $B = 1{,}024$ et $B = 2{,}048$, vérifiez si ces tailles tiennent dans $24\text{ GiB}$ de mémoire GPU et mesurez celles qui y tiennent.
   :exlabel:`ex_ft-fixed`

<!--en:04793dfa-->
1. [code] **Coût du recalcul.** La sauvegarde sélective des activations de la :numref:`subsec_ft-rungs` a fait mieux que l'estimation par comptage des FLOP et que l'estimation par chronométrage de la passe avant isolée.
    1. Profilez la passe avant isolée et le pas avec sauvegarde sélective à l'aide de `d2l.kernel_times`. Associez les noyaux ajoutés par la sauvegarde sélective à ceux de la passe avant isolée : lesquels réapparaissent à l'identique, et lesquels sont fusionnés dans les noyaux de la passe arrière ?
    1. Chronométrez la passe avant des 6 blocs seuls (en excluant les plongements et la couche de sortie) et recalculez la borne inférieure du débit.
    1. N'appliquez la sauvegarde sélective qu'à un bloc sur deux : prédisez le débit et la mémoire à partir de vos mesures avant l'exécution, puis mesurez et comparez.
   :exlabel:`ex_ft-remat`

<!--en:83fc8f10-->
1. [code] **Test de causalité.** Supposons qu'un noyau d'attention défectueux ignore silencieusement le masque causal.
    1. Expliquez pourquoi la perte d'entraînement, la perte sur les fenêtres de validation et le seuil bigramme de $2.45\text{ nats/byte}$ de la :numref:`subsec_ft-waterfall` échoueraient tous à détecter ce défaut si la référence et le modèle testé utilisaient tous deux ce noyau défectueux.
    1. Écrivez un test qui perturbe le dernier jeton d'entrée de chaque séquence d'un mini-lot et vérifie que les logits à toutes les positions antérieures demeurent inchangés à la tolérance numérique près. Exécutez-le sur `learner` ainsi que sur une copie dont l'attention omet le masque causal.

<!--en:e4357aea-->
1. **Débit contre temps jusqu'à la perte cible.** Le modèle de la :numref:`sec_batch_size` estime qu'un entraînement pour une taille du lot $b$ requiert $E(b) = E_{\min}(1 + b / b_{\textrm{noise}})$ exemples d'entraînement pour atteindre une perte cible, où $b_{\textrm{noise}}$ est l'échelle de bruit du gradient.
    1. Soit $\rho > 1$ le rapport de débit entre un lot de 512 et un lot de 64. Montrez que le lot de 512 atteint la perte cible en moins de temps réel si et seulement si
       $$b_{\textrm{noise}} > \frac{512 - 64\rho}{\rho - 1},$$
       puis évaluez ce seuil pour $\rho = 1.2$, $\rho = 1.7$ et la valeur $\rho$ mesurée à la :numref:`subsec_ft-waterfall`.
    1. Classez chaque modification de la :numref:`subsec_ft-rungs`, le parallélisme de données à passage à l'échelle faible et le passage à Muon (:numref:`sec_muon`) selon qu'ils modifient $E(b)$, le débit en jetons, ou les deux.
   :exlabel:`ex_ft-target`

<!--en:e2ef6486-->
1. [code] **Largeur 256.** Pour `num_hiddens=256`, `d2l.GPT` correspond à l'architecture entraînée à la :numref:`sec_gpt`.
    1. Pour la projection de sortie $\mathbf{W}_o$ multipliant une matrice $8{,}192 \times 256$ par une matrice $256 \times 256$, calculez l'intensité arithmétique en tf32 sur 4 octets et en bf16 sur 2 octets, placez ces deux points sur la courbe roofline de la RTX 4090 (:numref:`fig_roofline`) et prédisez l'accélération procurée par bf16 pour ce produit.
    1. Exécutez la référence et les 2 premières optimisations de la :numref:`subsec_ft-rungs` avec `num_hiddens=256`, profilez-les à l'aide de `profile` et `account`, puis comparez l'accélération mesurée sur les produits matriciels à votre prédiction roofline.
   :exlabel:`ex_ft-width`

<!--en:dcf15536-->
1. [code] **Ordre des modifications.** Chaque facteur d'accélération du tableau cumulatif dépend des optimisations appliquées avant lui.
    1. À l'aide du profil de référence et de la borne établie à la :numref:`subsec_ft-precision`, prédisez l'accélération obtenue en appliquant directement bf16 à la référence non compilée.
    1. Mesurez cette accélération et comparez-la à votre prédiction ainsi qu'à la ligne `+ bf16` du tableau cumulatif. Appliquez ensuite la compilation (deuxième ligne du tableau) par-dessus bf16 et expliquez le déplacement des deux rapports à l'aide des profils de noyaux.
   :exlabel:`ex_ft-order`

<!--en:3fecd44e-->
[Discussions](https://d2l.discourse.group/t/36793)

<!--en:6367036c-->
Étude de cas : accélérer un transformeur pas à pas<br>**bornes d'Amdahl guidées par le profilage · fusion et graphes CUDA · bf16 et FlashAttention · taille du lot · passage à l'échelle multi-GPU · MFU**

<!--en:4942df79-->
::: {.slide title="Un pas de GPT exige 6 ms de calcul mais en prend 25"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:d8e61ac9-->
- **Limite matérielle ($5.7\text{ ms}$) :** un pas du GPT à 6 blocs de largeur 512 ($N = 19\text{M}$, $n = 8{,}192$ jetons) effectue $6Nn \approx 0.93\text{ TFLOP}$, ce qui n'exige que $5.7\text{ ms}$ à $165.2\text{ TFLOP/s}$ (`bf16`).

<!--en:5f6a1f28-->
- **Référence `fp32` mesurée ($\sim 25\text{ ms}$) :** s'exécute $> 4\times$ plus lentement que le plancher de calcul `bf16` ($\sim 23\%$ de MFU).

<!--en:f5812e3c-->
- **Décomposition de l'écart de $19\text{ ms}$ :** environ $6\text{ ms}$ proviennent de la cadence des cœurs tensoriels en `tf32` par rapport à `bf16` ; les $\sim 13\text{ ms}$ restants résultent des noyaux non fusionnés limités par la bande passante et des délais de lancement.

<!--en:83e754d7-->
::: {.slide title="Choisir la largeur 512 : placer les produits matriciels au-dessus de I*"}

<!--en:b5d4a230-->
[Positionnement roofline]{.kicker}

<!--en:dc7dce8d-->
- **Franchissement du point de crête :** à $d = 512$ et $n = 8{,}192$ jetons, les projections des blocs atteignent $I = 125\text{--}185\text{ FLOP/B}$ en `tf32` ($> I^* = 82$) et $250\text{--}370\text{ FLOP/B}$ en `bf16` ($> I^* = 164$).

<!--en:9f2dd1c3-->
- **Rôle de la largeur 512 :** chaque GEMM reposant fermement sous le plafond de calcul, doubler la puissance $P$ des cœurs tensoriels de `tf32` à `bf16` divise directement par deux la durée des GEMM.

<!--en:7326e33b-->
::: {.slide title="Protocole expérimental et discipline de chronométrage de bout en bout"}

<!--en:8bf89114-->
[Rigueur du banc d'essai]{.kicker}

<!--en:f8177a47-->
Pour évaluer chaque optimisation sur un pied d'égalité, le banc d'essai maintient fixes le modèle, le pipeline de données et le protocole de chronométrage à tous les paliers :

<!--en:9e4b131a-->
- **Aucun bruit de transfert hôte :** l'intégralité du corpus d'octets WikiText-103 ($270\text{ MB}$) réside en DRAM GPU ; chaque pas tire des fenêtres aléatoires de $128$ octets directement sur le périphérique.

<!--en:8680a8c1-->
- **État des paramètres compact :** à $16\text{ B/param}$, l'état AdamW des $19\text{M}$ de paramètres n'occupe que $0.3\text{ GiB}$, sans accumulation de gradients ni partitionnement FSDP.

<!--en:d5793cd5-->
- **Mesure synchronisée multi-fenêtres (`tokens_per_second`) :** exécute $20$ pas d'échauffement suivis de $3$ fenêtres chronométrées de $50$ pas entre barrières de synchronisation, en rapportant la médiane en $\text{tokens/s}$, l'accélération incrémentale et la dispersion ($\textrm{range}/\textrm{median}$).

<!--en:685a067c-->
- **Validation numérique préalable :** chaque palier vérifie la concordance numérique (`allclose` sur les logits ou les mises à jour des poids) avant d'entrer dans le banc d'essai.

<!--en:146c8788-->
::: {.slide title="Borner la prochaine accélération à l'aide du profil précédent"}

<!--en:82dd7802-->
[Méthode prédictive]{.kicker}

<!--en:bbba3651-->
- **Bornes de lancement hôte et de fusion :** supprimer les temps morts de lancement borne l'accélération par $t_{\textrm{step}}/t_{\textrm{busy}}$, tandis que fusionner les noyaux hors produits matriciels ($t_{\textrm{other}}$) la borne par $t_{\textrm{step}}/t_{\textrm{products}}$.

<!--en:81b2f320-->
- **Précision (`tf32` $\to$ `bf16`) :** lorsque les GEMM occupent une part $f$ du pas, doubler leur cadence donne $\ge \frac{1}{1 - f/2}$ (jusqu'à $2.0\times$ lorsque le trafic mémoire des activations diminue aussi de moitié).

<!--en:28ab3e72-->
- **Taille de lot et recalcul :** passer de $B \to 8B$ n'amortit que le travail fixe de $40\text{ B/param}$ ($\le 1.05\times$), tandis que le recalcul coûte $+2N\text{ FLOPs/tok}$ ($\ge 0.75\times$).

<!--en:fc6fa6e9-->
::: {.slide title="Palier 0 (référence) : profiler le pas fp32 en mode immédiat" only="pytorch"}

<!--en:0605a104-->
[Profil de référence]{.kicker}

<!--en:dda1a5a5-->
Le profilage de la référence `float32` en mode immédiat (produits matriciels `tf32`, AdamW fusionné) pour une taille du lot de $64$ ($8{,}192$ jetons/pas) montre où passent les $\sim 25\text{ ms}$ :

<!--en:7fb32258-->
- **Diagnostic :** le GPU est actif pendant près de $100\%$ du pas de $25\text{ ms}$ (non limité par l'hôte), les produits matriciels occupant $\sim 64\%$ ($15.6\text{ ms}$) et les petits noyaux élément par élément ou de normalisation limités par la bande passante prenant les $\sim 36\%$ restants ($8.8\text{ ms}$).

<!--en:a4a97a53-->
- **Borne d'Amdahl pour la compilation :** même si la fusion et les graphes CUDA éliminaient *tous* les noyaux hors produits matriciels et délais de lancement, le pas descendrait au mieux de $25\text{ ms} \to 15.6\text{ ms}$ (**accélération $\le 1.6\times$**).

<!--en:a3489b5a-->
::: {.slide title="Palier 0 (référence) : profiler le pas fp32 compilé par JIT" only="jax"}

<!--en:0605a104-2-->
[Profil de référence]{.kicker}

<!--en:91fc2468-->
En JAX, le `train_step` de référence est déjà compilé avec `nnx.jit`, de sorte que XLA a déjà fusionné les chaînes d'opérations élément par élément :

<!--en:7e984dcb-->
- **Diagnostic :** le GPU est actif pendant $98\%$ du pas de $\sim 24\text{ ms}$, les produits matriciels prenant $\sim 65\%$ et les noyaux fusionnés de XLA (ainsi que l'attention XLA non fusionnée) occupant $\sim 35\%$.

<!--en:53786ec2-->
- **Borne d'Amdahl pour le surcoût hôte :** comme le périphérique n'attend l'hôte que pendant $2\%$ du pas à ce stade, alléger le lancement Python ne peut rapporter **au plus que $2\%$** sur ce palier, mais évite que l'hôte ne bride les paliers suivants une fois le temps périphérique réduit.

<!--en:bab59cb4-->
::: {.slide title="Palier 1 : fusion Inductor et rejeu de graphes CUDA" only="pytorch"}

<!--en:30e3014a-->
[Compilateur et rejeu]{.kicker}

<!--en:c5f8198c-->
La compilation du modèle via `torch.compile(model, dynamic=False, mode='reduce-overhead')` associe la fusion d'opérateurs d'Inductor au rejeu de graphes CUDA à formes statiques :

<!--en:b54fa128-->
- **Résultat (accélération de $1.16\times$) :** les logits concordent à $1.5 \times 10^{-5}$ près ; la fusion retranche $2.2\text{ ms}$ aux noyaux hors produits matriciels ($24.5 \to 22.3\text{ ms}$) et les graphes CUDA comblent $\sim 1\text{ ms}$ d'intervalles de lancement inter-noyaux.

<!--en:10160fb3-->
::: {.slide title="Palier 1 : éliminer le parcours de PyTree avec jit_partial" only="jax"}

<!--en:3110f490-->
[Suppression du surcoût hôte]{.kicker}

<!--en:6cffac25-->
Chronométrer un appel à vide via `nnx.jit` révèle que le parcours du graphe de références Python de `nnx.Module` et `nnx.Optimizer` consomme près de **$9\text{ ms}$ de temps CPU par pas** – masqué uniquement parce que le pas GPU dure $24\text{ ms}$ :

<!--en:768fbf32-->
- **`nnx.jit_partial(..., graph=False)` :** lie une seule fois l'état du modèle et de l'optimiseur en mode arborescent afin que chaque pas ne transmette que le mini-lot `(X, Y)`, abaissant le lancement hôte de $\sim 9\text{ ms}$ à $0.23\text{ ms}$ ($\sim 1\%$ de débit immédiat et suppression du plancher hôte de $9\text{ ms}$ pour les paliers suivants).

<!--en:356278b0-->
::: {.slide title="Profil après le palier 1 : les produits matriciels prennent les deux tiers"}

<!--en:9dbfbf5d-->
[Deuxième profil]{.kicker}

<!--en:9360717d-->
Le profilage effectué après le palier 1 montre un GPU occupé pendant $99\text{--}100\%$ du pas, les produits matriciels absorbant $f \approx 65\text{--}71\%$ du temps périphérique :

<!--en:cc2e20e9-->
- **Prédiction du palier 2 (précision mixte `bfloat16`) :** faire passer les GEMM sur cœurs tensoriels de `tf32` ($82.6\text{ TFLOP/s}$) à `bfloat16` ($165.2\text{ TFLOP/s}$) divise par deux le temps des produits matriciels.

<!--en:6ef42472-->
- **Bornes théoriques :** si *seuls* les produits matriciels ($f \approx 0.68$) doublent de vitesse, l'accélération vaut $\frac{1}{1 - f/2} \approx \mathbf{1.52\times}$ ; si les noyaux hors produits matriciels réduisent aussi de moitié leur trafic mémoire grâce aux activations sur 2 octets, elle s'approche de **$2.0\times$**.

<!--en:150996e3-->
::: {.slide title="Palier 2 : la précision mixte bf16 accélère le pas de 1,75×" only="pytorch"}

<!--en:cdef7d8b-->
[Précision réduite]{.kicker}

<!--en:33aebc4e-->
Activer `torch.autocast('cuda', torch.bfloat16)` exécute les couches linéaires et le noyau FlashAttention fusionné (`F.scaled_dot_product_attention`) en `bfloat16` tout en maintenant les poids maîtres, les normalisations, le flux résiduel et la perte en `float32` :

<!--en:191eb09d-->
- **Pourquoi $1.74\times$ s'inscrit nettement dans $[1.55\times, 2.0\times]$ :** les logits concordent à $0.2\%$ près (seuil $< 1\%$). L'accélération dépasse la borne de $1.55\times$ limitée aux produits matriciels car les GEMM `bfloat16` exploitent plus efficacement les cœurs tensoriels que `tf32` et les noyaux fusionnés intermédiaires déplacent des tenseurs `bfloat16` de 2 octets au lieu de tenseurs `float32` de 4 octets.

<!--en:ef455a2d-->
::: {.slide title="Pourquoi bf16 dépasse la borne d'Amdahl des seuls produits matriciels" only="pytorch"}

<!--en:1b42d278-->
[Précision et bande passante]{.kicker}

<!--en:b257f906-->
La décomposition du gain de $1.75\times$ procuré par `torch.autocast('cuda', torch.bfloat16)` met en évidence la façon dont la précision réduite accélère simultanément les deux régimes du modèle roofline :

<!--en:f8ce5e5f-->
- **Noyaux limités par le calcul (GEMM et FlashAttention) :** le débit de crête des cœurs tensoriels double de $82.6 \to 165.2\text{ TFLOP/s}$, et les opérandes sur 16 bits réduisent la pression sur les registres ainsi que les conflits de banques en mémoire partagée.

<!--en:98cdb17f-->
- **Noyaux limités par la bande passante (SwiGLU, plongements rotatifs, vues) :** réduire de moitié la taille des activations de $4\text{ B} \to 2\text{ B}$ divise par deux le trafic de lecture/écriture en DRAM pour chaque tenseur intermédiaire entre projections linéaires.

<!--en:31c9f879-->
- **Ce qui demeure en `float32` (empêchant un plein $2.0\times$) :** les poids maîtres, gradients et moments AdamW ($28\text{ B/param}$), les réductions RMSNorm, les additions du flux résiduel et les log-probabilités d'entropie croisée restent en 32 bits pour la stabilité numérique.

<!--en:b5d11595-->
::: {.slide title="Palier 2a : la précision mixte bf16 accélère les produits matriciels de 1,45×" only="jax"}

<!--en:cdef7d8b-2-->
[Précision réduite]{.kicker}

<!--en:d3d90e17-->
Appliquer `d2l.to_bf16` fixe `dtype=jnp.bfloat16` sur toutes les projections linéaires tout en conservant en `float32` les paramètres maîtres, les normalisations, les plongements et le flux résiduel :

<!--en:cac5dbca-->
- **Pourquoi `bf16` seul donne $1.45\times$ (conforme à la borne de $1.48\times$ des seuls GEMM) :** par défaut, `jax.nn.dot_product_attention` utilise une implémentation XLA qui matérialise la matrice d'attention complète $T \times T$ en DRAM.

<!--en:0815153d-->
::: {.slide title="Palier 2b : FlashAttention fusionné via cuDNN ajoute un facteur 1,35×" only="jax"}

<!--en:a672c839-->
[Attention sur puce]{.kicker}

<!--en:6cf45914-->
Les tenseurs Q, K et V étant désormais en `bfloat16` 16 bits, `jax.nn.dot_product_attention` peut basculer sur le noyau FlashAttention fusionné de cuDNN (`implementation='cudnn'`), qui découpe l'attention par tuiles en SRAM sur puce sans écrire la matrice de scores $T \times T$ en DRAM :

<!--en:d7abde49-->
- **Gain combiné `bf16` + FlashAttention ($\approx 1.96\times$) :** supprimer le trafic hors puce de la matrice d'attention accélère le pas d'un facteur supplémentaire de **$1.35\times$**, portant l'accélération cumulée (précision + attention) à près de $2\times$.

<!--en:25a9ab6c-->
::: {.slide title="Palier 3 : porter le mini-lot à 512 fenêtres"}

<!--en:05d74ae3-->
[Amortissement des coûts fixes]{.kicker}

<!--en:baa2b45f-->
Le GPU étant déjà actif à $100\%$, multiplier le lot par $8\times$ de $64 \to 512$ fenêtres ($65{,}536$ jetons/pas) ne peut amortir que le travail périphérique proportionnel au nombre de paramètres $N = 19\text{M}$ plutôt qu'au nombre de jetons $n$ :

<!--en:b31a5396-->
- **Trafic mémoire fixe par pas ($40\text{ B/param} = 0.76\text{ GB}$) :** AdamW fusionné lit et écrit $28\text{ B/param}$ (poids, gradient et deux moments `fp32`) et la précision mixte convertit poids et gradients entre `fp32` et `bf16` ($12\text{ B/param}$), soit $\sim 0.75\text{ ms}$ à $1\text{ TB/s}$ ($\sim 6\%$ d'un pas de $12.5\text{ ms}$ en lot de 64).

<!--en:9f9bf690-->
- **Prédiction (gain $\le 5\%$) :** amortir les $7/8$ de $0.75\text{ ms}$ prédit quelques pour cent de débit en plus, tout en allongeant le pas à $\sim 95\text{ ms}$ afin que le all-reduce multi-GPU puisse passer à l'échelle.

<!--en:9c4a6f4d-->
::: {.slide title="Profil pour un lot de 512 : 60 % de produits matriciels, 40 % de trafic mémoire"}

<!--en:8f9e500b-->
[Troisième profil]{.kicker}

<!--en:d35547f2-->
Pour une taille du lot de $512$, la mémoire des activations consomme $\sim 8\text{ GiB}$ (laissant libres les deux tiers des $24\text{ GiB}$ du GPU), et le profil révèle l'équilibre final sur un seul GPU :

<!--en:13bde0bc-->
- **Répartition du temps :** le GPU travaille pendant $100\%$ du pas de $\sim 91\text{--}100\text{ ms}$ ; les produits matriciels et l'attention fusionnée occupent **$\sim 57\text{--}60\%$** du pas, tandis que les noyaux fusionnés limités par la bande passante (RMSNorm, SwiGLU, RoPE et conversions `fp32`/`bf16`) absorbent les **$\sim 40\%$** restants.

<!--en:eb46cc5a-->
::: {.slide title="Test de branche : prédire le coût de la sauvegarde sélective des activations"}

<!--en:af7c9de0-->
[Prédiction de la sauvegarde sélective]{.kicker}

<!--en:747a1da8-->
Bien qu'une taille du lot de $512$ tienne aisément dans $24\text{ GiB}$, que se passe-t-il lorsqu'on active la sauvegarde sélective des activations par bloc (branche `kept=False`) ? La fraction de débit conservée se borne de deux façons :

<!--en:bb2f7699-->
1. **Par le nombre de FLOP :** recalculer la passe avant de chaque bloc durant la rétropropagation fait passer l'arithmétique des blocs de $6N \to 8N\text{ FLOPs/token}$, prédisant un débit relatif de $6/8 = \mathbf{0.75\times}$.

<!--en:1ec3079a-->
2. **Par la durée isolée de la passe avant ($t_{\textrm{fwd}}$) :** chronométrer la passe avant seule prédit une fraction $\frac{1}{1 + t_{\textrm{fwd}} / t_{\textrm{step}}} \approx \mathbf{0.76\text{--}0.77\times}$ du débit.

<!--en:5ddd43a2-->
::: {.slide title="Mesure de la sauvegarde sélective : la rematérialisation fusionnée bat le plancher théorique"}

<!--en:4e066523-->
[Mesure de la sauvegarde sélective]{.kicker}

<!--en:a8256335-->
Envelopper les 6 blocs transformeurs dans `Checkpointed` réduit de deux tiers la mémoire des activations ($7\text{--}9\text{ GiB} \to 2.6\text{--}3.2\text{ GiB}$) tout en conservant **$0.79\text{--}0.85\times$** du débit, au-dessus de la borne en FLOP ($0.75\times$) comme de la borne temporelle ($0.77\times$) :

<!--en:8560b614-->
- **Pourquoi le recalcul coûte moins qu'une passe avant isolée :** si les produits matriciels des blocs doivent être réexécutés intégralement ($+14\text{ ms}$), le compilateur fusionne les noyaux élément par élément recalculés (SwiGLU, RoPE, normalisations) directement dans les noyaux arrière qui les consomment, économisant l'essentiel de leurs $13\text{ ms}$ de trafic DRAM autonome.

<!--en:9f9d86d2-->
::: {.slide title="Cascade cumulative sur un GPU : accélération ~2× et 45–50 % de MFU"}

<!--en:432b13ec-->
[Résultats mono-GPU]{.kicker}

<!--en:9b18928c-->
Récapituler côte à côte tous les paliers mono-GPU permet de convertir le débit de jetons en `TFLOP/s` effectifs ($6N\text{ FLOPs/token}$) et en **taux d'utilisation des FLOP du modèle** ($\textrm{MFU} = \textrm{achieved FLOP/s} / 165.2\text{ TFLOP/s}$) :

<!--en:3188afaf-->
- **Enseignement clé :** les optimisations cumulées sur un seul GPU **doublent le débit ($\sim 2.0\text{--}2.1\times$)** et atteignent **$\sim 45\text{--}50\%$ de MFU** sur la RTX 4090, portées très majoritairement par les cœurs tensoriels `bfloat16` et la fusion des opérateurs et de l'attention.

<!--en:cc46e389-->
::: {.slide title="Prédire le passage à l'échelle multi-GPU à partir des temps de pas et de liaison"}

<!--en:d023c261-->
[Modèle de coût du parallélisme de données]{.kicker}

<!--en:fd3e0741-->
- **Coût fixe du all-reduce de $76\text{ MB}$ :** via le bus PCIe relayé par l'hôte ($\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$), synchroniser $19\text{M}$ de gradients `fp32` prend $31\text{ ms}$ ($k=2$) et $47\text{ ms}$ ($k=4$).

<!--en:06b282ed-->
- **Deux prédictions opposées :** pour un lot de $64$ ($t_{\textrm{step}}(1) \approx 22\text{ ms} < 31\text{ ms}$), passer à $k=2$ **ralentit** l'entraînement ($\sim 0.85\times$) ; pour un lot de $512$ ($t_{\textrm{step}}(1) \approx 95\text{ ms}$), $k=4$ atteint **$\approx 2.6\text{--}2.7\times$**.

<!--en:13e31eb0-->
::: {.slide title="Passage à l'échelle mesuré : perte en lot de 64, gain de 3× en lot de 512"}

<!--en:f5d70ecf-->
[Mesures multi-GPU]{.kicker}

<!--en:de0b14f3-->
L'exécution du parallélisme de données sur $k = 1, 2, 4$ GPU met à l'épreuve ces deux prédictions de signes opposés :

<!--en:c787a631-->
**Les deux prédictions se confirment :** le all-reduce isolé de $76\text{ MB}$ mesure $31\text{ ms}$ ($k=2$) et $48\text{ ms}$ ($k=4$). Pour un lot de $64$, l'ajout d'un deuxième GPU ralentit l'entraînement ($\sim 0.85\text{--}0.95\times$) ; pour un lot de $512$ en `bfloat16`, $4$ GPU atteignent **$\sim 2.9\text{--}3.2\times$ le débit d'un seul GPU** ($\sim 1.9\text{--}2.3\text{M tokens/s}$, soit **$6\text{--}7\times$ la référence mono-GPU**), le recouvrement par compartiments durant la passe arrière procurant la marge au-dessus du plancher sans recouvrement.

<!--en:31f4b0f0-->
::: {.slide title="Validation de bout en bout : reproduire la convergence de référence"}

<!--en:1b718c47-->
[Vérification numérique]{.kicker}

<!--en:b3724792-->
Un pas mono-GPU $2\times$ plus rapide n'est valide que s'il apprend la même représentation que la référence `float32`. Deux modèles initialisés à l'identique (l'un avec `baseline`, l'autre avec `final`, `+ batch 512` en `bf16`) sont entraînés exactement sur les mêmes $200$ mini-lots de $512$ fenêtres ($\sim 13\text{M}$ de jetons, avec un échauffement linéaire du taux d'apprentissage sur 50 pas) :

<!--en:cc303f68-->
- **Critère validé :** les deux courbes partent de $\ln 256 \approx 5.55$, restent à moins de $0.05\text{ nats/byte}$ l'une de l'autre sur les $200$ pas et atteignent la même perte de validation ($1.5\text{--}1.6$, bien sous le seuil bigramme de $2.45$).

<!--en:f8e15f48-->
::: {.slide title="Débit brut contre temps jusqu'à une perte cible"}

<!--en:0724e344-->
[Précaution d'optimisation]{.kicker}

<!--en:1b2049e1-->
- **Taille critique du lot ($b_{\textrm{noise}}$) :** s'entraîner avec une taille du lot $b$ requiert $E(b) = E_{\min}(1 + b/b_{\textrm{noise}})$ jetons au total pour atteindre une perte de validation cible.

<!--en:5c9e839a-->
- **Rendements décroissants au-delà de $b_{\textrm{noise}}$ :** lorsque $b \gg b_{\textrm{noise}}$, des estimations de gradient moins bruitées font progresser les paramètres de presque la même quantité par pas que des lots plus petits, exigeant davantage de jetons au total.

<!--en:439dbb09-->
- **Règle système :** les accélérations à taille du lot constante (`compile`, `bf16`, FlashAttention, parallélisme de données à passage à l'échelle fort) réduisent toujours le temps jusqu'à la perte cible ; augmenter le lot n'aide que tant que $b \lesssim b_{\textrm{noise}}$.

<!--en:996ef7e6-->
::: {.slide title="Comptabilité à la milliseconde près du pas final"}

<!--en:3f4b8d66-->
[Bilan final]{.kicker}

<!--en:3d782c87-->
Normaliser les profils de noyaux en millisecondes pour $8{,}192$ jetons rend compte de chaque milliseconde des pas initial et final face au temps idéal de crête des cœurs tensoriels ($5.7\text{ ms}$ en `bf16`, $11.3\text{ ms}$ en `tf32`) :

<!--en:b86ac196-->
- **Pourquoi le pas final tourne à $\sim 45\text{--}50\%$ de MFU ($11.4\text{--}12.5\text{ ms}$ contre $5.7\text{ ms}$ idéal) :**
  - **Produits matriciels ($\sim 7\text{ ms}$) :** tournent à **$> 80\%$ de la crête matérielle de $5.7\text{ ms}$** tout en exécutant $> 99\%$ de l'arithmétique totale.
  - **Noyaux limités par la bande passante ($\sim 5\text{ ms}$) :** normalisations, SwiGLU, RoPE, conversions de type et AdamW effectuent $< 1\%$ des FLOP mais consomment **$\sim 40\%$ du temps du pas** à déplacer des octets en DRAM.

<!--en:a2c01b60-->
::: {.slide title="Vérification des acquis : bornes d'Amdahl, passage à l'échelle et étapes suivantes"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:fca6ba74-->
À partir du bilan final en millisecondes ($7\text{ ms}$ dans les produits matriciels proches de la crête `bf16` + $5\text{ ms}$ dans les noyaux hors produits matriciels limités par la bande passante $= 12\text{ ms}$ pour $8{,}192$ jetons), répondre aux 3 questions suivantes :

<!--en:79c0bc38-->
1. Si l'on fait passer les produits matriciels de `bfloat16` ($165\text{ TFLOP/s}$) à `fp8` ($330\text{ TFLOP/s}$), divisant par deux leur durée de $7\text{ ms} \to 3.5\text{ ms}$ tout en laissant inchangées les $5\text{ ms}$ des noyaux hors produits matriciels. Quelle est l'accélération du pas ?

<!--en:1e38a92b-->
2. Inversement, si des méga-noyaux écrits sur mesure fusionnent et éliminent la *totalité* des $5\text{ ms}$ de trafic mémoire hors produits matriciels tandis que les produits matriciels `bfloat16` restent à $7\text{ ms}$. Quelle est l'accélération du pas ?

<!--en:3beb5653-->
3. Que faudrait-il réunir pour obtenir un nouveau **gain de $2\times$ sur un seul GPU** ($12\text{ ms} \to 6\text{ ms}$) ?

<!--en:557b98b6-->
**Réponses :**

<!--en:8315a2cc-->
1. **Produits matriciels `fp8` seuls :** la durée du pas passe de $12\text{ ms} \to 3.5 + 5.0 = 8.5\text{ ms}$, soit une accélération de **$12 / 8.5 \approx 1.41\times$** (bien loin de $2\times$).

<!--en:2c0988c6-->
2. **Élimination des noyaux hors produits matriciels seule :** la durée du pas passe de $12\text{ ms} \to 7.0\text{ ms}$, soit une accélération de **$12 / 7.0 \approx 1.71\times$** (également inférieure à $2\times$).

<!--en:ef94fe5f-->
3. **Les deux sont requis simultanément :** le pas de $12\text{ ms}$ se partageant à $58\%$ en calcul ($7\text{ ms}$) et à $42\%$ en bande passante ($5\text{ ms}$), le diviser par deux à $6\text{ ms}$ exige **à la fois** des produits matriciels `fp8` plus rapides ($7 \to 3.5\text{ ms}$) **et** un trafic mémoire d'activations réduit ou davantage fusionné ($5 \to 2.5\text{ ms}$).

<!--en:b533abd1-->
::: {.slide title="Résumé : optimisation pas à pas d'un transformeur" only="pytorch"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:4490ca8b-->
| Palier d'optimisation | Goulet ciblé | Prédiction d'Amdahl | Gain mesuré | Accélération cumulée / MFU |

<!--en:ae2491a1-->
| **0. Référence (`fp32`/`tf32`)** | Référence ($26\text{ ms}$ / $8192$ jetons) | – | $1.00\times$ | $1.00\times$ ($\sim 22\%$ MFU) |

<!--en:cc89345a-->
| **1. `torch.compile`** | Trafic hors GEMM et lancement hôte | $\le 1.6\times$ | $1.16\times$ | $1.16\times$ ($\sim 25\%$ MFU) |

<!--en:b0f8332c-->
| **2. `bf16` (FlashAttention déjà actif)** | GEMM sur cœurs tensoriels | $1.5\text{--}2.0\times$ | $1.74\times$ | $\approx 2.0\times$ ($\sim 44\%$ MFU) |

<!--en:e2f24d11-->
| **3. Lot $64 \to 512$** | Travail fixe de $40\text{ B/param}$ ($0.75\text{ ms}$) | $\approx 1.05\times$ | $1.02\times$ | **$\approx 2.1\times$ ($\sim 45\%$ MFU)** |

<!--en:79ab3dbb-->
| **Branche : sauvegarde sélective** | Mémoire des activations ($8.6 \to 3.2\text{ GiB}$) | $\ge 0.77\times$ | $0.85\times$ | Économie mémoire (non retenue) |

<!--en:d097122b-->
| **4. Parallélisme de données 4 GPU** | Plafond mono-GPU (all-reduce de $48\text{ ms}$) | $\approx 2.7\times$ (lot 512) | **$\approx 2.9\times$** sur 1 GPU | **$\approx 6\times$ face à la réf. 1 GPU** |

<!--en:d26f54f7-->
::: {.slide title="Résumé : optimisation pas à pas d'un transformeur" only="jax"}

<!--en:c5a222f8-2-->
[Points clés]{.kicker}

<!--en:4490ca8b-2-->
| Palier d'optimisation | Goulet ciblé | Prédiction d'Amdahl | Gain mesuré | Accélération cumulée / MFU |

<!--en:6ff94da4-->
| **0. Référence (`fp32`/`tf32`)** | Référence ($24\text{ ms}$ / $8192$ jetons) | – | $1.00\times$ | $1.00\times$ ($\sim 23\%$ MFU) |

<!--en:b76bb8c8-->
| **1. `jit_partial`** | Lancement côté hôte | $1.02\times$ | $1.01\times$ | $1.01\times$ ($\sim 24\%$ MFU) |

<!--en:df8dda23-->
| **2. `bf16` + attention fusionnée** | GEMM sur cœurs tensoriels et attention $T \times T$ | $1.5\text{--}2.0\times$ | $1.45\times$, puis $1.35\times$ | $\approx 2.0\times$ ($\sim 47\%$ MFU) |

<!--en:6c871822-->
| **3. Lot $64 \to 512$** | Travail fixe de $40\text{ B/param}$ ($0.75\text{ ms}$) | $\approx 1.05\times$ | $1.06\times$ | **$\approx 2.1\times$ ($\sim 50\%$ MFU)** |

<!--en:634cb76f-->
| **Branche : sauvegarde sélective** | Mémoire des activations ($7.4 \to 2.6\text{ GiB}$) | $\ge 0.76\times$ | $0.79\times$ | Économie mémoire (non retenue) |

<!--en:37d80bd8-->
| **4. Parallélisme de données 4 GPU** | Plafond mono-GPU (all-reduce de $48\text{ ms}$) | $\approx 2.6\times$ (lot 512) | **$\approx 3.2\times$** sur 1 GPU | **$\approx 7\times$ face à la réf. 1 GPU** |
