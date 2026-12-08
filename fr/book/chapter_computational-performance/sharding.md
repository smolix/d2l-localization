<!--en:bd41d179-->
# Partitionner l'état d'entraînement

<!--en:4cf89bb8-->
À la :numref:`sec_memory_precision`, nous avons vu qu'un entraînement avec Adam en fp32 stocke 16 octets par paramètre – 4 octets chacun pour le poids, son gradient et les deux estimations de moments d'Adam. Pour notre GPT à 18 blocs de 1 milliard de paramètres, cet état fixe remplit déjà 15,1 Gio sur une carte de 24 Gio avant même de lire un seul *jeton* (token), et le parallélisme de données (:numref:`sec_multi_gpu`, :numref:`sec_multi_gpu_concise`) réplique l'intégralité de ces 16 octets sur chaque GPU. Si nous doublons la profondeur de notre GPT à 36 blocs (1,92 milliard de paramètres, soit 28,6 Gio d'état), le parallélisme de données sur quatre GPU de 24 Gio ne permet pas davantage de l'entraîner qu'un GPU unique.

<!--en:f94066ad-->
Est-il possible d'entraîner sur $k$ GPU un modèle qu'aucune carte isolée ne peut contenir ? Oui, car un GPU n'a besoin des poids complets d'un bloc que pendant l'exécution de la passe avant ou de la passe arrière de ce bloc précis, et il n'a jamais besoin du vecteur complet des gradients ni de l'état complet de l'optimiseur. Chacun des $k$ GPU peut donc ne stocker qu'une fraction $1/k$ des poids, des gradients et des moments de l'optimiseur, rassembler à la volée les poids de chaque bloc juste avant son exécution, puis réduire et disperser (reduce-scatter) les gradients de chaque bloc dès qu'ils sont produits.

<!--en:8cc4f943-->
Vérifions d'abord sur un périphérique méta ne stockant que les formes que les $16N$ octets de l'état d'entraînement du GPT à 36 blocs dépassent la capacité de 24 Gio d'une seule RTX 4090 :

<!--en:4617892b-->
## Partitionner l'état de l'optimiseur, les gradients et les poids

<!--en:b6eaf86a-->
Dans le parallélisme de données standard, les $k$ GPU conservent des copies identiques des estimations de moments d'Adam et effectuent des mises à jour identiques de l'optimiseur. La famille d'algorithmes *ZeRO* (Zero Redundancy Optimizer) :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` élimine cette redondance en trois niveaux cumulatifs (:numref:`tab_mgp-zero`) :

<!--en:c943fe60-->
* **ZeRO niveau 1** ne partitionne que l'état de l'optimiseur : chaque GPU détient les deux moments d'Adam pour une fraction $1/k$ des paramètres ($8 + 8/k$ octets/paramètre). Au lieu d'un all-reduce ($=\text{reduce-scatter} + \text{all-gather}$, :numref:`subsec_mg-ring`), les GPU exécutent un reduce-scatter sur les gradients afin que chacun reçoive le gradient sommé correspondant à son fragment $1/k$, mette à jour ses propres paramètres, puis reconstitue l'ensemble des poids mis à jour par un all-gather – déplaçant exactement le même volume d'octets que le parallélisme de données.

<!--en:2371aa8f-->
* **ZeRO niveau 2** partitionne également les gradients ($4 + 12/k$ octets/paramètre) : dès qu'un compartiment de gradients est rempli au cours de la passe arrière, il fait aussitôt l'objet d'un reduce-scatter et les fragments de gradients $1 - 1/k$ appartenant aux autres GPU sont libérés, là encore sans le moindre octet de communication supplémentaire par rapport au parallélisme de données.

<!--en:146dff2a-->
* **ZeRO niveau 3**, ou *parallélisme de données entièrement partitionné* (fully sharded data parallelism, FSDP) :cite:`Zhao.Gu.Varma.ea.2023`, *partitionne* (shards) aussi les poids ($16/k$ octets/paramètre). Avant l'exécution d'un bloc lors de la passe avant ou de la passe arrière, un all-gather assemble ses poids complets ; sitôt le bloc achevé, les fragments de poids non détenus en propre sont libérés et les gradients du bloc sont agrégés et répartis par reduce-scatter (:numref:`fig_fsdp_lifecycle`).

<!--en:d07e7ede-->
:État d'entraînement conservé par GPU à l'issue de la passe arrière, avec Adam en fp32 sur $k$ GPU, ainsi que pour le GPT à 36 blocs de 1,92 milliard de paramètres à $k = 2$.

<!--en:f160e345-->
| détenu par chaque GPU | poids | gradients | état d'Adam | octets par paramètre | GPT, $k = 2$ |

<!--en:4978c5e7-->
| parallélisme de données | tous | tous | tout | 16 | 28,6 Gio |

<!--en:6fb3025f-->
| ZeRO niveau 1 | tous | tous | $1/k$ | $8 + 8/k$ | 21,4 Gio |

<!--en:654ca3e8-->
| ZeRO niveau 2 | tous | $1/k$ | $1/k$ | $4 + 12/k$ | 17,9 Gio |

<!--en:6891dea4-->
| ZeRO niveau 3 (FSDP) | $1/k$ | $1/k$ | $1/k$ | $16/k$ | 14,3 Gio |

<!--en:b6fcf1f3-->
![Cycle de vie des poids d'un bloc sous FSDP sur un GPU. Entre deux utilisations, le bloc demeure partitionné et chaque GPU n'en conserve qu'une fraction $1/k$ ; les autres blocs restent partitionnés tout au long du calcul. Un all-gather assemble le bloc complet pour sa passe avant, après quoi il est libéré. Un second all-gather le réassemble pour la passe arrière, après quoi il est de nouveau libéré tandis qu'un reduce-scatter laisse à chaque GPU sa part des gradients.](../img/mdl-perf-fsdp-lifecycle.svg)

<!--en:da477b88-->
Comme FSDP exécute deux all-gather (à l'aller et au retour) et un reduce-scatter portant sur $S = 4N$ octets par pas – soit trois phases collectives là où un all-reduce en anneau n'en comporte que deux – il déplace **$1.5\times$ le volume de communication du parallélisme de données**. Le :numref:`tab_collectives` récapitule les quatre opérations collectives fondamentales de l'entraînement parallèle, et la :numref:`fig_collectives` illustre les données déplacées par chacune entre deux GPU.

<!--en:51637ac0-->
![Les quatre opérations collectives vues comme mouvements de données entre deux GPU, avant et après exécution. Le GPU 0 part des blocs $a_0, a_1$ et le GPU 1 des blocs $b_0, b_1$ ; pour le all-gather, le GPU $g$ ne détient initialement que son propre fragment, le bloc $g$. Les blocs bruts sont figurés en bleu et les sommes en vert.](../img/mdl-perf-collectives.svg)

<!--en:48924402-->
:Opérations collectives sous-jacentes au parallélisme de données et à l'entraînement partitionné.

<!--en:cf05ac75-->
| opération collective | résultat détenu par chaque GPU | cas d'emploi |

<!--en:e0ced2ce-->
| all-reduce | la somme complète | gradients en parallélisme de données |

<!--en:3aa03358-->
| reduce-scatter | un fragment $1/k$ de la somme | gradients dans ZeRO et FSDP |

<!--en:3fbf4ab3-->
| all-gather | tous les fragments concaténés | poids dans ZeRO et FSDP |

<!--en:d1e3cb62-->
| all-to-all | une tranche distincte reçue de chaque GPU | routage des jetons dans les mélanges d'experts (:numref:`sec_moe`) |

<!--en:8c105a55-->
## Mémoire et communications

<!--en:4706d640-->
Prédisons le pic de mémoire et la durée d'un pas de notre GPT à 36 blocs sous FSDP sur $k = 2$ GPU, avec 2 séquences de 1024 jetons par GPU et la sauvegarde sélective des activations par bloc (:numref:`subsec_mp-checkpointing`).

<!--en:3b593ca0-->
* **Mémoire :** l'état d'entraînement partitionné occupe $16N/2 = 14.3$ Gio par GPU. Les activations sous sauvegarde sélective occupent environ 1 Mio/jeton (environ 2 Gio pour 2048 jetons), et un ou deux blocs temporairement rassemblés (environ 0,2 Go chacun) portent le pic mémoire à tout au plus **environ 17 Gio** par GPU – confortablement sous les 24 Gio disponibles.

<!--en:fa979f07-->
* **Communications :** chacune des trois phases collectives émet $(k-1)S/k$ octets par GPU, soit un temps total de communication égal à

  $$
  t_\textrm{comm} = \frac{3(k-1)}{k}\,S\,\beta_\textrm{link}.
  $$
  :eqlabel:`eq_fsdp_comm`

  Notons la propriété fondamentale de passage à l'échelle de FSDP : **ajouter des GPU divise par $k$ la mémoire d'état par GPU, mais le volume d'octets émis par chaque GPU à chaque pas croît de $1.5S$ (à $k = 2$) vers $3S$ (aux grandes valeurs de $k$)**. Seul le traitement d'un plus grand nombre de jetons par GPU ou l'emploi d'une interconnexion plus rapide permet de réduire la part des communications dans le pas.

<!--en:c38baa04-->
Mesurons d'abord $\beta_\textrm{link}$ sur un all-gather de 256 Mio entre $k = 2$ GPU :

<!--en:e71ed503-->
À l'aide de la valeur mesurée de $\beta_\textrm{link}$ et de la puissance crête tf32 de 82,6 TFLOP/s de la RTX 4090 (`peak_flops`), nous pouvons évaluer nos prédictions sur papier pour la mémoire d'état par GPU ($16N/k$), le temps de communication ($3(k-1)S\beta_\textrm{link}/k$) et le temps de calcul avec recalcul des activations ($8NbT/P$) :

<!--en:d8e4559b-->
À environ 2,2 Go/s de bande passante de bus via la mémoire hôte, déplacer $1.5S = 11.5$ Go par pas prend environ 5 s, alors que l'arithmétique sur les 2048 jetons ne requiert qu'environ 0,4 s. Comme 0,4 s de calcul ne sauraient masquer 5 s de communications, la durée du pas doit avoisiner 5 s.

<!--en:ccdcccea-->
## Entraînement partitionné sur deux GPU

<!--en:33e0eb2b-->
Exécutons maintenant le pas partitionné du GPT à 36 blocs sur deux GPU, en construisant le modèle de telle sorte qu'aucun des deux GPU ne matérialise jamais d'un seul tenant les 28,6 Gio d'état.

<!--en:104ab75c-->
En PyTorch, nous construisons le modèle sur le périphérique `'meta'`, enveloppons chaque bloc sous sauvegarde sélective ainsi que le modèle racine avec `fully_shard` issu de `torch.distributed.fsdp`, ne matérialisons que les fragments propres au rang courant via `model.to_empty(device=device)`, puis les initialisons sur place.

<!--en:982e1a82-->
Lançons à présent `TRAIN_FSDP` sur $k$ processus avec `d2l.torchrun` et relevons sur le rang 0 le pic de mémoire allouée (`peak_bytes`), la durée des pas (`times`) et le temps consacré aux communications NCCL (`comm`) :

<!--en:b010f490-->
En JAX, `fsdp_sharding` partitionne chaque tenseur de paramètres le long de son premier axe divisible par $k$ (`P('data')`), et `create` applique cette contrainte de partitionnement afin que chaque GPU n'initialise que ses propres fragments de `model` et de `opt` :

<!--en:f2a1ce6c-->
Nous enveloppons ensuite chaque bloc dans `nnx.remat` pour la sauvegarde sélective des activations, contraignons la sortie d'activations de chaque bloc dans `loss_fn` à demeurer partitionnée selon le lot (`data`) afin que XLA émette automatiquement les all-gather et reduce-scatter de FSDP, et effectuons une donation de tampons sur `model` et `opt` dans `train_step` pour que l'état mis à jour écrase sur place les anciens fragments :

<!--en:abe6c0d1-->
Avant d'exécuter le pas, nous compilons `train_step` sur un lot de jetons partitionné `X` de forme $(kb, T)$ et interrogeons `compiled.memory_analysis()` afin de vérifier l'empreinte mémoire par GPU de l'état donné et des tampons temporaires :

<!--en:e7939c2f-->
Pour vérifier que XLA a bien émis les opérations collectives FSDP attendues, `collective_megabytes` analyse le texte HLO compilé et totalise par GPU le volume d'octets produits par chaque type d'opération collective :

<!--en:273274b6-->
Le décompte des opérations collectives dans `compiled` confirme que `all-gather` (deux fois par pas) et `reduce-scatter` (une fois par pas) déplacent exactement les volumes d'octets prédits :

<!--en:166f61d5-->
Préchauffons maintenant `train_step`, chronométrons trois répétitions et profilons le pas afin de relever le temps de communication NCCL (`comm`) ainsi que le pic de mémoire sur le périphérique (`peak_bytes`) :

<!--en:1148a2a5-->
Rapportons enfin le pic mémoire mesuré par GPU, la durée médiane du pas et le temps passé dans les noyaux de communication NCCL sur le GPU 0 :

<!--en:a083b8f3-->
Les deux GPU hébergent le modèle à 36 blocs avec un pic d'environ 16 Gio par carte (en deçà de notre borne de 17 Gio), et chaque pas dure environ 5,5 s, le GPU 0 passant plus de 90 % du pas dans les noyaux de communication NCCL – à moins d'un sixième près de notre prédiction sur papier de 5 s. Sur NVLink 5 (900 Go/s par direction), ces mêmes 11,5 Go d'opérations collectives ne prennent qu'environ 13 ms, soit moins d'un trentième des 0,4 s de calcul.

<!--en:57aba994-->
Cette comparaison éclaire également *quand* recourir au partitionnement : un modèle dont l'état d'entraînement tient sur un seul GPU en compagnie d'un micro-lot raisonnable (comme notre GPT à 18 blocs) s'entraîne beaucoup plus vite par parallélisme de données couplé à l'accumulation de gradients (qui ne communique qu'une seule fois par pas global) qu'avec FSDP sur bus PCIe (qui rassemble de nouveau tous les poids deux fois à chaque micro-lot).

<!--en:30ac03ff-->
## Résumé

<!--en:d634531c-->
Le parallélisme de données réplique l'intégralité des $16N$ octets de l'état d'Adam en fp32 sur chaque GPU. ZeRO répartit cet état entre $k$ GPU : le niveau 1 partitionne les moments de l'optimiseur ($8 + 8/k$ octets/paramètre) et le niveau 2 partitionne également les gradients ($4 + 12/k$ octets/paramètre), tous deux déplaçant exactement les mêmes $2(k-1)S/k$ octets par pas qu'un all-reduce en anneau. Le niveau 3 (FSDP) partitionne en outre les poids ($16/k$ octets/paramètre), rassemblant les poids de chaque bloc lors de la passe avant et de la passe arrière et appliquant un reduce-scatter aux gradients pour un volume de communication égal à $1.5\times$ celui du parallélisme de données ($3(k-1)S/k$ octets par GPU). Ce partitionnement permet à deux GPU de 24 Gio d'entraîner un GPT à 36 blocs dont l'état de 28,6 Gio ne tient sur aucune des deux cartes prise isolément.

<!--en:2294243a-->
## Exercices

<!--en:93e21771-->
1. **Coût du partitionnement.** ● Exprimez le volume de communication par GPU et par pas en multiples de $S = 4N$, le nombre d'octets d'un jeu complet de poids ou de gradients en fp32.
    1. Une variante de ZeRO niveau 3 conserve en mémoire chaque bloc rassemblé depuis sa passe avant jusqu'à la fin de sa passe arrière. Quelle opération collective cette variante élimine-t-elle, et à quelle économie de mémoire du :numref:`tab_mgp-zero` renonce-t-elle ?
    1. FSDP en précision mixte rassemble les poids en bf16 par all-gather et répartit les gradients en bf16 par reduce-scatter tout en conservant sur chaque GPU les fragments maîtres des poids et des moments d'Adam en fp32. Comparez le volume d'octets transférés par pas au parallélisme de données en fp32, ainsi que sa mémoire par paramètre à la dernière ligne du :numref:`tab_mgp-zero`.
    1. Pour le GPT à 36 blocs sur $k = 2$ GPU au coût de liaison $\beta_\textrm{link}$ mesuré, combien de jetons par GPU un pas devrait-il traiter pour que le calcul avec sauvegarde sélective ($8N$ FLOP/jeton à 83 TFLOP/s) égale le temps de communication de l':eqref:`eq_fsdp_comm` ? Ces activations tiennent-elles sur la carte, et pourquoi l'accumulation de gradients n'aide-t-elle pas lorsque FSDP rassemble de nouveau les poids à chaque micro-lot ?

<!--en:1f9dc34e-->
2. [extended] **État d'optimiseur partitionné.** ● Implémentez ZeRO niveau 1 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` à la main en partant de `TRAIN_DDP` (:numref:`sec_multi_gpu_concise`) avec `torch.optim.Adam`.
    1. Répartissez les tenseurs de paramètres entre les rangs afin que chaque rang détienne environ $1/k$ des paramètres et n'exécute Adam que sur ses propres tenseurs, puis diffusez chaque tenseur mis à jour depuis son propriétaire à l'aide de `dist.broadcast`. Vérifiez que les paramètres coïncident avec ceux d'Adam complet sous DDP après plusieurs pas, et comparez cette approche à `torch.distributed.optim.ZeroRedundancyOptimizer`.
    1. Mesurez la mémoire GPU allouée et son pic pour $k = 2$ et $k = 4$ avec et sans partitionnement, puis comparez le volume total d'octets émis par le all-reduce DDP suivi des diffusions par propriétaire au schéma reduce-scatter suivi de all-gather du niveau 1.

<!--en:d13a5945-->
3. [code] **Parallélisme de tenseurs contre parallélisme de données.** ● Considérez le bloc MLP $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$ avec $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$ et $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$ réparti sur $k$ périphériques. Le parallélisme de tenseurs (:numref:`fig_splitting`, :cite:`shoeybi2019megatron`) découpe $\mathbf{W}_1$ par colonnes et $\mathbf{W}_2$ par lignes.
    1. Montrez que chaque périphérique peut calculer une sortie partielle de taille $n \times d$ sans communication et que la somme des $k$ sorties partielles redonne $\mathbf{Y}$. De quelle opération collective la passe avant a-t-elle besoin, et laquelle est requise lors de la passe arrière pour obtenir $\nabla_{\mathbf{X}}$ ?
    1. Comparez le nombre de valeurs émises par périphérique et par pas entre le parallélisme de tenseurs et le parallélisme de données, puis déterminez le nombre de jetons $n$ en deçà duquel le parallélisme de tenseurs transmet moins de données. Pourquoi le parallélisme de tenseurs reste-t-il néanmoins cantonné aux domaines NVLink rapides internes à un nœud ?
    1. En utilisant `parallelize_module` avec `ColwiseParallel()` et `RowwiseParallel()` sur un `DeviceMesh` 1D, comptez les opérations collectives des passes avant et arrière à l'aide de `CommDebugMode`.
   :exlabel:`ex_mgp-tensor`

<!--en:8f3c0a63-->
2. [extended] **État d'optimiseur partitionné.** ● Implémentez ZeRO niveau 1 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` de façon déclarative à partir de `train_step` (:numref:`sec_multi_gpu_concise`) avec `optax.adam`. Maintenez les paramètres du modèle répliqués (`P()`) et placez les feuilles de `nnx.state(opt)` à l'aide de `fsdp_sharding`.
    1. Assurez-vous que les paramètres demeurent répliqués à la sortie de `train_step` via `jax.sharding.reshard` si nécessaire, et vérifiez que les mises à jour sur plusieurs pas coïncident avec Adam répliqué.
    1. Inspectez le pas compilé à l'aide de `collective_megabytes` et comparez ses opérations collectives ainsi que sa mémoire vive et son pic pour $k = 2$ et $k = 4$ aux valeurs du :numref:`tab_mgp-zero`.

<!--en:7d3b57ef-->
3. [code] **Parallélisme de tenseurs contre parallélisme de données.** ● Considérez le bloc MLP $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$ avec $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$ et $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$ réparti sur $k$ périphériques. Le parallélisme de tenseurs (:numref:`fig_splitting`, :cite:`shoeybi2019megatron`) découpe $\mathbf{W}_1$ par colonnes (`P(None, 'data')`) et $\mathbf{W}_2$ par lignes (`P('data', None)`).
    1. Montrez que chaque périphérique peut calculer une sortie partielle de taille $n \times d$ sans communication et que la somme des $k$ sorties partielles redonne $\mathbf{Y}$. De quelle opération collective la passe avant a-t-elle besoin, et laquelle est requise lors de la passe arrière pour obtenir $\nabla_{\mathbf{X}}$ ?
    1. Comparez le nombre de valeurs émises par périphérique et par pas entre le parallélisme de tenseurs et le parallélisme de données, puis déterminez le nombre de jetons $n$ en deçà duquel le parallélisme de tenseurs transmet moins de données. Pourquoi le parallélisme de tenseurs reste-t-il néanmoins cantonné aux domaines NVLink rapides internes à un nœud ?
    1. Placez $\mathbf{W}_1$ avec `P(None, 'data')`, $\mathbf{W}_2$ avec `P('data', None)` et $\mathbf{X}$ répliqué sur un maillage `Auto`, compilez par JIT les passes avant et arrière, et inspectez les opérations collectives émises.
   :exlabel:`ex_mgp-tensor`

<!--en:f98d8942-->
4. **Préchargement du bloc suivant.** Lors de la passe avant sous FSDP, soit $g$ la durée du all-gather d'un bloc et $c$ sa durée de calcul. Sans recouvrement, $L$ blocs prennent un temps $L(g + c)$ ; le préchargement lance le all-gather du bloc $l + 1$ pendant que le bloc $l$ calcule.
    1. Montrez que le préchargement ramène la durée de la passe avant à $g + (L-1)\max(g, c) + c$, et expliquez pourquoi aucun ordonnancement ne peut faire mieux que $L\max(g, c)$.
    1. Évaluez $g$ et $c$ pour un bloc du GPT à 36 blocs ($50$ millions de paramètres, 2048 jetons/GPU, 83 TFLOP/s) sur la liaison PCIe de référence par rapport à NVLink 5 (900 Go/s), et indiquez le gain procuré par le préchargement sur chaque interconnexion.

<!--en:3ee51ae5-->
[Discussions](https://d2l.discourse.group/t/36886)

<!--en:214c5972-->
ZeRO et le parallélisme de données entièrement partitionné (FSDP)<br>**goulet de l'état 16N · niveaux 1 à 3 de ZeRO · all-gather et reduce-scatter · cycle de vie FSDP · compromis communications-mémoire**

<!--en:39dbafcc-->
::: {.slide title="Quand l'état des paramètres 16N dépasse à lui seul la mémoire du GPU"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:974ac1de-->
Doubler le GPT de 1 milliard de paramètres de $18$ à $36$ blocs (largeur $d = 2048$) engendre un modèle de $1.92\text{B}$ de paramètres dont l'état Adam en `float32` ($16N$ octets) ne tient plus sur une RTX 4090 de $24\text{ GiB}$ :

<!--en:842c633b-->
- **Pourquoi le parallélisme de données est impuissant :** DDP standard réplique l'intégralité des $16\text{ B/param}$ ($28.6\text{ GiB}$) sur chaque GPU, de sorte que quatre cartes de $24\text{ GiB}$ saturent leur mémoire avant même le premier jeton, tout comme une carte unique.

<!--en:05f1f61d-->
::: {.slide title="Pourquoi répliquer l'état complet sur k GPU est redondant"}

<!--en:5e1073f6-->
[Idée clé]{.kicker}

<!--en:9cd5c2c2-->
- **Poids ($\mathbf{W}_\ell$, $4\text{ B/param}$) :** requis uniquement pendant que le bloc $\ell$ exécute sa passe avant ou sa passe arrière.

<!--en:e8f295e3-->
- **Gradients ($\nabla\mathbf{W}_\ell$, $4\text{ B/param}$) :** requis uniquement entre la passe arrière du bloc $\ell$ et le pas de l'optimiseur.

<!--en:534d7df8-->
- **Moments d'Adam ($\mathbf{m}, \mathbf{v}$, $8\text{ B/param}$) :** consultés **exclusivement lors de la mise à jour élément par élément d'Adam** en fin de pas – chacun des $k$ GPU n'a besoin de détenir et de mettre à jour qu'une fraction $1/k$ des paramètres.

<!--en:5d82e95a-->
::: {.slide title="Les trois niveaux de ZeRO : mémoire par GPU selon le niveau"}

<!--en:8c793f18-->
[Taxonomie ZeRO]{.kicker}

<!--en:fc8e69f6-->
- **ZeRO-1 ($8 + 8/k\text{ B/param}$) :** partitionne les moments d'Adam $\mathbf{m}, \mathbf{v}$ entre les $k$ GPU ($21.4\text{ GiB}$ à $k=2$ pour le GPT de $1.92\text{B}$).

<!--en:2f13cd68-->
- **ZeRO-2 ($4 + 12/k\text{ B/param}$) :** partitionne moments et gradients ($17.9\text{ GiB}$ à $k=2$) pour le même volume de communication $2\,\frac{k-1}{k}S$ que DDP.

<!--en:cf1ff427-->
- **ZeRO-3 / FSDP ($16/k\text{ B/param}$) :** partitionne poids, gradients et moments ($14.3\text{ GiB}$ à $k=2$, libérant $\sim 10\text{ GiB}$ pour les activations).

<!--en:40665bcf-->
::: {.slide title="Primitives collectives au cœur de l'entraînement partitionné"}

<!--en:67dff45d-->
[Opérations collectives]{.kicker}

<!--en:66919a60-->
- **All-reduce en anneau = Reduce-Scatter + All-Gather :** décompose une somme de coût $\frac{2(k-1)}{k}S$ en deux demi-opérations collectives déplaçant chacune $\frac{k-1}{k}S$ octets.

<!--en:cdd8936a-->
- **Reduce-Scatter ($\text{Full } S \to \text{Summed } S/k$) :** additionne les gradients entre les GPU et remet le fragment $j$ au GPU propriétaire $j$.

<!--en:0cf1cef3-->
- **All-Gather ($\text{Shard } S/k \to \text{Full } S$) :** reconstitue les poids complets entre les GPU juste à temps pour une couche ou à l'issue d'une mise à jour partitionnée de l'optimiseur.

<!--en:218963e7-->
::: {.slide title="ZeRO niveau 1 : partitionner les moments sans surcoût réseau"}

<!--en:f2456114-->
[ZeRO niveau 1]{.kicker}

<!--en:ae23fc50-->
- **Insérer Adam entre les deux moitiés du all-reduce :** (1) appliquer un reduce-scatter aux gradients ($\frac{k-1}{k}S$), (2) mettre à jour sa part $1/k$ des poids avec sa part $1/k$ des moments d'Adam, (3) reconstituer les poids mis à jour par all-gather ($\frac{k-1}{k}S$).

<!--en:cea32378-->
- **Aucun octet supplémentaire communiqué :** le trafic total par GPU demeure égal à $\frac{2(k-1)}{k}S$, identique à DDP standard, tout en divisant par $k\times$ la mémoire des moments d'Adam.

<!--en:f2093eb9-->
::: {.slide title="ZeRO niveau 2 : reduce-scatter au fil de l'eau sur les gradients"}

<!--en:8d7acada-->
[ZeRO niveau 2]{.kicker}

<!--en:6c2247a7-->
Pourquoi conserver la totalité des $4N$ octets de gradients jusqu'à la fin de la passe arrière si chaque GPU ne met à jour que $1/k$ des paramètres ? **ZeRO niveau 2** intègre la libération des gradients directement dans la rétropropagation :

<!--en:f90afe4c-->
- **Reduce-scatter par compartiments durant `backward()` :** sitôt que la rétropropagation achève le calcul des gradients d'un bloc ou d'un compartiment, les GPU lancent immédiatement un **reduce-scatter** sur ce compartiment.

<!--en:9c3b5f14-->
- **Libération immédiate des fragments tiers :** chaque GPU ne conserve que la tranche $1/k$ sommée dont il est propriétaire et libère aussitôt les $(k-1)/k$ autres tranches avant le bloc arrière suivant.

<!--en:27e2a04b-->
- **Même volume de communication que DDP :** sur l'ensemble de la passe arrière et du all-gather final des poids, chaque GPU émet toujours $\frac{2(k-1)}{k}S$ octets au total sans jamais matérialiser simultanément le tenseur complet des gradients $4N$.

<!--en:f3e5680d-->
::: {.slide title="ZeRO niveau 3 (FSDP) : rassemblement et libération des poids par bloc"}

<!--en:939754cb-->
[Parallélisme entièrement partitionné]{.kicker}

<!--en:8f34fb2e-->
- **Partitionnement des poids (état total en $16N/k$) :** hors utilisation immédiate, chaque GPU ne stocke qu'une fraction $1/k$ des poids de chaque bloc.

<!--en:ecf1f68b-->
- **Cycle de vie d'un bloc :** avant l'exécution du bloc $\ell$ lors de la **passe avant**, un **all-gather** assemble ses poids complets dans un tampon temporaire aussitôt libéré à la sortie du bloc $\ell$. Lors de la **passe arrière**, un second **all-gather** réassemble les poids du bloc $\ell$, suivi d'un **reduce-scatter** des gradients du bloc $\ell$ et de la libération immédiate des poids.

<!--en:f3069360-->
::: {.slide title="Coût réseau de FSDP : 1,5× le volume du parallélisme de données"}

<!--en:cd44412f-->
[Modèle de communication]{.kicker}

<!--en:84b3ef16-->
- **Trafic égal à $1.5\times$ celui de DDP :** comme FSDP libère les poids rassemblés dès la fin de la passe avant, il paie un all-gather supplémentaire lors de la passe arrière ($3$ phases collectives contre $2$).

<!--en:bd6d5aef-->
- **Loi d'échelle quand $k$ augmente :** ajouter des GPU divise l'état mémoire permanent ($16N/k \downarrow$), tandis que la communication par GPU passe de $1.5\,S$ ($k=2$) vers $3S$ ($k \to \infty$).

<!--en:d3dd03aa-->
::: {.slide title="Mesurer la bande passante d'un all-gather entre deux RTX 4090"}

<!--en:37794ebb-->
[Calibrage de la liaison]{.kicker}

<!--en:60816398-->
Avant d'exécuter le GPT à 36 blocs sur $k = 2$ GPU, on calibre $\beta_{\textrm{link}}$ sur un all-gather de $256\text{ MiB}$ entre deux RTX 4090 :

<!--en:af7e39d8-->
- **Débit cohérent via relais hôte :** chaque GPU envoie $(k-1)/k = 1/2$ de la sortie de $256\text{ MiB}$ ($128\text{ MiB}$) à une bande passante de bus de $\sim 2.2\text{--}2.3\text{ GB/s}$ ($\beta_{\textrm{link}} \approx 0.43\text{--}0.45\text{ ns/B}$), conforme au débit du all-reduce nu mesuré à la §{sec_multi_gpu_concise}.

<!--en:378ce7de-->
::: {.slide title="Prédire mémoire, réseau et calcul pour le GPT de 1,9 Md"}

<!--en:649eb15a-->
[Prédiction du pas]{.kicker}

<!--en:d0078a9c-->
On prédit à présent le pic mémoire, le temps réseau et le temps de calcul d'un pas FSDP du GPT à 36 blocs et $1.92\text{B}$ de paramètres ($S = 4N = 7.7\text{ GB}$) sur $k = 2$ GPU avec $b = 2$ séquences de $T = 1{,}024$ jetons par GPU et sauvegarde sélective par bloc :

<!--en:ffae7134-->
- **Prédiction mémoire ($\le 17\text{ GiB} < 24\text{ GiB}$) :** état partitionné $16N/2 = 14.3\text{ GiB}$ + activations sous sauvegarde sélective ($\sim 1\text{ MiB/token} \times 2{,}048 \approx 2\text{ GiB}$) + 1 à 2 blocs rassemblés actifs ($\sim 0.4\text{ GiB}$) $\approx 16.7\text{ GiB}$.

<!--en:061ae86e-->
- **Prédiction temporelle ($\sim 5\text{ s}$ de réseau contre $0.4\text{ s}$ de calcul) :** à $k = 2$, chaque GPU transmet $1.5\,S = 11.5\text{ GB}$ sur la liaison PCIe à $2.2\text{ GB/s}$ ($\sim 5.0\text{ s}$), éclipsant les $0.4\text{ s}$ d'arithmétique `tf32` ($8N$ FLOP/jeton avec recalcul).

<!--en:297a373a-->
::: {.slide title="Initialisation sur périphérique méta et fully_shard dans PyTorch" only="pytorch"}

<!--en:98bce545-->
[FSDP dans PyTorch]{.kicker}

<!--en:43f4b79d-->
Pour éviter d'allouer à aucun moment l'état complet de $28.6\text{ GiB}$ sur un seul GPU au démarrage, on construit le modèle sur le périphérique `'meta'` sans empreinte mémoire, on partitionne chaque bloc avec `fully_shard` et l'on ne matérialise que les fragments locaux via `to_empty` :

<!--en:9a4fa79a-->
- **Pourquoi `fully_shard` enveloppe chaque bloc individuellement :** placer la frontière au niveau du bloc garantit qu'un seul bloc de $50\text{M}$ de paramètres ($\sim 200\text{ MB}$) est rassemblé à la fois, et non le modèle entier de $1.92\text{B}$ de paramètres.

<!--en:a01b2fe4-->
::: {.slide title="Éviter la saturation mémoire hôte au démarrage multi-processus de FSDP" only="pytorch"}

<!--en:081c51a0-->
[Discipline d'initialisation]{.kicker}

<!--en:e6288fc8-->
Lorsque `torchrun` lance $k$ processus travailleurs sur un même hôte, une initialisation naïve du modèle peut saturer la RAM hôte ou la VRAM GPU avant même que FSDP n'entre en jeu :

<!--en:d6b2012a-->
- **Piège 1 – Matérialiser sur le GPU avant `fully_shard` :** appeler `d2l.GPT(**config).to(device)` avant `fully_shard` alloue $4N = 7.7\text{ GB}$ sur la carte ; pour des modèles plus grands ($7\text{B+}$), cela déclenche immédiatement un dépassement de mémoire CUDA.

<!--en:25bbfbd2-->
- **Piège 2 – $k$ copies simultanées en RAM hôte :** si les $k = 8$ processus construisent et initialisent en même temps un modèle de $30\text{ GB}$ en RAM CPU, ils consomment $8 \times 30 = 240\text{ GB}$ de DRAM hôte.

<!--en:9474ff4b-->
- **Schéma de production :** construire sur `torch.device('meta')` $\to$ appliquer `fully_shard` par bloc $\to$ allouer le stockage local $1/k$ sur GPU avec `model.to_empty(device=device)` $\to$ initialiser ou charger les poids directement dans les `DTensor` partitionnés.

<!--en:bdf836d1-->
::: {.slide title="Partitionnement déclaratif des paramètres et activations en JAX" only="jax"}

<!--en:4307d10f-->
[FSDP en JAX]{.kicker}

<!--en:9256a6b5-->
En JAX, FSDP n'exige aucun code manuel d'all-gather ou de reduce-scatter : on partitionne chaque tenseur de paramètres selon son premier axe divisible par $k$ (`fsdp_sharding`) et l'on contraint la sortie d'activations de chaque bloc à rester partitionnée selon le lot (`P('data')`) :

<!--en:d7362e20-->
- Comme les poids d'un bloc sont partitionnés sur `'data'` et ses activations *aussi* sur `'data'`, XLA émet automatiquement un all-gather des poids avant le produit matriciel et un reduce-scatter des gradients des poids lors de la passe arrière.

<!--en:b42d90d7-->
- **Concordance exacte du trafic :** en taille de résultats HLO ($2 \times$ les octets émis à $k=2$), all-gather produit $2S \approx 15.0\text{ GB}$ ($S = 7.5\text{ GB}$ émis) et reduce-scatter produit $S/2 \approx 3.8\text{ GB}$ ($3.8\text{ GB}$ émis), soit $11.3\text{ GB} \approx 1.5\,S$ au total.

<!--en:c803ae9c-->
::: {.slide title="Inspecter le plan mémoire par GPU et la donation de tampons XLA" only="jax"}

<!--en:6be3765f-->
[Plan mémoire du compilateur]{.kicker}

<!--en:4b51524b-->
Interroger `compiled.memory_analysis()` avant même d'exécuter un seul pas confirme que le plan mémoire statique de XLA tient largement dans $24\text{ GiB}$ par GPU :

<!--en:30c55f2f-->
- **Donation de tampons (`donate_argnums=(0, 1)`) :** marque les anciens tampons partitionnés de poids et de moments d'Adam ($10.7\text{ GiB} = 12N/2$) comme réutilisables sur place pour le nouvel état ; sans donation, détenir simultanément l'ancien et le nouvel état durant la mise à jour de l'optimiseur exigerait $2 \times 10.7 = 21.4\text{ GiB}$ et saturerait la carte.

<!--en:f7c44630-->
::: {.slide title="Pas FSDP mesuré : pic à 16 Gio, 90 % de communications"}

<!--en:dbb2c465-->
[Vérification expérimentale]{.kicker}

<!--en:c62bb76c-->
L'exécution du pas sur le GPT à 36 blocs de $1.92\text{B}$ de paramètres sur deux RTX 4090 de $24\text{ GiB}$ confirme à la fois les prédictions mémoire et temporelles :

<!--en:02b7140a-->
- **La mémoire tient aisément :** chaque GPU culmine à **$\sim 16\text{ GiB}$** (sous la borne de $17\text{ GiB}$), entraînant un modèle à $28.6\text{ GiB}$ d'état qu'aucune carte ne pouvait accueillir seule.

<!--en:8f6ea900-->
- **Les communications dominent sur PCIe :** chaque pas dure **$\sim 5.5\text{ s}$**, le GPU 0 passant plus de **$90\%$ du pas ($\sim 5.0\text{ s}$) dans les noyaux de communication NCCL** contre seulement $\sim 0.4\text{ s}$ en arithmétique.

<!--en:b31c925b-->
::: {.slide title="FSDP sur PCIe relayé par l'hôte face à NVLink 5"}

<!--en:1c7e2089-->
[Sensibilité à l'interconnexion]{.kicker}

<!--en:92c65c19-->
- **PCIe 4.0 relayé par l'hôte ($\sim 2.2\text{ GB/s}$) :** déplacer $1.5\,S = 11.5\text{ GB}$ prend $\sim 5.0\text{ s}$ face à $0.40\text{ s}$ de calcul, laissant le pas massivement limité par la liaison ($\sim 7\%$ de part de calcul).

<!--en:580b942d-->
- **NVLink 4/5 ($450\text{--}900\text{ GB/s}$) :** ces mêmes $11.5\text{ GB}$ transitent en $13\text{--}26\text{ ms}$, en deçà du temps de calcul complet du pas sur ces GPU ($14\text{--}32\text{ ms}$ à la crête `bf16` des B200/H100).

<!--en:5f61af62-->
- **Préchargement des blocs :** recouvrir le all-gather du bloc $\ell+1$ avec le calcul du bloc $\ell$ masque intégralement les communications dès que $g \le c$.

<!--en:bd7a3f83-->
::: {.slide title="Quand partitionner contre répliquer avec accumulation de gradients"}

<!--en:69e9d074-->
[Guide de décision]{.kicker}

<!--en:4c286512-->
- **Quand l'état $16N$ tient (p. ex. GPT 1 Md sur $24\text{ GiB}$) :** préférer **DDP + accumulation de gradients** – les GPU ne communiquent qu'**une fois par pas global** à l'issue des $m$ micro-lots.

<!--en:9c457b05-->
- **Pourquoi FSDP perd sur PCIe avec accumulation :** FSDP libérant les poids après chaque bloc, il doit rassembler tous les poids **deux fois à chaque micro-lot** ($2m\times$ de trafic PCIe supplémentaire).

<!--en:a9e82535-->
- **Échelle de gradation :** DDP $\to$ ZeRO-1/2 $\to$ ZeRO-3 (FSDP) uniquement à mesure que la contrainte mémoire l'impose.

<!--en:82d02841-->
::: {.slide title="Vérification des acquis : mémoire ZeRO, trafic FSDP et liaisons"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:dedd14db-->
Analyser trois scénarios de partitionnement ($S = 4N$ : octets d'une copie complète en `float32` des poids ou des gradients) :

<!--en:f15dc987-->
1. $N = 4 \times 10^9$ paramètres ($16N = 64\text{ GB}$ d'état Adam `float32`) sur $k = 4$ GPU : combien de Go d'état chaque GPU détient-il à la fin de la passe arrière sous **DDP**, **ZeRO-1**, **ZeRO-2** et **ZeRO-3 (FSDP)** ?

<!--en:f7419112-->
2. FSDP en précision mixte conserve ses fragments maîtres en `float32`, mais exécute les all-gather de poids et reduce-scatter de gradients en `bfloat16` ($2\text{ B}$). Combien d'octets par GPU émet-il par pas comparé à DDP en `float32` ?

<!--en:a2522324-->
3. Lorsqu'on fait passer FSDP de $k = 2$ GPU à $k = 64$ GPU, de quel facteur évolue la mémoire d'état par GPU, et de quel facteur évolue le volume de communication par GPU et par pas ?

<!--en:557b98b6-->
**Réponses :**

<!--en:3da1bef2-->
1. **DDP ($16N$) :** $\mathbf{64\text{ GB}}$ ; **ZeRO-1 ($(8 + 8/k)N = 10N$) :** $\mathbf{40\text{ GB}}$ ; **ZeRO-2 ($(4 + 12/k)N = 7N$) :** $\mathbf{28\text{ GB}}$ ; **ZeRO-3 / FSDP ($16N/k = 4N$) :** $\mathbf{16\text{ GB}}$ par GPU.

<!--en:c582273f-->
2. **Moins de trafic que DDP en `float32` :** passer les opérations collectives en `bfloat16` divise par deux $S_{\textrm{comm}}$ de $4N \to 2N = S/2$, si bien que les 3 phases de FSDP déplacent $\frac{3(k-1)}{k} \frac{S}{2} = \mathbf{1.5\,\frac{k-1}{k}S}$ octets ($25\%$ d'octets *en moins* que les $\frac{2(k-1)}{k}S$ de DDP en `float32`).

<!--en:89b4cc07-->
3. **La mémoire est divisée par $32\times$** ($16N/2 \to 16N/64$), tandis que **la communication par GPU augmente de près de $2\times$** (passant de $3(1/2)S = 1.5\,S$ à $k=2$ à $3(63/64)S \approx 2.95\,S$ à $k=64$).

<!--en:9a53155d-->
::: {.slide title="Résumé : niveaux 1 à 3 de ZeRO et compromis de FSDP"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:d851a9dd-->
| Stratégie | Partitionné sur $k$ GPU | Mémoire / param. (Adam `fp32`) | Collectives par pas | Octets émis / GPU ($S = 4N$) |

<!--en:2e6299c4-->
| **DDP standard** | Mini-lot uniquement | $16\text{ B}$ | 1 All-reduce | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:7123e5aa-->
| **ZeRO niveau 1** | Moments de l'optimiseur ($\mathbf{m}, \mathbf{v}$) | $8 + \frac{8}{k}\text{ B}$ | 1 Reduce-Scatter + 1 All-Gather | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:62977595-->
| **ZeRO niveau 2** | Moments + gradients ($\nabla \mathbf{W}$) | $4 + \frac{12}{k}\text{ B}$ | Reduce-Scatter compartimenté + 1 All-Gather | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:4432a1a5-->
| **ZeRO niveau 3 (FSDP)** | Moments + gradients + poids ($\mathbf{W}$) | **$\frac{16}{k}\text{ B}$** | 2 All-Gather + 1 Reduce-Scatter | **$\frac{3(k-1)}{k}S < 3S$** |

<!--en:7014f3c6-->
| **FSDP comm. `bf16`** | Tout l'état (fragments maîtres `fp32`) | $\frac{16}{k}\text{ B}$ (+ bloc actif) | 2 All-Gather `bf16` + 1 RS `bf16` | $\frac{1.5(k-1)}{k}S < 1.5S$ |
