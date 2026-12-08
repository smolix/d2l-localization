<!--en:c310ce27-->
# Entraînement distribué de modèles

<!--en:31fbbddd-->
Les sections multi-GPU du :numref:`chap_performance` ont entraîné un ResNet et un GPT sur les quatre GPU d'une même machine en plaçant une copie complète du modèle sur chaque GPU, puis ont montré comment le partitionnement de l'état d'entraînement entre les GPU libère l'espace requis par un modèle qu'aucun GPU isolé ne pourrait contenir. Les modèles soumis à un *réglage fin* (fine-tuning) en conditions réelles sont souvent plus volumineux encore. Un modèle de langage de 7 milliards de paramètres, entraîné avec Adam, exige environ 112 GB pour ses poids, ses gradients et l'état de son optimiseur avant même de stocker la moindre activation : cela dépasse les 80 GB d'un H100, et entraîner un tel modèle à partir de zéro sur un seul GPU prendrait des années.

<!--en:b56d6631-->
Comment répartir l'état et les calculs d'un entraînement sur de nombreux accélérateurs, éventuellement répartis entre plusieurs machines, afin d'obtenir le même résultat en moins de temps ? Toute solution partitionne quelque chose : le lot, l'état d'entraînement, les couches ou la séquence. Chaque partition introduit des communications, et chaque travailleur supplémentaire constitue un point de défaillance de plus. Nous partons donc systématiquement d'une référence mesurée sur un seul accélérateur, puis ajoutons la technique la plus simple permettant de lever un goulet observé de mémoire ou de débit. Nous ordonnons ces techniques selon la limite que chacune repousse, les relions aux bibliothèques qui les implémentent en novembre 2026, et concluons par les pratiques d'exploitation qui permettent à un entraînement de plusieurs semaines d'aboutir.

<!--en:088b5d9f-->
## Formes de parallélisme

<!--en:0ff34f78-->
### L'échelle de passage à l'échelle

<!--en:d7bd8d9e-->
Chacune des techniques ci-dessous lève une limite de la précédente tout en ajoutant des communications ; nous les adoptons donc dans l'ordre, comme les barreaux successifs d'une échelle de montée en charge (:numref:`fig_tools_training_ladder`).

<!--en:55fbf3be-->
![Une échelle pragmatique de montée en charge progresse d'un seul accélérateur vers la réplication, le partitionnement d'état, puis la composition de parallélismes.](../img/tools-training-ladder.svg)

<!--en:19311187-->
1. **Un seul accélérateur** établit la référence : courbe de perte, *jetons* (tokens) ou exemples par seconde, pic mémoire et point de contrôle fiable.

<!--en:385fa20b-->
1. **Le parallélisme de données (DDP)** réplique le modèle sur chaque GPU, alimente chacun avec une tranche distincte du lot et calcule la moyenne des gradients après chaque passe arrière. C'est le bon choix tant que le modèle, les gradients et l'état de l'optimiseur tiennent sur un seul périphérique.

<!--en:e2839387-->
1. **Le parallélisme de données entièrement partitionné (FSDP)**, équivalent au niveau 3 de la famille ZeRO, partitionne les paramètres, les gradients et l'état de l'optimiseur entre les GPU et ne rassemble chaque couche qu'au moment où elle est utilisée (:numref:`subsec_mgp-fsdp`). Il divise par le nombre de GPU la mémoire d'état par périphérique et communique environ 1,5 fois plus de données que DDP.

<!--en:2d06d5b3-->
1. **Les parallélismes tensoriel, de pipeline, de contexte et d'experts** découpent respectivement l'intérieur de chaque couche, des groupes de couches consécutives, la dimension de séquence et les experts d'un mélange d'experts (:numref:`sec_moe`). Les grands systèmes composent plusieurs de ces axes, car aucun axe isolé ne passe suffisamment à l'échelle à lui seul.

<!--en:6c259180-->
Dans PyTorch, DDP et FSDP requièrent un lanceur et une enveloppe logicielle :

<!--en:4d947696-->
À l'intérieur de `train.py`, `DistributedDataParallel(model)` active DDP et `fully_shard(model)`, issu de `torch.distributed.fsdp`, active FSDP. Cette API, appelée FSDP2, représente chaque paramètre partitionné sous forme de `DTensor`, et PyTorch la recommande désormais par rapport à l'ancienne classe `FullyShardedDataParallel`. Dans JAX, les tableaux portent un placement `NamedSharding` défini sur un maillage de périphériques, et `jax.jit` compile automatiquement les communications collectives qu'impliquent ces placements (:numref:`sec_multi_gpu_concise`).

<!--en:9ffe9991-->
Le parallélisme tensoriel échange des activations au cœur de chaque couche, tandis que le parallélisme de pipeline n'envoie des activations qu'aux frontières entre étages. Dans l'*Ultra-Scale Playbook* de Hugging Face, fondé sur plus de 4000 entraînements allant jusqu'à 512 GPU, étendre le parallélisme tensoriel d'un nœud de 8 GPU à deux nœuds coûtait typiquement environ 43 % de débit, alors qu'étendre le parallélisme de pipeline de la même manière ne coûtait que 14 % même avec peu de micro-lots par pas. Maintenez par conséquent le parallélisme tensoriel à l'intérieur d'un même nœud, là où NVLink achemine son trafic, et affectez les communications collectives les plus volumineuses aux liaisons les plus rapides.

<!--en:a82e512b-->
Une identité demeure vraie à chaque barreau de l'échelle : la taille du lot vue par l'optimiseur est égale

<!--en:00a1b670-->
au lot par périphérique multiplié par le nombre de rangs parallèles en données et par le nombre de micro-lots accumulés par pas d'optimiseur. Modifier le nombre de GPU sans ajuster la taille du lot par périphérique ni le taux d'apprentissage modifie donc le problème d'optimisation lui-même. Deux règles supplémentaires régissent les données : les échantillonneurs distribués ne doivent pas dupliquer d'exemples, et l'évaluation doit agréger les métriques avec les bons dénominateurs. La violation de l'une ou de l'autre explique la plupart des écarts d'exactitude observés lors du passage en multi-GPU.

<!--en:1b9865b8-->
### Mémoire d'entraînement

<!--en:567a9a13-->
La plupart des tâches débordent d'un GPU unique parce que l'état d'entraînement n'y tient plus ; le premier calcul à poser est donc un budget mémoire (:numref:`fig_tools_training_memory`).

<!--en:1d117875-->
![Le partitionnement, la sauvegarde sélective des activations, l'accumulation et le déport réduisent chacun un terme mémoire différent au prix d'un surcoût distinct.](../img/tools-training-memory.svg)

<!--en:d6d93568-->
Le pic mémoire d'entraînement est la somme des paramètres, des gradients, de l'état de l'optimiseur, des activations, des tampons de communication et de la réserve de l'allocateur. Pour un modèle de 7 milliards de paramètres entraîné en BF16 avec Adam, les paramètres et les gradients occupent chacun 14 GB et les deux moments FP32 d'Adam occupent 56 GB. La copie maîtresse FP32 des paramètres conservée par l'entraînement en précision mixte ajoute 28 GB, soit un total de 112 GB, ou 16 octets par paramètre. Le modèle simplifié ci-dessous omet cette copie maîtresse de 28 GB (ce qui laisse $14 + 14 + 56 = 84\text{ GiB}$ d'état de modèle en reprenant directement ces valeurs en GiB) et y ajoute 18 GiB d'activations ainsi que 5 GiB de tampons temporaires ($107\text{ GiB}$ au total). Bien que schématique, il classe correctement les stratégies et s'exécute sans GPU :

<!--en:c47bf712-->
Un entraînement sans optimisation mémoire exige 107 GiB, au-delà de la capacité d'un H100 de 80 GB. DDP combiné à la sauvegarde sélective des activations exige encore 95 GiB sur chaque GPU : il réplique les 84 GiB d'état, et seules les activations diminuent. FSDP avec sauvegarde sélective des activations sur huit GPU divise l'état par huit et n'exige plus que 22 GiB par périphérique.

<!--en:f52d10b5-->
Chaque technique classique d'économie mémoire agit sur un terme précis de cette somme avec sa propre contrepartie. **La précision mixte** réduit le nombre d'octets occupés par certains tenseurs et opérations. **L'accumulation de gradients** exécute un micro-lot plus petit à chaque sous-pas tout en préservant le lot global de l':eqref:`eq_global_batch`, ce qui réduit la mémoire d'activations mais pas l'état du modèle. **La sauvegarde sélective des activations** (activation checkpointing) recalcule certaines activations lors de la rétropropagation ; le gain mémoire et le surcoût de calcul dépendent des activations conservées. **Le déport sur CPU ou NVMe**, tel que ZeRO-Offload dans DeepSpeed, déplace l'état hors de la mémoire de l'accélérateur au prix de transferts hôte-périphérique à chaque pas. **LoRA et QLoRA** n'entraînent que de petits adaptateurs de faible rang au lieu de l'ensemble des poids, éliminant l'essentiel des gradients et de l'état de l'optimiseur ; QLoRA stocke en outre les poids figés sur 4 bits, ce qui permet d'affiner un modèle 7B sur une seule carte de 16 GB. Combinez ces techniques à bon escient : des optimisations pertinentes isolément peuvent interférer avec la compilation, le recouvrement des communications ou la stabilité numérique.

<!--en:259e3520-->
## Bibliothèques logicielles

<!--en:7d406ca9-->
Au-delà d'un seul nœud, rares sont ceux qui réécrivent ces techniques à la main : des bibliothèques spécialisées les implémentent, et le choix entre elles découle avant tout de l'échelle du calcul. Les projets ci-dessous étaient activement maintenus et largement utilisés en novembre 2026 ; cette couche logicielle évoluant vite, vérifiez toujours les versions récentes d'un projet avant de l'adopter.

<!--en:33f5f6db-->
**Primitives intégrées à PyTorch.** Outre DDP et FSDP2, PyTorch propose des API de parallélisme tensoriel et de contexte bâties sur `DTensor` ainsi qu'une API de parallélisme de pipeline, `torch.distributed.pipelining`. Sa documentation les qualifie encore d'expérimentales ou de versions alpha. La plupart des outils de plus haut niveau présentés ci-dessous génèrent des appels vers ces primitives.

<!--en:fe24493f-->
**Pile Hugging Face.** `accelerate` lance un même script sur DDP, FSDP2 ou DeepSpeed par simple modification d'un fichier de configuration, sans toucher au code ; `transformers.Trainer` s'appuie dessus ; `peft` implémente LoRA et QLoRA ; et `trl` fournit des boucles d'entraînement pour le réglage fin supervisé, DPO et l'apprentissage par renforcement de type GRPO. Cette pile couvre la majorité des tâches de réglage fin sur un nœud unique ou une petite grappe.

<!--en:073dadb5-->
**DeepSpeed.** Propose les niveaux ZeRO 1–3 (partitionnement de l'état de l'optimiseur, puis des gradients, puis des paramètres) complétés par le déport sur CPU et sur NVMe. ZeRO a introduit le partitionnement d'état que FSDP2 intègre désormais directement, FSDP2 sachant lui aussi déporter l'état en mémoire CPU. DeepSpeed demeure le choix habituel lorsqu'une tâche déporte son état sur NVMe ou lorsqu'un autre framework s'appuie dessus.

<!--en:3ffc5da7-->
**Megatron Core et TorchTitan.** Bibliothèques destinées au préentraînement à grande échelle. Megatron Core, développé par NVIDIA, implémente les parallélismes tensoriel, de pipeline, de contexte et d'experts avec entraînement en FP8 et FP4 ; Megatron-LM constitue sa pile d'entraînement de référence. TorchTitan en est l'équivalent intégré à l'écosystème PyTorch : une pile de référence concise qui compose FSDP2 avec les parallélismes tensoriel, de pipeline, de contexte et d'experts, accompagnée de définitions de modèles incluant Llama 3 (405B) et DeepSeek-V3 ainsi que de mesures publiées jusqu'à 512 GPU. Tous deux conviennent aux modèles exigeant la composition simultanée de plusieurs formes de parallélisme.

<!--en:55007933-->
**Interfaces de réglage fin.** Unsloth a débuté par l'accélération de LoRA et QLoRA sur GPU unique grâce à des noyaux fusionnés, et couvre désormais aussi le réglage fin complet, GRPO et les configurations multi-GPU ; ses gains dépendent du modèle, de la longueur de séquence et du matériel. Axolotl pilote des réglages fins complets ou économes en paramètres sur un ou plusieurs nœuds à partir d'un simple fichier YAML, en s'appuyant sur FSDP2 ou DeepSpeed. LLaMA-Factory couvre un périmètre comparable avec une interface Web. Le projet `torchtune` de l'équipe PyTorch a quant à lui cessé son développement actif en 2025.

<!--en:dc2faa5a-->
**JAX.** MaxText constitue la pile de référence pour le préentraînement et le post-entraînement sur TPU comme sur GPU. Marin, qui s'entraîne à l'aide de Levanter, consigne l'intégralité de ses campagnes d'entraînement depuis les données brutes jusqu'au modèle final – expériences infructueuses comprises – et publie le code, les chaînes de traitement de données et les journaux afin que chacun puisse les reproduire.

<!--en:7c97c656-->
**Post-entraînement par apprentissage par renforcement.** veRL associe l'entraînement sous FSDP, FSDP2 ou Megatron à la génération de trajectoires via vLLM ou SGLang. OpenRLHF s'appuie sur Ray, DeepSpeed et vLLM.

<!--en:d0d1298e-->
### Outils selon l'échelle

<!--en:9ff3d72f-->
:Outils d'entraînement selon l'échelle visée (en novembre 2026)

<!--en:a4983b78-->
| Échelle | Tâche typique | Outil recommandé |

<!--en:c8af2005-->
| 1 GPU, ≥ 8 GB | réglage fin LoRA/QLoRA ≤ 8B | Unsloth, ou PEFT + Trainer |

<!--en:991f291b-->
| 1 nœud, 2–8 GPU | réglage fin complet jusqu'à ~30B, DDP/FSDP2 | Accelerate ou Axolotl |

<!--en:0a41747f-->
| quelques nœuds | grand réglage fin, petit préentraînement | FSDP2 + torchrun, DeepSpeed |

<!--en:ae7e196c-->
| nombreux nœuds | préentraînement à grande échelle, MoE | Megatron Core, TorchTitan, MaxText |

<!--en:9bb29cd5-->
| post-entraînement RL | chaînes GRPO/DPO | TRL (petite échelle), veRL/OpenRLHF (grande échelle) |

<!--en:25d603b1-->
Les tailles de modèles indiquées découlent directement des 16 octets par paramètre d'un réglage fin complet : huit GPU de 80 GB accueillent l'état d'environ 30B de paramètres tout en laissant de la marge pour les activations. Retenez la ligne la plus simple répondant aux contraintes mesurées, car chaque ligne inférieure du tableau alourdit la configuration.

<!--en:d6d63535-->
## Tolérance aux pannes sur les entraînements longs

<!--en:154ed00e-->
Un entraînement qui s'interrompt au dixième jour sans pouvoir reprendre n'a rien produit. À mesure que le nombre de travailleurs et la durée du calcul augmentent, les défaillances matérielles, réseau et logicielles deviennent banales : la reprise sur incident doit donc être conçue et testée au même titre que le reste de l'entraînement.

<!--en:4e6556dd-->
* **Sauvegarder des points de contrôle complets et atomiques.** Un point de contrôle permettant une reprise exacte réunit l'état du modèle et de l'optimiseur, le planificateur de taux d'apprentissage et le compteur de pas, la position dans le chargeur de données ainsi que l'état des générateurs aléatoires. Écrivez d'abord vers un chemin temporaire puis renommez le fichier une fois l'écriture achevée, afin qu'un arrêt brutal du processus d'entraînement en cours d'écriture ne détruise jamais le point de contrôle précédent ; conservez-en toujours plusieurs tant que leur restauration n'a pas été vérifiée. Les points de contrôle partitionnés (un fichier par rang) évitent d'avoir à rassembler un modèle dépassant la mémoire vive d'un seul hôte.

<!--en:f24f9752-->
* **Exercer la reprise à blanc.** Tuez volontairement la tâche, restaurez-la sur des travailleurs neufs et vérifiez que la perte, le numéro de pas et la position dans les données poursuivent leur trajectoire comme si aucune coupure n'avait eu lieu. Testez impérativement cette reprise avant de recourir à des instances préemptibles (:numref:`sec_cloud_instances`), dont les économies reposent entièrement sur la capacité à repartir après chaque interruption.

<!--en:99bf43c1-->
* **Maintenir les accélérateurs alimentés en données.** Profilez le chargement des données séparément du calcul : lectures sur le stockage, décodage et augmentation, segmentation en jetons et transferts de l'hôte vers l'accélérateur. Un GPU qui attend ses entrées plafonne à un faible débit, et ajouter des GPU à une tâche limitée par l'alimentation en données ne fait qu'accroître la contention sans accélérer l'entraînement.

<!--en:7ec275cf-->
* **Surveiller la convergence autant que la vitesse.** Une cadence élevée en jetons par seconde ne garantit rien quant à la décroissance de la perte. Journalisez les deux grandeurs, ainsi que le temps passé dans les opérations collectives et dans l'écriture des points de contrôle. Diagnostiquez les pannes distribuées en les reproduisant d'abord sur un seul processus, puis sur un nœud, puis sur plusieurs, en inscrivant le rang et le nom d'hôte sur chaque ligne de journal.

<!--en:2ec91de0-->
Ces pratiques rendent un entraînement redémarrable, mais chaque sauvegarde et chaque redémarrage consomment néanmoins du temps ; les exercices déterminent comment ce coût fixe la fréquence optimale de sauvegarde pour un taux de panne donné.

<!--en:30ac03ff-->
## Résumé

<!--en:dffc5f25-->
L'entraînement distribué partitionne le lot, l'état d'entraînement, les couches ou la séquence entre plusieurs travailleurs. En partant d'une référence mesurée sur un seul GPU, utilisez DDP tant que l'état du modèle tient en mémoire, passez à FSDP ou ZeRO dès qu'il la dépasse, et n'ajoutez les parallélismes tensoriel, de pipeline, de contexte ou d'experts que lorsque l'échelle du modèle l'impose, en confinant le parallélisme tensoriel – très gourmand en bande passante – à l'intérieur d'un nœud NVLink. Comme le pic mémoire est la somme de termes distincts, le partitionnement d'état, la sauvegarde sélective des activations, l'accumulation de gradients, le déport sur l'hôte et LoRA réduisent chacun un terme précis moyennant un coût prévisible en communication, en recalcul ou en transfert. En novembre 2026, les choix courants vont d'Unsloth ou PEFT sur un GPU unique à Accelerate ou Axolotl avec FSDP2 sur un nœud, Megatron Core, TorchTitan ou MaxText pour le préentraînement multi-nœuds, et TRL ou veRL pour le post-entraînement par apprentissage par renforcement. Les entraînements de plusieurs semaines aboutissent de façon fiable lorsque les points de contrôle sont complets et écrits de manière atomique, que la reprise est répétée à l'avance, que les chaînes de données suivent la cadence du calcul et que la convergence est journalisée en regard du débit.

<!--en:2294243a-->
## Exercices

<!--en:2c003954-->
1. **Taille du lot global.** Un préentraînement utilise des séquences de 4096 jetons et un lot global de $2^{22} \approx 4.2$ millions de jetons, soit 1024 séquences par pas d'optimiseur. Chaque GPU contient au plus 4 séquences par micro-lot.
    1. Pour $N_{\textrm{ranks}} \in \{32, 64, 128, 256\}$, choisissez $B_{\textrm{device}}$ et $N_{\textrm{accumulation}}$ dans l':eqref:`eq_global_batch` afin que le lot global demeure égal à 1024 séquences avec le moins de pas d'accumulation possible. Quel est le plus grand nombre total de travailleurs pouvant s'entraîner avec ce lot global par seul parallélisme de données ?
    1. Supposons qu'un micro-lot de 4 séquences prenne un temps $t_{\textrm{mb}}$ et que la réduction globale des gradients à la fin de chaque pas d'optimiseur prenne un temps $t_{\textrm{ar}}$, sans recouvrement. Exprimez la durée d'un pas d'optimiseur ainsi que le nombre de jetons par seconde et par GPU en fonction de $N_{\textrm{ranks}}$. Pour $t_{\textrm{ar}} = 2t_{\textrm{mb}}$, de quel facteur diminue le temps nécessaire pour s'entraîner sur un nombre fixé de jetons lorsque le nombre total de GPU double de 32 à 64, puis de 128 à 256 ? Qu'est-ce qui plafonne l'accélération lorsque le nombre de GPU continue de croître ?
    1. Un collègue fait passer la tâche de 64 à 128 GPU en conservant les mêmes valeurs de $B_{\textrm{device}}$ et $N_{\textrm{accumulation}}$. Comment évoluent le lot global et le nombre de pas d'optimiseur pour un budget total fixé de jetons ? Pour les méthodes adaptatives telles qu'Adam, la :numref:`sec_batch_size` met à l'échelle le taux d'apprentissage selon la racine carrée de la taille du lot, $\eta(b) = \sqrt{b/b_0}\,\eta_0$, où $\eta_0$ a été réglé à la taille de lot $b_0$. Quel taux d'apprentissage cette règle suggère-t-elle si l'on conserve ce lot global élargi, et qu'advient-il d'un préchauffage exprimé en nombre de pas ?
   :exlabel:`ex_training-systems-global-batch`

<!--en:8a871c5d-->
1. [code] **Tranches d'évaluation complétées.** Un jeu d'évaluation de 10 001 exemples est évalué sur 8 rangs, chaque rang $r$ parcourant `DistributedSampler(dataset, num_replicas=8, rank=r, shuffle=False)`. Comme `num_replicas` et `rank` sont passés explicitement, un processus unique peut instancier les échantillonneurs des 8 rangs sans démarrer de groupe de processus distribué.
    1. Rassemblez les indices produits par les 8 échantillonneurs pour `dataset = list(range(10001))`. Combien d'indices obtient-on au total, quels exemples apparaissent deux fois, et de combien de points de pourcentage au maximum ces doublons peuvent-ils décaler l'exactitude mesurée ?
    1. Répétez l'expérience avec `drop_last=True`. Quels exemples ne sont alors jamais évalués ?
    1. Écrivez une évaluation exacte dans laquelle les rangs se partagent les 10 001 exemples sans remplissage, chaque rang comptant ses prédictions correctes et son nombre d'exemples avant de combiner ces décomptes via `torch.distributed.all_reduce`. Testez cette réduction dans un seul processus en simulant les 8 rangs avec des prédictions aléatoires et en remplaçant la réduction globale par une somme sur les rangs. Pourquoi la moyenne arithmétique des 8 exactitudes locales par rang n'est-elle pas exacte sur ces tranches ?
   :exlabel:`ex_training-systems-padded-evaluation`

<!--en:eb54014a-->
1. [code] **Parité de reprise.** Une reprise sur point de contrôle est correcte lorsqu'elle produit exactement les mêmes paramètres qu'une exécution sans coupure. Construisez une petite expérience sur CPU : un MLP à deux couches avec dropout, entraîné sur 1024 exemples aléatoires à 20 caractéristiques à l'aide d'Adam et d'un programme de préchauffage `LambdaLR`. Les exemples proviennent d'un `DataLoader` avec une taille du lot de 32 et `shuffle=True`, dont le mélange est initialisé à chaque époque par son propre `torch.Generator`.
    1. Entraînez pendant 64 pas sans interruption. Dans une seconde exécution, entraînez pendant 40 pas, sauvegardez un point de contrôle, reconstruisez le modèle, l'optimiseur, le planificateur et le chargeur de données à partir d'une graine différente, restaurez le point de contrôle, puis entraînez pendant les 24 pas restants. Faites en sorte que les paramètres finaux des deux exécutions soient identiques au bit près. Quel objet de cette expérience détient chacune des composantes d'état énumérées dans la :numref:`subsec_training_long_run`, et comment la restauration reprend-elle le chargeur de données au milieu d'une époque ?
    1. Omettez tour à tour chacune des composantes d'état lors de la restauration et relevez le plus grand écart sur les paramètres au bout des 64 pas. Quelles omissions se verraient sur une courbe de perte, et lesquelles passeraient inaperçues ?
    1. Simulez une panne pendant `torch.save` en n'écrivant que la première moitié des octets d'un point de contrôle vers son chemin final, puis tentez de charger le fichier. Écrivez ensuite chaque point de contrôle dans un fichier temporaire situé dans le même répertoire avant de le mettre en place avec `os.replace`. Pourquoi le chemin final pointe-t-il toujours vers un point de contrôle complet – l'ancien ou le nouveau – lorsque le processus d'entraînement plante au cours de cette seconde procédure ? Une coupure d'alimentation électrique peut toutefois enregistrer le renommage sur le disque avant le contenu du fichier : quels appels système supplémentaires faut-il ajouter pour résister également à une coupure de courant ?
   :exlabel:`ex_training-systems-resume-parity`

<!--en:e5fa1b8d-->
1. **Déport de l'optimiseur.** ● ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` conserve les paramètres sur 16 bits sur le GPU pour les passes avant et arrière, tout en plaçant les paramètres maîtres FP32 et les deux moments d'Adam en mémoire hôte, où le CPU effectue la mise à jour. Chaque pas envoie les gradients sur 16 bits vers l'hôte et rapatrie les paramètres sur 16 bits mis à jour. L'article utilise FP16, qui occupe le même volume que BF16. Considérez un modèle 7B sur un GPU soutenant 400 TFLOP/s, relié par PCIe à 50 GB/s par sens à un hôte dont la mémoire débite 200 GB/s.
    1. Calculez la durée par pas des deux transferts exécutés l'un après l'autre.
    1. La mise à jour sur le CPU est limitée par la bande passante mémoire. Comptez le nombre d'octets lus et écrits par paramètre lors d'une mise à jour d'Adam dans cette disposition, puis estimez la durée de cette mise à jour.
    1. Une passe avant suivie d'une passe arrière coûte environ $6N$ FLOPs par jeton pour un modèle à $N$ paramètres (:numref:`sec_scaling-laws`). Combien de jetons un pas doit-il contenir pour que les transferts et la mise à jour représentent moins de 20 % de la durée totale du pas en l'absence de tout recouvrement ?
    1. La mise à jour décalée d'un pas de ZeRO-Offload calcule sur le CPU la mise à jour issue des gradients du pas $k$ pendant que le GPU exécute les passes avant et arrière du pas $k + 1$ avec les paramètres issus des gradients du pas $k - 1$. Sous quelle condition cette mise à jour ne coûte-t-elle alors plus aucun temps apparent ? Qu'est-ce que ce décalage change du point de vue de l'optimisation ?
   :exlabel:`ex_training-systems-optimizer-offload`

<!--en:468cec61-->
1. **Reprise sur un nombre réduit de travailleurs.** ● Une tâche s'entraîne avec FSDP sur 64 rangs avec $B_{\textrm{device}} = 4$ séquences et $N_{\textrm{accumulation}} = 4$, écrit des points de contrôle partitionnés, puis doit reprendre sur 48 rangs après la perte de deux nœuds.
    1. Classez le contenu d'un point de contrôle restaurable, tel que listé dans la :numref:`subsec_training_long_run`, entre l'état identique sur tous les rangs et l'état propre à chaque rang. Pour chaque élément propre au rang, précisez ce que doit accomplir la procédure de restauration lorsque le nombre de rangs change.
    1. Montrez qu'aucun choix d'entiers $B_{\textrm{device}}$ et $N_{\textrm{accumulation}}$ sur 48 rangs ne permet de reproduire exactement le lot global de 1024 séquences. Comparez deux solutions – adopter un lot global différent ou répartir des micro-lots inégaux selon les rangs – au regard de ce que chacune modifie dans l'optimisation et de ce qu'elle exige pour la normalisation de la perte.
    1. Concevez un ordonnancement des données garantissant que l'exécution reprise parcourt exactement une fois chaque exemple restant de l'époque, quel que soit le nouveau nombre de rangs. Pourquoi ne suffit-il pas d'enregistrer la position locale de chaque rang dans sa propre tranche ?
   :exlabel:`ex_training-systems-elastic-resume`

<!--en:1f7c36d7-->
1. [extended] **Ordonnancements de pipeline.** ●● Un pipeline de $p$ étages s'entraîne sur $m$ micro-lots par pas d'optimiseur. La passe avant d'un micro-lot à travers un étage dure $t_f$, et sa passe arrière dure $t_b = 2t_f$. Un étage peut lancer la passe avant du micro-lot $j$ dès que l'étage précédent l'a terminée, et la passe arrière de $j$ dès que l'étage suivant a terminé sa propre passe arrière sur $j$. Chaque étage conserve en mémoire les activations de $j$ depuis sa passe avant jusqu'à sa passe arrière. GPipe :cite:`Huang.Cheng.Bapna.ea.2019` exécute toutes les passes avant avant d'entamer toutes les passes arrière, tandis que l'ordonnancement 1F1B proposé par :citet:`Narayanan.Shoeybi.Casper.ea.2021` exécute quelques passes avant d'amorçage puis alterne une passe avant et une passe arrière. La fraction de bulle d'un ordonnancement est définie comme la durée du pas diminuée de la durée idéale $m(t_f + t_b)$, divisée par cette durée idéale.
    1. Écrivez un simulateur qui prend en entrée l'ordre des opérations sur chaque étage, lance chaque opération dès que son étage est libre et que ses entrées sont prêtes, puis renvoie la durée totale du pas ainsi que, pour chaque étage, le nombre maximal de micro-lots dont il retient simultanément les activations.
    1. Générez les ordres d'opérations GPipe et 1F1B pour des valeurs quelconques de $p$ et $m$, en établissant le nombre de passes avant d'amorçage requis par chaque étage sous 1F1B. Exécutez-les pour $p \in \{2, 4, 8\}$ et $m \in \{1, 4, 8, 32\}$. À partir de ces résultats, établissez la fraction de bulle et la mémoire d'activations de chaque ordonnancement en fonction de $p$ et $m$.
    1. Dans l'affectation entrelacée proposée par :citet:`Narayanan.Shoeybi.Casper.ea.2021`, chaque périphérique héberge $v$ tronçons non consécutifs de couches. Un micro-lot traverse alors $pv$ étages et visite chaque périphérique $v$ fois, chaque passage coûtant $1/v$ du temps initial. Simulez ce schéma pour $v \in \{1, 2, 4\}$ en exécutant d'abord toutes les passes avant. Comment la fraction de bulle et le nombre de transferts point à point par pas dépendent-ils de $v$ ?
    1. En enveloppant le pipeline dans un parallélisme de données de degré $d$ avec des micro-lots de $b$ séquences, le lot global de 1024 séquences de l'exercice :exref:`ex_training-systems-global-batch` impose $m = 1024/(db)$. Pour $p = 8$ et $b = 1$, calculez la fraction de bulle de 1F1B pour $d = 8$, 16 et 64. Qu'est-ce qui limite le degré de parallélisme de données d'un entraînement pipeliné à lot global fixé ?
   :exlabel:`ex_training-systems-pipeline-schedules`

<!--en:27107f33-->
[Discussions](https://d2l.discourse.group/t/36846)

<!--en:4b9e61de-->
Entraînement distribué de modèles : DDP, FSDP/ZeRO, parallélisme 3D et tolérance aux pannes<br>**échelle de montée en charge · DDP et FSDP2 · parallélisme tensoriel et de pipeline · invariant du lot global · partitionnement mémoire · ZeRO-Offload · points de contrôle atomiques**

<!--en:4333579a-->
::: {.slide title="Pourquoi l'entraînement sur un seul accélérateur se heurte à un mur"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:a10504d6-->
- **Le mur mémoire d'un modèle 7B sur 1 GPU ($112\text{ GB}$) :** Adam en précision mixte conserve les poids BF16 ($14\text{ GB}$), les gradients BF16 ($14\text{ GB}$), les poids maîtres FP32 ($28\text{ GB}$) et les moments $m, v$ d'Adam en FP32 ($56\text{ GB}$) – dépassant déjà les $80\text{ GB}$ d'un H100 avant toute activation.

<!--en:010aba3a-->
- **Quatre axes de partitionnement :** découper le lot (DDP), l'état d'entraînement (FSDP/ZeRO), les matrices ou étages de couches (TP/PP), ou la séquence et les experts (CP/EP).

<!--en:12aa0b35-->
- **Règle d'or :** partir d'une référence vérifiée sur 1 GPU et gravir un seul barreau à la fois.

<!--en:7b517e9c-->
::: {.slide title="L'échelle de montée en charge distribuée"}

<!--en:30faf367-->
[Passage à l'échelle progressif]{.kicker}

<!--en:a69f9ac3-->
Gravir l'échelle dans l'ordre strict du volume de communication et de la complexité d'ingénierie :

<!--en:bdd325e9-->
1. **Référence mono-accélérateur :** vérifier la convergence de la perte, le débit en tok/s, le pic mémoire et la restauration d'un point de contrôle.

<!--en:049fa70e-->
2. **Parallélisme de données (DDP) :** répliquer le modèle sur chaque GPU, diviser le lot et agréger les gradients par `all_reduce` une fois par pas. Toujours préférer DDP tant que l'état tient sur un GPU.

<!--en:021cf049-->
3. **Parallélisme de données entièrement partitionné (FSDP / ZeRO-3) :** partitionner paramètres, gradients et états d'optimiseur sur $W$ GPU ; rassembler les couches à la volée par `all_gather` ($\sim 1.5\times$ le trafic de DDP).

<!--en:e65169f9-->
4. **Parallélisme composé 3D/4D (TP / PP / CP / EP) :** découper les couches, les étages, les séquences ou les experts lorsqu'une couche isolée ou ses activations dépassent la mémoire d'un périphérique.

<!--en:7a5961de-->
::: {.slide title="Parallélisme de données (DDP) et FSDP2 / NamedSharding"}

<!--en:4fe76198-->
[Barreaux 2 et 3]{.kicker}

<!--en:2b492f7e-->
- **Barreau 2 : DDP (`DistributedDataParallel`) :** réplique la totalité des $16N$ octets d'état sur chaque GPU et moyenne les gradients par paquets via `all_reduce` (trafic $\approx 2S$) ; optimal dès que l'état tient en mémoire.

<!--en:8969e8c6-->
- **Barreau 3 : FSDP2 (`fully_shard` / `DTensor` et `NamedSharding` en JAX) :** divise paramètres, gradients et moments d'Adam par $W$ ($16N/W$) en recouvrant `all_gather` et `reduce_scatter` couche par couche (trafic $\approx 3S = 1.5\times$ DDP).

<!--en:feb12591-->
::: {.slide title="Parallélismes tensoriel, de pipeline, de contexte et d'experts"}

<!--en:bc8ffa14-->
[Barreau 4 : axes du modèle et de la séquence]{.kicker}

<!--en:7dd7bf96-->
- **Découpages intra-couche et inter-couches :** le parallélisme tensoriel (TP) scinde les matrices au sein de chaque bloc (2 opérations collectives par couche sur le chemin critique), tandis que le parallélisme de pipeline (PP) transmet les activations point à point aux frontières d'étages.

<!--en:5faef273-->
- **Règle de topologie matérielle (Ultra-Scale Playbook) :** confiner le **TP à haute fréquence au sein d'un nœud NVLink de 8 GPU** ($450\text{--}900\text{ GB/s}$ ; étendre le TP entre nœuds coûte $-43\%$), et déployer **PP + FSDP/DDP entre les nœuds**.

<!--en:83d4d72a-->
::: {.slide title="Ordonnancements de pipeline : bulle et mémoire de GPipe face à 1F1B"}

<!--en:b208fad1-->
[Mécanique du pipeline]{.kicker}

<!--en:a9bf4ba1-->
- **GPipe ($m$ passes avant, puis $m$ passes arrière) :** exige $m \gg p$ pour réduire la bulle d'inactivité, obligeant l'étage 1 à retenir **simultanément les activations des $m$ micro-lots** (mémoire en $O(m)$).

<!--en:1d99dac9-->
- **Ordonnancement 1F1B :** alterne 1 passe avant et 1 passe arrière après l'amorçage, obtenant la même fraction de bulle $(p-1)/m$ tout en plafonnant les activations actives à **$\le p$ micro-lots**.

<!--en:3ce7aa9b-->
::: {.slide title="L'invariant de la taille du lot global à chaque barreau"}

<!--en:b7775888-->
[Sémantique d'optimisation]{.kicker}

<!--en:d909aaf0-->
- **Préserver la dynamique d'optimisation :** doubler $N_{\text{ranks}}$ de $64 \to 128$ sans diviser par deux $N_{\text{accumulation}}$ **double silencieusement $B_{\text{global}}$** et réduit de moitié le nombre de pas d'optimiseur.

<!--en:bcd952de-->
- **Lorsque $B_{\text{global}}$ augmente :** adapter le taux d'apprentissage d'Adam en $\sqrt{B/B_0}$ et exprimer le préchauffage en **jetons** plutôt qu'en nombre de pas.

<!--en:982da7b6-->
::: {.slide title="Échantillonneurs distribués et agrégation exacte des métriques"}

<!--en:ee33801a-->
[Pièges d'exactitude]{.kicker}

<!--en:b2201c61-->
- **Bogue du remplissage dans `DistributedSampler` :** par défaut, le remplissage répète les premiers exemples pour que chaque rang reçoive $\lceil N/W \rceil$ éléments, biaisant les métriques de validation.

<!--en:d74770ad-->
- **Évaluation distribuée exacte :** partitionner les exemples sans remplissage, compter localement les entiers `(correct_r, count_r)` et agréger une seule fois numérateur et dénominateur par `all_reduce(SUM)`.

<!--en:8b290817-->
::: {.slide title="Anatomie du pic mémoire à l'entraînement"}

<!--en:0531592f-->
[Budget mémoire]{.kicker}

<!--en:5cbb6d02-->
Le pic mémoire par GPU additionne l'état du modèle, les activations conservées, les tampons temporaires de communication et la fragmentation de l'allocateur :

<!--en:c26dbe97-->
- **État d'Adam en précision mixte pour un modèle 7B ($16\text{ B/param} = 112\text{ GB}$) :**
  - Paramètres BF16 : $2N = 14\text{ GB}$ ;
  - Gradients BF16 : $2N = 14\text{ GB}$ ;
  - Paramètres maîtres FP32 : $4N = 28\text{ GB}$ ;
  - Premier et second moments d'Adam en FP32 ($m, v$) : $8N = 56\text{ GB}$.

<!--en:f825af10-->
- **Termes dynamiques :** les activations croissent linéairement avec $B_{\text{device}} \times T$, tandis que les tampons de transit des opérations collectives ajoutent $4\text{--}8\text{ GiB}$.

<!--en:966b2c09-->
::: {.slide title="Modéliser la mémoire par périphérique : DDP face à FSDP" layout="tight"}

<!--en:866d757c-->
[Modèle mémoire exécutable]{.kicker}

<!--en:2786e9c1-->
Même en omettant la copie maîtresse de $28\text{ GB}$ ($84\text{ GiB}$ d'état $+ 18\text{ GiB}$ d'activations $+ 5\text{ GiB}$ de tampons temporaires), le script de dimensionnement explique pourquoi DDP ne peut pas loger le réglage fin complet d'un modèle 7B sur des GPU de 80 GB :

<!--en:5c1dbd2b-->
- **1 GPU standard ($107.0\text{ GiB}$) :** dépasse les $80\text{ GB}$ d'un H100.

<!--en:61b01a6c-->
- **DDP sur 8 GPU + sauvegarde sélective des activations ($95.3\text{ GiB/GPU}$) :** la sauvegarde sélective ramène les activations de $18\text{ GiB}$ à $6.3\text{ GiB}$, mais DDP **réplique les $84\text{ GiB}$ d'état du modèle** sur chaque GPU – dépassement mémoire persistant.

<!--en:fb57d3ee-->
- **FSDP sur 8 GPU + sauvegarde sélective des activations ($21.8\text{ GiB/GPU}$) :** diviser l'état par $8$ ramène l'état par GPU à $10.5\text{ GiB}$, dégageant près de $60\text{ GiB}$ de marge pour des micro-lots plus grands.

<!--en:858b6f84-->
::: {.slide title="Modéliser la mémoire par périphérique : DDP face à FSDP (code)" layout="tight"}

<!--en:866d757c-2-->
[Modèle mémoire exécutable]{.kicker}

<!--en:ed77d72f-->
::: {.slide title="Cinq techniques orthogonales de réduction mémoire"}

<!--en:8e48918b-->
[Compromis d'optimisation mémoire]{.kicker}

<!--en:ba6c0ae5-->
- **Partitionnement et sauvegarde sélective des activations :** FSDP2/ZeRO divise l'état $16N$ par $W$ ($\sim 1.5\times$ de trafic), tandis que la sauvegarde sélective des activations échange $+25\text{--}33\%$ de FLOPs pour ne garder que l'entrée de chaque bloc (toujours en $O(L)$, mais seulement $d$ valeurs par jeton et par bloc).

<!--en:b62044f9-->
- **Accumulation, déport et adaptateurs :** l'accumulation de gradients réduit le micro-lot $B_{\text{device}}$, le déport CPU transfère poids maîtres et états Adam via PCIe, et LoRA/QLoRA fige le modèle de base pour supprimer $>98\%$ des gradients et de l'état d'optimiseur.

<!--en:1278d0c7-->
::: {.slide title="Arithmétique du déport de l'optimiseur sur CPU (ZeRO-Offload)"}

<!--en:3ab8c8de-->
[Modèle roofline hôte-périphérique]{.kicker}

<!--en:64d40f17-->
- **Coût du déport par pas ($1.54\text{ s}$ pour 7B) :** envoyer $14\text{ GB}$ de gradients BF16 et recevoir $14\text{ GB}$ de poids BF16 sur PCIe à $50\text{ GB/s}$ prend $0.56\text{ s}$, plus $0.98\text{ s}$ pour faire défiler $196\text{ GB}$ ($28\text{ B/param}$) dans la DDR CPU à $200\text{ GB/s}$.

<!--en:0fb8ac44-->
- **Amortissement et mise à jour décalée :** maintenir ce déport sous $< 20\%$ du temps d'un pas à $400\text{ TFLOP/s}$ exige $\ge 58{,}700\text{ tok/step}$ (ou une mise à jour CPU décalée de 1 pas).

<!--en:04ff772f-->
::: {.slide title="Choisir l'outil le plus simple adapté à l'échelle visée (nov. 2026)"}

<!--en:71e8c4d2-->
[Écosystème logiciel]{.kicker}

<!--en:f3656b79-->
- **De 1 GPU à 1 nœud (2–8 GPU) :** utiliser **Unsloth** ou **HF PEFT** pour LoRA/QLoRA sur 1 GPU, et **HF Accelerate**, **Axolotl** ou **LLaMA-Factory** pour DDP/FSDP2 sur un nœud.

<!--en:fe21b2ca-->
- **Multi-nœuds et post-entraînement RL :** recourir à **PyTorch FSDP2 (`fully_shard`)** ou **DeepSpeed** sur quelques nœuds, **TorchTitan / Megatron Core / MaxText** à 64–512+ GPU, et **TRL / veRL / OpenRLHF** pour DPO/GRPO.

<!--en:27fd5c3f-->
::: {.slide title="Tolérance aux pannes : points de contrôle complets et atomiques"}

<!--en:9ae90677-->
[Survivre aux pannes matérielles]{.kicker}

<!--en:99fcbc1a-->
- **Point de contrôle complet au bit près :** sauvegarder les poids partitionnés, les moments d'Adam, **l'état du planificateur de taux d'apprentissage**, les compteurs de pas et de jetons, le **curseur de données** déterministe et **l'état des générateurs aléatoires** de chaque rang.

<!--en:79d99a8b-->
- **Renommage atomique résistant aux pannes :** ne jamais écraser `ckpt` sur place ; écrire dans `ckpt.tmp`, appeler `f.flush()` + `os.fsync()`, basculer via **`os.replace("ckpt.tmp", "ckpt")`** puis synchroniser le répertoire par `fsync`.

<!--en:4e319fc5-->
::: {.slide title="Discipline d'exploitation pour les longs entraînements distribués"}

<!--en:07746822-->
[Exploitation en production]{.kicker}

<!--en:34318867-->
Quatre habitudes opérationnelles séparent les entraînements de plusieurs semaines qui aboutissent de ceux qui se bloquent ou divergent en silence :

<!--en:a5c1c392-->
- **1. Répéter la procédure de reprise avant le premier jour :**
  - Interrompre volontairement la tâche au pas 40, restaurer sur des travailleurs neufs et vérifier que la perte, la norme du gradient et le lot de données du pas 41 coïncident au bit près avec une exécution ininterrompue.
  - Indexer globalement l'ordre des données par numéro d'exemple afin que la **reprise élastique** fonctionne même en cas de redémarrage sur 48 GPU après la perte de deux nœuds de 8 GPU.

<!--en:ebca2309-->
- **2. Profiler l'alimentation en données séparément du calcul GPU :**
  - Mesurer indépendamment la lecture sur le stockage, le décodage image/texte et les copies hôte-périphérique ; ajouter des GPU à une tâche limitée par les entrées-sorties ne fait qu'aggraver la contention.

<!--en:d4c6663d-->
- **3. Surveiller la convergence en parallèle du débit système :**
  - Journaliser `(step, loss, grad_norm, tok/s, collective_ms, ckpt_ms)` avec **le rang et le nom d'hôte** sur chaque ligne ; isoler les bogues selon la progression $1\text{ process}$ $\to$ $1\text{ node}$ $\to$ $N\text{ nodes}$.

<!--en:0cbe457f-->
::: {.slide title="Vérification des acquis : partitionnement, invariants de lot et reprise"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:82bb2da5-->
Analyser ces trois scénarios d'entraînement distribué :

<!--en:5cf54973-->
1. Un préentraînement maintient un lot global fixe de $B_{\text{global}} = 1{,}024$ séquences (de 4096 jetons chacune, soit $\approx 4.2\text{M}$ de jetons), et chaque GPU accueille au plus $B_{\text{device}} = 4$ séquences par micro-lot. Quelle est l'accumulation minimale de gradients $N_{\text{accumulation}}$ sur $N_{\text{ranks}} = 64$ GPU, et quel est le plus grand nombre total de GPU pouvant entraîner ce lot global par seul parallélisme de données ?

<!--en:a990bf3a-->
2. Lors de la restauration d'un point de contrôle, un collègue restaure les poids du modèle, les moments d'Adam et la position du chargeur de données, mais oublie de restaurer l'état du planificateur `LambdaLR`. Qu'advient-il de l'entraînement, et une exception sera-t-elle levée ?

<!--en:4d68d2ac-->
3. Pourquoi FSDP2 échange-t-il environ $1.5\times$ plus de données par pas que DDP ?

<!--en:ea89a84b-->
::: {.slide title="Vérification des acquis : partitionnement, lot global et reprise (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:9cf4ce3b-->
1. Sur 64 GPU avec $B_{\text{device}} = 4$, $N_{\text{accumulation}} = 1024 / (64 \times 4) = \mathbf{4}$. La taille maximale en pur parallélisme de données (pour $B_{\text{device}} = 1, N_{\text{accumulation}} = 1$) vaut **$N_{\text{ranks}} = 1{,}024$ GPU** (ou $256$ GPU en conservant $B_{\text{device}} = 4$).

<!--en:228b99e7-->
2. **Aucune exception n'est levée**, mais le taux d'apprentissage repart du pas 0 (rejouant le préchauffage ou sautant directement à la crête $\eta_{\max}$), **ce qui provoque une brusque flambée de la perte ou une dégradation silencieuse de l'exactitude**.

<!--en:f3292fb3-->
3. Pour $N$ paramètres occupant $S = 2N$ octets, DDP exécute un unique `all_reduce` des gradients ($\approx 2S$ octets émis/reçus par GPU). FSDP exécute un `all_gather` des poids à l'aller ($S$), un second `all_gather` des poids au retour ($S$) et un `reduce_scatter` des gradients ($S$) – soit **$3S$ octets au total ($1.5\times$ DDP)**.

<!--en:5074c86a-->
::: {.slide title="Résumé : systèmes d'entraînement multi-GPU et distribués"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:c9292749-->
| Dimension du système | Règle ou équation clé | Recommandation pratique d'ingénierie |

<!--en:69072e13-->
| **Échelle de montée en charge** | 1 GPU $\to$ DDP $\to$ FSDP2 $\to$ TP + PP + CP/EP | Utiliser DDP tant que l'état tient ; partitionner ensuite avec FSDP2 ; garder le TP au sein d'un nœud NVLink |

<!--en:af500e38-->
| **Taille du lot global** | $B_{\text{global}} = B_{\text{device}} \cdot N_{\text{ranks}} \cdot N_{\text{accumulation}}$ | Ajuster $N_{\text{accumulation}}$ ou $\eta(B)$ à chaque changement du nombre de GPU pour préserver la dynamique d'optimisation |

<!--en:7e8b7a09-->
| **Comptabilité mémoire** | $M_{\text{state}} = 16N\text{ B}$ (poids/grad. BF16 + copie/Adam FP32) | Combiner délibérément FSDP ($\div W$), sauvegarde sélective des activations et LoRA/QLoRA selon la VRAM cible |

<!--en:02391c7e-->
| **Ordonnancement pipeline** | Fraction de bulle $= (p - 1)/m$ | Préférer **1F1B** à GPipe afin de borner la mémoire d'activations actives à $p$ micro-lots |

<!--en:85329bb7-->
| **Évaluation distribuée** | $\text{Acc} = (\sum_r c_r) / (\sum_r n_r)$ | Éviter les doublons d'échantillonneurs complétés en évaluation ; réduire séparément numérateur et dénominateur par `all_reduce` |

<!--en:781c7364-->
| **Tolérance aux pannes** | Écriture atomique : `tmp` $\to$ `fsync` $\to$ `os.replace` | Sauvegarder modèle, optimiseur, planificateur, curseur de données et états aléatoires ; tester la reprise à l'avance |
