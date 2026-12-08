<!--en:412e09c0-->
# Le parallélisme de données en pratique

<!--en:0ee7f281-->
À la :numref:`sec_multi_gpu`, notre boucle de parallélisme de données écrite à la main a ralenti LeNet sur deux GPU pour deux raisons : un unique fil d'exécution Python émettait séquentiellement les noyaux vers les deux GPU, et le all-reduce attendait la fin complète de la passe arrière alors même que les gradients des dernières couches étaient prêts bien plus tôt.

<!--en:b84b4541-->
Les outils de parallélisme de données utilisés en production éliminent ces deux goulets d'étranglement : soit ils exécutent un processus hôte par GPU, soit ils compilent un programme unique partitionné sur l'ensemble des GPU, et ils regroupent les gradients en *compartiments* (buckets) dont les all-reduce démarrent dès que chaque compartiment est rempli au cours de la passe arrière. Pour tester quelle fraction de l'échange des gradients peut être masquée derrière le calcul de rétropropagation, nous passons de LeNet à ResNet-18 sur des images Fashion-MNIST en $64 \times 64$ (2,2G multiplications-additions par image, environ 300 FLOP d'entraînement par octet de ses 45 Mo de gradients, ce qui maintient une RTX 4090 occupée pendant environ 100 ms par pas de 256 images). Nous vérifions le résultat exact du pas parallèle au moyen d'un test sur un pas, puis mesurons les passages à l'échelle faible et fort sur un, deux et quatre GPU face à notre modèle de coût.

<!--en:607aceb6-->
## Parallélisme de données en production

<!--en:c7dc4357-->
### Le modèle d'exécution

<!--en:ea6097a1-->
Tous les frameworks modernes pilotent $k$ GPU selon l'une de deux architectures *programme unique, données multiples* (single program, multiple data, SPMD) :

<!--en:88ca6568-->
1. **Multi-processus ($k$ copies + bibliothèque collective) :** un lanceur démarre $k$ processus Python indépendants – un par GPU, chacun doté de son propre *rang* dans $\{0, \ldots, k-1\}$ et de son propre fil CPU – qui synchronisent leurs gradients via NCCL. N'importe quel code Python peut s'exécuter dans chaque processus.

<!--en:491cd6bd-->
2. **Programme unique partitionné par le compilateur :** l'utilisateur écrit un pas mono-périphérique et annote le *partitionnement* (sharding) de ses entrées sur un maillage de périphériques ; le compilateur découpe le calcul, puis insère et ordonnance automatiquement les opérations collectives :cite:`Xu.Lee.Chen.ea.2021`.

<!--en:ced4e3e3-->
PyTorch adopte l'architecture multi-processus : `torchrun` lance $k$ processus et `DistributedDataParallel` (DDP) enveloppe le modèle. Comme un notebook ne forme qu'un seul processus, notre utilitaire `torchrun` écrit un script autonome dans un fichier temporaire, exécute `torchrun --standalone --nproc-per-node=k` et analyse la sortie JSON de chaque rang.

<!--en:db9b0d11-->
JAX adopte l'architecture partitionnée par le compilateur : `nnx.jit` compile un pas d'entraînement mono-périphérique, et le fait d'associer des paramètres répliqués (`P()`) à une entrée partitionnée selon l'axe du lot (`P('data')`) conduit le partitionneur Shardy/GSPMD à insérer automatiquement le all-reduce des gradients.

<!--en:f7aad6d2-->
### Recouvrir les communications avec la passe arrière

<!--en:d27667dd-->
Les frameworks de production regroupent les gradients en *compartiments* de quelques dizaines de mégaoctets dans l'ordre inverse des couches (celui dans lequel la rétropropagation les produit) et lancent le all-reduce asynchrone de chaque compartiment dès que son dernier gradient est prêt :cite:`Li.Zhao.Varma.ea.2020` (:numref:`fig_ddp_overlap`).

<!--en:363b5d96-->
![En haut : le all-reduce attend la fin de toute la passe arrière. En bas : les gradients sont regroupés en compartiments, et le all-reduce de chaque compartiment démarre dès que la passe arrière l'a produit. Seul le dernier compartiment s'exécute après la fin de la passe arrière, et les précédents ne sont entièrement masqués que si chaque all-reduce s'achève pendant que la rétropropagation est encore en cours.](../img/mdl-perf-ddp-overlap.svg)

<!--en:05f02a8e-->
La taille des compartiments arbitre entre la latence par appel $\alpha$ et le recouvrement : des compartiments minuscules paient $\alpha$ de nombreuses fois, tandis qu'un compartiment unique géant ne peut démarrer qu'une fois la passe arrière terminée. Dans le *modèle par compartiments* idéal du recouvrement – en supposant que les liaisons inter-GPU soient assez rapides pour achever chaque compartiment avant que le suivant ne se remplisse et que les communications ne ralentissent pas les noyaux arrière simultanés – tous les compartiments sauf le dernier sont masqués derrière la passe arrière.

<!--en:7d28b52b-->
DDP clôt le premier compartiment à 1 Mio et les suivants à 25 Mio (`bucket_cap_mb`). Pour les 45 Mo de gradients de ResNet-18, DDP forme trois compartiments d'environ 9, 26 et 9 Mo (le dernier compartiment de 9 Mo rassemble les premières couches, calculées en dernier).

<!--en:3af6d37e-->
XLA regroupe les all-reduce de gradients jusqu'à un seuil de 30 Mio (`--xla_gpu_all_reduce_combine_threshold_bytes`), répartissant les 45 Mo de gradients de ResNet-18 en deux paires asynchrones `all-reduce-start` / `all-reduce-done` ordonnancées concurremment au calcul arrière.

<!--en:c6d66c16-->
### Le pas d'entraînement

<!--en:98c1ff7a-->
Nous définissons le ResNet-18 adapté aux petites images de la :numref:`sec_resnet` (enregistré via `#@save` pour le :numref:`chap_cv`) et décomptons le volume $S$ de ses gradients (45 Mo en fp32) :

<!--en:c4b82ea0-->
Chargeons ensuite Fashion-MNIST et calculons le nombre de paramètres `num_params` de ResNet-18 ainsi que le volume `S` de ses gradients en fp32 :

<!--en:3b6eb283-->
Nous calculons également les compartiments `buckets` de 1 Mio et 25 Mio dans l'ordre inverse des paramètres que DDP assemble avant de lancer les all-reduce.

<!--en:2a8c1699-->
Définissons maintenant le pas d'entraînement en parallélisme de données sur des images Fashion-MNIST redimensionnées en $64 \times 64$ :

<!--en:bbdb1767-->
`TRAIN_DDP` enveloppe `resnet18` dans `DDP` et chronomètre `train_step` à travers les processus (avec prise en charge optionnelle de `model.no_sync()` et du profilage des noyaux).

<!--en:45b09c1b-->
`setup` réplique le modèle et le jeu de données sur le maillage `'data'`, et `train_step` exécute une mise à jour SGD compilée par JIT sur des indices de mini-lot partitionnés `idx`.

<!--en:6b9ff784-->
### Vérification sur un pas

<!--en:9588c6d3-->
Contrairement à LeNet, ResNet-18 comporte de la normalisation par lots (:numref:`sec_batch_norm`), qui normalise chaque canal par sa moyenne et sa variance sur le mini-lot. Lorsqu'un mini-lot de 256 exemples est réparti sur deux GPU, chaque GPU normalise-t-il ses activations avec les statistiques locales de son propre fragment de 128 exemples (ce qui équivaut à une accumulation de gradients sur deux micro-lots de 128 exemples sur un seul GPU), ou bien les GPU synchronisent-ils les statistiques globales des 256 exemples entre les cartes ? Confrontons la mise à jour à deux GPU à ces deux références mono-GPU.

<!--en:3f4081f7-->
Par défaut, DDP dans PyTorch normalise le fragment de chaque GPU à l'aide de statistiques locales propres au fragment – coïncidant à ~$10^{-7}$ près avec l'accumulation des deux moitiés, tout en s'écartant de plusieurs pour cent des statistiques du lot complet (convertir le modèle via `nn.SyncBatchNorm` synchronise les statistiques globales au prix d'opérations collectives supplémentaires ; exercice :exref:`ex_mgp-syncbn`).

<!--en:e698ab3f-->
Comme l'axe du lot est partitionné le long de l'axe `'data'` du maillage en mode `Auto`, le partitionneur de XLA calcule globalement les moyennes et les variances de la normalisation par lots sur l'ensemble du mini-lot – reproduisant le pas de 256 exemples sur un seul GPU et insérant de petits all-reduce pour les statistiques par canal aux côtés des deux grands tampons de gradients :

<!--en:18691108-->
Compiler `train_step` sur le maillage multi-GPU et appliquer `allreduce_megabytes` met en évidence deux grands all-reduce de gradients (`big`, le dernier tampon étant relevé dans `last_bucket`) aux côtés des petits all-reduce par canal de la normalisation par lots :

<!--en:f42cdf9b-->
## Passage à l'échelle sur quatre GPU

<!--en:273845bf-->
Nous mesurons à présent le passage à l'échelle faible (256 exemples par GPU) et le passage à l'échelle fort (512 exemples au global) pour $k \in \{1, 2, 4\}$ GPU.

<!--en:f437de37-->
Mesurons d'abord $\beta_\textrm{link}$ sur un all-reduce nu de 256 Mo via NCCL, puis comparons deux prédictions du temps de communication exposé $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ en passage à l'échelle faible :

<!--en:e9dfabbd-->
1. **Sans recouvrement :** l'intégralité du all-reduce en anneau de $S = 45$ Mo est exposée ($\frac{2(k-1)}{k} S \beta_\textrm{link}$).

<!--en:0fb0c95f-->
2. **Recouvrement complet par compartiments :** seul le dernier compartiment ou tampon ($last\_bucket$) demeure exposé après la fin de la passe arrière.

<!--en:bf36961e-->
L'appel à `allreduce_beta()` fournit le coût mesuré de la liaison `beta_link`, dont nous déduisons `exposed[k]` pour $k \in \{2, 4\}$ GPU selon le modèle sans recouvrement ($2(k-1)S\beta_\textrm{link}/k$) et selon le modèle à recouvrement complet (`last_bucket`) :

<!--en:b6403425-->
Évaluons maintenant le passage à l'échelle faible à 256 exemples par GPU (`step_time(k, 256)`) sur $k \in \{1, 2, 4\}$ GPU et comparons le débit mesuré, l'efficacité de passage à l'échelle et le surcoût exposé `weak[k] - weak[1]` aux deux prédictions :

<!--en:fabf84c6-->
À environ 2,4 Go/s de bande passante de bus, un all-reduce non recouvert de 45 Mo prend environ 18 ms sur deux GPU et environ 28 ms sur quatre. Dans nos mesures en passage à l'échelle faible, quatre GPU atteignent $3.1\text{--}3.3\times$ le débit d'un seul GPU (efficacité de 77 à 83 %) – épousant étroitement la prédiction *sans recouvrement* et restant bien en deçà de la prédiction du modèle à recouvrement complet par compartiments.

<!--en:8c2f51ca-->
En passage à l'échelle fort (lot global fixé à 512 exemples, de sorte que chacun des $k$ GPU traite $512/k$ exemples tandis que le volume de communication reste constant), l'efficacité recule davantage encore à $k = 4$ :

<!--en:b5d509d0-->
### Les hypothèses du modèle par compartiments

<!--en:4ca093b8-->
Pourquoi le recouvrement a-t-il masqué une si faible part des communications ? Le modèle par compartiments postule que (1) le all-reduce de chaque compartiment démarre pendant la passe arrière, (2) NCCL tourne à la cadence de son banc d'essai isolé et (3) les noyaux de calcul arrière ne ralentissent pas lorsque NCCL s'exécute à leurs côtés. Profiler le GPU 0 dans trois configurations – 1 GPU, 2 GPU sans communications et 2 GPU avec communications – met ces trois hypothèses à l'épreuve :

<!--en:beb7c03b-->
Exécuter `profile_step` à $b = 256$ exemples par GPU dans ces trois configurations – un GPU, deux GPU sans synchronisation des gradients et deux GPU avec all-reduce – décompose le temps réel du pas entre le calcul sur le périphérique et la durée des noyaux NCCL :

<!--en:6292a865-->
Deux GPU sans communications exécutent le pas exactement à la même vitesse qu'un seul GPU, et les noyaux de NCCL durent 20 à 22 ms (conformément aux 18 ms du banc d'essai isolé). C'est la troisième hypothèse qui est prise en défaut : **lorsque NCCL s'exécute concurremment à la passe arrière, les noyaux de calcul eux-mêmes ralentissent de 8 à 13 ms**. Sur des GPU dépourvus d'accès pair-à-pair, NCCL copie les données via la mémoire hôte à l'aide de ses propres noyaux exécutés sur les SM du GPU, mobilisant ainsi des multiprocesseurs de flux et de la bande passante mémoire que la passe arrière utiliserait autrement.

<!--en:44901085-->
Une variable d'environnement NCCL non documentée (`NCCL_SHM_USE_CUDA_MEMCPY=1`, présente de NCCL 2.28 à NCCL 2.30) permet de déporter ces copies en mémoire hôte vers les moteurs de copie DMA du GPU lors de micro-bancs d'essai isolés :

<!--en:deda2485-->
Cette même option provoque un interblocage (deadlock) de DDP dès que ses all-reduce recouvrent le calcul de la passe arrière.

<!--en:e5ef6ff2-->
Sur des GPU de centre de données reliés par NVLink (450 à 900 Go/s par direction, :numref:`subsec_hw-interconnects`), le all-reduce de 45 Mo de ResNet-18 s'achève en bien moins d'une milliseconde et offre un passage à l'échelle quasi linéaire. Même avec un passage à l'échelle idéal, toutefois, le parallélisme de données continue de répliquer la totalité des $16N$ octets de paramètres et d'état de l'optimiseur sur chaque carte ; la :numref:`sec_sharding` partitionne cet état entre les GPU.

<!--en:30ac03ff-->
## Résumé

<!--en:36948aa3-->
En production, le parallélisme de données pilote $k$ GPU soit au moyen de $k$ processus indépendants synchronisés via NCCL, soit au moyen d'un programme unique partitionné par le compilateur, en regroupant les gradients par compartiments de 25 à 30 Mio afin de recouvrir les all-reduce avec la passe arrière. Une vérification sur un pas par rapport aux références mono-GPU révèle si la normalisation par lots emploie des statistiques locales par fragment ou des statistiques globales via des opérations collectives supplémentaires. Sur nos quatre RTX 4090 (communiquant par la mémoire hôte avec une bande passante de bus de 2,4 Go/s), quatre GPU délivrent $3.1\text{--}3.3\times$ le débit d'un seul GPU en passage à l'échelle faible, et le profilage des noyaux montre que la contention sur les SM induite par les noyaux NCCL relayés par l'hôte reprend l'essentiel du temps économisé par le recouvrement des communications avec la rétropropagation.

<!--en:2294243a-->
## Exercices

<!--en:7e19e56e-->
1. [code] **Découpage des données.** Dans `TRAIN_DDP`, le rang $r$ prélève au pas $s$ la tranche commençant à l'indice $(sk + r)b$ au sein d'une permutation aléatoire partagée.
    1. Supprimez `rank` de ce décalage afin que chaque processus prenne exactement les mêmes $b$ exemples. Prédisez le comportement de `step_time` à $k = 2$ ainsi que celui du gradient moyenné, puis vérifiez-le en affichant une somme de contrôle du mini-lot sur chaque rang.
    1. Rétablissez le décalage mais attribuez une graine aléatoire distincte à chaque rang. Quelle propriété de la répartition des mini-lots perd-on alors ?
    1. Proposez une assertion légère à l'exécution permettant de détecter dès le premier pas des fragments de données identiques entre les rangs.

<!--en:3de9337c-->
1. [code] **Découpage des données.** Dans `minibatches`, les indices sont placés avec `P('data')`.
    1. Placez-les plutôt avec `P()` afin que chaque GPU reçoive l'intégralité des indices. Prédisez quelles opérations collectives contient le `train_step` compilé et comment `step_time(2, 256)` se compare à `step_time(1, 256)`, puis vérifiez ces deux points.
    1. Rétablissez `P('data')` et, à l'intérieur de `train_step`, contraignez `X[idx]` à `NamedSharding(mesh, P(None, 'data'))`, divisant ainsi la hauteur de l'image entre les GPU. Quelles valeurs de bord les GPU voisins doivent-ils s'échanger pour une convolution $3 \times 3$, et quelle opération collective apparaît dans le HLO compilé ?

<!--en:77f4c861-->
2. **Extrapolation en passage à l'échelle faible.** Supposons qu'un pas sur $k$ GPU prenne le temps mono-GPU $t_1$ augmenté d'une communication exposée proportionnelle au trafic en anneau $2(k-1)S/k$.
    1. Exprimez l'efficacité en passage à l'échelle faible $E(k) = t_1 / t_{\textrm{step}}(k)$ en fonction d'une seule constante, calibrez celle-ci sur la valeur mesurée $E(2)$, puis comparez sa prédiction pour $E(4)$ à la mesure obtenue à la :numref:`subsec_mgp-scaling`.
    1. Avec une accumulation de gradients sur $a$ micro-lots de 256 exemples par GPU (en ne communiquant qu'au dernier micro-lot), déterminez le plus petit entier $a$ portant $E(4)$ à 95 % et indiquez comment évolue la taille du lot global.

<!--en:553c3576-->
3. [code] **Taille des compartiments.** ● Modélisez le recouvrement par compartiments (:numref:`fig_ddp_overlap`) en supposant qu'une passe arrière de durée $t_b$ libère $n$ compartiments égaux aux instants $i\,t_b/n$ ($i = 1, \ldots, n$) et que le all-reduce de chaque compartiment prenne séquentiellement un temps $\alpha + \tau/n$, où $\tau = S\,\beta_\textrm{link}$.
    1. Montrez que la communication exposée après la fin de la passe arrière vaut
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       et déterminez le nombre optimal $n$ lorsque $\tau < t_b$ par rapport au cas $\tau > t_b$.
    1. Balayez `bucket_cap_mb` dans `DDP` de 1 Mo à 100 Mo pour $k = 2$ et comparez la communication exposée mesurée aux prédictions du modèle.
   :exlabel:`ex_mgp-buckets`

<!--en:bf6b432e-->
4. [code] **Normalisation par lots synchronisée.** ● La vérification sur un pas de la :numref:`subsec_mgp-production` a montré que DDP normalise par défaut chaque fragment à l'aide de statistiques locales.
    1. Convertissez `model` dans `CHECK_DDP` à l'aide de `nn.SyncBatchNorm.convert_sync_batchnorm` avant de l'envelopper dans `DDP`, puis répétez le test. Quelle référence mono-GPU reproduit-il désormais ?
    1. Comptez les opérations collectives supplémentaires ajoutées par pas par `SyncBatchNorm`, mesurez `step_time` pour $k = 2$ et $k = 4$, et expliquez pourquoi leur durée dépasse le produit de leur volume d'octets par $\beta_\textrm{link}$.
   :exlabel:`ex_mgp-syncbn`

<!--en:8e21cfd8-->
3. [code] **Taille des compartiments.** ● Modélisez le recouvrement par compartiments (:numref:`fig_ddp_overlap`) en supposant qu'une passe arrière de durée $t_b$ libère $n$ compartiments égaux aux instants $i\,t_b/n$ ($i = 1, \ldots, n$) et que le all-reduce de chaque compartiment prenne séquentiellement un temps $\alpha + \tau/n$, où $\tau = S\,\beta_\textrm{link}$.
    1. Montrez que la communication exposée après la fin de la passe arrière vaut
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       et déterminez le nombre optimal $n$ lorsque $\tau < t_b$ par rapport au cas $\tau > t_b$.
    1. Balayez `--xla_gpu_all_reduce_combine_threshold_bytes` de 1 Mo à 100 Mo dans des processus neufs, comptez les all-reduce de gradients résultants et comparez la communication exposée mesurée aux prédictions du modèle.
   :exlabel:`ex_mgp-buckets`

<!--en:20d756af-->
4. [code] **Statistiques de normalisation par lots.** ● Sous `nnx.jit` avec des axes de maillage en mode `Auto`, la normalisation par lots calcule des statistiques globales sur l'ensemble des GPU.
    1. Rendez compte des 74 petits all-reduce relevés dans `allreduce_megabytes(compiled)` à partir du nombre de couches `BatchNorm` de `resnet18` ainsi que de la passe avant et de la passe arrière.
    1. Appelez `model.eval()` avant la compilation afin que `BatchNorm` emploie ses moyennes mobiles au lieu des statistiques du lot, vérifiez que les petits all-reduce disparaissent et mesurez le temps de pas qu'ils coûtaient à $k = 1, 2, 4$.
   :exlabel:`ex_mgp-syncbn`

<!--en:423a7b67-->
[Discussions](https://d2l.discourse.group/t/36792)

<!--en:3f48dac5-->
Parallélisme de données distribué (DDP) en pratique : compartimentage et recouvrement<br>**SPMD multi-processus ou compilé · compartimentage des gradients · recouvrement arrière · sémantique de BatchNorm · passage à l'échelle et contention des SM**

<!--en:c39f4f82-->
::: {.slide title="Du modèle jouet LeNet à ResNet-18 intensif en calcul" only="pytorch"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:26271afe-->
- **Pourquoi LeNet a plafonné à la §{sec_multi_gpu} :** un seul fil Python émettait séquentiellement vers les deux GPU ($k \cdot h_{\textrm{step}}$), et le all-reduce attendait la fin de `backward()`.

<!--en:766d3bf2-->
- **Remèdes de DDP en production :** lance **1 processus par GPU** (`torchrun`) et déclenche des all-reduce compartimentés *pendant* `backward()`.

<!--en:6fb6c76f-->
- **Banc d'essai ResNet-18 ($64 \times 64$, $b=256$) :** occupe chaque RTX 4090 pendant $\sim 100\text{ ms/step}$ sur $11.2\text{M}$ de paramètres ($S = 45\text{ MB}$), révélant le recouvrement réel des communications.

<!--en:baf56e1b-->
::: {.slide title="Du modèle jouet LeNet à ResNet-18 intensif en calcul" only="jax"}

<!--en:e02fdbdc-2-->
[Motivation]{.kicker}

<!--en:26271afe-2-->
- **Pourquoi LeNet a plafonné à la §{sec_multi_gpu} :** un seul fil Python émettait séquentiellement vers les deux GPU ($k \cdot h_{\textrm{step}}$), et le all-reduce attendait la fin de `backward()`.

<!--en:01ea7f28-->
- **Remède compilé en parallélisme de données :** compile **1 programme multi-GPU** (`jax.jit`) dont les all-reduce insérés par XLA s'exécutent *pendant* la passe arrière.

<!--en:6fb6c76f-2-->
- **Banc d'essai ResNet-18 ($64 \times 64$, $b=256$) :** occupe chaque RTX 4090 pendant $\sim 100\text{ ms/step}$ sur $11.2\text{M}$ de paramètres ($S = 45\text{ MB}$), révélant le recouvrement réel des communications.

<!--en:b26faf98-->
::: {.slide title="SPMD multi-processus : un processus Python par GPU" only="pytorch"}

<!--en:728ab2d9-->
[Modèles d'exécution]{.kicker}

<!--en:e8d87c33-->
- **SPMD multi-processus (`torchrun` + `DDP`) :** lance $k$ processus Python indépendants (1 par GPU) ; des crochets autograd déclenchent des all-reduce NCCL asynchrones par compartiments pendant `backward()`.

<!--en:39fdb034-->
::: {.slide title="SPMD partitionné par le compilateur : un programme pour k GPU" only="jax"}

<!--en:728ab2d9-2-->
[Modèles d'exécution]{.kicker}

<!--en:104e3863-->
- **SPMD partitionné par le compilateur (`jax.jit` + `Mesh`) :** un processus unique trace une fonction mono-périphérique annotée avec `NamedSharding` ; XLA (GSPMD/Shardy) insère et recouvre les opérations collectives NCCL dans le graphe HLO.

<!--en:d99e3656-->
::: {.slide title="Comment DDP corrige en production la boucle écrite à la main" only="pytorch"}

<!--en:88567b84-->
[PyTorch DDP]{.kicker}

<!--en:12285187-->
- **Émission hôte parallèle ($1 \cdot h_{\textrm{step}}$) :** chacun des $k$ rangs `torchrun` pilote son propre GPU concurremment, supprimant le goulet mono-fil $k \cdot h_{\textrm{step}}$.

<!--en:5ef8f6b9-->
- **Opérations collectives NCCL en anneau ou en arbre :** remplacent la collecte en étoile engorgée en $O(kS)$ par des réductions NCCL optimales en bande passante ($\frac{2(k-1)}{k}S$).

<!--en:24610f06-->
- **Crochets arrière pipelinés :** déclenchent des all-reduce asynchrones sur des compartiments inversés de $25\text{ MiB}$ pendant que les premières couches rétropropagent encore.

<!--en:227417f6-->
::: {.slide title="Comment le partitionnement du compilateur automatise le parallélisme" only="jax"}

<!--en:d7ab51d6-->
[JIT partitionné en JAX]{.kicker}

<!--en:f007d007-->
- **Code utilisateur mono-périphérique :** on écrit un `train_step(model, opt, X, y, idx)` standard sans `shard_map`, `ravel_pytree` ni `lax.psum` manuels.

<!--en:02f501bb-->
- **Synthèse automatique des opérations collectives :** marquer les poids comme répliqués (`P()`) et les indices du lot comme partitionnés (`P('data')`) indique à XLA d'insérer automatiquement les all-reduce des gradients.

<!--en:24644b2a-->
- **Fusion asynchrone à 30 Mio :** XLA fusionne les all-reduce jusqu'à $30\text{ MiB}$ et ordonnance le calcul arrière entre `all-reduce-start` et `all-reduce-done`.

<!--en:51ec55b7-->
::: {.slide title="Un processus par GPU avec torchrun et DDP" only="pytorch"}

<!--en:923104f1-->
[Flux multi-processus]{.kicker}

<!--en:dd16d8cb-->
`torchrun --standalone --nproc-per-node=k` lance $k$ processus ; chacun s'attache à son GPU via `LOCAL_RANK` et enveloppe le modèle dans `DDP` :

<!--en:43426f53-->
DDP diffuse les paramètres et tampons initiaux depuis le rang $0$ à la construction et enregistre des crochets autograd sur chaque paramètre pour émettre des all-reduce NCCL par compartiments pendant `backward()`.

<!--en:627c56f7-->
::: {.slide title="Placement déclaratif sur maillage avec NamedSharding" only="jax"}

<!--en:081419f0-->
[Flux de partitionnement sur maillage]{.kicker}

<!--en:966ce62e-->
En JAX, on écrit `train_step` comme pour un seul GPU, on réplique le modèle (`P()`) et l'on partitionne les indices du mini-lot (`P('data')`) sur un maillage `Auto` :

<!--en:ae45aa85-->
Comme `model` est répliqué (`P()`) tandis que `idx` est partitionné (`P('data')`), dériver la perte moyenne sur `'data'` impose automatiquement un all-reduce le long de `'data'` afin de maintenir les paramètres mis à jour répliqués.

<!--en:fe5a93a6-->
::: {.slide title="Recouvrir les all-reduce compartimentés avec la rétropropagation"}

<!--en:be09af21-->
[Recouvrement des communications]{.kicker}

<!--en:6fbdd9fc-->
- **Production des gradients en ordre inverse :** la rétropropagation calcule les gradients depuis la couche de sortie finale jusqu'à la première couche d'entrée.

<!--en:49953467-->
- **Pipeline communications-calcul :** regrouper les gradients en **compartiments** de $25\text{--}30\text{ MiB}$ dans l'ordre inverse des paramètres permet d'exécuter le all-reduce de chaque compartiment sur un flux de communication distinct pendant que les couches antérieures rétropropagent encore.

<!--en:5efbf928-->
::: {.slide title="Compromis sur la taille des compartiments et modèle idéal"}

<!--en:e65677b7-->
[Modèle par compartiments]{.kicker}

<!--en:d9fba47b-->
- **Compartiments minuscules ($c \gg 1$) contre 1 compartiment géant ($c = 1$) :** de petits compartiments paient la latence $c\alpha$ des dizaines de fois ; un compartiment unique attend la fin complète de la passe arrière.

<!--en:1253f937-->
- **Optimum autour de 25–30 Mio :** sous recouvrement idéal (liaisons rapides, aucune contention sur les SM), tous les compartiments sauf le dernier $S_{\textrm{last}}$ sont masqués derrière la rétropropagation.

<!--en:0ca0117e-->
::: {.slide title="Compartimentage en ordre inverse dans PyTorch DDP (1 et 25 Mio)" only="pytorch"}

<!--en:976c295c-->
[Compartiments DDP]{.kicker}

<!--en:1a6f49c1-->
PyTorch DDP ferme le premier compartiment à $1\text{ MiB}$ (afin que la communication démarre quasi immédiatement) et les suivants à `bucket_cap_mb = 25` ($25\text{ MiB} = 26.2\text{ MB}$) :

<!--en:d6d59017-->
- **Agencement des compartiments de ResNet-18 ($S = 44.7\text{ MB}$ au total) :** parcourir `reversed(list(net.parameters()))` forme trois compartiments de **$9.5\text{ MB}$, $26.5\text{ MB}$ et $8.7\text{ MB}$** (un seul tenseur de poids `Conv2d` de fin de réseau pesant $9.4\text{ MB}$ dépasse à lui seul le premier plafond de $1\text{ MiB}$).

<!--en:713a9638-->
- **Prédiction sous recouvrement idéal :** si les deux premiers compartiments ($9.5$ et $26.5\text{ MB}$) s'achèvent pendant la rétropropagation, seul le dernier compartiment **$S_{\textrm{last}} = 8.7\text{ MB}$** (contenant les premières couches, calculées en dernier) reste exposé, divisant par **$5\times$** la communication exposée.

<!--en:d6ce97df-->
::: {.slide title="Regroupement asynchrone des all-reduce dans XLA (30 Mio)" only="jax"}

<!--en:d3936478-->
[Fusion collective XLA]{.kicker}

<!--en:22148851-->
En JAX, la passe `all-reduce-combiner` de XLA fusionne les all-reduce de gradients jusqu'à un seuil de $30\text{ MiB}$ (`--xla_gpu_all_reduce_combine_threshold_bytes`) :

<!--en:5c9d7cd5-->
- **Agencement des tampons de ResNet-18 ($S = 44.7\text{ MB}$ au total) :** XLA regroupe les gradients des paramètres en deux paires asynchrones `all-reduce-start` / `all-reduce-done` de **$25.8\text{ MB}$** et **$18.9\text{ MB}$**, en ordonnancant les convolutions arrière entre `start` et `done`.

<!--en:3db25691-->
- **Prédiction sous recouvrement idéal :** si le premier tampon de $25.8\text{ MB}$ se termine pendant la rétropropagation des couches antérieures, seul le second tampon **$S_{\textrm{last}} = 18.9\text{ MB}$** demeure exposé après la fin du calcul arrière.

<!--en:95737bc5-->
::: {.slide title="Test sur un pas : BatchNorm locale par fragment dans PyTorch DDP" only="pytorch"}

<!--en:f43a71ed-->
[Sémantique de BatchNorm]{.kicker}

<!--en:59d1fba6-->
Contrairement à LeNet, ResNet-18 contient des couches `BatchNorm2d`. Comparer un pas DDP à 2 GPU sur $256$ images à (a) un GPU sur les $256$ images et (b) un GPU accumulant deux moitiés de $128$ images révèle ce que calcule `BatchNorm2d` :

<!--en:2ee742e6-->
- **Statistiques locales par fragment par défaut :** PyTorch DDP normalise le fragment de $128$ images de chaque GPU avec **ses propres moyenne et variance locales**, coïncidant à $10^{-7}$ près avec l'accumulation des deux moitiés mais différant d'environ $\sim 6\%$ de la mise à jour avec BatchNorm globale sur 256 images.

<!--en:fda4ab83-->
::: {.slide title="Test sur un pas : BatchNorm globale sous maillage Auto en JAX" only="jax"}

<!--en:f43a71ed-2-->
[Sémantique de BatchNorm]{.kicker}

<!--en:fdb3a971-->
Comparer un pas `nnx.jit` à 2 GPU sur $256$ images à (a) un GPU sur les $256$ images et (b) un GPU accumulant deux moitiés de $128$ images révèle quelles statistiques emploie BatchNorm :

<!--en:fcdbcc9f-->
- **Statistiques globales du lot en mode `Auto` :** comme la dimension du lot est partitionnée sur `'data'` en mode `AxisType.Auto`, XLA répartit les réductions de moyenne et de variance de BatchNorm sur **l'ensemble des GPU globalement**, reproduisant fidèlement la mise à jour mono-GPU sur 256 images ($\sim 10^{-5}$, contre $1.7 \times 10^{-2}$ vis-à-vis de deux moitiés indépendantes).

<!--en:8271517a-->
::: {.slide title="Compromis entre BatchNorm locale et SyncBatchNorm" only="pytorch"}

<!--en:6e5c7db9-->
[Synchronisation des statistiques]{.kicker}

<!--en:42b5f2ad-->
Quand la normalisation locale par fragment pose-t-elle problème, et combien coûte sa synchronisation ?

<!--en:75a578c3-->
- **Quand la BatchNorm locale suffit :** lorsque la taille de fragment par GPU $b = B/k$ est grande ($b \ge 32\text{--}64$ images/GPU), les moyennes et variances par fragment sont peu bruitées et évitent toute barrière de communication lors de la passe avant.

<!--en:c08b1a43-->
- **Quand `nn.SyncBatchNorm` s'impose :** en détection d'objets ou en segmentation avec de minuscules lots par GPU ($b = 1\text{--}4$ images haute résolution/GPU), les statistiques locales deviennent trop bruitées ; `nn.SyncBatchNorm.convert_sync_batchnorm(model)` insère un all-reduce à **chaque couche BatchNorm** lors de la passe avant et de la passe arrière (ajoutant des dizaines de points de synchronisation limités par la latence $\alpha$).

<!--en:4ce2697d-->
::: {.slide title="Inspecter les opérations collectives émises dans le HLO compilé" only="jax"}

<!--en:8b56306d-->
[Opérations collectives du compilateur]{.kicker}

<!--en:60128aae-->
Analyser le texte HLO compilé (`compiled.as_text()`) avec `allreduce_megabytes` confirme à la fois les deux tampons fusionnés de gradients et les réductions globales de BatchNorm :

<!--en:fa62ed27-->
- **Deux grands tampons + 74 minuscules appels :** les deux grands all-reduce ($25.8\text{ MB}$ et $18.9\text{ MB}$) transportent les $44.7\text{ MB}$ de gradients des paramètres ; les $74$ petits all-reduce ($0.10\text{ MB}$ au total) synchronisent par canal les moyennes, variances et gradients d'activations à travers les 20 couches BatchNorm lors de la passe avant et de la passe arrière.

<!--en:535d16b0-->
::: {.slide title="Bogues silencieux de partitionnement des données à l'entraînement distribué"}

<!--en:aa8e1c30-->
[Pièges pratiques]{.kicker}

<!--en:155555e4-->
- **Bogue 1 (fragments identiques sur tous les rangs) :** omettre `rank` dans le décalage de tranche (ou placer les indices avec `P()`) fait calculer les $k$ GPU exactement sur les mêmes $b$ exemples, gaspillant $k-1$ GPU.

<!--en:877cda21-->
- **Bogue 2 (mélanges non initialisés par la même graine) :** des permutations aléatoires indépendantes tirent les exemples *avec remise* entre les rangs au lieu de partitionner l'époque.

<!--en:1c7303e5-->
- **Parade dès le pas 1 :** vérifier par assertion que les sommes de contrôle des mini-lots diffèrent d'un rang à l'autre tout en partageant la graine de l'époque.

<!--en:f9b47f8f-->
::: {.slide title="Borner la communication exposée : sans recouvrement contre compartiments"}

<!--en:f71d221d-->
[Prédictions analytiques]{.kicker}

<!--en:ac235475-->
On mesure d'abord $\beta_{\textrm{link}}$ sur un all-reduce NCCL nu de $256\text{ MB}$ ($\sim 2.4\text{ GB/s}$ de bande passante de bus, soit $\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$) avant d'évaluer les deux bornes théoriques de la communication exposée $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ en passage à l'échelle faible :

<!--en:d5005e2e-->
- **Deux prédictions tranchées :** sans recouvrement, la communication exposée doit valoir **$\sim 18\text{ ms}$** ($k=2$) et **$\sim 28\text{ ms}$** ($k=4$) ; avec un recouvrement idéal par compartiments, seul le dernier compartiment ou tampon reste exposé (**$4\text{--}8\text{ ms}$** à $k=2$, **$5\text{--}12\text{ ms}$** à $k=4$).

<!--en:ff262940-->
::: {.slide title="Passage à l'échelle faible sur quatre GPU : débit multiplié par 3,1–3,3×"}

<!--en:71a06e07-->
[Mesure en échelle faible]{.kicker}

<!--en:0b28927f-->
Fixer la taille du lot par GPU à $b = 256$ images/GPU sur $k \in \{1, 2, 4\}$ GPU permet de mesurer le débit en passage à l'échelle faible et la communication exposée $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ :

<!--en:1a5b0948-->
Quatre GPU atteignent **$3.1\text{--}3.3\times$ le débit mono-GPU** ($77\text{--}83\%$ d'efficacité), et la communication exposée mesurée rejoint la **prédiction sans recouvrement** ($\sim 18\text{ ms}$ à $k=2$, $\sim 28\text{ ms}$ à $k=4$) plutôt que le modèle idéal par compartiments.

<!--en:c8950dcf-->
::: {.slide title="Passage à l'échelle fort sur quatre GPU : part de calcul décroissante"}

<!--en:e9389891-->
[Mesure en échelle forte]{.kicker}

<!--en:d16540a6-->
Passage à l'échelle fort à lot global fixe $B = 512$ ($b = 512/k$ par GPU), $k \in \{1, 2, 4\}$ :

<!--en:d325cd8d-->
- **Pourquoi l'échelle forte décline plus vite à $k = 4$ :** à $k = 4$, chaque GPU ne traite plus que $128$ images (divisant par deux le temps de calcul arrière local par rapport à $b = 256$), alors que le volume $\frac{2(k-1)}{k}S = 1.5\,S$ du all-reduce de $45\text{ MB}$ reste entier.

<!--en:b794134a-->
::: {.slide title="Pourquoi le recouvrement a-t-il si peu masqué ? Profilage du GPU 0"}

<!--en:c7cfc960-->
[Test des hypothèses par compartiments]{.kicker}

<!--en:a25d5f46-->
Pour comprendre pourquoi la communication exposée suit la formule sans recouvrement bien que les compartiments démarrent pendant `backward()`, on profile le GPU 0 sur trois exécutions : (1) 1 GPU, (2) 2 GPU sans communication (`no_sync` / `shard_map`) et (3) 2 GPU avec communication complète :

<!--en:b7bbd273-->
**L'hypothèse 3 du modèle par compartiments est invalidée :** si les noyaux de communication de NCCL chevauchent bien la rétropropagation dans le temps, **les noyaux de calcul arrière exécutés concurremment à NCCL ralentissent de $8\text{--}13\text{ ms}$**, reprenant l'essentiel du gain procuré par le recouvrement.

<!--en:a6a406dd-->
::: {.slide title="Contention sur les SM due aux noyaux de copie NCCL relayés par l'hôte" only="pytorch"}

<!--en:f08d41f0-->
[Goulet de transport]{.kicker}

<!--en:338f8c3e-->
Pourquoi l'exécution d'un all-reduce NCCL ralentit-elle les noyaux de convolution simultanés sur la station de référence ?

<!--en:2927e363-->
- **Transfert NCCL sans accès pair-à-pair (P2P) :** les RTX 4090 grand public étant dépourvues de NVLink et de P2P PCIe, NCCL fait transiter chaque bloc par la DRAM hôte partagée (`SHM`) en exécutant des **noyaux dédiés sur les SM du GPU** qui lisent/écrivent via PCIe et additionnent les blocs sur les SM.

<!--en:b29c6dd8-->
- **Contention des ressources :** ces noyaux SM de NCCL entrent directement en concurrence avec les noyaux arrière de convolution et de GEMM pour les **multiprocesseurs de flux** et la **bande passante DRAM**.

<!--en:5f0a1604-->
Déporter les copies relayées par l'hôte sur les moteurs DMA (`NCCL_SHM_USE_CUDA_MEMCPY=1`) multiplie par $4\text{--}5\times$ la bande passante d'un all-reduce nu, mais bloque PyTorch DDP par interblocage dès qu'il recouvre la passe arrière ; toujours valider les options de transport sur la boucle d'entraînement réelle.

<!--en:ca762d90-->
::: {.slide title="Contention sur les SM due aux noyaux de copie NCCL relayés par l'hôte" only="jax"}

<!--en:f08d41f0-2-->
[Goulet de transport]{.kicker}

<!--en:338f8c3e-2-->
Pourquoi l'exécution d'un all-reduce NCCL ralentit-elle les noyaux de convolution simultanés sur la station de référence ?

<!--en:2927e363-2-->
- **Transfert NCCL sans accès pair-à-pair (P2P) :** les RTX 4090 grand public étant dépourvues de NVLink et de P2P PCIe, NCCL fait transiter chaque bloc par la DRAM hôte partagée (`SHM`) en exécutant des **noyaux dédiés sur les SM du GPU** qui lisent/écrivent via PCIe et additionnent les blocs sur les SM.

<!--en:b29c6dd8-2-->
- **Contention des ressources :** ces noyaux SM de NCCL entrent directement en concurrence avec les noyaux arrière de convolution et de GEMM pour les **multiprocesseurs de flux** et la **bande passante DRAM**.

<!--en:75df2a19-->
Déporter les copies relayées par l'hôte sur les moteurs DMA (`NCCL_SHM_USE_CUDA_MEMCPY=1`) multiplie par $4\text{--}5\times$ la bande passante d'un all-reduce nu, mais un micro-banc d'essai isolé ne préjuge en rien de la boucle avec recouvrement ; toujours valider les options de transport sur la boucle d'entraînement réelle.

<!--en:f2f2fd7e-->
::: {.slide title="Relais PCIe par l'hôte contre interconnexions NVLink"}

<!--en:0c8a12a8-->
[Incidence de l'interconnexion]{.kicker}

<!--en:b31cad40-->
- **PCIe 4.0 grand public via DRAM hôte (bus à $\sim 2.4\text{ GB/s}$) :** un all-reduce de $45\text{ MB}$ à $k=4$ prend $\sim 28\text{ ms}$ et dispute les SM au calcul, limitant l'efficacité en échelle faible à $77\text{--}83\%$ ($3.1\text{--}3.3\times$).

<!--en:9e6c2e94-->
- **NVLink 4/5 en centre de données ($450\text{--}900\text{ GB/s}$) :** ce même all-reduce de $45\text{ MB}$ s'achève en $< 0.2\text{ ms}$ via des moteurs dédiés, atteignant $>99\%$ d'efficacité ($\approx 4.0\times$).

<!--en:7a261daa-->
- **Obstacle suivant :** même sur NVLink, DDP réplique la totalité des $16N$ octets d'état sur chaque GPU (§{sec_sharding}).

<!--en:94b9cc06-->
::: {.slide title="Vérification des acquis : compartimentage, BatchNorm et passage à l'échelle" only="pytorch"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:1ee91468-->
Évaluer les mécanismes du parallélisme de données en production à travers trois questions diagnostiques :

<!--en:7284b3af-->
1. Dans quel ordre des paramètres DDP remplit-il les compartiments de gradients, et pourquoi l'ordre direct des couches ($1, 2, \ldots, L$) ruinerait-il le recouvrement des communications ?

<!--en:4b6706f7-->
2. Sur quatre RTX 4090, le passage à l'échelle faible à $b = 256$ images/GPU a donné une efficacité $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$ ($t_1 \approx 100\text{ ms}$ de calcul + $28\text{ ms}$ de all-reduce exposé). Si l'on accumule les gradients sur $a = 5$ micro-lots de $256$ images par GPU avant d'exécuter le all-reduce (`model.no_sync()` sur les $4$ premiers micro-lots), que devient l'efficacité $E(4)$ ?

<!--en:df806d12-->
3. Lors d'un test sur 1 pas comparant un entraînement à 2 GPU à un entraînement à 1 GPU sur un réseau doté de `BatchNorm`, quelle référence mono-GPU le mode `DDP` par défaut reproduit-il ?

<!--en:557b98b6-->
**Réponses :**

<!--en:71f82d96-->
1. **L'ordre inverse des paramètres ($L, L-1, \ldots, 1$) :** car `backward()` produit les gradients de la couche $L$ vers la couche $1$. Un compartiment rangé dans l'ordre direct et contenant la couche $1$ ne pourrait démarrer qu'à la toute fin de `backward()`.

<!--en:518d6017-->
2. **$\mathbf{E(4) \approx 95\%}$ :** le calcul local est multiplié par $5\times$ à $5 \times 100 = 500\text{ ms}$ tandis que l'unique all-reduce reste à $28\text{ ms}$, d'où $E(4) = \frac{500}{500 + 28} \approx 94.7\%$ (au prix d'un lot global $5\times$ plus grand, $B = 5 \times 4 \times 256 = 5{,}120$).

<!--en:eaf3cd9c-->
3. **`DDP`** emploie par défaut des statistiques locales par fragment (reproduisant **1 GPU accumulant deux moitiés de taille $B/2$**).

<!--en:2de9da18-->
::: {.slide title="Vérification des acquis : compartimentage, BatchNorm et passage à l'échelle" only="jax"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:1ee91468-2-->
Évaluer les mécanismes du parallélisme de données en production à travers trois questions diagnostiques :

<!--en:e624febf-->
1. Dans quel ordre des paramètres faut-il regrouper les gradients en compartiments, et pourquoi l'ordre direct des couches ($1, 2, \ldots, L$) ruinerait-il le recouvrement des communications ?

<!--en:a1825221-->
2. Sur quatre RTX 4090, le passage à l'échelle faible à $b = 256$ images/GPU a donné une efficacité $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$ ($t_1 \approx 100\text{ ms}$ de calcul + $28\text{ ms}$ de all-reduce exposé). Si l'on accumule les gradients sur $a = 5$ micro-lots de $256$ images par GPU avant d'exécuter le all-reduce, que devient l'efficacité $E(4)$ ?

<!--en:d91f24c3-->
3. Lors d'un test sur 1 pas comparant un entraînement à 2 GPU à un entraînement à 1 GPU sur un réseau doté de `BatchNorm`, quelle référence mono-GPU le partitionnement `Auto` reproduit-il ?

<!--en:557b98b6-2-->
**Réponses :**

<!--en:71f82d96-2-->
1. **L'ordre inverse des paramètres ($L, L-1, \ldots, 1$) :** car `backward()` produit les gradients de la couche $L$ vers la couche $1$. Un compartiment rangé dans l'ordre direct et contenant la couche $1$ ne pourrait démarrer qu'à la toute fin de `backward()`.

<!--en:518d6017-2-->
2. **$\mathbf{E(4) \approx 95\%}$ :** le calcul local est multiplié par $5\times$ à $5 \times 100 = 500\text{ ms}$ tandis que l'unique all-reduce reste à $28\text{ ms}$, d'où $E(4) = \frac{500}{500 + 28} \approx 94.7\%$ (au prix d'un lot global $5\times$ plus grand, $B = 5 \times 4 \times 256 = 5{,}120$).

<!--en:a2264ab8-->
3. **Le partitionnement `Auto`** insère des réductions inter-GPU pour les statistiques de BatchNorm (reproduisant **1 GPU sur le lot complet $B$**).

<!--en:41573c56-->
::: {.slide title="Résumé : parallélisme de données en production et recouvrement" only="pytorch"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:245fd9ed-->
- **Exécution SPMD :** `torchrun` + `DDP` ($k$ processus) supprime le goulet d'émission mono-fil $k \cdot h_{\textrm{step}}$.

<!--en:6de04781-->
- **Compartimentage en ordre inverse :** regrouper les gradients par compartiments inversés de $25\text{--}30\text{ MiB}$ pipeline les all-reduce NCCL avec la rétropropagation.

<!--en:8854fcb2-->
- **Vérification et contention :** toujours exécuter un test sur 1 pas (détectant les bogues de BatchNorm et de découpage) et profiler la contention des SM sur les liaisons PCIe relayées par l'hôte.

<!--en:d278285f-->
::: {.slide title="Résumé : parallélisme de données en production et recouvrement" only="jax"}

<!--en:c5a222f8-2-->
[Points clés]{.kicker}

<!--en:92c2b61f-->
- **Exécution SPMD :** `jax.jit` + `NamedSharding` (1 programme compilé) supprime le goulet d'émission mono-fil $k \cdot h_{\textrm{step}}$.

<!--en:6de04781-2-->
- **Compartimentage en ordre inverse :** regrouper les gradients par compartiments inversés de $25\text{--}30\text{ MiB}$ pipeline les all-reduce NCCL avec la rétropropagation.

<!--en:8854fcb2-2-->
- **Vérification et contention :** toujours exécuter un test sur 1 pas (détectant les bogues de BatchNorm et de découpage) et profiler la contention des SM sur les liaisons PCIe relayées par l'hôte.
