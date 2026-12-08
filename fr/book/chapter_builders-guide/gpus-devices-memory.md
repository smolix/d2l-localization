<!--en:a74121a0-->
# GPU, périphériques et mémoire

<!--en:916eade1-->
Depuis la :numref:`sec_oo-design`, notre `Trainer` accepte un argument `num_gpus` et l'ignore poliment. Pour les minuscules modèles des chapitres précédents, cela n'avait guère d'importance, car l'entraînement sur CPU se terminait en quelques secondes. Dès que les modèles montent en échelle, cependant, le placement sur périphérique fait la différence entre quelques secondes et plusieurs heures : un GPU de bureau moderne multiplie deux matrices $4096 \times 4096$ en moins de 2 millisecondes, tandis qu'un CPU nécessite un dixième de seconde ou davantage (comme nous le mesurons sur notre banc d'essai à la :numref:`subsec_async_dispatch`). Cette vitesse brute s'accompagne d'une contrainte matérielle stricte : le GPU possède sa propre mémoire dédiée (disons 24 GB sur une carte de bureau), et chaque tenseur qu'il manipule doit y résider.

<!--en:50553a47-->
Un modèle cible tiendra-t-il seulement en mémoire ? Notre modèle fil rouge à 8 milliards de paramètres nécessite 16 GB pour ses poids en bf16, ce qui tient aisément pour l'inférence. L'entraîner avec Adam en fp32 exige toutefois 128 GB d'état statique (:numref:`sec_parameters`) avant même de stocker une seule activation, bien au-delà de n'importe quelle carte unique de 24 GB ou 80 GB. Qu'un modèle tienne sur un périphérique, et que le GPU reste occupé à calculer ou reste bloqué à attendre des données, se résume à l'emplacement de chaque tenseur et au nombre d'octets qu'il consomme.

<!--en:c5e4f454-->
Dans cette section, nous répondons à trois questions centrales : comment les tenseurs et les modèles sont placés sur les CPU et les GPU et copiés de l'un à l'autre ; comment fonctionne l'exécution asynchrone sur GPU (et comment évaluer avec précision les performances des noyaux GPU) ; et ce qui remplit réellement la mémoire du GPU pendant l'entraînement, y compris la façon dont la *sauvegarde sélective des activations* (activation checkpointing) échange un surcoût de calcul contre des économies spectaculaires de mémoire. Nous intégrons ensuite l'ensemble dans le `Trainer` sensible au périphérique utilisé dans tout le reste de l'ouvrage. Alors que la :numref:`sec_parameters` et la :numref:`sec_numerics` comptaient les octets par paramètre et par nombre, nous plaçons ici ces octets sur du matériel réel (en reportant l'entraînement multi-GPU au :numref:`chap_performance`). Chaque cellule de code bascule proprement sur le CPU si aucun GPU n'est disponible, ce qui permet de vérifier l'exactitude des calculs même lorsque les mesures de temps exigent un GPU.

<!--en:55d9abc9-->
## Périphériques et placement

<!--en:d81f641b-->
### Objets de périphérique

<!--en:b6c53d98-->
Chaque tenseur réside sur un *périphérique* précis : soit le CPU associé à la mémoire vive (RAM) de l'hôte, soit un GPU individuel associé à sa mémoire embarquée. L'exécution de `nvidia-smi` dans un terminal affiche la liste de tous les GPU NVIDIA présents sur votre machine, leur mémoire totale et occupée, ainsi que les processus actifs. Bien que chaque framework nomme les périphériques de façon légèrement différente, tous les quatre obéissent à un même principe directeur : une opération s'exécute sur un seul périphérique, de sorte que tous ses opérandes doivent résider sur ce périphérique.

<!--en:fd176641-->
`npx.cpu()` et `npx.gpu(i)` désignent le CPU et le GPU $i$ (appelés `ctx` avant MXNet 2.0).

<!--en:50ad4bdc-->
`torch.device('cpu')` et `torch.device(f'cuda:{i}')` désignent le CPU et le GPU $i$.

<!--en:7dd4df34-->
`tf.device('/CPU:0')` et `tf.device(f'/GPU:{i}')` créent des contextes de placement sur périphérique.

<!--en:3b6b0920-->
`jax.devices('cpu')[0]` et `jax.devices('gpu')[i]` renvoient des descripteurs de périphériques matériels.

<!--en:908bf274-->
Nous encapsulons la détection des périphériques dans trois petites fonctions utilitaires que le reste du livre importe : une pour le CPU, une pour le GPU $i$, et une qui compte les GPU disponibles.

<!--en:9e7663db-->
La construction d'un objet de périphérique réussit toujours ; l'existence effective du matériel n'est vérifiée qu'au moment où un tenseur y est placé.

<!--en:ff4f3abe-->
Par défaut, TensorFlow recourt à un *placement souple* (soft placement), en se repliant silencieusement sur le CPU si le contexte GPU demandé n'existe pas.

<!--en:88afa312-->
`jax.devices('gpu')` interroge immédiatement le matériel présent et lève une erreur lorsqu'aucun GPU n'est détecté.

<!--en:359a59a9-->
À partir de `num_gpus`, nous définissons deux fonctions utilitaires de repli qui sélectionnent un GPU lorsqu'il y en a un et se replient sinon sur le CPU, ce qui permet au même code de notebook de s'exécuter sans modification sur des ordinateurs portables comme sur des serveurs équipés de GPU.

<!--en:a3d4d8c0-->
D'autres accélérateurs, tels que les GPU Apple Silicon (`mps`) et les TPU de Google, utilisent leurs propres identifiants de périphérique, mais les principes de placement exposés ci-dessous s'appliquent tout autant à chacun d'eux. Tout au long de cet ouvrage, nous nous concentrons sur les CPU et les GPU CUDA.

<!--en:0502bb7b-->
### Tableaux sur les périphériques

<!--en:7783326f-->
Chaque tenseur expose son emplacement via son attribut `device` :

<!--en:c5512ceb-->
Les tenseurs MXNet sont placés par défaut sur le CPU, sauf si `device=` est spécifié.

<!--en:011cba51-->
Les tenseurs PyTorch sont placés par défaut sur le CPU, sauf si `device=` est spécifié.

<!--en:0197a876-->
Les tenseurs TensorFlow sont placés par défaut sur le premier GPU lorsqu'il y en a un disponible (ou peuvent être placés explicitement via `with tf.device(...):`).

<!--en:cfd40027-->
Les tableaux JAX sont placés par défaut sur le premier GPU lorsqu'il y en a un disponible (ou peuvent être placés explicitement via `jax.device_put`).

<!--en:2b5ccf37-->
Allouer directement sur le périphérique cible évite une copie supplémentaire du CPU vers le GPU. Ci-dessous, nous plaçons `X` sur le premier GPU et `Y` sur le second GPU (avec repli sur le CPU lorsque moins de deux GPU sont présents) et essayons de les additionner :

<!--en:d9fba4f3-->
Additionner des tenseurs situés sur des périphériques différents lève immédiatement une erreur, ce qui évite des transferts inter-périphériques accidentels.

<!--en:fb299e23-->
En dehors d'un contexte de périphérique explicite, TensorFlow copie silencieusement les opérandes situés sur des périphériques distincts vers le périphérique par défaut (sauf si `tf.config.experimental.set_device_policy('explicit')` est activé).

<!--en:64b4456c-->
### Copie entre périphériques

<!--en:0e64e58e-->
Déplacer des tenseurs d'un périphérique à un autre est considérablement plus lent que d'effectuer des calculs dessus (la :numref:`subsec_async_dispatch` mesure cet écart), si bien qu'une copie silencieuse d'opérandes mal placés masquerait de graves problèmes de performance. Nous copions donc explicitement `X` sur le périphérique de `Y` (:numref:`fig_copyto`) avant de les additionner.

<!--en:10c2249b-->
![X réside sur le GPU 0 et Y sur le GPU 1. La copie Z de X sur le GPU 1 (en pointillés) permet d'exécuter Y + Z intégralement sur le GPU 1.](../img/bg-copyto.svg)

<!--en:0d398bd5-->
L'addition s'exécute alors et produit son résultat sur le second GPU aux côtés des deux opérandes. La règle pratique est simple : transférez les données une seule fois à la frontière de votre calcul (déplacer un tenseur vers un périphérique qu'il occupe déjà est essentiellement une opération sans effet) et maintenez toutes les opérations de la boucle interne sur cet unique périphérique.

<!--en:4481e7eb-->
La méthode assurant un tel déplacement est `to_device`, qui renvoie le tableau lui-même lorsqu'il s'y trouve déjà ; `copyto` effectue systématiquement une copie.

<!--en:ceaed4ec-->
### Modèles sur un périphérique

<!--en:e9a6ff47-->
Comme une passe avant combine les entrées avec les paramètres du modèle, le modèle tout entier doit résider sur le même périphérique que ses mini-lots. Grâce à l'arbre de modules de la :numref:`sec_model_construction`, chaque framework déplace ou initialise l'ensemble des paramètres en un seul appel.

<!--en:caa51f7c-->
Lorsque les entrées et les paramètres sont colocalisés sur le même périphérique, la passe avant s'y exécute et renvoie également sa sortie sur ce périphérique.

<!--en:2d2aba5b-->
Gardez deux règles de placement à l'esprit : déplacez ou initialisez le modèle sur son périphérique cible *avant* de construire l'optimiseur (afin que les moments de l'optimiseur soient alloués sur ce même périphérique), et allouez tout nouveau tenseur créé dans `forward` sur `X.device` plutôt que sur le CPU par défaut.

<!--en:e4d81c1f-->
## Exécution asynchrone

<!--en:30ce4cc6-->
### La file d'exécution

<!--en:222b5f47-->
Un GPU n'exécute pas les opérations de manière synchrone au moment où Python les invoque. Au lieu de cela, Python place chaque lancement de noyau dans la file de commandes du périphérique et rend la main immédiatement, ce qui permet au CPU de préparer le travail suivant pendant que le GPU traite sa file dans l'ordre. Ce pipeline masque le surcoût de Python, mais comporte un piège crucial pour les mesures de temps : chronométrer la durée d'une boucle Python mesure *la mise en file d'attente*, et non *l'exécution*. Ci-dessous, nous mettons en file d'attente 32 produits de matrices $4096 \times 4096$ et relevons l'horloge deux fois : juste après que Python a fini de les mettre en file, puis une fois que le périphérique a terminé de les calculer.

<!--en:01664299-->
MXNet distribue les opérations de façon asynchrone aussi bien sur CPU que sur GPU ; `npx.waitall()` bloque jusqu'à la fin du calcul.

<!--en:91d24936-->
JAX distribue les opérations de façon asynchrone aussi bien sur CPU que sur GPU ; `B.block_until_ready()` bloque jusqu'à la fin du calcul.

<!--en:16430a33-->
Les noyaux GPU s'exécutent de façon asynchrone tandis que les opérations sur CPU s'exécutent de façon synchrone ; `torch.cuda.synchronize()` attend la fin de toutes les tâches GPU mises en file d'attente.

<!--en:cf43f427-->
Les noyaux GPU s'exécutent de façon asynchrone tandis que les opérations sur CPU s'exécutent de façon synchrone ; `tf.test.experimental.sync_devices()` attend la fin de toutes les tâches GPU mises en file d'attente.

<!--en:2525d7ad-->
Python termine la mise en file d'attente des 32 multiplications matricielles en une infime fraction du temps de calcul réel. Quand le CPU se bloque-t-il effectivement pour attendre ? Uniquement lorsque Python a besoin qu'une valeur concrète revienne sur l'hôte : afficher un tenseur, convertir un scalaire en flottant Python, convertir vers NumPy ou effectuer un branchement conditionnel `if` sur un tenseur. Chacun de ces *points de synchronisation* fige Python jusqu'à ce que le GPU ait vidé sa file jusqu'à cette valeur, laissant ensuite le GPU inactif le temps que Python reprenne de l'avance (:numref:`fig_bg_async_queue`). Enregistrer la perte sous forme de nombre Python après chaque mini-lot insère une bulle de synchronisation à chaque pas, raison pour laquelle notre `Trainer` conserve les pertes sur le périphérique à l'intérieur d'un `d2l.Averager` et ne les convertit en flottants Python qu'une seule fois par époque (:numref:`sec_oo-design`).

<!--en:87df6748-->
![Python met en file d'attente les opérations op1 à op4 et poursuit son exécution pendant que le GPU les traite dans l'ordre. La lecture de la perte sous forme de nombre Python constitue un point de synchronisation : le CPU se bloque jusqu'à ce que le GPU ait vidé sa file ; Python reprend ensuite, et le GPU reste inactif jusqu'à réception de nouvelles tâches.](../img/bg-async-queue.svg)

<!--en:2dbb6705-->
La distribution asynchrone impose également quatre règles pour obtenir des bancs d'essai GPU fiables : (1) exécuter d'abord des appels d'échauffement afin d'exclure l'allocation initiale, l'initialisation des bibliothèques et la compilation à la volée ; (2) synchroniser le périphérique à la fois juste *avant* de démarrer le chronomètre et juste *avant* de l'arrêter ; (3) calculer la moyenne sur plusieurs répétitions ; et (4) utiliser `time.perf_counter` pour bénéficier d'une résolution inférieure à la milliseconde. (La cellule de démonstration ci-dessus effectuait un échauffement et une synchronisation, mais indiquait le total des 32 produits ; notre utilitaire `Benchmark` ci-dessous automatise ces quatre règles pour ce chapitre et les suivants.)

<!--en:cd2324f3-->
JAX attend des tableaux précis plutôt qu'un périphérique entier ; la fonction chronométrée doit donc renvoyer ce qu'elle calcule, et `Benchmark` attend que la valeur renvoyée par le dernier appel soit prête.

<!--en:0d29e549-->
Nous mettons immédiatement `Benchmark` à l'œuvre sur deux affirmations formulées plus haut : dans quelle mesure un GPU surpasse un CPU sur les grandes multiplications matricielles, et combien coûtent les transferts de l'hôte vers le périphérique par rapport au calcul. Ci-dessous, nous chronométrons un produit $4096 \times 4096$ sur CPU (fp32), sur GPU en tf32 (:numref:`sec_numerics`) et en précision 16 bits, ainsi que la copie d'une seule matrice $4096 \times 4096$ de la RAM du CPU vers le GPU.

<!--en:193954e5-->
MXNet utilise par défaut tf32 pour les produits matriciels en fp32. Son produit matriciel n'accepte pas bf16 ; le produit 16 bits est donc effectué ici en fp16, qui s'exécute sur les mêmes cœurs tensoriels à la même cadence.

<!--en:c1a51f33-->
TensorFlow utilise par défaut tf32 pour les produits matriciels en fp32.

<!--en:3e6cfe6c-->
La précision par défaut des produits matriciels de JAX sélectionne tf32 sur ce GPU.

<!--en:ef8714f0-->
Sur un GPU moderne, le produit $4096 \times 4096$ s'achève en moins de 2 ms, alors que le CPU exige environ 100 ms à 2 s (soit une accélération d'un facteur $100\times$ à $1000\times$ environ selon le nombre de cœurs du CPU). Le passage en précision 16 bits réduit encore de moitié environ le temps GPU, offrant l'accélération des cœurs tensoriels annoncée à la :numref:`sec_numerics`.

<!--en:0155e3f0-->
Portez une attention particulière à la dernière ligne : le simple fait de *copier* la matrice de la mémoire CPU vers le GPU prend trois à six fois *plus de temps* que de la multiplier une fois arrivée sur place, alors même que la multiplication exécute 4096 multiplications-accumulations par élément copié. Les copies standard depuis l'hôte font d'abord transiter les données par une mémoire hôte *verrouillée* (pinned memory, non paginable) afin que le moteur DMA du GPU puisse les extraire directement ; pré-verrouiller les lots élimine cette copie intermédiaire et permet de superposer les transferts au calcul (:numref:`sec_hardware`).

<!--en:4a829697-->
## Mémoire du GPU

<!--en:d885ec77-->
### Trois vues de la mémoire

<!--en:dcae694e-->
Si vous demandez quelle quantité de mémoire GPU consomme un script d'entraînement, vous pouvez obtenir trois nombres différents selon la couche de la pile logicielle que vous interrogez. Demander de la mémoire directement au pilote CUDA est lent ; c'est pourquoi les frameworks font tourner en interne un *allocateur à cache* (caching allocator) qui réserve de grands blocs auprès du pilote et les sous-alloue aux tenseurs, en conservant les blocs libérés dans sa réserve pour les réutiliser au lieu de les rendre immédiatement. Il en résulte trois vues imbriquées de la mémoire (:numref:`fig_bg_allocator`) : les octets actuellement occupés par les tenseurs actifs, la réserve plus vaste détenue par l'allocateur du framework, et la mémoire totale attribuée au processus par le pilote CUDA (le chiffre affiché par `nvidia-smi`).

<!--en:4a027632-->
![Les trois vues de la mémoire s'imbriquent : l'allocation du pilote au processus, affichée par nvidia-smi, englobe les blocs réservés par l'allocateur, lesquels contiennent les tableaux actifs.](../img/bg-allocator.svg)

<!--en:440bcbe9-->
`npx.gpu_memory_info(0)` interroge les octets libres et totaux à l'échelle du périphérique auprès du pilote CUDA après `gpu().empty_cache()`.

<!--en:bf510a4a-->
`torch.cuda.memory_allocated()` indique les octets occupés par les tenseurs actifs, tandis que `torch.cuda.memory_reserved()` indique la réserve de l'allocateur à cache.

<!--en:57f94f2d-->
`tf.config.experimental.get_memory_info('GPU:0')` renvoie les octets actifs courants (`'current'`) et de crête (`'peak'`) au sein de l'allocateur GPU de TensorFlow.

<!--en:ae4b5222-->
`gpu().memory_stats()` renvoie `'bytes_in_use'` et `'peak_bytes_in_use'` au sein de la réserve GPU préallouée par JAX.

<!--en:4f2a0a91-->
Nous allouons un tenseur float32 de 1 GiB et le supprimons aussitôt pour observer la réaction de ces compteurs :

<!--en:27321a35-->
MXNet ne renseigne que l'utilisation au niveau du pilote, qui ne redescend qu'une fois que `empty_cache()` a restitué le bloc.

<!--en:de4e0091-->
La suppression de `big` libère 1 GiB de tenseurs actifs, mais l'allocateur à cache du framework conserve le bloc libéré de 1 GiB dans sa réserve, de sorte que `nvidia-smi` ne bouge pas. (Ne forcez jamais la restitution des blocs au pilote CUDA à l'intérieur d'une boucle d'entraînement, car cela réintroduit de lentes allocations pilote à chaque pas.) La vue externe du pilote fixe le plafond strict de saturation mémoire, puisque le pilote ne peut pas distribuer plus de RAM que la carte n'en possède physiquement. Pour diagnostiquer *où* va la mémoire dans notre code, nous inspectons les compteurs d'octets actifs, en particulier la mémoire de *crête* atteinte lors d'un appel, qui détermine si un pas aboutit ou échoue par saturation mémoire (out-of-memory, OOM).

<!--en:08924997-->
`torch.cuda.reset_peak_memory_stats()` et `torch.cuda.max_memory_allocated()` mesurent la variation exacte de mémoire active de crête lors de n'importe quel appel :

<!--en:a0ad8633-->
Comme XLA planifie statiquement la mémoire des fonctions compilées, `compiled.memory_analysis().temp_size_in_bytes` indique le nombre d'octets d'espace de travail temporaire et d'activations requis au-delà des entrées et des sorties :

<!--en:d52c9932-->
L'allocateur à cache C++ de MXNet n'expose pas à Python les compteurs de tenseurs actifs ni de crête d'octets ; utilisez `nvidia-smi` ou les profileurs du framework pour inspecter la mémoire du périphérique.

<!--en:beaeb034-->
### Mémoire pendant l'entraînement

<!--en:a31fdc85-->
Dans la :numref:`sec_parameters`, nous avons établi le plancher de mémoire statique pour un entraînement avec Adam en fp32 : $16N$ octets pour $N$ paramètres ($4N$ pour les poids, $4N$ pour les gradients et $8N$ pour les moments d'Adam). Lors d'un pas d'entraînement réel, un quatrième terme s'y ajoute : les *activations*. La rétropropagation doit conserver les sorties intermédiaires de la passe avant jusqu'à ce que la passe arrière les consomme, et contrairement aux $16N$ statiques, la mémoire des activations croît linéairement avec la taille du mini-lot et la largeur des couches. Nous pouvons la calculer avant même de la mesurer : considérons un MLP à trois couches cachées de largeur 4096 recevant des entrées de dimension 1024 ($N \approx 3.8 \times 10^7$ paramètres, soit $4N \approx 144$ MiB) pour un mini-lot de taille 4096. Les sorties des trois couches cachées sont chacune des tenseurs fp32 de taille $4096 \times 4096$ occupant 64 MiB (192 MiB au total), soit déjà un tiers de plus que les poids eux-mêmes.

<!--en:95436ba6-->
Comme MXNet n'expose pas en Python de compteur d'octets actifs par pas au sein de son allocateur, cette sous-section ne comporte pas de code MXNet ; le budget analytique $16N$ augmenté des activations ci-dessous s'applique à l'identique.

<!--en:6a1af672-->
Les relevés retracent exactement le cycle de vie d'un pas d'entraînement : les poids ($4N$ octets) et les entrées occupent d'abord la mémoire ; la passe avant y ajoute les activations stockées (environ 192 MiB, dépassant les poids) ; la passe arrière consomme et libère ces activations tout en matérialisant les gradients ($4N$) ; enfin, le premier pas de l'optimiseur alloue les deux moments d'Adam ($8N$). La :numref:`fig_bg_step-memory` représente ces quatre étapes sans compter le lot d'entrée de 16 MiB. À partir du deuxième pas, la mémoire monte et redescend au cours de chaque pas : la passe avant stocke les activations par-dessus les poids et les moments d'Adam, puis la passe arrière les remplace par les gradients. La crête vaut au plus les $16N$ statiques augmentés des activations. Elle est inférieure, d'au plus $4N$, lorsque la boucle libère les anciens gradients avant la passe avant suivante.
Réduire la taille du mini-lot constitue le levier le plus immédiat lorsque les activations font déborder la mémoire, car cela réduit l'empreinte des activations sans modifier l'architecture. En revanche, si la mémoire augmente régulièrement *d'un pas à l'autre*, cherchez une fuite qui maintient en vie d'anciens graphes de calcul, le coupable classique consistant à ajouter des tenseurs de perte bruts à une liste Python sans les détacher au préalable.

<!--en:0e0babbf-->
`optimizer.zero_grad()` libère les gradients par défaut (`set_to_none=True`), de sorte qu'une boucle qui l'appelle avant la passe avant détient $12N$ octets, et non $16N$, pendant que les activations sont stockées.

<!--en:f6f79d8d-->
![Mémoire utilisée après chaque étape du premier pas d'entraînement, pour le perceptron multicouche de largeur 4096 pour un mini-lot de taille 4096. Le lot d'entrée n'est pas comptabilisé. La passe avant ajoute les trois activations stockées aux poids ($4N$). La passe arrière libère les activations et laisse les gradients ($4N$). Le pas de l'optimiseur ajoute les deux moments d'Adam ($8N$).](../img/bg-step-memory.svg)

<!--en:d3e5e3e9-->
### Sauvegarde sélective des activations

<!--en:7e8d23b1-->
Il existe un second levier, architectural cette fois, pour maîtriser la mémoire des activations. La rétropropagation standard stocke la sortie intermédiaire de chaque couche uniquement pour la relire une seule fois lors du balayage arrière. La *sauvegarde sélective des activations* (également appelée *rematérialisation* ou gradient checkpointing, :cite:`Chen.Xu.Zhang.ea.2016`) écarte la plupart des activations intermédiaires lors de la passe avant, ne conservant que les entrées aux frontières de segments choisis, puis recalcule à la volée les activations internes de chaque segment au cours de la passe arrière. (Malgré la proximité du terme anglais, cette technique en mémoire vive n'a aucun rapport avec les points de contrôle sur disque de la :numref:`sec_read_write`.)

<!--en:2a9e7017-->
Découper $K$ couches uniformes en segments de $s$ couches ne stocke que $K/s$ frontières de segments ainsi que $s$ activations actives à l'intérieur du segment en cours de traitement (soit environ $K/s + s$ tenseurs au lieu de $K$). Choisir $s = \sqrt{K}$ ramène la mémoire de crête des activations de $O(K)$ à $O(\sqrt{K})$. La contrepartie est une passe avant supplémentaire par segment lors de la rétropropagation (:numref:`fig_bg_activation_checkpoint`). Comme la passe arrière d'une couche linéaire calcule deux produits matriciels (le gradient par rapport à l'entrée et le gradient par rapport aux poids) tandis que sa passe avant n'en calcule qu'un seul, l'ajout d'une passe avant supplémentaire fait passer le calcul total d'un pas d'environ 3 équivalents de passe avant à 4 : soit un majorant approximatif d'environ 33 %, selon le matériel et la composition des couches.

<!--en:d5da1496-->
![(a) La rétropropagation standard stocke les activations de chaque couche. (b) La sauvegarde sélective ne stocke que les entrées des segments (en plein) et recalcule les activations internes à chaque segment (en creux) lors de la passe arrière. Avec $K$ couches découpées en segments de $\sqrt{K}$ couches, les activations stockées passent de $O(K)$ à $O(\sqrt{K})$ au prix d'une passe avant supplémentaire.](../img/bg-activation-checkpoint.svg)

<!--en:019550d8-->
La sauvegarde sélective des activations excelle sur les empilements profonds de blocs identiques, tels que notre perceptron multicouche résiduel (:numref:`sec_model_construction`) et les transformeurs modernes. Ci-dessous, nous définissons `ResidualBlock` avec des poids tirés selon $\mathcal{N}(0, 0.01^2)$ et des biais nuls, ainsi qu'une fonction utilitaire `run_stack` qui regroupe les blocs en segments avec sauvegarde sélective facultative.

<!--en:b1c9c0f5-->
MXNet ne propose pas d'API Python de sauvegarde sélective par segment (seulement un indicateur global au processus, `MXNET_BACKWARD_DO_MIRROR=1`, pour les graphes hybridés) ; cette sous-section ne comporte donc pas de code MXNet.

<!--en:b4655b18-->
`torch.utils.checkpoint.checkpoint(segment, X, use_reentrant=False)` écarte les activations intermédiaires à l'intérieur de `segment`, sauvegarde et restaure l'état du générateur pseudo-aléatoire (assurant la cohérence du dropout), puis réexécute `segment` lors de `backward()`.

<!--en:6fe66306-->
`tf.recompute_grad(segment)` encapsule `segment` afin que `GradientTape` ne conserve que l'entrée à la frontière du segment et recalcule les activations internes lors de la passe arrière.

<!--en:5130abfd-->
`jax.checkpoint` (ou `jax.remat`) transforme une fonction pure (obtenue via `nnx.split`) de sorte que `jax.grad` ne sauvegarde que les entrées aux frontières des segments et rematérialise les activations internes lors de la rétropropagation.

<!--en:461e5fa6-->
Commençons par une vérification élémentaire : recalculer les activations ne doit jamais modifier le résultat mathématique. Nous vérifions sur un empilement de huit blocs découpé en deux segments avec sauvegarde sélective que tous les gradients coïncident avec ceux de la rétropropagation standard.

<!--en:665d079e-->
Cette vérification d'exactitude s'exécute n'importe où ; pour mesurer le compromis entre mémoire et calcul, nous passons sur un GPU avec un empilement plus profond de 16 blocs (largeur 1024, taille du lot 8192) regroupés en segments de quatre blocs, en relevant à la fois la *mémoire du pas* (mémoire de crête au-delà des paramètres et des entrées) et le temps réel via `Benchmark`.

<!--en:646ba6e9-->
Comme tout le code TensorFlow que nous chronométrons, le pas est compilé avec `tf.function`.

<!--en:71f477ab-->
La mémoire du pas correspond à la mémoire que le pas compilé prévoit d'utiliser au-delà de ses entrées : les tableaux temporaires, principalement des activations, ainsi que sa sortie, à savoir les gradients. `peak_bytes_in_use` ne conviendrait pas ici, car JAX ne permet pas de le remettre à zéro et les cellules précédentes l'ont déjà fait monter.

<!--en:4c312377-->
Sans sauvegarde sélective, la passe arrière conserve simultanément les activations des 16 blocs ; le regroupement en segments de quatre blocs ne garde que quatre frontières de segments et un segment actif, réduisant la mémoire du pas d'environ 1,1 GiB à 0,4–0,5 GiB pour environ un quart de temps de calcul supplémentaire (bien en deçà de notre borne approximative de 33 %). Cet échange avantageux fait de la sauvegarde sélective des activations une pratique courante lors de l'entraînement de grands transformeurs et de modèles de vision profonds.

<!--en:235e276d-->
## Boucle Trainer sensible au périphérique

<!--en:491c6993-->
Nous pouvons désormais intégrer enfin `num_gpus` dans `d2l.Trainer`. Mettre nos règles en pratique ne demande que deux étapes : placer les paramètres du modèle sur le périphérique cible avant le début de l'entraînement, puis déplacer chaque mini-lot vers ce périphérique au début de chaque pas.

<!--en:dd8b2c31-->
L'utilisation de `min(num_gpus, d2l.num_gpus())` traite `num_gpus` comme une borne supérieure plutôt que comme une exigence stricte : sur les machines dépourvues de GPU, `self.gpus` est vide et l'entraînement s'exécute de manière transparente sur le CPU, ce qui constitue exactement le mécanisme de repli derrière chaque appel `Trainer(num_gpus=1)` dans tout le reste de l'ouvrage.

<!--en:d2aef107-->
Dans quelle mesure un GPU accélère-t-il réellement l'entraînement d'un petit modèle ? Si notre produit matriciel $4096 \times 4096$ a gagné un facteur d'environ $100\times$ ou davantage, une boucle d'entraînement de bout en bout comprend le chargement des données, la distribution par Python et des couches plus petites. Ci-dessous, nous évaluons un classifieur Fashion-MNIST composé de deux blocs résiduels de largeur 256 (:numref:`subsec_activation_checkpointing`) avec des poids suivant $\mathcal{N}(0, 0.01^2)$ et des biais nuls.

<!--en:e49206c6-->
Comme MXNet ne dispose pas de code de sauvegarde sélective ci-dessus, la cellule définit la version Gluon du bloc résiduel de la :numref:`sec_model_construction` ; la méthode `initialize` du modèle tire tous ses poids selon $\mathcal{N}(0, 0.01^2)$.

<!--en:f2de6b31-->
Nous comparons une époque après échauffement sur Fashion-MNIST avec `num_gpus=0` et avec `num_gpus=1` :

<!--en:f6b3a4c8-->
L'accélération observée constitue un rappel utile des réalités matérielles : sur ce minuscule réseau Fashion-MNIST, une époque sur GPU s'exécute tout au plus quelques fois plus vite que sur CPU, bien loin du gain de $100\times$ obtenu sur les produits matriciels $4096 \times 4096$. Ici, la plus grande matrice ne mesure que $784 \times 256$, ce qui laisse le GPU largement sous-exploité pendant que le chargement des données et la latence de lancement des noyaux dominent le temps d'exécution. Les GPU portent pleinement leurs fruits dès que de grandes convolutions, des têtes d'attention et de larges couches linéaires dominent la charge de travail, comme ce sera le cas dès le chapitre suivant.

<!--en:8d88d85b-->
Du point de vue de la mémoire, ce petit modèle entraîné par SGD tient aisément avec plusieurs gigaoctets de marge. Revenons toutefois à notre modèle de 8 milliards de paramètres : réduire la taille du lot et activer la sauvegarde sélective des activations maîtrise la mémoire des activations, mais le plancher statique de 128 GB imposé par les poids, les gradients et les moments d'Adam en fp32 demeure intact, et n'oubliez pas que `Trainer` ne peut pas vous avertir à l'avance avant de heurter une erreur OOM. Une estimation rapide du budget mémoire reste indispensable, et dépasser la mémoire d'un seul périphérique nous conduit au parallélisme multi-GPU au :numref:`chap_performance`.

<!--en:30ac03ff-->
## Résumé

<!--en:f3e5932f-->
Chaque tenseur et chaque paramètre d'un modèle réside sur un périphérique déterminé, et toute opération exige que ses opérandes se trouvent sur le même périphérique. Comme les transferts entre l'hôte et le périphérique sont beaucoup plus lents que le calcul sur GPU, placez les modèles une seule fois au départ, transférez les lots aux frontières des pas et maintenez les boucles internes sur le périphérique. Les GPU s'exécutent de manière asynchrone à partir d'une file de commandes, ce qui signifie que Python ne s'arrête qu'aux points de synchronisation (comme la conversion d'un scalaire en flottant Python ou les conversions vers NumPy) et que des bancs d'essai fiables exigent un échauffement, une synchronisation explicite et des essais répétés. La mémoire d'entraînement se compose de l'état statique du modèle et de l'optimiseur ainsi que des activations dépendant du lot ; la sauvegarde sélective des activations ramène la mémoire des activations de $O(K)$ à $O(\sqrt{K})$ au prix d'environ une passe avant supplémentaire. Enfin, notre `Trainer` sensible au périphérique automatise le placement sur un GPU unique tout en se repliant proprement sur le CPU lorsqu'aucun GPU n'est présent.

<!--en:2294243a-->
## Exercices

<!--en:848dadc6-->
1. [code] **Mémoire de crête.** Prenez un perceptron multicouche à quatre couches de largeurs 1024, 4096,
   4096, 4096 et de 10 sorties, entraîné avec Adam, comme
   dans la :numref:`subsec_memory_during_training`. À l'aide du décompte établi dans cette
   sous-section, prédisez la mémoire de crête d'un pas d'entraînement pour une taille du lot égale à
   64, 256 et 1024, en comptant les poids, les gradients, l'état de l'optimiseur et les
   activations conservées par la passe arrière. Mesurez ensuite cette crête sur un GPU.
   Où la prédiction cesse-t-elle d'être exacte, et qu'a-t-elle omis ?

<!--en:517b9ee4-->
2. **Arithmétique de la sauvegarde sélective.** Déroulez sur papier l'ordonnancement de la
   :numref:`fig_bg_activation_checkpoint` pour un empilement de seize
   `ResidualBlock` de largeur 1024 pour une taille du lot de 8192.
    1. Nommez les tableaux internes à un bloc que la passe arrière doit conserver,
       et comptez leurs éléments.
    1. Calculez la mémoire d'activations détenue au pic de la passe arrière
       sans sauvegarde sélective, puis avec des segments de un, deux, quatre et huit
       blocs. Précisez la quantité de calcul de passe avant que chaque ordonnancement répète.
    1. Quelle taille de segment choisiriez-vous ici, et quel est son lien avec
       la règle des segments d'environ $\sqrt{K}$ couches établie dans la
       :numref:`subsec_activation_checkpointing` ?

<!--en:8157a5e5-->
3. [code] **Distribution asynchrone.** ● Appliquez les règles de chronométrage de la
   :numref:`subsec_async_dispatch` aux deux parties.
    1. Pour $n$ allant de 256 à 8192, chronométrez un aller-retour d'une matrice $n \times n$
       du CPU vers le GPU puis de retour vers le CPU, ainsi qu'un produit matriciel $n \times n$
       sur le périphérique. Trouvez la valeur de $n$ pour laquelle les deux durées sont
       égales, en extrapolant à partir de la croissance de chaque durée en fonction de $n$ si les courbes ne se
       croisent pas sur cet intervalle. Prédisez ce point de croisement à partir de la
       bande passante hôte-périphérique et du débit de calcul matriciel annoncés pour votre GPU,
       et expliquez tout écart entre la prédiction et la mesure.
    1. Si vous disposez de deux GPU, chronométrez 1000 produits matriciels de deux
       matrices $4096 \times 4096$ exécutés sur un seul GPU, puis 500 sur chacun des
       deux GPU lancés depuis la même boucle. Mesurez le passage à l'échelle, expliquez comment
       la distribution asynchrone permet à Python d'envoyer du travail aux deux périphériques, et
       identifiez les sources d'écart par rapport à une accélération linéaire. Protégez
       l'expérience par la condition `num_gpus() >= 2`.

<!--en:1fe84b97-->
4. [code] **Points de synchronisation.** ● Considérez l'exécution d'entraînement de
   `ResMLPClassifier` à la :numref:`subsec_device_aware_trainer` sur un GPU.
    1. Dressez la liste de tous les points de synchronisation au cours d'un pas d'entraînement, en lisant
       `Trainer.fit_epoch`, `Trainer.prepare_batch` et `Averager` ainsi
       que le code du modèle. Classez chacun d'eux comme indispensable au bon fonctionnement de la
       boucle ou comme artefact d'instrumentation évitable, et justifiez chaque
       classement.
    1. Supposez que la boucle lise la perte sous forme de flottant Python après chaque
       pas. Prédisez à partir de votre liste dans quelle mesure cette lecture ralentit le modèle
       `ResMLPClassifier` par défaut ainsi que
       `ResMLPClassifier(num_hiddens=2048, num_blocks=8)`. Chronométrez ensuite une
       époque de chaque modèle avec et sans cette lecture, et expliquez les
       quatre durées obtenues.

    *Adapté de la documentation PyTorch
    [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html).*

<!--en:aa598418-->
[Discussions](https://d2l.discourse.group/t/36758)

<!--en:6941aca3-->
GPU, périphériques et budgets mémoire<br>**placement sur périphérique · goulots de copie PCIe · files de commandes asynchrones · 3 vues de la mémoire · sauvegarde sélective des activations en $O(\sqrt{K})$**

<!--en:10b40618-->
::: {.slide title="Pourquoi le placement et les budgets mémoire gouvernent le passage à l'échelle"}

<!--en:c98a85b9-->
[Débit matériel et capacité HBM]{.kicker}

<!--en:b739f97d-->
- **Mémoire embarquée dédiée (HBM) :** un modèle 8B tient sur un GPU de `24 GB` pour l'inférence en `bf16` (`16 GB` de poids), mais l'entraînement avec Adam en `fp32` exige `128 GB` d'état statique avant même de stocker une seule activation.

<!--en:599a3e5f-->
- **Exigence de colocalisation :** les transferts PCIe inter-périphériques sont $3\text{--}6\times$ plus lents qu'une multiplication matricielle ; toutes les entrées, les poids et les tampons doivent résider sur le même périphérique.

<!--en:3251a36f-->
- **Files de commandes asynchrones :** Python met les noyaux GPU en file d'attente et rend la main immédiatement ; la lecture d'un scalaire sur l'hôte à chaque pas bloque le pipeline.

<!--en:dc7f138f-->
::: {.slide title="Interroger les périphériques matériels avec repli propre sur le CPU"}

<!--en:6c00c008-->
[Abstraction des périphériques]{.kicker}

<!--en:f836778e-->
Chaque tenseur réside sur un périphérique précis (`cpu()`, `gpu(i)`). L'utilitaire `try_gpu(i)` sélectionne le GPU `i` lorsqu'il est disponible et se replie proprement sur le CPU afin que les notebooks s'exécutent partout sans modification :

<!--en:5e5af379-->
::: {.slide title="Les opérations rejettent les opérandes sur des périphériques distincts" except="tensorflow"}

<!--en:7586b4ac-->
[Aucune copie inter-périphériques silencieuse]{.kicker}

<!--en:88f388f3-->
- Placer `X` sur le GPU 0 et `Y` sur le GPU 1 (ou sur le CPU) puis évaluer `X + Y` lève immédiatement une erreur à l'exécution afin d'éviter que des copies PCIe implicites ne ralentissent les boucles d'entraînement :

<!--en:6a1d23ef-->
::: {.slide title="Contextes de périphérique et copies implicites dans TensorFlow" only="tensorflow"}

<!--en:b596db73-->
[Politique de périphérique dans TensorFlow]{.kicker}

<!--en:de09343c-->
- L'activation de `set_device_policy('explicit')` rejette les opérandes placés sur des périphériques distincts afin qu'aucun transfert PCIe implicite ne dégrade les boucles internes :

<!--en:f58d36fd-->
::: {.slide title="Transferts explicites : copier une seule fois à la frontière"}

<!--en:5083407f-->
[Déplacer des tenseurs entre périphériques]{.kicker}

<!--en:0744ea13-->
Pour combiner des tenseurs provenant de périphériques différents, copier explicitement `X` sur le périphérique de `Y` :

<!--en:9e91418b-->
- **Discipline de transfert :** déplacer les données une seule fois à la frontière de la boucle et maintenir toutes les opérations de la boucle interne sur un unique périphérique.

<!--en:c54e3b79-->
::: {.slide title="Placer tout un arbre de modèle sur un périphérique cible"}

<!--en:7c3225c8-->
[Colocaliser les paramètres et les entrées]{.kicker}

<!--en:5e36afea-->
- Déplacer ou initialiser le modèle sur son GPU cible **avant** de construire l'optimiseur (afin que les moments d'Adam soient alloués sur le GPU), et allouer les nouveaux tenseurs créés dans `forward` sur `X.device` :

<!--en:91e04f59-->
::: {.slide title="Exécution asynchrone sur GPU : la file de commandes"}

<!--en:56be30d2-->
[Comment Python pilote un GPU]{.kicker}

<!--en:3d59c9af-->
Python n'attend pas la fin de `B = A @ A` : il pousse un lancement de noyau dans la **file d'exécution** du GPU et poursuit immédiatement :

<!--en:8a89ed54-->
- **Mise en file et calcul effectif :** mettre en file d'attente 32 produits de matrices $4096 \times 4096$ prend quelques millisecondes sur le CPU, alors qu'il faut plusieurs dizaines de millisecondes au GPU pour vider la file.

<!--en:9e3dcbdd-->
::: {.slide title="Les points de synchronisation bloquent le pipeline CPU–GPU"}

<!--en:1a664a18-->
[Ne pas rompre le pipeline]{.kicker}

<!--en:adce65fb-->
- **Ce qui provoque un blocage de synchronisation :** appeler `loss.item()`, `float(loss)`, `print(tensor)`, `.numpy()` ou effectuer un branchement sur la valeur d'un tenseur (`if loss < best:`) force le CPU à attendre que le GPU termine tout le travail en file, laissant le GPU inactif le temps que Python reprenne.

<!--en:460adef1-->
- **Bonne pratique système :** accumuler les pertes de chaque pas dans un tenseur résidant sur le périphérique et ne convertir en flottant Python qu'à la fin de l'époque.

<!--en:e577977b-->
::: {.slide title="Quatre règles pour évaluer fidèlement les performances sur GPU"}

<!--en:7ad4674a-->
[Chronométrer des noyaux asynchrones]{.kicker}

<!--en:0036085e-->
- **Échauffement et double synchronisation :** exécuter des itérations d'échauffement, synchroniser avant de lancer `perf_counter()` et synchroniser à nouveau avant d'arrêter le chronomètre.

<!--en:25b23459-->
::: {.slide title="Un utilitaire Benchmark qui respecte ces règles"}

<!--en:7ad4674a-2-->
[Chronométrer des noyaux asynchrones]{.kicker}

<!--en:6d757652-->
::: {.slide title="Produit matriciel 4096×4096 face à la copie PCIe hôte-périphérique"}

<!--en:5dd66761-->
[Débit de calcul et bande passante mémoire]{.kicker}

<!--en:e99b77dd-->
Chronométrer une multiplication matricielle $4096 \times 4096$ sur CPU (`fp32`), sur GPU (`tf32` et 16 bits), ainsi qu'une copie du CPU vers le GPU met en évidence le goulot d'étranglement matériel fondamental de l'apprentissage profond :

<!--en:c2094a41-->
- **Calcul $100\text{--}1000\times$ plus rapide sur GPU :** les cœurs tensoriels exécutent $4096^3 \approx 6.9 \times 10^{10}$ multiplications-accumulations en moins de `2 ms` (et la précision 16 bits divise encore ce temps par deux).

<!--en:ae723c7d-->
- **Les copies PCIe durent $3\text{--}6\times$ plus longtemps que le produit matriciel :** copier $4096^2 \times 4\text{ B} = 64\text{ MiB}$ via PCIe prend plus de temps que d'effectuer $4096$ multiplications-accumulations par élément une fois sur le GPU.

<!--en:d676be16-->
::: {.slide title="Trois vues imbriquées de la mémoire GPU"}

<!--en:f9eac136-->
[Tenseurs actifs, allocateur à cache et pilote CUDA]{.kicker}

<!--en:617eb86b-->
Demander quelle quantité de mémoire GPU un processus utilise produit trois réponses différentes selon la couche de la hiérarchie mémoire interrogée :

<!--en:a1f202d1-->
- **Pourquoi `del big` laisse `nvidia-smi` inchangé :** les frameworks emploient un **allocateur à cache** qui conserve les blocs GPU libérés dans une réserve afin de les réutiliser instantanément sans appels coûteux au pilote CUDA.

<!--en:8c4647a2-->
::: {.slide title="Anatomie de la mémoire sur un pas d'entraînement" except="mxnet"}

<!--en:5dd358e4-->
[Poids + activations + gradients + moments de l'optimiseur]{.kicker}

<!--en:91d9bccb-->
Suivre la mémoire GPU active au fil d'un pas d'entraînement d'un perceptron multicouche à 3 couches cachées ($1024 \to 4096 \to 4096 \to 4096 \to 10$, $4N \approx 144\text{ MiB}$ de poids, taille du lot $B = 4096$) montre comment apparaissent les quatre composantes mémoire :

<!--en:0c208b2e-->
- **Les activations dépassent les poids ($+192\text{ MiB}$) :** les trois sorties cachées $4096 \times 4096$ ($3 \times 64\text{ MiB} = 192\text{ MiB}$) résident en mémoire pendant `forward` et sont libérées pendant `backward` à mesure que se matérialisent les gradients ($+144\text{ MiB}$) et les moments d'Adam ($+288\text{ MiB}$).

<!--en:d4c2a4bf-->
::: {.slide title="Anatomie de la mémoire sur un pas d'entraînement" only="mxnet"}

<!--en:5dd358e4-2-->
[Poids + activations + gradients + moments de l'optimiseur]{.kicker}

<!--en:993006ea-->
- **État statique des paramètres ($16N \approx 576\text{ MiB}$) :** poids ($4N = 144\text{ MiB}$), gradients ($4N = 144\text{ MiB}$) et moments d'Adam ($8N = 288\text{ MiB}$).

<!--en:da7fdbe1-->
- **Activations dynamiques de la passe avant ($\approx 192\text{ MiB}$) :** trois sorties cachées `fp32` de taille $4096 \times 4096$ ($3 \times 64\text{ MiB}$), atteignant leur crête à la transition entre passe avant et passe arrière.

<!--en:e0e66f5a-->
::: {.slide title="Le modèle 8B tiendra-t-il sur un GPU de 24 GB ou 80 GB ?"}

<!--en:9a205237-->
[Budgets mémoire statique et dynamique]{.kicker}

<!--en:ac96ef2b-->
- **Inférence (`16 GB` en `bf16` contre `32 GB` en `fp32`) :** le format `bf16` tient sur un seul GPU de `24 GB` en laissant `8 GB` pour la mémoire cache KV et les activations.

<!--en:12aa9087-->
- **Entraînement (`38.3 GB` tête seule contre `128 GB` Adam complet en `fp32`) :** le réglage fin de la tête seule tient sur un GPU de `80 GB` ; l'entraînement complet avec Adam en `fp32` exige $\ge 2$ GPU.

<!--en:26cf7121-->
- **Saturations dues aux activations ($O(K \cdot B \cdot T \cdot d)$) :** diviser d'abord par deux la taille du micro-lot $B$, puis activer la **sauvegarde sélective des activations**.

<!--en:fa5d83dc-->
::: {.slide title="Sauvegarde sélective des activations : mémoire O(√K) pour 1 passe en plus"}

<!--en:21644f0c-->
[Échanger du calcul contre de la mémoire d'activations]{.kicker}

<!--en:4416c3b2-->
La **sauvegarde sélective des activations** (Chen et al., 2016) ne stocke que les frontières de segments et recalcule le reste pendant `backward` :

<!--en:d3aecc7b-->
- **Activations de crête de $O(K) \to O(\sqrt{K})$ :** découper $K$ couches en segments de taille $s$ conserve $K/s$ tenseurs de frontière et $s$ tenseurs internes actifs ($K/s + s$ au total, minimisé en $s = \sqrt{K}$ avec $2\sqrt{K}$ tenseurs).

<!--en:4d911c2f-->
- **Surcoût de calcul borné :** recalculer chaque segment ajoute une passe avant supplémentaire (environ $20\text{--}30\%$ de temps en plus par pas).

<!--en:c0bc9a8d-->
::: {.slide title="Implémenter la sauvegarde sélective des activations par segment" except="mxnet"}

<!--en:3577dafb-->
[Sauvegarde sélective sur une pile de blocs résiduels]{.kicker}

<!--en:21797b75-->
- Regrouper les modules `ResidualBlock` en segments de `segment_size = 4` et encapsuler chaque segment dans l'outil de sauvegarde sélective du framework produit des gradients exacts en mémoire $O(\sqrt{K})$.

<!--en:ecff7885-->
::: {.slide title="Les gradients avec sauvegarde sélective coïncident avec la rétropropagation" except="mxnet"}

<!--en:3577dafb-2-->
[Sauvegarde sélective sur une pile de blocs résiduels]{.kicker}

<!--en:7b1a1e83-->
- Recalculer les activations ne doit jamais modifier les mathématiques : sur un empilement de huit blocs divisé en deux segments, chaque gradient coïncide avec celui de la rétropropagation standard :

<!--en:04292743-->
::: {.slide title="Mesure : >50 % de mémoire en moins pour ~25 % de temps en plus" except="mxnet"}

<!--en:f5963e5e-->
[16 blocs résiduels sur un GPU]{.kicker}

<!--en:1b677c70-->
Sur un empilement résiduel de 16 blocs ($d = 1024$, taille du lot $B = 8192$, segments de quatre blocs), la sauvegarde sélective des activations réduit la mémoire de crête du pas de $\sim 1.1\text{ GiB}$ à $\sim 0.45\text{--}0.5\text{ GiB}$ :

<!--en:deaf5da7-->
::: {.slide title="Maîtriser la mémoire des activations sans API par segment" only="mxnet"}

<!--en:d9b13bc2-->
[Contrôler l'empreinte des activations]{.kicker}

<!--en:74dac4f5-->
- **Échelle linéaire avec la taille du lot (accumulation de gradients) :** réduire de moitié la taille physique $B$ du mini-lot divise par deux la mémoire des activations, tandis que l'accumulation sur 2 demi-lots préserve le pas effectif.

<!--en:65be1c3b-->
- **Règle analytique en $\sqrt{K}$ :** découper $K = 16$ blocs en segments de $s = \sqrt{16} = 4$ blocs ramène les activations stockées de $16$ à $16/4 + 4 = 8$ tenseurs.

<!--en:3638837e-->
::: {.slide title="Intégrer le placement automatique sur périphérique dans d2l.Trainer"}

<!--en:935f0267-->
[Le Trainer sensible au périphérique]{.kicker}

<!--en:f90988b2-->
- `d2l.Trainer` déplace le modèle vers `self.gpus[0]` dans `prepare_model` et chaque mini-lot dans `prepare_batch`, avec repli sur le CPU en l'absence de GPU.

<!--en:ba315cbc-->
::: {.slide title="Chronométrer le Trainer sensible au périphérique sur CPU et GPU"}

<!--en:935f0267-2-->
[Le Trainer sensible au périphérique]{.kicker}

<!--en:6f6eea49-->
- **Pourquoi les petits modèles bénéficient d'accélérations GPU modestes :** sur un perceptron multicouche Fashion-MNIST de largeur 256, les matrices mesurent au plus $784 \times 256$, si bien que le chargement des données et la latence Python de lancement des noyaux dominent ; les GPU offrent des gains de $100\times$ dès que les couches larges, les convolutions et l'attention dominent le calcul.

<!--en:9e5865e3-->
::: {.slide title="Vérification des acquis : files asynchrones et mémoire d'activations"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:7185e946-->
Tester l'intuition système sur ces trois scénarios :

<!--en:4e5555d5-->
1. Une boucle d'entraînement exécute `if loss < best_loss: best_loss = loss` à chaque pas de mini-lot sur un GPU. Pourquoi cette unique instruction `if` nuit-elle à l'utilisation du GPU, et comment la réécrire ?

<!--en:2588e01e-->
2. Un transformeur profond empile $K = 36$ blocs identiques. Combien de tenseurs d'activations d'entrée de bloc sont conservés au pic de la passe arrière sans sauvegarde sélective ($s = 36$), avec sauvegarde à chaque bloc ($s = 1$) et avec la taille de segment optimale $s = \sqrt{36} = 6$ ?

<!--en:4a47e46c-->
3. Lors de la suppression d'un tenseur GPU de `2 GiB`, le compteur de mémoire allouée du framework baisse de `2 GiB`, mais `nvidia-smi` n'indique aucun changement. Pourquoi ?

<!--en:557b98b6-->
**Réponses :**

<!--en:b707bb8d-->
1. **L'évaluation d'un `bool` Python (`loss < best_loss`) force une synchronisation CPU–GPU à chaque pas**, ce qui vide la file de commandes. Solution : mettre à jour `best_loss = minimum(best_loss, loss)` sur le périphérique et ne relire la valeur qu'une seule fois par époque.

<!--en:98883d91-->
2. **Pic d'activations de blocs stockées ($K/s + s$) :** sans sauvegarde, $36$ tenseurs ; pour $s = 1$, $36/1 + 1 = 37$ ; pour la valeur optimale $s = 6$, seulement $36/6 + 6 = 12$ (réduction d'un facteur $3\times$).

<!--en:cb00f757-->
3. **L'allocateur à cache conserve les blocs libérés dans sa réserve** pour de futurs tenseurs sans les restituer au pilote CUDA (`nvidia-smi`).

<!--en:1cd6e238-->
::: {.slide title="Résumé : GPU, périphériques et budgets mémoire"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:67063ea2-->
- **Colocalisation et files asynchrones :** déplacer le modèle sur le GPU avant de construire l'optimiseur, transférer chaque lot une seule fois à la frontière et éviter les blocages de synchronisation sur l'hôte à chaque pas.

<!--en:2f51346d-->
- **Bancs d'essai et vues mémoire :** toujours chauffer et synchroniser autour des chronomètres GPU ; distinguer les octets actifs alloués, la réserve de l'allocateur à cache et `nvidia-smi`.

<!--en:99902994-->
- **Sauvegarde sélective des activations :** découper $K$ couches en segments de $s = \sqrt{K}$ réduit la mémoire des activations de $O(K)$ à $O(\sqrt{K})$ pour $\sim 25\text{--}33\%$ de calcul supplémentaire.
