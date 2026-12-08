<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:cfd5025b-->
Les sections de ce chapitre présentent chacune un représentant de chaque idée : un modèle roofline assorti d'une seule bande passante mémoire, un GPU et ses liaisons, un compilateur par framework, 3 moyens d'économiser la mémoire sur une carte, un algorithme collectif, une façon de répartir l'état d'un modèle entre plusieurs GPU et un transformeur accéléré sur une seule machine. Deux ouvrages en libre accès accompagnent naturellement l'ensemble du chapitre : [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) (Austin et al., 2025) détaille les courbes roofline, la notation de *partitionnement* (sharding) et les coûts des opérations collectives pour les TPU et les GPU, tandis que [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Hugging Face, 2025) passe en revue les budgets mémoire, le parallélisme de données, ZeRO et le parallélisme multi-nœuds à l'appui de mesures empiriques. Pour une introduction rapide aux 3 régimes de la :numref:`sec_perf_model`, on consultera l'essai de Horace He :cite:`He.2022`.

<!--en:300df661-->
## Mesure et modélisation

<!--en:f256a612-->
### Modèles de performance plus fins

<!--en:896b73c9-->
Le modèle roofline de la :numref:`sec_perf_model` :cite:`Williams.Waterman.Patterson.2009` pèche dans les deux sens. Certains noyaux dépassent son plafond de bande passante parce que les tenseurs qui tiennent dans les 72 Mo de mémoire cache L2 ou en mémoire partagée arrivent plus vite que $\beta$. Le modèle roofline sensible au cache :cite:`Ilic.Pratas.Sousa.2014` trace un plafond de bande passante par niveau de la hiérarchie mémoire, et :citet:`Yang.Wang.Farrell.ea.2020` lisent ces volumes d'octets par niveau directement dans les compteurs matériels pour les noyaux d'apprentissage profond. À l'inverse, d'autres noyaux demeurent sous le plafond parce qu'ils maintiennent trop peu d'octets en transit (loi de Little, :numref:`subsec_hw-gpu`). :citet:`Volkov.2016` montre que des instructions indépendantes au sein d'un même fil d'exécution peuvent suppléer des *warps* supplémentaires et que les modèles de performance GPU antérieurs se trompent jusqu'à un facteur 1,7 sur le débit en appliquant mal la loi de Little.

<!--en:12f50225-->
### Chronomètres matériels et profileurs système

<!--en:977e410a-->
`d2l.Benchmark` (:numref:`sec_perf_model`) vide la file d'attente avant de lire l'horloge, ce qui ralentirait une boucle d'entraînement en production. Les événements CUDA (`torch.cuda.Event`) relèvent des horodatages directement sur le flux du GPU sans le vider, bien que leur intervalle inclue les éventuels creux durant lesquels le GPU a attendu l'hôte. Le profileur de la :numref:`subsec_perf-profiler` distingue temps actif et temps d'inactivité pour un processus donné et exporte des traces lisibles dans Perfetto. Nsight Systems de NVIDIA replace sur une même frise chronologique les fils du système d'exploitation, les copies mémoire et les appels NCCL de tous les processus, tandis que Nsight Compute évalue un noyau individuel par rapport aux deux plafonds.

<!--en:e288fbfc-->
### Le pipeline d'entrée

<!--en:e06cf234-->
Les lecteurs qui entraînent des modèles sur des images ou de l'audio se heurtent souvent à un chargeur de données affamé avant même de rencontrer le surcoût de Python : le GPU attend pendant que le CPU décode et augmente le mini-lot suivant. Lorsque l'hôte dispose de moins de cœurs libres que le GPU n'en exige (:numref:`subsec_hw-cpu`), le décodage peut être déporté sur le GPU (par exemple via NVIDIA DALI). :citet:`Mohan.Phanishayee.Raniwala.ea.2021` analysent les blocages liés aux données à travers divers travaux d'entraînement et en éliminent une grande partie grâce à une mémoire cache adaptée à l'entraînement et au partage du prétraitement lors des balayages d'hyperparamètres.

<!--en:62ae0657-->
### Taux d'utilisation et temps jusqu'à une perte cible

<!--en:f311bb68-->
La décomposition par noyaux qui clôt l'étude de cas (:numref:`subsec_ft-account`) a été menée pour BERT par :citet:`Ivanov.Dryden.Ben-Nun.ea.2021`, qui ont fusionné les noyaux limités par la bande passante mémoire situés entre les produits matriciels afin d'accélérer une couche d'encodeur d'un facteur $1.3\times$. La colonne `MFU` de l'étude de cas correspond à la métrique standard publiée pour les grands entraînements :cite:`chowdhery2022palm`. Le *taux d'utilisation des FLOP matériels* (hardware FLOPs utilization, HFU) comptabilise en outre les FLOP recalculés, de sorte qu'en présence de sauvegarde sélective des activations il dépasse le MFU :cite:`Korthikanti.Casper.Lym.ea.2022` ; seul le MFU permet de comparer équitablement deux systèmes, car il ne crédite que le travail intrinsèquement requis par le modèle.

<!--en:7ebe969a-->
Le débit en jetons par seconde récompense toute modification qui raccourcit un pas, y compris celles qui exigent davantage de pas pour converger. Le concours de vitesse modded-nanoGPT :cite:`Jordan.2024` classe par conséquent les modifications selon le temps réel nécessaire pour entraîner un GPT jusqu'à une perte de validation fixée sur 8 GPU, en associant noyaux compilés et formats à faible précision à l'optimiseur Muon (:numref:`sec_muon`).

<!--en:a2dc8fea-->
## Matériel et formats numériques

<!--en:a8b82c6f-->
### Autres accélérateurs

<!--en:7cc73e82-->
L'analyse roofline s'applique sans changement aux accélérateurs au-delà du :numref:`tab_gpu_specs`. L'Instinct MI355X d'AMD, le TPU7x de Google, le Gaudi 3 d'Intel et le Trainium2 d'AWS associent tous de la mémoire HBM empilée à des unités matricielles. Leurs points de crête en bf16 s'échelonnent d'environ 230 FLOP/octet (Trainium2) à plus de 450 (Gaudi 3), soit $1.4\times$ à $3\times$ les 164 FLOP/octet de notre RTX 4090, ce qui rend la fusion de noyaux et les formats numériques étroits plus décisifs encore.

<!--en:11d5e0c1-->
### Mémoire unifiée

<!--en:261372a5-->
Le décodage d'un flux unique ne peut aller plus vite que la bande passante mémoire divisée par le volume d'octets des poids (:numref:`subsec_hw-two-workloads`), à condition que ces poids tiennent en mémoire. La puce M3 Ultra d'Apple partage jusqu'à 512 Go de mémoire entre le CPU et le GPU à 819 Go/s. Un modèle de 70 milliards de paramètres en 8 bits (environ 70 Go) ne tient pas sur une carte de 24 Go, alors que sur le M3 Ultra la borne de bande passante autorise environ une douzaine de jetons par seconde. De telles machines à mémoire unifiée échangent un plafond de calcul plus bas contre une vaste capacité, ce qui convient à l'inférence mono-flux plutôt qu'à l'entraînement.

<!--en:12a312f2-->
### Formats à mise à l'échelle par bloc en détail

<!--en:9ca89418-->
Les facteurs d'échelle par bloc de la :numref:`subsec_hw-gpu` ajoutent un léger surcoût en bits. Dans les formats à micro-échelle OCP :cite:`Rouhani.Zhao.More.ea.2023`, un facteur d'échelle en puissance de deux codé sur 8 bits et partagé par 32 valeurs ajoute 0,25 bit par valeur. Le format NVFP4 de NVIDIA partage un facteur d'échelle fp8 entre 16 valeurs (0,5 bit par valeur) complété par un facteur d'échelle fp32 par tenseur, permettant à la plus grande valeur de chaque bloc d'être projetée près de 6 (le sommet de la plage fp4) plutôt qu'à un facteur deux près seulement. Dans les deux cas, un poids ou une activation sur 4 bits coûte au plus 4,5 bits.

<!--en:4234eebd-->
## Compilateurs et noyaux

<!--en:4246a638-->
### Écriture de noyaux fusionnés

<!--en:342bd9f6-->
Les compilateurs de la :numref:`sec_compilation` fusionnent les chaînes d'opérations élément par élément et les réductions (:cite:`Ansel.Yang.He.ea.2024` pour PyTorch 2), mais ils ne découvrent pas d'eux-mêmes des réécritures algorithmiques par tuiles telles que FlashAttention. Triton :cite:`Tillet.Kung.Cox.2019` (ainsi que Pallas en JAX) fait de la tuile tensorielle l'unité de programmation : l'auteur spécifie le découpage en tuiles et la mise en tampon sur puce, tandis que le compilateur gère les fils d'exécution, les instructions sur vecteurs et la mémoire partagée. FlashAttention-2 :cite:`Dao.2024` parallélise le calcul sur les tuiles de requêtes, et FlashAttention-3 :cite:`Shah.Bikshandi.Zhang.ea.2024` recouvre les transferts de données avec les produits sur cœurs tensoriels et les exponentielles sur les GPU Hopper tout en ajoutant la prise en charge de fp8.

<!--en:090623ed-->
### Temps de compilation à grande échelle

<!--en:d17843bc-->
Compiler un petit pas (:numref:`subsec_comp-wholestep`) ne prend que quelques secondes, tandis que compiler un grand modèle peut exiger plusieurs minutes par processus et par forme de tenseur. La compilation régionale compile une seule fois un bloc répété (tel qu'une couche de transformeur) pour l'ensemble de ses copies (`torch.compiler.nested_compile_region`), et les caches persistants partagent les artefacts compilés entre processus (`torch.compiler.save_cache_artifacts`, `jax_compilation_cache_dir`). Le réglage automatique (`mode='max-autotune'` dans PyTorch ; intégré à XLA) met en concurrence plusieurs découpages en tuiles des produits matriciels lors de la compilation, échangeant une compilation initiale plus longue contre des pas plus rapides (:numref:`subsec_comp-wholestep`).

<!--en:6f6ab4d5-->
### Rejeu de noyaux à l'entraînement

<!--en:578fa2da-->
Un graphe CUDA enregistré fige les formes et les adresses mémoire (:numref:`subsec_comp-overhead`). Les arbres de graphes CUDA sous-jacents à `mode='reduce-overhead'` enregistrent la passe avant et la passe arrière une fois par forme au sein d'une réserve mémoire partagée. Les tenseurs conservés d'un pas au suivant (comme une perte journalisée) sont écrasés lors du rejeu suivant à moins d'être clonés, et lorsque l'environnement d'exécution ne parvient pas à détecter automatiquement la frontière d'un pas, `torch.compiler.cudagraph_mark_step_begin` la marque explicitement.

<!--en:f418163a-->
### Exportation et conceptions antérieures à base de graphes

<!--en:5ae5488c-->
Un graphe capturé peut également s'exécuter en dehors de Python : `torch.export` capture un graphe complet sans aucune rupture de graphe, et une fonction JAX compilée par JIT s'abaisse vers StableHLO en vue d'un déploiement sur mobile, sur le Web ou sur des moteurs de service. Les frameworks plus anciens tels que Theano :cite:`Bergstra.Breuleux.Bastien.ea.2010` et TensorFlow 1 :cite:`Abadi.Barham.Chen.ea.2016` imposaient aux utilisateurs de construire explicitement des graphes symboliques statiques ; les compilateurs par traçage reconstruisent ce même graphe de programme complet à partir de code impératif ordinaire :cite:`Frostig.Johnson.Leary.2018`.

<!--en:243c0297-->
## Mémoire

<!--en:ea815006-->
### Réduction de l'état de l'optimiseur

<!--en:5899876d-->
Les deux estimations de moments d'Adam occupent 8 des 16 octets par paramètre décomptés à la :numref:`subsec_mp-anatomy`. Plutôt que de les partitionner entre plusieurs GPU (:numref:`sec_sharding`), Adam 8 bits :cite:`Dettmers.Lewis.Shleifer.ea.2022` quantifie les deux moments bloc par bloc à 2 octets par paramètre sans perte d'exactitude, tandis qu'Adafactor :cite:`Shazeer.Stern.2018` omet le premier moment et factorise le second en sommes par ligne et par colonne.

<!--en:ed1ab25e-->
### Déchargement vers la mémoire hôte et le disque

<!--en:11df9f73-->
La DRAM de l'hôte est d'un ordre de grandeur plus vaste et moins coûteuse que la mémoire d'un GPU. ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` conserve les poids maîtres fp32 et les moments d'Adam en mémoire hôte et exécute la mise à jour de l'optimiseur sur le CPU, ne laissant sur le GPU que les poids et gradients en 16 bits ; ZeRO-Infinity :cite:`Rajbhandari.Ruwase.Rasley.ea.2021` étend ce déchargement jusqu'aux disques NVMe.

<!--en:f5658cf5-->
### Choisir que recalculer

<!--en:33201ec9-->
Ne stocker que les entrées des blocs (:numref:`subsec_mp-checkpointing`, :cite:`Chen.Xu.Zhang.ea.2016`) ne représente qu'un point particulier sur une courbe de compromis. La sauvegarde binomiale :cite:`Griewank.Walther.2008` minimise le recalcul pour un nombre fixé d'états stockés le long d'une chaîne, et Checkmate :cite:`Jain.Jain.Nrusimha.ea.2020` résout le cas des graphes de calcul généraux par programmation linéaire en nombres entiers. Les compilateurs modernes appliquent également un recalcul sélectif de façon automatique (le partitionneur par coupe minimale d'AOTAutograd dans PyTorch) ou selon des politiques explicites (`jax.checkpoint_policies` dans JAX).

<!--en:3062a30b-->
### Fragmentation et préallocation

<!--en:ef607908-->
Lorsque les formes des tenseurs varient d'un pas à l'autre, l'allocateur à cache de PyTorch peut morceler la mémoire libre en fragments non contigus (« réservés mais non alloués ») ; définir `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` autorise les segments à croître sur place. En JAX, l'allocateur par défaut préalloue 75 % de la mémoire du GPU au démarrage (`XLA_PYTHON_CLIENT_PREALLOCATE=false` désactive cette préallocation, et `XLA_PYTHON_CLIENT_ALLOCATOR=vmm` recourt à la gestion de mémoire virtuelle de CUDA).

<!--en:afbbe1cd-->
## Communications et passage à l'échelle

<!--en:850e4cd9-->
### Algorithmes collectifs au-delà de l'anneau

<!--en:7e0cc107-->
Le all-reduce en anneau (:numref:`subsec_mg-ring`) minimise le volume total d'octets déplacés mais requiert $2(k-1)$ sauts séquentiels. Les algorithmes en arbre font croître le nombre de sauts en $\log_2 k$, et NCCL associe deux arbres binaires complémentaires afin que chaque périphérique soit une feuille dans l'un et un nœud interne dans l'autre. Lorsque $k$ est une puissance de deux, l'algorithme de division et doublement récursifs (recursive halving and doubling) atteint le volume d'octets optimal de l'anneau en $2\log_2 k$ étapes :cite:`Thakur.Rabenseifner.Gropp.2005`.

<!--en:5f7128b4-->
### Serveurs de paramètres et mises à jour asynchrones

<!--en:20c318c1-->
Avant que les bibliothèques de communications collectives ne s'imposent, l'entraînement distribué agrégeait les gradients sur des serveurs de paramètres :cite:`Dean.Corrado.Monga.ea.2012,Li.Andersen.Park.ea.2014`, prenant en charge les mises à jour asynchrones et la SGD locale :cite:`Stich.2019`. Comme des gradients périmés altèrent la dynamique d'optimisation, les approches synchrones par all-reduce ou ZeRO (:cite:`Li.Zhao.Varma.ea.2020,Rajbhandari.Rasley.Ruwase.ea.2020`) constituent désormais la norme pour les modèles denses, tandis que les serveurs de paramètres restent courants pour les gigantesques tables creuses des systèmes de recommandation (:numref:`chap_recsys`).

<!--en:8defd137-->
### Interfaces de parallélisme et au-delà d'une seule machine

<!--en:186506b2-->
PyTorch expose chaque stratégie de parallélisme au travers d'une API composable (`DistributedDataParallel`, `fully_shard`, `torch.distributed.tensor.parallel`, `torch.distributed.pipelining`) définie sur un maillage de périphériques, tandis que JAX les exprime toutes de manière déclarative via le placement des tableaux sur un maillage nommé compilé avec GSPMD / Shardy :cite:`Xu.Lee.Chen.ea.2021`. Les parallélismes multi-nœuds de tenseurs, de pipeline et des experts [(:numref:`chap_lm_parallelism`)]{.content-visible when-profile="staging"} :cite:`shoeybi2019megatron,Narayanan.Shoeybi.Casper.ea.2021,Lepikhin.Lee.Xu.ea.2021`, l'entraînement en fp8 [(:numref:`sec_lm_low_precision`)]{.content-visible when-profile="staging"} :cite:`Micikevicius.Stosic.Burgess.ea.2022,Liu.Feng.Xue.ea.2024`, le traitement par lots continu et PagedAttention [(:numref:`chap_lm_serving`)]{.content-visible when-profile="staging"} :cite:`Yu.Jeong.Kim.ea.2022,Kwon.Li.Zhuang.ea.2023`, ainsi que la quantification des poids [(:numref:`chap_lm_compression`)]{.content-visible when-profile="staging"} sont [l'objet de la partie Modèles de langage, actuellement en préparation]{.content-hidden when-profile="staging"}[développés dans la partie Modèles de langage]{.content-visible when-profile="staging"}.

<!--en:191246a0-->
[Discussions](https://d2l.discourse.group/t/36854)
