<!--en:b8374a83-->
# Matériel

<!--en:6865db47-->
La plupart des lecteurs exécutent les notebooks de ce livre sur le GPU qu'ils ont sous la main : un ordinateur portable, un notebook hébergé ou une carte louée. Tôt ou tard, ils se demandent s'il faut acheter une machine, et laquelle. Supposons que vous souhaitiez procéder au *réglage fin* (fine-tuning) d'un modèle de langage de 8 milliards de paramètres sur vos propres documents. Une fiche technique aligne des dizaines de chiffres, et la carte qui paraît la plus rapide n'est pas toujours capable de faire tourner votre modèle.

<!--en:0521de38-->
Trois grandeurs gouvernent presque tous ces choix : la capacité mémoire, la bande passante mémoire et le débit de calcul. La :numref:`sec_hardware` a expliqué comment elles façonnent le comportement d'une machine ; cette section demande quoi acheter. La méthode consiste à identifier la grandeur qui bride votre charge de travail et à en acquérir davantage. Les machines et les prix ci-dessous constituent un instantané daté de novembre 2026 et évolueront ; la méthode, elle, restera valable.

<!--en:a13c92f0-->
**La capacité détermine ce qui peut tout simplement tourner.** L'entraînement maintient en mémoire les poids, leurs gradients et l'état de l'optimiseur, soit plusieurs fois la taille du modèle : soit répliqués sur chaque GPU en parallélisme de données distribué (Distributed Data Parallel, DDP), soit partitionnés entre les GPU avec Fully Sharded Data Parallel (FSDP) et Zero Redundancy Optimizer (ZeRO), comme nous le verrons à la :numref:`sec_training_systems`. Un modèle qui ne tient pas en mémoire ne peut pas s'exécuter, quelle que soit la vitesse de la carte. **La bande passante détermine la vitesse à laquelle un modèle génère du texte.** Chaque nouveau *jeton* (token) impose de relire chaque poids utilisé par ce jeton, ainsi que la mémoire cache clé-valeur (KV), c'est-à-dire les clés et valeurs que l'attention conserve pour tous les jetons précédents (:numref:`sec_kv-cache`, et à l'échelle du service en production à la :numref:`sec_model_serving`). Ainsi :

<!--en:c85d2288-->
Une fois le modèle 8B affiné et ses poids quantifiés sur 4 bits, il lit environ 4,5 GB par jeton à contexte court, de sorte qu'une carte débitant 900 GB/s génère au plus environ 200 jetons par seconde. Le traitement de l'*instruction générative* (prompt), appelé *pré-remplissage* (prefill), ainsi que l'entraînement opèrent simultanément sur de nombreux jetons et réutilisent chaque poids lu : c'est donc le calcul qui les limite. Les machines diffèrent d'un ordre de grandeur sur chacun de ces axes, souvent en sens opposés, si bien que la meilleure machine dépend de la charge visée.

<!--en:561b64dc-->
## Exigences de la charge de travail

<!--en:74734a5c-->
Un achat part de la charge de travail plutôt que de la carte. Pour l'entraînement, la question est de savoir si le pic mémoire (:numref:`fig_tools_memory_fit`) tient sur l'accélérateur :

<!--en:d4d68ab5-->
![Pic mémoire d'entraînement, représenté approximativement à l'échelle pour un modèle 7B entraîné en BF16 avec Adam : les gradients, l'état de l'optimiseur et les activations s'ajoutent aux paramètres, et le total doit tenir dans la mémoire de l'accélérateur avec une marge de sécurité.](../img/tools-memory-fit.svg)

<!--en:efd6cea3-->
Un réglage fin complet d'un modèle 7B exige environ 86 GiB, soit davantage que n'importe quelle carte grand public. QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` fige les poids, les stocke sur 4 bits et entraîne à côté d'eux de petites matrices d'adaptation. Il ramène l'état d'entraînement de cette même tâche de 78 GiB à environ 4 GiB, de sorte que certains réglages fins par adaptateurs de modèles 7B tiennent sur une carte de 16 GB. Pour l'inférence, nous appliquons la borne de décodage à chaque machine étudiée dans cette section :

<!--en:4dc23cbd-->
La vitesse effective dépend des noyaux logiciels, mais cette borne prédit souvent l'ordre relatif des machines. Le DGX Spark et un boîtier Strix Halo possèdent quasiment la même bande passante et décodent à des cadences similaires (:numref:`subsec_hardware-buyers-unified`), bien que le Spark coûte environ deux fois plus cher et dispose d'une puissance de calcul nettement supérieure.

<!--en:2df7f230-->
![Les GPU dédiés associent une capacité modeste à une très forte bande passante ; les machines à mémoire unifiée inversent ce compromis. Un GPU de centre de données loué (H100) domine l'axe de la bande passante ; aucune machine de cette sélection n'atteint le coin supérieur droit, où capacité et bande passante sont toutes deux élevées.](../img/tools-hardware-menu.svg)

<!--en:ec19b250-->
La :numref:`fig_tools_hardware_menu` positionne des machines représentatives sur ces deux axes. Elles forment deux familles : les GPU dédiés, rapides mais de faible capacité, et les systèmes à mémoire unifiée, vastes mais plus lents. La carte pour station de travail RTX PRO 6000 jette un pont entre les deux, au prix d'un tarif élevé.

<!--en:61b85b73-->
## GPU dédiés pour l'entraînement

<!--en:54a89667-->
Pour de nombreuses charges d'entraînement et de réglage fin, un GPU NVIDIA dédié offre une bande passante mémoire élevée et une large prise en charge logicielle, incluant les frameworks de ce livre, FlashAttention, les noyaux de quantification et la pile CUDA courante sur les machines louées.

<!--en:dbe0cef6-->
### La RTX 5070 Ti et la RTX 3090 d'occasion

<!--en:af18ceb5-->
Pour une première machine d'entraînement, la capacité mémoire fixe le plancher. La RTX 5070 Ti (16 GB de GDDR7 à 896 GB/s, 300 W), annoncée à 749 dollars à son lancement, se vendait environ de 1100 à 1300 dollars en novembre 2026. Seize gigaoctets suffisent pour exécuter chaque notebook mono-GPU de ce livre, dont les plus gourmands culminent près de 13 GiB, et accueillent les réglages fins QLoRA de modèles 7–8B ; une carte de 12 GB exclut bien davantage de configurations. Le prix de la mémoire pèse aussi sur le reste de la tour : 64 GB de DDR5 coûtent environ de 1000 à 1200 dollars, soit presque autant que la carte. La RTX 3090 d'occasion (24 GB à 936 GB/s, environ de 1250 à 1450 dollars) offre plus de mémoire et une bande passante comparable, mais elle consomme 350 W, est dépourvue d'unités matricielles FP8 et FP4, est vendue sans garantie et a vu sa cote d'occasion monter tout au long de 2026.

<!--en:59ecdec3-->
### La station de travail RTX 5090

<!--en:234f8576-->
Lorsque 16 ou 24 GB ne suffisent plus, le palier suivant sur un poste de bureau est 32 GB. La RTX 5090 (32 GB de GDDR7 à 1,79 TB/s, 575 W) affichait un tarif conseillé de 1999 dollars mais se négociait neuve autour de 6000 à 8000 dollars en novembre 2026, dans un contexte de pénurie. C'est la carte grand public la plus rapide : environ la moitié de la bande passante d'un H100, des cœurs tensoriels FP8 et FP4, et assez de mémoire pour le réglage fin complet jusqu'à environ 2B paramètres et le réglage fin QLoRA jusqu'à environ 30B. NVIDIA recommande une alimentation système de 1000 W, le boîtier doit évacuer 575 W de chaleur et la ligne électrique doit supporter l'ensemble de la machine. Une configuration équilibrée (:numref:`fig_tools_workstation`) y associe un processeur à 16 cœurs, 64–128 GB de RAM et un stockage NVMe rapide, pour un total d'environ 8500 à 12 500 dollars.

<!--en:540e2451-->
![Une station de travail équilibrée alimente le GPU en données, stocke les jeux de données et les points de contrôle, et soutient la puissance électrique ainsi que le refroidissement en pleine charge.](../img/tools-workstation.svg)

<!--en:eccc9f6b-->
Les machines multi-GPU grand public, souvent assemblées à partir de deux à quatre 3090 d'occasion, additionnent la capacité mémoire. Le parallélisme de données fonctionne sur PCIe, mais les cartes mères grand public n'offrent souvent qu'un seul connecteur à pleine bande passante, ce qui pousse les intégrateurs vers des plateformes Threadripper ou EPYC pour leurs lignes PCIe, fréquemment avec double alimentation. Aucune carte grand public depuis la 3090 ne dispose de NVLink, de sorte que le parallélisme tensoriel, très gourmand en communications, passe mal à l'échelle. Une courte location d'un nœud multi-GPU (:numref:`sec_cloud_instances`) permet de vérifier si la bande passante d'interconnexion limite votre charge avant tout achat.

<!--en:2fa5a551-->
## Machines à mémoire unifiée pour l'inférence

<!--en:fce9a3be-->
![Les GPU dédiés copient les données entre la RAM système et la VRAM ; les systèmes à mémoire unifiée partagent un même espace d'adressage, mais la capacité et la bande passante demeurent deux contraintes distinctes.](../img/tools-memory-path.svg)

<!--en:19b5f8b7-->
Une seconde famille de machines répond à une tout autre question : non pas à quelle vitesse vous pouvez entraîner un modèle, mais quelle taille de modèle vous pouvez *exécuter* chez vous. Ces systèmes donnent au GPU un accès direct à une vaste réserve de LPDDR5X – la mémoire des ordinateurs portables et des téléphones –, qui offre une grande capacité pour une fraction de la bande passante de la GDDR7 ou de la HBM (:numref:`fig_tools_memory_path`). La borne de décodage prédit le compromis : les grands modèles tiennent en mémoire, mais décodent lentement. Un modèle à mélange d'experts (MoE) n'active qu'un petit nombre de ses sous-réseaux experts à chaque jeton ; il ne lit donc que ses paramètres actifs et décode plus vite qu'un modèle dense de taille totale comparable.

<!--en:a22622f7-->
:Machines à mémoire unifiée pour l'inférence locale (en novembre 2026)

<!--en:ea79714a-->
| Machine | Mémoire | Bande passante | Prix ≈ | Notes |

<!--en:f6e4ab01-->
| Mini-PC AMD Strix Halo (Ryzen AI Max+ 395) | 128 GB | 256 GB/s | 3400–4400 USD | Framework, GMKtec, Minisforum, Beelink et autres ; ROCm ou Vulkan sous Linux |

<!--en:9908d388-->
| NVIDIA DGX Spark (GB10) | 64 ou 128 GB | 273 GB/s | 5000 USD (64 GB, partenaires OEM), 6950 USD (128 GB) | Blackwell natif CUDA ; pré-remplissage rapide ; jusqu'à quatre unités en grappe via ConnectX-7 |

<!--en:b1f0ea9e-->
| Mac Studio M5 Max | jusqu'à 128 GB | 614 GB/s | dès 2500 USD | écosystème MLX ; le modèle de base dispose de 36 GB à 460 GB/s |

<!--en:59009e0d-->
| Mac Studio M5 Ultra | 96–512 GB | 1,2 TB/s | dès 5500 USD | le maximum de mémoire et de bande passante de cette catégorie |

<!--en:d759fe36-->
| MacBook Pro M5 Max | jusqu'à 128 GB | 614 GB/s | dès 3600 USD | la puce M5 Max dans un portable ; le modèle de base dispose de 36 GB à 460 GB/s |

<!--en:3d4ba3ed-->
Les mesures publiées par la communauté suivent approximativement la hiérarchie des bandes passantes. Le modèle MoE gpt-oss-120b compte 117B paramètres mais n'en sollicite qu'environ 5B par jeton. Sur les bancs d'essai llama.cpp, il génère environ 60 jetons/s sur un DGX Spark et environ 50 sur Strix Halo, tandis que les tests du M5 Ultra rapportent environ 115–120 jetons/s avec Ollama et MLX. Un modèle dense de 70B quantifié sur 4 bits lit environ 40 GB par jeton : la borne suffit donc à le plafonner sous 7 jetons/s sur le Spark et Strix Halo, et sous 30 sur le M5 Ultra. L'écart se creuse davantage au pré-remplissage : sur ces mêmes bancs d'essai llama.cpp, les cœurs tensoriels du Spark traitent une instruction de 2048 jetons environ deux fois et demie plus vite que Strix Halo. La pile logicielle compte également (CUDA sur le Spark, ROCm ou Vulkan sur Strix Halo, MLX sur les machines Apple) ; mesurez donc les modèles qui vous intéressent.

<!--en:bcf8a85c-->
## GPU de station de travail

<!--en:784737af-->
Un acheteur ayant besoin à la fois de capacité et de bande passante – par exemple pour affiner localement un modèle 70B – entre dans la catégorie des stations de travail. La RTX PRO 6000 Blackwell embarque 96 GB de GDDR7 à la bande passante de 1,79 TB/s de la 5090. Lancée en 2025 à 8565 dollars, elle était affichée à 16 000 dollars sur la boutique NVIDIA en novembre 2026. Une variante Max-Q de 300 W dotée de la même mémoire permet de loger quatre cartes dans un même châssis. Deux cartes totalisent 192 GB, ce qui suffit pour l'inférence non quantifiée et le réglage fin LoRA d'un modèle 70B ; quatre cartes atteignent 384 GB, de quoi accueillir des modèles MoE de plusieurs centaines de milliards de paramètres sur 4 bits. Les cartes de station de travail ont perdu NVLink après la génération Ampere : le trafic inter-cartes transite donc par PCIe 5.0 à environ 64 GB/s par sens, soit près de trente fois moins vite que la mémoire propre de chaque carte. Les charges en parallélisme de données ou de pipeline s'en accommodent, mais le parallélisme tensoriel ralentit nettement.

<!--en:5a61beab-->
Face à un tel budget, chiffrez l'alternative. Les 64 000 dollars de quatre cartes financent environ 32 000 heures de H100 au tarif de 2 dollars de l'heure sur une place de marché (:numref:`tab_cloud_prices`). Un achat atteint son seuil de rentabilité au bout du nombre d'heures productives dont la location coûterait le prix d'acquisition :

<!--en:b6d80708-->
À raison de huit heures productives par jour, 5250 heures représentent environ 1,8 an, et une machine personnelle reste inactive bien plus souvent que son propriétaire ne l'imagine. L'électricité, la valeur de revente et l'écart de vitesse entre machines déplacent ce seuil (:exref:`ex_hardware-break-even`). En contrepartie, l'achat offre la confidentialité, l'absence de file d'attente et la liberté de disposer d'un matériel que l'on peut démonter et maîtriser.

<!--en:bfd3061c-->
## Sources pour des chiffres à jour

<!--en:58cb0dc5-->
Les tarifs cités plus haut évolueront, et les mesures plus récentes demandent toujours à être recoupées. Pour des conseils d'assemblage et les prix réels du marché, consultez [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) (fils dédiés au matériel) et le [forum Level1Techs](https://forum.level1techs.com/) (journaux de montage multi-GPU, retours sur Strix Halo) ; pour des essais approfondis des boîtiers Strix Halo, du DGX Spark et des serveurs d'occasion, [ServeTheHome](https://www.servethehome.com/) ; pour des mesures comparables, les fils de bancs d'essai des [discussions llama.cpp](https://github.com/ggml-org/llama.cpp/discussions), qui exécutent `llama-bench` sur les mêmes fichiers de modèles à travers de nombreuses machines. Le [guide](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/) de Tim Dettmers, mis à jour pour la dernière fois en 2023, expose une méthode fondée sur la charge de travail plutôt que des recommandations de composants actuels. Beaucoup de résultats de moteurs de recherche sur les GPU sont des pages générées automatiquement citant des performances estimées ou inventées : fiez-vous aux fiches techniques constructeur, aux testeurs identifiés et aux chiffres compatibles avec la borne de bande passante au décodage.

<!--en:30ac03ff-->
## Résumé

<!--en:52a27664-->
Le choix du matériel part de la contrainte physique limitante : la capacité mémoire décide de ce qui peut s'exécuter, la bande passante mémoire fixe la vitesse de décodage autorégressif (prédisant la cadence de génération de jetons à un facteur deux près) et le débit de calcul gouverne la vitesse d'entraînement et de pré-remplissage des instructions. En novembre 2026, une RTX 5070 Ti de 16 GB (environ de 1100 à 1300 dollars) constitue une carte dédiée d'entrée de gamme pour l'entraînement, une RTX 5090 de 32 GB (environ de 6000 à 8000 dollars) équipe un poste haut de gamme exigeant en alimentation et en refroidissement, et les RTX 3090 d'occasion échangent la garantie et les formats tensoriels récents contre 24 GB de capacité. Les systèmes à mémoire unifiée (Strix Halo, DGX Spark et puces Apple) inversent ce compromis en offrant une vaste capacité à bande passante plus basse, ce qui avantage particulièrement les modèles creux à mélange d'experts tandis que le pré-remplissage départage les machines de bande passante voisine. Les cartes de station de travail de la classe RTX PRO 6000 à 96 GB réunissent les deux qualités pour un tarif à cinq chiffres, qu'il convient toujours de rapporter au nombre équivalent d'heures louées en nuage. Datez chaque tarif sur lequel vous vous appuyez et recoupez les mesures empiriques avec les fiches techniques et les bancs d'essai communautaires primaires plutôt qu'avec des pages synthétiques issues des moteurs de recherche.

<!--en:2294243a-->
## Exercices

<!--en:efe6896b-->
1. [code] **Mémoire d'entraînement.** La fonction `training_memory_gib` compte pour chaque paramètre 2 octets de poids, 2 octets de gradients et 8 octets d'état d'optimiseur, puis ajoute des montants fixes pour les activations et l'espace de travail.
    1. L'entraînement en précision mixte avec Adam, tel que le comptabilisent :citet:`Rajbhandari.Rasley.Ruwase.ea.2020`, conserve 16 octets par paramètre. Quel tenseur les valeurs par défaut de `training_memory_gib` omettent-elles, et comment son ajout modifie-t-il l'estimation pour le modèle 7B ? Selon chacun des deux décomptes, déterminez le plus grand modèle dont le réglage fin complet tient sur des cartes de 16, 24, 32 et 96 GB, en assimilant les GB d'une carte à des GiB.
    1. LoRA :cite:`Hu.Shen.Wallis.ea.2021` fige les poids préentraînés et entraîne de petites matrices d'adaptation à leurs côtés. QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` stocke en outre les poids figés sur 4 bits, plus 0,127 bit par paramètre pour les constantes de quantification. Ajoutez à `training_memory_gib` un argument indiquant la fraction entraînable des paramètres : un paramètre figé ne coûte que ses octets stockés, tandis qu'un paramètre entraînable coûte comme auparavant poids, gradients et état d'optimiseur. Évaluez la fonction pour un modèle 8B ayant 1 % de paramètres entraînables avec les termes par défaut d'activations et d'espace de travail, une fois pour LoRA avec poids bf16 figés et une fois pour QLoRA. Lequel des deux réglages fins tient sur une carte de 16 GB ? Quel terme domine dans celui qui tient ?
    1. Le terme d'activations n'est pas constant : il croît avec le nombre de jetons par pas. Avec la sauvegarde sélective des activations à chaque bloc (:numref:`subsec_mp-checkpointing`), un modèle ne conserve que l'entrée de chaque bloc, soit $d$ valeurs bf16 par jeton, ainsi que les activations d'un seul bloc pendant son recalcul (que cette sous-question néglige). Donnez au réglage fin QLoRA de la deuxième sous-question l'architecture de Llama 3.1 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` : 32 blocs de largeur $d = 4096$ et un vocabulaire de 128 256 jetons. Combien de jetons par pas tiennent dans la mémoire que la carte de 16 GB laisse aux activations ?
    1. La couche de sortie conserve également un logit bf16 par entrée du vocabulaire et par jeton pour le calcul de la perte. Combien de jetons par pas tiennent une fois les logits pris en compte ? Comparez le nombre d'octets de logits par jeton au nombre d'octets des entrées de blocs par jeton.
   :exlabel:`ex_hardware-training-memory`

<!--en:d7cc792f-->
1. **Longueur de contexte et décodage.** Chaque pas de décodage lit le cache KV de tous les jetons antérieurs en plus des poids, raison pour laquelle le code définissant `bandwidth_gbs` impute à un modèle 8B en 4 bits un volume `active_gb = 4.5` GB par jeton. Un modèle comptant $L$ couches et $H_\textrm{kv}$ têtes clé-valeur de dimension $d_h$ stocke $2 L H_\textrm{kv} d_h$ valeurs par jeton de contexte, soit une clé et une valeur par tête et par couche (:numref:`sec_kv-cache`). Llama 3.1 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` possède 32 couches et 8 têtes clé-valeur de dimension 128, et conserve son cache en bf16.
    1. Calculez le nombre d'octets de cache par jeton. À quelle longueur de contexte correspondent les 0,5 GB de trafic de cache dans `active_gb` ?
    1. Bornez la vitesse de décodage sur la RTX 5070 Ti et sur le M5 Ultra pour des contextes de 4K, 32K et 128K jetons, et indiquez la part du cache dans les octets lus par jeton. Pour lesquels de ces contextes les poids et le cache tiennent-ils encore sur la carte de 16 GB ?
    1. Quantifier les poids de bf16 à 4 bits divise leur taille en octets par 4. Par quel facteur cela relève-t-il la borne de décodage à 4K jetons, et par quel facteur à 128K jetons ? Qu'est-ce que cela implique pour un acheteur dont la charge utilise de longs contextes ?
   :exlabel:`ex_hardware-context-decode`

<!--en:e7e0de89-->
1. **Décodage d'un mélange d'experts.** Un modèle à mélange d'experts (MoE) stocke de nombreux réseaux experts mais n'en exécute qu'un petit nombre à chaque jeton, de sorte qu'un pas de décodage ne lit que les paramètres *actifs*. Considérez un modèle 30B-A3B comptant 30 milliards de paramètres dont 3 milliards actifs par jeton, ainsi qu'un modèle dense 30B, tous deux quantifiés sur 4 bits. Négligez le cache KV.
    1. Utilisez l':eqref:`eq_hardware-buyers-decode` pour borner la vitesse de décodage des deux modèles sur chaque machine du :numref:`tab_unified_memory`. Quelles machines décodent chaque modèle à plus de 20 jetons/s, seuil courant d'un usage interactif ?
    1. Un modèle dense 3B sur 4 bits lit autant d'octets par jeton que ce MoE. Qu'est-ce que le MoE impose à l'acheteur que le modèle dense 3B n'exige pas ? Quelles cartes de `bandwidth_gbs` peuvent exécuter le MoE ?
    1. La notice de modèle de gpt-oss-120b :cite:`OpenAI.2025` dénombre 114,71B paramètres dans les experts de ses 36 couches MoE, 0,96B paramètres d'attention et 1,16B paramètres dans ses matrices non partagées de plongement et de sortie, toutes deux de même taille. Chaque couche comporte 128 experts, dont 4 sont utilisés par jeton. Les experts sont stockés en MXFP4 à 4,25 bits par paramètre, et tous les autres poids en bf16. Calculez le nombre d'octets lus lors d'un pas de décodage, sachant que la lecture dans la table de plongements n'extrait qu'une seule ligne. Bornez la vitesse de décodage sur le DGX Spark et sur Strix Halo, puis comparez ces bornes aux débits llama.cpp rapportés à la :numref:`subsec_hardware-buyers-unified`.
    1. Le débit mesuré sur le DGX Spark dépasse votre borne. Le fichier de modèle llama.cpp correspondant occupe 59,02 GiB pour 116,83B paramètres. Qu'implique cette taille quant au format des poids situés hors des experts ? Recalculez le nombre d'octets par pas de décodage ainsi que la fraction de chaque borne atteinte par les débits mesurés. Qu'enseigne la comparaison entre le DGX Spark et Strix Halo sur la bande passante comme prédicteur de la vitesse de décodage ?
   :exlabel:`ex_hardware-moe-decode`

<!--en:6ec7db4d-->
1. [code] **Seuil de rentabilité avec coûts d'exploitation.** Le code calculant le seuil de rentabilité divise `purchase` par `rental_per_productive_hour`, c'est-à-dire le coût de location du travail accompli par la machine achetée en une heure productive.
    1. Une machine achetée consomme également de l'électricité à chaque heure productive et peut être revendue par la suite. Écrivez la condition d'équilibre pour un prix d'achat $C$, une valeur de revente $R$, une puissance électrique à la prise $p$ en charge, un prix de l'électricité $e$ par kWh et un prix de location $r$ par heure productive, puis résolvez-la en fonction du nombre d'heures productives $H$.
    1. Évaluez $H$ pour le poste de bureau RTX 5070 Ti de la :numref:`subsec_hardware-buyers-training` à 3000 dollars, avec une valeur de revente de 800 dollars après trois ans et 450 W à la prise, face à une RTX 4090 de place de marché du :numref:`tab_cloud_prices` à 0,35 dollar de l'heure, avec une électricité à 0,20 dollar par kWh. Supposez que la 5070 Ti accomplit par heure 70 % du travail d'une 4090. Combien d'années à huit heures productives par jour faut-il pour atteindre $H$ ?
    1. Le code compare une machine 5090 au tarif de location d'une carte de classe H100, ce qui assimile une heure sur l'une ou l'autre machine à la même quantité de travail. Utilisez le :numref:`tab_gpu_specs` pour estimer combien de travail supplémentaire un H100 accomplit par heure lors d'un entraînement limité par le calcul et lors d'un décodage limité par la bande passante. Recalculez $H$ pour ces deux charges avec la configuration 5090 de la :numref:`subsec_hardware-buyers-training` prise au milieu de sa fourchette de prix, sans valeur de revente et avec 900 W à la prise.
   :exlabel:`ex_hardware-break-even`

<!--en:f9e8b1f3-->
1. **Pré-remplissage face au décodage.** ● Une requête commence par traiter son instruction (pré-remplissage) puis génère sa réponse jeton par jeton (décodage). La :numref:`subsec_hardware-buyers-unified` indique que gpt-oss-120b décode à environ 60 jetons/s sur le DGX Spark et à environ 50 jetons/s sur Strix Halo. Supposez que le pré-remplissage s'exécute à 2400 jetons d'instruction/s sur le DGX Spark et à 1000 jetons d'instruction/s sur Strix Halo, et que chaque réponse compte 500 jetons.
    1. Calculez le temps jusqu'au premier jeton et la durée totale d'une requête conversationnelle comportant une instruction de 500 jetons ainsi que d'une requête d'agent de programmation comportant une instruction de 30 000 jetons sur chacune des deux machines. Par quel facteur le DGX Spark est-il plus rapide pour chaque requête ? Le Spark de 128 GB coûte environ deux fois plus cher qu'un boîtier Strix Halo (:numref:`tab_unified_memory`). Pour quelle charge de travail ce surcoût se justifie-t-il le plus aisément ?
    1. Comptez 2 FLOPs par paramètre actif et par jeton pour les 5,13B paramètres actifs de gpt-oss-120b :cite:`OpenAI.2025`, en négligeant les FLOPs des scores d'attention. Convertissez les deux vitesses de pré-remplissage en FLOP/s soutenus.
    1. Un pré-remplissage traitant l'instruction par tronçons de 512 jetons lit une fois par tronçon chaque poids sollicité par au moins un jeton du tronçon. Supposez que chaque jeton choisisse ses 4 experts d'une couche uniformément au hasard parmi les 128, indépendamment des autres jetons. Combien d'experts distincts d'une couche un tronçon lit-il en moyenne ? Reprenez la comptabilité du problème :exref:`ex_hardware-moe-decode`c pour calculer le nombre d'octets lus par un tronçon, puis bornez le débit de pré-remplissage de chaque machine par sa bande passante. Quelle machine pourrait atteindre son débit supposé de pré-remplissage avec des tronçons de 512 jetons ? Qu'est-ce que cela implique sur la taille de tronçon utilisée lors de la mesure sur le DGX Spark ?
    1. Comment évolue la borne de bande passante du pré-remplissage sur le DGX Spark avec des tronçons de 2048 jetons ? Pourquoi un modèle MoE a-t-il besoin de tronçons plus longs qu'un modèle dense ayant le même nombre de paramètres actifs avant que son pré-remplissage ne devienne limité par le calcul ?

<!--en:128d9e88-->
1. [extended] **Étalonner la borne de décodage.** ●● Le résumé affirme que l':eqref:`eq_hardware-buyers-decode` prédit la vitesse de génération à un facteur deux près. Testez cette affirmation sur un matériel auquel vous avez accès et remplacez la borne par un modèle étalonné. Le CPU d'un ordinateur portable suffit, car llama.cpp fonctionne sur CPU.
    1. Mesurez la bande passante soutenue par votre machine lors d'une grande copie séquentielle en flux continu et comparez-la à celle annoncée par sa fiche technique.
    1. Utilisez `llama-bench` de llama.cpp pour mesurer le débit de décodage d'au moins six configurations variant par la taille du modèle et le format des poids, par exemple des modèles denses de 1B, 3B et 8B paramètres en 4 et 8 bits ainsi qu'un modèle MoE. Calculez les octets lus par jeton pour chaque configuration d'après son nombre de paramètres et son format, puis tracez les débits mesurés en fonction de la borne.
    1. Ajustez le modèle $1/\textrm{rate} = t_0 + \textrm{bytes}/(\eta \beta)$, où $\beta$ est la bande passante mesurée à la première sous-question, afin d'estimer la fraction $\eta$ de la bande passante atteinte par le décodage et le temps fixe $t_0$ par jeton. Quelles configurations s'écartent le plus de l'ajustement, et pourquoi ?
    1. Prédisez le débit de décodage d'une configuration non utilisée pour l'ajustement, ainsi que celui d'une configuration à un contexte de 16K jetons en ajoutant les octets de cache du problème :exref:`ex_hardware-context-decode`. Mesurez les deux et comparez vos erreurs de prédiction au facteur deux annoncé dans le résumé ainsi qu'à une valeur publiée pour votre matériel dans les sources de la :numref:`subsec_hardware-buyers-current`.

<!--en:7c8acad0-->
[Discussions](https://d2l.discourse.group/t/36844)

<!--en:8b88de19-->
Matériel : capacité mémoire, bornes de bande passante, mémoire unifiée et coût total de possession<br>**budget mémoire d'entraînement · borne de bande passante au décodage · GPU GDDR7 dédiés · LPDDR5X unifiée · arithmétique MoE · seuil location-achat**

<!--en:0d20903d-->
::: {.slide title="Trois grandeurs gouvernent tout achat matériel"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:3ed8c491-->
- **1. Capacité mémoire (GB / GiB) :** détermine **ce qui peut s'exécuter** ; si l'état d'entraînement en $16N$ ou les poids d'inférence accompagnés du cache KV dépassent la RAM/VRAM, les FLOP/s deviennent secondaires.

<!--en:7af44f31-->
- **2. Bande passante mémoire (GB/s ou TB/s) :** détermine **la vitesse de génération des jetons** ($\text{tok/s} \lesssim \beta / B_{\text{active}}$).

<!--en:697327ff-->
- **3. Débit de calcul (TFLOP/s) :** détermine **la vitesse d'entraînement et de pré-remplissage**, où chaque poids est réutilisé sur des centaines de jetons.

<!--en:73de1c3a-->
::: {.slide title="La contrainte de capacité mémoire à l'entraînement"}

<!--en:2167a76e-->
[Budget de capacité]{.kicker}

<!--en:d8aa6b42-->
Pourquoi l'entraînement ou le réglage fin complet requiert-il $4\times\text{--}8\times$ plus de mémoire que le chargement du même modèle pour l'inférence ?

<!--en:7c43d2bf-->
- **État d'Adam en précision mixte ($16\text{ B/param}$) :**
  - Paramètres BF16 ($2\text{ B}$) + gradients BF16 ($2\text{ B}$).
  - Poids maîtres FP32 ($4\text{ B}$) + deux moments d'Adam FP32 $m, v$ ($8\text{ B}$).
  - Même sans copie maîtresse séparée ($12\text{ B/param}$), l'état représente déjà $6\times$ la taille du modèle en BF16.

<!--en:0b2a764d-->
- **Activations et espace de travail :** les activations de la passe avant conservées pour la rétropropagation (proportionnelles au produit lot $\times$ longueur de séquence) ainsi que l'espace temporaire cuBLAS/cuDNN ajoutent plusieurs GiB supplémentaires.

<!--en:c34d77f9-->
::: {.slide title="Estimer le pic mémoire d'entraînement selon l'échelle du modèle"}

<!--en:7c223d15-->
[Réglage fin complet face à QLoRA]{.kicker}

<!--en:c7d52f78-->
La fonction de dimensionnement additionne l'état des paramètres ($12\text{ B/param}$ sans poids maîtres, ou $16\text{ B/param}$ avec eux) ainsi que le surcoût des activations et de l'espace de travail :

<!--en:8264dac2-->
- **Réglage fin complet d'un 7B ($\approx 86\text{--}112\text{ GiB}$) :** dépasse tout GPU de bureau grand public ($16\text{--}32\text{ GB}$).

<!--en:2c439d6f-->
- **Comment QLoRA fait tenir un 7B–8B sur une carte de 16 GB :**
  - Fige les poids de base en NormalFloat 4 bits ($\sim 0.52\text{ B/param} \approx 4\text{ GiB}$ pour 8B).
  - Entraîne des adaptateurs de faible rang sur $\sim 1\%$ des paramètres ($\approx 0.08\text{B} \times 12\text{ B} \approx 1\text{ GiB}$), laissant $\sim 11\text{ GiB}$ aux activations et aux logits.

<!--en:c9d41ea0-->
::: {.slide title="La borne de bande passante du décodage autorégressif"}

<!--en:f7af5858-->
[Plafond d'inférence]{.kicker}

<!--en:4beaeab1-->
- **Exemple chiffré (modèle dense 8B en 4 bits) :** lit $B_w = 4.0\text{ GB}$ de poids plus $B_{\text{kv}} \approx 0.5\text{ GB}$ de cache KV BF16 à contexte 4K ($4.5\text{ GB/token}$ au total).

<!--en:8eac1c58-->
- **Pourquoi les unités de calcul restent sous-utilisées :** exécuter $16\text{ GFLOPs}$ pour $4.5\text{ GB}$ lus donne $I \approx 3.5\text{ FLOP/B}$, soit $40\times\text{--}85\times$ sous le point de crête du GPU.

<!--en:11107663-->
::: {.slide title="Classer le matériel par la borne de bande passante au décodage"}

<!--en:4364a2e8-->
[Hiérarchie par bande passante]{.kicker}

<!--en:76672644-->
Appliquer $\beta / (4.5\text{ GB})$ aux cartes dédiées grand public, aux boîtiers à mémoire unifiée et à un H100 de centre de données prédit la vitesse de génération à un facteur deux près :

<!--en:d14e3189-->
- **La bande passante fixe le plafond :**
  - Un H100 SXM ($3{,}350\text{ GB/s}$) plafonne le décodage à $\le 744\text{ tok/s}$.
  - Une RTX 5090 ou PRO 6000 ($1{,}792\text{ GB/s}$) atteint $\le 398\text{ tok/s}$.
  - Un DGX Spark ($273\text{ GB/s}$) et un Strix Halo ($256\text{ GB/s}$) plafonnent tous deux vers $\le 57\text{--}61\text{ tok/s}$, bien que le Spark coûte deux fois plus cher et possède bien plus de puissance de calcul.

<!--en:efe33c47-->
::: {.slide title="Comment les longs contextes déplacent le goulet vers le cache KV"}

<!--en:1053cc5f-->
[Arithmétique des longs contextes]{.kicker}

<!--en:17d55b40-->
- **Llama 3.1 8B ($128\text{ KiB/token}$) :** le cache KV passe de $0.5\text{ GB}$ à $4\text{K}$ ($11\%$ du trafic) à $4.0\text{ GB}$ à $32\text{K}$ ($50\%$) puis **$16.0\text{ GB}$ à $128\text{K}$** ($80\%$ du trafic, saturant une carte de 16 GB).

<!--en:87c1bf1a-->
- **Rendements décroissants de la quantification des seuls poids :** passer les poids en 4 bits accélère le décodage de $3.6\times$ à contexte $4\text{K}$, mais de seulement $1.6\times$ à $128\text{K}$ si le cache KV n'est pas lui aussi quantifié.

<!--en:e850e799-->
::: {.slide title="Deux familles de matériel local"}

<!--en:acf23fe9-->
[Panorama matériel]{.kicker}

<!--en:90a6d62c-->
Placer les machines selon la **capacité mémoire** (axe horizontal) et la **bande passante mémoire** (axe vertical) fait apparaître une nette bifurcation architecturale :

<!--en:e2215859-->
- **GPU dédiés grand public (en haut à gauche) :** associent de la GDDR6X/GDDR7 ultra-rapide ($896\text{--}1792\text{ GB/s}$) à une capacité modeste ($16\text{--}32\text{ GB}$). Rapides pour l'entraînement et les modèles petits ou moyens.

<!--en:5af0f79e-->
- **Systèmes à mémoire unifiée (en bas à droite) :** associent une vaste capacité LPDDR5X ($64\text{--}512\text{ GB}$) à une bande passante plus modérée ($256\text{--}1200\text{ GB/s}$). Exécutent localement de très grands modèles à cadence réduite en jetons.

<!--en:a688785d-->
- **Cartes de station de travail et de centre de données (sommet de l'axe de bande passante) :** la RTX PRO 6000 ($96\text{ GB}$, $1.79\text{ TB/s}$) et un H100 loué ($80\text{ GB}$, $3.35\text{ TB/s}$) sont les plus rapides à capacité intermédiaire, pour des tarifs à cinq chiffres ; rien n'atteint le coin supérieur droit.

<!--en:fd446b99-->
::: {.slide title="GPU dédiés d'entrée de gamme : 5070 Ti face à la 3090 d'occasion"}

<!--en:4823fc5d-->
[Cartes de bureau de 16 GB à 24 GB]{.kicker}

<!--en:a7389bae-->
- **RTX 5070 Ti neuve (16 GB GDDR7, $896\text{ GB/s}$) :** exécute tous les notebooks mono-GPU de D2L ($< 13\text{ GiB}$), le QLoRA 7B–8B et les Tensor Cores **FP8/FP4** natifs Blackwell à $300\text{ W}$ avec garantie constructeur.

<!--en:1c8e3ef7-->
- **RTX 3090 d'occasion (24 GB GDDR6X, $936\text{ GB/s}$) :** renonce au support FP8/FP4 et à la garantie en échange de **$+8\text{ GB}$ de VRAM supplémentaire** pour un prix courant similaire ($\sim\$1{,}250\text{--}1{,}450$).

<!--en:8dc096e7-->
::: {.slide title="Entraînement haut de gamme sur bureau : la station RTX 5090"}

<!--en:189c7d54-->
[Conception système équilibrée]{.kicker}

<!--en:f5392d9f-->
Passer à **32 GB de GDDR7 à $1.79\text{ TB/s}$** (RTX 5090, prix réel $\approx \$6{,}000\text{--}8{,}000$ en nov. 2026) permet le réglage fin complet jusqu'à $\sim 2\text{B}$ paramètres et QLoRA jusqu'à $\sim 30\text{B}$ :

<!--en:2f2789f5-->
- **Enveloppe thermique et électrique :** le GPU dissipe à lui seul **$575\text{ W}$** ; NVIDIA préconise un bloc d'alimentation de **$1000\text{ W}$**, un châssis à fort flux d'air et une ligne électrique dédiée.

<!--en:410119ce-->
- **Alimenter le GPU ($\approx \$8{,}500\text{--}12{,}500$ au total) :** associer un CPU à 16 cœurs, $64\text{--}128\text{ GB}$ de RAM DDR5 et des SSD NVMe PCIe Gen4/5 rapides pour que chargement des données et points de contrôle ne brident jamais le calcul.

<!--en:6704ccdd-->
- **Limites du multi-GPU grand public :** aucune carte grand public depuis la 3090 ne dispose de NVLink, et les cartes mères de bureau offrent rarement plusieurs lignes PCIe x16 complètes hors plateformes Threadripper ou EPYC.

<!--en:b8f5cfba-->
::: {.slide title="Architecture à mémoire unifiée : la capacité avant la bande passante"}

<!--en:b2910723-->
[Inférence locale de grands modèles]{.kicker}

<!--en:01d75594-->
Comment un mini-PC ou un Mac Studio parvient-il à exécuter un modèle de langage 70B ou 120B qui ne tient pas sur une RTX 5090 ?

<!--en:1819b934-->
- **Suppression du goulet de copie PCIe :** les GPU dédiés copient les tenseurs via PCIe entre la DDR5 hôte et une petite réserve soudée de VRAM GDDR7.

<!--en:24113e35-->
- **Réserve partagée de mémoire LPDDR5X :** les systèmes à mémoire unifiée relient directement les cœurs CPU et GPU à une même grande réserve de LPDDR5X à bus large ($64\text{--}512\text{ GB}$).

<!--en:f705c159-->
- **Le compromis physique :** un gain de $4\times\text{--}16\times$ en capacité mémoire par rapport à un GPU de bureau, pour $15\%\text{--}65\%$ de la bande passante mémoire d'une RTX 5090.

<!--en:45184d67-->
::: {.slide title="Comparer les systèmes à mémoire unifiée (nov. 2026)"}

<!--en:50b6ea44-->
[Offre à mémoire unifiée]{.kicker}

<!--en:59b11367-->
- **Palier $256\text{--}273\text{ GB/s}$ (128 GB) :** l'AMD Strix Halo ($\sim\$3.4\text{K--}4.4\text{K}$) offre le boîtier 128 GB le plus abordable, tandis que le NVIDIA DGX Spark ($\$5\text{K--}7\text{K}$) intègre directement CUDA et offre un pré-remplissage d'instruction générative $2.4\times$ plus rapide.

<!--en:86065120-->
- **Palier $614\text{--}1{,}200\text{ GB/s}$ (Apple Silicon) :** les Mac Studio et MacBook Pro M5 Max ($128\text{ GB}$, $614\text{ GB/s}$) ainsi que le M5 Ultra (jusqu'à $512\text{ GB}$, $1.2\text{ TB/s}$) doublent ou quadruplent la bande passante de décodage en mémoire unifiée.

<!--en:b990f493-->
::: {.slide title="Pourquoi les mélanges d'experts (MoE) excellent en mémoire unifiée"}

<!--en:5e8101e3-->
[Décodage dense face au décodage creux]{.kicker}

<!--en:1318e589-->
- **Modèle dense 70B (4 bits, $\sim 40\text{ GB}$ lus/jeton) :** tient dans 128 GB de mémoire unifiée, mais lire $40\text{ GB}$ par jeton plafonne à $< 7\text{ tok/s}$ sur Strix Halo ou Spark ($256\text{--}273\text{ GB/s}$).

<!--en:1a0f7bca-->
- **MoE `gpt-oss-120b` (117B au total, 5,1B actifs/jeton) :** nécessite $\sim 59\text{ GiB}$ de capacité pour loger tous les experts, mais ne lit qu'environ **$\sim 3\text{--}3.5\text{ GB/token}$**, décodant à **$50\text{--}60\text{ tok/s}$** sur Strix/Spark et **$115\text{--}120\text{ tok/s}$** sur M5 Ultra.

<!--en:aaa00cd1-->
::: {.slide title="Le calcul de pré-remplissage départage les machines de même bande passante"}

<!--en:7e7ae4eb-->
[Traitement de l'instruction face au décodage]{.kicker}

<!--en:bedef404-->
- **Conversation courte (instruction de 500 jetons + réponse de 500 jetons) :** la bande passante de décodage domine, si bien que le DGX Spark ($273\text{ GB/s}$) et Strix Halo ($256\text{ GB/s}$) terminent en des temps proches ($8.5\text{ s}$ contre $10.5\text{ s}$).

<!--en:076e1300-->
- **Instruction d'agent de programmation de 30 000 jetons :** le pré-remplissage est limité par le calcul ; les Tensor Cores Blackwell du Spark pré-remplissent à $2{,}400\text{ tok/s}$ contre $1{,}000\text{ tok/s}$, abaissant le temps jusqu'au premier jeton de **$30.0\text{ s} \to 12.5\text{ s}$** ($2.4\times$ plus rapide).

<!--en:71468c60-->
::: {.slide title="GPU de station de travail et seuil de rentabilité location-achat"}

<!--en:ffcf5006-->
[Coût total de possession]{.kicker}

<!--en:db9875b4-->
La **RTX PRO 6000 Blackwell** réunit **96 GB de GDDR7 à $1.79\text{ TB/s}$** ($\$16{,}000$, nov. 2026) ; quatre cartes Max-Q de 300 W logent $384\text{ GB}$ dans un même châssis pour $\$64{,}000$, reliées en PCIe 5.0 à $64\text{ GB/s}$. Quand l'achat l'emporte-t-il sur la location ?

<!--en:b7e20bcd-->
- **Seuil simplifié :** diviser une station RTX 5090 à $\$10{,}500$ par un tarif H100 de place de marché à $\$2.00/\text{hr}$ donne **$5{,}250$ heures productives** ($\approx 1.8\text{ years}$ à raison de $8\text{ hr/day}$, chaque jour).

<!--en:7c4810de-->
- **Coût complet (TCO) avec électricité, revente et vitesse relative $s$ :**
  $$H = \frac{C_{\text{buy}} - R_{\text{resale}}}{s \cdot r_{\text{cloud}} - p_{\text{kW}} \cdot e_{\text{kWh}}}$$
  Tenir compte du fait qu'un H100 accomplit environ $1.9\times$ (décodage limité par la bande passante) à $4.7\times$ (entraînement limité par le calcul) de travail par heure, avec une consommation de $0.9\text{ kW} \times \$0.20/\text{kWh}$, repousse l'équilibre à **environ 4 ans** (décodage) ou **environ 15 ans** (entraînement) à $8\text{ hr/day}$. Acheter pour la confidentialité, la disponibilité immédiate et la maîtrise matérielle ; louer pour les besoins ponctuels à grande échelle.

<!--en:761c46b2-->
::: {.slide title="Vérifier les bancs d'essai et filtrer le bruit synthétique"}

<!--en:1b250133-->
[Rigueur expérimentale]{.kicker}

<!--en:6e8addc1-->
- **Contrôle physique élémentaire :** tout billet affirmant qu'une carte à $900\text{ GB/s}$ décode un modèle dense de $35\text{ GB}$ à $45\text{ tok/s}$ ($1{,}575\text{ GB/s} > 900\text{ GB/s}$) viole la borne de bande passante.

<!--en:af83594b-->
- **Modèle affine étalonné et sources primaires :** ajuster le surcoût par jeton $t_0$ et l'efficacité de bus $\eta \in [0.6, 0.85]$ à partir des discussions standardisées `llama-bench`, des tests ServeTheHome ou Level1Techs et des relevés `r/LocalLLaMA`.

<!--en:5ea85b37-->
::: {.slide title="Vérification des acquis : dimensionnement matériel et bornes roofline"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:a1144914-->
Effectuer ces trois calculs de dimensionnement matériel :

<!--en:ad4fd1ba-->
1. On souhaite affiner Llama 3.1 8B par LoRA ($1\%$ de paramètres entraînables, $6\text{ GiB}$ d'activations, $2\text{ GiB}$ d'espace de travail) sur une **RTX 5070 Ti de 16 GB**. Le LoRA standard (poids de base figés en BF16) tient-il en mémoire, ou faut-il passer à QLoRA (poids de base figés en 4 bits) ?

<!--en:6b048553-->
2. Comparer un modèle dense 30B et un modèle **MoE 30B-A3B** ($30\text{B}$ de paramètres au total, $3\text{B}$ actifs par jeton), tous deux quantifiés sur 4 bits ($0.5\text{ B/param}$). En négligeant le cache KV, quelle est la borne de bande passante au décodage sur un Mac Studio M5 Max ($614\text{ GB/s}$) ?

<!--en:825e5e16-->
3. Pourquoi le modèle MoE 30B-A3B ne peut-il pas s'exécuter sur une RTX 5070 Ti de 16 GB alors qu'il ne lit que $1.5\text{ GB}$ de poids par jeton ?

<!--en:98b6bc76-->
::: {.slide title="Vérification des acquis : dimensionnement matériel et bornes roofline (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:b3c730e5-->
1. **Le LoRA standard en BF16 ne tient pas :** les seuls poids BF16 figés occupent $8\text{B} \times 2\text{ B} \approx 14.9\text{ GiB}$, plus $1\text{ GiB}$ d'état d'adaptateurs $+ 8\text{ GiB}$ d'activations et d'espace de travail $\approx 23.9\text{ GiB} > 16\text{ GB}$. **QLoRA tient aisément :** les poids de base 4 bits occupent $\approx 3.9\text{ GiB} + 0.9\text{ GiB}$ d'adaptateurs $+ 8\text{ GiB} \approx 12.8\text{ GiB} < 16\text{ GB}$.

<!--en:abdc26da-->
2. **Le modèle dense 30B** lit $15\text{ GB/tok}$ $\implies$ $614 / 15 \approx \mathbf{41\text{ tok/s}}$. **Le MoE 30B-A3B** lit $1.5\text{ GB/tok}$ $\implies$ $614 / 1.5 \approx \mathbf{409\text{ tok/s}}$ ($10\times$ plus rapide).

<!--en:9896874a-->
3. **Capacité contre bande passante :** la totalité des $30\text{B}$ paramètres ($\approx 15\text{ GB}$ auxquels s'ajoutent le cache KV et les tampons d'exécution $> 16\text{ GB}$) doit résider en mémoire, car n'importe quel expert peut être sélectionné au jeton suivant.

<!--en:798707f1-->
::: {.slide title="Résumé : sélection du matériel guidée par la charge"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:fcfb914c-->
| Profil de charge | Contrainte physique limitante | Catégorie matérielle recommandée (nov. 2026) |

<!--en:84b18e79-->
| **Notebooks D2L et QLoRA 7B–8B** | $\ge 16\text{ GB}$ de VRAM + pile logicielle CUDA | **RTX 5070 Ti (16 GB)** ou **RTX 3090 d'occasion (24 GB)** |

<!--en:debe0365-->
| **Entraînement sur bureau et QLoRA 30B** | $32\text{ GB}$ de VRAM + haute bande passante GDDR7 ($1.79\text{ TB/s}$) | **Station RTX 5090** (alimentation $1000\text{ W}$, 64–128 GB de RAM) |

<!--en:13b6df5b-->
| **Inférence MoE 70B–120B locale (conversation)** | Capacité de $64\text{--}128\text{ GB}$ à coût d'achat modéré | **AMD Strix Halo (128 GB)** ou **Mac Studio M5 Max** |

<!--en:2d99ba16-->
| **MoE 70B–120B local + agents à long contexte** | Capacité $128\text{ GB+}$ + pré-remplissage rapide / bande passante élevée | **NVIDIA DGX Spark (128 GB)** ou **Mac Studio M5 Ultra (jusqu'à 512 GB)** |

<!--en:e5621b75-->
| **LoRA 70B local / 70B non quantifié** | $96\text{--}384\text{ GB}$ à pleine bande passante ($1.79\text{ TB/s}$) | **1–4$\times$ RTX PRO 6000 (96 GB)** (à comparer d'abord aux heures H100 louées) |

<!--en:2d28f0ee-->
| **Entraînement multi-GPU en parallélisme tensoriel** | Interconnexion GPU-à-GPU à très haut débit ($450+\text{ GB/s}$) | **Louer des nœuds NVLink en nuage** (les cartes de bureau/station plafonnent à $64\text{ GB/s}$ en PCIe) |
