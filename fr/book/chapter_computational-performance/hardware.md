<!--en:b8374a83-->
# Matériel

<!--en:036ff085-->
La section précédente a caractérisé un GPU par deux constantes – sa puissance arithmétique de crête $P$ et sa bande passante mémoire $\beta$ – et montré qu'une opération effectuant $I$ FLOP par octet s'exécute au plus à la cadence $\min(P, I\beta)$. Sur la RTX 4090, $P = 165$ TFLOP/s pour les produits matriciels en bf16 et $\beta \approx 1$ To/s : dans le temps qu'il faut à la carte pour lire un seul octet en mémoire, elle peut exécuter 165 opérations en virgule flottante. D'où proviennent ces deux nombres, et pourquoi le déplacement d'un octet prend-il tellement plus de temps qu'un FLOP ?

<!--en:8c1d525f-->
Considérons la génération de texte un *jeton* (token) à la fois avec un GPT de 1 milliard de paramètres (:numref:`sec_kv-cache`). En bf16, ses poids occupent 2 Go, et chaque jeton généré impose de les relire intégralement. L'arithmétique d'un jeton ($2 \times 10^9$ FLOP) n'occupe les cœurs tensoriels que pendant 12 µs, alors que la lecture de 2 Go de poids au débit effectif de 0,9 To/s prend 2,2 ms. Un flux unique décode donc au maximum environ 450 jetons/s, laissant les unités arithmétiques inactives plus de 99 % du temps.

<!--en:e523b495-->
Trois réalités physiques expliquent cet écart : les données doivent franchir les frontières entre puces ; les pistes hors puce passent moins vite à l'échelle que les transistors sur puce ; et déplacer un octet consomme plusieurs ordres de grandeur d'énergie de plus que calculer dessus. Ensemble, elles expliquent pourquoi le point de crête $P/\beta$ se chiffre en centaines et n'a cessé de croître au fil des générations matérielles. Notre fil conducteur est la station de travail qui exécute les notebooks de cet ouvrage (quatre GPU RTX 4090, fin 2026) ; :citet:`Hennessy.Patterson.2011` traitent l'architecture des ordinateurs en profondeur, et la :numref:`sec_hardware_buyers` aborde le choix du matériel.

<!--en:e4c07350-->
## La hiérarchie mémoire

<!--en:27b5060f-->
Chaque octet manipulé par un programme réside dans une hiérarchie mémoire qui arbitre entre capacité et vitesse (:numref:`fig_memory_hierarchy`). Les registres sur puce et les caches SRAM contiennent environ 0,1 Go et délivrent plusieurs dizaines de To/s. La DRAM hors puce du GPU – *mémoire à large bande passante* (high-bandwidth memory, HBM) sur les cartes de centre de données ou GDDR sur les cartes grand public – offre quelques dizaines à quelques centaines de Go à raison de 1 à 8 To/s. La DRAM de l'hôte contient des centaines de Go à environ 0,5 To/s par socket CPU, la mémoire flash NVMe stocke des téraoctets à environ 14 Go/s, et le stockage en réseau se situe encore un cran plus loin.

<!--en:c4043676-->
![La hiérarchie mémoire fin 2026. Chaque niveau vers le bas stocke plusieurs ordres de grandeur d'octets supplémentaires et en délivre plusieurs ordres de grandeur de moins par seconde.](../img/mdl-perf-memory-hierarchy.svg)

<!--en:2a80943d-->
### Bande passante et latence

<!--en:46abf130-->
La :numref:`fig_bandwidth_ladder` classe les chemins de données sollicités par un travail d'entraînement sur près de trois ordres de grandeur, de 14 Go/s (NVMe) à 8 To/s (HBM du NVIDIA B200). Une seule règle rend compte de chaque échelon : **la bande passante est égale au nombre de fils de données multiplié par le débit binaire par fil**. La RTX 4090 accède à sa mémoire GDDR6X par 384 fils cadencés chacun à 21 Gb/s (environ 1 To/s), tandis que son connecteur PCIe 4.0 ×16 ne comporte que 16 voies par direction à 16 Gb/s chacune (32 Go/s) – soit sensiblement la même vitesse par fil, mais $24\times$ moins de fils.

<!--en:7e21786d-->
La distance fixe le nombre de fils. Les piles HBM prennent place à l'intérieur même du boîtier du GPU, à quelques millimètres de la puce de silicium, reliées par des milliers de pistes très courtes ; les pistes d'un circuit imprimé autorisent quelques centaines de fils, et les connecteurs ou câbles quelques dizaines de voies. **Chaque éloignement hors de la puce divise le nombre de fils, et avec lui la bande passante, d'environ un ordre de grandeur.** Un B200 lit sa HBM à 8 To/s, communique avec ses GPU voisins via NVLink 5 à 0,9 To/s (sur environ 36 voies à 200 Gb/s chacune) et joint l'hôte via PCIe 5.0 à 64 Go/s.

<!--en:3450b9d9-->
![Bande passante des chemins de données utilisés par un entraînement, fin 2026. Les liaisons sont comptées dans un seul sens. La mémoire et la liaison hôte de la machine de référence apparaissent en orange.](../img/mdl-perf-bandwidth-ladder.svg)

<!--en:48e46416-->
La bande passante régit le débit en régime permanent ; la *latence* est le délai d'arrivée du tout premier octet (:numref:`fig_latency_ladder`, avec des micro-bancs d'essai sur RTX 4090 établis par :citet:`Luo.Fan.Li.ea.2024`). Une opération émise en mode immédiat depuis Python consomme 10 à 100 µs de temps hôte (dont 1 à 5 µs pour le lancement matériel du noyau). En 10 µs, la RTX 4090 a le temps de transférer en flux continu 10 Mo, ce qui explique pourquoi les petites opérations sont dominées par le surcoût de lancement plutôt que par la mémoire ou le calcul.

<!--en:55464b1b-->
![Latences sur une échelle logarithmique. L'entrée surlignée représente le temps hôte d'une opération de framework émise depuis Python, dont le lancement du noyau constitue une partie.](../img/mdl-perf-latency-ladder.svg)

<!--en:72a70315-->
Latence et bande passante interagissent au travers du *motif d'accès*. La DRAM n'atteint sa bande passante nominale que sur des adresses séquentielles. Collectons un vecteur `x[idx]` de 1 Gio en fp32 une première fois avec `idx` égal à la permutation identité, puis une seconde fois avec une permutation aléatoire. La mémoire du GPU transfère les données par *secteurs* de 32 octets, si bien que chaque lecture aléatoire de 4 octets rapporte un secteur entier de 32 octets tandis que les vecteurs d'indices et de sortie défilent séquentiellement (environ $3\times$ plus d'octets déplacés au total).

<!--en:9e6597e0-->
La collecte identité défile à environ 0,9 To/s, tandis que la collecte aléatoire prend environ 37 ms ($8\text{--}11\times$ plus lent) et n'atteint qu'un tiers de la bande passante de crête même lorsqu'on lui crédite le secteur complet de 32 octets par lecture. Au-delà des secteurs de 32 octets, la DRAM sert les données depuis des *rangées* (rows) ouvertes de quelques kilooctets ; des adresses consécutives partagent une même rangée ouverte, alors que des adresses aléatoires paient à chaque fois la latence d'ouverture d'une nouvelle rangée (et provoquent des défauts dans les caches de traduction d'adresses).

<!--en:3d6edfdb-->
Les produits matriciels denses et les consultations de tables de plongements (qui lisent des lignes contiguës de plusieurs milliers d'octets par jeton) s'écoulent efficacement en flux continu. À l'inverse, les accès aléatoires à grain fin (matrices creuses, parcours de graphes, tables de hachage) ne tournent qu'à une fraction de $\beta$. Plus généralement, transférer un bloc contigu de $n$ octets avec une latence de démarrage $\alpha$ prend un temps $t(n) = \alpha + n/\beta$ et atteint la moitié de la bande passante de crête pour $n_{1/2} = \alpha\beta$ :cite:`Hockney.1994`. Pour un disque NVMe ($\alpha \approx 50\text{--}100$ µs, $\beta = 14$ Go/s), $n_{1/2} \approx 1$ Mo : c'est pourquoi les jeux de données sur disque sont mélangés par fragments de l'ordre du mégaoctet plutôt qu'exemple par exemple.

<!--en:bb94955d-->
## Puissance de calcul et bande passante mémoire

<!--en:da2b5f00-->
### Surface et périmètre

<!--en:8aba480d-->
Les unités arithmétiques occupent l'intérieur d'une puce de silicium (croissant comme la surface, en $O(n^2)$), tandis que les plots d'entrées-sorties bordent son périmètre, ou *littoral* (shoreline, croissant comme la longueur du bord, en $O(n)$, :numref:`fig_shoreline`). La miniaturisation des transistors produit le même effet : la densité logique quadruple lorsque la finesse de gravure diminue de moitié, alors que le pas des microbilles de soudure en bordure de puce se réduit beaucoup plus lentement.

<!--en:8e1beade-->
![Le calcul varie comme la surface, les entrées-sorties comme le périmètre. Doubler le côté d'une puce quadruple sa capacité de calcul mais ne fait que doubler l'espace disponible pour les entrées-sorties.](../img/mdl-perf-shoreline.svg)

<!--en:930c1ef2-->
Les architectes atténuent ce goulet d'étranglement périphérique de deux manières :

<!--en:47d2f167-->
1. **HBM sur interposeur en silicium :** empiler verticalement des puces DRAM tout contre le GPU remplace quelques centaines de pistes sur circuit imprimé par des milliers de liaisons courtes et denses dans l'interposeur (offrant 8 To/s à un B200 contre environ 0,5 To/s pour un socket CPU).

<!--en:eca8a252-->
2. **Boîtiers multi-puces :** comme la lithographie plafonne la surface d'une puce monolithique à la *limite de réticule* (environ $858\,\textrm{mm}^2$), les accélérateurs phares tels que le B200 assemblent deux puces à la limite de réticule dans un même boîtier, doublant ainsi le périmètre pour accueillir huit piles HBM.

<!--en:4fadae63-->
### Tendances au fil des générations

<!--en:5a052362-->
À travers les générations de GPU NVIDIA pour centres de données, du V100 (2017) au B200 (2024) en passant par l'A100 et le H100, le débit dense en 16 bits (FLOP/s) a progressé d'environ $2.6\times$ par génération, la bande passante mémoire d'environ $2.0\times$ et la capacité d'environ $1.8\times$ :cite:`Gholami.Yao.Kim.ea.2024`. En conséquence, le point de crête a doublé, passant de 139 FLOP/octet sur le V100 à 295 sur le H100 (281 sur le B200) : une opération d'intensité 200 FLOP/octet était limitée par le calcul sur un V100, mais devient limitée par la bande passante mémoire sur un H100 ou un B200.

<!--en:56e34a57-->
### Énergie par opération

<!--en:8a2d8354-->
La dissipation électrique impose un second plafond rigide à la bande passante. Dans un procédé CMOS en 45 nm (:numref:`fig_energy_ladder`, :citet:`Horowitz.2014`), une multiplication fp32 coûte 3,7 pJ et une addition entière sur 8 bits 0,03 pJ, tandis que la lecture de 64 bits depuis une DRAM hors puce coûte 1,3 à 2,6 nJ – soit approximativement l'énergie de **500 multiplications fp32**. Les lectures en SRAM sur puce se situent entre les deux (10 à 100 pJ selon la distance). Bien que les nœuds de gravure modernes abaissent toutes ces valeurs, la hiérarchie demeure intacte : déplacer les données coûte immensément plus d'énergie que calculer dessus. La fusion de noyaux, les formats numériques étroits et le recalcul des activations économisent des watts exactement pour la même raison physique qu'ils économisent du temps.

<!--en:f095d206-->
![Énergie par opération en technologie 45 nm. Une lecture DRAM de 64 bits coûte environ autant d'énergie que 500 multiplications fp32.](../img/mdl-perf-energy-ladder.svg)

<!--en:cbaa3d48-->
## Le GPU

<!--en:7a32f066-->
### Multiprocesseurs de flux

<!--en:a146d685-->
Un GPU consacre la surface de sa puce à des milliers d'unités arithmétiques regroupées en *multiprocesseurs de flux* (streaming multiprocessors, SM ; 128 sur la RTX 4090). Chaque SM exécute les fils d'exécution par groupes synchrones de 32 appelés *warps*. Plutôt que de s'appuyer sur d'énormes mémoires caches pour masquer la latence de la DRAM, un SM change de warp à chaque cycle afin que d'autres warps calculent pendant que les warps bloqués attendent la mémoire.

<!--en:3d5148b0-->
D'après la loi de Little :cite:`Little.1961`, maintenir saturé un canal mémoire de bande passante $\beta = 1.0$ To/s malgré une latence de 250 ns exige $1.0\,\textrm{TB/s} \times 250\,\textrm{ns} \approx 250$ Ko de données en transit à tout instant (environ 2 Ko par SM, soit 16 warps par SM attendant chacun un chargement de 4 octets par fil). Les noyaux qui exposent trop peu de parallélisme pour maintenir 250 Ko en transit se retrouvent limités par la latence plutôt que par la bande passante mémoire.

<!--en:055566b3-->
### Cœurs tensoriels et formats numériques

<!--en:ae6bb8ee-->
Les *cœurs tensoriels* (tensor cores) multiplient et accumulent de petites tuiles matricielles en une seule instruction, amortissant la lecture et le décodage de l'instruction sur toute la tuile, à la manière d'un réseau systolique de TPU :cite:`Kung.1988,Jouppi.Young.Patil.ea.2017`. Sur un H100, les cœurs tensoriels en bf16 délivrent 989 TFLOP/s contre 67 TFLOP/s pour les unités scalaires fp32 ($15\times$) ; sur la carte grand public RTX 4090, ce rapport est de $2\times$.

<!--en:9ac905a3-->
Nous pouvons établir le débit de crête de la RTX 4090 directement à partir de sa fiche technique : 128 SM $\times$ 128 unités fp32 $= 16{,}384$ unités, exécutant chacune une opération multiplication-addition fusionnée (2 FLOP) par cycle à la fréquence boost de 2,52 GHz :

<!--en:2e904c80-->
Ses cœurs tensoriels exécutent le format tf32 à cette même cadence de 82,6 TFLOP/s, le format bf16 (avec accumulation en fp32) à $2\times = 165.2$ TFLOP/s, et le format fp8 nominalement à $4\times = 330.4$ TFLOP/s. Nous mesurons les cadences tf32 et bf16 au cours de ce chapitre ; la cadence fp8 est une valeur nominale qu'aucun de nos codes ne sollicite.

<!--en:a4e9d5bf-->
![Formats en virgule flottante représentés bit par bit. Les formats fp32, tf32 et bf16 partagent un exposant de 8 bits et donc la même plage dynamique. Le mode tf32 est un format de calcul interne aux cœurs tensoriels dont les valeurs restent stockées sur 32 bits ; chaque réduction suivante divise par deux le nombre d'octets par valeur.](../img/mdl-perf-float-formats.svg)

<!--en:4632738e-->
Comme l'illustre la :numref:`fig_float_formats`, réduire la largeur du format produit deux effets sur le modèle roofline :

<!--en:4684f3ff-->
1. **Diviser la largeur par deux divise par deux les octets déplacés** (accélérant jusqu'à $2\times$ les noyaux limités par la bande passante mémoire et réduisant de moitié l'espace de stockage des poids), à l'exception de tf32 qui calcule sur des valeurs de 19 bits (mantisse de 10 bits) au sein des cœurs tensoriels mais stocke toujours des flottants de 32 bits en mémoire.

<!--en:710b060c-->
2. **Diviser la largeur par deux double généralement le plafond de calcul $P$ des cœurs tensoriels.**

<!--en:227b7338-->
Les formats de 8 bits ou moins exigent des facteurs d'échelle explicites. Le format fp8 emploie E4M3 pour les activations et les poids de la passe avant et E5M2 pour les gradients, assortis de facteurs d'échelle par tenseur ou par bloc :cite:`Micikevicius.Stosic.Burgess.ea.2022`. À 4 bits (fp4 / E2M1, qui ne code que 15 valeurs distinctes de $-6$ à $6$), une mise à l'échelle globale par tenseur échoue devant les valeurs aberrantes ; le matériel applique alors une *mise à l'échelle par micro-blocs* (microscaling) – un facteur d'échelle partagé par bloc de 16 (NVFP4) ou de 32 (OCP MX) éléments :cite:`Rouhani.Zhao.More.ea.2023`.

<!--en:6cb67747-->
### Caractéristiques des accélérateurs

<!--en:d14e0128-->
Le :numref:`tab_gpu_specs` compare deux GPU de centre de données et deux cartes grand public.

<!--en:03b7cff0-->
:Quatre GPU largement déployés. Débit dense des cœurs tensoriels avec accumulation fp32 à la fréquence boost, en TFLOP/s (TF). Les valeurs fp8 et fp4 des deux cartes grand public sont nominales : fp8 vaut le double de la cadence bf16, et l'entrée fp4 de la RTX 5090 reprend le chiffre annoncé par le constructeur et non une mesure. Les liaisons sont comptées dans un seul sens.

<!--en:e2ddb403-->
| | H100 SXM | B200 | RTX 4090 (réf.) | RTX 5090 |

<!--en:5048ecd2-->
| mémoire $C$ | 80 Go HBM3 | 180 Go HBM3e | 24 Go GDDR6X | 32 Go GDDR7 |

<!--en:cc557107-->
| bande passante mémoire $\beta$ | 3,35 To/s | 8 To/s | 1,0 To/s | 1,8 To/s |

<!--en:1551fc5e-->
| bf16 | 989 TF | 2250 TF | 165 TF | 210 TF |

<!--en:943efba4-->
| fp8 | 1979 TF | 4500 TF | 330 TF | 419 TF |

<!--en:a2858d50-->
| fp4 | – | 9000 TF | – | 1676 TF |

<!--en:b34b5278-->
| point de crête (bf16) | 295 FLOP/o | 281 FLOP/o | 164 FLOP/o | 117 FLOP/o |

<!--en:a65c09fa-->
| liaison vers les autres GPU | NVLink 4, 450 Go/s | NVLink 5, 900 Go/s | PCIe 4.0 ×16 via l'hôte, $\le 32$ Go/s | PCIe 5.0 ×16 via l'hôte, $\le 64$ Go/s |

<!--en:4d30628a-->
| puissance électrique | 700 W | 1000 W | 450 W | 575 W |

<!--en:9c5cd8ef-->
## Chemins de données hors du GPU

<!--en:f4e34623-->
### L'hôte

<!--en:766b1cca-->
Pendant que le GPU exécute l'arithmétique, le CPU hôte assure trois tâches susceptibles de brider l'entraînement : émettre les noyaux ($h$ par appel), alimenter le pipeline de chargement et de prétraitement des données, et relayer les transferts de l'hôte vers le périphérique sur le bus PCIe.

<!--en:8d1e251e-->
Le *moteur de copie* DMA du GPU ne peut transférer des données sur PCIe concurremment aux calculs des SM qu'à partir de mémoire hôte verrouillée en pages (*épinglée*, pinned). Les transferts issus de mémoire *paginable* ordinaire doivent d'abord être copiés par le CPU dans un tampon intermédiaire interne épinglé. Comparons les débits de transfert depuis une mémoire paginable et depuis une mémoire épinglée pour un tableau de 256 Mio.

<!--en:d65690a3-->
Le transfert depuis la mémoire épinglée atteint environ 23 Go/s – soit près des trois quarts du plafond théorique de 32 Go/s du bus PCIe 4.0 ×16, mais $40\times$ moins vite que la mémoire du GPU – tandis que le transfert paginable est plus lent en raison de la copie supplémentaire en mémoire hôte. Les jeux de données qui tiennent dans la mémoire du GPU doivent rester sur le périphérique ; les mini-lots transmis en flux depuis l'hôte doivent résider en mémoire hôte épinglée et recouvrir le calcul.

<!--en:db32fa18-->
Un `DataLoader` configuré avec `pin_memory=True` prépare ses mini-lots en mémoire épinglée.

<!--en:b46f1c32-->
Les tableaux placés avec le type de mémoire `'pinned_host'` résident en mémoire épinglée.

<!--en:22a7fd3a-->
### Liaisons entre GPU

<!--en:369927ea-->
Les GPU de centre de données communiquent par l'intermédiaire d'interconnexions dédiées NVLink (450 Go/s par direction sur H100, 900 Go/s sur B200). Les cartes grand public RTX 4090 sont dépourvues à la fois de NVLink et d'accès PCIe pair-à-pair (P2P) : comme le montre la :numref:`fig_pcie_topology`, chaque octet échangé entre GPU sur notre station à quatre GPU doit remonter une liaison PCIe 4.0, traverser la DRAM de l'hôte, puis redescendre une autre liaison, plafonnant les transferts de GPU à GPU au débit de copie épinglée d'environ 23 Go/s ($40\times$ plus lent que NVLink 5).

<!--en:6391251c-->
![Topologie de la machine de référence telle que rapportée par `nvidia-smi topo` : quatre RTX 4090 groupées par paires derrière deux ponts hôtes PCIe, sans accès pair-à-pair ni NVLink. Le chemin surligné indique le trajet suivi par chaque octet allant d'un GPU à un autre.](../img/mdl-perf-pcie-topology.svg)

<!--en:878b1873-->
Pour notre GPT de 1 milliard de paramètres ($S = 4$ Go de gradients fp32), déplacer une seule fois les gradients à 23 Go/s prend au moins 0,17 s sur notre station de travail contre moins de 5 ms sur NVLink 5 – soit plus de la moitié des 0,3 s de temps de calcul d'un pas de 8192 jetons au débit bf16 de crête.

<!--en:9c20bb79-->
## Charges de travail sur le modèle roofline

<!--en:9eaa867a-->
L'inférence des modèles de langage couvre deux régimes distincts (:numref:`subsec_kv-cache-prefill-decode`). Le *pré-remplissage* (prefill) traite en parallèle une *instruction* (prompt) de $n$ jetons, atteignant une intensité $I \approx n$ (jusqu'à la largeur des couches) et fonctionnant sous le plafond de calcul. Le *décodage* génère un jeton par pas en relisant la totalité des $2N$ octets de poids bf16 ainsi que le cache KV, soit une intensité de $I \approx 1$ FLOP/octet.

<!--en:cda2d309-->
### Décodage mono-flux et par lots

<!--en:a6d22476-->
Comme le décodage d'un flux unique est limité par la bande passante mémoire, sa cadence de génération de jetons est bornée par

<!--en:c819778b-->
Lorsque les poids d'un modèle remplissent toute la capacité mémoire $C$ d'une carte, la cadence maximale de décodage mono-flux est l'inverse du *temps de balayage mémoire* $C/\beta$ : le temps nécessaire pour lire une fois chaque octet de la DRAM du GPU. Sur l'ensemble des quatre GPU du :numref:`tab_gpu_specs`, capacité et bande passante varient d'un facteur $7\text{--}8\times$, mais le rapport $C/\beta$ demeure voisin de **20 ms** (24 ms sur H100 et RTX 4090, 22,5 ms sur B200, 18 ms sur RTX 5090). Tout modèle dense qui remplit son GPU décode par conséquent un flux unique à environ 40 à 55 jetons/s, qu'il s'agisse d'une carte grand public ou d'un GPU phare de centre de données. Cette borne suppose que chaque jeton lit tous les poids. Un modèle à mélange d'experts (:numref:`sec_moe`) ne lit que les experts sélectionnés par son routeur pour un jeton donné, et décode donc plus vite que ne l'indique $C/\beta$.

<!--en:7695a731-->
Regrouper en lot $B$ séquences concurrentes amortit la lecture des poids sur $B$ jetons, élevant l'intensité associée aux poids à $I \approx B$ FLOP/octet jusqu'à ce que $B$ rejoigne le point de crête (comme mesuré à la :numref:`subsec_perf-roofline-test`), bien que chaque séquence continue de lire son propre cache KV (:numref:`subsec_kv-cache-batching`).

<!--en:0d18d98a-->
### Ordres de grandeur à retenir

<!--en:6ddc5a12-->
Le :numref:`tab_rules_of_thumb` récapitule les principales constantes matérielles utilisées dans toute la suite du chapitre.

<!--en:a97066dd-->
:Ordres de grandeur : valeurs caractéristiques pour les GPU courants du :numref:`tab_gpu_specs` (les puces de centre de données les plus récentes dépassent les bornes supérieures), valeurs sur la machine de référence (quatre RTX 4090 sans accès pair-à-pair) et incidence pratique.

<!--en:4c142f60-->
| grandeur | ordre de grandeur typique | machine de réf. | incidence pratique |

<!--en:4194e0ec-->
| temps hôte par appel, $h$ | 10 µs à 0,1 ms | 13–100 µs (:numref:`sec_perf_model`) | les petites opérations ne peuvent maintenir le GPU occupé |

<!--en:b7ce8508-->
| puissance crête bf16, $P$ | 0,17–2,3 PFLOP/s | 165 TFLOP/s | limite de vitesse des grands produits matriciels |

<!--en:6548fdf7-->
| bande passante mémoire GPU, $\beta$ | 1–8 To/s | ~0,9 To/s (1,0 nominal) | limite de vitesse des opérations élément par élément et du décodage |

<!--en:9b4c845f-->
| point de crête, $P/\beta$ | 120–300 FLOP/octet | 164 FLOP/octet | en dessous, la bande passante mémoire fixe la durée |

<!--en:6f1cf57e-->
| temps de balayage, $C/\beta$ | ~20 ms | 24 ms | le plus grand modèle dense qui tient décode 1 flux à ~40–55 jetons/s |

<!--en:e5f16b92-->
| hôte vers périphérique, épinglé | 32–64 Go/s (PCIe 4/5) | ~23 Go/s | garder les données sur le GPU ou en mémoire épinglée |

<!--en:98d11524-->
| GPU vers GPU | 450–900 Go/s (NVLink) | $\le 23$ Go/s via l'hôte (:numref:`sec_multi_gpu`) | fixe la durée de chaque échange de gradients |

<!--en:f1c3dc0f-->
| octets par paramètre (Adam) | 16 (fp32), 18 (mixte) | 16–18 | détermine quelle taille de modèle tient (:numref:`sec_memory_precision`) |

<!--en:a653e3ca-->
| octets par jeton, décodage | $2N$ + cache KV (bf16) | | jetons/s $\lesssim \beta / \textrm{bytes per token}$ |

<!--en:30ac03ff-->
## Résumé

<!--en:b1f04222-->
La bande passante est égale au nombre de fils multiplié par le débit de chaque fil. Comme les fils quittent une puce par son périmètre tandis que les unités arithmétiques occupent sa surface – et comme déplacer des données hors de la puce coûte des centaines de fois plus d'énergie qu'une opération arithmétique – le point de crête $P/\beta$ se compte en centaines de FLOP/octet et s'est élevé au fil des générations matérielles. La mémoire transfère des secteurs de 32 octets issus de rangées DRAM ouvertes, si bien que les lectures aléatoires à grain fin n'atteignent qu'une fraction de $\beta$, et saturer $\beta$ exige $\beta \times \textrm{latency}$ octets maintenus en transit à travers les warps. Les formats numériques plus étroits réduisent de moitié le trafic mémoire et doublent généralement $P$. Enfin, le décodage d'un flux unique est borné par $\beta / (2N + \textrm{KV bytes})$, et comme le temps de balayage mémoire $C/\beta$ avoisine 20 ms sur l'ensemble des GPU modernes, le plus grand modèle dense qui tient sur n'importe quelle carte décode un flux unique à environ 40 à 55 jetons/s.

<!--en:2294243a-->
## Exercices

<!--en:2c201d4b-->
1. [code] **Latence et bande passante mesurées.** ● Le modèle de transfert par bloc $t(n) = \alpha + n/\beta$ avec $n_{1/2} = \alpha\beta$ (:numref:`subsec_hw-bytes`) décrit un appel synchrone unique.
    1. Prédisez $n_{1/2}$ pour la multiplication élément par élément `x * 1.5` de la :numref:`subsec_perf-regimes`, en prenant $\alpha = h$ et $\beta$ issus de vos mesures à la :numref:`sec_perf_model`.
    1. Chronométrez `x * 1.5` pour des tailles de tenseurs allant de 1 Mo à 2 Go, tracez la bande passante atteinte en fonction de la taille en échelle log-log et reliez les changements de régime à la :numref:`fig_latency_ladder` ainsi qu'à la capacité du cache L2 sur puce de la :numref:`fig_memory_hierarchy`.
    1. Répétez la mesure des transferts de l'hôte vers le périphérique de la :numref:`subsec_hw-cpu` pour des volumes allant de 4 Ko à 256 Mo, puis ajustez $\alpha$ et la bande passante asymptotique.

<!--en:a983328c-->
2. **Fils et débits.** La :numref:`subsec_hw-bytes` exprime la bande passante comme le produit du nombre de fils par le débit de chaque fil.
    1. Une barrette DDR5-6400 possède 64 fils de données cadencés chacun à 6,4 Gb/s. Une pile HBM3e comporte 1024 fils de données, et un B200 embarque huit piles. Calculez la bande passante d'une barrette DIMM, le nombre de barrettes nécessaires pour un socket CPU à 0,5 To/s, ainsi que le débit binaire par fil qu'impliquent les 8 To/s du B200 dans le :numref:`tab_gpu_specs`. Quel facteur explique l'écart entre le socket CPU et le B200 ?
    1. Chacune des deux puces d'un B200 jouxte quatre des huit piles HBM. Si les SM de chaque puce lisent les deux moitiés de la mémoire à fréquence égale pour un débit cumulé de 8 To/s, quelle bande passante l'interconnexion interne au boîtier doit-elle assurer dans chaque direction ?

<!--en:5079d506-->
3. **Pipeline d'entrée sous-alimenté.** Supposons que le calcul GPU d'un entraînement puisse absorber 2 Go/s d'images décodées. Chaque processus travailleur sur CPU exécute deux étapes séquentielles : lire des fichiers JPEG compressés depuis un disque NVMe à 1 Go/s (volume compressé) et les décoder sur un cœur CPU à 0,3 Go/s (volume décodé, avec un facteur d'expansion de taille de $8\times$). La boucle d'entraînement copie ensuite chaque lot décodé de façon synchrone depuis la mémoire hôte paginable vers le GPU à 12 Go/s avant de lancer le calcul.
    1. À quelle cadence (en octets décodés/s) un travailleur unique fournit-il les lots, et quelle étape constitue le facteur limitant ?
    1. Combien de processus travailleurs parallèles faut-il pour alimenter continûment le GPU ?
    1. De quelle fraction la copie synchrone depuis la mémoire paginable allonge-t-elle chaque pas, et comment le passage à des copies asynchrones en mémoire épinglée à 24 Go/s modifie-t-il ce résultat ?

<!--en:22ca7d18-->
4. **Point de crête d'une liaison.** Le point de crête $P/\beta$ s'applique à n'importe quel chemin de données de bande passante $\beta$ : il mesure le nombre de FLOP qu'un périphérique peut exécuter pendant qu'un octet franchit cette liaison.
    1. Calculez $P/\beta$ en bf16 pour une RTX 4090 vis-à-vis de sa propre DRAM puis vis-à-vis du chemin GPU-à-GPU relayé par l'hôte à 23 Go/s, ainsi que pour un B200 vis-à-vis de sa HBM puis d'une direction de NVLink 5 (900 Go/s).
    1. Dans un entraînement en parallélisme de données (:numref:`sec_multi_gpu`), chaque GPU détient un modèle de $N$ paramètres, traite $T$ jetons par pas à raison d'environ $6N$ FLOP par jeton et additionne des gradients bf16 via un all-reduce qui émet environ $4N$ octets par GPU. Sans recouvrement, montrez que les communications ne durent pas plus longtemps que le calcul si et seulement si $T$ dépasse un seuil proportionnel au point de crête de la liaison, indépendant de $N$.
    1. Évaluez ce seuil de jetons pour NVLink 5, pour le débit de copie épinglée de 23 Go/s, et pour les 2,4 Go/s obtenus par défaut avec NCCL relayé par l'hôte sur la station de travail de référence (:numref:`sec_multi_gpu_concise`).

<!--en:de47107f-->
5. **Décodage limité par le lancement des noyaux.** Lors d'un décodage mono-flux en mode immédiat, le CPU émet chaque noyau de chaque bloc pendant que le GPU lit les poids de ce bloc. Supposons que chacun des $L$ blocs de largeur $d$ contienne $12d^2$ poids en bf16 et lance $K = 12$ noyaux par jeton à raison de $h = 8$ µs de temps hôte par noyau.
    1. Montrez que le fait d'être limité par le temps de lancement hôte ou par le temps de lecture des poids est indépendant de $L$, et déterminez la largeur de bascule $d^*$ sur la RTX 4090 ainsi que sur le B200.
    1. Évaluez ces deux bornes pour GPT-2 Small ($d = 768$, $L = 12$) sur la RTX 4090. Laquelle des deux est limitante ?
    1. Qu'implique le déplacement de $d^*$ entre la RTX 4090 et le B200 quant à l'importance de la capture et du rejeu de graphes CUDA (:numref:`sec_compilation`) sur des GPU plus rapides ?

<!--en:da2d37bc-->
6. [code] **Collecte par blocs permutés.** ● Reprenez le banc d'essai de collecte de la :numref:`subsec_hw-bytes`, mais permutez des blocs contigus de $k$ éléments pour $k \in \{1, 2, 4, \ldots, 1024\}$ au lieu d'éléments isolés. Tracez la bande passante atteinte en fonction de la taille de bloc en octets, et comparez la taille de transition aux 32 octets d'un secteur mémoire ainsi qu'à l'échelle du kilooctet d'une rangée DRAM.

<!--en:eed363c8-->
7. **Masquage de la latence.** ● Appliquez la loi de Little (:numref:`subsec_hw-gpu`) au masquage de la latence mémoire :
    1. Calculez le volume d'octets en transit nécessaire pour saturer les 8 To/s de la HBM du B200 sous une latence de 250 ns, et comparez-le aux 250 Ko de la RTX 4090. Qu'implique le doublement générationnel (~$2\times$) de la bande passante à latence DRAM quasi constante pour le parallélisme que doivent exposer les noyaux ?
    1. Lors d'une traversée de pointeurs, l'adresse de chaque chargement dépend du chargement précédent, ce qui n'autorise qu'une seule requête en transit par chaîne. Sur un CPU doté d'une latence DDR5 de 90 ns et de lignes de cache de 64 octets, calculez la bande passante atteinte par une chaîne unique ainsi que le nombre de chaînes indépendantes requis pour saturer un socket à 0,5 To/s.

<!--en:8886704a-->
[Discussions](https://d2l.discourse.group/t/36788)

<!--en:4eea747b-->
Anatomie matérielle : CPU, GPU, cœurs tensoriels et hiérarchie mémoire<br>**hiérarchie mémoire · nombre de fils et périmètre · accès par secteurs · SM et cœurs tensoriels · PCIe et NVLink · temps de balayage en décodage**

<!--en:9faf768d-->
::: {.slide title="Pourquoi un GPU de 165 TFLOP/s ne décode que 450 jetons/s"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:e9ec4f16-->
- **Temps arithmétique ($12\,\mu\text{s}$) :** exécuter $2N = 2 \times 10^9\text{ FLOPs}$ par jeton sur un GPT de 1 milliard de paramètres prend $12\,\mu\text{s}$ à $165\text{ TFLOP/s}$.

<!--en:8349ac13-->
- **Temps de transfert mémoire ($2.2\text{ ms}$) :** lire en flux continu les $2\text{ GB}$ de poids `bf16` depuis la GDDR6X à $0.9\text{ TB/s}$ exige $2.2\text{ ms}$ – soit près de **$200\times$ plus longtemps**.

<!--en:646fa542-->
- **Plafond de débit ($\sim 450\text{ tok/s}$) :** le décodage d'un flux unique laisse les cœurs tensoriels inactifs plus de $99\%$ du temps.

<!--en:ceff8f2d-->
::: {.slide title="La hiérarchie mémoire : échanger de la capacité contre de la bande passante"}

<!--en:9a868bb7-->
[Hiérarchie mémoire]{.kicker}

<!--en:ac361101-->
- **Registres et SRAM sur puce ($L_1$/partagée, $L_2$) :** contiennent $\sim 0.1\text{ GB}$ à quelques millimètres des unités de calcul et délivrent des dizaines de $\text{TB/s}$.

<!--en:7c70234a-->
- **DRAM GPU hors puce (GDDR6X / HBM3e) et au-delà :** la capacité gagne plusieurs ordres de grandeur ($24\text{--}180\text{ GB}$ de DRAM $\to$ centaines de $\text{GB}$ de RAM hôte $\to$ $\text{TB}$ en NVMe), tandis que la bande passante chute d'autant à chaque frontière.

<!--en:8acc2b43-->
::: {.slide title="La bande passante égale le nombre de fils fois le débit par fil"}

<!--en:4b6b3fdf-->
[Bande passante physique]{.kicker}

<!--en:2597bfe4-->
- **Loi des fils :** $\text{BW} = N_{\text{wires}} \times r_{\text{wire}}$ (nombre de fils de données multiplié par le débit binaire par fil).

<!--en:64fb383f-->
- **RTX 4090 GDDR6X face au PCIe 4.0 $\times 16$ :** la mémoire emploie $384\text{ wires} \times 21\text{ Gb/s} \approx 1.0\text{ TB/s}$ ; le bus PCIe emploie $16\text{ lanes} \times 16\text{ Gb/s} = 32\text{ GB/s}$ par sens – une cadence similaire par fil, mais **$24\times$ moins de fils**.

<!--en:7b5ca0d2-->
- **La distance dicte le nombre de fils :** chaque éloignement hors de la puce (interposeur HBM $\to$ pistes PCB $\to$ connecteur ou câbles PCIe) divise la densité de fils et la bande passante par environ $10\times$.

<!--en:1db0205f-->
::: {.slide title="L'échelle des latences : des cycles de registre jusqu'à Python"}

<!--en:e0e9d590-->
[Latence d'accès]{.kicker}

<!--en:669a3c23-->
- **Bande passante contre latence :** la bande passante gouverne le débit permanent ; la latence $\alpha$ est le délai avant l'arrivée du premier octet.

<!--en:e33038c7-->
- **Sur puce contre hors puce :** lire en registres ou en SRAM prend quelques nanosecondes ($10\text{--}30\text{ ns}$) ; lire en DRAM GPU hors puce prend $\sim 250\text{ ns}$.

<!--en:211bd83a-->
- **Émission depuis Python ($10\text{--}100\,\mu\text{s}$) :** lancer une opération immédiate depuis Python prend $40\text{--}400\times$ plus de temps qu'un accès DRAM – assez pour que la RTX 4090 lise $10\text{ MB}$ de données.

<!--en:1236efd3-->
::: {.slide title="Flux séquentiel contre lectures aléatoires par secteurs de 32 octets"}

<!--en:861ebe13-->
[Motifs d'accès]{.kicker}

<!--en:5fbe5e09-->
La DRAM d'un GPU n'atteint sa bande passante nominale $\beta$ que sur des adresses séquentielles coalescentes. Ci-dessous, on collecte un tableau `x[idx]` de $1\text{ GiB}$ en `float32` selon la permutation identité puis selon une permutation aléatoire :

<!--en:12e94181-->
**Pourquoi les collectes aléatoires perdent un facteur $8\text{--}10\times$ :** les transactions mémoire rapportent des **secteurs de 32 octets** (gaspillant $28$ sur $32\text{ B}$ par lecture aléatoire de 4 octets), et les adresses aléatoires manquent continuellement les **rangées DRAM ouvertes** de plusieurs kilooctets ainsi que les caches de traduction d'adresses.

<!--en:3253bb5b-->
::: {.slide title="Transferts par blocs et taille à demi-bande passante n_1/2"}

<!--en:a9e4506f-->
[Modèle de transfert de Hockney]{.kicker}

<!--en:4d6b3c77-->
- **Taille de demi-performance ($n_{1/2} = \alpha\beta$) :** volume transféré pour lequel le temps de transit $n/\beta$ égale la latence de démarrage $\alpha$, atteignant un débit effectif de $\frac{1}{2}\beta$.

<!--en:4d490071-->
- **Brassage sur disque NVMe ($\alpha \approx 70\,\mu\text{s}$, $\beta = 14\text{ GB/s}$) :** $n_{1/2} \approx \mathbf{1\text{ MB}}$ ; des lectures aléatoires de $4\text{ KB}$ gaspillent $>99\%$ de la bande passante du disque, ce qui impose de stocker les jeux de données par fragments de l'ordre du mégaoctet.

<!--en:2ca8ab27-->
::: {.slide title="Le goulet du périmètre : le calcul est une surface, les E/S un bord"}

<!--en:88086dce-->
[Géométrie du silicium]{.kicker}

<!--en:b226c581-->
- **Loi d'échelle surface contre périmètre :** les transistors logiques remplissent l'intérieur de la puce ($O(L^2)$), tandis que les plots d'entrées-sorties hors puce s'alignent sur son périmètre ($O(L)$).

<!--en:92b35be2-->
- **HBM sur interposeur silicium :** empiler des puces DRAM verticalement à côté du GPU via des milliers de pistes micrométriques confère $8\text{ TB/s}$ au B200 (contre $\sim 0.5\text{ TB/s}$ pour les canaux DDR5 d'un CPU).

<!--en:627a28cc-->
- **Boîtiers multi-puces :** coupler deux puces à la limite de réticule ($\sim 858\text{ mm}^2$ chacune) double le périmètre disponible afin d'accueillir huit piles HBM.

<!--en:50e9371a-->
::: {.slide title="Évolution générationnelle : le calcul croît plus vite que la bande passante"}

<!--en:da7e4482-->
[Tendances matérielles]{.kicker}

<!--en:afe26494-->
- **Croissance asymétrique (2017–2024) :** de V100 $\to$ A100 $\to$ H100 $\to$ B200, la crête 16 bits $P$ des cœurs tensoriels a été multipliée par $18\times$, contre $8.9\times$ pour la bande passante HBM $\beta$.

<!--en:770f9622-->
- **Doublement du point de crête ($I^* = P/\beta$) :** l'intensité minimale requise pour saturer le calcul est passée de $139\text{ FLOP/B}$ (V100) à $281\text{--}295\text{ FLOP/B}$ (B200/H100).

<!--en:7ade6fe2-->
- **Conséquence système :** une opération à $I = 200\text{ FLOP/B}$, autrefois limitée par le calcul sur V100, est désormais **limitée par la bande passante** sur H100 et B200.

<!--en:575c0de0-->
::: {.slide title="Coût énergétique du déplacement des octets face à l'arithmétique"}

<!--en:b01d7338-->
[Puissance et énergie]{.kicker}

<!--en:1149fd5a-->
- **La mémoire hors puce domine la consommation :** en CMOS $45\text{ nm}$ (Horowitz, 2014), une multiplication `fp32` coûte $3.7\text{ pJ}$, alors que lire $64\text{ bits}$ en DRAM hors puce coûte $1.3\text{--}2.6\text{ nJ}$ – soit environ **500 multiplications `fp32`**.

<!--en:12144c91-->
- **La SRAM sur puce est $20\text{--}100\times$ plus sobre** ($10\text{--}100\text{ pJ}$).

<!--en:344e9dd4-->
- **L'énergie plafonne la bande passante :** toute technique réduisant le trafic mémoire (fusion d'opérateurs, formats étroits, découpage en tuiles sur puce) économise des watts pour la même raison physique qu'elle économise des millisecondes.

<!--en:b2e6fbc2-->
::: {.slide title="Multiprocesseurs de flux (SM) et masquage de la latence"}

<!--en:58dec86e-->
[Modèle d'exécution GPU]{.kicker}

<!--en:afaf00b8-->
- **Commutation de warps sans surcoût :** chacun des $128$ SM exécute les fils par groupes synchrones de 32 appelés **warps**, basculant de warp résident à chaque cycle dès qu'un warp attend un chargement DRAM de $250\text{ ns}$.

<!--en:36818245-->
- **Plancher d'occupation de la loi de Little :** soutenir $1.0\text{ TB/s}$ exige $\ge 250\text{ KB}$ en transit ($\sim 16$ warps actifs par SM émettant des lectures de 4 octets) ; des grilles trop petites ne parviennent pas à masquer la latence DRAM.

<!--en:6096c028-->
::: {.slide title="Établir les FLOP/s de crête à partir des SM, de l'horloge et des cœurs tensoriels"}

<!--en:f9421e0b-->
[Cœurs tensoriels]{.kicker}

<!--en:2697ce8b-->
- **Multiplicateurs systoliques par tuiles :** les cœurs tensoriels amortissent le chargement d'instruction et l'accès aux registres sur des tuiles matricielles complètes en une seule instruction avec accumulation `fp32`.

<!--en:3b6e2834-->
- **Échelle de débit selon la précision :** `tf32` atteint $82.6\text{ TFLOP/s}$ ($1\times$), `bf16`/`fp16` double à $165.2\text{ TFLOP/s}$ ($2\times$), et `fp8` quadruple à $330.4\text{ TFLOP/s}$ ($4\times$).

<!--en:cd2f677f-->
::: {.slide title="Formats en virgule flottante : plage d'exposants et précision"}

<!--en:024af3ca-->
[Formats numériques]{.kicker}

<!--en:c8e7c385-->
- **Pourquoi `bfloat16` a supplanté `float16` à l'entraînement :** `fp32`, `tf32` et `bf16` partagent tous un **exposant de 8 bits** (plage dynamique $\sim 10^{\pm 38}$), de sorte que `bf16` ne requiert aucune mise à l'échelle de la perte.

<!--en:48dc42ec-->
- **Double bénéfice roofline :** réduire la largeur en bits (hormis `tf32`, stocké en `fp32` sur 32 bits en DRAM) **divise par deux les octets déplacés** tout en **doublant la crête $P$ des cœurs tensoriels**. Les formats sous 8 bits (`fp8`, `fp4`) imposent un facteur d'échelle par tenseur ou par bloc de 16 à 32 éléments.

<!--en:37ffb105-->
::: {.slide title="Caractéristiques des GPU de centre de données face aux GPU grand public"}

<!--en:4c4e1fe3-->
[Comparaison d'accélérateurs]{.kicker}

<!--en:233e6669-->
Comparer deux GPU phares de centre de données à deux cartes grand public met en lumière les compromis des cartes grand public en capacité, bande passante et interconnexions multi-GPU :

<!--en:6fbf18ae-->
| Caractéristique | H100 SXM | B200 | RTX 4090 (réf.) | RTX 5090 |

<!--en:698f600d-->
| **Capacité mémoire ($C$)** | $80\text{ GB HBM3}$ | $180\text{ GB HBM3e}$ | $24\text{ GB GDDR6X}$ | $32\text{ GB GDDR7}$ |

<!--en:95c2cfb4-->
| **Bande passante mémoire ($\beta$)** | $3.35\text{ TB/s}$ | $8.0\text{ TB/s}$ | $1.01\text{ TB/s}$ | $1.79\text{ TB/s}$ |

<!--en:ae6ba066-->
| **Cœurs tensoriels `bfloat16` ($P$)** | $989\text{ TFLOP/s}$ | $2{,}250\text{ TFLOP/s}$ | $165.2\text{ TFLOP/s}$ | $209.5\text{ TFLOP/s}$ |

<!--en:b06ec2af-->
| **Cœurs tensoriels `fp8` / `fp4`** | $1{,}979$ / – | $4{,}500$ / $9{,}000$ | $330.4$ / – | $419$ / $1{,}676$ |

<!--en:3e9fbb60-->
| **Point de crête ($I^*$, `bf16`)** | $295\text{ FLOP/B}$ | $281\text{ FLOP/B}$ | $164\text{ FLOP/B}$ | $117\text{ FLOP/B}$ |

<!--en:47d2578c-->
| **Liaison inter-GPU (1 sens)** | NVLink 4 ($450\text{ GB/s}$) | NVLink 5 ($900\text{ GB/s}$) | PCIe 4.0 ($\le 32\text{ GB/s}$) | PCIe 5.0 ($\le 64\text{ GB/s}$) |

<!--en:4b9de433-->
::: {.slide title="Transferts hôte vers GPU : mémoire paginable contre mémoire épinglée"}

<!--en:59dc1eb4-->
[Chemins de données hôte]{.kicker}

<!--en:7fe7216f-->
Les moteurs de copie DMA du GPU ne peuvent diffuser des mini-lots sur PCIe concurremment à l'exécution des SM que si le tampon source réside en RAM hôte verrouillée en pages (**épinglée**) :

<!--en:98d38aee-->
- **Pourquoi la mémoire paginable est plus lente :** le système d'exploitation pouvant évincer des pages paginables à tout moment, le pilote doit d'abord copier les tableaux paginables sur le CPU vers un tampon privé épinglé avant le démarrage du transfert DMA.

<!--en:fdbf2ad1-->
- **Règle système :** maintenir les petits jeux de données en DRAM GPU ; pour les flux continus, allouer les lots hôtes en mémoire épinglée (`pin_memory=True` / `'pinned_host'`) et copier de manière asynchrone (`non_blocking=True`).

<!--en:017b8b3c-->
::: {.slide title="Liaisons inter-GPU : matrices NVLink contre PCIe relayé par l'hôte"}

<!--en:6827c9e1-->
[Topologie multi-GPU]{.kicker}

<!--en:f0aa8e1a-->
- **Absence de NVLink et de PCIe pair-à-pair (P2P) :** comme l'indique `nvidia-smi topo`, chaque octet échangé entre GPU sur la station de référence remonte une liaison PCIe 4.0 $\times 16$, traverse la DRAM hôte et redescend une autre liaison ($\le 23\text{ GB/s}$, près de **$40\times$ plus lent** que les $900\text{ GB/s}$ de NVLink 5).

<!--en:6c670de2-->
- **Effet sur le GPT de 1 milliard de paramètres ($4\text{ GB}$ de gradients `fp32`) :** un transfert de gradients prend $\ge 0.17\text{ s}$ via PCIe relayé par l'hôte, contre $< 5\text{ ms}$ sur NVLink 5.

<!--en:c434f3fb-->
::: {.slide title="Inférence LLM sur le modèle roofline : pré-remplissage contre décodage"}

<!--en:2881e5bb-->
[Analyse des charges]{.kicker}

<!--en:4cb24938-->
Le service d'un modèle de langage autorégressif de $N$ paramètres stockés en `bfloat16` ($2N$ octets) se scinde en deux régimes roofline opposés :

<!--en:b668aa7a-->
- **Borne de décodage mono-flux :** générer un jeton relisant les $2N$ octets de poids plus le cache KV à une intensité $I \approx 1 \ll I^*$, la vitesse de génération est gouvernée strictement par la bande passante mémoire $\beta$ :
  $$\textrm{tokens/s} \;\lesssim\; \frac{\beta}{\textrm{bytes moved per token}} \;=\; \frac{\beta}{2N + \textrm{KV bytes}}$$

<!--en:445aee07-->
- **GPT de 1 milliard de paramètres sur RTX 4090 ($\beta \approx 0.9\text{ TB/s}$, $2N = 2\text{ GB}$) :** aux courtes longueurs de contexte, $\textrm{tokens/s} \lesssim \frac{900\text{ GB/s}}{2\text{ GB}} \approx \mathbf{450\text{ tokens/s}}$.

<!--en:21c5f513-->
::: {.slide title="L'invariant de balayage mémoire de 20 ms et le décodage par lots"}

<!--en:ffecd950-->
[Capacité et temps de balayage]{.kicker}

<!--en:353a2c75-->
- **Invariant universel de balayage de $\sim 20\text{ ms}$ ($C/\beta$) :** lire une fois toute la DRAM d'un GPU prend $18\text{--}24\text{ ms}$, aussi bien sur RTX 4090 et RTX 5090 que sur H100 et B200.

<!--en:ce62d29d-->
- **Plafond sur 1 flux à carte pleine :** tout modèle dense dont les poids saturent la carte décode une séquence unique à $\beta/C \approx \mathbf{42\text{--}56\text{ tokens/s}}$.

<!--en:04c98d60-->
- **Décodage par lots ($B$ flux) :** mutualise chaque lecture des poids entre $B$ jetons ($I \approx B$), multipliant linéairement le débit total jusqu'à $B \approx I^*$.

<!--en:9809da66-->
::: {.slide title="Vérification des acquis : bande passante, formats et décodage"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:394a8301-->
Établir les estimations matérielles suivantes sur la RTX 4090 ($\beta_{\textrm{achieved}} \approx 0.9\text{ TB/s}$, crête `bf16` $P = 165\text{ TFLOP/s}$, crête `fp8` $330\text{ TFLOP/s}$, point de crête $I^* = 164\text{ FLOP/byte}$) :

<!--en:d82f2004-->
1. On passe de `bfloat16` à `fp8` pour (a) un noyau élément par élément à $I = 0.25\text{ FLOP/B}$ et (b) un grand produit matriciel à $I = 1{,}000\text{ FLOP/B}$. Quelle accélération chacun obtient-il, et pourquoi aucun des deux n'atteint-il $4\times$ ?

<!--en:d62d1ae2-->
2. Un modèle de 8 milliards de paramètres en `bfloat16` ($16\text{ GB}$ de poids, cache KV négligé) s'exécute sur la RTX 4090. Quel est le débit maximal en jetons pour **1 flux** ($B = 1$) et sur **64 flux simultanés** ($B = 64$) ?

<!--en:557b98b6-->
**Réponses :**

<!--en:034b037c-->
1. **(a) $2\times$ plus rapide** (limité par la bande passante : divise par deux les octets déplacés) ; **(b) $2\times$ plus rapide** (limité par le calcul : double la crête $P$ des cœurs tensoriels de $165 \to 330\text{ TFLOP/s}$). Aucun ne gagne $4\times$ car un seul plafond est limitant à la fois.

<!--en:811a5b39-->
2. **1 flux ($B = 1$) :** lire $16\text{ GB}$ à $0.9\text{ TB/s}$ prend $17.8\text{ ms/step}$ $\to$ **$\approx 56\text{ tokens/s}$**. **Lot $B = 64$ :** toujours limité par la bande passante ($I \approx 64 < 164$), de sorte que chaque pas dure encore $\sim 17.8\text{ ms}$ $\to$ **$64 \times 56 \approx 3{,}600\text{ tokens/s}$** au total.

<!--en:a5e27904-->
::: {.slide title="Résumé : lois matérielles et ordres de grandeur caractéristiques"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:d1a2ffc6-->
| Principe ou métrique | Règle / formule | RTX 4090 / station | Conséquence système pratique |

<!--en:e4f0c827-->
| **Loi des fils** | $\beta = \textrm{wires} \times \textrm{rate/wire}$ | $1.0\text{ TB/s}$ DRAM contre $23\text{ GB/s}$ PCIe | Chaque saut hors puce réduit fils et bande passante d'un facteur $\sim 10\text{--}40\times$ |

<!--en:f3d02f2e-->
| **Périmètre et énergie** | Calcul $\propto L^2$, E/S $\propto L$ | $1\text{ DRAM read} \approx 500\text{ FLOPs}$ | Les points de crête ($117\text{--}295\text{ FLOP/B}$) montent à chaque génération |

<!--en:140ff3fb-->
| **Accès secteurs et rangées** | $t(n) = \alpha + n/\beta$, secteurs 32 o | Collecte aléatoire $\sim 10\times$ plus lente | Coalescer les lectures mémoire ; brasser sur disque par blocs $\ge 1\text{ MB}$ |

<!--en:4d57db85-->
| **Loi de Little (SM)** | $\textrm{In-flight} = \beta \times \textrm{latency}$ | $\approx 250\text{ KB}$ ($128$ SM) | Les noyaux doivent exposer assez de warps pour masquer les $250\text{ ns}$ de latence DRAM |

<!--en:ebf9d672-->
| **Précision réduite** | $\textrm{Bytes} \div 2$, cœurs tensoriels $P \times 2$ | `tf32` $83\text{ TF/s} \to$ `bf16` $165\text{ TF/s}$ | Accélère à la fois les noyaux limités par la mémoire et par le calcul |

<!--en:33127d6d-->
| **Décodage et balayage** | $\textrm{tok/s} \lesssim \beta / (2N + \textrm{KV})$ | $C/\beta \approx 24\text{ ms}$ ($\sim 42\text{ tok/s}$ plein) | Le décodage mono-flux est limité par la mémoire ; le groupement par lots élève $I \approx B$ |
