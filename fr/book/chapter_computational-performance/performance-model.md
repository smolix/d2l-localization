<!--en:9a8660c5-->
# Le modèle de performance

<!--en:dfdf5910-->
Tous les réseaux que nous avons entraînés jusqu'ici consacrent l'essentiel de leurs opérations arithmétiques à des produits matriciels, et nous avons implicitement supposé qu'un GPU les calculait à une cadence proche de sa crête matérielle. Cette hypothèse est souvent fausse. Sur la RTX 4090 qui exécute les notebooks de ce livre, le produit en bf16 de deux matrices $8192 \times 8192$ tourne à quelques pour cent de la crête matérielle de 165 TFLOP/s, tandis qu'un produit $256 \times 256$ n'en atteint pas même deux pour cent – même opération, même puce, chronométrée dans les règles. Or un pas d'entraînement enchaîne de nombreuses opérations, dont certaines de petite taille. Lorsque la plupart d'entre elles ne tournent qu'à une fraction de la puissance de crête, passer à un GPU plus rapide ou ajouter une seconde carte ne change presque rien, car le temps se perd à attendre plutôt qu'à calculer.

<!--en:9e3c7216-->
Toute opération sur un GPU est limitée par l'une de trois ressources : les unités arithmétiques, la bande passante mémoire qui les alimente, ou le coût fixe côté hôte lié à l'émission de l'opération depuis Python. Deux décomptes sur papier – les FLOP exécutés par l'opération et les octets qu'elle déplace – suffisent à départager les deux premières. En y ajoutant une constante mesurée, le temps hôte $h$ nécessaire pour émettre un appel, nous pouvons également prédire la troisième. Notre méthode tout au long de ce chapitre consiste à compter les FLOP et les octets, prédire la durée, la mesurer, puis expliquer l'écart.

<!--en:cf8ca2bf-->
En PyTorch, nous réglons également la précision des multiplications matricielles float32 sur `'high'` afin que les produits matriciels fp32 exploitent les cœurs tensoriels en mode tf32 :

<!--en:b26d632e-->
Sur les GPU NVIDIA, JAX exécute déjà par défaut les produits matriciels fp32 sur les cœurs tensoriels en mode tf32.

<!--en:621580d5-->
## Intensité arithmétique et modèle roofline

<!--en:a07f3c91-->
Avant le moindre chronométrage, la simple forme des tenseurs d'une opération permet de prédire quelle ressource la limite. Nous avons brièvement employé cette idée à la :numref:`subsec_kv-cache-prefill-decode` pour expliquer pourquoi le pré-remplissage traite les *jetons* (tokens) bien plus vite que le décodage autorégressif ; nous la développons ici dans toute sa généralité.

<!--en:88ee42f5-->
### Compter les FLOP et les octets

<!--en:19d328b3-->
Toute opération tensorielle sollicite un GPU sur deux tableaux : elle exécute de l'arithmétique, comptée en *opérations en virgule flottante* (FLOP, une addition ou une multiplication valant chacune une opération), et elle déplace des octets entre la mémoire principale du GPU et ses processeurs sur puce.

<!--en:789d5633-->
Le GPU dispose d'un budget distinct pour chacun de ces deux postes. La mémoire principale de la RTX 4090 délivre au plus $\beta = 1.008 \times 10^{12}$ octets/s (environ 1 To/s). Sa puissance arithmétique de crête $P$ dépend du format numérique et de l'unité sollicitée : les produits matriciels bf16 sur les cœurs tensoriels atteignent $P = 165 \times 10^{12}$ FLOP/s, tandis que les produits matriciels tf32 et l'arithmétique fp32 standard tournent à la moitié de cette cadence (82,6 TFLOP/s) à la fréquence boost nominale de 2,52 GHz. Cette fréquence annoncée est une valeur nominale : une carte tourne quelques pour cent plus vite ou moins vite selon sa température et sa consommation électrique. Nous considérons donc toute cadence mesurée à moins de 5 % environ de $P$, d'un côté ou de l'autre, comme atteignant le plafond.

<!--en:1c5e19c2-->
Savoir lequel des deux budgets s'épuise le premier dépend de leur rapport, l'*intensité arithmétique*

<!--en:538f18c6-->
Considérons le produit matriciel $\mathbf{X}\mathbf{W}$ avec $\mathbf{X} \in \mathbb{R}^{B \times D}$ et $\mathbf{W} \in \mathbb{R}^{D \times F}$, c'est-à-dire une couche linéaire appliquée à un lot de $B$ lignes. Il effectue $2BDF$ FLOP (une multiplication et une addition par terme de produit scalaire) et, dans le meilleur des cas, lit une fois $\mathbf{X}$ et $\mathbf{W}$ puis écrit une fois la sortie ($BD + DF + BF$ nombres). À raison de $b$ octets par nombre, son intensité vaut

<!--en:cd9c9bfe-->
L'expression intermédiaire montre que c'est la plus petite des dimensions $(B, D, F)$ qui gouverne l'intensité. Lorsque la taille du lot $B$ est très inférieure aux dimensions de la couche, l'intensité croît linéairement avec $B$, car chaque poids extrait de la mémoire est réutilisé sur l'ensemble des $B$ lignes.

<!--en:227bf092-->
Pour un GPT de 1 milliard de paramètres de largeur $D = F = 2048$ en bf16 ($b = 2$), un mini-lot d'entraînement composé de 8 séquences de 1024 jetons comporte $B = 8192$ lignes, ce qui donne $I \approx 910$ FLOP/octet d'après l':eqref:`eq_matmul_intensity` (valeur limitée par la largeur $D$). Lors d'une génération autorégressive sur une séquence unique, $B = 1$ et $I \approx 1$ FLOP/octet. La même couche couvre ainsi près de trois ordres de grandeur d'intensité entre l'entraînement et le décodage. Tout en bas de l'échelle se situe une opération élément par élément telle que $y_i = x_i + 1$, qui n'effectue que 1 FLOP pour $2b$ octets déplacés ($I = 0.25$ FLOP/octet en bf16), quelle que soit la taille du tenseur.

<!--en:acd2838d-->
### Le modèle roofline

<!--en:d862bfcd-->
Le *modèle roofline* :cite:`Williams.Waterman.Patterson.2009` convertit l'intensité en une borne supérieure du débit : une opération ne s'exécute pas plus vite que son plafond de calcul $P$, ni plus vite que la mémoire ne lui fournit ses données à la cadence $I\beta$ :

<!--en:a392fb84-->
En coordonnées log-log, cette borne trace une droite inclinée de bande passante qui rejoint un plafond horizontal de calcul au *point de crête* (ridge point) $I^* = P/\beta$ (:numref:`fig_roofline`). En deçà de $I^*$, une opération est *limitée par la bande passante mémoire* : la mémoire ne parvient pas à alimenter continûment les unités arithmétiques, si bien que tout calcul supplémentaire effectué sur des données déjà présentes sur la puce est gratuit. Au-delà de $I^*$, elle est *limitée par le calcul* : les unités arithmétiques sont saturées, et déplacer moins d'octets ne l'accélère plus. Dans tout ce chapitre, $\beta$ désigne la bande passante de la mémoire principale (DRAM) ; des opérandes assez petits pour tenir dans les 72 Mo du cache L2 sur puce peuvent franchir ce plafond.

<!--en:71c501f1-->
![Courbe roofline de la RTX 4090. Le débit atteignable est le minimum du plafond de calcul $P$ et du produit de l'intensité arithmétique par la bande passante mémoire $\beta$. Les points repèrent les exemples du texte : $x + 1$ en bf16, une couche linéaire de largeur 2048 appliquée à un jeton, et cette même couche appliquée à un mini-lot de 8192 jetons. Le point de crête se situe près de 164 FLOP/octet.](../img/mdl-perf-roofline.svg)

<!--en:eab7f042-->
### Le point de crête

<!--en:e9c96704-->
Pour les produits sur cœurs tensoriels en bf16 sur la RTX 4090, le point de crête vaut $I^* = 165.2 / 1.008 \approx 164$ FLOP/octet ; pour les produits en tf32 ($P = 82.6$ TFLOP/s), il s'établit à $I^* \approx 82$ FLOP/octet. Les GPU modernes de centre de données présentent des points de crête plus élevés encore (autour de 280 à 300 FLOP/octet), car le débit des cœurs tensoriels a progressé plus vite que la bande passante HBM. Seuls les grands produits matriciels franchissent ces seuils ; les opérations élément par élément, les normalisations et le décodage jeton par jeton demeurent tous très en deçà du point de crête.

<!--en:e0804497-->
Pour un produit de matrices carrées en bf16 ($B = D = F = n$), $I = n / 3$, de sorte que le modèle roofline prédit que tout produit tel que $n \gtrsim 500$ est limité par le calcul. Vérifier cette prédiction exige un chronométrage précis sur GPU.

<!--en:dda822cb-->
## Chronométrer du code sur GPU

<!--en:20176669-->
Comme l'émission vers le GPU est asynchrone (:numref:`subsec_async_dispatch`), Python place les noyaux dans une file d'attente et poursuit aussitôt son exécution. Lire une horloge temps réel autour d'un appel de noyau sans synchronisation mesure le temps mis par Python pour mettre le travail en file d'attente, et non le temps mis par le GPU pour l'exécuter. Un chronométrage exact préchauffe le périphérique, synchronise avant de lancer et d'arrêter l'horloge, et calcule une moyenne sur de nombreuses répétitions, comme le fait `d2l.Benchmark`.

<!--en:a16bb7f5-->
### Points de synchronisation

<!--en:47308057-->
Python ne se bloque en attente du GPU que lorsqu'il réclame une valeur résidant sur le périphérique : convertir un tenseur en scalaire Python ou en tableau NumPy, l'afficher, effectuer un branchement conditionnel dessus (`if loss < 0.1:`), ou exécuter une opération dont la forme de sortie dépend des valeurs du tenseur (comme un masquage booléen `x[x > 0]`).

<!--en:92032801-->
Si l'hôte met un temps $h$ pour émettre un pas et le GPU un temps $t_\textrm{dev}$ pour l'exécuter, une boucle non synchronisée recouvre l'émission par l'hôte avec l'exécution sur le périphérique, tandis que lire un scalaire à chaque pas les sérialise et ajoute une latence d'aller-retour entre périphérique et hôte $\sigma$ :

<!--en:725cdca6-->
Nous comparons deux boucles de 1000 pas qui multiplient une matrice $1024 \times 1024$ par elle-même et accumulent la somme sur le GPU : l'une convertit le total courant en `float` Python à chaque pas, tandis que l'autre ne le lit qu'une seule fois à la fin.

<!--en:4a1949db-->
Sans lecture à chaque pas, les trois appels par pas prennent environ 40 µs de temps d'émission hôte (davantage que les quelque 26 µs de travail périphérique en tf32), de sorte que le GPU s'exécute dans le sillage de l'hôte. Lire `float(s)` à chaque pas contraint l'hôte et le périphérique à s'attendre à tour de rôle, ralentissant la boucle d'un facteur d'environ 1,6×.

<!--en:27de2bbf-->
Sans lecture à chaque pas, chaque appel compilé par JIT prend environ 0,1 ms de temps d'émission hôte. Lire `float(s)` à chaque pas ajoute l'aller-retour périphérique-hôte $\sigma$ à chaque itération, rendant la boucle plus de trois fois plus lente.

<!--en:dcc891cf-->
Les boucles d'entraînement doivent par conséquent accumuler les métriques directement sur le périphérique et ne les rapatrier qu'aux intervalles de journalisation.

<!--en:e3edefcc-->
### Un utilitaire de chronométrage

<!--en:78984368-->
Dans toute la suite, nous chronométrons les opérations à l'aide de `d2l.Benchmark`, qui exécute d'abord des appels d'échauffement afin d'absorber la compilation et le chargement des noyaux, puis chronomètre `repeats` appels encadrés par deux barrières de synchronisation du périphérique. À titre de première vérification, un produit bf16 de taille $4096 \times 4096$ présente une intensité $I \approx 1365$ FLOP/octet, bien au-dessus du point de crête, si bien que le modèle roofline prédit une durée $2 \cdot 4096^3 / P \approx 0.83$ ms.

<!--en:2ac18b01-->
La durée mesurée se situe à moins de 10 % environ de la prédiction de 0,83 ms.

<!--en:6423eb8e-->
## Trois régimes

<!--en:b317d80d-->
Le temps réel d'exécution d'un programme sur GPU se répartit entre les noyaux limités par le calcul, les noyaux limités par la bande passante mémoire et les creux d'inactivité durant lesquels le périphérique attend l'hôte :cite:`He.2022`. Trois expériences isolent chacun de ces régimes.

<!--en:8bfe044d-->
### Le plafond de bande passante et le plafond de calcul

<!--en:9a4cd0d8-->
Multiplions d'abord une matrice d'activations de $B$ lignes par une matrice de poids bf16 de taille $d \times d$ avec $d = 16{,}384$ (512 Mio). D'après l':eqref:`eq_matmul_intensity`, son intensité vaut approximativement $B$ et franchit le point de crête vers $B = 164$. Sous le point de crête, chaque appel doit lire en flux continu les 512 Mio de poids (environ 0,53 ms à 1,008 To/s) quel que soit $B$ ; au-dessus du point de crête, les $2Bd^2$ FLOP gouvernent la durée, qui croît linéairement avec $B$ (0,83 ms à $B = 256$, 3,32 ms à $B = 1024$).

<!--en:a912d1a0-->
Une seule et même matrice de poids touche ainsi les deux plafonds : de $B = 1$ à $B = 128$, la durée demeure plate aux alentours de 0,6 ms malgré $128\times$ plus d'opérations arithmétiques, puis à partir de $B = 256$ elle croît linéairement avec $B$ le long du plafond de calcul. Traiter 1024 jetons d'un seul coup exécute $1{,}024\times$ le volume arithmétique du traitement de 1 jeton en moins de $6\times$ son temps.

<!--en:8b8c8f75-->
### Opérations élément par élément

<!--en:9f21b610-->
Restons ensuite très en deçà du point de crête et faisons varier la quantité de calcul par élément sur un tenseur fp32 de taille $8192 \times 8192$ (256 Mio) : addition, multiplication, sinus et sigmoïde. Chacune de ces opérations lit 256 Mio et réécrit 256 Mio (512 Mio au total, soit 0,53 ms à 1,008 To/s).

<!--en:5e2a1a99-->
Toutes les quatre prennent environ 0,6 ms, atteignant une bande passante mémoire effective d'environ 0,9 To/s : comme c'est le trafic mémoire qui fixe la durée, l'arithmétique transcendante (`sin`, `sigmoid`) ne coûte pas plus de temps qu'une simple addition `x + 1`.

<!--en:50f8c537-->
En mode immédiat, enchaîner des opérations élément par élément cumule ce trafic mémoire. L'approximation par tangente hyperbolique de GELU ci-dessous (`gelu_ish`) enchaîne 8 opérations élément par élément. Six opérations unaires lisent et écrivent chacune un tenseur (12 tenseurs), et deux opérations binaires (`x + 0.04 * x**3` ainsi que la multiplication finale par `0.5 * x`) lisent chacune deux tenseurs et en écrivent un (6 tenseurs), déplaçant au total 18 tenseurs de 256 Mio – soit $9\times$ le volume d'octets d'une simple addition.

<!--en:a6250733-->
Comme prédit, la chaîne non fusionnée prend $8\times$ à $9\times$ plus de temps que `x + 1`. La *fusion de noyaux* (:numref:`sec_compilation`) regroupe toute la chaîne en un unique noyau qui ne lit `x` qu'une seule fois et n'écrit la sortie qu'une seule fois.

<!--en:ebaa1b9d-->
### Produits matriciels selon la taille

<!--en:656764b8-->
Un produit de matrices carrées en bf16 rejoint-il le plafond de calcul dès que $I = n / 3$ franchit 164 aux environs de $n = 500$ ? Balayons $n$ de 256 à 8192.

<!--en:79ab6795-->
Nous traçons les TFLOP/s atteints en fonction de l'intensité arithmétique $n / 3$, en regard de la borne roofline de l':eqref:`eq_roofline`.

<!--en:04a31947-->
Afficher la latence exacte par appel `t` (en microsecondes) ainsi que le débit `tf` pour chaque taille de matrice `n` met clairement en évidence le plancher temporel constant aux petites valeurs de $n$ :

<!--en:93d5fcbf-->
À $n = 4096$ et $8192$, le produit tourne au plafond de 165 TFLOP/s, aux 5 % de variation d'horloge près. Aux petites tailles, en revanche, les points demeurent très en dessous de la courbe roofline et montent avec une pente log-log égale à 3 – signature caractéristique d'un temps constant par appel alors que le volume de calcul croît en $n^3$. De $n = 256$ à $1024$, le travail est multiplié par $64\times$, mais la durée par appel varie de moins d'un facteur $2\times$.

<!--en:0e0869a9-->
Pour déterminer si ce temps constant est consommé sur l'hôte ou sur le périphérique, nous chronométrons un produit $256 \times 256$ aux côtés de `x + 1` à la même forme, et utilisons l'utilitaire de profilage `d2l.kernel_times` (que nous construisons plus bas à la :numref:`subsec_perf-profiler`) afin de mesurer pendant combien de temps le GPU lui-même travaille à chaque appel.

<!--en:21a340a2-->
Dans les deux cas, le GPU ne travaille que quelques microsecondes ; tout le reste correspond au temps d'émission par l'hôte $h$ (Python, framework et pilote). Pour une multiplication matricielle $256 \times 256$, la partie la plus coûteuse de l'opération est la ligne de Python qui la demande. Lorsque les appels sont mis en file coup sur coup, l'hôte et le périphérique se recouvrent et chaque appel prend un temps $\max(h, 2n^3/P)$. Aux petites valeurs de $n$, le périphérique a terminé avant même que l'hôte n'émette l'appel suivant, plaçant le programme dans le régime *limité par le lancement* (overhead-bound). Le coude où le calcul dépasse enfin l'émission hôte se situe vers $n \approx (hP/2)^{1/3}$.

<!--en:6286e9f8-->
Avec $h \approx 13$ µs, ce coude se situe aux alentours de $n = 1{,}000$.

<!--en:df6dc6e8-->
L'émission d'une opération isolée prend $h \approx 50\text{--}100$ µs (coût payé une seule fois pour tout un pas d'entraînement compilé par JIT), ce qui place le coude vers $n = 1{,}600\text{--}2{,}000$.

<!--en:0d6e17db-->
La réunion de ces trois planchers fournit notre borne temporelle fondamentale pour une opération unique émise vers le GPU :

<!--en:91a6772b-->
Avec $h = 10$ µs, toute opération exécutant moins de $hP \approx 1.6 \times 10^9$ FLOP et déplaçant moins de $h\beta \approx 10$ Mo ne dure que le temps de son propre lancement. Qui plus est, le coude $n \approx (hP/2)^{1/3}$ croît avec $P$ : des GPU plus rapides exigent des opérations plus vastes pour ne pas tomber dans le régime limité par le lancement.

<!--en:bd6f952d-->
### Diagnostic et remèdes

<!--en:f92155c2-->
Dans un pas d'entraînement complet, les trois régimes coexistent, et la part dominante donne son nom au régime global du pas (:numref:`fig_regimes`). Le :numref:`tab_perf_regimes` résume le symptôme et les remèdes classiques associés à chaque régime.

<!--en:147facc7-->
![Schéma des trois régimes. La répartition du temps d'un pas entre les noyaux limités par le calcul, les noyaux limités par la bande passante mémoire et les temps morts détermine quel remède s'applique ; chaque barre indique une action typique.](../img/mdl-perf-regimes.svg)

<!--en:1ae3d8f8-->
:Symptômes et remèdes standards des trois régimes de performance.

<!--en:e3bb30ac-->
| régime | symptôme | remède standard |

<!--en:f7a75e80-->
| limité par le calcul | périphérique actif ; intensité au-dessus du point de crête ; durée proportionnelle aux FLOP | moins d'opérations arithmétiques ; format doté de cœurs tensoriels plus rapides ; davantage de périphériques |

<!--en:eba49ef1-->
| limité par la bande passante | périphérique actif ; intensité sous le point de crête ; durée proportionnelle aux octets déplacés | lot plus grand (élevant l'intensité des produits) ; format plus étroit ; fusion ; recalcul au lieu du stockage ; algorithmes réutilisant les données sur puce |

<!--en:b7d24a65-->
| limité par le lancement | périphérique inactif entre les noyaux ; durée par appel indépendante de la taille | lot plus grand (moins d'appels par exemple) ; capture du programme complet et rejeu sans Python |

<!--en:fd55bd6d-->
## Profiler un pas d'entraînement

<!--en:f0375286-->
Un *profileur* relève la durée de chaque noyau GPU afin de confronter le temps d'activité effectif du périphérique au temps réel et de ventiler ce temps par catégorie de noyau. Avant de lancer le profileur, prédisons la durée d'un pas de SGD d'un MLP ($4096 \to 4096 \to 4096 \to 10$) sur un mini-lot de 1024 exemples en fp32 avec produits matriciels tf32 ($P = 82.6$ TFLOP/s).

<!--en:c6a296af-->
### Prédire la durée du pas

<!--en:38133422-->
Chacune des deux couches $4096 \times 4096$ exécute $2 \cdot 1024 \cdot 4096^2 \approx 3.44 \times 10^{10}$ FLOP par produit lors de la passe avant. Un pas d'entraînement comporte cinq produits de ce type (deux à l'aller, deux pour les gradients des poids et un pour le gradient par rapport à l'entrée de la seconde couche cachée). À une intensité $I \approx 340$ FLOP/octet (bien au-dessus du point de crête tf32 égal à 82), chaque produit prend $3.44 \times 10^{10} / (82.6 \times 10^{12}) \approx 0.42$ ms. La mise à jour de la SGD lit chacun des 33,6 millions de poids fp32 ainsi que son gradient et réécrit le nouveau poids ($12 \times 33.6 \times 10^6 \approx 0.40$ Go), ce qui prend environ 0,40 ms à 1 To/s. En négligeant la petite couche finale et les fonctions ReLU, le pas devrait durer

<!--en:4aa48a5d-->
`kernel_times` exécute une fonction `steps` fois sous le contrôle du profileur du framework et renvoie la durée moyenne en millisecondes sur le périphérique par appel pour chaque noyau lancé.

<!--en:670d6498-->
Le profileur du framework peut également exporter une trace chronologique consultable sur <https://ui.perfetto.dev>.

<!--en:33c9ecc7-->
`prof.export_chrome_trace` enregistre la trace du profil recueilli dans `kernel_times`.

<!--en:ba509a88-->
`jax.profiler.trace` enregistre la trace dans le répertoire cible qui lui est indiqué.

<!--en:161ec600-->
### Lire le profil

<!--en:35a8955c-->
`show_profile` compare le temps d'activité du périphérique au temps réel du pas, calcule la part consacrée aux noyaux de produits matriciels et dresse la liste des noyaux les plus coûteux.

<!--en:8c644e58-->
Appliquons maintenant `show_profile` aux relevés de noyaux du pas de notre MLP à trois couches (`kernel_times(step)`) et comparons le temps d'activité du périphérique à la durée réelle mesurée `1000 * wall` :

<!--en:46de3966-->
La durée mesurée du pas s'approche à environ 10 % de la prédiction de 2,5 ms, le GPU restant occupé pendant la quasi-totalité du pas. Les produits matriciels (noyaux *gemm*) représentent plus des trois quarts du temps périphérique.

<!--en:24b833bb-->
Les trois lignes `gemm` agrègent les cinq grands produits matriciels, tandis que `multi_tensor_apply_kernel` correspond à la mise à jour groupée de la SGD, conforme aux 0,4 ms prédits.

<!--en:39fb1ca7-->
Remarquons qu'une mise à jour d'optimiseur non fusionnée prend un temps fixe indépendant de la taille du lot : pour une taille du lot de 128, les cinq produits tombent à environ 0,07 ms chacun (ils deviennent limités par la bande passante mémoire), rendant la mise à jour de 0,4 ms plus longue que les cinq produits réunis.

<!--en:844ba5af-->
XLA fusionne la mise à jour de la SGD directement au sein des produits calculant les gradients des poids (`gemm_fusion_dot`), en retranchant le gradient mis à l'échelle avant d'écrire le poids mis à jour, de sorte que le gradient n'effectue aucun aller-retour séparé en mémoire.

<!--en:30ac03ff-->
## Résumé

<!--en:61a21e71-->
Une opération sur GPU est bornée inférieurement par $t \gtrsim \max(h,\, \textrm{FLOPs}/P,\, \textrm{bytes}/\beta)$, où $h$ est le surcoût d'émission côté hôte, $P$ le débit arithmétique de crête et $\beta$ la bande passante mémoire. L'intensité arithmétique $I = \textrm{FLOPs}/\textrm{bytes}$ compare ces deux derniers termes : en deçà du point de crête $I^* = P/\beta$ (environ 164 FLOP/octet en bf16 sur la RTX 4090), une opération est limitée par la bande passante mémoire ; au-delà, elle est limitée par le calcul. Pour une couche linéaire, l'intensité croît avec la taille du lot, passant d'environ 1 FLOP/octet lors du décodage d'un jeton unique à plusieurs centaines de FLOP/octet à l'entraînement. Un chronométrage rigoureux impose de synchroniser le périphérique à l'extérieur des boucles et de procéder à un échauffement préalable (`d2l.Benchmark`), tandis que `d2l.kernel_times` et `d2l.show_profile` permettent de confronter les prédictions analytiques aux mesures noyau par noyau.

<!--en:2294243a-->
## Exercices

<!--en:681f09d4-->
1. **La plus petite dimension.** L'expression exacte de l'intensité du produit $\mathbf{X}\mathbf{W}$ dans l':eqref:`eq_matmul_intensity`, avant l'approximation $B \ll D, F$, vaut pour toutes les formes de matrices. Posons $m = \min(B, D, F)$.
    1. Montrez que l'intensité est comprise entre $2m/(3b)$ et $2m/b$. Déduisez-en qu'en bf16, sur un GPU dont le point de crête vaut 164 FLOP/octet, tout produit matriciel présentant une dimension inférieure à 164 est limité par la bande passante mémoire dans le modèle roofline.
    1. Appliquez cet encadrement à trois produits en bf16 : la couche finale du MLP de la :numref:`subsec_perf-profiler` ($4096 \to 10$ sur un lot de 4096) ; les scores d'attention $\mathbf{Q}\mathbf{K}^\top$ d'une tête avec $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{T \times 64}$ ; et une convolution $1 \times 1$ (:numref:`subsec_1x1`) allant de 64 à 64 canaux sur un lot de 128 images de $32 \times 32$ pixels. Quelles dimensions devraient croître dans chaque cas pour rejoindre le point de crête ?
    1. Une couche d'attention multi-têtes calcule les scores de toutes ses têtes en un seul noyau par lots. Le fait de regrouper les têtes modifie-t-il l'intensité arithmétique du calcul des scores ?

<!--en:68357fd0-->
2. [code] **Taille du lot et point de crête.** Considérez le produit $\mathbf{X}\mathbf{W}$ avec $\mathbf{X} \in \mathbb{R}^{B \times 8192}$ et $\mathbf{W} \in \mathbb{R}^{8192 \times 8192}$ en bf16.
    1. À l'aide de l'expression exacte de l':eqref:`eq_matmul_intensity`, déterminez la taille du lot à laquelle ce produit atteint le point de crête de votre GPU, et comparez-la à l'approximation valable aux petits $B$.
    1. Prédisez à partir de l':eqref:`eq_perf-time` la durée du produit pour $B = 1$ et $B = 64$ séquences décodées simultanément, mesurez les deux durées avec `d2l.Benchmark` et déterminez jusqu'à quelle taille du lot servir davantage de séquences ne coûte presque aucun temps supplémentaire par pas.

<!--en:08624ba7-->
3. [code] **Barrières cachées.** Chacune des lignes suivantes s'exécute une fois par pas d'une boucle d'entraînement, où `x` et `g` sont des tenseurs sur GPU et `c` un flottant Python : `x[x > 0].sum()`, `print(x.shape)`, `x.argmax()`, `if g.norm() > c: g *= c / g.norm()`, et `x * torch.tensor(0.5, device=x.device)`.
    1. Déterminez quelles lignes obligent l'hôte à attendre le périphérique, en justifiant chaque réponse.
    1. Réécrivez chaque ligne synchronisante de façon à calculer le même résultat sans barrière côté hôte.
    1. Vérifiez vos réponses à l'aide de `torch.cuda.set_sync_debug_mode('warn')`.

<!--en:229fb9ef-->
3. [code] **Barrières cachées.** Chacune des lignes suivantes s'exécute une fois par pas d'une boucle d'entraînement, où `x` et `g` sont des tableaux sur GPU et `c` un flottant Python : `x[x > 0].sum()`, `print(x.shape)`, `jnp.argmax(x)`, `if jnp.linalg.norm(g) > c: g = g * c / jnp.linalg.norm(g)`, et `x * jnp.asarray(0.5)`.
    1. Déterminez quelles lignes obligent l'hôte à attendre le périphérique, en justifiant chaque réponse.
    1. Réécrivez chaque ligne synchronisante de façon à calculer le même résultat sans barrière côté hôte.
    1. Vérifiez vos réponses à l'intérieur d'un bloc `with jax.transfer_guard_device_to_host('disallow'):`.

<!--en:a344c0b2-->
4. **Diagnostic à partir des durées.** Supposons que `d2l.Benchmark` rapporte les durées par appel suivantes pour quatre opérations bf16 sur la RTX 4090 ($P = 165$ TFLOP/s, $\beta = 1.008$ To/s) : l'opération A multiplie deux matrices $8192 \times 8192$ en 7,4 ms ; l'opération B applique un softmax par ligne à une matrice $8192 \times 8192$ en 0,30 ms (environ 5 FLOP/élément, une lecture et une écriture) ; l'opération C multiplie deux matrices $256 \times 256$ en 10 µs ; l'opération D multiplie deux matrices $1536 \times 1536$ en 0,10 ms.
    1. Pour chaque opération, calculez son intensité arithmétique ainsi que les fractions de $P$ et de $\beta$ qu'elle atteint. Classez chaque opération selon la position de son intensité par rapport au point de crête, puis selon le plafond dont elle s'approche. Dans quel cas ces deux classements divergent-ils ?
    1. Pour chaque opération éloignée des deux plafonds, distinguez l'effet de la latence d'émission hôte $h$ de celui d'un nombre insuffisant de tuiles de blocs de fils pour occuper tous les multiprocesseurs de flux, et décrivez ce que montrerait la frise chronologique d'un profileur dans chacun des deux cas.

<!--en:cfefce55-->
5. [code] **Modèle en pipeline de l'émission.** ● Modélisez un appel GPU par trois durées : le temps de mise en file par l'hôte $h$, le temps d'exécution sur le périphérique $t_\textrm{dev}$ et la latence de la barrière finale $\sigma$.
    1. Montrez que $R$ appels mis en file coup sur coup suivis d'une barrière unique durent $R \max(h, t_\textrm{dev}) + \min(h, t_\textrm{dev}) + \sigma$. Que renvoie `d2l.Benchmark` lorsque $t_\textrm{dev} < h$ ?
    1. Pour les boucles de la :numref:`subsec_perf-measuring`, établissez le rapport de durée entre la boucle avec lecture à chaque pas et la boucle avec lecture unique en fonction de $h$, $t_\textrm{dev}$ et $\sigma$.
    1. Exécutez les deux boucles pour des côtés de matrices $256, 512, 1024, 2048, 4096$, estimez $h$, $\sigma$ et $t_\textrm{dev}$, et déterminez au-delà de quel temps périphérique par pas la lecture d'un scalaire à chaque itération coûte moins de 10 %.

<!--en:be94d524-->
6. [code] **Tuiles et vagues.** ● Un GPU se compose de $n_\textrm{SM}$ multiprocesseurs de flux ($n_\textrm{SM} = 128$ sur la RTX 4090). Supposons qu'un noyau de produit matriciel découpe une sortie de taille $n \times n$ en tuiles de $128 \times 128$, que chaque SM calcule une tuile à la fois à la cadence $P / n_\textrm{SM}$ et que les tuiles s'exécutent par vagues d'au plus $n_\textrm{SM}$ tuiles.
    1. Établissez la fraction du débit de crête autorisée par ce modèle en fonction de $n$ et de $n_\textrm{SM}$, puis comparez-la aux mesures de votre balayage de la :numref:`subsec_perf-sweep`.
    1. Prédisez puis mesurez la fraction de la crête atteinte pour $n = 2048, 2176, 2304,
       2432, 2560$ (multiples consécutifs de 128), et expliquez où les mesures s'écartent de ce modèle simple par vagues.
    1. Décrivez deux procédés permettant à un noyau de subdiviser un produit de taille $n = 512$ en un plus grand nombre d'unités de travail afin que tous les SM participent, et précisez le surcoût introduit par chacun.

<!--en:30a6603f-->
[Discussions](https://d2l.discourse.group/t/36787)

<!--en:55c4c1bd-->
Le modèle roofline : régimes de calcul, de bande passante et de lancement<br>**intensité arithmétique · borne roofline · point de crête · chronométrage asynchrone · profilage des noyaux**

<!--en:a0f57dd4-->
::: {.slide title="Pourquoi les produits matriciels tournent-ils à 2 % ou à 100 % de la crête ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:45eea63b-->
- **Grand produit carré ($8192 \times 8192$) :** soutient près de $100\%$ de la crête `bfloat16` de $165.2\text{ TFLOP/s}$ de la RTX 4090.

<!--en:d376f65f-->
- **Petit produit carré ($256 \times 256$) :** atteint **moins de $2\%$ de la crête** – soit un taux d'utilisation plus de $50\times$ inférieur sur la même primitive.

<!--en:43afe09e-->
- **Enjeu pratique :** un GPU plus rapide ou une seconde carte n'aide que si l'on sait si **le calcul ($P$)**, **la bande passante mémoire ($\beta$)** ou **l'émission hôte ($h$)** bride le pas.

<!--en:1a7692d0-->
::: {.slide title="Compter les FLOP, les octets et l'intensité arithmétique"}

<!--en:de2b3858-->
[Intensité arithmétique]{.kicker}

<!--en:38e385eb-->
- **L'écart matériel :** transférer $1\text{ B}$ depuis la DRAM prend $1/\beta \approx 1\text{ ps}$, laps de temps durant lequel les cœurs tensoriels peuvent exécuter $P/\beta \approx 164\text{ FLOPs}$.

<!--en:0e1eaa35-->
- **Référence élément par élément ($y_i = x_i + 1$) :** effectue $1\text{ FLOP}$ par élément tout en lisant $2\text{ B}$ et en écrivant $2\text{ B}$ en `bf16`, d'où $I = 0.25\text{ FLOP/B}$ à toute taille.

<!--en:20fbc4d8-->
::: {.slide title="Intensité arithmétique du produit matriciel d'une couche linéaire"}

<!--en:d03bbf68-->
[Multiplication matricielle]{.kicker}

<!--en:55680adb-->
- **La plus petite dimension gouverne :** le minimum entre le nombre de jetons du lot $B$, la largeur d'entrée $D$ et la largeur de sortie $F$ bride la réutilisation des données.

<!--en:3e19d291-->
- **Réutilisation des poids sur le lot :** lorsque $B \ll D, F$, la lecture de $\mathbf{W}$ ($bDF$ octets) domine le trafic DRAM, et chaque poids est réutilisé sur les $B$ lignes du lot.

<!--en:25f52557-->
::: {.slide title="Une même couche de GPT balaye un facteur 1000 en intensité"}

<!--en:6644cf3b-->
[Entraînement contre décodage]{.kicker}

<!--en:21d67f0d-->
- **Décodage d'un jeton unique ($B = 1$) :** lit en flux $8.4\text{ MB}$ de poids pour un usage unique ($I \approx 1.0\text{ FLOP/B}$, fortement limité par la bande passante).

<!--en:288741ad-->
- **Décodage groupé ($B = 64$) :** réutilise les poids sur $64$ flux ($I \approx 60\text{ FLOP/B}$), multipliant le débit par $\sim 60\times$ pour la même durée de pas.

<!--en:607f77ec-->
- **Entraînement ($B = 8{,}192$) :** la largeur de couche $D = 2048$ devient la plus petite dimension ($I \approx 910 \gg I^* = 164$), saturant les cœurs tensoriels.

<!--en:55d8f406-->
::: {.slide title="La borne roofline et le point de crête"}

<!--en:eacee862-->
[Le modèle roofline]{.kicker}

<!--en:119ec426-->
- Une opération d'intensité arithmétique $I$ ne s'exécute pas plus vite que la mémoire ne livre les opérandes ($I\beta$) ni plus vite que les unités de calcul n'exécutent l'arithmétique ($P$) :
  $$\textrm{Throughput} \;\leq\; \min(P,\; I \beta)$$

<!--en:8bb7fee2-->
- **Sous le point de crête ($I < I^*$) :** le noyau est **limité par la bande passante** ; les unités de calcul attendent la DRAM, donc fusionner des opérations supplémentaires sur les registres déjà chargés est quasi gratuit.

<!--en:f3d74edc-->
- **Au-dessus du point de crête ($I > I^*$) :** le noyau est **limité par le calcul** ; les unités arithmétiques saturent, et seuls des formats plus rapides ou moins de FLOP aident.

<!--en:a5c4d808-->
::: {.slide title="Point de crête sur la RTX 4090 : 164 FLOP/octet en bf16"}

<!--en:f6875d79-->
[Seuils matériels]{.kicker}

<!--en:60d2d297-->
Le **point de crête** $I^* = P/\beta$ est l'intensité arithmétique minimale requise pour atteindre le débit de calcul maximal :

<!--en:dd156e83-->
- **Les accélérateurs de centre de données ont un point de crête encore plus haut :** sur un H100 ($P = 989\text{ TFLOP/s}$, $\beta = 3.35\text{ TB/s}$), $I^* \approx 295\text{ FLOP/byte}$, car les FLOP/s des cœurs tensoriels ont crû plus vite que la bande passante HBM.

<!--en:7e57fa08-->
- **Produit de matrices carrées ($B = D = F = n$ en `bf16`) :** puisque $I = \frac{2n^3}{2(3n^2)} = \frac{n}{3}$, le modèle roofline prédit que les produits carrés deviennent limités par le calcul dès que $n \gtrsim 3 I^* \approx 500$.

<!--en:5ff51373-->
- **Réserve liée au cache :** ici $\beta$ désigne la bande passante DRAM hors puce ; de petits opérandes tenant dans les $72\text{ MB}$ du cache L2 sur puce peuvent dépasser ce plafond DRAM.

<!--en:bb9e2b45-->
::: {.slide title="Émission asynchrone et piège du chronométrage sur GPU"}

<!--en:1dd824ef-->
[Chronométrage rigoureux]{.kicker}

<!--en:d1b9b025-->
- **Exécution asynchrone :** Python place les descripteurs de noyaux dans la file du pilote GPU et passe immédiatement à l'instruction suivante pendant que le GPU travaille en arrière-plan.

<!--en:3352965d-->
- **Pourquoi un chronomètre naïf ment :** démarrer et arrêter `time.perf_counter()` autour d'un appel de noyau non synchronisé ne mesure que le temps de mise en file CPU $h$ ($\sim 10\,\mu\text{s}$), et non le temps d'exécution GPU $t_{\textrm{dev}}$.

<!--en:fd25c35b-->
::: {.slide title="Les barrières cachées hôte-périphérique sérialisent l'exécution"}

<!--en:c3c23369-->
[Risques de synchronisation]{.kicker}

<!--en:bbf5afdb-->
Lorsque Python réclame la valeur d'un tenseur résidant sur le GPU, l'hôte se bloque jusqu'à la fin de tous les noyaux en file d'attente, ajoutant une latence de transfert $\sigma$ et brisant le recouvrement hôte-périphérique :

<!--en:d1756fd0-->
**Barrières cachées dans les boucles d'entraînement :** `float(loss)`, `loss.item()`, `print(x)`, branchements hôtes `if loss < 0.1:` et formes dépendant des données (`x[x > 0]`). Toujours accumuler les métriques sur le GPU et ne synchroniser qu'aux intervalles de journalisation.

<!--en:5e830498-->
::: {.slide title="Chronométrer correctement avec échauffement et barrières"}

<!--en:40595b68-->
[Discipline de mesure]{.kicker}

<!--en:25919570-->
- `d2l.Benchmark` exécute d'abord des **itérations d'échauffement** pour absorber la compilation JIT, l'initialisation de cuBLAS et le chargement des noyaux.

<!--en:9ce867ea-->
- Il place ensuite des **barrières explicites du périphérique** juste avant de lancer et juste avant d'arrêter l'horloge sur `repeats` appels.

<!--en:7019f73f-->
- **Vérification (produit `bf16` $4096 \times 4096$) :** intensité $I = 4096/3 \approx 1365 \gg 164$, si bien que la courbe roofline prédit $2 \cdot 4096^3 / P \approx 0.83\text{ ms}$, en accord avec la mesure à $\sim 10\%$ près.

<!--en:a49884c2-->
::: {.slide title="Franchir le point de crête : une même matrice touche les deux plafonds"}

<!--en:d1125891-->
[Plafond mémoire contre plafond calcul]{.kicker}

<!--en:3ce085b6-->
Multiplier $B$ lignes d'activations par une matrice de poids `bfloat16` de taille $16384 \times 16384$ ($512\text{ MiB}$) donne une intensité $I \approx B$, qui franchit le point de crête $I^* = 164$ entre $B = 128$ et $B = 256$ :

<!--en:622ad622-->
De $B = 1$ à $B = 128$, le temps d'exécution reste plat vers $0.6\text{ ms}$ (durée de lecture en flux de $512\text{ MiB}$ à $\sim 0.9\text{ TB/s}$) malgré $128\times$ plus de calcul ; au-dessus de $B = 256$, la durée croît linéairement avec $B$ le long du plafond de calcul.

<!--en:8ace8f34-->
::: {.slide title="Les noyaux élément par élément tournent au plafond de bande passante"}

<!--en:1210151a-->
[Régime limité par la mémoire]{.kicker}

<!--en:a878f070-->
Sur une matrice `float32` de taille $8192 \times 8192$ ($256\text{ MiB}$), les opérations unaires (`x + 1`, `x * 1.5`, `sin(x)`, `sigmoid(x)`) lisent chacune $256\text{ MiB}$ et écrivent $256\text{ MiB}$ ($512\text{ MiB}$ au total, soit $0.53\text{ ms}$ à $1.008\text{ TB/s}$) :

<!--en:3011fd20-->
- **L'arithmétique est gratuite sous le plafond de bande passante :** comme $I \le 1 \ll 82\text{ FLOP/byte}$, les fonctions transcendantes (`sin`, `sigmoid`) prennent exactement les mêmes $\sim 0.6\text{ ms}$ ($\sim 0.9\text{ TB/s}$) qu'une simple addition.

<!--en:752373a8-->
::: {.slide title="En mode immédiat, les chaînes élément par élément multiplient le trafic"}

<!--en:fbe7a6e9-->
[Chaînes non fusionnées]{.kicker}

<!--en:eaeac70e-->
En mode immédiat, chacune des 8 opérations de l'approximation GELU `gelu_ish` lance un noyau distinct qui lit ses entrées en DRAM et réécrit sa sortie en DRAM :

<!--en:c512ce43-->
Six opérations unaires déplacent $6 \times 2 = 12$ tenseurs et deux opérations binaires déplacent $2 \times 3 = 6$ tenseurs ($18$ transferts de tableaux contre $2$ pour `x + 1`), rendant la chaîne immédiate **$8\text{--}9\times$ plus lente** tant qu'un compilateur ne la fusionne pas en un seul noyau (§{sec_compilation}).

<!--en:e07742ae-->
::: {.slide title="Les petits produits matriciels tombent loin sous la courbe roofline"}

<!--en:a570da7c-->
[Balayage des tailles]{.kicker}

<!--en:0ca3d57e-->
- Balayer des produits carrés `bfloat16` de $n = 256$ à $8192$ permet de tester si la saturation du calcul débute bien au seuil théorique $n \approx 500$ ($I = n/3 = 164$).

<!--en:da8ed78c-->
- À $n = 4096$ et $8192$, le débit mesuré rejoint le plafond de $165\text{ TFLOP/s}$.

<!--en:15b862de-->
- Aux petites valeurs de $n$, en revanche, le débit chute bien sous la courbe roofline et progresse selon une **pente log-log égale à $3$** – signature d'une durée constante par appel pendant que les FLOP croissent en $2n^3$.

<!--en:baeee84b-->
::: {.slide title="La latence de lancement par l'hôte domine les petites opérations"}

<!--en:64caa0c3-->
[Régime limité par le lancement]{.kicker}

<!--en:9f5664f3-->
Comparer le temps réel par appel (`d2l.Benchmark`) au temps d'exécution effectif des noyaux GPU (`d2l.kernel_times`) sur un tenseur `bfloat16` $256 \times 256$ révèle où passe ce temps constant :

<!--en:9784eace-->
Le GPU termine l'une ou l'autre opération en $1\text{--}4\,\mu\text{s}$ ; les $10\text{--}100\,\mu\text{s}$ restants correspondent à la **latence de lancement par l'hôte $h$** (interpréteur Python, répartiteur du framework et pilote CUDA). Pour un produit $256 \times 256$, la partie la plus coûteuse est la ligne Python qui l'invoque.

<!--en:bb99d80f-->
::: {.slide title="La borne temporelle à trois planchers et le coude de bascule" only="pytorch"}

<!--en:2fc8e397-->
[Modèle temporel unifié]{.kicker}

<!--en:67141a66-->
- **Le plancher dominant nomme le régime :** limité par le lancement ($h$), par le calcul ($\textrm{FLOPs}/P$) ou par la bande passante ($\textrm{bytes}/\beta$).

<!--en:3cab3273-->
- **Coude de lancement ($n^* \approx (hP/2)^{1/3}$) :** le calcul d'un produit matriciel carré dépasse l'émission hôte vers $n^* \approx 1{,}000$ ($h \approx 13\,\mu\text{s}$ par opération).

<!--en:12741b2c-->
- **Un GPU plus rapide exige des matrices plus larges :** un GPU $14\times$ plus rapide relève $n^*$ d'un facteur $14^{1/3} \approx 2.4\times$.

<!--en:c08eec94-->
::: {.slide title="La borne temporelle à trois planchers et le coude de bascule" only="jax"}

<!--en:2fc8e397-2-->
[Modèle temporel unifié]{.kicker}

<!--en:67141a66-2-->
- **Le plancher dominant nomme le régime :** limité par le lancement ($h$), par le calcul ($\textrm{FLOPs}/P$) ou par la bande passante ($\textrm{bytes}/\beta$).

<!--en:9f5d1c60-->
- **Coude de lancement ($n^* \approx (hP/2)^{1/3}$) :** le calcul d'un produit matriciel carré dépasse l'émission hôte vers $n^* \approx 1{,}800$ pour un appel isolé ($h \approx 70\,\mu\text{s}$).

<!--en:12741b2c-2-->
- **Un GPU plus rapide exige des matrices plus larges :** un GPU $14\times$ plus rapide relève $n^*$ d'un facteur $14^{1/3} \approx 2.4\times$.

<!--en:dbb1d5dd-->
::: {.slide title="Diagnostiquer et corriger les trois régimes de performance"}

<!--en:3b07d39f-->
[Diagnostic et remèdes]{.kicker}

<!--en:2e67c36c-->
| Régime | Symptôme au profileur et au chronomètre | Remèdes systèmes standards |

<!--en:5620b02e-->
| **Limité par le calcul** | GPU actif $\approx 100\%$ ; $I > I^*$ ; temps $\propto \textrm{FLOPs}$ | Précision réduite (`bf16`/`fp8`), moins de FLOP, davantage de GPU |

<!--en:c7a9d01d-->
| **Limité par la mémoire** | GPU actif $\approx 100\%$ ; $I < I^*$ ; temps $\propto \textrm{bytes}$ | Fusion d'opérateurs, lot $B$ plus grand, types étroits, tuiles sur puce |

<!--en:da23afbf-->
| **Limité par le lancement** | GPU inactif entre noyaux ; temps $\approx h$ indépendant de la taille | Compiler tout le pas, rejeu de graphes CUDA, lots plus grands |

<!--en:62f83cfc-->
::: {.slide title="Prédire et profiler un pas complet d'entraînement de MLP"}

<!--en:3f240642-->
[Comptabilité d'un pas]{.kicker}

<!--en:44f325a6-->
Soit un pas de SGD d'un MLP à 3 couches ($4096 \to 4096 \to 4096 \to 10$) sur un lot $B = 1024$ en `float32` utilisant les cœurs tensoriels `tf32` ($P = 82.6\text{ TFLOP/s}$, $I^* = 82\text{ FLOP/byte}$) :

<!--en:5730e2a8-->
- **Prédiction sur papier ($2.5\text{ ms}$) :** cinq grands produits matriciels $1024 \times 4096 \times 4096$ (2 avant, 2 gradients de poids, 1 gradient d'entrée) à $I \approx 340 > 82$ prennent $5 \times \frac{2 \cdot 1024 \cdot 4096^2}{82.6 \times 10^{12}} = 5 \times 0.42 = 2.1\text{ ms}$, plus $0.40\text{ ms}$ pour transférer $12\text{ B} \times 33.6\text{M} = 0.40\text{ GB}$ lors de la mise à jour SGD.

<!--en:967ba346-->
Le profil concorde avec la prédiction sur papier de $2.5\text{ ms}$ à moins de $10\%$ près : le GPU est actif pendant près de $100\%$ du pas, et les noyaux `gemm` représentent $> 75\%$ du temps périphérique.

<!--en:d40a784f-->
::: {.slide title="Vérification des acquis : bornes roofline et coudes de lancement"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:ec5c0e37-->
Sur une RTX 4090 (crête `bfloat16` $P = 165\text{ TFLOP/s}$, bande passante $\beta = 1.0\text{ TB/s}$, point de crête $I^* = 164\text{ FLOP/byte}$, émission hôte $h = 10\,\mu\text{s}$), prédire le plancher limitant et la durée minimale de chaque opération en `bfloat16` :

<!--en:3e3c3a62-->
1. Addition élément par élément `x + 1` sur $10^8$ nombres ($200\text{ MB}$ lus + $200\text{ MB}$ écrits).

<!--en:2d1090e2-->
2. Application d'une couche linéaire $2048 \times 2048$ ($8.4\text{ MB}$ de poids) à un jeton unique ($B = 1$).

<!--en:4d5bd2c6-->
3. Multiplication de deux matrices $4096 \times 4096$ ($1.37 \times 10^{11}\text{ FLOPs}$, trafic total de $100\text{ MB}$).

<!--en:557b98b6-->
**Réponses :**

<!--en:53873e0a-->
1. **Limité par la bande passante ($I = 0.25 < 164$) :** déplace $4 \times 10^8\text{ B}$ à $1.0\text{ TB/s}$ $\to$ **$t \ge 0.40\text{ ms}$** ($\gg h = 10\,\mu\text{s}$).

<!--en:b731650f-->
2. **Limité par le lancement ($h > \textrm{bytes}/\beta > \textrm{FLOPs}/P$) :** lire $8.4\text{ MB}$ prend $8.4\,\mu\text{s}$ et le calcul prend $0.05\,\mu\text{s}$, donc l'émission hôte $h$ domine $\to$ **$t \ge 10\,\mu\text{s}$**.

<!--en:fa2e8759-->
3. **Limité par le calcul ($I = 1365 > 164$) :** $1.37 \times 10^{11}\text{ FLOPs}$ à $165\text{ TFLOP/s}$ $\to$ **$t \ge 0.83\text{ ms}$** (contre un plancher mémoire de $0.10\text{ ms}$).

<!--en:06869d16-->
::: {.slide title="Résumé : le modèle roofline et les trois régimes"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:1c7d1f3f-->
| Concept / grandeur | Formule / définition | Valeur sur RTX 4090 | Rôle système en apprentissage profond |

<!--en:54e5c391-->
| **Intensité arithmétique ($I$)** | $\textrm{FLOPs} / \textrm{bytes moved}$ | $0.25$ (add.) à $> 10^3$ (GEMM) | Distingue les opérations affamées en mémoire de celles saturant le calcul |

<!--en:68af5e41-->
| **Intensité GEMM ($\mathbf{X}\mathbf{W}$)** | $\approx 2B/b$ pour $B \ll D, F$ | $\sim 1$ ($B=1$) à $910$ ($B=8192$) | Explique pourquoi la mise en lot accélère les couches linéaires |

<!--en:32ee85ff-->
| **Borne roofline** | $\textrm{Throughput} \le \min(P, I\beta)$ | $P = 165\text{ TF/s}$, $\beta = 1\text{ TB/s}$ | Borne supérieure des FLOP/s atteignables à l'intensité $I$ |

<!--en:ba811457-->
| **Point de crête ($I^*$)** | $P / \beta$ | $164\text{ FLOP/B}$ (`bf16`), $82$ (`tf32`) | Intensité minimale requise pour saturer les cœurs tensoriels |

<!--en:75edda06-->
| **Borne à trois planchers** | $t \gtrsim \max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$ | $h \approx 13\text{--}100\,\mu\text{s}$ | Identifie le régime limité par le lancement, le calcul ou la mémoire |

<!--en:3c627904-->
| **Règle de synchronisation** | Échauffement + barrière hors boucle | `d2l.Benchmark`, `kernel_times` | Évite la sérialisation hôte-GPU et la mesure du seul temps de mise en file |
