<!--en:95e8cfb0-->
# Graphes de calcul et compilation

<!--en:44e0f922-->
À la :numref:`sec_perf_model`, la chaîne d'activation à huit opérations `gelu_ish` prenait huit à neuf fois plus de temps qu'une simple addition sur le même tenseur : chaque opération s'exécutait sous la forme d'un noyau GPU distinct qui lisait ses entrées depuis la DRAM et y réécrivait sa sortie (18 transferts de tableaux au lieu de 2). Sur un petit tenseur, cette même chaîne est lente pour une seconde raison : chaque opération est ordonnancée depuis Python, et l'hôte met plus de temps à lancer chaque noyau que le GPU n'en met à l'exécuter.

<!--en:b6b2f57c-->
Ces deux coûts découlent de l'*exécution immédiate* (eager execution), qui lance les opérations l'une après l'autre au fur et à mesure que Python les atteint. Confier le programme complet à un compilateur avant l'exécution remédie à l'un comme à l'autre : la *fusion d'opérations* (operation fusion) regroupe les chaînes terme à terme en un unique noyau qui ne lit l'entrée qu'une fois et n'écrit la sortie qu'une fois (éliminant le coût limité par la bande passante), tandis que le *rejeu de noyaux* (kernel replay) enregistre une séquence de lancements de noyaux et la rejoue en un seul appel hôte (éliminant le coût limité par le surcoût de lancement). Un grand produit matriciel limité par le calcul ne tire directement profit ni de l'une ni de l'autre, bien que compiler les opérations terme à terme qui l'entourent reste avantageux.

<!--en:5a3b2d23-->
## Capture de graphe

<!--en:22dadb52-->
### Graphes de calcul

<!--en:55d99e6e-->
Les opérations d'un réseau de neurones forment un *graphe de calcul* orienté dont les nœuds représentent des opérations primitives et dont les arêtes véhiculent des tenseurs (:numref:`fig_compute_graph`). Si la différenciation automatique en mode immédiat (:numref:`sec_autograd`) enregistre bien une bande arrière pendant la passe avant, cet enregistrement intervient trop tard pour optimiser la passe avant elle-même : au moment où la bande existe, chaque opération a déjà acquitté le temps de lancement hôte $h$ et effectué son propre aller-retour en mémoire GPU. Optimiser le programme exige une *capture de graphe*, c'est-à-dire l'obtention du graphe de calcul avant même l'exécution des opérations.

<!--en:27d8c413-->
![Le graphe de calcul d'un réseau à deux couches muni d'une perte. La différenciation automatique le parcourt à rebours ; un compilateur disposant du graphe entier avant la passe avant peut le réécrire.](../img/mdl-perf-compute-graph.svg)

<!--en:aa47bc8e-->
### Traçage

<!--en:7cb3ecc9-->
Les frameworks modernes capturent les graphes par *traçage* : la fonction Python est exécutée une première fois sur des *espaces réservés* (placeholders) symboliques porteurs d'une forme et d'un dtype mais dépourvus de valeurs numériques concrètes (:numref:`fig_compile_pipelines`). Chaque opération tensorielle appliquée à un espace réservé est enregistrée comme nœud du graphe, tandis que le flot de contrôle Python ordinaire qui ne dépend que de formes statiques ou de bornes de boucles fixes est déroulé pendant le traçage. Un compilateur abaisse ensuite le graphe capturé vers des noyaux GPU fusionnés et les met en cache pour les appels ultérieurs présentant les mêmes formes et dtypes d'entrée.

<!--en:1c591a15-->
![Capture de graphe. Le premier appel trace la fonction sur des espaces réservés ; un compilateur transforme le graphe enregistré en noyaux, que réutilisent les appels suivants dotés des mêmes formes et dtypes. Un branchement dépendant de la valeur d'un tenseur ne peut pas être enregistré tel quel, et une nouvelle forme ou un nouveau dtype peut déclencher une nouvelle capture.](../img/mdl-perf-compile-pipelines.svg)

<!--en:8db0d260-->
Dans PyTorch, `torch.compile` intercepte le code-octets Python via TorchDynamo :cite:`Ansel.Yang.He.ea.2024`, trace les opérations tensorielles sous forme de graphe, recourt à AOTAutograd pour capturer à l'avance le graphe arrière, puis compile l'ensemble en noyaux Triton et C++ fusionnés via Inductor. Dynamo attache des *gardes* sur les formes et les dtypes d'entrée afin que les appels suivants sautent directement aux noyaux compilés dès lors que les gardes sont vérifiées.

<!--en:5d9858b6-->
Dans JAX, `jax.jit` trace la fonction à l'aide d'objets traceurs abstraits vers une représentation intermédiaire typée (*jaxpr*, inspectable via `jax.make_jaxpr`) :cite:`Frostig.Johnson.Leary.2018`, que le compilateur XLA abaisse en noyaux GPU fusionnés mis en cache selon la forme et le dtype des entrées.

<!--en:cca46009-->
### Branchements sur des valeurs

<!--en:5be46261-->
Comme les espaces réservés ne portent aucune valeur numérique, un traceur ne peut pas évaluer un branchement Python dépendant des données tel que `if x.sum() > 0:`. Un système de capture dispose alors de trois réponses possibles :

<!--en:ac20f079-->
1. **Figer** la branche empruntée par un exemple concret d'entrée : solution rapide, mais silencieusement erronée lorsque des entrées ultérieures devraient emprunter l'autre branche.

<!--en:dacbdbae-->
2. **Refuser** en levant une erreur, obligeant le programmeur à exprimer le branchement comme une primitive du graphe : soit une opération de *sélection* (qui évalue les deux branches puis retient l'une des deux), soit une *opération conditionnelle*.

<!--en:d69e06ac-->
3. **Revenir** temporairement à Python en insérant une *rupture de graphe* (graph break) : clore le premier graphe au niveau de la condition, laisser Python évaluer le branchement sur la valeur matérialisée, puis reprendre dans un second graphe compilé.

<!--en:a7fa1d29-->
Les branchements portant sur des formes statiques de tenseurs (`if x.shape[0] > 4:`) sont connus au moment du traçage et ne requièrent aucun traitement particulier. Voyons comment notre framework gère un branchement dépendant des données.

<!--en:a7adc669-->
Par défaut, `torch.compile` insère une rupture de graphe : le graphe 1 calcule `x * 2` ainsi que `x.sum() > 0`, rend la main à Python pour évaluer le `if`, puis lance le graphe 2 correspondant à la branche retenue. Passer `fullgraph=True` (ou utiliser `torch.export`) refuse au contraire toute rupture de graphe, tandis que réécrire le branchement avec `torch.where(x.sum() > 0, x + 1, x - 1)` capture un graphe unique. L'ancien outil `torch.jit.trace` fige quant à lui la branche suivie par son entrée d'exemple.

<!--en:d59ca368-->
`jax.jit` refuse un tel branchement en levant `TracerBoolConversionError`. Remplacer le `if` Python par `jax.lax.select` (ou `jax.lax.cond` lorsqu'une seule branche doit être évaluée) produit un unique jaxpr.

<!--en:91208d38-->
### Formes et recompilation

<!--en:c72c3a61-->
Comme les compilateurs spécialisent les noyaux en fonction des formes des tenseurs (tailles de tuiles, bornes de boucles, dispositions en mémoire), faire varier la forme des entrées, par exemple lors d'un dernier mini-lot écourté en fin d'époque ou en présence de séquences de longueur variable, déclenche une recompilation à moins que le compilateur ne généralise le calcul à des dimensions symboliques. En pratique, nous complétons les entrées par remplissage vers un petit jeu de tailles prédéfinies ou nous marquons comme dynamiques les axes variables.

<!--en:f606d72a-->
Dynamo compile lors du premier appel ($n = 8$), réutilise ce graphe au deuxième appel ($n = 8$) et, lorsqu'il rencontre $n = 16$, recompile avec une dimension symbolique (`SymInt` `s77`) qui traite ensuite $n = 32$ sans nouvelle compilation.

<!--en:913152c4-->
`jax.jit` spécialise strictement le code aux formes statiques : l'instruction Python `print` s'exécute pendant le traçage pour les longueurs 8, 16 et 32 (trois traces pour quatre appels), tandis que le second appel à la longueur 8 utilise directement le cache.

<!--en:7fbec394-->
## Fusion d'opérations

<!--en:287b41dd-->
### Comptabiliser le trafic mémoire

<!--en:83aba589-->
En exécution immédiate, `gelu_ish(x)` lance huit noyaux terme à terme (six opérations unaires lisant chacune un tableau et en écrivant un, plus deux opérations binaires lisant chacune deux tableaux et en écrivant un), déplaçant ainsi $10 + 8 = 18$ tableaux de taille $nb$ octets. Un noyau fusionné lit `x` une seule fois, conserve les sept valeurs intermédiaires dans les registres et écrit la sortie une seule fois (:numref:`fig_fusion`), réduisant le trafic mémoire d'un facteur

<!--en:fffde429-->
Comme même le noyau fusionné n'exécute qu'environ 12 FLOP pour 8 octets en fp32 ($I \approx 1.5 \ll 82$ FLOP/octet), les deux versions restent limitées par la bande passante et la fusion devrait accélérer `gelu_ish` d'un facteur d'environ $9\times$.

<!--en:86dc3a23-->
![Trafic mémoire de `gelu_ish`. L'exécution immédiate lance huit noyaux qui lisent dix tableaux et en écrivent huit ; le noyau fusionné lit l'entrée une seule fois, maintient les sept résultats intermédiaires dans les registres et écrit le résultat une seule fois.](../img/mdl-perf-fusion.svg)

<!--en:d7d6149b-->
Les deux versions parcourent la mémoire entre 0,6 et 0,9 To/s, et la version compilée s'exécute $8\times$ à $11\times$ plus vite, tout près de la prédiction de $9\times$ issue du décompte d'octets, simplement en éliminant 16 des 18 transferts DRAM.

<!--en:f853597c-->
Quel poids pèse la fusion des activations au sein d'un bloc transformeur ? Dans un GPT de 1 milliard de paramètres de largeur $d = 2048$ et de largeur cachée FFN $4d = 8192$ en bf16, une activation non fusionnée à 8 opérations portant sur $M$ jetons déplace $18 \cdot 4dM \cdot 2 = 144\,dM$ octets, tandis que les deux produits matriciels FFN qui l'encadrent effectuent $2 \cdot 2 \cdot M \cdot d \cdot 4d = 16\,d^2M$ FLOP. Le rapport de leurs durées ne dépend pas du nombre de jetons $M$ :

<!--en:5e925a0c-->
pour $I^* = 164$ FLOP/octet et $d = 2048$. Non fusionnée, l'activation prend près des trois quarts du temps cumulé des deux produits matriciels ; une fois fusionnée, moins d'un dixième.

<!--en:85242db0-->
### Schémas de fusion

<!--en:e4d3ed11-->
Les compilateurs fusionnent couramment deux grandes familles de schémas :

<!--en:df4e3d0d-->
* **Les chaînes d'opérations terme à terme** (activations, additions résiduelles, masques de dropout, mises à jour d'optimiseur), où chaque fil calcule l'élément $i$ de la sortie directement dans ses registres.

<!--en:32cbb421-->
* **Les réductions par ligne** (softmax, LayerNorm, RMSNorm), où chaque ligne tient dans la mémoire SRAM sur puce afin que le noyau lise la ligne une seule fois, calcule la réduction et la normalisation sur puce, puis écrive la sortie une seule fois.

<!--en:30a0468f-->
Les compilateurs n'inventent pas de nouveaux algorithmes : ils ne peuvent ni accélérer un produit matriciel déjà limité par le calcul, ni découvrir d'eux-mêmes des algorithmes tuilés tels que FlashAttention (:numref:`sec_attention-at-scale`, :cite:`Dao.Fu.Ermon.ea.2022`), qui évite de matérialiser la matrice d'attention $T \times T$ grâce à une remise à l'échelle en ligne du softmax (écrite à la main en CUDA ou en Triton :cite:`Tillet.Kung.Cox.2019`).

<!--en:e0e5282d-->
## Compiler un pas d'entraînement

<!--en:cdb85962-->
Compilons à présent un pas d'entraînement complet (passe avant, perte quadratique, passe arrière et mise à jour SGD) pour un MLP à 4 couches de largeur 1024 doté d'activations `gelu_ish`, sur un lot de 512 exemples.

<!--en:108b545e-->
Prédisons la durée d'un pas. Les quatre produits matriciels avant et les sept produits arrière (la première couche n'ayant pas besoin de gradient par rapport à son entrée) exécutent environ $11 \times 2
\cdot 512 \cdot 1024^2 \approx 1.2 \times 10^{10}$ FLOP (0,14 ms à 82,6 TFLOP/s en tf32), tandis que la lecture et la mise à jour des 16 Mio de paramètres déplacent environ 96 Mio (0,10 ms à 1 To/s), soit **environ 0,25 ms** de travail effectif sur le périphérique. L'exécution immédiate émet toutefois plus de 100 opérations individuelles coûtant chacune $h \ge 10$ µs (plus de 1 ms de surcoût de lancement hôte), ce qui rend le pas immédiat limité par le surcoût de lancement.

<!--en:6c0e6c27-->
Comme la compilation coûte $t_\textrm{compile}$ au premier appel et économise $t_\textrm{eager} - t_\textrm{compiled}$ à chaque pas, elle atteint son seuil de rentabilité au bout de

<!--en:39d3d2ee-->
pas.

<!--en:1ae65b56-->
Par défaut, `torch.compile` accélère le pas d'un facteur inférieur à $2\times$, demeurant 5 à 10× au-dessus des 0,25 ms de travail effectif du périphérique : `torch.autograd.grad` provoque une rupture de graphe entre les passes avant et les passes arrière et la mise à jour des paramètres, et l'enveloppe générée par Inductor continue de lancer chaque noyau individuellement depuis Python.

<!--en:c9f8115f-->
`jax.jit` compile la passe avant, la passe arrière et la mise à jour au sein d'un unique programme XLA lancé en un seul appel et exécuté en environ 0,25 ms, ce qui concorde avec notre estimation analytique et s'exécute environ $100\times$ plus vite que JAX sans compilation à la volée.

<!--en:f58957fb-->
## Rejeu de noyaux

<!--en:769fb216-->
La fusion ne peut pas regrouper entre elles des multiplications matricielles consécutives, et lorsque les noyaux restants sont brefs, le lancement hôte par noyau domine le temps du pas. Considérons un empilement de 60 couches linéaires sans biais de largeur 256 munies d'activations $\tanh$ sur un lot de 64 exemples (120 opérations par appel). Chaque couche n'effectue que $8.4 \times 10^6$ FLOP et déplace 384 Kio (moins de 0,5 µs selon le modèle roofline, et environ 4 à 5 µs d'exécution effective sur le périphérique à raison d'environ 1 à 3 µs par noyau au-dessus du plancher matériel de démarrage), tandis que l'exécution immédiate acquitte $h$ par opération ($120\,h$ au total).

<!--en:a6caae63-->
Afin d'éliminer cet ordonnancement hôte par noyau, les GPU NVIDIA prennent en charge les *graphes CUDA* : l'environnement d'exécution enregistre une fois pour toutes la séquence de lancements de noyaux accompagnée de leurs adresses fixes de tampons, puis rejoue toute la séquence au moyen d'un unique lancement hôte. Comme les adresses des tampons et les formes sont figées dans l'enregistrement, les entrées sont copiées dans des tampons fixes avant le rejeu et les sorties sont écrasées lors du rejeu suivant.

<!--en:4e6fc1af-->
![Chronogrammes de l'hôte et du périphérique pour un empilement de noyaux brefs. Avec un lancement par noyau, le GPU attend l'hôte avant chaque noyau et reste inactif dans l'intervalle. Un graphe CUDA rejoue toute la séquence après un lancement unique, de sorte que les noyaux s'enchaînent sans temps mort.](../img/mdl-perf-kernel-replay.svg)

<!--en:80357d2a-->
La :numref:`fig_kernel_replay` compare les deux chronogrammes. Les noyaux eux-mêmes durent exactement le même temps dans les deux cas ; ce que supprime le rejeu, c'est le temps d'inactivité qui les sépare.

<!--en:9111087b-->
L'appel par défaut de `torch.compile` (`fused`) est à peine plus rapide que l'exécution immédiate : comme Inductor délègue les produits matriciels à cuBLAS, il ne peut pas y fusionner $\tanh$ et continue de lancer tous les noyaux un par un depuis Python (ne laissant le GPU occupé que pendant environ 15 % de l'appel). Activer les graphes CUDA via `mode='reduce-overhead'` rejoue toute la séquence en un seul lancement, divisant la durée d'appel par environ $7\times$ pour la ramener aux quelque 0,3 ms d'exécution GPU effective.

<!--en:b71a7efd-->
Appliquer `mode='reduce-overhead'` au pas d'entraînement du MLP de la :numref:`subsec_comp-wholestep` ramène de même la durée du pas sous la milliseconde, le GPU travaillant pendant les 0,25 ms prédits et le reste du temps étant passé dans Python au niveau de la rupture de graphe induite par `autograd.grad`.

<!--en:460b5f69-->
`jax.jit` fusionne directement chaque $\tanh$ dans le produit matriciel suivant et rejoue la séquence compilée sous la forme d'un tampon de commandes XLA (graphe CUDA), tournant environ $30\times$ plus vite que l'ordonnancement immédiat et maintenant le GPU actif pendant la quasi-totalité de l'appel d'environ 0,25 ms.

<!--en:70f26cee-->
## Limites de la compilation

<!--en:b55fbcfa-->
La compilation n'est rentable que lorsqu'un programme s'exécute sur plus de $n^*$ pas et consacre une part notable de son temps à des chaînes limitées par la bande passante ou au surcoût de lancement hôte. Gardez à l'esprit trois précautions pratiques :

<!--en:37625f26-->
* **Branchements sur les valeurs de tenseurs :** journaliser une perte scalaire, tester `if loss < 0.1:` ou indexer selon les données (`x[x > 0]`) provoque des ruptures de graphe ou des erreurs. Maintenez les lectures par l'hôte hors des fonctions compilées et exprimez les branchements internes au graphe à l'aide de `where` / `select` ou `cond`.

<!--en:d85daa43-->
* **Formes variables :** des longueurs de séquence variables ou un dernier mini-lot écourté en fin d'époque peuvent déclencher des recompilations répétées. Écartez ou complétez par remplissage le dernier mini-lot, et regroupez par paliers les séquences de longueur variable.

<!--en:797b1e6a-->
* **Débogage :** les noyaux compilés ne s'exécutent pas ligne par ligne dans Python. Vérifiez et déboguez d'abord votre code en mode immédiat avant de le compiler.

<!--en:30ac03ff-->
## Résumé

<!--en:df5d929c-->
L'exécution immédiate lance une opération à la fois, acquittant une latence d'ordonnancement hôte $h$ par noyau ainsi qu'un aller-retour en DRAM pour chaque opération terme à terme. Le traçage capture avant exécution un graphe de calcul sur des espaces réservés symboliques ; les branchements dépendant des données doivent être réécrits à l'aide de primitives de sélection ou conditionnelles sous peine de provoquer des ruptures de graphe, et les changements de forme déclenchent une recompilation tant que les dimensions ne sont pas symboliques. La fusion d'opérations regroupe les chaînes terme à terme et les réductions par ligne sur puce en noyaux uniques, divisant par neuf le trafic mémoire et le temps d'exécution de `gelu_ish`, tandis que le rejeu de graphes CUDA élimine le surcoût de lancement hôte par noyau pour les petits modèles et les petits lots.

<!--en:2294243a-->
## Exercices

<!--en:762f77d9-->
1. [code] **Branchements dépendant des valeurs.** La fonction `f` de la :numref:`subsec_comp-capture` rompt le graphe au niveau de son instruction `if`.
    1. Compilez `f` avec `fullgraph=True` et lisez le message d'erreur. Réécrivez le branchement avec `torch.cond`, vérifiez à l'aide de `torch._dynamo.explain` qu'un unique graphe est capturé, puis comparez `torch.cond` et `torch.where`.
    1. Chronométrez la version originale compilée et la version compilée avec `torch.where` à l'aide de `d2l.Benchmark` sur une entrée à 8 éléments puis sur une entrée de taille $4000 \times 4000$, et expliquez l'écart observé pour chaque taille.
    1. Décrivez une paire de branches pour laquelle `torch.where` (qui évalue systématiquement les deux branches) coûte plus cher qu'une rupture de graphe.

<!--en:0a7fd4f0-->
2. [code] **Changements de forme.** `torch.compile` place des gardes sur les formes d'entrée et recompile dès qu'une garde échoue (:numref:`subsec_comp-capture`).
    1. Compilez `torch.tanh(x) * 2 + 1` avec `recording_backend` et appelez-la sur des vecteurs de longueurs $8, 16, 32, \ldots, 8192$. Comptez les compilations et inspectez-en les motifs avec `torch._logging.set_logs(recompiles=True)`.
    1. Répétez l'expérience avec `dynamic=False` puis en appelant `torch._dynamo.mark_dynamic(x, 0)` avant le premier appel. Combien de compilations surviennent dans chaque cas, et dans quelles situations `mark_dynamic` est-il préférable ?

<!--en:a478c077-->
1. [code] **Branchements dépendant des valeurs.** Le traçage remplace les valeurs des arguments par des espaces réservés symboliques (:numref:`subsec_comp-capture`).
    1. Réécrivez le branchement de `f` avec `jnp.where` puis avec `jax.lax.cond`, et inspectez les deux jaxpr obtenus à l'aide de `jax.make_jaxpr`. Quelles opérations chacune des deux versions exécute-t-elle effectivement à l'exécution ?
    1. Appliquez `jax.vmap` à la version utilisant `jax.lax.cond` sur un lot de vecteurs et inspectez son jaxpr. Qu'est devenue l'opération conditionnelle, et pourquoi ?
    1. Compilez à la volée une fonction effectuant un branchement sur `x.shape[0] > 4` et appelez-la sur des vecteurs de longueurs 3, 5 et 6. Pourquoi l'appel réussit-il, et combien de fois la fonction est-elle tracée ?

<!--en:7fb6b456-->
2. [code] **Changements de forme.** Une fonction compilée à la volée se spécialise aux formes de ses arguments (:numref:`subsec_comp-capture`).
    1. Compilez à la volée une fonction renvoyant `jnp.tanh(x).mean()` qui incrémente un compteur Python pendant le traçage. Appelez-la sur des vecteurs de longueurs 100, 200 et 300 (trois fois chacun), et comparez les temps du premier appel et des appels mis en cache.
    1. Complétez chaque entrée par remplissage jusqu'à la longueur 512 et transmettez un masque ou une longueur afin qu'une unique trace calcule la moyenne exacte hors remplissage pour les trois longueurs.
    1. Comparez le passage de la longueur sous forme de tableau tracé au marquage de cet argument par `static_argnums`.

<!--en:e7515bd3-->
3. [code] **Fusion derrière un produit matriciel.** ● La compilation laisse inchangé un grand produit matriciel mais fusionne la chaîne d'opérations terme à terme qui le suit. Considérez `gelu_ish(a @ a)` pour une matrice `a` de taille $n \times n$ en bf16 sur un GPU de puissance crête $P$, de bande passante $\beta$ et de point de crête $I^* = P/\beta$. Modélisez le produit comme limité par le calcul ($2n^3/P$ secondes) et la chaîne comme limitée par la bande passante ($m = 18$ tableaux de $n^2$ éléments de $b = 2$ octets en mode immédiat contre 2 tableaux après fusion).
    1. Établissez la borne d'accélération $S(n)$ de l'exécution compilée par rapport à l'exécution immédiate en fonction de $n, m, b, I^*$, évaluez-la sur une RTX 4090 ($I^* \approx 164$) pour $n = 1024, 4096, 16384$, et déterminez la valeur de $n$ pour laquelle $S(n) = 1.1$.
    1. Mesurez les temps d'exécution immédiate et compilée de `gelu_ish(a @ a)` pour $n = 256, 512, \ldots, 8192$, tracez l'accélération mesurée face à $S(n)$, et expliquez les zones où elles s'écartent.

<!--en:54b376df-->
4. **Fusionner une réduction.** ● Un softmax par ligne numériquement stable sur une matrice fp32 de taille $R \times d$ peut s'écrire comme cinq opérations immédiates : maximum par ligne, soustraction, exponentielle, somme par ligne et division.
    1. Comptez les lectures et écritures en DRAM (en ne retenant que les termes proportionnels à $Rd$) pour cinq noyaux immédiats face à un unique noyau fusionné conservant chaque ligne en SRAM, et donnez le facteur d'accélération en régime limité par la bande passante.
    1. Lorsqu'une ligne dépasse la capacité de la SRAM, déterminez le nombre minimal de passes d'un noyau fusionné calculant le maximum et la somme lors de passes distinctes face à une réduction en ligne en une seule passe mettant à jour $m_j = \max(m_{j-1}, x_j)$ et $s_j = s_{j-1} e^{m_{j-1} - m_j} + e^{x_j - m_j}$. Vérifiez que $s_d = \sum_{j=1}^d e^{x_j - m_d}$.

<!--en:1472d075-->
5. [code] **Compiler l'optimiseur.** ● Réécrivez le pas de la :numref:`subsec_comp-wholestep` en utilisant `torch.optim.Adam` (`zero_grad`, `backward`, `step`).
    1. Inspectez ce pas avec `torch._dynamo.explain` : combien de graphes capture-t-il, et où se produisent les ruptures ?
    1. Comptez le nombre minimal de tableaux de la taille des paramètres lus et écrits lors d'une mise à jour SGD face à une mise à jour Adam (:numref:`sec_adam`), chronométrez les pas immédiats et compilés pour les deux optimiseurs, et expliquez pourquoi compiler la mise à jour rapporte davantage pour l'un que pour l'autre.

<!--en:8e057904-->
5. [code] **Constantes figées au traçage.** Le corps Python d'une fonction compilée à la volée ne s'exécute que lors du traçage (:numref:`subsec_comp-capture`).
    1. Compilez à la volée une fonction renvoyant `x + np.random.randn()`, appelez-la deux fois, inspectez son jaxpr et expliquez les deux sorties obtenues.
    1. Supposons qu'une fonction de dropout compilée à la volée lise une clé PRNG depuis une variable globale Python. Expliquez ce qui se passe au fil des pas lorsque cette variable globale est réaffectée, puis réécrivez la fonction afin que chaque appel tire un nouveau masque.

<!--en:56479ab6-->
6. [code] **Point de croisement du surcoût de lancement.** ● À partir de l'empilement à 60 couches de la :numref:`subsec_comp-overhead`, étudiez à quel moment le rejeu de noyaux cesse d'être décisif :
    1. Chronométrez l'exécution immédiate et l'exécution rejouée pour des profondeurs $L \in [10, 200]$ à la largeur 256, ajustez une droite $t(L) = c + sL$ et comparez les pentes obtenues.
    1. Prédisez à partir de $\max(\textrm{FLOPs}/P, \textrm{bytes}/\beta) = h$ la largeur à laquelle le produit matriciel d'une couche met autant de temps à s'exécuter sur le périphérique qu'à être lancé depuis l'hôte. Mesurez ensuite les durées immédiates et rejouées à la profondeur 60 pour des largeurs allant de 64 à 4096, puis comparez la largeur de croisement observée à votre prédiction.
    1. Profilez l'empilement immédiat avec `d2l.kernel_times` et `d2l.show_profile`, et comparez la part de temps d'activité du périphérique ainsi que le temps réel écoulé par lancement à ceux du profil compilé.

<!--en:6c738e4b-->
[Discussions](https://d2l.discourse.group/t/36789)

<!--en:291b8372-->
Compilateurs, fusion d'opérateurs et capture de graphes<br>**capture de graphes et traçage – branchements sur valeurs et formes dynamiques – fusion d'opérateurs – compilation d'un pas complet – graphes CUDA**

<!--en:95a244b6-->
::: {.slide title="Pourquoi une activation à huit opérations déplace 9× trop d'octets"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:51b17eea-->
- **Allers-retours DRAM redondants :** en mode immédiat, les 8 opérations de `gelu_ish(x)` lancent 8 noyaux distincts qui lisent 10 tableaux et en écrivent 8 ($18 \times 61\text{ MiB} = 1.07\text{ GiB}$ contre $122\text{ MiB}$ au minimum).

<!--en:325b12e9-->
- **Ordonnancement hôte par noyau :** sur de petits tenseurs, Python paie la latence de lancement $h$ ($10\text{--}100\,\mu\text{s}$) pour chacun des 8 noyaux.

<!--en:978513f3-->
- **Remède par compilation :** la fusion d'opérateurs garde les valeurs intermédiaires dans les registres ($9\times$ moins de trafic DRAM) et le rejeu de graphe CUDA ramène le lancement hôte à 1 seul appel.

<!--en:e4292703-->
::: {.slide title="Autograd immédiat et capture anticipée du graphe"}

<!--en:efcc5bd7-->
[Graphes de calcul]{.kicker}

<!--en:759545f6-->
- **Pourquoi l'autograd immédiat arrive trop tard :** le mode immédiat construit dynamiquement la bande arrière *pendant* la passe avant ; lorsque cette bande existe, chaque opération avant a déjà payé la latence hôte $h$ et écrit sa sortie en DRAM GPU.

<!--en:7cf22f1d-->
- **Capture anticipée du graphe :** pour fusionner `add` dans `relu` ou planifier la réutilisation mémoire, un compilateur doit capturer les graphes de calcul avant et arrière *avant* d'exécuter les noyaux.

<!--en:f7a1941e-->
::: {.slide title="Traçage symbolique et chaînes de compilation" only="pytorch"}

<!--en:97d34cad-->
[Espaces réservés de traçage]{.kicker}

<!--en:edbaa7ac-->
- **Principe du traçage :** au premier appel, le framework exécute la fonction Python sur des **espaces réservés** symboliques (traceurs) porteurs de `shape` et `dtype` sans valeurs numériques, enregistrant chaque primitive tensorielle dans un graphe tout en déroulant les boucles Python statiques.

<!--en:06427ed4-->
- **Abaissement et mise en cache (`torch.compile`) :** TorchDynamo intercepte le code-octets, AOTAutograd trace la passe arrière et Inductor engendre des noyaux Triton/C++ fusionnés protégés par des gardes de forme et de dtype.

<!--en:1629898a-->
::: {.slide title="Traçage symbolique et chaînes de compilation" only="jax"}

<!--en:97d34cad-2-->
[Espaces réservés de traçage]{.kicker}

<!--en:edbaa7ac-2-->
- **Principe du traçage :** au premier appel, le framework exécute la fonction Python sur des **espaces réservés** symboliques (traceurs) porteurs de `shape` et `dtype` sans valeurs numériques, enregistrant chaque primitive tensorielle dans un graphe tout en déroulant les boucles Python statiques.

<!--en:813d698d-->
- **Abaissement et mise en cache (`jax.jit`) :** `jax.jit` trace un `jaxpr` typé que XLA abaisse en noyaux GPU fusionnés mis en cache selon la forme et le dtype des entrées.

<!--en:2aaed29f-->
::: {.slide title="Trois stratégies face aux branchements dépendant des données" only="pytorch"}

<!--en:e9cfaa0d-->
[Flot de contrôle]{.kicker}

<!--en:e2c608a3-->
- **1. Figer (`torch.jit.trace`) :** n'enregistre que la branche suivie par une entrée d'exemple ; rapide, mais **silencieusement faux** dès qu'une nouvelle entrée doit prendre l'autre branche.

<!--en:099f78fb-->
- **2. Refuser (`fullgraph=True`) :** lève une erreur au traçage et impose l'emploi de primitives de graphe (`torch.where` ou `torch.cond`) au sein d'un unique programme fusionné.

<!--en:3e503c19-->
- **3. Revenir à Python (défaut de `torch.compile`) :** insère une **rupture de graphe**, synchronisant le GPU avec Python pour évaluer `if` avant de lancer le graphe 2.

<!--en:95539374-->
::: {.slide title="Trois stratégies face aux branchements dépendant des données" only="jax"}

<!--en:e9cfaa0d-2-->
[Flot de contrôle]{.kicker}

<!--en:f0340d49-->
- **1. Figer :** n'enregistre que la branche suivie par une entrée d'exemple ; rapide, mais **silencieusement faux** dès qu'une nouvelle entrée doit prendre l'autre branche.

<!--en:aa74b647-->
- **2. Refuser (`jax.jit`) :** lève une erreur au traçage et impose l'emploi de primitives de graphe (`jnp.where`/`lax.select` ou `lax.cond`) au sein d'un unique programme fusionné.

<!--en:b94bcc63-->
- **3. Revenir à Python :** insère une **rupture de graphe**, synchronisant le GPU avec Python pour évaluer `if` avant de lancer le graphe 2.

<!--en:45eb0d3f-->
::: {.slide title="Ruptures de graphe et torch.where dans torch.compile" only="pytorch" layout="tall-output"}

<!--en:30d41c86-->
[Branchements sur valeurs dans PyTorch]{.kicker}

<!--en:43f98baa-->
Inspecter une fonction comportant un test dépendant des données `if x.sum() > 0:` à l'aide de `torch._dynamo.explain` montre comment TorchDynamo scinde le programme autour du branchement :

<!--en:341b715a-->
- **Deux graphes, une rupture :** le graphe 1 calcule `x * 2` et le scalaire booléen `x.sum() > 0` ; Python attend le périphérique pour lire ce booléen puis lance le graphe 2 (`x + 1` ou `x - 1`).

<!--en:893703c4-->
- **Réécriture en un seul graphe :** remplacer `if` par `torch.where(x.sum() > 0, x + 1, x - 1)` (ou `torch.cond`) élimine la barrière de synchronisation hôte et capture un graphe unique (`fullgraph=True`).

<!--en:1bd2b4f7-->
::: {.slide title="TracerBoolConversionError et lax.select dans jax.jit" only="jax"}

<!--en:98a6e086-->
[Branchements sur valeurs dans JAX]{.kicker}

<!--en:9d846b3c-->
Dans JAX, tenter de convertir un tableau booléen tracé `x.sum() > 0` en `bool` Python à l'intérieur de `jax.jit` lève immédiatement `TracerBoolConversionError` :

<!--en:e91d572f-->
- **`jax.lax.select` (ou `jnp.where`) :** évalue les deux branches légères terme à terme au sein d'un seul `jaxpr` et sélectionne la sortie sur le périphérique sans synchronisation avec l'hôte.

<!--en:75921dac-->
- **`jax.lax.cond` :** compile une véritable primitive conditionnelle lorsqu'une seule branche doit s'exécuter (p. ex. pour éviter un calcul coûteux).

<!--en:bf151a78-->
::: {.slide title="Gardes de forme et dimensions symboliques dans Dynamo" only="pytorch"}

<!--en:38a5ae77-->
[Formes dynamiques]{.kicker}

<!--en:e01a3cba-->
Comme les noyaux compilés spécialisent les tailles de tuiles et les bornes de boucles aux formes des tenseurs, modifier la longueur des entrées met en échec les gardes et déclenche une recompilation :

<!--en:1d1ebe6a-->
- **Généralisation symbolique automatique :** Dynamo compile une fois pour $n = 8$, réutilise le noyau en cache au second appel $n = 8$ et, en observant $n = 16$, recompile avec une dimension entière symbolique (`SymInt` `s77`) qui couvre ensuite $n = 32$ sans nouvelle compilation.

<!--en:c7d6ada6-->
::: {.slide title="Spécialisation aux formes statiques et mise en cache dans jax.jit" only="jax"}

<!--en:8b31df1d-->
[Formes statiques]{.kicker}

<!--en:5cbdc3cf-->
`jax.jit` met en cache les exécutables XLA compilés en les indexant par les valeurs statiques exactes de `shape` et `dtype` de chaque argument :

<!--en:e59c6465-->
- **Les effets de bord ne s'exécutent qu'au traçage :** le `print` Python s'exécute au premier appel de chaque longueur distincte ($8, 16, 32$), tandis que le second appel de longueur $8$ utilise directement le cache compilé sans réexécuter Python.

<!--en:122ef6af-->
::: {.slide title="Gérer des séquences de longueurs irrégulières sans recompiler"}

<!--en:a8f5cb57-->
[Regroupement par paliers et remplissage]{.kicker}

<!--en:2ca990ea-->
- **Longueurs irrégulières sans remplissage ($100, 128, 75$) :** chaque nouvelle longueur de séquence provoque une pause de compilation de plusieurs secondes qui dégrade la boucle d'entraînement.

<!--en:c941a3ce-->
- **Paliers en puissances de deux ou multiples de 64 :** compléter par remplissage masqué les longueurs $100$ et $75$ jusqu'au palier $128$ ne compile et ne met en cache **qu'un seul (1) noyau**.

<!--en:17435d92-->
- **Derniers lots d'époque :** toujours passer `drop_last=True` (ou compléter le dernier lot) lors d'une compilation à formes statiques ou d'un rejeu de graphes CUDA.

<!--en:8e7c1fad-->
::: {.slide title="La fusion d'opérateurs élimine les allers-retours vers la DRAM externe"}

<!--en:abb92aa8-->
[Fusion d'opérateurs]{.kicker}

<!--en:df199337-->
- **Résultats intermédiaires résidant dans les registres :** un noyau fusionné charge chaque élément $x_i$ une seule fois depuis la DRAM, évalue les $8$ opérations de `gelu_ish` dans les registres sur puce et réécrit une seule fois le résultat final en DRAM :
  $$\textrm{Traffic Reduction} \;=\; \frac{\textrm{bytes moved (eager)}}{\textrm{bytes moved (fused)}} \;=\; \frac{(10\textrm{ reads} + 8\textrm{ writes})\, n b}{(1\textrm{ read} + 1\textrm{ write})\, n b} \;=\; 9\times$$

<!--en:ecfacf5c-->
::: {.slide title="La version fusionnée de gelu_ish tourne 9× plus vite comme prédit"}

<!--en:6b0b22da-->
[Mesurer la fusion]{.kicker}

<!--en:7ec80de5-->
Même après fusion, `gelu_ish` n'exécute que $\sim 12\text{ FLOPs}$ pour $8\text{ B}$ en `float32` ($I \approx 1.5 \ll 82\text{ FLOP/byte}$), de sorte que les versions immédiate et compilée demeurent toutes deux limitées par la bande passante :

<!--en:9a5eef42-->
Toujours vérifier d'abord `allclose`, car la fusion du compilateur peut réordonner des additions flottantes. Les deux versions atteignent un débit mémoire de $0.6\text{--}0.9\text{ TB/s}$, et le noyau compilé tourne **$8\text{--}11\times$ plus vite**, conformément au rapport de $9\times$ issu du décompte d'octets.

<!--en:f020f291-->
::: {.slide title="Impact de la fusion des activations dans un bloc GPT de 1 Md de paramètres"}

<!--en:0f41375a-->
[Fusion FFN dans un transformeur]{.kicker}

<!--en:fb020f12-->
- **Indépendant du nombre de jetons $M$ :** sur $M = 8{,}192$ jetons ($d = 2048$, couche cachée $4d = 8192$), les deux GEMM FFN en `bf16` prennent $\sim 3.3\text{ ms}$ à $165\text{ TFLOP/s}$.

<!--en:fbf2ba05-->
- **Activation immédiate contre fusionnée :** non fusionnée, `gelu_ish` à 8 opérations déplace $2.25\text{ GiB}$ ($\sim 2.4\text{ ms}$, soit **$72\%$ du temps GEMM**) ; la fusion réduit ce trafic d'un facteur $9\times$ à $256\text{ MiB}$ ($\sim 0.27\text{ ms}$, soit $< 8\%$ du temps GEMM).

<!--en:b0aecc63-->
::: {.slide title="Ce que fusionnent les compilateurs face aux noyaux tuilés à la main"}

<!--en:6f0bb91f-->
[Portée de la fusion]{.kicker}

<!--en:8fcb6ff5-->
- **Fusionné automatiquement :** les chaînes terme à terme (activations, additions résiduelles, AdamW) et les réductions par ligne tenant en SRAM (RMSNorm, softmax par ligne) se réduisent à 1 lecture + 1 écriture.

<!--en:74389371-->
- **Délégué aux GEMM de bibliothèque :** les produits matriciels denses ($\mathbf{X}\mathbf{W}$) s'exécutent déjà près de $P$ grâce au tuilage cuBLAS/CUTLASS, en fusionnant éventuellement un épilogue de biais ou d'activation.

<!--en:54566e14-->
- **Exige un algorithme tuilé dédié :** éviter de matérialiser la matrice d'attention $T \times T$ en DRAM requiert la remise à l'échelle en ligne du softmax sur tuiles K/V propre à FlashAttention.

<!--en:9b7a3c79-->
::: {.slide title="Bilan d'un pas d'entraînement complet d'un MLP à 4 couches"}

<!--en:50434989-->
[Prédiction sur un pas complet]{.kicker}

<!--en:f84656f2-->
Soit un pas d'entraînement complet (passe avant, perte MSE, passe arrière et mise à jour SGD) pour un MLP à 4 couches de largeur $1024$ à activations `gelu_ish` sur un lot $B = 512$ en `float32` (unités Tensor Core `tf32`, $P = 82.6\text{ TFLOP/s}$) :

<!--en:2211e57e-->
- **Plancher de calcul ($0.14\text{ ms}$) :** quatre produits matriciels avant et sept arrière (la première couche n'ayant pas besoin de gradient d'entrée) exécutent $11 \times 2 \cdot 512 \cdot 1024^2 \approx 1.18 \times 10^{10}\text{ FLOPs}$, soit $0.14\text{ ms}$ à $82.6\text{ TFLOP/s}$.

<!--en:7c74e082-->
- **Plancher de bande passante ($0.10\text{ ms}$) :** faire transiter les $16\text{ MiB}$ de paramètres et $2\text{ MiB}$ d'activations sur $\sim 6$ passes déplace $\sim 96\text{ MiB}$, soit $0.10\text{ ms}$ à $1\text{ TB/s}$ ($\sim \mathbf{0.25\text{ ms}}$ de travail total sur le périphérique).

<!--en:0aeeeb76-->
- **Plancher de lancement immédiat ($> 1.0\text{ ms}$) :** l'exécution immédiate ordonnance $> 100$ petites opérations à $h \ge 10\,\mu\text{s}$ chacune, rendant le pas immédiat **limité par le surcoût de lancement** d'un facteur $5\text{--}10\times$.

<!--en:330c08a8-->
::: {.slide title="Compiler le pas d'entraînement : ruptures de graphe et lancements" only="pytorch"}

<!--en:8600c8d3-->
[Compilation d'un pas complet]{.kicker}

<!--en:0741e018-->
Appliquer `torch.compile(train_step)` par défaut au pas du MLP à 4 couches apporte une accélération inférieure à $2\times$ par rapport à l'exécution immédiate, restant $5\text{--}10\times$ plus lent que le plancher matériel de $0.25\text{ ms}$ :

<!--en:df1727e7-->
- **Pourquoi `torch.compile` par défaut reste ici limité par les lancements :** appeler `torch.autograd.grad` dans `train_step` provoque une rupture de graphe (`graphs: 2`), et l'enveloppe Python d'Inductor continue d'émettre chaque noyau compilé individuellement depuis le CPU.

<!--en:9d21f68c-->
::: {.slide title="Compiler le pas d'entraînement en un seul programme XLA" only="jax"}

<!--en:8600c8d3-2-->
[Compilation d'un pas complet]{.kicker}

<!--en:9533b79f-->
Appliquer `jax.jit(train_step)` capture la passe avant, `jax.value_and_grad` et la mise à jour SGD par `jax.tree.map` au sein d'un unique exécutable XLA lancé en un seul appel :

<!--en:d0322705-->
- **Conforme à l'estimation théorique de $0.25\text{ ms}$ :** le pas compilé s'exécute en $\sim 0.25\text{ ms}$, soit environ **$100\times$ plus vite** que l'ordonnancement JAX immédiat sans compilation, et devient rentable en quelques centaines de pas seulement.

<!--en:7a6b5f11-->
::: {.slide title="Seuil de rentabilité n* de la compilation"}

<!--en:1daffbcc-->
[Amortir le temps de compilation]{.kicker}

<!--en:1e58277c-->
Comme la capture de graphe, l'optimisation et la génération de code des noyaux exigent un temps réel initial $t_{\textrm{compile}}$ au premier pas, la compilation n'est rentable qu'au-delà de $n^*$ pas :

<!--en:38972ab9-->
- **Exemple chiffré :** si la compilation prend $t_{\textrm{compile}} = 30\text{ s}$ et économise $t_{\textrm{eager}} - t_{\textrm{compiled}} = 10\text{ ms/step}$, le seuil de rentabilité est atteint à $n^* = 3{,}000\text{ steps}$, quantité négligeable face à un entraînement de $100{,}000$ pas mais déficitaire sur une évaluation rapide de $200$ pas.

<!--en:8f28f083-->
- **Caches persistants de compilation :** les compilateurs peuvent enregistrer les binaires compilés sur disque, réduisant $t_{\textrm{compile}}$ lors des exécutions suivantes de plusieurs dizaines de secondes à une fraction de seconde.

<!--en:38d8e85d-->
::: {.slide title="Quand la fusion ne suffit plus : surcoût de lancement des couches fines"}

<!--en:f9da750b-->
[Régime dominé par les lancements]{.kicker}

<!--en:1bd5f11e-->
La fusion d'opérateurs ne peut pas fusionner des multiplications matricielles consécutives. Soit un réseau de 60 couches linéaires $256 \times 256$ à activations $\tanh$ sur un lot $B = 64$ ($120$ opérations par passe avant) :

<!--en:2a0089e8-->
- **Travail du périphérique par couche ($\sim 4\text{--}5\,\mu\text{s}$) :** chaque couche exécute $2 \cdot 64 \cdot 256^2 = 8.4 \times 10^6\text{ FLOPs}$ et déplace $384\text{ KiB}$ ($< 0.5\,\mu\text{s}$ selon la roofline, mais $\sim 1\text{--}3\,\mu\text{s}$ par noyau au-dessus du plancher matériel de démarrage, à raison de $2\text{--}3$ noyaux par couche).

<!--en:2482d0b0-->
- **Coût de lancement hôte ($120\,h$) :** lancer ces $120\text{--}180$ noyaux un par un depuis Python coûte $\gtrsim 2\text{ ms}$ de temps hôte contre $\sim 0.3\text{ ms}$ de travail GPU, laissant le GPU inactif $\sim 85\%$ du temps.

<!--en:3a052097-->
::: {.slide title="Graphes CUDA : enregistrer une fois, rejouer en un lancement hôte"}

<!--en:5f680546-->
[Rejeu de noyaux]{.kicker}

<!--en:e0b06ad8-->
- **Phase de capture :** une exécution d'échauffement sur un flux dédié enregistre chaque descripteur de noyau, chaque géométrie de grille et chaque pointeur mémoire GPU exact dans un graphe statique.

<!--en:857648b6-->
- **Phase de rejeu (`cudaGraphLaunch`) :** un unique appel CPU transmet l'intégralité du graphe de plus de 60 noyaux à l'ordonnanceur matériel du GPU, éliminant le surcoût Python et pilote $h$ par noyau.

<!--en:fc774bb0-->
- **Contrat statique :** les formes et les adresses de tampons sont figées ; aucune forme dynamique ni barrière de synchronisation hôte (`item()`, `print`) n'est permise à l'intérieur du graphe.

<!--en:c400a1d0-->
::: {.slide title="Le rejeu de graphe CUDA accélère de 7× l'empilement à 60 couches" only="pytorch"}

<!--en:cdf86c15-->
[Mesurer le rejeu]{.kicker}

<!--en:5ddde116-->
Comparer `eager`, `torch.compile` par défaut (`fused`) et `torch.compile(..., mode='reduce-overhead')` (`replayed`) sur l'empilement à 60 couches permet d'isoler l'effet du rejeu de celui de la fusion :

<!--en:432b7d5a-->
Par défaut, `torch.compile` ne laisse le GPU actif que pendant $\sim 15\%$ de l'appel car Python continue de lancer un par un les noyaux cuBLAS et Triton de chaque couche ; `mode='reduce-overhead'` rejoue tous les noyaux en un seul lancement, divisant la durée d'appel par **$7\times$** pour rejoindre le temps d'activité GPU de $\sim 0.3\text{ ms}$.

<!--en:770dd06d-->
::: {.slide title="Les tampons de commandes XLA accélèrent de 30× l'empilement à 60 couches" only="jax"}

<!--en:cdf86c15-2-->
[Mesurer le rejeu]{.kicker}

<!--en:df320349-->
Dans JAX, `jax.jit` fusionne directement chaque $\tanh$ dans le noyau du produit matriciel suivant et rejoue la séquence compilée via un tampon de commandes XLA (graphe CUDA) :

<!--en:48aed660-->
Un seul appel Python ordonnance l'ensemble des 60 couches en $0.25\text{ ms}$ ($\sim 2\,\mu\text{s}$ par opération, maintenant le GPU occupé pendant $95\%$ de l'appel), soit environ **$30\times$ plus vite** que l'ordonnancement immédiat couche par couche.

<!--en:ab0b7e60-->
::: {.slide title="Rejouer le pas d'entraînement du MLP en moins de 1 milliseconde" only="pytorch"}

<!--en:8d056c00-->
[Rejeu d'un pas]{.kicker}

<!--en:a4acdd5a-->
Appliquer `mode='reduce-overhead'` au pas d'entraînement du MLP à 4 couches enregistre des graphes CUDA pour le graphe avant/arrière et le graphe de mise à jour, abaissant la durée du pas sous la milliseconde :

<!--en:3bf48f5a-->
- **Écart résiduel :** le GPU travaille pendant les $0.25\text{ ms}$ prédits, tandis que les $\sim 0.5\text{ ms}$ restants sont passés dans Python à la rupture de graphe `autograd.grad` séparant les deux graphes rejoués.

<!--en:467c6b09-->
::: {.slide title="Quand ne pas compiler : modes d'échec pratiques"}

<!--en:aa8e1c30-->
[Pièges pratiques]{.kicker}

<!--en:b933f104-->
Avant de compiler un modèle ou un pas d'entraînement, vérifier quatre situations défavorables :

<!--en:572685f2-->
- **Exécutions courtes ($N_{\textrm{steps}} < n^*$) :** si un script n'exécute que quelques dizaines de lots d'évaluation, le temps de compilation $t_{\textrm{compile}}$ dépassera le gain total d'exécution.

<!--en:d63c5674-->
- **Formes variables à chaque pas :** appeler une fonction compilée sur une séquence qui s'allonge de $1$ jeton à chaque pas provoque des recompilations incessantes en l'absence de remplissage par paliers fixes.

<!--en:f94069f3-->
- **Lectures hôte et journalisation dans le graphe :** appeler `print(loss)` ou `if loss.item() < 0.1:` au cœur du pas compilé force des ruptures de graphe ou des erreurs de traçage ; maintenir la journalisation hors de la fonction compilée.

<!--en:1f035f14-->
- **Débogage pas à pas :** les piles d'appels et points d'arrêt dans des noyaux fusionnés ne correspondent plus ligne par ligne au code Python ; toujours valider d'abord l'exactitude numérique en mode immédiat.

<!--en:3add741d-->
::: {.slide title="Vérification des acquis : gains de fusion, rejeu et remplissage"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:39d9d799-->
Vérifier ces principes sur trois scénarios de conception de compilateur :

<!--en:f0114d27-->
1. Un softmax par ligne sur une matrice `float32` de taille $R \times d$ s'exécute en mode immédiat en $5$ noyaux : `m = max(x)` (1 lecture), `y = x - m` (1 lecture, 1 écriture), `e = exp(y)` (1 lecture, 1 écriture), `s = sum(e)` (1 lecture), `p = e / s` (1 lecture, 1 écriture). En supposant que chaque ligne tienne en SRAM sur puce, quelle accélération sur le trafic mémoire apporte la fusion du softmax en 1 seul noyau ?

<!--en:75bb7db9-->
2. Un pas lance $400$ petits noyaux avec une latence d'ordonnancement hôte $h = 8\,\mu\text{s}$ chacun, tandis que le temps cumulé d'exécution des noyaux sur le GPU vaut $1.5\text{ ms}$. Quel régime limite la performance, et quelle est l'accélération maximale offerte par le rejeu d'un graphe CUDA ?

<!--en:975ef343-->
3. Un pas consiste en un unique produit matriciel $8192 \times 8192$ en `bfloat16`. Quel gain de vitesse apportera sa compilation ?

<!--en:557b98b6-->
**Réponses :**

<!--en:e0349d1b-->
1. **Accélération de $\mathbf{4\times}$ :** les 5 noyaux immédiats effectuent $5\text{ reads} + 3\text{ writes} = 8 Rd$ transferts (en négligeant les scalaires par ligne en $O(R)$) ; une réduction unique fusionnée en SRAM n'effectue que $1\text{ read} + 1\text{ write} = 2 Rd$ transferts ($8/2 = 4\times$).

<!--en:51d80e70-->
2. **Limité par le surcoût de lancement :** l'ordonnancement hôte prend $400 \times 8\,\mu\text{s} = 3.2\text{ ms} > 1.5\text{ ms}$. Le rejeu de graphe CUDA ramène l'ordonnancement hôte à un seul lancement, réduisant la durée du pas de $3.2\text{ ms} \to 1.5\text{ ms}$ (**accélération $\approx 2.1\times$**).

<!--en:659f4fa9-->
3. **$1.0\times$ (aucune accélération) :** le GEMM $8192^2$ est déjà limité par le calcul près de $165\text{ TFLOP/s}$ au sein d'un unique noyau cuBLAS ; il n'y a ni transferts terme à terme à fusionner ni temps morts de lancement à masquer.

<!--en:f4457fb8-->
::: {.slide title="Résumé : capture de graphe, fusion d'opérateurs et rejeu" only="pytorch"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:563b900a-->
| Mécanisme du compilateur | Régime cible | Principe | Repère chiffré du chapitre |

<!--en:8263733d-->
| **Traçage symbolique** | Prérequis | Exécute Python une fois sur des espaces réservés forme/dtype (`TorchDynamo`) | Capture les boucles statiques ; les branchements sur valeurs exigent `torch.where` ou `torch.cond` |

<!--en:59a0788b-->
| **Spécialisation aux formes** | Prérequis | Adapte la taille des tuiles aux formes d'entrée (gardes `SymInt`) | Compléter ou regrouper par paliers les séquences irrégulières pour éviter de recompiler |

<!--en:7daea1cf-->
| **Fusion d'opérateurs** | **Limité par la bande passante** | Fusionne chaînes terme à terme et réductions SRAM en 1 lecture + 1 écriture DRAM | Trafic de `gelu_ish` (8 opérations) réduit de $18 \to 2$ tableaux (**gain de $9\times$**) |

<!--en:dc4b89d7-->
| **Rejeu de graphe CUDA** | **Limité par les lancements** | Enregistre descripteurs de noyaux et pointeurs ; rejoue le tout en 1 appel hôte | Empilement de 60 couches de largeur 256 accéléré de **$7\times$** |

<!--en:b65fbe32-->
| **Seuil de rentabilité $n^*$** | Critère de coût | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | Amortit un coût de compilation de plusieurs secondes sur $> 10^3$ pas d'entraînement |

<!--en:6cd48167-->
::: {.slide title="Résumé : capture de graphe, fusion d'opérateurs et rejeu" only="jax"}

<!--en:c5a222f8-2-->
[Points clés]{.kicker}

<!--en:563b900a-2-->
| Mécanisme du compilateur | Régime cible | Principe | Repère chiffré du chapitre |

<!--en:b929d424-->
| **Traçage symbolique** | Prérequis | Exécute Python une fois sur des espaces réservés forme/dtype (`jaxpr`) | Capture les boucles statiques ; les branchements sur valeurs exigent `lax.select` ou `lax.cond` |

<!--en:1d31f496-->
| **Spécialisation aux formes** | Prérequis | Adapte la taille des tuiles aux formes d'entrée (cache de formes statiques) | Compléter ou regrouper par paliers les séquences irrégulières pour éviter de recompiler |

<!--en:7daea1cf-2-->
| **Fusion d'opérateurs** | **Limité par la bande passante** | Fusionne chaînes terme à terme et réductions SRAM en 1 lecture + 1 écriture DRAM | Trafic de `gelu_ish` (8 opérations) réduit de $18 \to 2$ tableaux (**gain de $9\times$**) |

<!--en:d373e0ed-->
| **Rejeu de graphe CUDA** | **Limité par les lancements** | Enregistre descripteurs de noyaux et pointeurs ; rejoue le tout en 1 appel hôte | Empilement de 60 couches de largeur 256 accéléré de **$30\times$** |

<!--en:b65fbe32-2-->
| **Seuil de rentabilité $n^*$** | Critère de coût | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | Amortit un coût de compilation de plusieurs secondes sur $> 10^3$ pas d'entraînement |
