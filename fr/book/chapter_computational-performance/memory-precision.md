<!--en:9804346c-->
# Mémoire et précision

<!--en:1b1b676a-->
Les sections précédentes portaient sur la vitesse d'exécution d'un pas d'entraînement ; or un pas qui ne tient pas dans la mémoire du GPU ne s'exécute pas du tout. Notre GPT de 1 milliard de paramètres entraîné avec Adam en fp32 stocke 4 valeurs fp32 par paramètre – le poids, son gradient et les deux estimations de moments d'Adam – consommant $16N \approx 15.1$ Gio sur les 24 Gio d'une RTX 4090 avant même d'avoir lu le moindre *jeton* (token). Les quelque 9 Gio restants doivent accueillir les *activations* conservées lors de la passe avant pour la rétropropagation, qui occupent plusieurs mégaoctets par jeton. Il en résulte que seules 2 ou 3 séquences de 1024 jetons tiennent sur la carte, alors que les grands modèles de langage s'entraînent sur des lots globaux d'un demi-million à plusieurs millions de jetons :cite:`brown2020language`.

<!--en:08d5b1b3-->
L'empreinte mémoire d'un pas d'entraînement se compose d'un terme fixe lié aux paramètres, proportionnel à $N$, et d'un terme d'activations, proportionnel au nombre de jetons $n$. Dans cette section, nous décomptons ces deux termes pour notre GPT, confrontons ce décompte au pic de mémoire mesuré et étudions trois techniques agissant sur le terme d'activations ou sur la taille du micro-lot : la *précision mixte* (calculer sur 16 bits), la *sauvegarde sélective des activations* (qui recalcule les activations durant la passe arrière au lieu de les stocker) et l'*accumulation de gradients* (qui découpe un grand lot global en micro-lots séquentiels). Aucune de ces trois méthodes ne réduit les $16N$ octets de l'état des paramètres ; répartir cet état entre plusieurs GPU fait l'objet de la :numref:`sec_sharding`.

<!--en:4706dd73-->
## Mémoire d'un pas d'entraînement

<!--en:85e21b5b-->
### Mémoire par paramètre

<!--en:0858951e-->
La mémoire consacrée aux paramètres dépend de l'optimiseur : la SGD simple en fp32 stocke un poids et un gradient (8 octets/paramètre), la SGD avec momentum ajoute une vitesse (12 octets), et Adam stocke deux estimations de moments (**16 octets/paramètre**, :numref:`subsec_memory_during_training`). L'entraînement en précision mixte conserve ces quatre tableaux en fp32 et maintient une copie des poids sur 16 bits pendant le pas (**18 octets/paramètre**).

<!--en:b0871f33-->
Notre modèle de référence est `d2l.GPT` (:numref:`sec_gpt`) de largeur $d = 2048$, avec 16 têtes, $L = 18$ blocs SwiGLU à pré-normalisation, un vocabulaire $V = 50{,}257$ et des *plongements* (embeddings) positionnels appris. Chaque bloc renferme environ $12d^2 \approx 50$ millions de paramètres (environ 0,9 milliard sur l'ensemble des 18 blocs, plus environ 0,1 milliard dans le plongement de jetons partagé). Inspecter le modèle sur un périphérique méta ne stockant que les formes confirme $N$ sans allouer 4 Go de poids (:numref:`subsec_count_without_alloc`) :

<!--en:f27a828b-->
### Mémoire par jeton

<!--en:aa99f4a4-->
Durant la passe avant, les couches conservent les activations intermédiaires nécessaires à la passe arrière ; durant la passe arrière, ces activations sont libérées couche après couche au fur et à mesure que les gradients des paramètres sont produits (:numref:`fig_memory_anatomy`). L'occupation mémoire atteint donc son maximum tout au début de la passe arrière.

<!--en:eb40a02d-->
![Empreinte mémoire d'un pas d'entraînement avec Adam, exprimée en multiples de $4N$ octets. Les poids ($4N$) et les estimations de moments d'Adam ($8N$) persistent pendant tout le pas. Les activations s'accumulent lors de la passe avant puis sont libérées lors de la passe arrière tandis que les gradients ($4N$) apparaissent. La mémoire culmine au début de la passe arrière.](../img/mdl-perf-memory-anatomy.svg)

<!--en:88d1591a-->
Trois règles déterminent ce qu'un bloc transformeur doit sauvegarder pour la rétropropagation :

<!--en:106d41ae-->
1. Une couche linéaire $\mathbf{y} = \mathbf{W}\mathbf{x}$ sauvegarde son entrée $\mathbf{x}$ (puisque $\nabla_{\mathbf{W}} = (\nabla_{\mathbf{y}})\mathbf{x}^\top$).

<!--en:ef0dbfb3-->
2. Une non-linéarité élément par élément $f$ sauvegarde son entrée ou sa sortie.

<!--en:fd2cd25b-->
3. Un produit élément par élément $\mathbf{p} \odot \mathbf{q}$ sauvegarde ses deux facteurs.

<!--en:1a34f87a-->
Décomptons par jeton, en multiples de la largeur $d = 2048$ :

<!--en:6a22f190-->
* **Sous-couche d'attention :** la RMSNorm pré-attention sauvegarde son entrée ($d$) ; la projection QKV sauvegarde la sortie normalisée ($d$) ; l'attention causale fusionnée sauvegarde $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ ($3d$) ainsi que sa sortie ($d$, accompagnée d'un simple facteur scalaire de log-normalisation par tête et par jeton au lieu de la matrice de scores $T \times T$) ; la projection de sortie sauvegarde la sortie de l'attention ($0$ en cas d'alias mémoire, ou $d$ si une copie a lieu lors de la fusion des têtes). Total : $6d\text{--}7d$.

<!--en:618cc827-->
* **Sous-couche FFN SwiGLU :** la RMSNorm pré-FFN sauvegarde son entrée ($d$) ; la projection de porte et la projection montante partagent la sortie normalisée ($d$) ; $\textrm{SiLU}(\mathbf{g})
  \odot \mathbf{u}$ et la projection descendante sauvegardent la porte $\mathbf{g}$, la porte activée $\textrm{SiLU}(\mathbf{g})$, la projection montante $\mathbf{u}$ et leur produit – soit 4 vecteurs de largeur $\tfrac{8}{3}d \approx 10.7d$. Total : environ $12.7d$.

<!--en:0a944e88-->
Au total, un bloc fusionné sauvegarde $18.7d\text{--}19.7d \approx \mathbf{20d}$ valeurs par jeton (**160 Kio** en fp32 à $d = 2048$ ; à comparer au décompte de $16d$ obtenu pour les blocs GPT-3 sans porte par :citet:`Korthikanti.Casper.Lym.ea.2022`). Comme l'attention fusionnée recalcule ses poids $T \times T$ directement sur la puce lors de la passe arrière, aucun terme de ce décompte ne croît avec la longueur de séquence $T$. Enfin, la perte d'entropie croisée sauvegarde $V = 50{,}257$ log-probabilités fp32 par jeton (**196 Kio**), soit davantage qu'un bloc transformeur entier.

<!--en:8e38d508-->
Pour vérifier empiriquement ce décompte, nous définissons d'abord `saved_bytes` afin de totaliser les octets des tenseurs retenus pour la passe arrière de `gpt_loss` :

<!--en:af24509a-->
En évaluant `saved_bytes` sur des modèles GPT à 1 bloc et à 2 blocs pour des tailles du lot $b \in \{1, 2\}$, `bytes_per_token` isole la mémoire marginale des activations par jeton d'un seul bloc transformeur (`block`) de celle des plongements, de la tête de sortie et de la perte (`head`) :

<!--en:411b2c65-->
Comme `scaled_dot_product_attention`, RMSNorm et SiLU s'exécutent sous forme de noyaux fusionnés uniques, PyTorch stocke exactement le minimum théorique : $18.7d$ valeurs (149 Kio) par bloc et 212 Kio pour le plongement, la projection de sortie et la perte.

<!--en:be07bff6-->
Avant la compilation par XLA, `jax.vjp` enregistre $29.0d$ valeurs (232 Kio) par bloc, car `nnx.RMSNorm` et `jax.nn.silu` sont écrits sous forme d'expressions composées élément par élément dont les tableaux intermédiaires subsistent dans les résidus VJP bruts. Savoir si le programme compilé les conserve tous relève du plan mémoire de XLA, que nous consultons plus loin.

<!--en:0b255017-->
### Le budget mémoire

<!--en:7a2b720e-->
En combinant l'état des paramètres ($16N$ octets lorsque les gradients persistent d'un micro-lot au suivant) avec $a$ octets par jeton et par bloc et $a_\textrm{out}$ octets par jeton pour le plongement, la tête de sortie et la perte, on obtient le budget mémoire d'un pas portant sur $n$ jetons :

<!--en:a6e49bce-->
Pour notre GPT à 18 blocs sur une carte de 24 Gio ($16N = 15.1$ Gio, laissant 8,9 Gio pour les activations), le décompte brut prédit :

<!--en:da210c66-->
$La + a_\textrm{out} \approx 2.8$ Mio/jeton (environ 3200 jetons, soit 3 séquences de 1024).

<!--en:0ce8986b-->
$La + a_\textrm{out} \approx 4.3$ Mio/jeton (environ 2100 jetons, soit 2 séquences de 1024).

<!--en:61553658-->
### Pic de mémoire mesuré

<!--en:fe8cd518-->
Pour observer ce que la passe arrière alloue temporairement en sus des activations sauvegardées, nous mesurons le pic de mémoire au-delà des poids sur une version à 2 blocs de notre GPT, de 1024 à 8192 jetons.

<!--en:bc769094-->
Aux petites tailles, les surcoûts fixes restent visibles. Dès qu'ils deviennent négligeables, le pic croît proportionnellement au nombre de jetons, et la croissance par jeton constitue la grandeur à comparer à notre décompte.

<!--en:ba423f7c-->
Le pic mesuré augmente d'environ 905 Kio par jeton, soit 393 Kio de plus que les 511 Kio décomptés. Cet excédent survient tout au début de la passe arrière, alors que toutes les activations de la passe avant sont encore actives : la rétropropagation de l'entropie croisée matérialise le gradient par rapport aux log-probabilités ainsi que le gradient par rapport aux logits, soit 2 tenseurs temporaires de $V = 50{,}257$ valeurs fp32 par jeton ($8V \approx 393$ Kio/jeton au-dessus du décompte des tenseurs sauvegardés).

<!--en:6bbad403-->
De 4096 à 8192 jetons, le pic planifié par XLA croît d'environ 690 Kio par jeton, valeur identique aux 692 Kio du décompte VJP brut. Le programme compilé requiert donc autant de mémoire par jeton que ce qu'avait enregistré `jax.vjp`, sans surcoût mesurable au niveau de la perte, si bien que ce décompte peut directement servir de budget.

<!--en:aa013246-->
Nous pouvons visualiser la chronologie complète des allocations d'un pas d'Adam sur 4096 jetons grâce à l'API d'historique de l'allocateur de PyTorch :

<!--en:c11a5f45-->
Cumuler les variations signées d'octets (`alloc` moins `free_completed`) le long de `trace` et segmenter selon `forward_end` et `backward_end` permet de tracer la trajectoire de la mémoire vive à travers les 3 phases du pas :

<!--en:9e9f3465-->
La trace démarre à $12N$ (poids et deux moments d'Adam), monte linéairement au fil des blocs durant la passe avant, présente un pic au niveau des logits et de l'amorce de la passe arrière, puis redescend par paliers à mesure que les activations sont libérées et les gradients alloués.

<!--en:79bbe576-->
## Précision mixte

<!--en:cd8e49be-->
L'entraînement en précision mixte (:numref:`sec_numerics`) maintient en fp32 les poids maîtres, les gradients, les moments de l'optimiseur, les normalisations, le flux résiduel et la perte, tout en exécutant les multiplications matricielles et les activations intermédiaires en virgule flottante sur 16 bits (bf16, qui partage la plage d'exposants sur 8 bits de fp32 et ne requiert aucune mise à l'échelle de la perte, ou fp16 avec mise à l'échelle de la perte, :numref:`subsec_loss_scaling`).

<!--en:a4c55054-->
Comme les 2 entrées du flux résiduel alimentant les normalisations d'un bloc restent en fp32 (4 octets) tandis que les 18 autres valeurs parmi les ~$20d$ sauvegardées par bloc passent en bf16 (2 octets), les activations sauvegardées d'un bloc sont ramenées à environ $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$ de leur volume en fp32 :

<!--en:1b9e8559-->
Un bloc descend ainsi à une fraction $0.58\text{--}0.60$ de ses octets d'activations en fp32. Toutefois, conserver des copies bf16 des poids pendant le pas porte la mémoire fixe des paramètres de $16N = 15.1$ Gio à $18N = 17.0$ Gio, ne laissant plus que 7,0 Gio pour les activations. L'économie réalisée sur les activations et le surcoût des copies de poids se compensent largement, ce qui n'accroît la capacité maximale en jetons sur une carte de 24 Gio que de 15 à 27 %.

<!--en:e4019812-->
L'intérêt premier de la précision mixte bf16 réside dans la vitesse plutôt que dans la capacité : sur la RTX 4090, les cœurs tensoriels en bf16 tournent à 165 TFLOP/s, soit le double des 82,6 TFLOP/s de tf32 et de fp32. Pour dissocier l'effet des cœurs tensoriels (tf32 contre fp32 scalaire) de celui des opérandes sur 16 bits (bf16 contre tf32), nous chronométrons un pas de SGD d'un MLP à 3 couches de largeur 8192, limité par le calcul, sur un lot de 2048 exemples ($1.1 \times 10^{12}$ FLOP/pas : plancher roofline de 13,3 ms à 82,6 TFLOP/s et de 6,7 ms à 165 TFLOP/s, plus environ 1,3 ms pour la mise à jour SGD limitée par la bande passante mémoire).

<!--en:e44d74d0-->
Décomptons ensuite le nombre exact d'opérations multiplication-accumulation (`macs`) et le total de `flops` pour les produits matriciels des passes avant et arrière du MLP, puis définissons `report` afin d'évaluer chaque format de précision en millisecondes et en TFLOP/s :

<!--en:c8b05511-->
Exécutons maintenant `report` pour les modes `'fp32'` scalaire strict, `'tf32'` sur cœurs tensoriels et `'bf16'` en précision mixte :

<!--en:6f1afe07-->
Le vrai fp32 sur les unités scalaires atteint environ 60 % de sa crête de 82,6 TFLOP/s, car chaque multiplication-addition entre en concurrence avec les calculs d'adresses pour les créneaux d'émission d'instructions ; le mode tf32 sur les cœurs tensoriels atteint environ 90 % de cette même crête, réduisant d'un tiers la durée du pas sans modifier les types stockés en mémoire. Passer de tf32 à bf16 accélère le pas d'un facteur supplémentaire de $1.5\text{--}1.75\times$ (proche du plancher de $6.7 + 1.3 = 8.0$ ms incluant la mise à jour, puisque la mise à jour SGD en fp32 et les conversions de poids ne diminuent pas).

<!--en:bbf3745d-->
## Sauvegarde sélective des activations

<!--en:ad36e6e4-->
Pour multiplier le nombre de jetons pouvant tenir sur une carte, un pas doit stocker moins d'activations. La *sauvegarde sélective des activations* (:numref:`subsec_activation_checkpointing`, :cite:`Chen.Xu.Zhang.ea.2016`) ne conserve que l'entrée de chaque bloc transformeur ($d$ valeurs fp32, soit $4d$ octets par jeton) lors de la passe avant et recalcule les activations internes d'un bloc à la fois au cours de la passe arrière. Elle échange ainsi une passe avant supplémentaire (environ 33 % de calcul en plus, soit $8N$ FLOP/jeton au lieu de $6N$) contre une réduction du pic mémoire par jeton sur les $L$ blocs, qui passe de $L a + a_\textrm{out} + \Delta$ à au plus

<!--en:7bc14ba6-->
où $a$ correspond à l'unique bloc en cours de recalcul et $\Delta$ désigne l'excédent du pic mesuré au-dessus du décompte théorique (:numref:`subsec_mp-measuring`).

<!--en:02e06fd9-->
Avec une sauvegarde sélective bloc par bloc, les 18 blocs réunis ne stockent plus que $18 \times 8 = 144$ Kio/jeton (moins que la couche de sortie et la perte à elles seules), faisant plus que tripler le budget en jetons (jusqu'à 10 000–15 000 jetons). Remarquons qu'en présence de sauvegarde sélective, le mode bf16 accueille en réalité *moins* de jetons que fp32 : les $2N$ octets supplémentaires des copies de poids bf16, conjugués (dans PyTorch) à une couche de sortie et une perte plus volumineuses en bf16, l'emportent sur l'économie d'activations réalisée sur l'unique bloc recalculé. À ce stade, les logits de sortie et la perte d'entropie croisée dominent la mémoire par jeton ; calculer la projection de sortie et la perte par blocs de jetons à l'intérieur d'une sauvegarde sélective dédiée élimine ce goulet d'étranglement pour seulement $2dV / (6N) \approx 3\%$ de FLOP supplémentaires (exercice :exref:`ex_mp-chunked-loss`).

<!--en:3c1a4739-->
Mesurons la sauvegarde sélective par bloc sur un empilement de 4 blocs avec 2 séquences de 1024 jetons (qui doit stocker $5 \times 4d = 40$ Kio/jeton répartis sur les 4 entrées de blocs et la sortie finale) :

<!--en:05212c61-->
La sauvegarde sélective ramène exactement les tenseurs stockés aux 40 Kio/jeton prédits, abaisse fortement le pic de mémoire des activations et n'allonge la durée du pas que d'environ 25 % (en deçà de la borne de 33 % correspondant à une passe avant complète). Plutôt que de recalculer un bloc entier, le *recalcul ciblé* (selective recomputation, :cite:`Korthikanti.Casper.Lym.ea.2022`) sauvegarde les sorties des coûteuses multiplications matricielles et ne recalcule que les activations élément par élément peu coûteuses telles que le produit de porte de SwiGLU (exercice :exref:`ex_mp-selective`).

<!--en:5e8834c9-->
## Accumulation de gradients

<!--en:1f014ea7-->
Pour atteindre un lot global $B_\textrm{global} = m \, B_\textrm{micro}$ de plusieurs centaines de milliers de jetons sans stocker davantage d'activations, l'*accumulation de gradients* découpe le lot global en $m$ micro-lots séquentiels, cumule leurs gradients (en divisant la perte moyenne de chaque micro-lot par $m$) et n'exécute la mise à jour de l'optimiseur qu'une seule fois à la fin.

<!--en:4cb30a07-->
Bien que l'accumulation de gradients exécute exactement le même volume arithmétique qu'un unique grand lot, chaque micro-lot au-delà du premier doit relire l'accumulateur courant et le nouveau gradient puis réécrire leur somme ($12N$ octets de trafic mémoire), tandis que le micro-lot lui-même effectue $6Nn$ FLOP sur $n$ jetons. Rapporté au temps de calcul à la puissance de crête, ce trafic d'accumulation représente un surcoût relatif de

<!--en:45e40acb-->
où $I^* = P/\beta$ est le point de crête (:numref:`sec_perf_model`). En tf32 ($I^* = 82$) avec des micro-lots de $n = 1{,}024$ jetons, ce surcoût atteint environ 16 % sur chacun des $m - 1$ micro-lots d'accumulation ; à $n = 4{,}096$ jetons, il tombe à 4 %.

<!--en:bf3c5453-->
Nous vérifions à la fois l'équivalence numérique et l'incidence sur la mémoire et la durée à l'aide de notre GPT à 2 blocs pour 4096 jetons traités en 1 lot unique, puis en $m = 4$ micro-lots de 1024 jetons :

<!--en:31bd2f6f-->
Le pic de mémoire au-delà des poids diminue d'environ moitié (puisque les $4N = 0.77$ Gio de gradients persistants demeurent alloués d'un micro-lot au suivant tandis que la mémoire des activations est divisée par quatre), et la durée du pas s'allonge de 10 à 20 % en raison des additions dans l'accumulateur et d'un rendement légèrement moindre des cœurs tensoriels sur des micro-lots plus petits. Le micro-lot optimal est donc toujours le plus grand qui tienne en mémoire.

<!--en:e9e15d84-->
## Choisir une technique d'économie mémoire

<!--en:f6230ec4-->
Le :numref:`tab_mp-techniques` récapitule les techniques de gestion mémoire selon le symptôme qui appelle chacune d'elles.

<!--en:f18fdde4-->
:Techniques d'économie mémoire classées par symptôme, avec leur effet sur l':eqref:`eq_mp-budget` et leur coût.

<!--en:1f1ef127-->
| symptôme | technique | effet sur la mémoire | coût |

<!--en:7dea8a7f-->
| les produits matriciels dominent le pas | précision mixte bf16 | activations $\times 0.6$, état fixe $+2N$ pour les copies de poids | arrondi sur mantisse de 8 bits (fp16 requiert en outre une mise à l'échelle de la perte) |

<!--en:e53d652a-->
| un micro-lot utile ne tient pas | sauvegarde sélective des activations | activations stockées par bloc ramenées de $a$ à $4d$ octets/jeton | une passe avant supplémentaire (~25–33 % de temps en plus) |

<!--en:bb4dd239-->
| la couche de sortie et la perte dominent | perte d'entropie croisée par blocs | $a_\textrm{out}$ et $\Delta$ limités à un seul bloc de jetons à la fois | une passe supplémentaire dans la projection de sortie (~3 % de FLOP) |

<!--en:a1b222f3-->
| le lot global dépasse la capacité d'un micro-lot | accumulation de gradients | aucun gain par micro-lot ; le lot global est multiplié par $m$ | trafic d'accumulation $2I^*/n$ ; relecture des poids à chaque micro-lot |

<!--en:c352707d-->
| l'état des paramètres $16N$ sature à lui seul la carte | partitionnement des poids, gradients et état de l'optimiseur (:numref:`sec_sharding`) | $16N/k$ sur chacun des $k$ GPU | communications collectives inter-GPU |

<!--en:f5931152-->
Pour notre GPT de 1 milliard de paramètres sur une seule RTX 4090, la précision mixte bf16 fait tenir 2 ou 3 séquences de 1024 jetons sans sauvegarde sélective, et l'accumulation de 256 micro-lots permet d'atteindre un lot global de 524 288 jetons. À raison de $6N$ FLOP/jeton, cependant, un pas global exige $3.2 \times 10^{15}$ FLOP – soit au moins 19 s par pas sur une seule carte, ou plus de 3 semaines pour 100 000 pas (52 milliards de jetons). Un seul GPU suffit à contenir un pas de notre GPT, mais mener l'entraînement à son terme impose de recourir à plusieurs GPU (:numref:`sec_multi_gpu`).

<!--en:30ac03ff-->
## Résumé

<!--en:6d3927bb-->
L'occupation mémoire d'un pas d'entraînement se décompose en un terme fixe lié aux paramètres ($16N$ octets pour Adam en fp32, $18N$ avec les copies de poids en bf16) et un terme d'activations proportionnel au nombre de jetons. En vertu de trois règles de dérivation (les couches linéaires conservent leurs entrées, les fonctions élément par élément leurs entrées ou leurs sorties, et les produits leurs deux facteurs), un bloc transformeur SwiGLU fusionné stocke environ $20d$ valeurs par jeton et la perte d'entropie croisée stocke $V$ log-probabilités ; le pic effectif peut dépasser ce décompte à cause des tenseurs temporaires de rétropropagation au niveau de la perte, raison pour laquelle nous le mesurons directement. La précision mixte accélère les produits matriciels sur les cœurs tensoriels tout en laissant la capacité mémoire totale quasi inchangée ; la sauvegarde sélective des activations ne conserve que les entrées des blocs ($4d$ octets/jeton) au prix d'environ 25 % de temps supplémentaire ; enfin, l'accumulation de gradients construit de grands lots globaux à partir de micro-lots tenant en mémoire, moyennant une fraction de trafic d'accumulation égale à $2I^*/n$.

<!--en:2294243a-->
## Exercices

<!--en:6a9ac8d8-->
1. **Où se situe le pic mémoire.** La :numref:`fig_memory_anatomy` place le pic d'un pas d'entraînement au tout début de la passe arrière. Considérez un empilement de $n$ couches identiques dont les paramètres occupent chacun $w$ octets et dont la passe avant stocke $a$ octets d'activations. Supposez qu'aucun gradient n'existe au démarrage de la passe arrière et que la rétropropagation à travers chaque couche libère ses $a$ octets d'activations tout en allouant $w$ octets de gradients de paramètres.
    1. Exprimez le volume d'octets détenu par les activations et les gradients après que la passe arrière a traité $j$ des $n$ couches. Montrez que le pic se situe au début de la passe arrière lorsque $a > w$ et à la fin de celle-ci lorsque $a < w$.
    1. Un bloc du GPT étudié contient environ $12d^2$ paramètres et stocke environ $20d$ valeurs fp32 par jeton. Au-delà de quel nombre de jetons par pas le pic se situe-t-il au début de la passe arrière ?
    1. Sous accumulation de gradients sur $m$ micro-lots, les gradients du premier micro-lot demeurent alloués pendant l'exécution des micro-lots suivants. Déterminez le pic mémoire avec accumulation ainsi que les valeurs de $m$ pour lesquelles l'accumulation abaisse ce pic en dessous de celui d'un pas unique sur le lot complet.
   :exlabel:`ex_mp-peak`

<!--en:39dc01fc-->
2. [code] **Mémoire du pas de l'optimiseur.** Construisez le GPT à 2 blocs de la :numref:`subsec_mp-measuring` avec 3 configurations de `torch.optim.Adam` : `foreach=False`, la configuration par défaut et `fused=True`.
    1. Exécutez 2 pas avec chaque optimiseur. Lors du second pas, mesurez le pic d'octets supplémentaires alloués pendant `opt.step()`, exprimé en multiples de la taille des gradients $4N$.
    1. Expliquez ces 3 mesures à partir de la façon dont chaque implémentation met à jour les tenseurs de paramètres (un tenseur à la fois, opérations élément par élément groupées multi-tenseurs, ou noyau unique fusionné). Dans quel cas le pas de l'optimiseur peut-il fixer le pic global d'un pas d'entraînement ?

<!--en:7183ce76-->
2. [code] **Mémoire du pas de l'optimiseur.** Étendez le calcul compilé du gradient de la :numref:`subsec_mp-measuring` en une mise à jour complète d'Adam à l'aide de `optax.adam`.
    1. Compilez le pas pour 512 jetons et relevez `argument_size_in_bytes`, `output_size_in_bytes` et `temp_size_in_bytes` fournis par `memory_analysis()`, exprimés en multiples de $4N$.
    1. Recompilez avec `donate_argnums` couvrant les paramètres et l'état de l'optimiseur, relevez `alias_size_in_bytes` et expliquez comment la donation de tampons modifie le pic de mémoire.

<!--en:c12d2ed9-->
3. **Écrêtage du gradient sous accumulation.** L'écrêtage du gradient à la norme $\tau$ remplace $\mathbf{g}$ par $\mathbf{g} \min(1, \tau / \|\mathbf{g}\|)$. Soient $\mathbf{g}_1, \ldots, \mathbf{g}_m$ les gradients des micro-lots mis à l'échelle par $1/m$ de sorte que leur somme $\mathbf{g}$ corresponde au gradient du lot global.
    1. Si une boucle écrête chaque $\mathbf{g}_i$ avant de l'ajouter à l'accumulateur, quelle est la norme maximale que peut atteindre le gradient accumulé, et dans quel cas l'écrêtage par micro-lot coïncide-t-il avec l'écrêtage global ?
    1. Sous mise à l'échelle de la perte en fp16 par un facteur $S$, l'accumulateur contient $S \mathbf{g}$ à l'issue du dernier micro-lot. Dans quel ordre la boucle doit-elle diviser par $S$, écrêter et appliquer le pas de l'optimiseur ? Que se passe-t-il de travers si $S$ change entre deux micro-lots ?

<!--en:f0c6f35e-->
4. [code] **Fenêtre des gradients en fp16.** ● L'exposant sur 5 bits du format fp16 lui confère des nombres normaux de $2^{-14}$ à 65 504 et des nombres sous-normaux jusqu'à $2^{-24}$. La mise à l'échelle de la perte :cite:`Micikevicius.Narang.Alben.ea.2018` multiplie la perte par $S$ avant `backward()` et divise les gradients par $S$ ensuite. En utilisant `mlp`, `X_mlp` et `y_mlp` de la :numref:`subsec_mp-mixed` avec des gradients de référence en vrai fp32 :
    1. Tracez un histogramme de $\log_2 |g|$ sur l'ensemble des coefficients non nuls du gradient de référence et déterminez les facteurs d'échelle $S$ qui placent 99,9 % des coefficients mis à l'échelle $Sg$ dans la plage normale de fp16.
    1. Pour $S = 2^0, 2^2, \ldots, 2^{24}$, calculez les gradients sous `torch.autocast('cuda', dtype=torch.float16)`, divisez-les par $S$ et tracez l'erreur relative $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$. Répétez l'expérience avec `torch.bfloat16`. Dans quelle fenêtre de valeurs de $S$ le format fp16 est-il plus précis que bf16, et pourquoi ?
    1. Comment la fenêtre valide de $S$ se décale-t-elle lorsque la taille du lot passe de 2048 à 32 768 ?

<!--en:3a0107f7-->
4. [code] **Fenêtre des gradients en fp16.** ● L'exposant sur 5 bits du format fp16 lui confère des nombres normaux de $2^{-14}$ à 65 504 et des nombres sous-normaux jusqu'à $2^{-24}$. La mise à l'échelle de la perte :cite:`Micikevicius.Narang.Alben.ea.2018` multiplie la perte par $S$ avant la dérivation et divise les gradients par $S$ ensuite. En utilisant `mlp_params`, `X_mlp`, `y_mlp` et `loss_fn` de la :numref:`subsec_mp-mixed` avec des gradients de référence en vrai fp32 :
    1. Tracez un histogramme de $\log_2 |g|$ sur l'ensemble des coefficients non nuls du gradient de référence et déterminez les facteurs d'échelle $S$ qui placent 99,9 % des coefficients mis à l'échelle $Sg$ dans la plage normale de fp16.
    1. Pour $S = 2^0, 2^2, \ldots, 2^{24}$, calculez les gradients en `jnp.float16`, divisez-les par $S$ et tracez l'erreur relative $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$. Répétez l'expérience avec `jnp.bfloat16`. Dans quelle fenêtre de valeurs de $S$ le format fp16 est-il plus précis que bf16, et pourquoi ?
    1. Comment la fenêtre valide de $S$ se décale-t-elle lorsque la taille du lot passe de 2048 à 32 768 ?

<!--en:32a07fbf-->
5. [code] **Recalcul ciblé.** ● La sauvegarde sélective par bloc ne conserve que l'entrée de chaque bloc. Passer `torch.utils.checkpoint.create_selective_checkpoint_contexts` via l'argument `context_fn` de `checkpoint` met en cache les sorties d'opérations choisies (telles que `torch.ops.aten.mm.default`) et recalcule le reste.
    1. Pour un bloc de notre GPT, dressez la liste des tenseurs sauvegardés et des produits matriciels recalculés selon 3 politiques : sauvegarde sélective intégrale par bloc, mise en cache de chaque sortie de `mm`, et mise en cache de toutes les sorties de `mm` à l'exception de la porte et de la projection montante du FFN.
    1. Implémentez ces 2 dernières politiques sur l'empilement de 4 blocs de la :numref:`subsec_mp-checkpointing` et comparez les octets sauvegardés par jeton, le pic de mémoire et la durée du pas.
   :exlabel:`ex_mp-selective`

<!--en:44364a75-->
5. [code] **Recalcul ciblé.** ● `jax.checkpoint` accepte un argument `policy` tel que `jax.checkpoint_policies.dots_with_no_batch_dims_saveable`, qui sauvegarde les sorties des multiplications par des matrices de poids et recalcule les opérations élément par élément.
    1. Pour un bloc de notre GPT, dressez la liste des résidus sauvegardés et des produits matriciels recalculés sans sauvegarde sélective, avec `jax.checkpoint` par défaut et avec `dots_with_no_batch_dims_saveable`, en vérifiant vos résultats à l'aide de `jax.ad_checkpoint.print_saved_residuals`.
    1. Ajoutez cette politique au banc d'essai à 4 blocs de la :numref:`subsec_mp-checkpointing` et comparez les octets sauvegardés par jeton, le pic de mémoire planifié et la durée du pas.
   :exlabel:`ex_mp-selective`

<!--en:46a8d21a-->
6. [extended] **La perte par blocs.** ●● Sous sauvegarde sélective par bloc, la couche de sortie et la perte d'entropie croisée du GPT étudié occupent davantage de mémoire par jeton que les 18 blocs réunis, car la perte matérialise $V = 50{,}257$ log-probabilités et leurs gradients par jeton.
    1. Écrivez la projection de sortie et la perte d'entropie croisée de manière à traiter les jetons par blocs de taille $n_c = 1024$, en enveloppant chaque bloc de jetons dans une sauvegarde sélective afin que les logits et les log-probabilités n'existent que pour un seul bloc à la fois. Vérifiez que la perte et les gradients coïncident avec la version sans découpage.
    1. Prédisez la taille maximale de micro-lot du GPT à 18 blocs sur une carte de 24 Gio en combinant la sauvegarde sélective par bloc et la perte par blocs, puis mesurez la pente mémoire par jeton et la durée du pas sur le GPT à 2 blocs.
   :exlabel:`ex_mp-chunked-loss`

<!--en:3ec681b7-->
[Discussions](https://d2l.discourse.group/t/36790)

<!--en:8963bac5-->
Hiérarchie mémoire, précision et sauvegarde sélective<br>**budgets paramètres et activations · précision mixte (`bf16`/`tf32`) · sauvegarde sélective des activations · accumulation de gradients**

<!--en:5ada6313-->
::: {.slide title="Un GPT de 1 milliard de paramètres occupe 15 Gio sur 24 avant toute donnée"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:b2e03f3d-->
- **État fixe des paramètres ($16N = 15.1\text{ GiB}$) :** sur un GPT à 18 blocs de 1 milliard de paramètres, les poids `fp32` ($4N$), les gradients ($4N$) et les moments d'Adam ($8N$) ne laissent que $8.9\text{ GiB}$ sur une RTX 4090 de $24\text{ GiB}$.

<!--en:f2c10b3e-->
- **Activations par jeton ($\sim 3\text{--}4\text{ MiB/tok}$) :** conserver les activations avant des 18 blocs ne laisse tenir que **2 à 3 séquences** de $1{,}024$ jetons par micro-lot.

<!--en:e1cca555-->
- **Combler l'écart de taille du lot :** atteindre des lots globaux de $0.5\text{M+}$ de jetons exige la précision mixte, la sauvegarde sélective des activations et l'accumulation de gradients.

<!--en:b4948744-->
::: {.slide title="État d'entraînement fixe : 16 octets par paramètre avec Adam"}

<!--en:689800b4-->
[Mémoire des paramètres]{.kicker}

<!--en:296a64c2-->
La mémoire occupée par les paramètres du modèle, les gradients et l'état de l'optimiseur ne dépend que du nombre de paramètres $N$, du choix de l'optimiseur et de la précision – jamais de la taille du lot :

<!--en:35341447-->
| Configuration optimiseur et précision | Tableaux stockés par paramètre | Octets / param. | État GPT 1,01 Md |

<!--en:d1c7b31e-->
| **SGD simple (`float32`)** | Poids ($4\text{ B}$) + gradient ($4\text{ B}$) | $8\text{ B}$ | $7.5\text{ GiB}$ |

<!--en:6effbed1-->
| **SGD + momentum (`float32`)** | Poids + gradient + vitesse ($4\text{ B}$) | $12\text{ B}$ | $11.3\text{ GiB}$ |

<!--en:2329f2cf-->
| **Adam / AdamW (`float32`)** | Poids + gradient + moments d'ordre 1 et 2 ($8\text{ B}$) | **$16\text{ B}$** | **$15.1\text{ GiB}$** |

<!--en:fa514dd9-->
| **Adam, précision mixte (`bf16`)** | Les 4 en `fp32` ($16\text{ B}$) + copie `bf16` des poids ($2\text{ B}$) | **$18\text{ B}$** | **$17.0\text{ GiB}$** |

<!--en:d32982ca-->
::: {.slide title="Cycle de vie des activations : pic au début de la passe arrière"}

<!--en:e4fb8700-->
[Mémoire des activations]{.kicker}

<!--en:ebadfbc5-->
- **Accumulation à l'aller, libération au retour :** chaque couche de la passe avant met de côté les activations requises par son produit vecteur-jacobien (VJP) ; lors de la rétropropagation, chaque couche consomme puis libère ses activations sauvegardées à mesure qu'elle matérialise les gradients des paramètres.

<!--en:4310cb60-->
- **Instant du pic mémoire :** la mémoire totale allouée atteint son maximum exactement à la **transition entre la perte de la passe avant et le début de la passe arrière**.

<!--en:6e9ca554-->
::: {.slide title="Trois règles de dérivation régissent les activations sauvegardées"}

<!--en:1bce2285-->
[Stockage pour la rétropropagation]{.kicker}

<!--en:dfccf841-->
- **Couche linéaire ($\mathbf{Y} = \mathbf{X}\mathbf{W}$) :** doit sauvegarder l'entrée $\mathbf{X}$, car le gradient des poids $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ multiplie par $\mathbf{X}$.

<!--en:104f3254-->
- **Non-linéarité élément par élément ($\mathbf{y} = f(\mathbf{x})$) :** sauvegarde $\mathbf{x}$ (ou $\mathbf{y}$) pour évaluer la dérivée $f'(\mathbf{x})$.

<!--en:30c8a8bb-->
- **Produit de Hadamard ($\mathbf{z} = \mathbf{p} \odot \mathbf{q}$) :** sauvegarde **à la fois** $\mathbf{p}$ et $\mathbf{q}$, raison pour laquelle SwiGLU stocke à lui seul quatre vecteurs cachés ($\approx 10.7d$ valeurs/jeton).

<!--en:114f4d96-->
::: {.slide title="Décompte d'un bloc transformeur : ~20d valeurs par jeton"}

<!--en:87933759-->
[Décompte par jeton]{.kicker}

<!--en:e4ccda04-->
- **Normalisations et attention ($8d\text{--}9d$) :** deux RMSNorm et entrées résiduelles sauvegardent $4d$, tandis que FlashAttention fusionné sauvegarde $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}$ ($4d\text{--}5d$, évitant la matrice $T \times T$).

<!--en:48502b17-->
- **FFN SwiGLU ($\approx 10.7d$) :** sauvegarde la porte $\mathbf{g}$, $\textrm{SiLU}(\mathbf{g})$, la branche montante $\mathbf{u}$ et leur produit à la largeur $\frac{8}{3}d$, portant chaque bloc à **$a \approx 18.7d\text{--}20d$** ($149\text{--}160\text{ KiB/tok}$ en `fp32`).

<!--en:637359c8-->
- **Tête de sortie ($a_{\textrm{out}} + \Delta$) :** normalisation finale, $V$ log-probabilités `fp32` ($212\text{ KiB/tok}$), plus l'excédent éventuel $\Delta$ révélé par le pic mesuré au-dessus de ce décompte.

<!--en:a3355120-->
::: {.slide title="Vérification des octets sauvegardés : 18,7d par bloc fusionné" only="pytorch"}

<!--en:d876201b-->
[Crochets de stockage autograd]{.kicker}

<!--en:13b32ee9-->
En attachant `torch.autograd.graph.saved_tensors_hooks` et en calculant les différences entre 1 et 2 séquences ainsi qu'entre 1 et 2 blocs, on isole le nombre exact d'octets sauvegardés par jeton pour un bloc ($a$) et pour la tête de sortie ($a_{\textrm{out}}$) :

<!--en:7d0ef0b7-->
- **Accord exact avec la théorie :** comme PyTorch exécute `scaled_dot_product_attention`, `RMSNorm` et `F.silu` sous forme de noyaux fusionnés uniques, chaque bloc stocke le minimum théorique de **$18.7d = 149\text{ KiB/token}$**.

<!--en:637865ed-->
::: {.slide title="Vérification des octets sauvegardés : résidus non fusionnés face à XLA" only="jax"}

<!--en:89a2d393-->
[Décompte des résidus VJP]{.kicker}

<!--en:517e7e7f-->
Inspecter les résidus VJP bruts renvoyés par `jax.vjp` avant la compilation XLA et soustraire les mesures entre 1 et 2 séquences ainsi qu'entre 1 et 2 blocs permet d'évaluer l'empreinte résiduelle non compilée :

<!--en:65ebe162-->
- **Pourquoi `jax.vjp` brut enregistre $29.0d$ ($232\text{ KiB/token}$) :** comme `nnx.RMSNorm` et `jax.nn.silu` sont écrits en Python sous forme d'expressions élément par élément composées, leurs intermédiaires internes figurent dans l'arbre VJP non compilé (XLA en fusionne et en recalcule ensuite une grande partie lors de `jax.jit`).

<!--en:33097bb3-->
::: {.slide title="Le budget mémoire d'un pas sur un GPU de 24 Gio"}

<!--en:0531592f-->
[Budget mémoire]{.kicker}

<!--en:fab1402d-->
Combiner l'état fixe des paramètres ($16N$ octets lorsque les gradients persistent entre micro-lots) avec $L$ blocs de $a$ octets/jeton et une tête de sortie de $a_{\textrm{out}}$ octets/jeton donne le budget mémoire total pour $n$ jetons :

<!--en:082055f1-->
- **Plancher fixe des paramètres ($N = 1.01 \times 10^9$) :** $16N = 15.1\text{ GiB}$, ce qui ne laisse que $M_{\textrm{GPU}} - 16N = \mathbf{8.9\text{ GiB}}$ pour les activations et les tampons temporaires arrière sur une RTX 4090 de $24\text{ GiB}$.

<!--en:2f073487-->
- **Nombre maximal de jetons par micro-lot ($L = 18$ blocs) :** à raison de $La + a_{\textrm{out}} \approx 2.8\text{--}4.3\text{ MiB/token}$, au plus **$2{,}000\text{--}3{,}200$ jetons** (2 ou 3 séquences de longueur $1{,}024$) tiennent dans un seul micro-lot.

<!--en:2a7f20b3-->
- **Doubler la profondeur à 36 blocs ($N = 1.92\text{B}$) :** fige $16N = 28.6\text{ GiB} > 24\text{ GiB}$ – pas même un seul jeton ne tient sans partitionner l'état $16N$ sur plusieurs GPU (§{sec_sharding}).

<!--en:6b60deb1-->
::: {.slide title="Pic mémoire mesuré : le surcoût 8V de l'entropie croisée" only="pytorch"}

<!--en:b0470c61-->
[Pic mémoire contre décompte]{.kicker}

<!--en:45ae52a1-->
La mesure du pic mémoire effectif (`torch.cuda.max_memory_allocated`) de $1{,}024$ à $8{,}192$ jetons sur un GPT à 2 blocs révèle un supplément $\Delta \approx 393\text{ KiB/token}$ au-dessus du décompte des activations sauvegardées :

<!--en:71f36b1e-->
- **Origine des $393\text{ KiB/token}$ supplémentaires :** tout au début de `backward()`, alors que toutes les activations avant et les $V$ log-probabilités sauvegardées sont encore en vie, la passe arrière de l'entropie croisée matérialise deux tenseurs de gradients `float32` de largeur $V = 50{,}257$ (pour les log-probabilités et les logits : $2 \times 4V = 8V \approx 393\text{ KiB/token}$).

<!--en:7de684d1-->
::: {.slide title="Pic mémoire planifié via memory_analysis() de XLA" only="jax"}

<!--en:b0470c61-2-->
[Pic mémoire contre décompte]{.kicker}

<!--en:733cae82-->
En JAX, XLA planifie statiquement l'affectation des tampons à l'avance ; interroger `compile().memory_analysis()` sur des descripteurs `ShapeDtypeStruct` prédit le pic mémoire sans allouer le moindre tenseur sur le GPU :

<!--en:2d7f2cfb-->
- **Le plan rejoint le décompte :** de $4{,}096$ à $8{,}192$ jetons, le pic planifié croît d'environ $690\text{ KiB/token}$, valeur identique aux $692\text{ KiB}$ du décompte VJP brut ($2 \times 29d$ plus la tête de sortie), de sorte que $\Delta \approx 0$ et que ce décompte sert directement de budget.

<!--en:113f4caf-->
::: {.slide title="Chronologie des allocations à travers les passes avant, arrière et optimiseur" only="pytorch"}

<!--en:53e9a906-->
[Trace de l'allocateur]{.kicker}

<!--en:2a61ecbb-->
L'enregistrement de chaque événement de l'allocateur à cache CUDA sur un pas d'Adam portant sur $4{,}096$ jetons illustre le cycle en dents de scie des activations et des gradients :

<!--en:b969d80e-->
- **Trois phases distinctes :** la mémoire part de $12N$ (poids + deux moments d'Adam), grimpe en escalier au fil des blocs pendant la **passe avant**, culmine aux logits et aux premiers gradients de perte de la **passe arrière**, redescend par paliers à mesure que les activations sont libérées, puis alloue brièvement des tampons lors du **pas de l'optimiseur**.

<!--en:ea73696e-->
::: {.slide title="Précision mixte : état maître fp32 et calcul en bf16"}

<!--en:ecb40386-->
[Précision mixte]{.kicker}

<!--en:51338541-->
- **Produits matriciels linéaires et d'attention en `bfloat16` ($2\text{ B}$) :** doublent le débit des cœurs tensoriels à $165\text{ TFLOP/s}$ et réduisent le stockage des activations par bloc d'environ $\sim 40\%$.

<!--en:abc82dc4-->
- **État maître et réductions en `float32` ($4\text{ B}$) :** évitent que les petites mises à jour ($\eta g \sim 10^{-5}w$) ne s'annulent par arrondi et préservent l'exactitude de RMSNorm, du flux résiduel et de l'entropie croisée.

<!--en:cbb7eb5b-->
- **Aucune mise à l'échelle de la perte requise :** `bfloat16` partage l'exposant sur 8 bits de `float32` (plage dynamique $\sim 10^{\pm 38}$).

<!--en:701a8a6a-->
::: {.slide title="bf16 réduit les activations de bloc de 40 % mais ajoute un état 2N"}

<!--en:77e24226-->
[Précision et capacité]{.kicker}

<!--en:d75918ce-->
En précision mixte `bfloat16`, les deux entrées du flux résiduel par bloc restent en `float32` ($4\text{ B}$) tandis que les $18$ autres parmi les $\sim 20d$ vecteurs sauvegardés passent en `bfloat16` ($2\text{ B}$), prédisant $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$ du volume d'activations `float32` d'un bloc :

<!--en:3bad8630-->
- **Pourquoi la capacité totale en jetons progresse à peine ($\sim 15\text{--}27\%$) :** mettre en cache des copies `bfloat16` des poids durant le pas élève la mémoire fixe des paramètres de $16N = 15.1\text{ GiB}$ à $18N = 17.0\text{ GiB}$ (réduisant la marge disponible pour les activations de $8.9 \to 7.0\text{ GiB}$), et les volumineuses log-probabilités `float32` de la perte ($a_{\textrm{out}}$) ne diminuent pas.

<!--en:58b27eb4-->
::: {.slide title="Accélération par cœurs tensoriels : fp32 scalaire contre tf32 et bf16"}

<!--en:3f095723-->
[Précision et débit]{.kicker}

<!--en:c78cfbc1-->
La précision mixte est avant tout une optimisation de **vitesse**. Chronométrer un pas SGD d'un MLP à 3 couches de largeur 8192 limité par le calcul ($1.1 \times 10^{12}\text{ FLOPs/step}$ ; plancher de calcul de $13.3\text{ ms}$ à $82.6\text{ TFLOP/s}$ et $6.7\text{ ms}$ à $165.2\text{ TFLOP/s}$, plus $1.3\text{ ms}$ pour la mise à jour SGD en `fp32`) sépare l'effet des cœurs tensoriels de celui des opérandes 16 bits :

<!--en:46c13e10-->
- **`fp32` scalaire $\to$ `tf32` sur cœurs tensoriels ($\sim 1.5\times$) :** même plafond théorique de $82.6\text{ TFLOP/s}$ et stockage sur 32 bits, mais les instructions matricielles par tuiles atteignent $\sim 90\%$ d'utilisation contre $\sim 60\%$ sur les ALU scalaires.

<!--en:7b5ae469-->
- **`tf32` sur cœurs tensoriels $\to$ `bf16` ($1.5\text{--}1.75\times$) :** le temps des produits matriciels diminue de moitié à $\sim 6.7\text{ ms}$, tandis que la mise à jour SGD `fp32` limitée par la bande passante ($1.3\text{ ms}$) et les conversions de poids demeurent constantes.

<!--en:8a4c6133-->
::: {.slide title="Sauvegarde sélective des activations : entrées en O(L), un seul bloc actif"}

<!--en:777658c7-->
[Sauvegarde sélective]{.kicker}

<!--en:4bb996ef-->
- **Passe avant :** ne stocke que l'entrée `fp32` aux frontières de chacun des $L = 18$ blocs ($18 \times 8\text{ KiB} = \mathbf{144\text{ KiB/tok}}$, au lieu de $2.7\text{ MiB/tok}$).

<!--en:014cd40b-->
- **Passe arrière :** réexécute la passe avant du bloc $\ell$ juste avant de rétropropager à travers ce bloc $\ell$, ne maintenant en mémoire vive les activations internes ($a$) que de **1 seul bloc** à la fois pour $\le 33\%$ de FLOP supplémentaires.

<!--en:2fbd2f14-->
::: {.slide title="Capacité en jetons selon la précision et la sauvegarde sélective"}

<!--en:c78a0932-->
[Comparaison de capacité]{.kicker}

<!--en:d94f017b-->
L'évaluation de $M(n) \le 24\text{ GiB}$ pour le GPT à 18 blocs de 1 milliard de paramètres montre comment la sauvegarde sélective transforme la capacité d'accueil des activations :

<!--en:fc2624b9-->
- **Micro-lots plus de $3\times$ plus grands :** la sauvegarde sélective par bloc porte la capacité de $\sim 2{,}800$ jetons à **$\sim 10{,}000\text{--}15{,}000$ jetons**.

<!--en:77c1f35c-->
- **Interaction contre-intuitive :** sous sauvegarde sélective intégrale par bloc, `bf16` fait tenir *moins* de jetons que `fp32`, car les $2N = 1.9\text{ GiB}$ supplémentaires de copies de poids `bf16` (et, sous PyTorch, une couche de sortie et une perte plus lourdes) pèsent davantage que le gain sur l'unique bloc recalculé.

<!--en:74dda592-->
::: {.slide title="Mesure de la sauvegarde sélective : 40 Kio/jeton et +25 % de temps"}

<!--en:38d4e3d0-->
[Banc d'essai de la sauvegarde sélective]{.kicker}

<!--en:da563da9-->
Sur un empilement de 4 blocs ($d = 2048$ en `float32`), la sauvegarde sélective ne conserve que les $4$ entrées de blocs ainsi que la sortie finale ($5 \times 4d = 40\text{ KiB/token}$) :

<!--en:d9957b97-->
- **Stockage exact et surcoût contenu :** le volume sauvegardé tombe exactement à la prédiction de $40\text{ KiB/token}$, le pic mémoire chute fortement et la durée du pas n'augmente que de **$\sim 25\%$** (sous la borne de $33\%$ en FLOP car les noyaux arrière fusionnés absorbent le recalcul élément par élément).

<!--en:c9c4191c-->
::: {.slide title="Recalcul ciblé et perte d'entropie croisée par blocs"}

<!--en:7c61c4c7-->
[Recalcul ciblé]{.kicker}

<!--en:1d050890-->
Une fois les 18 blocs ramenés à $144\text{ KiB/token}$ par la sauvegarde sélective par bloc, deux raffinements s'attaquent aux goulets restants :

<!--en:ab201ab3-->
- **Recalcul ciblé (Korthikanti et al., 2022) :** les multiplications matricielles concentrent l'essentiel des FLOP d'un bloc tandis que les opérations élément par élément (porte activée et produit de SwiGLU sur $\sim 5d$, ou scores d'attention $T \times T$ non fusionnés) concentrent l'essentiel des octets d'activations. Mettre en cache les sorties des `mm` et ne recalculer que les opérations élément par élément économise une mémoire considérable pour un surcoût en FLOP quasi nul.

<!--en:5e1bf855-->
- **Projection de sortie et perte d'entropie croisée par blocs :** comme les logits de sortie et la perte ($a_{\textrm{out}} + \Delta \approx 605\text{ KiB/token}$) consomment désormais **$4\times$ plus de mémoire par jeton que les 18 blocs réunis**, évaluer la projection de sortie et l'entropie croisée par blocs de $1{,}024$ jetons sous sauvegarde sélective supprime le pic de largeur $V$ pour seulement $2dV / (6N) \approx 3\%$ de FLOP en plus.

<!--en:8a2795f9-->
::: {.slide title="Accumulation de gradients et surcoût de trafic en 2I*/n"}

<!--en:21a8cff2-->
[Accumulation de gradients]{.kicker}

<!--en:81c1314d-->
- **Atteindre de grands lots globaux ($B_{\textrm{global}} = m\,B_{\textrm{micro}}$) :** additionne $\frac{1}{m}\nabla\mathcal{L}_i$ sur $m$ micro-lots séquentiels de $n$ jetons avant d'effectuer une seule mise à jour d'Adam.

<!--en:22c48356-->
- **Taxe de trafic en $2I^*/n$ :** chaque micro-lot relit les anciens gradients ($4N$) et les nouveaux ($4N$) puis réécrit leur somme ($4N$) ; toujours retenir le plus grand micro-lot $n$ qui tienne sans recalcul superflu.

<!--en:daa4fdef-->
::: {.slide title="Mesure de l'accumulation : pic réduit de moitié, gradients exacts"}

<!--en:0f3f0df9-->
[Banc d'essai d'accumulation]{.kicker}

<!--en:e15ef5d1-->
Découper $4{,}096$ jetons sur le GPT à 2 blocs en $m = 4$ micro-lots de $1{,}024$ jetons reproduit exactement le gradient du lot complet tout en divisant par quatre la mémoire des activations :

<!--en:b4997332-->
- **Pic mémoire et durée du pas :** le pic mémoire au-delà des poids diminue de moitié environ (ramené au tampon persistant de gradients $4N = 0.77\text{ GiB}$ plus $1{,}024$ jetons d'activations), et la durée du pas augmente de $\sim 10\text{--}18\%$ conformément à la prédiction $2I^*/n$.

<!--en:e7c89f71-->
::: {.slide title="Vérification des acquis : budgets mémoire, recalcul et accumulation"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:8ad5e826-->
Appliquer les formules de mémoire et de durée de cette section à deux questions de dimensionnement pour le GPT à 18 blocs de 1 milliard de paramètres ($d = 2048$, point de crête `bf16` $I^* = 164\text{ FLOP/byte}$) :

<!--en:65729c2b-->
1. On vise un lot global de $524{,}288$ jetons sur une RTX 4090 de $24\text{ GiB}$ en `bfloat16`. Des micro-lots de **2 séquences** ($n = 2{,}048$ jetons, $m = 256$) tiennent *sans* sauvegarde sélective, alors que **4 séquences** ($n = 4{,}096$ jetons, $m = 128$) exigent une sauvegarde sélective par bloc ($\sim 25\%$ de surcoût de recalcul). Quelle recette termine le pas global le plus vite ?

<!--en:d974a683-->
2. À raison de $6N\text{ FLOPs/token}$ et d'une crête de $165\text{ TFLOP/s}$, quel est le temps de calcul minimal d'un pas global de $524{,}288$ jetons sur une seule RTX 4090 ?

<!--en:557b98b6-->
**Réponses :**

<!--en:e453d95f-->
1. **2 séquences sans sauvegarde sélective ($m = 256$) vont plus vite :** le surcoût d'accumulation vaut $\frac{2 I^*}{n} = \frac{2 \times 164}{2048} \approx \mathbf{16\%}$, tandis que 4 séquences avec sauvegarde sélective paient $8\%$ d'accumulation plus $\sim 25\%$ de recalcul ($\approx \mathbf{33\%}$ au total). Ne jamais activer la sauvegarde sélective lorsqu'un micro-lot suffisamment grand tient déjà en mémoire.

<!--en:7b26f5c7-->
2. **$6 \times (1.01 \times 10^9) \times 524{,}288 \approx 3.18 \times 10^{15}\text{ FLOPs/step}$**, soit au minimum **$\ge 19.2\text{ s/step}$** à $100\%$ de la crête ($\sim 22\text{ s}$ avec accumulation), ou plus de 25 jours pour $100{,}000$ pas. Un seul GPU peut contenir le pas, mais achever l'entraînement requiert plusieurs GPU.

<!--en:1dfabcaf-->
::: {.slide title="Résumé : décomposition mémoire et techniques d'optimisation"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:72bbff5b-->
| Technique / composant | Effet sur la mémoire $M(n)$ du pas | Coût en temps / calcul | Cas d'emploi |

<!--en:902599cc-->
| **État fixe d'Adam** | $16N\text{ B}$ (`fp32`), $18N\text{ B}$ (`bf16`) | Fixe par pas | Tampons de base : paramètres + gradients + 2 moments |

<!--en:588f79c8-->
| **Activations de bloc ($a$)** | $\approx 20d$ valeurs/jeton ($160\text{ KiB}$ `fp32`) | Passe avant/arrière standard | Entrées linéaires ($4d$) + attention ($4d$) + SwiGLU ($11d$) |

<!--en:2615a70a-->
| **Précision mixte `bf16`** | Activations de bloc $\times 0.6$, état $+2N$ | **$1.5\text{--}1.75\times$ plus rapide** | Systématique sur GPU à cœurs tensoriels (sans échelle de perte) |

<!--en:d473abf8-->
| **Sauvegarde sélective par bloc** | Stockage des blocs $La \to L \cdot 4d + a$ | $+25\text{--}33\%$ sur le temps du pas | Lorsqu'un micro-lot utile $n$ dépasse $M_{\textrm{GPU}}$ |

<!--en:a178e4a6-->
| **Entropie croisée par blocs** | Élimine le pic de largeur $V$ ($a_{\textrm{out}} + 8V$) | $+3\%$ de FLOP ($2dV$) | Lorsque le vocabulaire $V$ domine la mémoire après recalcul |

<!--en:a3500e18-->
| **Accumulation de gradients** | Exécute $B_{\textrm{global}} = m \, B_{\textrm{micro}}$ dans $M(B_{\textrm{micro}})$ | Trafic d'accumulation $+\frac{2I^*}{n}$ | Atteindre de grands lots globaux sur un nombre limité de GPU |
