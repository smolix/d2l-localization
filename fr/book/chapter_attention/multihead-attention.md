<!--en:400213f5-->
# Auto-attention et têtes multiples

<!--en:cc5898f1-->
Dans les exemples de la :numref:`sec_attention-scoring-functions`, les requêtes provenaient d'une séquence tandis que les clés et les valeurs provenaient d'une autre. Un modèle de langage à décodeur seul ne dispose que d'une unique séquence : pour contextualiser chaque jeton, les requêtes, les clés et les valeurs doivent toutes être construites à partir de cette même séquence.

<!--en:8d797dd7-->
Considérons la phrase anglaise *« Alice gave Bob the book »* (Alice a donné le livre à Bob). Pour interpréter *gave*, il faut identifier celle qui donne (Alice), le destinataire (Bob) et l'objet donné (book). Dans l'*auto-attention* :cite:`Cheng.Dong.Lapata.2016,Lin.Feng.Santos.ea.2017,Vaswani.Shazeer.Parmar.ea.2017`, chaque jeton projette sa représentation en une requête, une clé et une valeur, permettant à *gave* d'interroger les autres mots de la phrase et d'agréger leurs valeurs.

<!--en:1a0dcb62-->
Cependant, une recherche d'attention unique ne produit qu'*une seule* distribution de probabilité par requête et ne renvoie qu'un seul vecteur mélangé. Comment un jeton peut-il récupérer plusieurs arguments distincts sans les confondre en une seule moyenne ? Nous suivons d'abord le calcul d'une tête unique d'auto-attention sur notre phrase de cinq mots, puis démontrons une borne inférieure issue de la théorie de l'information expliquant pourquoi une seule tête ne peut pas retrouver deux valeurs indépendantes, avant de construire l'*attention multi-têtes* et l'*attention à requêtes groupées* (grouped-query attention, GQA).

<!--en:0c2e5121-->
## Auto-attention

<!--en:3f14d969-->
Dans l'auto-attention, chaque représentation de jeton $\mathbf{x}_i \in \mathbb{R}^d$ (ligne $i$ de $\mathbf{X} \in \mathbb{R}^{n \times d}$) joue trois rôles distincts par l'intermédiaire de projections linéaires apprises $\mathbf{W}_q, \mathbf{W}_k \in
\mathbb{R}^{d \times d_h}$ et $\mathbf{W}_v \in \mathbb{R}^{d \times d_v}$ : la *requête* $\mathbf{x}_i\mathbf{W}_q$ précise ce que cherche le jeton, la *clé* $\mathbf{x}_i\mathbf{W}_k$ précise ce qu'il offre aux autres requêtes, et la *valeur* $\mathbf{x}_i\mathbf{W}_v$ précise le contenu renvoyé lorsqu'il est sélectionné. L'application de l'attention par produit scalaire mis à l'échelle produit une *tête* d'attention de largeur $d_h$ :

<!--en:2f2a914f-->
### Une tête sur une phrase

<!--en:e3e04557-->
Pour suivre concrètement l':eqref:`eq_self-attention`, représentons chaque mot de *« Alice gave Bob the book »* par un vecteur de dimension 9 concaténant un rôle grammatical one-hot en 4D (personne, action, chose ou mot grammatical) et une identité lexicale one-hot en 5D. Choisissons $\mathbf{W}_q$ et $\mathbf{W}_k$ de façon à lire uniquement le rôle 4D dans $d_h = 2$ dimensions, et $\mathbf{W}_v$ de façon à extraire l'indicateur 5D du mot :

<!--en:23607dad-->
| rôle | requête | clé |

<!--en:18adebdb-->
| personne (Alice, Bob) | $(1, -1)$ | $(1, 1)$ |

<!--en:1081ffe0-->
| action (*gave*) | $(1, 1)$ | $(1, -1)$ |

<!--en:e4a3936a-->
| chose (book) | $(1, -1)$ | $(1, 1)$ |

<!--en:d3658a0d-->
| mot grammatical (« the ») | $(0, 0)$ | $(0, 0)$ |

<!--en:a236f130-->
Pour *gave*, la requête $(1, 1)$ a un produit scalaire égal à $2$ avec la clé $(1, 1)$ de chaque nom et à $0$ avec *gave* et *« the »*. La division par $\sqrt{2}$ donne des scores mis à l'échelle égaux à $1.41$ sur chaque nom et à $0$ ailleurs, que le softmax convertit en poids $e^{1.41}/(3e^{1.41} + 2) \approx 0.29$ par nom et $0.07$ sur *gave* et *« the »* (:numref:`fig_self-attention`).

<!--en:53fe71d5-->
![Une tête d'auto-attention sur « Alice gave Bob the book », avec les projections construites à la main du code ci-dessus ($d_h = 2$). Chaque jeton émet une requête, une clé et une valeur. La requête de *gave*, $(1, 1)$, est évaluée face à chaque clé par $\mathbf{q} \cdot \mathbf{k}/\sqrt{2}$ ; le softmax transforme les scores $1.41$ et $0$ en poids $0.29$ et $0.07$ ; la sortie associée à *gave* est la somme pondérée des valeurs, qui identifient les cinq mots.](../img/mdl-attention-self-attention.svg)

<!--en:a840f332-->
Inversement, la requête $(1, -1)$ de chaque nom obtient un score de $1.41$ sur *gave* (poids $0.51$) et de $0$ ailleurs, tandis que *« the »* a une requête nulle et répartit son attention uniformément ($0.20$ sur chacun des cinq mots). L'application d'un masque causal restreint *gave* à *Alice* et à lui-même, renormalisant leurs scores $(1.41, 0)$ en $(0.80, 0.20)$.

<!--en:17631875-->
### Projections distinctes pour les requêtes et les clés

<!--en:2c869620-->
Pourquoi utiliser des matrices distinctes $\mathbf{W}_q$ et $\mathbf{W}_k$ ? Si une même projection $\mathbf{u}_i = \mathbf{x}_i\mathbf{W}$ servait à la fois de requête et de clé, la matrice de scores $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ serait symétrique et semi-définie positive, vérifiant $s_{ij} \le
\sqrt{s_{ii}\, s_{jj}} \le \max(s_{ii}, s_{jj})$ d'après l'inégalité de Cauchy-Schwarz. Deux comportements deviendraient alors impossibles. Un verbe ne pourrait pas chercher un nom plus fortement que le nom ne cherche le verbe, puisque $s_{ij} = s_{ji}$. Et deux jetons ne pourraient jamais s'attribuer mutuellement un score supérieur au leur propre : un verbe ne peut préférer les noms à lui-même que si les noms ont une norme supérieure, auquel cas les noms se préfèrent eux-mêmes au verbe. Des projections distinctes pour les requêtes, les clés et les valeurs découplent *qui cherche*, *qui est trouvé* et *quel contenu est transmis*.

<!--en:99a0ff66-->
## Limites d'une tête unique

<!--en:07b351d6-->
Dans notre phrase de cinq mots, *gave* a fusionné *Alice*, *Bob* et *book* en une unique moyenne pondérée. Pour quantifier le goulot d'étranglement lié au fait de ne disposer que d'une seule distribution d'attention par requête, considérons la *tâche de double copie* (copy-both task) : deux positions sources contiennent des vecteurs de valeurs gaussiens centrés réduits indépendants $\mathbf{v}_1,
\mathbf{v}_2 \in \mathbb{R}^{d_v}$ associés à des clés fixes ne dépendant que de la position, et une requête unique doit restituer leur concaténation $\mathbf{t} = [\mathbf{v}_1;
\mathbf{v}_2] \in \mathbb{R}^{2d_v}$ au moyen d'une lecture linéaire.

<!--en:37b9ab15-->
Comme les clés ne dépendent que de la position, une tête unique attribue des poids softmax fixes $(\alpha_1, \alpha_2)$ vérifiant $\alpha_1 + \alpha_2 = 1$ et transmet un unique mélange $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2
\in \mathbb{R}^{d_v}$ à la couche de lecture linéaire.

<!--en:859946c7-->
**Proposition.** Pour une tête d'attention unique dotée de deux clés fixes ne dépendant que de la position, de valeurs gaussiennes centrées réduites indépendantes $\mathbf{v}_1, \mathbf{v}_2 \in
\mathbb{R}^{d_v}$ et d'une lecture linéaire, l'erreur quadratique relative minimale atteignable sur la tâche de double copie vaut $1/2$ pour tout couple de poids softmax $(\alpha_1, \alpha_2)$.

<!--en:ece735db-->
**Démonstration.** Étant donné $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$, l'estimateur d'erreur quadratique moyenne minimale de $\mathbf{v}_1$ est l'espérance conditionnelle $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] =
\tfrac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\, \mathbf{m}$, qui est linéaire en $\mathbf{m}$ et laisse par coordonnée une variance résiduelle égale à $1 - \tfrac{\alpha_1^2}{\alpha_1^2

<!--en:50fc153a-->
+ \alpha_2^2} = \tfrac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$. Par symétrie, l'estimation de $\mathbf{v}_2$ laisse une variance résiduelle $\tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$ par coordonnée. Leur somme vaut $1$ par coordonnée sur une variance cible totale de $2$ par coordonnée, ce qui donne une erreur quadratique relative de $1/2$ quel que soit $(\alpha_1, \alpha_2)$. $\blacksquare$

<!--en:f7b1f6f6-->
Résoudre la tâche de double copie exige deux ingrédients : (1) au moins deux *pondérations* linéairement indépendantes sur les clés, et (2) une *dimension de sortie* (capacité) suffisante pour accueillir l'ensemble des $2d_v$ coordonnées récupérées (exercice :exref:`ex_multihead-what-the-bound-counts`). Nous vérifions la borne inférieure $\sqrt{1/2}
\approx 0.707$ sur l'erreur en moyenne quadratique relative pour une seule tête, et montrons que deux têtes dotées de pondérations distinctes, même étalées comme $(0.88, 0.12)$ et $(0.12, 0.88)$, permettent à une lecture linéaire d'inverser la matrice de mélange $2 \times 2$ à la précision en virgule flottante près (:numref:`fig_one-head-averages`).

<!--en:2f2c9c93-->
![Une pondération par requête face à deux. Une tête unique aborde la tâche de double copie avec une seule pondération softmax, de sorte que sa sortie mélange les deux valeurs demandées. Deux têtes dotées de pondérations différentes fournissent deux mélanges, à partir desquels une lecture linéaire reconstitue les deux valeurs.](../img/mdl-attention-one-head-averages.svg)

<!--en:ebcc7705-->
## Attention multi-têtes

<!--en:da5595ab-->
### Têtes projetées

<!--en:2d09fb9b-->
L'*attention multi-têtes* :cite:`Vaswani.Shazeer.Parmar.ea.2017` exécute $H$ têtes d'attention indépendantes en parallèle, dotées chacune de ses propres projections de requêtes, de clés et de valeurs $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)}
\in \mathbb{R}^{d \times d_h}$ :

<!--en:212ce8a9-->
puis concatène leurs sorties avant d'appliquer une projection linéaire finale $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ (:numref:`fig_multi-head-attention`) :

<!--en:498d5312-->
![Attention multi-têtes. Chaque tête lit les mêmes requêtes, clés et valeurs, les projette dans son propre sous-espace et y calcule l'attention ; les sorties des têtes sont concaténées puis recombinées par une unique projection de sortie.](../img/mdl-attention-multi-head.svg)

<!--en:4a9bfc4f-->
### Décompte des paramètres et des FLOP

<!--en:60cddb2b-->
Fixer la largeur de tête à $d_h = d/H$ maintient la dimension totale cumulée sur l'ensemble des têtes égale à $H d_h = d$. Placées côte à côte, les $H$ projections de requêtes forment une unique matrice $d \times d$, tout comme les projections de clés, de valeurs et de sortie. En comptant une multiplication-addition pour $2$ FLOP, une couche d'auto-attention multi-têtes portant sur $n$ jetons exige

<!--en:8eea6b05-->
Pour une couche de GPT-2 small ($d = 768$, $n = 1{,}024$), cela représente $4.8$ GFLOP pour les projections, $3.2$ GFLOP pour les scores et le mélange des valeurs, et $2.4 \times 10^6$ paramètres. Fait remarquable, ni le nombre de paramètres ni le terme dominant de FLOP ne dépendent du nombre de têtes $H$ : découper $d$ en $H$ têtes réduit le produit scalaire de chaque tête d'un facteur $1/H$ tout en en exécutant $H$ en parallèle (seul le surcoût du softmax en $O(Hn^2)$ croît avec $H$). À l'inverse, $d_h$ ne peut pas être choisi arbitrairement petit : pour $d_h = 1$, les scores scalaires $q k_j$ sont monotones en $k_j$, de sorte qu'une requête ne peut se concentrer que sur les clés extrémales (exercice :exref:`ex_multihead-narrow-heads`). En pratique, $d_h \in \{64, 128\}$ est la norme.

<!--en:518a9550-->
### Comparaison avec la convolution et la récurrence

<!--en:87722c23-->
La :numref:`fig_cnn-rnn-self-attention` et le :numref:`tab_cnn-rnn-attn` comparent la convolution 1D (:numref:`chap_cnn`), la récurrence (:numref:`sec_rnn`) et l'auto-attention en tant que couches séquence-à-séquence sur $n$ jetons de largeur $d$.

<!--en:7facde17-->
![Connectivité de couches séquentielles sur cinq jetons. Les arêtes mises en évidence montrent comment les entrées atteignent la troisième sortie en une couche : une convolution de taille de noyau $k = 3$ voit ses voisins immédiats, une récurrence transmet l'information pas à pas le long de la chaîne, et l'auto-attention relie directement toutes les positions. Sous chaque panneau figurent la longueur de chemin entre jetons distants et l'indication du calcul en parallèle ou non des sorties.](../img/mdl-attention-cnn-rnn-self-attention.svg)

<!--en:59403698-->
:Coût par couche pour transformer $n$ jetons de dimension $d$ en $n$ jetons de dimension $d$.

<!--en:83a8eff7-->
| type de couche | complexité | opérations séquentielles | longueur maximale de chemin |

<!--en:9e063211-->
| convolution (noyau $k$) | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:dc1110ce-->
| récurrence | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:30537b51-->
| auto-attention | $O(nd^2+n^2d)$ | $O(1)$ | $O(1)$ |

<!--en:9dbc3cf4-->
L'auto-attention associe $O(1)$ étapes séquentielles (parallélisme complet à l'entraînement) à une longueur maximale de chemin en $O(1)$ entre toute paire de jetons, éliminant la chaîne récurrente de gradients de longueur $O(n)$ (:numref:`sec_bptt`). Le prix à payer est le terme quadratique de score et de mélange $4n^2 d$, qui dépasse le coût de projection $8nd^2$ dès que $n > 2d$ ($n > 1{,}536$ pour GPT-2 small).

<!--en:869d223f-->
### Implémentation

<!--en:a10417bb-->
Dans `MultiHeadAttention`, une seule couche linéaire calcule simultanément les projections des $H$ têtes, et `split_heads` redimensionne `(batch, length, H * d_h)` en `(batch, H, length, d_h)` afin que `DotProductAttention` exécute toutes les têtes en une seule opération groupée (:numref:`fig_head-split`). Les projections omettent par défaut les biais additifs (`bias=False`), conformément aux conventions des transformeurs modernes. Le paramètre `num_kv_heads` prend en charge le partage de têtes clés-valeurs (:numref:`subsec_kv-head-sharing`).

<!--en:c0a58c1c-->
![Les têtes vues comme tranches d'une même projection. Les requêtes projetées de $n$ jetons sont découpées en $H$ tranches de colonnes de largeur $d_h = d/H$, qui deviennent un axe de têtes distinct ; chaque tête calcule son attention indépendamment, puis les sorties des têtes sont replacées côte à côte avant la projection de sortie $\mathbf{W}_o$. Les clés et les valeurs sont découpées de la même manière.](../img/mdl-attention-head-split.svg)

<!--en:fd005a61-->
Les deux fonctions auxiliaires de redimensionnement et de transposition `split_heads` et `merge_heads` (:numref:`fig_head-split`) replient la dernière dimension $H d_h$ en un axe explicite de têtes `(batch, num_heads, length, width)` avant l'attention, puis reconcatènent les $H$ sorties de têtes ensuite :

<!--en:5e388f4e-->
### Têtes apprises sur la tâche de double copie

<!--en:3f1d9e60-->
Nous testons maintenant `MultiHeadAttention` de largeur $d = 16$ sur la tâche de double copie ($d_v = 8$, complétée par des zéros jusqu'à la largeur $16$ ; clés $\mathbf{e}_1,
\mathbf{e}_2$ et requête $\mathbf{e}_3$).

<!--en:31a7ba14-->
L'entraînement sur deux graines aléatoires pour chaque nombre de têtes $H \in \{1, 2, 4\}$ (partageant tous la même largeur totale $d = 16$ et le même nombre de paramètres $1{,}024$) permet de comparer leur erreur relative de reconstruction ainsi que le poids d'attention $\alpha_1$ que chaque tête attribue au premier vecteur de valeur $\mathbf{v}_1$ :

<!--en:d114c806-->
Toutes les configurations possèdent $4 \times 16^2 = 1{,}024$ paramètres. Comme le prédit notre proposition, $H = 1$ plafonne à la borne $\sqrt{1/2} \approx 0.71$, tandis que $H \in \{2, 4\}$ apprend des pondérations distinctes selon les têtes et abaisse l'erreur à $\sim 10^{-7}$.

<!--en:beca7c1b-->
### Clés et valeurs partagées

<!--en:464dc5de-->
Lors de la génération autorégressive, les clés et valeurs passées sont conservées en mémoire cache afin que chaque nouveau jeton puisse porter attention à toutes les positions antérieures sans recalculer leurs projections (:numref:`sec_kv-cache`). L'*attention à requêtes groupées* (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` réduit ce cache d'un facteur $H /
H_\textrm{kv}$ en partageant chaque tête clé-valeur au sein d'un groupe de $H /
H_\textrm{kv}$ têtes de requêtes ; fixer $H_\textrm{kv} = 1$ donne l'*attention multi-requêtes* (multi-query attention, MQA) :cite:`Shazeer.2019`.

<!--en:bd0eb6e6-->
Sur la tâche de double copie, les têtes de valeurs partagées engendrent au plus $H_\textrm{kv}
d_h$ coordonnées par valeur, de sorte que la reconstruction d'une valeur de dimension $d_v$ exige $H_\textrm{kv} d_h \ge d_v$ (exercice :exref:`ex_multihead-sharing-keys-and-values`). Avec $d = 16$ et $d_v = 8$, les configurations $(H, H_\textrm{kv}) = (2, 1)$ et $(4, 2)$ vérifient $H_\textrm{kv} d_h =
8$ et résolvent la tâche à la précision fp32, tandis que $(4, 1)$ a $H_\textrm{kv}
d_h = 4$ et retombe sur le goulot d'étranglement de $0.71$ bien qu'elle apprenne des pondérations distinctes sur ses quatre têtes de requêtes :

<!--en:b43e5cd7-->
## Attention croisée

<!--en:55b15d40-->
Tandis que l'auto-attention fournit la même séquence $\mathbf{X}$ comme requêtes, clés et valeurs (`attention(X, X, X)`), l'*attention croisée* tire ses requêtes d'une séquence cible $\mathbf{A}$ et ses clés et valeurs d'une séquence source $\mathbf{B}$ (`attention(A, B, B)`), produisant une ligne de sortie par jeton de $\mathbf{A}$. Les transformeurs encodeur-décodeur utilisent l'attention croisée pour relire une phrase source encodée lors de la traduction, et les modèles multimodaux s'en servent pour permettre aux jetons textuels d'interroger des caractéristiques visuelles :cite:`alayrac2022flamingo`.

<!--en:69f61a19-->
Même avec plusieurs têtes, toutefois, l'auto-attention demeure aveugle à l'ordre des mots : échanger *Alice* et *Bob* dans *« Alice gave Bob the book »* laisse la sortie en *gave* inchangée. L'injection de l'ordre séquentiel fait l'objet de la :numref:`sec_positional-information`.

<!--en:30ac03ff-->
## Résumé

<!--en:656c96ac-->
L'auto-attention projette chaque jeton d'une séquence en une requête, une clé et une valeur, reliant toutes les paires de positions en $O(1)$ étapes séquentielles et une longueur de chemin en $O(1)$ pour un coût de $O(nd^2 + n^2d)$ FLOP. Comme une tête unique ne forme qu'un seul mélange convexe de valeurs par requête, toute tête unique subit une erreur quadratique relative d'au moins $1/2$ lorsqu'elle doit récupérer simultanément deux valeurs indépendantes. L'attention multi-têtes lève ce goulot d'étranglement en exécutant en parallèle $H$ têtes en sous-espaces de largeur $d_h = d/H$ et en combinant leurs sorties via $\mathbf{W}_o$, ce qui exige $4d^2$ paramètres et $8nd^2 + 4n^2d$ FLOP indépendamment de $H$. L'attention à requêtes groupées et l'attention multi-requêtes partagent $H_\textrm{kv} < H$ têtes clés-valeurs entre groupes de requêtes afin de réduire le cache de génération d'un facteur $H/H_\textrm{kv}$, tout en préservant la capacité de récupération dès lors que la largeur partagée des valeurs $H_\textrm{kv} d_h$ suffit à contenir les caractéristiques extraites.

<!--en:2294243a-->
## Exercices

<!--en:f62bba76-->
1. [code] **Têtes étroites.** Avec $d_h = d/H$, le terme dominant de l':eqref:`eq_multihead-flops` ne dépend pas de $H$, de sorte que l'augmentation du nombre de têtes semble gratuite jusqu'à $H = d$. Considérez une tête ayant pour scores $\mathbf{q}^\top \mathbf{k}_j / \sqrt{d_h}$ sur des clés $\mathbf{k}_1,
   \ldots, \mathbf{k}_m \in \mathbb{R}^{d_h}$, sans masque. Disons qu'une requête est sélective sur la clé $j$ lorsque ses poids se concentrent sur $\mathbf{k}_j$ quand la requête est multipliée par un facteur qui croît sans borne.
    1. Pour $d_h = 1$ et des clés scalaires distinctes, montrez que les poids de toute requête sont monotones en $k_j$. Déduisez-en que les requêtes d'une telle tête ne peuvent être sélectives que sur la plus grande ou la plus petite clé.
    1. Montrez que pour $d_h = 2$, les clés et les requêtes peuvent être choisies de façon que chacune de $n$ requêtes soit sélective sur une clé de son choix, pour toute affectation des requêtes aux clés.
    1. À partir de ces deux résultats, précisez à quels motifs d'attention une couche renonce lorsque $H$ s'approche de $d$.
    1. Chronométrez la passe avant de `MultiHeadAttention` avec un dropout de 0 pour l'auto-attention avec $d = 256$ et $n = 512$ sur un mini-lot de $8$ séquences pour $H \in \{1, 2, 4, 8, 16, 32, 64\}$. Effectuez d'abord un appel de préchauffage et attendez la fin du calcul avant d'arrêter le chronomètre. Indiquez le rapport entre la configuration la plus lente et la plus rapide. Identifiez le coût qui croît avec $H$ et qu'omet l':eqref:`eq_multihead-flops`, puis vérifiez qu'il explique la tendance observée.
   :exlabel:`ex_multihead-narrow-heads`

<!--en:2bd25bf1-->
1. [code] **Les têtes vues comme des tranches.** `MultiHeadAttention` calcule une projection de largeur $d$ pour les requêtes, une pour les clés et une pour les valeurs, puis les découpe en têtes à l'aide de `split_heads`.
    1. La tête $i$ possède une tranche des caractéristiques de sortie de `W_q`, `W_k` et `W_v`. Déterminez quelles caractéristiques d'entrée de `W_o` reçoivent la sortie de cette tête. Écrivez une passe avant qui parcourt les têtes à l'aide d'une boucle, applique les projections découpées en tranches et appelle `d2l.DotProductAttention` une fois par tête. Vérifiez sur des entrées aléatoires munies d'un masque de remplissage qu'elle coïncide avec `MultiHeadAttention` à dropout 0, puis étendez votre boucle au cas `num_kv_heads < num_heads`.
    1. Remplacez le corps de `split_heads` par `X.reshape(X.shape[0], num_heads, X.shape[1], -1)`, qui renvoie un tenseur de même forme. Décrivez quels nombres contient désormais chaque « tête », montrez sur des entrées aléatoires que la sortie change et expliquez pourquoi aucune vérification de forme ne peut détecter l'erreur. Pour quelles longueurs et largeurs d'entrée éventuelles les deux versions donnent-elles le même résultat ?

<!--en:88289fc0-->
1. **Permuter la source.** Dans l'attention croisée, les requêtes proviennent de $\mathbf{A} \in \mathbb{R}^{n \times d}$ et les clés et valeurs de $\mathbf{B} \in \mathbb{R}^{m \times d}$, aucune ne portant d'information de position. Soit $\boldsymbol{\Pi}$ une matrice de permutation $m \times m$.
    1. Montrez que remplacer $\mathbf{B}$ par $\boldsymbol{\Pi}\mathbf{B}$ à la fois dans l'argument des clés et dans celui des valeurs laisse inchangée la sortie de `MultiHeadAttention` lorsqu'aucun masque n'est appliqué, tandis que le remplacer uniquement dans l'argument des clés modifie en général la sortie.
    1. Supposons maintenant qu'un masque de remplissage marque uniquement les $\ell$ premières lignes de $\mathbf{B}$ comme valides. Quelles permutations laissent la sortie inchangée lorsque le masque demeure fixe ?
   :exlabel:`ex_multihead-permuting-the-source`

<!--en:eb00465c-->
1. [code] **Têtes presque identiques.** ● Deux têtes de poids $(0.5 + \epsilon, 0.5 - \epsilon)$ et $(0.5 - \epsilon, 0.5 +
   \epsilon)$ fournissent deux mélanges distincts, de sorte que la lecture linéaire les inverse exactement pour tout $\epsilon > 0$.
    1. Écrivez la matrice de mélange $2 \times 2$, calculez ses valeurs propres et ses vecteurs propres, puis exprimez son nombre de conditionnement en fonction de $\epsilon$.
    1. Ajoutez un bruit gaussien indépendant d'écart-type $\sigma = 0.01$ aux deux mélanges et mesurez l'erreur avec `readout_error` pour $\epsilon \in \{0.4, 0.1, 0.03, 0.01, 0.003, 0.001\}$. Tracez l'erreur en fonction de $\epsilon$ sur des axes logarithmiques, relevez la pente dans la zone rectiligne et expliquez-la à l'aide du conditionnement établi en (a).
    1. Chaque tête d'une couche fraîchement initialisée pondère les deux positions de la tâche de double copie au voisinage de $(0.5, 0.5)$. Modifiez `train_copy_both` pour enregistrer l'erreur relative et les poids de chaque tête tous les 20 pas, puis tracez ces deux quantités pour $H = 2$. Utilisez le conditionnement de la matrice de mélange pour expliquer l'allure de la courbe d'erreur au cours des premières centaines de pas. Répétez l'expérience pour $H = 8$ et classez les têtes finales entre celles qui sont quasi one-hot, celles qui restent étalées mais distinctes et celles qui dupliquent presque une autre tête.
   :exlabel:`ex_multihead-nearly-identical-heads`

<!--en:9c826093-->
1. **Ce que compte réellement la borne.** ● La proposition de la :numref:`subsec_one-mixture-bottleneck` fixe les poids du softmax, mais sa borne d'erreur repose sur un fait plus faible : la lecture reçoit un seul vecteur $\mathbf{m} \in \mathbb{R}^{d_v}$ et doit produire la cible $\mathbf{t} \in \mathbb{R}^{2d_v}$.
    1. Soit $\mathbf{m} \in \mathbb{R}^{d_v}$ une fonction quelconque de $\mathbf{v}_1$ et $\mathbf{v}_2$, y compris un mélange dont les poids dépendent des valeurs, et soit $\mathbf{W}_o \in \mathbb{R}^{d_v
       \times 2d_v}$ une matrice quelconque. Montrez que
       $$\mathbb{E}\,\|\mathbf{m}\mathbf{W}_o - \mathbf{t}\|^2 \geq \tfrac{1}{2}\, \mathbb{E}\,\|\mathbf{t}\|^2.$$
       Déduisez-en que des clés dépendant du contenu, des couches supplémentaires ou une connexion résiduelle laissent cette borne intacte tant que la lecture est linéaire et reçoit $d_v$ nombres.
    1. Une couche de largeur $d$ comportant deux têtes de largeur $d_h = d/2$ reçoit les valeurs $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d/2}$ complétées par des zéros jusqu'à la largeur $d$. Donnez les poids d'attention de chaque tête, des projections de valeurs $\mathbf{W}_i^{(v)}$ et une projection de sortie $\mathbf{W}_o$ qui résolvent exactement la tâche. Comparez vos poids à ceux affichés à la :numref:`subsec_copy-both-learned`.
    1. Généralisez la proposition à $k$ positions sources portant des valeurs gaussiennes centrées réduites indépendantes $\mathbf{v}_1, \ldots, \mathbf{v}_k \in
       \mathbb{R}^{d_v}$ et à la cible $[\mathbf{v}_1; \ldots;
       \mathbf{v}_k]$. Chacune des $H$ têtes applique des poids fixes aux valeurs, les poids de la tête $i$ forment la ligne $i$ d'une matrice $\mathbf{A} \in \mathbb{R}^{H \times k}$, et une lecture linéaire observe les $H$ mélanges. Montrez que la meilleure erreur quadratique relative vaut
       $$1 - \frac{\operatorname{rank}(\mathbf{A})}{k},$$
       et que des poids softmax, dont les coefficients sont tous strictement positifs, peuvent atteindre $\operatorname{rank}(\mathbf{A}) = \min(H, k)$.
   :exlabel:`ex_multihead-what-the-bound-counts`

<!--en:a3a272ee-->
1. [code] **Partage des clés et des valeurs sur la tâche de double copie.** ● Soit une couche de largeur $d$ comportant $H$ têtes de requêtes de largeur $d_h = d/H$ et $H_\textrm{kv} < H$ têtes clés-valeurs.
    1. À l'aide du décompte de dimension de l'exercice :exref:`ex_multihead-what-the-bound-counts`, montrez qu'elle ne peut résoudre la tâche que si $H_\textrm{kv} d_h \ge d_v$, et que cette condition est suffisante.
    1. Entraînez une couche avec `train_copy_both(2, 1)`, dans laquelle deux têtes de requêtes partagent une tête clé-valeur. Déterminez les paramètres qui diffèrent entre les deux têtes et ceux qu'elles partagent, puis expliquez à partir de la tâche de double copie pourquoi la différence doit nécessairement se situer là où vous l'avez observée.
   :exlabel:`ex_multihead-sharing-keys-and-values`

<!--en:8c0660d6-->
[Discussions](https://d2l.discourse.group/t/36770)

<!--en:fb0a1644-->
Auto-attention, attention multi-têtes et partage clés-valeurs<br>**auto-attention · goulot du mélange à une tête · têtes parallèles en sous-espaces · décompte des FLOP et paramètres · GQA et MQA**

<!--en:629dbed1-->
::: {.slide title="Pourquoi une séquence doit s'interroger elle-même de plusieurs façons"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:913159b7-->
- **Arguments syntaxiques multiples :** dans *« Alice gave Bob the book »*, interpréter le verbe *gave* exige d'identifier celle qui donne, *Alice*, le destinataire, *Bob*, et l'objet, *book*.

<!--en:b1a1ec0c-->
- **Le goulot d'une tête unique :** une seule tête d'attention calcule *une* distribution de probabilité par requête et renvoie un seul vecteur mélangé ($64$ flottants dans GPT-2 small), moyennant ensemble tous les arguments consultés.

<!--en:289c384d-->
- **Têtes parallèles en sous-espaces :** exécuter $H$ recherches indépendantes en parallèle permet à un jeton de récupérer simultanément plusieurs arguments distincts.

<!--en:23178c32-->
::: {.slide title="Auto-attention : trois projections apprises par jeton"}

<!--en:bbfaf4b0-->
[Formulation de l'auto-attention]{.kicker}

<!--en:860561a9-->
- **Trois rôles distincts issus d'une même entrée $\mathbf{X} \in \mathbb{R}^{n \times d}$ :**
  $$\textrm{SelfAttention}(\mathbf{X}) = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$$

<!--en:99dc0daf-->
- **Requête ($\mathbf{q}_i = \mathbf{x}_i \mathbf{W}_q$) :** quelles caractéristiques contextuelles recherche la position $i$.

<!--en:1ea92cb9-->
- **Clé ($\mathbf{k}_j = \mathbf{x}_j \mathbf{W}_k$) et valeur ($\mathbf{v}_j = \mathbf{x}_j \mathbf{W}_v$) :** ce qu'annonce la position $j$ et quel vecteur de contenu elle renvoie lorsqu'elle est sélectionnée.

<!--en:8852c9e9-->
::: {.slide title="Pourquoi requêtes et clés exigent des matrices séparées"}

<!--en:ecf8bbbc-->
[Asymétrie de la recherche]{.kicker}

<!--en:75e169c3-->
- **Piège symétrique semi-défini positif ($\mathbf{W}_q = \mathbf{W}_k = \mathbf{W}$) :** poser $\mathbf{u}_i = \mathbf{x}_i \mathbf{W}$ rend la matrice de scores $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ symétrique et semi-définie positive.

<!--en:cd99b9cb-->
- **Borne d'auto-affinité de Cauchy-Schwarz :**
  $$s_{ij} \le \sqrt{s_{ii}\,s_{jj}}$$

<!--en:2cc5405c-->
- **Échec linguistique :** les scores sont symétriques ($s_{ij} = s_{ji}$), et comme $s_{ij} \le \max(s_{ii}, s_{jj})$, un verbe et un nom ne peuvent jamais *chacun* préférer l'autre à soi-même. Des matrices distinctes $\mathbf{W}_q \neq \mathbf{W}_k$ lèvent ces deux limites.

<!--en:28f93a01-->
::: {.slide title="Exemple détaillé : une tête sur une phrase de cinq mots"}

<!--en:97c38671-->
[Suivi de l'auto-attention]{.kicker}

<!--en:02917136-->
Représenter chaque mot de *« Alice gave Bob the book »* par un vecteur $9\text{D}$ concaténant un rôle grammatical one-hot $4\text{D}$ et un indicateur lexical one-hot $5\text{D}$, avec une largeur de tête $d_h = 2$ :

<!--en:861bbde8-->
| Jeton(s) | Rôle grammatical | Requête $\mathbf{x}_i\mathbf{W}_q$ | Clé $\mathbf{x}_i\mathbf{W}_k$ |

<!--en:8f58c532-->
| *Alice, Bob* | Personne | $(1, -1)$ | $(1, 1)$ |

<!--en:a78be9d0-->
| *gave* | Action (verbe) | $(1, 1)$ | $(1, -1)$ |

<!--en:a27ce4fd-->
| *book* | Chose | $(1, -1)$ | $(1, 1)$ |

<!--en:cbe2064b-->
| *the* | Mot grammatical | $(0, 0)$ | $(0, 0)$ |

<!--en:f527de4c-->
- **Scores pour *gave* :** sa requête $(1, 1)$ a un produit scalaire de $2$ avec la clé $(1, 1)$ de chaque nom et de $0$ avec *gave* et *the*.

<!--en:3b0018f6-->
- **Mise à l'échelle et softmax :** la division par $\sqrt{2}$ donne des scores de $1.41$ sur les trois noms et de $0$ ailleurs, soit des poids $e^{1.41}/(3e^{1.41}+2) \approx \mathbf{0.29}$ par nom et $\mathbf{0.07}$ sur *gave* et *the*.

<!--en:ea20b190-->
::: {.slide title="Visualiser une tête sur « Alice gave Bob the book »"}

<!--en:064c597f-->
[Géométrie et masquage causal]{.kicker}

<!--en:aba99a9a-->
![Une tête d'auto-attention évaluant « gave » face aux cinq mots.](../img/mdl-attention-self-attention.svg){.nostretch width=90%}

<!--en:e9abe0bc-->
::: {.slide title="Calculer une tête sur « Alice gave Bob the book »"}

<!--en:064c597f-2-->
[Géométrie et masquage causal]{.kicker}

<!--en:92f06108-->
::: {.slide title="Le goulot d'une tête unique : la tâche de double copie"}

<!--en:b8e68af2-->
[Limite en théorie de l'information]{.kicker}

<!--en:cb15d985-->
Dans la phrase étudiée, *gave* a reçu un mélange équilibré $0.29\,\mathbf{v}_{\textrm{Alice}} + 0.29\,\mathbf{v}_{\textrm{Bob}} + 0.29\,\mathbf{v}_{\textrm{book}}$. Pour quantifier pourquoi une seule tête ne peut pas démêler plusieurs arguments, on définit la **tâche de double copie** :

<!--en:bb10351d-->
- **Protocole :** deux positions sources portent des valeurs gaussiennes indépendantes $\mathbf{v}_1, \mathbf{v}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_v})$ avec des clés fixes dépendant uniquement de la position ; une requête doit produire $\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$ via une lecture linéaire.

<!--en:141693ee-->
- **Goulot du mélange unique :** comme les clés sont fixes, une tête unique attribue des poids fixes $(\alpha_1, \alpha_2)$ et ne transmet à la lecture qu'*un seul* vecteur de dimension $d_v$, $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$.

<!--en:3cb86014-->
![Une tête produit un unique mélange ; deux têtes fournissent deux mélanges indépendants.](../img/mdl-attention-one-head-averages.svg){.nostretch width=100%}

<!--en:71066c75-->
::: {.slide title="Proposition : toute tête unique perd la moitié de la variance"}

<!--en:4967cfe6-->
[Démonstration de la borne inférieure]{.kicker}

<!--en:48151b9e-->
- **Estimateur bayésien optimal :** étant donné $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$, l'estimateur de MSE minimale de $\mathbf{v}_1$ est $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \frac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\,\mathbf{m}$, laissant une variance résiduelle $\frac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$.

<!--en:878adbad-->
- **Conservation de l'erreur :** estimer $\mathbf{v}_2$ laisse une variance résiduelle $\frac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$ ; leur somme vaut $1$ sur une variance cible égale à $2$, soit une MSE relative de **$1/2$** (erreur quadratique moyenne en racine $\sqrt{1/2} \approx 0.707$) pour *tout* couple $(\alpha_1, \alpha_2)$.

<!--en:1c8e1201-->
- **Inversion exacte à deux têtes :** deux pondérations distinctes forment une matrice de mélange $2 \times 2$ inversible.

<!--en:6d32d664-->
::: {.slide title="Deux têtes inversent le mélange à la précision machine"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:4b35ed12-->
Deux têtes dotées de pondérations distinctes (même non saturées, comme $(0.88, 0.12)$ et $(0.12, 0.88)$) fournissent deux mélanges linéairement indépendants $[\mathbf{m}_1; \mathbf{m}_2] \in \mathbb{R}^{2d_v}$ qu'une lecture linéaire inverse à la précision `float32` :

<!--en:867609d4-->
Retrouver $k$ valeurs indépendantes de dimension $d_v$ exige simultanément deux ressources : (1) **au moins $k$ pondérations d'attention linéairement indépendantes** ($\operatorname{rank}(\mathbf{A}) = k$), et (2) **au moins $k\,d_v$ coordonnées totales en sortie** (capacité).

<!--en:35d1c339-->
::: {.slide title="Attention multi-têtes : recherches parallèles en sous-espaces"}

<!--en:63cf87bb-->
[Architecture multi-têtes]{.kicker}

<!--en:72ec7b7c-->
- **Projections en sous-espaces ($i = 1, \ldots, H$) :** chaque tête $i$ projette $\mathbf{X} \in \mathbb{R}^{n \times d}$ en largeur $d_h = d/H$ au moyen de $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$ :
  $$\mathbf{Z}_i = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)}$$

<!--en:f5f4b316-->
- **Concaténation et projection de sortie :** concaténer les $H$ sorties de têtes en un tenseur $n \times H d_h$ puis mélanger entre têtes à l'aide de $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ :
  $$\textrm{MHA}(\mathbf{X}) = [\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\,\mathbf{W}_o \in \mathbb{R}^{n \times d}$$

<!--en:097d2bc0-->
![L'attention multi-têtes exécute H recherches parallèles en sous-espaces et projette leurs sorties concaténées.](../img/mdl-attention-multi-head.svg){.nostretch width=100%}

<!--en:2ae790b2-->
::: {.slide title="Les nombres de paramètres et de FLOP sont indépendants de H"}

<!--en:0b56ca18-->
[Complexité de calcul]{.kicker}

<!--en:f70d4a42-->
- **Complexité dominante (avec $d_h = d / H$) :**
  $$\textrm{Params} = 4d^2, \qquad \textrm{FLOPs} = 8nd^2 + 4n^2 d$$

<!--en:652f4034-->
- **Couche de GPT-2 small ($d = 768, n = 1{,}024$) :** $2.36\text{M}$ de paramètres, $4.83\text{ GFLOPs}$ pour les projections et $3.22\text{ GFLOPs}$ pour les scores et le mélange des valeurs, valeurs identiques que l'on prenne $H = 1$ ou $H = 12$.

<!--en:b6e0d5c7-->
- **Pourquoi pas $H = d$ ($d_h = 1$) ?** À $d_h = 1$, les scores scalaires $q_i k_j$ sont monotones en $k_j$, de sorte que les requêtes ne peuvent se concentrer que sur les clés extrémales.

<!--en:08ed6180-->
::: {.slide title="Comparer convolution, récurrence et attention"}

<!--en:4bd45711-->
[Taxonomie des couches séquentielles]{.kicker}

<!--en:3ab708a0-->
| Type de couche | Complexité en FLOP | Étapes séquentielles | Longueur maximale de chemin |

<!--en:425f27f4-->
| **Conv. 1D (noyau $k$)** | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:638c75be-->
| **Récurrence (RNN)** | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:93ee534e-->
| **Auto-attention** | $O(nd^2 + n^2d)$ | **$O(1)$** | **$O(1)$** |

<!--en:5aed5527-->
- L'auto-attention atteint à la fois une profondeur séquentielle d'entraînement en $O(1)$ et une longueur de chemin directe de jeton à jeton en $O(1)$ ; son terme $4n^2d$ ne dépasse $8nd^2$ que lorsque $n > 2d$.

<!--en:370a67c4-->
![Connectivité, longueur de chemin et parallélisme de la convolution, de la récurrence et de l'auto-attention.](../img/mdl-attention-cnn-rnn-self-attention.svg){.nostretch width=100%}

<!--en:fa2722e1-->
::: {.slide title="Vectoriser les têtes par redimensionnement et transposition"}

<!--en:db66b284-->
[Axe de têtes groupé]{.kicker}

<!--en:ddaf6310-->
- Au lieu de lancer $H$ multiplications matricielles séparées dans une boucle Python, toutes les têtes sont projetées d'un seul coup en `(batch, n, H * d_h)`.

<!--en:55afb9a1-->
- **`split_heads` :** redimensionne l'axe des caractéristiques en `(batch, n, H, d_h)` puis transpose les axes `1` et `2` vers `(batch, H, n, d_h)` afin que `H` joue le rôle d'une dimension de lot.

<!--en:334952a6-->
- **`merge_heads` :** échange à nouveau les axes `1` et `2` puis aplatit `(H, d_h)` en `H * d_h` avant $\mathbf{W}_o$.

<!--en:6af436e6-->
![Découpage d'un tenseur projeté (n, d) en H têtes de largeur d_h = d/H.](../img/mdl-attention-head-split.svg){.nostretch width=100%}

<!--en:ce33121d-->
::: {.slide title="Implémenter MultiHeadAttention"}

<!--en:f18ec381-->
[Implémentation du module]{.kicker}

<!--en:ca0b4701-->
Un même module couvre l'attention multi-têtes (`num_kv_heads = num_heads`) et l'attention à requêtes groupées (`num_kv_heads < num_heads`). Le constructeur dimensionne les projections de clés et de valeurs selon `num_kv_heads` :

<!--en:df85fa8b-->
::: {.slide title="Implémenter MultiHeadAttention (suite)"}

<!--en:f18ec381-2-->
[Implémentation du module]{.kicker}

<!--en:03e5b86b-->
La passe avant sépare les têtes, répète chaque tête clé-valeur sur son groupe de requêtes et calcule l'attention :

<!--en:9c538dbd-->
::: {.slide title="Piège : redimensionner directement en (B, H, n, d_h)"}

<!--en:8d193ffc-->
[Bogue silencieux de tenseur]{.kicker}

<!--en:9095a8ae-->
- **Correct (redimensionner, puis permuter les axes 1 et 2) :** découpe le vecteur de dimension $d$ de chaque jeton en $H$ blocs de largeur $d_h$.

<!--en:97d83595-->
- **Erroné (`X.reshape(B, H, n, d_h)`) :** comme la mémoire est rangée ligne par ligne le long de l'axe séquentiel $n$, un redimensionnement direct regroupe les $n/H$ premiers *jetons* dans la « tête 0 ».

<!--en:8c07284f-->
- **Coïncidence trompeuse des formes :** les deux renvoient `(B, H, n, d_h)`, de sorte qu'aucune vérification de forme ne détecte le bogue.

<!--en:cd3e01aa-->
::: {.slide title="Couches multi-têtes entraînées sur la tâche de double copie"}

<!--en:63718f6d-2-->
[Vérification empirique]{.kicker}

<!--en:34c1f832-->
Entraînement de `MultiHeadAttention` ($d = 16$, valeurs $d_v = 8$ complétées à $16$, chaque modèle comptant $4 \times 16^2 = 1{,}024$ paramètres) pendant $2{,}000$ pas d'Adam sur la tâche de double copie :

<!--en:b7a9f3b2-->
- **$H = 1$ tête :** plafonne à une erreur relative de $0.71 \approx \sqrt{1/2}$ avec des poids d'attention proches de $(0.50, 0.50)$, conformément à la proposition.

<!--en:c5aa7129-->
- **$H \in \{2, 4\}$ têtes :** se spécialisent automatiquement (une tête place un poids $> 0.80$ sur $\mathbf{v}_1$ tandis qu'une autre place $< 0.20$ sur $\mathbf{v}_1$), abaissant l'erreur relative au niveau de l'arrondi `float32` ($\sim 10^{-7}$).

<!--en:6e99c590-->
::: {.slide title="Attention à requêtes groupées (GQA) et multi-requêtes (MQA)"}

<!--en:88e40e22-->
[Partage de têtes clés-valeurs]{.kicker}

<!--en:6067d522-->
- **Le goulot à la génération :** le décodage autorégressif met en cache les clés et valeurs passées en mémoire GPU ($2 \cdot H \cdot d_h$ flottants par jeton et par couche).

<!--en:5e53a177-->
- **GQA ($H_{\textrm{kv}} < H$) et MQA ($H_{\textrm{kv}} = 1$) :** partagent chaque tête clé-valeur sur un groupe de $H / H_{\textrm{kv}}$ têtes de requêtes, réduisant le cache KV d'un facteur $H / H_{\textrm{kv}}$ (p. ex. $36\text{ KiB} \to 12\text{ KiB}$/jeton sur GPT-2 small en 16 bits lorsque $12 \to 4$).

<!--en:e79e3c2e-->
- **Condition de capacité du sous-espace :** les têtes de valeurs partagées couvrent $H_{\textrm{kv}} d_h$ coordonnées par jeton ; copier des valeurs de dimension $d_v$ exige donc $H_{\textrm{kv}} d_h \ge d_v$ :

<!--en:11758bf4-->
![Topologies de partage des têtes clés-valeurs pour MHA, GQA et MQA.](../img/mdl-transformers-gqa.svg){.nostretch width=100%}

<!--en:eb302660-->
::: {.slide title="Tester le partage clés-valeurs sur la double copie"}

<!--en:63a4df4c-->
[Expériences GQA et MQA]{.kicker}

<!--en:3d36885e-->
L'évaluation de $(H, H_{\textrm{kv}}) \in \{(2, 1), (4, 2), (4, 1)\}$ avec $d = 16$ et $d_v = 8$ vérifie le seuil de capacité du sous-espace $H_{\textrm{kv}} d_h \ge d_v$ :

<!--en:656fed8b-->
- **Largeur de valeurs suffisante ($(2, 1)$ et $(4, 2)$) :** les deux vérifient $H_{\textrm{kv}} d_h = 8 = d_v$ et résolvent la tâche de double copie à la précision machine ($\sim 10^{-7}$) avec seulement $768$ paramètres au lieu de $1{,}024$.

<!--en:17410334-->
- **Goulot sur les valeurs ($(4, 1)$) :** dispose de quatre têtes de requêtes (quatre pondérations distinctes), mais seulement de $H_{\textrm{kv}} d_h = 1 \times 4 = 4 < 8$ coordonnées de valeurs partagées, retombant sur la borne d'erreur de $0.71$.

<!--en:cf220479-->
::: {.slide title="Auto-attention face à l'attention croisée"}

<!--en:0bb26711-->
[Routage des entrées]{.kicker}

<!--en:2bb81190-->
- **Auto-attention (`attention(X, X, X)`) :** requêtes, clés et valeurs proviennent toutes de la même séquence $\mathbf{X} \in \mathbb{R}^{n \times d}$, produisant une matrice de scores $n \times n$.

<!--en:1a3e9b40-->
- **Attention croisée (`attention(A, B, B)`) :** les requêtes proviennent de la cible $\mathbf{A} \in \mathbb{R}^{n \times d}$ tandis que les clés et valeurs proviennent de la source $\mathbf{B} \in \mathbb{R}^{m \times d}$, produisant une matrice de scores $n \times m$.

<!--en:2d72d086-->
- **Invariance par permutation de la source :** dans l'attention croisée non masquée, permuter les lignes $\mathbf{B} \mapsto \boldsymbol{\Pi}\mathbf{B}$ laisse inchangée la sortie associée à chaque requête de $\mathbf{A}$.

<!--en:21aa31d3-->
::: {.slide title="Vérification des acquis : têtes, FLOP et capacité de GQA"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:805ea78e-->
Vérifier la maîtrise du passage à l'échelle multi-têtes et des bornes de capacité :

<!--en:5f1d915c-->
1. **Croisement des FLOP :** pour une couche de largeur cachée $d = 4{,}096$ et $H = 32$ têtes ($d_h = 128$), à quelle longueur de séquence $n$ le nombre quadratique de FLOP de score et de mélange ($4n^2 d$) égale-t-il le nombre linéaire de FLOP de projection QKVO ($8nd^2$) ? Faire passer $H$ à $64$ modifie-t-il ce seuil ?

<!--en:ef42c541-->
2. **Borne générale de copie de $k$ valeurs :** si une requête unique utilise $H$ têtes de matrice de poids d'attention fixe $\mathbf{A} \in \mathbb{R}^{H \times k}$ pour récupérer $k$ valeurs gaussiennes indépendantes $[\mathbf{v}_1; \ldots; \mathbf{v}_k]$, quelle est l'erreur quadratique relative minimale ?

<!--en:9fe3f06f-->
3. **Invariance à l'ordre des mots :** si l'on échange *Alice* et *Bob* pour former *« Bob gave Alice the book »*, la sortie d'auto-attention non masquée en *gave* change-t-elle avec $H = 12$ têtes ?

<!--en:557b98b6-->
**Réponses :**

<!--en:95eb8e22-->
1. **$n = 2d = 8{,}192$ jetons** ($4n^2d = 8nd^2 \iff n = 2d$). Faire passer $H$ à $64$ ne modifie ni les deux termes dominants de FLOP ni le point de croisement.

<!--en:205a0e31-->
2. **$1 - \operatorname{rank}(\mathbf{A}) / k$** (à condition que la sortie dispose d'une capacité $H d_h \ge k d_v$) ; pour $H = 1$ et $k = 2$, $\operatorname{rank}(\mathbf{A}) = 1$ donne $1 - 1/2 = 1/2$.

<!--en:abe3e9d3-->
3. **Non.** Échanger deux jetons permute conjointement leurs clés et leurs valeurs dans chaque tête, de sorte que la somme pondérée en *gave* reste identique, ce qui motive les encodages positionnels (§{sec_positional-information}).

<!--en:0492d443-->
::: {.slide title="Résumé : auto-attention et têtes multiples"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:f1d94201-->
| Concept / variante | Forme mathématique / dimension | Paramètres et FLOP | Capacité clé / limite |

<!--en:b08a16e8-->
| **Tête unique ($H=1$)** | $\mathrm{softmax}\!\left(\frac{\mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$ | $3d d_h$ param. ; $O(nd d_h + n^2 d_h)$ | Forme 1 mélange par requête ; MSE $\ge 1/2$ en copie de 2 valeurs |

<!--en:9bf608b4-->
| **Matrices distinctes $\mathbf{W}_q \neq \mathbf{W}_k$** | Matrice de scores asymétrique $\mathbf{Q}\mathbf{K}^\top$ | Découple les sous-espaces de requêtes et clés | Échappe à la borne SDP $s_{ij} \le \sqrt{s_{ii}s_{jj}}$ des projections partagées |

<!--en:cdfc0045-->
| **Multi-têtes (MHA)** | $[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\mathbf{W}_o$, $d_h = d/H$ | **$4d^2$ param. ; $8nd^2 + 4n^2d$ FLOP** | $H$ mélanges distincts par requête pour un coût indépendant de $H$ |

<!--en:3d0b6926-->
| **Requêtes groupées (GQA)** | $H$ têtes de requêtes partagent $H_{\textrm{kv}}$ têtes KV | $(2 + 2 H_{\textrm{kv}}/H)d^2$ param. | Réduit le cache KV d'un facteur $H/H_{\textrm{kv}}$ ; exige $H_{\textrm{kv}}d_h \ge d_v$ |

<!--en:a1ea2100-->
| **Multi-requêtes (MQA)** | Les $H$ têtes de requêtes partagent $H_{\textrm{kv}} = 1$ tête KV | $(2 + 2/H)d^2$ param. | Réduction maximale $H\times$ du cache KV |

<!--en:a2172bd7-->
| **Attention croisée** | `attention(A, B, B)` ($n$ requêtes, $m$ clés) | $O((n+m)d^2 + nmd)$ FLOP | Achemine l'information de la source $\mathbf{B}$ vers la cible $\mathbf{A}$ |
