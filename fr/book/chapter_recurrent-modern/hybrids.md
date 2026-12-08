<!--en:1581b396-->
# Architectures hybrides

<!--en:533910c4-->
Chaque modèle de ce chapitre a perfectionné *la manière* dont un état de taille fixe est mis à jour – des portes aux dynamiques sélectives jusqu'aux règles delta correctrices d'erreur –, mais aucun d'eux ne peut stocker plus d'information que la taille de son état ne l'autorise. Lorsqu'un utilisateur colle un tableau de 64 codes produits accompagnés de leurs prix dans une instruction générative (prompt) et en réclame 20, un transformeur parcourt l'intégralité de son cache KV et récupère les jetons exacts, tandis qu'un modèle purement récurrent ne dispose que de ce qu'il a comprimé dans son état fixe avant même de savoir quels articles allaient être demandés. La récupération en contexte (apprentissage à quelques exemples en contexte, génération augmentée par récupération et édition de code) est le domaine où les modèles séquentiels à état fixe se heurtent à un plafond infranchissable.

<!--en:0346fd25-->
Le remède adopté par les modèles de langage récurrents déployés en production est pragmatique : entrelacer une petite fraction de couches d'attention complète parmi les blocs récurrents. Ci-dessous, nous établissons deux limites fondamentales du rappel à état fixe (une borne de comptage de bits issue de la théorie de l'information et la borne inférieure géométrique de Welch sur le recouvrement des clés), comparons `GatedDeltaNet` pur, l'attention pure et un hybride `GA` sur le rappel associatif multi-requêtes ainsi que sur WikiText-103 au niveau des octets, étudions par ablation la courte convolution séparable par canal qui associe les jetons adjacents de clé et de valeur, quantifions les économies de cache KV à l'inférence pour une longueur de contexte de 256K et récapitulons l'ensemble des mémoires séquentielles étudiées dans ce chapitre.

<!--en:ddc7e40e-->
## Limites d'un état de taille fixe

<!--en:91d6275e-->
### Comptage de bits

<!--en:d2b37c26-->
Par le principe des tiroirs, un état constitué de $M$ nombres stockés chacun sur $b$ bits possède au plus $2^{Mb}$ configurations distinctes. Pour distinguer et reproduire l'ensemble des $V^k$ séquences possibles de $k$ jetons tirés d'un vocabulaire de taille $V$, l'état doit vérifier :cite:`Jelassi.Brandfonbrener.Kakade.ea.2024` :

<!--en:b2c5104b-->
Ainsi, le nombre maximal de jetons qu'un état fixe peut rappeler croît linéairement avec la taille $M$ de l'état et demeure totalement indépendant de la longueur de contexte $T$, alors que le cache KV d'un transformeur croît linéairement avec $T$ et ne sature jamais.

<!--en:515f812f-->
En pratique, les mémoires matricielles linéaires atteignent une limite géométrique bien avant de saturer leur capacité brute en bits. Dans notre banc d'essai de rappel associatif ci-dessous, une séquence stocke jusqu'à 64 paires dont les clés sont tirées parmi 128 symboles et les valeurs parmi 4 symboles (soit au plus $128 \times 2 = 256$ bits d'information tabulaire, ou $64 \times 2 = 128$ bits pour les 64 valeurs), tandis que deux couches `GatedDeltaNet` dotées de 8 têtes d'états $4 \times 4$ en float32 contiennent $256 \times 32 = 8{,}192$ bits, soit plus de $30\times$ les bits nécessaires. Pourquoi une mémoire matricielle perd-elle des paires bien en deçà de son nombre brut de bits ?

<!--en:30455f5b-->
### Recouvrement des clés

<!--en:f3d79c22-->
Qu'une tête matricielle $\mathbf{S} \in \mathbb{R}^{d_v \times d_k}$ soit mise à jour de façon additive (:numref:`sec_matrix-state`) ou par la règle delta en direction de l'ajustement aux moindres carrés (:numref:`sec_deltanet`), une lecture linéaire exacte $\mathbf{S}\mathbf{k}_j = \mathbf{v}_j$ pour des valeurs arbitraires exige que les clés stockées soient linéairement indépendantes ; or $\mathbb{R}^{d_k}$ contient au plus $d_k$ vecteurs linéairement indépendants. Dès que le nombre $m$ de clés stockées dépasse la dimension $d_k$ de la tête, les clés *doivent* se chevaucher, quelle que soit la manière dont l'entraînement les choisit.

<!--en:7ccf6cc0-->
**Proposition (borne de Welch).** Soient $\mathbf{k}_1, \ldots, \mathbf{k}_m$ des vecteurs unitaires de $\mathbb{R}^{d_k}$ avec $m > d_k$. Alors la moyenne des carrés des produits scalaires sur toutes les paires distinctes $i \neq j$ est minorée par :cite:`Welch.1974` :

<!--en:3abeca33-->
**Démonstration.** Posons $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$. Sa trace vaut $\sum_{i=1}^m \|\mathbf{k}_i\|^2 = m$, de sorte que la somme de ses $d_k$ valeurs propres est égale à $m$. D'après l'inégalité de Cauchy–Schwarz, la somme des carrés de ses valeurs propres, qui vaut $\|\mathbf{G}\|_F^2 = \sum_{i,j} (\mathbf{k}_i^\top \mathbf{k}_j)^2$, est au moins égale à $m^2 / d_k$. En retranchant les $m$ termes diagonaux $(\mathbf{k}_i^\top \mathbf{k}_i)^2 = 1$, il reste au moins $m^2 / d_k - m = m(m - d_k)/d_k$ répartis sur les $m(m - 1)$ paires hors diagonale. $\blacksquare$

<!--en:832c8baa-->
Dans une tête de dimension $d_k = 4$, $m = 64$ clés unitaires ont nécessairement un recouvrement quadratique moyen d'au moins $60 / (4 \times 63) \approx 0.24$, presque indiscernable de celui de vecteurs unitaires aléatoires ($1/d_k = 0.25$). Élargir la tête à $d_k = 16$ abaisse le plancher de Welch à $48 / (16 \times 63) \approx 0.05$.

<!--en:77e4b707-->
Cela prédit deux signatures expérimentales nettes sur le rappel associatif multi-requêtes :

<!--en:26dc9108-->
1. Un empilement `GatedDeltaNet` pur se dégradera dès que le nombre $n$ de paires stockées dépassera la capacité de son état, tandis que quadrupler le nombre d'éléments d'état par couche (de $8 \times 4^2 = 128$ à $2 \times 16^2 = 512$ à largeur fixe $d = 32$) repoussera cette dégradation vers des charges en paires environ $4\times$ plus élevées.

<!--en:58a79148-->
2. Remplacer un seul des deux blocs récurrents par une attention causale complète (`GA`) supprimera entièrement cette chute de capacité, car la couche d'attention conserve chaque jeton dans son cache.

<!--en:cd1044c9-->
## Rappel avec une couche d'attention

<!--en:df9a25d5-->
### Quatre modèles

<!--en:4d445b3a-->
Nous testons quatre modèles `d2l.SeqLM` à deux blocs ($d = 32$) sur le rappel associatif multi-requêtes (`num_keys=128`, `num_values=4`, charges $n \in \{4, 8, 16, 32, 64\}$) :

<!--en:f339b3bb-->
- **`Gated DeltaNet` (`GG`) :** 8 têtes de taille 4 ($128$ éléments d'état par couche) ;

<!--en:16ef808a-->
- **`Gated DeltaNet, 4x state` (`GG, num_heads=2`) :** 2 têtes de taille 16 ($512$ éléments d'état par couche, même nombre de paramètres) ;

<!--en:febf868e-->
- **`attention` (`AA`) :** attention causale à 2 têtes (`d2l.AttentionMixer`) dotée de la même convolution causale séparable par canal de largeur 4 sur $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ et sans encodage positionnel (`rope=False`) ;

<!--en:5c822ac4-->
- **`hybrid` (`GA`) :** `GatedDeltaNet` dans le bloc 1 suivi de `AttentionMixer` dans le bloc 2.

<!--en:214b301b-->
### Balayage des charges de rappel

<!--en:dfe57736-->
Nous entraînons deux graines de chaque architecture pendant 2000 mises à jour avec `d2l.train_recall` et évaluons l'exactitude selon la charge en paires.

<!--en:04afeb82-->
Nous moyennons maintenant les courbes de rappel sur les deux exécutions de chaque variante et traçons l'exactitude en fonction du nombre de paires stockées $n \in \{4, 8, 16, 32, 64\}$ :

<!--en:a5d956ab-->
Les deux prédictions se vérifient :

<!--en:aa25a4c0-->
1. **Mise à l'échelle de la capacité d'état dans `GatedDeltaNet` :** avec 128 éléments d'état par couche (`GG`), le rappel chute d'environ $1.00$ pour 4 paires à une valeur comprise entre $0.6$ et $0.7$ pour 32 paires, puis à environ $0.5$ pour 64 paires. Quadrupler l'état à 512 éléments par couche (`Gated DeltaNet, 4x state`) maintient le rappel près de $1.00$ jusqu'à 32 paires ; à 64 paires, le modèle retrouve encore la plupart des paires, entre environ $0.8$ et $1.0$ selon l'exécution.

<!--en:30b597ae-->
2. **Une seule couche d'attention rétablit un rappel exact :** tant `attention` (`AA`) que le modèle `hybrid` (`GA`) atteignent un rappel de $1.00$ pour toutes les charges jusqu'à 64 paires et lors de chaque exécution, faisant écho aux résultats à grande échelle obtenus par :citet:`Waleffe.Byeon.Riach.ea.2024`.

<!--en:564d270c-->
### La convolution courte

<!--en:b22823a2-->
Pourquoi avons-nous placé une convolution causale séparable par canal de largeur 4 devant nos mélangeurs récurrents et d'attention ? En rappel associatif, chaque valeur arrive au jeton $t$ immédiatement *après* sa clé au jeton $t - 1$. Sans mélange local de jetons (`conv_width=1`), une couche unique à état matriciel ne voit au pas $t$ que le jeton de valeur et ne peut pas l'associer au jeton de clé qui précède. Retirons par ablation cette convolution en fixant `conv_width=1` dans `GG` :

<!--en:667dd67d-->
Supprimer la convolution causale de largeur 4 dégrade le rappel à chacune des charges testées (d'environ $10$ à $35$ points de pourcentage, abaissant même le rappel à 4 paires entre $0.8$ et $0.9$).

<!--en:a2021b28-->
## Modélisation du langage à taille égale

<!--en:13387905-->
Comment `GatedDeltaNet` pur (`GGGG`), un hybride 3 pour 1 (`GGGA`) et la variante `attention` causale pure (`AAAA`) se comparent-ils sur notre banc d'essai WikiText-103 au niveau des octets (`d2l.SeqLM`, 4 blocs en largeur $d = 256$) ? Nous posons la question à deux échelles : d'abord sur les fenêtres de 128 octets utilisées tout au long de ce chapitre, puis sur des fenêtres de 1024 octets afin de vérifier si un contexte plus long sépare un état fixe d'un cache croissant. Dans les deux cas, nous entraînons pendant 8000 pas au lieu des 1000 pas des sections précédentes, car un modèle n'apprend à exploiter le contexte lointain que tardivement au cours de l'entraînement. Les pertes ci-dessous sont donc plus basses que celles des tableaux de texte antérieurs et ne peuvent pas leur être comparées directement.

<!--en:ce088511-->
### Fenêtres courtes

<!--en:48587b4d-->
Nous chargeons d'abord le jeu de données `WikiText103` à fenêtres de 128 octets :

<!--en:e4be558e-->
Pour être équitable, la comparaison requiert une variante supplémentaire. Mamba, l'attention linéaire à portes et Gated DeltaNet mélangent tous les jetons voisins à l'aide d'une convolution causale de largeur 4 avant leur récurrence, alors que le mélangeur d'attention de nos bancs d'essai textuels n'en comportait aucune. Une avance de `GatedDeltaNet` sur `attention` pourrait donc provenir de la convolution plutôt que de la mémoire. Nous dotons l'attention de cette même convolution dans une quatrième variante, comme nous l'avions fait lors de l'expérience de rappel.

<!--en:52d2eb8f-->
À cette fin, `text_model(layout, d)` construit un `d2l.SeqLM` à 4 blocs dont les mélangeurs suivent une chaîne `layout` de quatre lettres choisies parmi `'G'` (`GatedDeltaNet`, 4 têtes), `'A'` (`AttentionMixer`, 8 têtes), `'C'` (la même attention précédée d'une convolution causale de largeur 4) et `'R'` (un `GRU`, pour les fenêtres longues ci-dessous) :

<!--en:d3490b2b-->
Nous entraînons deux exécutions de chacune des architectures `'GGGG'`, `'GGGA'`, `'AAAA'` et `'CCCC'` en largeur $d = 256$ pendant 8000 pas via `d2l.text_table` :

<!--en:83039a31-->
Sur des fenêtres de 128 octets, trois des quatre variantes terminent au coude-à-coude : `Gated DeltaNet` vers $1.16$ nat par octet, et l'hybride `GGGA` ainsi que l'attention munie de la convolution vers $1.15$. Seule la variante `attention` dépourvue de convolution se détache en retrait d'environ $0.03$, à $1.18$. À cette longueur, la perte est dominée par la syntaxe locale : elle ne varie presque plus après les 16 premiers octets d'une fenêtre (:numref:`subsec_deep-rnn`), de sorte que le tableau mesure essentiellement la qualité avec laquelle un mélangeur combine des octets voisins.

<!--en:43b6a5d3-->
La convolution explique donc l'intégralité du déficit de l'attention simple. Munie de cette convolution, l'attention fait jeu égal avec l'hybride. Tous deux devancent `Gated DeltaNet` d'au plus $0.01$, soit à peu près l'écart qui sépare deux exécutions d'une même variante : nous n'en tirons donc aucune hiérarchie. Sur des fenêtres courtes, ni la mémoire matricielle ni le cache ne procurent d'avantage que le mélange local n'explique déjà, et l'unique couche d'attention de l'hybride n'apporte rien de mesurable. Cette couche compte là où une recherche exacte à longue portée est requise (exercice :exref:`ex_hybrids-recall-in-text`). Compte-t-elle sur du texte réel dès que les fenêtres deviennent suffisamment longues ?

<!--en:d343be28-->
### Fenêtres longues

<!--en:ebd23841-->
Des fenêtres de 128 octets ne peuvent pas révéler ce qu'un état fixe perd face à un cache croissant, ni ce qu'un vecteur d'état perd face à une mémoire matricielle. Nous entraînons donc quatre mélangeurs sur des fenêtres de 1024 octets : un empilement de couches `GRU` (`'RRRR'`), `Gated DeltaNet`, l'hybride `GGGA` et l'attention munie de la convolution. La taille du lot passe de 64 à 8 afin que chaque pas voie toujours le même nombre d'octets et que les 8000 pas parcourent le même volume de texte.

<!--en:70047655-->
La moyenne sur toute une fenêtre masque l'endroit précis de la fenêtre où chaque modèle progresse. Un modèle qui exploite l'ensemble de son contexte continue de s'améliorer à mesure que la position avance, tandis qu'un modèle qui ne résume que les octets récents cesse rapidement de gagner. Pour les départager, nous moyennons la perte de validation des deux exécutions par tranches de positions $[a, 2a)$ dont la longueur double à chaque fois, des octets 16–31 jusqu'aux octets 512–1 023 :

<!--en:1ca8c683-->
Des fenêtres plus longues profitent à tous les modèles entraînés aux deux longueurs. `Gated DeltaNet` termine entre $1.11$ et $1.12$ et l'hybride entre $1.07$ et $1.08$, contre $1.16$ et $1.15$ sur des fenêtres de 128 octets. L'attention avec convolution termine vers $1.07$ dans la plupart des exécutions ; environ une exécution sur cinq s'arrête plutôt près de $1.12$, pour une raison que nous expliquons plus loin. Le `GRU` atteint $1.09$. C'est de loin la variante la plus lente, prenant au moins deux fois plus de temps par pas que la suivante, car elle est la seule à traiter la fenêtre un pas après l'autre.

<!--en:481c9327-->
Les trois variantes qui faisaient jeu égal sur fenêtres courtes se séparent désormais nettement, et les colonnes du tableau montrent où s'opère la divergence. Des 128 premiers octets d'une fenêtre aux 512 derniers, la perte du `GRU` baisse d'environ $0.07$ et celle de `Gated DeltaNet` d'environ $0.08$. L'hybride gagne environ $0.13$, et l'attention, dans la majorité des exécutions, environ $0.16$. La figure localise ce gain plus finement. Jusqu'à l'octet 127, les états fixes tiennent bon : le `GRU` est le plus bas dans chaque tranche, l'attention est la plus haute dans les premières tranches et l'hybride est indiscernable de `Gated DeltaNet` pur. Au-delà de l'octet 128, le `GRU` et `Gated DeltaNet` ne gagnent presque plus rien, environ $0.03$ jusqu'à la dernière tranche. L'hybride, lui, continue de descendre : il distance `Gated DeltaNet` dès l'octet 128 et passe également sous le `GRU` à partir de l'octet 256. Sur les octets 512–1 023, il devance `Gated DeltaNet` d'environ $0.05$ et le `GRU` d'environ $0.02$. Toute cette avance provient de l'unique couche d'attention logée dans son quatrième bloc.

<!--en:7de36247-->
L'attention descend le plus bas, mais pas lors de chaque exécution. La plupart du temps, elle finit entre $1.03$ et $1.04$ sur les octets 512 à 1,023, soit environ $0.02$ devant l'hybride, ce qui en fait le meilleur des quatre modèles. Environ une exécution sur cinq décroche toutefois : elle termine vers $1.12$ au global et vers $1.10$ dans la dernière tranche, pas mieux que `Gated DeltaNet`. La figure affiche la moyenne des deux exécutions du tableau ; lorsque l'une d'elles décroche ainsi, la courbe de l'attention finit donc au-dessus de celle de l'hybride et non en dessous.

<!--en:4d86a6c5-->
Ces deux types d'exécutions se distinguent par un seul événement. Pendant le premier millier de pas environ, toutes les exécutions suivent la même perte d'entraînement. Dans la plupart d'entre elles, la perte chute ensuite brusquement d'environ $0.05$ à un pas situé entre 1000 et 5000. Une exécution retardataire décroît régulièrement sans jamais présenter ce décrochage. Ce décrochage correspond au moment précis où l'attention apprend à copier. Un texte se répète : un nom, une date ou une tournure réapparaissent souvent à moins d'un kilo-octet d'intervalle. Un modèle qui retrouve l'occurrence antérieure des octets qu'il vient de lire et prédit l'octet qui les suivait alors gagne à chacune de ces répétitions. :citet:`Olsson.Elhage.Nanda.ea.2022` nomment ce circuit une *tête d'induction* (induction head), déjà rencontrée à la :numref:`sec_what-attention-computes`. Nous pouvons la tester directement : sur des fenêtres contenant deux fois le même passage de 512 octets, une exécution ayant connu son décrochage prédit la seconde copie à une perte valant $0.6$ à $0.8$ fois celle de la première, tandis qu'une exécution retardataire prédit les deux copies pratiquement à la même perte tout au long des 8000 pas. Sur les 128 premiers octets d'une fenêtre, où il n'y a guère matière à copier, les deux types d'exécutions sont indiscernables.

<!--en:4ae70aed-->
Une exécution retardataire n'est pas instable : sa perte ne diverge pas et ses gradients sont aussi grands que ceux des autres exécutions. Elle est simplement en retard. Le pas auquel le circuit se forme varie selon la graine aléatoire, et le programme en cosinus ne laisse plus qu'un taux d'apprentissage très faible après environ le pas 6,000, si bien qu'une exécution qui n'a pas encore formé le circuit à ce stade ne le forme plus du tout. La convolution courte aide ici comme elle l'a fait dans la tâche de rappel : sans elle, la plupart des exécutions n'ont toujours pas connu de décrochage au pas 5000. Nous avons également essayé d'autres taux d'apprentissage, la suppression de la décroissance des poids et un nombre différent de têtes d'attention : les ratés sont devenus plus rares dans un cas, mais n'ont disparu dans aucun. De telles chutes soudaines sont typiques lorsqu'un réseau doit assembler un circuit à partir de sous-parties peu utiles isolément, et constituent une excellente raison d'entraîner plusieurs graines avant de classer deux architectures.

<!--en:eafdd120-->
Avec un contexte long et un entraînement suffisant, le texte manifeste donc sous une forme atténuée ce qu'avait révélé la tâche de rappel : le cache croissant tire le meilleur parti des octets lointains, une seule couche d'attention parmi trois couches récurrentes récupère une bonne part de ce gain, et un état fixe seul est celui qui en profite le moins. Sur des fenêtres de 128 octets, il n'existe pas d'octets lointains à exploiter, raison pour laquelle le tableau à fenêtres courtes ne pouvait pas le montrer.

<!--en:2f913eb3-->
## Mémoire d'inférence

<!--en:e1f1db72-->
Lors de la génération autorégressive, la mémoire consommée par séquence détermine à la fois la taille du lot maximale en service et la vitesse de décodage limitée par la bande passante mémoire :

<!--en:15134214-->
- **Couche d'attention à requêtes groupées** ($n_\textrm{kv} = 8$ têtes clé–valeur de dimension $d_\textrm{head} = 128$ en flottants 16 bits) : stocke $2 \times n_\textrm{kv} \times d_\textrm{head} \times 2 = 4\textrm{ KB}$ *par jeton*, atteignant $512\textrm{ MB}$ par couche à $T = 128\textrm{K}$ jetons.

<!--en:430070c6-->
- **Couche récurrente ou à état matriciel** (par exemple Mamba-2 en largeur $4{,}096$ avec $8{,}192$ canaux et une dimension d'état $128$ en flottants 16 bits) : stocke un volume fixe de $8{,}192 \times 128 \times 2 = 2\textrm{ MB}$ *indépendamment de la longueur de contexte* (dépassé par le cache KV de la couche d'attention après seulement $512$ jetons).

<!--en:b79cac3d-->
Dans une architecture hybride, seules les couches d'attention accumulent un cache KV croissant (:numref:`fig_hy-cache`). Un modèle à 32 couches comportant 4 couches d'attention (1 sur 8, comme dans Jamba :cite:`Lieber.Lenz.Bata.ea.2024`) ramène le cache à 256K jetons de $32\textrm{ GB}$ à $4\textrm{ GB}$, tandis que les hybrides Gated DeltaNet 3 pour 1 tels que Qwen3-Next :cite:`Qwen.Team.2025` et Kimi Linear :cite:`Kimi.Team.2025b` réduisent le cache KV d'un facteur $4\times$.

<!--en:13c29e5e-->
![Mémoire conservée par séquence lors de la génération, en fonction de la longueur de contexte, pour un modèle à 32 couches doté d'une attention à requêtes groupées (8 têtes clé–valeur de dimension 128) et d'états récurrents de taille Mamba-2, en nombres 16 bits. Le cache d'un transformeur atteint 32 Go à 256K jetons ; un modèle purement récurrent demeure à 64 Mo à toute longueur ; un hybride comportant 4 couches d'attention ne retient qu'un huitième du cache du transformeur.](../img/mdl-modernrnn-hybrid-cache.svg)

<!--en:a459749c-->
## Comparaison des mémoires du chapitre

<!--en:26f760e5-->
Le :numref:`tab_hy-memories` compare tous les mélangeurs de séquences construits dans ce chapitre aux côtés de l'attention causale et du modèle hybride ($d$ désignant la largeur du modèle, $N$ la dimension d'état, $H = 2d$ le nombre de canaux étendus dans Mamba, $h$ le nombre de têtes et $T$ la longueur de séquence).

<!--en:2a9162ec-->
:Les mémoires de ce chapitre. Texte : perte de validation en nats par octet sur WikiText-103 au niveau des octets, fenêtres de 128 octets, deux exécutions par modèle ; nombre de paramètres entre parenthèses. Les modèles de cette section ont été entraînés pendant 8000 pas et les autres pendant 1,000, de sorte que seules les pertes obtenues au même nombre de pas sont comparables. Sur des fenêtres de 1024 octets après 8000 pas, l'attention munie de la convolution arrive en tête dans la plupart des exécutions, devant l'hybride, le GRU et Gated DeltaNet.

<!--en:a5ea812f-->
| Mémoire | État par couche en génération | Entraînement | Tâche synthétique | Texte |

<!--en:88b2912a-->
| LSTM, GRU | $2d$, $d$ | un pas après l'autre | des portes initialisées près de un conservent un symbole sur 200 pas ; initialisées à un demi, elles le perdent avant 50 | 1,29 à 1,30 (4,3 M, 3,8 M) |

<!--en:0ae789be-->
| minGRU | $d$ | balayage | au niveau du hasard après 100 pas ; avec les échelles temporelles de S4D, rappelle après 1000 | 1,34 à 1,35 (2,8 M) |

<!--en:25e70d9e-->
| S4D | $dN$ | convolution ou balayage | rappelle après 1000 pas ; au plus un sur cinq en copie sélective | non entraîné |

<!--en:9a79917b-->
| Mamba | $HN$ | balayage | 0,98 ou plus en copie sélective | 1,30 (4,0 M) |

<!--en:c50f8233-->
| attention linéaire à portes | $d^2/h$ | par blocs | environ la moitié de 64 paires avec 128 éléments, davantage avec 512 | non entraîné |

<!--en:b595eddd-->
| Gated DeltaNet | $d^2/h$ | par blocs avec résolution triangulaire | 0,95 ou plus sur clés réécrites, contre environ 0,9 pour l'attention linéaire à portes | 1,16 après 8000 pas (3,6 M) |

<!--en:d7787a68-->
| attention | $2dT$ | attention fusionnée sur toutes les positions | chaque paire à toute charge | 1,38 à 1,39 ; après 8000 pas 1,18 et 1,15 avec la convolution de largeur 4 (3,3 M) |

<!--en:932de43b-->
| hybride | états récurrents plus $2dT$ par couche d'attention | les deux | chaque paire, avec de l'attention dans un bloc sur deux | 1,15 après 8000 pas (3,5 M) |

<!--en:4dd42c83-->
Lire ce tableau d'une colonne à l'autre résume les compromis de conception :

<!--en:bf16ff18-->
- Pour **le traitement de flux à basse consommation ou le traitement continu de capteurs et d'audio**, où la recherche exacte de jetons passés arbitraires n'est pas requise, les récurrences à portes classiques ou les SSM sélectifs assurent un traitement compact à état en $O(1)$.

<!--en:b787eadd-->
- Pour **les modèles de fondation à long contexte**, entrelacer des récurrences matricielles à règle delta parallélisées par blocs (`GatedDeltaNet`) ou des SSM sélectifs (`Mamba-2`) avec une faible proportion de couches d'attention complète ($1{:}3$ à $1{:}7$) réunit un entraînement parallèle en temps linéaire, des caches KV d'inférence réduits d'un facteur $4\times$ à $8\times$ et un rappel exact adressable par le contenu.

<!--en:30ac03ff-->
## Résumé

<!--en:ca8a0f99-->
Un état de taille fixe composé de $M$ nombres de $b$ bits chacun peut distinguer au plus $2^{Mb}$ historiques ($Mb \ge k \log_2 V$ pour rappeler $k$ jetons issus d'un vocabulaire $V$). Dans les couches à état matriciel, la capacité est limitée plus tôt encore par la géométrie : d'après la borne de Welch, $m > d_k$ clés unitaires de $\mathbb{R}^{d_k}$ ont nécessairement un recouvrement quadratique moyen d'au moins $(m - d_k)/(d_k(m - 1))$, ce qui engendre de l'interférence entre clés tant pour les mises à jour additives que pour la règle delta. En rappel associatif multi-requêtes, un modèle `GatedDeltaNet` pur se dégrade dès que le nombre de paires dépasse le nombre d'éléments de son état, tandis que quadrupler ces éléments fait croître la capacité en proportion et que remplacer un seul bloc récurrent par de l'attention complète (`GA`) rétablit un rappel de $100\%$ à toutes les charges. Une convolution causale de largeur 4 placée devant le mélangeur est indispensable pour que des jetons clé et valeur adjacents puissent être liés au sein d'une même couche. Sur du texte au niveau des octets, les écarts sont plus réduits et dépendent de la longueur de la fenêtre. Sur des fenêtres de 128 octets, `Gated DeltaNet`, l'hybride et l'attention munie de la convolution terminent à moins d'environ $0.01$ nat par octet les uns des autres après 8000 pas, et le retard d'environ $0.03$ de l'attention simple disparaît dès qu'elle reçoit la même convolution. Sur des fenêtres de 1024 octets, les modèles se séparent au-delà de l'octet 128 : l'attention tire le meilleur parti du contexte lointain dans la majorité des exécutions, suivie par l'hybride, tandis que `Gated DeltaNet` pur est celui qui gagne le moins. Lors de la génération, seules les couches d'attention d'un hybride requièrent un cache KV croissant, réduisant la mémoire de cache d'inférence en proportion de la fraction de couches d'attention.

<!--en:2294243a-->
## Exercices

<!--en:4cd5dd58-->
1. **La borne de comptage.** Un modèle lit une chaîne de $k$ jetons issus d'un vocabulaire de taille $V$ et doit ensuite la reproduire.
    1. Démontrez l':eqref:`eq_hy-counting` pour un modèle dont l'état entre la lecture et l'écriture comporte $M$ nombres de $b$ bits et dont la sortie est une fonction déterministe de cet état.
    1. Supposons au contraire que le modèle puisse produire une chaîne erronée avec probabilité au plus $\epsilon$ lorsque la chaîne est tirée uniformément. Montrez que $Mb \ge k \log_2 V + \log_2(1 - \epsilon)$. (Indication : comptez le nombre de chaînes que chaque état peut décoder correctement.)
    1. Combien de jetons issus d'un vocabulaire de taille 50 000 un modèle doté de 48 couches d'état Mamba-2, de 2 Mo chacune en nombres 16 bits, peut-il copier au maximum ? Pourquoi aucun modèle de cette taille ne s'en approche-t-il en pratique ?

<!--en:5b29ceba-->
1. **Mémoire pour de nombreux utilisateurs.** Un GPU de 80 Go sert un modèle à 32 couches présentant les tailles de cache de la :numref:`fig_hy-cache`, une fois 16 Go de la mémoire du GPU occupés par les poids.
    1. Combien de séquences de 128K jetons le GPU peut-il servir simultanément avec le transformeur, l'hybride à 4 couches d'attention et le modèle récurrent ?
    1. Une attention à requêtes groupées comptant moins de têtes clé–valeur et une quantification du cache sur 8 bits divisent chacune le cache par deux. Appliquez ces deux modifications au transformeur ainsi qu'à l'hybride, et refaites le calcul. Laquelle de ces deux modifications pourrait également réduire les états récurrents de l'hybride, et quelle part de la mémoire de l'hybride ces états occupent-ils une fois les deux modifications appliquées ?

<!--en:f1e0b0a0-->
1. **Recouvrement et entraînement.**
    1. Jusqu'à quel point l'entraînement peut-il rendre les clés d'une tête meilleures que des clés aléatoires ? Divisez la borne de l':eqref:`eq_hy-welch` par $1/d_k$, le recouvrement quadratique moyen de clés unitaires aléatoires, et évaluez ce rapport pour 64 clés en dimensions 4, 8, 16 et 32. Dans lesquelles de ces têtes des clés entraînées peuvent-elles être nettement meilleures que des clés aléatoires ?
    1. [code] Entraînez le petit modèle Gated DeltaNet du balayage avec 4000 et 8000 mises à jour (`num_updates` de `d2l.train_recall`). Son rappel sur 32 et 64 paires se rapproche-t-il de celui de l'hybride ? Qu'indique ce résultat sur la question de savoir si ce petit modèle manque d'entraînement ou de capacité ?
    1. [code] Tirez les clés parmi 64 puis parmi 512 clés possibles (`num_keys`, en adaptant le vocabulaire de `recall_model` en conséquence). Une séquence ne stocke toujours qu'au plus 64 paires. Pourquoi le nombre de clés possibles peut-il malgré tout modifier le rappel ?

<!--en:98942848-->
1. [code] **Où placer l'attention et en quelle quantité ?**
    1. Entraînez l'hybride `AG`, où l'attention figure dans le premier bloc, et comparez son rappel à celui de `GA`. La position de la couche d'attention importe-t-elle ? Examinez quelle couche est en mesure de réunir chaque clé avec la valeur qui la suit.
    1. Entraînez des modèles à quatre blocs `GGGG`, `GGGA` et `GAGA` de même largeur. Deux couches récurrentes supplémentaires déplacent-elles la courbe de rappel autant que le faisait un quadruplement de l'état par couche, et une seule couche d'attention sur quatre suffit-elle encore à rappeler chaque paire ?

<!--en:4eaa1cad-->
1. [code] **Le rappel dans le texte.** Dans les fenêtres de validation de WikiText-103 au niveau des octets, marquez les positions dont l'octet complète une chaîne d'au moins huit octets déjà apparue plus tôt dans la même fenêtre.
   :exlabel:`ex_hybrids-recall-in-text`
    1. Comparez la perte des modèles entraînés Gated DeltaNet, hybride et attention (`trained`) aux positions marquées et à toutes les autres positions. L'avantage de l'attention sur le rappel se manifeste-t-il là où le texte se répète ?
    1. Répétez l'expérience avec des fenêtres de 512 octets (`num_steps=512`, avec moins de fenêtres par pas). Comment évolue la proportion de positions marquées et, avec elle, l'écart entre les modèles ?

<!--en:4e181a9c-->
1. [code] **Observer la formation du circuit de copie.** Construisez des fenêtres de validation de 1024 octets dont la seconde moitié répète la première. Entraînez l'attention munie de la convolution (`'CCCC'`) sur des fenêtres ordinaires de 1024 octets et, tous les 250 pas, relevez la perte d'entraînement ainsi que le rapport entre la perte sur la seconde moitié des fenêtres répétées et la perte sur la première moitié.
    1. À quel pas ce rapport passe-t-il sous 1, et la perte d'entraînement chute-t-elle au même pas ?
    1. Répétez l'expérience avec plusieurs graines aléatoires. Dans quelle mesure le pas du décrochage varie-t-il, et à quoi ressemble une exécution qui ne connaît aucun décrochage en 8000 pas ?

<!--en:8eef31cf-->
[Discussions](https://d2l.discourse.group/t/36785)

<!--en:f2eef1a1-->
Architectures hybrides : associer la récurrence à l'attention globale<br>**bornes de capacité informationnelle et de Welch · hybrides Gated DeltaNet + attention · liaison par convolution locale · passage à l'échelle du cache KV**

<!--en:2ecef890-->
::: {.slide title="Pourquoi tout état de taille fixe se heurte à un plafond en contexte"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:72330d61-->
- **Limite de compression avant requête :** un état récurrent fixe $\mathbf{S}_t$ doit comprimer les $64$ paires de l'instruction *avant* de savoir quelles $20$ clés seront interrogées.

<!--en:f385eadb-->
- **Consultation par attention après requête :** l'attention complète conserve la table KV brute pour un accès direct exact au prix d'une mémoire en $O(T)$.

<!--en:64d6b809-->
- **Le principe hybride :** entrelacer 1 couche d'attention clairsemée toutes les 3 à 7 couches récurrentes.

<!--en:477dfd88-->
::: {.slide title="Limite 1 : la borne de comptage de bits en théorie de l'information"}

<!--en:9225a70c-->
[Limite de capacité par principe des tiroirs]{.kicker}

<!--en:84e1b112-->
- **Abondance de bits bruts :** le modèle `GG` à 2 couches ($8$ têtes de $4 \times 4$) contient **$8{,}192$ bits `float32`**, tandis que $64$ réponses à quatre valeurs ne portent que **$128$ bits** ($>30\times$ moins).

<!--en:81f3e58b-->
- **Goulet d'étranglement algébrique :** les mémoires matricielles saturent le rang $d_k$ bien avant d'épuiser leurs bits flottants bruts.

<!--en:af9ab242-->
::: {.slide title="Limite 2 : indépendance linéaire et borne de recouvrement de Welch"}

<!--en:67ff6741-->
[Limite géométrique de capacité]{.kicker}

<!--en:43fc1db2-->
- **Déficit de rang $d_k$ de Gram :** $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$ est de trace $m$ et de rang $\le d_k$, si bien que Cauchy–Schwarz impose $\|\mathbf{G}\|_F^2 \ge m^2 / d_k$.

<!--en:ed7abb7a-->
- **Plancher linéaire universel :** s'applique à *toute* lecture matricielle linéaire $\mathbf{y} = \mathbf{S}\mathbf{q}$ (`GLA`, `DeltaNet`, `Longhorn`).

<!--en:50d16e95-->
::: {.slide title="Ce que prédit la borne de Welch pour des plongements de clés entraînés"}

<!--en:76f3550d-->
[De la théorie à l'expérience]{.kicker}

<!--en:4e528ce1-->
- **Pour $d_k = 4, m = 64$ :** la borne inférieure de Welch ($0.2381$) représente **$95.2\%$** du recouvrement aléatoire ($1/4 = 0.2500$), ne laissant presque aucune marge à la descente de gradient pour réduire la diaphonie.

<!--en:9f7dd6d6-->
- **Pour $d_k = 16, m = 64$ :** la borne de Welch chute d'un facteur $5\times$ à **$0.0476$**, prédisant un gain de capacité d'un facteur $4\times$ lorsque la largeur de tête quadruple à largeur de modèle fixe $d = 32$.

<!--en:f2fe10a9-->
::: {.slide title="Quatre architectures à 2 blocs sur le rappel associatif"}

<!--en:9e700cb8-->
[Protocole expérimental contrôlé]{.kicker}

<!--en:e9d725ef-->
- **Quatre empilements appariés à 2 blocs ($d = 32$) :**
  1. `GG` ($8$ têtes de $4 \times 4 = 128$ flottants/couche).
  2. `GG, 4x state` ($2$ têtes de $16 \times 16 = 512$ flottants/couche, mêmes paramètres).
  3. `AA` ($2$ couches d'attention causale complète).
  4. Hybride `GA` (`GatedDeltaNet` $\to$ `Attention`, $50\%$ de cache KV).

<!--en:de42743a-->
::: {.slide title="Rappel associatif multi-requêtes : de 4 à 64 paires clé–valeur"}

<!--en:64d6cfe8-->
[Résultats du balayage de rappel]{.kicker}

<!--en:a2c88975-->
Rappel moyen sur deux entraînements ($2{,}000$ mises à jour AdamW parcourant les charges $n \in \{4, 8, 16, 32, 64\}$ ; hasard $= 0.25$) :

<!--en:6b690235-->
::: {.slide title="1 couche d'attention lève le plafond ; un état 4x le repousse"}

<!--en:c77cc3d1-->
[Interprétation du balayage de rappel]{.kicker}

<!--en:82085b9d-->
- **État quadruplé (`GG` contre `GG, 4x state`) :** quadrupler les éléments par couche de $128$ à $512$ flottants porte le rappel à 64 paires de **$\approx 0.5$ à une valeur entre $0.8$ et $1.0$** à nombre égal de paramètres.

<!--en:402264f7-->
- **Rôle crucial de la convolution courte :** des jetons adjacents $(k_i, v_i)$ exigent une convolution causale de largeur 4 pour que le produit dyadique $\mathbf{v}_t \mathbf{k}_t^\top$ au pas $t$ relie les deux jetons.

<!--en:7a04e18f-->
::: {.slide title="Pourquoi la convolution causale de largeur 4 est indispensable"}

<!--en:6a14c4c2-->
[Ablation de la liaison locale de jetons]{.kicker}

<!--en:72ec7701-->
Que se passe-t-il lorsqu'on retire la convolution causale séparable par canal de largeur $4$ placée devant `GatedDeltaNet` en fixant `conv_width=1` ?

<!--en:f7fcc268-->
- **Pourquoi `conv_width=1` échoue même à $4$ paires :** dans ce format de séquence, le jeton clé $k_i$ arrive au pas $t - 1$ et son jeton valeur $v_i$ au pas $t$. Sans mélange local du champ récepteur (`conv_width=1`), les projections linéaires $(\mathbf{k}_t, \mathbf{v}_t)$ au pas $t$ ne voient que le jeton valeur $v_i$ et ne peuvent pas l'associer au jeton clé précédent $k_i$ au sein d'une seule couche.

<!--en:fd076d67-->
- **La convolution causale de largeur 4 relie les jetons adjacents :** mélanger $4$ pas consécutifs dans $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ permet au pas $t$ d'extraire $\mathbf{k}_t$ de la position $t-1$ et $\mathbf{v}_t$ de la position $t$ lors d'une seule écriture par produit dyadique.

<!--en:cf8d94f5-->
::: {.slide title="Octets WikiText-103 : GGGG, hybride GGGA et attention"}

<!--en:a94e4287-->
[Banc d'essai de modélisation du langage]{.kicker}

<!--en:29631af3-->
Comparaison en 4 blocs de largeur 256 entre `Gated DeltaNet` (`GGGG`), un `hybrid` 3 pour 1 (`GGGA`, attention au bloc 4), la variante `attention` causale pure (`AAAA`) et l'attention précédée de la même convolution causale de largeur 4 (`CCCC`) sur des fenêtres WikiText-103 de 128 octets, entraînés pendant $8{,}000$ pas :

<!--en:9802655d-->
::: {.slide title="Perte selon la position sur des fenêtres de 1024 octets"}

<!--en:57295c4b-->
[Un contexte long départage les mémoires]{.kicker}

<!--en:d236f68a-->
- **Protocole :** lots de $8 \times 1{,}024$ octets pendant $8{,}000$ pas (même volume d'octets par pas), perte moyennée sur deux exécutions par tranche de positions $[a, 2a)$.

<!--en:5929cb61-->
- **Plafonnement des états fixes :** le `GRU` mène jusqu'à l'octet $127$, mais tant le `GRU` que `GGGG` ne gagnent qu'environ $\approx 0.03$ au-delà de l'octet $128$.

<!--en:c923c49f-->
- **L'hybride poursuit sa baisse :** égale `GGGG` au début, puis le devance de $\approx 0.05$ et le `GRU` de $\approx 0.02$ sur les octets $512$–$1{,}023$.

<!--en:ad38d092-->
- **Attention :** atteint $1.03$–$1.04$ dans la dernière tranche dès qu'une tête d'induction se forme (environ 1 exécution sur 5 stagne près de $1.10$, ce qui relève la moyenne).

<!--en:f1f12e79-->
::: {.slide title="Piège méthodologique : une fenêtre courte masque les déficits de récupération"}

<!--en:18254037-->
[Enseignement du banc d'essai]{.kicker}

<!--en:7f1ade24-->
- **Perte sur fenêtre courte (`T = 128`, $8{,}000$ pas) :** `GGGG` ($\approx 1.16$ nat/octet), `GGGA` et l'attention avec convolution (tous deux à $\approx 1.15$) terminent ensemble ; `AAAA` sans convolution reste à $1.18$ uniquement par manque de mélange local. La perte évolue à peine après l'octet 16 et ne dit rien du rappel.

<!--en:f8393b56-->
- **Rappel à longue portée (`m = 64` paires, 2 blocs) :** `GG` ($d_k = 4$) sature à $\approx 50\%$, tandis que l'hybride `GA` atteint **$100\%$ de rappel**. Sur des fenêtres de $1{,}024$ octets, le modèle 3:1 `GGGA` (**$1.07$–$1.08$ nat/octet**) devance `GGGG` ($1.11$–$1.12$) avec seulement $25\%$ du cache KV.

<!--en:0b21d20b-->
::: {.slide title="Passage à l'échelle mémoire en inférence : cache GQA contre état fixe"}

<!--en:b3ae404e-->
[Empreinte en service et génération]{.kicker}

<!--en:a571b209-->
Lors du décodage autorégressif à grande échelle (`float16` / `bfloat16` sur $16$ bits), la mémoire par séquence détermine la taille du lot maximale ainsi que la latence liée à la bande passante mémoire :

<!--en:7970f877-->
| Type de couche (largeur $d = 4{,}096$, flottants $16$ bits) | Formule mémoire par couche | À $T = 512$ | À $T = 128\text{K}$ | À $T = 256\text{K}$ |

<!--en:325f8875-->
| **Attention à requêtes groupées ($8$ têtes KV $\times 128$)** | $2 \times 8 \times 128 \times 2\text{ B} \times T = 4\text{ KB} \times T$ | $2\text{ MB}$ | **$512\text{ MB}$** | **$1{,}024\text{ MB}$** |

<!--en:8a85ab9d-->
| **Mamba-2 / Gated DeltaNet (état $8{,}192 \times 128$)** | $8{,}192 \times 128 \times 2\text{ B} = \mathbf{2\text{ MB}}$ | $2\text{ MB}$ | **$2\text{ MB}$** | **$2\text{ MB}$** |

<!--en:3011f202-->
- **Croisement à 512 jetons :** à $T = 128\text{K}$ jetons, le cache KV d'une seule couche GQA est **$256\times$ plus volumineux** qu'un état matriciel récurrent ($512\text{ MB}$ contre $2\text{ MB}$).

<!--en:78405c97-->
::: {.slide title="Économies de cache KV dans les architectures hybrides de pointe"}

<!--en:63291912-->
[Passage à l'échelle sur 32 couches]{.kicker}

<!--en:98786d71-->
- **Transformeur à 32 couches pour $256\text{K}$ jetons :** $32 \times 1\text{ GB} = \mathbf{32\text{ GB}}$ de cache KV *par séquence*.

<!--en:ef94f472-->
- **Hybride 1 sur 8 (Jamba, $4$ couches d'attention + $28$ couches Mamba) :** $4 \times 1\text{ GB} + 28 \times 2\text{ MB} \approx \mathbf{4.06\text{ GB}}$ (**réduction d'un facteur $8\times$**).

<!--en:66a9717b-->
- **Hybride 1 sur 4 (Qwen3-Next et Kimi Linear, 3:1 Gated DeltaNet + attention) :** divise le cache KV par **$4\times$** tout en préservant une récupération exacte en contexte.

<!--en:2f3fd5d4-->
::: {.slide title="Comparaison générale des mélangeurs de séquences du chapitre §{num:chap_modern_rnn} (1/2)"}

<!--en:9f67ec88-->
[Synthèse architecturale]{.kicker}

<!--en:3a4b938d-->
| Mélangeur de séquences | État en génération / couche | Entraînement parallèle | Résultat synthétique clé | WikiText-103 ($d=256$) |

<!--en:9e15ea00-->
| **LSTM / GRU (§{sec_lstm})** | $2d$ / $d$ | Séquentiel ($T$ pas) | $1.00$ à $T=200$ avec biais de maintien $+5$ | **$1.29$–$1.30$** ($4.3\text{M}$ / $3.8\text{M}$) |

<!--en:234f6699-->
| **minGRU (§{sec_linear-recurrence})** | $d$ | Balayage associatif | $1.00$ à $T=1000$ avec échelles temporelles S4D | $1.34$–$1.35$ ($2.8\text{M}$) |

<!--en:8d6f322e-->
| **S4D (§{sec_ssm})** | $dN$ | Conv. FFT ou balayage | $1.00$ à délai fixe $T=1000$ ; $\le 0.20$ en copie sélective | – |

<!--en:b8959ea8-->
| **Mamba (§{sec_mamba})** | $HN$ ($H=2d$) | Balayage + balayage adjoint | **$0.98+$** en copie sélective à $1{,}024$ pas | **$1.30$** ($4.0\text{M}$) |

<!--en:7b2a412f-->
::: {.slide title="Comparaison générale des mélangeurs de séquences du chapitre §{num:chap_modern_rnn} (2/2)"}

<!--en:9f67ec88-2-->
[Synthèse architecturale]{.kicker}

<!--en:3a4b938d-2-->
| Mélangeur de séquences | État en génération / couche | Entraînement parallèle | Résultat synthétique clé | WikiText-103 ($d=256$) |

<!--en:70bdef49-->
| **Gated Linear Attn (§{sec_matrix-state})** | $d^2 / h$ | GEMM par blocs + balayage | Rappel $\propto d^2/h$ ; superpose les clés réassociées | – |

<!--en:c68b89c5-->
| **Gated DeltaNet (§{sec_deltanet})** | $d^2 / h$ | Résolution par blocs + balayage | **$0.96+$** sur clés réassociées proches ; sature pour $n \gg d_k$ | $1.16$ à $8{,}000$ pas ($3.6\text{M}$) |

<!--en:b23b6c83-->
| **Attention causale** | $2dT$ | GEMM fusionnés / Flash | **$1.00$** à toute charge ; calcul $O(T^2)$ et cache $O(T)$ | $1.38$–$1.39$ ; à $8{,}000$ pas $1.18$, $1.15$ avec conv. ($3.3\text{M}$) |

<!--en:bb3f09ac-->
| **Hybride (`GA` / `GGGA`, §{sec_hybrids})** | États fixes + $2dT$ clairsemé | Par blocs + attention | **$1.00$** à toute charge avec cache $4\times$ à $8\times$ réduit | $1.15$ à $8{,}000$ pas ($3.5\text{M}$) |

<!--en:3d44b09b-->
::: {.slide title="Quand choisir quelle architecture séquentielle"}

<!--en:da2e254b-->
[Repères de conception]{.kicker}

<!--en:91c3daab-->
- **Flux continus sans borne et systèmes embarqués (`Mamba` / `S4D` / `GRU`) :** idéaux pour l'audio, la robotique et les flux de capteurs exigeant une mémoire et une latence par pas strictement constantes en $O(1)$.

<!--en:827315dd-->
- **Modèles de fondation à long contexte (hybride 3:1 ou 7:1) :** entrelacer `GatedDeltaNet` / `Mamba-2` par blocs avec quelques couches GQA offre un préremplissage rapide, un cache KV réduit de $4\times$ à $8\times$ et une récupération exacte à $100\%$.

<!--en:448e0ba9-->
::: {.slide title="Vérification des acquis : borne de Welch et mémoire hybride"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:8bf0cb0e-->
Effectuer ces trois calculs récapitulatifs :

<!--en:57e6de21-->
1. D'après la borne de Welch, quelle est la plus petite moyenne possible des carrés des produits scalaires parmi $m = 33$ clés unitaires dans une tête de dimension $d_k = 8$, par rapport à des clés unitaires aléatoires ?

<!--en:b94f69bc-->
2. Un GPU de $80\text{ GB}$ héberge $16\text{ GB}$ de poids du modèle, laissant $64\text{ GB}$ pour les caches d'inférence. À $T = 128\text{K}$ jetons ($512\text{ MB}$ par couche GQA, $2\text{ MB}$ par couche récurrente), combien de séquences simultanées de $128\text{K}$ jetons un transformeur à 32 couches peut-il servir, par rapport à un hybride à 32 couches comportant $4$ couches d'attention ?

<!--en:001c263c-->
3. Pourquoi une mémoire matricielle à 1 couche avec `conv_width=1` échoue-t-elle lorsque les clés et les valeurs arrivent sur des jetons consécutifs $(t-1, t)$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:02cabb8f-->
1. Plancher de Welch : $\frac{33 - 8}{8 \times (33 - 1)} = \frac{25}{256} \approx \mathbf{0.0977}$ (contre $1/8 = \mathbf{0.1250}$ pour des clés unitaires aléatoires).

<!--en:28816659-->
2. **Transformeur à 32 couches :** $32 \times 0.5\text{ GB} = 16\text{ GB/seq} \implies 64 / 16 = \mathbf{4\text{ sequences}}$. **Hybride à 32 couches ($4$ attention + $28$ récurrentes) :** $4 \times 512\text{ MB} + 28 \times 2\text{ MB} \approx 2.10\text{ GB/seq} \implies \lfloor 64 / 2.10 \rfloor = \mathbf{30\text{ sequences}}$ ($7.5\times$ plus de concurrence en service).

<!--en:519d77a9-->
3. Avec `conv_width=1`, $\mathbf{k}_t$ et $\mathbf{v}_t$ au pas $t$ ne dépendent que de $x_t$ (le jeton de valeur), de sorte que $\mathbf{v}_t \mathbf{k}_t^\top$ ne voit jamais le jeton de clé $x_{t-1}$ ; une convolution causale de largeur 4 mélange $(x_{t-1}, x_t)$ au sein du même pas.

<!--en:dee6e157-->
::: {.slide title="Résumé : architectures hybrides et limites des états fixes"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:4b65ddb8-->
| Principe / composant | Résultat mathématique ou architectural | Conséquence pratique |

<!--en:dd6ef74c-->
| **Borne de comptage de bits** | $M b \ge k \log_2 V \implies k_{\max} = O(M)$ | La capacité de rappel d'un état fixe ne dépend pas de la longueur $T$ |

<!--en:02bb44ae-->
| **Borne de recouvrement de Welch** | $\operatorname{mean}_{i \neq j}(\mathbf{k}_i^\top \mathbf{k}_j)^2 \ge \frac{m - d_k}{d_k(m - 1)}$ pour $m > d_k$ | La lecture matricielle linéaire se dégrade dès que le nombre de clés dépasse $d_k$ |

<!--en:dbca6bfa-->
| **Échelle de largeur d'état** | $h$ têtes de $d_h \times d_h$ stockent $d \cdot d_h$ éléments | Quadrupler la dimension de tête $d_h$ à largeur $d$ fixe quadruple la capacité en paires |

<!--en:1f9b5645-->
| **Convolution causale courte** | `Conv1d` causale par canal de largeur 4 avant QKV | Indispensable pour lier des jetons clé et valeur adjacents en une seule écriture dans la matrice |

<!--en:ec37e5bd-->
| **Hybride récurrence–attention** | 3:1 ou 7:1 `GatedDeltaNet` / `Mamba-2` + GQA | Rétablit $100\%$ de rappel associatif tout en réduisant le cache KV à $128\text{K}$–$256\text{K}$ de $4\times$ à $8\times$ |
