<!--en:075ae896-->
# Récurrences linéaires et balayages parallèles

<!--en:4ac014eb-->
Les réseaux à portes de la :numref:`sec_lstm` peuvent retenir de l'information sur des centaines de pas, mais ils n'en traitent pas moins une séquence un jeton après l'autre, car les portes et le candidat de chaque pas dépendent de l'état précédent $\mathbf{h}_{t-1}$. Sur une séquence de $4{,}096$ jetons, un GRU exécute $4{,}096$ mises à jour séquentielles, laissant l'essentiel d'un GPU inactif pendant l'entraînement, alors qu'un transformeur traite toutes les positions en parallèle au moyen de grands produits matriciels. Un réseau récurrent peut-il conserver une génération autorégressive à état en $O(1)$ tout en s'entraînant en parallèle sur l'ensemble des positions ?

<!--en:67051a91-->
Oui, dès lors que les portes et le candidat ne dépendent que de l'entrée courante $\mathbf{x}_t$, ce qui rend la récurrence *linéaire* (ou plus exactement *affine*) en $\mathbf{h}_{t-1}$. Les mises à jour affines se composent de manière associative tout comme les sommes préfixes :cite:`Hillis.Steele.1986`, ce qui permet d'évaluer l'ensemble des $T$ états en $\lceil \log_2 T \rceil$ étapes parallèles. Dans ce qui suit, nous passons d'une décroissance scalaire au GRU minimal (`MinGRU`) introduit par :citet:`Feng.Tung.Ahmed.ea.2024`, implémentons le balayage associatif parallèle, évaluons `MinGRU` sur WikiText-103 au niveau des octets et mesurons le passage à l'échelle en temps réel par rapport aux GRU séquentiels et à l'attention causale jusqu'à $16{,}384$ jetons.

<!--en:553186e2-->
## Récurrences linéaires

<!--en:2cb474b8-->
### Un unique scalaire décroissant

<!--en:eb03fda8-->
Partons d'un état scalaire $h_t$ qui conserve une fraction fixe $a \in (0, 1)$ de sa valeur précédente et y ajoute l'entrée $x_t$ :

<!--en:2b4858d8-->
En déroulant l':eqref:`eq_lr-scalar`, nous exprimons $h_t$ directement en fonction des entrées passées :

<!--en:734ee400-->
Chaque $h_t$ est une moyenne mobile exponentiellement pondérée des entrées passées, de demi-vie $\ln 2 / \ln(1/a)$ pas ($\approx 7$ pas pour $a = 0.9$ ; $\approx 693$ pas pour $a = 0.999$), et le gradient $\partial h_t / \partial x_s = a^{t-s}$ décroît exactement au même rythme.

<!--en:c91506e0-->
### Décroissance dépendant de l'entrée

<!--en:3f17df55-->
La généralisation à un état vectoriel $\mathbf{h}_t \in \mathbb{R}^d$, muni d'une décroissance terme à terme $\mathbf{a}_t \in (0, 1)^d$ dépendant de l'entrée et d'un vecteur d'*écriture* $\mathbf{b}_t \in \mathbb{R}^d$, conduit à la récurrence affine :

<!--en:46afd3b3-->
En déroulant l':eqref:`eq_affine_recurrence`, la puissance $a^{t-s}$ est remplacée par le produit cumulé des décroissances intermédiaires :

<!--en:87427059-->
Comme $\mathbf{a}_t$ et $\mathbf{b}_t$ ne dépendent que de $\mathbf{x}_t$, l'ensemble des $T$ vecteurs de décroissance et d'écriture peut être calculé en parallèle sur toute la séquence avant d'exécuter la récurrence. De plus, comme chaque $\mathbf{a}_r \in (0, 1)^d$, les écritures passées peuvent être sélectivement préservées ($\mathbf{a}_r \approx \mathbf{1}$) ou effacées ($\mathbf{a}_r \approx \mathbf{0}$) sans jamais diverger.

<!--en:f9fd904b-->
### Le GRU minimal

<!--en:e67efe9d-->
Examinons les trois endroits où l'état précédent $\mathbf{h}_{t-1}$ intervient dans le GRU standard de la :numref:`sec_gru` :

<!--en:4f6d73de-->
suivis de $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$. Supprimer les trois dépendances récurrentes signalées (ce qui élimine complètement la porte de réinitialisation $\mathbf{r}_t$) donne le *GRU minimal* (minGRU) introduit par :citet:`Feng.Tung.Ahmed.ea.2024` :

<!--en:cd1cdd19-->
Il s'agit d'une récurrence affine régie par l':eqref:`eq_affine_recurrence` avec une décroissance $\mathbf{a}_t = \mathbf{z}_t$ et une écriture $\mathbf{b}_t = (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$, ce qui ramène le nombre de paramètres de la couche de $6d^2$ à $2d^2$. Bien qu'une unique couche minGRU ne puisse pas conditionner sa porte sur le contenu déjà présent dans $\mathbf{h}_{t-1}$, empiler plusieurs blocs minGRU dotés de MLP par position restaure une partie de cette capacité sans sacrifier l'évaluation parallèle dans le temps : les portes de chaque couche observent les états de la couche inférieure. Cela procure un tour de contrôle par portes dépendant de l'état par couche, là où un GRU en effectue un à chaque pas. La :numref:`subsec_dn-state-tracking` mesure ce qu'un nombre fixe de tours ne permet pas d'accomplir.

<!--en:ab53b684-->
## Balayages parallèles

<!--en:faccc20b-->
### Composition de pas affines

<!--en:527f381a-->
Évaluer naïvement la somme déroulée de l':eqref:`eq_lr-unrolled-gated` pour tous les indices $t = 1, \ldots, T$ exigerait $O(T^2)$ opérations. Nous exploitons plutôt l'associativité de la composition des fonctions. Représentons l'application affine $\mathbf{h} \mapsto \mathbf{a}_t \odot \mathbf{h} + \mathbf{b}_t$ du pas $t$ par le couple $(\mathbf{a}_t, \mathbf{b}_t)$. Appliquer le pas 1 suivi du pas 2 donne $\mathbf{a}_2 \odot (\mathbf{a}_1 \odot \mathbf{h} + \mathbf{b}_1) + \mathbf{b}_2$, qui est une nouvelle application affine de coefficients :

<!--en:9b2f721a-->
Puisque la composition des fonctions est associative et que la composée de n'importe quel bloc de pas demeure un unique couple $(\mathbf{a}, \mathbf{b})$ de même dimension, calculer $\mathbf{h}_1, \ldots, \mathbf{h}_T$ à partir de $\mathbf{h}_0 = \mathbf{0}$ se ramène à un *balayage* préfixe associatif pour l'opérateur $\bullet$ (où $\mathbf{h}_t$ se lit dans la seconde composante du $t$-ième préfixe).

<!--en:048b650e-->
### L'ordonnancement par doublement

<!--en:9edab3e0-->
La :numref:`fig_scan_tree` illustre l'ordonnancement parallèle par doublement proposé par :citet:`Hillis.Steele.1986` sur $T = 8$ pas. À l'étape $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$, chaque position se combine avec la position située à un décalage de $2^r$ derrière elle. Après $\lceil \log_2 T \rceil$ étapes, chaque position contient son préfixe complet.

<!--en:ea68843a-->
![Un balayage parallèle sur huit pas. Chaque case indique quels pas sa valeur combine, $(1{:}4)$ désignant les pas 1 à 4. À chaque étape, chaque position se combine avec la position située à un décalage fixe en arrière (flèches bleues), et ce décalage double d'une étape à la suivante ; les flèches pointillées recopient une valeur à l'identique. Les cases bleu-vert contiennent des préfixes complets. Après $\log_2 8 = 3$ étapes, c'est le cas de toutes les positions.](../img/mdl-modernrnn-scan-tree.svg)

<!--en:c677c2e4-->
L'ordonnancement par doublement de Hillis–Steele effectue $O(T \log_2 T)$ combinaisons en $\lceil \log_2 T \rceil$ étapes parallèles, tandis que l'ordonnancement arborescent *efficace en travail* par montée et descente proposé par :citet:`Blelloch.1990` effectue $\sim 2T$ combinaisons en $2\lceil \log_2 T \rceil$ étapes de taille décroissante.

<!--en:507bf689-->
Nous écrivons ce concis ordonnancement par doublement sous la forme de la fonction `associative_scan`.

<!--en:e4af7dfc-->
Nous appelons la primitive intégrée et efficace en travail `jax.lax.associative_scan` du compilateur XLA.

<!--en:869d223f-->
### Implémentation

<!--en:f2035749-->
La fonction `linear_scan` calcule tous les états $\mathbf{h}_1, \ldots, \mathbf{h}_T$ de l':eqref:`eq_affine_recurrence` le long de l'axe temporel (axe 1), en intégrant un éventuel état initial $\mathbf{h}_0$ dans la première écriture selon $\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$.

<!--en:5701493e-->
Vérifions `linear_scan` par rapport à une boucle séquentielle pas à pas sur une longueur $T = 100$ (qui n'est pas une puissance de deux).

<!--en:1ecba678-->
Le balayage parallèle et la boucle séquentielle concordent à la tolérance d'arrondi float32 près ($< 10^{-6}$).

<!--en:f8151318-->
## Un modèle de langage récurrent linéaire

<!--en:ac4e0e12-->
### Le minGRU sur du texte

<!--en:f66dc32e-->
Envelopper `linear_scan` autour de deux projections linéaires ($\mathbf{W}_\textrm{z}$ et $\mathbf{W}_\textrm{h}$) permet d'implémenter `MinGRU` selon l':eqref:`eq_mingru` comme un mélangeur de séquences directement interchangeable pour `d2l.SeqLM`.

<!--en:c39b4c56-->
Quel est le coût en qualité de modélisation de la suppression de $\mathbf{h}_{t-1}$ dans les portes sur WikiText-103 au niveau des octets ? En reprenant exactement le protocole de la :numref:`subsec_deep-rnn` (4 blocs de `d2l.SeqLM`, fenêtres de 128 octets, 1000 pas), nous définissons d'abord `text_model` et les trois variantes comparées dans `arms` : `GRU` ($d = 256$, $3.81\textrm{M}$ de paramètres), `minGRU` à largeur égale ($d = 256$, $2.76\textrm{M}$ de paramètres) et `minGRU` élargi à nombre égal de paramètres (`minGRU, d=302`, $3.81\textrm{M}$ de paramètres) :

<!--en:516497af-->
Nous chargeons le jeu de données `WikiText103` en fenêtres de 128 octets, exécutons `d2l.text_table` sur les trois variantes et conservons le premier modèle `minGRU` entraîné pour l'inspecter :

<!--en:78a5f29d-->
À largeur égale ($d = 256$), `minGRU` termine à $\sim 0.05$ nat/octet derrière `GRU` ($1.35$ contre $1.30$), et à nombre égal de paramètres (`minGRU, d=302`) il comble environ deux cinquièmes de cet écart ($\sim 1.33$), se plaçant juste au niveau du RNN $\tanh$ ordinaire de la :numref:`subsec_deep-rnn` tout en battant la référence d'attention ($1.38$) et en s'entraînant par balayage parallèle plutôt que par boucle séquentielle.

<!--en:6f13ac1c-->
### À l'intérieur du modèle entraîné

<!--en:cd6d0c1b-->
Pour vérifier à quel point `minGRU` s'appuie sur son état récurrent, nous évaluons le modèle entraîné de largeur $d = 256$ en remettant son état à zéro avant chaque pas (`StateReset`, de sorte que $\mathbf{h}_t = \mathbf{b}_t$ ne dépend plus que de l'octet courant).

<!--en:83eff573-->
Remettre l'état à zéro fait monter la perte de validation de $1.35$ à $2.48$ nats/octet (essentiellement la référence empirique du bigramme d'octets à $2.45$ nats/octet de la :numref:`sec_gpt`), ce qui confirme que plus de $1.1$ nat/octet provient du contexte transporté dans l'état.

<!--en:5bfe6149-->
Nous pouvons également inspecter la distribution des facteurs de décroissance de la porte de mise à jour $\mathbf{z}_t$ dans le premier bloc avant et après l'entraînement. Ajouter `first_mixer_input` à `d2l.SeqLM` nous permet d'extraire les *plongements* (embedding) de jetons normalisés fournis au premier mélangeur.

<!--en:4eaa1a18-->
Faire passer un mini-lot de validation dans `first_gates` à la fois sur un `minGRU` non entraîné et sur notre `model` entraîné permet de tabuler la fraction des portes de mise à jour dépassant $0.5$, $0.9$ et $0.99$ :

<!--en:09683d25-->
L'entraînement multiplie par plus de dix la part des portes ayant une demi-vie $\ge 7$ octets ($g > 0.9$), qui passe de $\sim 1\%$ à environ $18\%$, ce qui correspond aux échelles de temps lexicales nécessaires sur des fenêtres de 128 octets, tandis que presque aucune porte n'atteint $g > 0.99$ (demi-vie de 69 octets) à partir d'une initialisation à biais nul.

<!--en:bb396fe5-->
## Coût face à l'attention

<!--en:3ea1e294-->
### Travail, profondeur et mémoire

<!--en:7a20e199-->
Le :numref:`tab_linear-recurrence-cost` compare le travail asymptotique à l'entraînement, la profondeur séquentielle et l'état de génération autorégressive d'une couche de largeur $d$ sur $T$ jetons.

<!--en:c098b47f-->
:Coût d'une couche de largeur $d$ sur $T$ jetons, à des facteurs constants près.

<!--en:ab2e7ff7-->
| Couche | Travail à l'entraînement | Étapes en série | Mémoire à la génération |

<!--en:6c6b5287-->
| GRU, un pas à la fois | $T d^2$ | $T$ | $d$ |

<!--en:bdf03237-->
| minGRU, balayage par doublement | $T d^2 + T d \log_2 T$ | $\log_2 T$ | $d$ |

<!--en:9229226f-->
| minGRU, balayage efficace en travail | $T d^2 + T d$ | $2 \log_2 T$ | $d$ |

<!--en:884ea703-->
| Attention causale | $T d^2 + T^2 d$ | quelques produits matriciels | $2 T d$ |

<!--en:65d996a9-->
Tant `GRU` que `minGRU` effectuent un travail de projection en $O(Td^2)$ et maintiennent un vecteur d'état en $O(d)$ lors du décodage, mais `minGRU` réduit la profondeur séquentielle d'entraînement de $T$ pas matrice-vecteur à $O(\log_2 T)$ étapes de balayage terme à terme. L'attention causale présente une profondeur séquentielle en $O(1)$ à l'entraînement, mais le calcul de ses scores et de son mélange croît quadratiquement en $O(T^2 d)$ (dépassant les $8Td^2$ FLOP de projection autour de $T \approx 4d$), et son cache KV d'inférence croît linéairement en $2Td$.

<!--en:709e074b-->
### Coût mesuré

<!--en:388695b3-->
Pour observer où ces lois d'échelle se croisent sur du matériel réel, nous chronométrons une passe avant-arrière en float16 à la largeur $d = 256$, en maintenant constant le nombre total de jetons par lot à $B \times T = 65{,}536$ tandis que la longueur de séquence $T$ varie de $512$ à $16{,}384$. À nombre total de jetons fixe, toute couche dont le coût est strictement linéaire en $T$ présente une courbe plate, alors qu'une couche dominée par $O(T)$ pas séquentiels ou par un travail quadratique en $O(T^2)$ voit son temps d'exécution doubler chaque fois que $T$ double.

<!--en:83efca2c-->
Balayer `time_call` sur les longueurs de séquence $T \in \{512, 1024, 2048, 4096, 8192, 16384\}$ permet de comparer en échelle log–log le temps d'exécution réel des variantes `GRU`, `minGRU` et `attention` :

<!--en:3024f70d-->
Les courbes empiriques de passage à l'échelle correspondent au :numref:`tab_linear-recurrence-cost` :

<!--en:d00847cc-->
- **`GRU` :** le plus lent à chaque longueur, augmentant de plus de $15\times$ entre $T = 512$ et $16{,}384$ parce que ses $T$ pas séquentiels ne peuvent pas être parallélisés dans le temps.

<!--en:a2601424-->
- **`minGRU` :** presque plat sur toute cette multiplication par 32 de la longueur de séquence.

<!--en:9779167c-->
- **`attention` :** presque plate jusqu'à $T \approx 2{,}048$, tant que les projections en $O(Td^2)$ et les transferts mémoire dominent, avant de s'incurver à la hausse vers un facteur $2\times$ par doublement dès que le terme d'attention en $O(T^2 d)$ prend le dessus.

<!--en:76e47856-->
Le balayage par doublement de `minGRU` croît de moins de $50\%$ ; la variante `attention`, plus rapide aux courtes longueurs, le croise vers $T = 4{,}096$ et accuse un retard d'environ $2.5\times$ à $T = 16{,}384$.

<!--en:96784ed1-->
Le balayage efficace en travail de `minGRU` demeure plat et surpasse `attention` à toutes les longueurs, d'un facteur d'environ $14\times$ à $T = 16{,}384$.

<!--en:cff0613c-->
Ce qu'il manque encore à `minGRU`, c'est une manière structurée d'initialiser et de contrôler des mémoires à échelles de temps multiples, question que la :numref:`sec_ssm` aborde à l'aide des modèles à espace d'états en temps continu.

<!--en:30ac03ff-->
## Résumé

<!--en:2cde00c0-->
Retirer l'état précédent $\mathbf{h}_{t-1}$ des portes d'une couche récurrente conduit à une récurrence affine $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ dont les pas se composent de manière associative selon $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$. Un balayage associatif évalue l'ensemble des $T$ états en $O(\log_2 T)$ étapes parallèles à l'entraînement tout en préservant des mises à jour séquentielles à état en $O(1)$ lors du décodage. Appliquée au GRU, cette simplification produit `MinGRU`, qui égale un RNN ordinaire de même nombre de paramètres sur WikiText-103 au niveau des octets (à environ $0.03$ nat/octet derrière un GRU complet) tout en s'entraînant en un temps par jeton quasi constant jusqu'à $16{,}384$ jetons, soit plus d'un ordre de grandeur plus vite qu'un GRU séquentiel et plusieurs fois plus vite que l'attention quadratique sur les longs contextes.

<!--en:2294243a-->
## Exercices

<!--en:c6872e78-->
1. **Stabilité par composition.** Un balayage parallèle exige davantage que l'associativité : la composée de n'importe quelle suite de pas doit pouvoir être décrite par autant de nombres qu'un pas unique, afin que chaque combinaison ait le même coût.
    1. Généralisez l':eqref:`eq_scan_combine` à la récurrence $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$ avec des matrices denses $\mathbf{A}_t \in \mathbb{R}^{d \times d}$, en veillant à respecter l'ordre des facteurs de chaque produit. Comptez les opérations multiplication-addition d'une combinaison et d'un pas séquentiel. Comparez le travail total du balayage par doublement, soit environ $T \log_2 T$ combinaisons, à celui de la boucle séquentielle pour $T = 4096$ et $d = 64$. Que suggère cette comparaison quant aux matrices de transition denses ?
    1. Pour le pas scalaire $h \mapsto \tanh(w_t h + c_t)$, montrez que la composée de deux pas tels que $w_1, w_2 \neq 0$ n'est de la forme $h \mapsto \tanh(w h + c)$ pour aucuns $w$ et $c$. Que devrait mémoriser un balayage pour représenter la composée de $k$ pas ?

<!--en:2ffdb390-->
1. [code] **La voie directe.** Pour des décroissances scalaires, la somme déroulée de l':eqref:`eq_lr-unrolled-gated` peut être évaluée sans balayage, à partir des produits cumulés $P_t = a_1 a_2 \cdots a_t$ et d'une unique somme cumulée.
    1. Montrez que $h_t = P_t \sum_{s=1}^{t} b_s / P_s$. Implémentez cette formule à l'aide des primitives `cumprod` et `cumsum` d'une bibliothèque, puis comparez-la à `linear_scan` en flottants sur 32 bits pour des décroissances tirées au voisinage de 0,9. À partir de quelle longueur échoue-t-elle, et pourquoi le balayage n'échoue-t-il pas à cette longueur ?
    1. :citet:`Feng.Tung.Ahmed.ea.2024` corrigent la formule en travaillant sur les logarithmes des décroissances et des écritures, et en remplaçant la somme par une opération log-somme-exp cumulée. Implémentez cette correction. Qu'exige-t-elle quant aux signes des écritures, et comment les auteurs s'y prennent-ils ?

<!--en:98fa5295-->
1. [code] **Non-linéarité du candidat.** `MinGRU` conserve une fonction $\tanh$ sur le candidat $\tilde{\mathbf{h}}_t$, alors qu'à l'inverse :citet:`Feng.Tung.Ahmed.ea.2024` utilisent un candidat linéaire.
    1. En partant de $\mathbf{h}_0 = \mathbf{0}$, écrivez chaque coordonnée de $\mathbf{h}_t$ comme une somme pondérée des candidats $\tilde{\mathbf{h}}_1, \ldots, \tilde{\mathbf{h}}_t$. Montrez que les poids sont positifs et de somme au plus égale à un, puis établissez une borne sur $|\mathbf{h}_t|$ valable à toute longueur, avec et sans la fonction $\tanh$.
    1. Supprimez la fonction $\tanh$, entraînez deux fois le modèle de langage de cette section avec `d2l.train_text` et comparez sa perte de validation aux deux exécutions de `MinGRU`. L'écart dépasse-t-il la dispersion entre exécutions ? Reliez vos observations à la borne établie.

<!--en:8351519d-->
1. [code] **Transmission d'état.** La fonction `linear_scan` accepte un état initial, ce qui permet de traiter une longue séquence par blocs.
    1. Découpez une séquence de longueur $T$ en blocs de longueur $\tau$, exécutez le balayage sur chaque bloc en partant de l'état final du bloc précédent et vérifiez que la concaténation des états coïncide avec un unique appel sur la séquence entière.
    1. Bloquez maintenant la propagation des gradients à travers l'état transmis à chaque frontière de bloc. Les états eux-mêmes ne changent pas. Quelles contributions au gradient de la perte au pas $t$ disparaissent, et quelles dépendances le modèle entraîné peut-il encore exploiter lorsqu'il génère du texte ? Comparez ce comportement à la rétropropagation à travers le temps tronquée (:numref:`sec_bptt`).

<!--en:23b396e6-->
1. [code] **Balayages efficaces en travail.** ● Un ordonnancement récursif effectue moins d'opérations que l'ordonnancement par doublement : combinez les paires adjacentes, ce qui divise par deux la longueur de la séquence ; balayez récursivement cette demi-séquence, ce qui fournit un préfixe sur deux ; puis déduisez chaque préfixe restant à l'aide d'une combinaison supplémentaire.
    1. Pour $T = 2^k$, comptez le nombre de combinaisons et le nombre d'étapes parallèles de combinaisons de chaque ordonnancement, et comparez-les aux $T - 1$ pas de la boucle séquentielle pour $T = 16384$.
    1. Implémentez les deux ordonnancements par découpage indiciel, vérifiez-les par rapport à `sequential_scan` et chronométrez-les aux longueurs mesurées dans la :numref:`subsec_linear-recurrence-cost`. Le rapport des temps d'exécution suit-il le rapport du nombre de combinaisons ? Expliquez pourquoi cela peut ne pas être le cas aux courtes longueurs.

<!--en:7b3a7b51-->
[Discussions](https://d2l.discourse.group/t/36885)

<!--en:7ec304cd-->
Récurrences linéaires et balayages associatifs parallèles<br>**transitions d'état affines · GRU minimal (minGRU) · balayages préfixes associatifs · complexité face à l'attention**

<!--en:1a0384ee-->
::: {.slide title="Le goulot d'étranglement du parallélisme GPU pour une récurrence non linéaire"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:b0232b52-->
- **Goulot d'étranglement séquentiel :** sur $T = 4{,}096$ jetons, un GRU non linéaire lance $4{,}096$ pas en série car le pas $t$ attend $\mathbf{h}_{t-1}$ à l'intérieur de $\tanh(\cdot)$.

<!--en:807e44a0-->
- **L'avancée de la linéarisation :** retirer $\mathbf{h}_{t-1}$ des portes rend la transition affine ($\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$).

<!--en:9055e57b-->
- **Profondeur logarithmique :** les transitions affines se composent de façon associative en $\log_2 4{,}096 = 12$ étapes parallèles.

<!--en:81c26246-->
::: {.slide title="Récurrence linéaire scalaire vue comme somme mobile exponentielle"}

<!--en:1fc1aaf9-->
[Bases des récurrences linéaires]{.kicker}

<!--en:c805daee-->
- **Réponse impulsionnelle :** une impulsion unité en $s=1$ décroît géométriquement en $a^{t-1}$ avec une demi-vie $\tau_{1/2} = \ln 2 / \ln(1/a)$.

<!--en:37c7dca9-->
- **Symétrie avant-arrière :** la sensibilité rétropropagée $\partial h_t / \partial x_s = a^{t-s}$ coïncide exactement avec le poids de rétention directe.

<!--en:da9ffc0e-->
::: {.slide title="Récurrences vectorielles affines dépendant de l'entrée"}

<!--en:ea2761b6-->
[Décroissances variables dans le temps]{.kicker}

<!--en:1c2fa51f-->
- **Précalcul parallèle :** comme $\mathbf{a}_t, \mathbf{b}_t$ ne dépendent que de $\mathbf{x}_t$, l'ensemble des $T$ portes et écritures se calcule en une seule multiplication matricielle par lots (GEMM).

<!--en:0ad40049-->
- **Horloge sélective par portes :** les jetons saillants fixent $a_{t,i} \approx 0$ pour inscrire de nouveaux faits ; les jetons de bourrage fixent $a_{t,i} \approx 1$ pour figer la mémoire sans décroissance.

<!--en:c6648962-->
::: {.slide title="Établissement du GRU minimal (minGRU) à partir du GRU standard"}

<!--en:aa03a86b-->
[Architecture minGRU]{.kicker}

<!--en:3e07d0a3-->
- **Suppression des entrées récurrentes des portes :** retire $\mathbf{W}_{\textrm{hz}}\mathbf{h}_{t-1}$, $\mathbf{W}_{\textrm{hr}}\mathbf{h}_{t-1}$ et $\mathbf{W}_{\textrm{hh}}(\mathbf{r}_t \odot \mathbf{h}_{t-1})$ du GRU standard (Feng et al., 2024).

<!--en:6d936477-->
- **Compact et prêt pour le balayage :** divise les paramètres par $3\times$ ($6d^2 \to 2d^2$) et épouse directement la forme $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$.

<!--en:e46e2bbc-->
::: {.slide title="Ce que perd une couche linéaire isolée, et ce que la profondeur récupère"}

<!--en:141be7ae-->
[Compromis d'expressivité]{.kicker}

<!--en:049372e0-->
- **Cécité d'une couche unique :** comme $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$ ne peut pas inspecter $\mathbf{h}_{t-1}$, un `minGRU` à 1 couche ignore si un emplacement mémoire est déjà occupé et l'écrase lors des chiffres suivants.

<!--en:db3a8eda-->
- **La profondeur ajoute un tour de conditionnement sur l'état par couche :** dans un empilement à 2 blocs, l'état $\mathbf{h}_t^{(1)}$ de la couche 1 résume l'historique afin que la porte $\mathbf{z}_t^{(2)}$ de la couche 2 puisse verrouiller l'emplacement tout en conservant l'entraînement par balayage parallèle.

<!--en:090aa603-->
::: {.slide title="Composition associative des transitions d'état affines"}

<!--en:a33813a5-->
[Algèbre des balayages parallèles]{.kicker}

<!--en:0cdb1536-->
- **Stabilité par composition :** composer deux pas affines $f_2(f_1(\mathbf{h}))$ produit un unique couple affine $(\mathbf{A}, \mathbf{B})$ de largeur $d$ en $O(d)$ opérations terme à terme.

<!--en:802bff53-->
- **Associativité (non commutative) :** l'ordre de parenthésage n'a aucune incidence, ce qui autorise des réductions arborescentes parallèles au fil du temps.

<!--en:62fe75bb-->
::: {.slide title="Ordonnancement de balayage parallèle par doublement de Hillis–Steele"}

<!--en:20cd62bf-->
[Balayage préfixe parallèle]{.kicker}

<!--en:bfe69a5b-->
- **Ordonnancement à pas doublant (Hillis et Steele, 1986) :** à l'étape $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$, chaque position $t > 2^r$ se combine en parallèle avec la position $t - 2^r$ :
  $$\text{stride } s = 1 \to 2 \to 4 \to \cdots \to 2^{\lceil\log_2 T\rceil - 1}$$

<!--en:d4230553-->
- **Arbres par doublement ou efficaces en travail :** Hillis–Steele effectue $O(T \log_2 T)$ combinaisons en $\lceil \log_2 T \rceil$ étapes, tandis que l'arbre montée-descente de Blelloch (Blelloch, 1990) effectue $\sim 2T$ combinaisons en $2\lceil \log_2 T \rceil$ étapes.

<!--en:5f503ad5-->
::: {.slide title="Implémentation de associative_scan et linear_scan" only="pytorch"}

<!--en:48bd9be4-->
[Architecture du code de balayage]{.kicker}

<!--en:6c06d3df-->
La fonction `associative_scan` découpe `earlier = x[:, :-s]` et `later = x[:, s:]` pour des pas doublants $s = 1, 2, 4, \ldots$ :

<!--en:4dcbf897-->
- **Prise en charge de l'état initial (`h0`) :** `linear_scan(a, b, h0)` intègre un état initial non nul $\mathbf{h}_0$ dans l'écriture du premier pas ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) avant de lancer le balayage préfixe, permettant la transmission d'état bloc par bloc.

<!--en:858f2de0-->
::: {.slide title="Implémentation de linear_scan avec jax.lax.associative_scan" only="jax"}

<!--en:48bd9be4-2-->
[Architecture du code de balayage]{.kicker}

<!--en:9f7af8cc-->
La fonction `linear_scan` confie l'opérateur affine `combine` à la primitive efficace en travail `jax.lax.associative_scan` du compilateur XLA :

<!--en:4dcbf897-2-->
- **Prise en charge de l'état initial (`h0`) :** `linear_scan(a, b, h0)` intègre un état initial non nul $\mathbf{h}_0$ dans l'écriture du premier pas ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) avant de lancer le balayage préfixe, permettant la transmission d'état bloc par bloc.

<!--en:cb638701-->
::: {.slide title="Vérification du balayage parallèle face à une boucle séquentielle"}

<!--en:eb538359-->
[Implémentation du balayage]{.kicker}

<!--en:c7a6206d-->
La fonction `linear_scan(a, b, h0)` intègre un éventuel état initial $\mathbf{h}_0$ dans la première écriture ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) puis exécute le balayage préfixe associatif le long de l'axe temporel :

<!--en:acd7ca6f-->
Même pour une longueur qui n'est pas une puissance de deux ($T = 100$), le balayage parallèle et la boucle séquentielle concordent à l'erreur d'arrondi `float32` près ($\sim 10^{-7}$).

<!--en:4f904f63-->
::: {.slide title="Évaluation de minGRU sur WikiText-103 au niveau des octets"}

<!--en:a94e4287-->
[Banc d'essai de modélisation du langage]{.kicker}

<!--en:794a17d9-->
Sur le banc d'essai `SeqLM` à 4 blocs (fenêtres de $128$ octets, $1{,}000$ pas d'AdamW), on compare `GRU` ($d = 256$), `minGRU` ($d = 256$) et une variante `minGRU, d=302` ajustée au même nombre de paramètres ($3.81\text{M}$ de paramètres) :

<!--en:0b15c636-->
À largeur égale ($2.76\text{M}$ contre $3.81\text{M}$ de paramètres), `minGRU` reste à $\sim 0.05$ nat/octet derrière `GRU` ($1.35$ contre $1.30$) ; à nombre égal de paramètres (`minGRU, d=302`), l'écart se réduit à $\sim 0.03$ nat/octet tout en surpassant la référence d'attention ($1.38$).

<!--en:a0640efe-->
::: {.slide title="Sonder l'utilité de l'état : l'ablation par remise à zéro"}

<!--en:96625095-->
[À l'intérieur du modèle entraîné]{.kicker}

<!--en:161af61f-->
Quelle part de la qualité prédictive de `minGRU` provient du contexte transporté dans $\mathbf{h}_{t-1}$ par rapport aux caractéristiques du jeton courant dans le flux résiduel ? On évalue le modèle entraîné en forçant $\mathbf{h}_{t-1} = \mathbf{0}$ à chaque pas (`StateReset`, de sorte que $\mathbf{h}_t = \mathbf{b}_t$) :

<!--en:6f59a5a9-->
- **Plus de 1,1 nat/octet issu de la mémoire récurrente :** remettre l'état à zéro dégrade la perte de validation de **$1.35$** à **$2.48$ nats/octet**, retombant jusqu'au niveau empirique du bigramme d'octets ($2.45$ nats/octet).

<!--en:5a21db35-->
::: {.slide title="Comment l'entraînement déplace la distribution des demi-vies des portes"}

<!--en:600183bc-->
[Analyse des échelles de temps des portes]{.kicker}

<!--en:7744a306-->
Inspection des portes de mise à jour $\mathbf{z}_t \in (0, 1)^d$ du premier bloc `minGRU` sur un lot de validation avant et après $1{,}000$ pas d'entraînement :

<!--en:52dd5563-->
- **Émergence de mémoires à l'échelle des mots :** à l'initialisation ($\mathbf{b}_\textrm{z} = \mathbf{0}$), seules $1\%$–$2\%$ des portes dépassent $0.9$ (demi-vie $\ge 7$ octets) ; l'entraînement multiplie cette part par plus de dix pour atteindre $\sim 18\%$.

<!--en:e22d508e-->
- **Pourquoi presque aucune porte ne dépasse $0.99$ (demi-vie de $69$ octets) :** sur des fenêtres de 128 octets, le contexte local des mots et des syntagmes domine la perte, et l'initialisation à biais nul part loin du régime $0.99$–$0.999$, une limite que la section §{sec_ssm} traite directement.

<!--en:2eadb055-->
::: {.slide title="Complexité asymptotique : GRU, balayage et attention"}

<!--en:5c137d8c-->
[Travail, profondeur et mémoire]{.kicker}

<!--en:dbe2df99-->
- **`GRU` séquentiel :** $\Theta(T d^2)$ FLOP répartis sur $\Theta(T)$ pas en série avec un état de génération en $\Theta(d)$.

<!--en:3a2801f0-->
- **Balayage parallèle `minGRU` :** $\Theta(T d^2)$ FLOP de projection en une profondeur $\Theta(\log_2 T)$ tout en conservant un état d'inférence en $\Theta(d)$.

<!--en:3e5f4fff-->
- **Croisement avec l'attention causale :** les scores d'attention par paires ($2T^2 d$) dépassent les projections ($8Td^2$) dès que $\mathbf{T > 4d}$.

<!--en:587b593e-->
::: {.slide title="Passage à l'échelle en temps réel jusqu'à une longueur de séquence de 16 384"}

<!--en:0240f3fd-->
[Banc d'essai matériel]{.kicker}

<!--en:22e1273b-->
Temps d'exécution avant + arrière (ms) en `float16` à la largeur $d = 256$, en maintenant constant le nombre total de jetons par lot à $B \times T = 65{,}536$ lorsque $T$ varie de $512$ à $16{,}384$ :

<!--en:65e987c8-->
::: {.slide title="Trafic mémoire du balayage par doublement face à l'attention quadratique" only="pytorch"}

<!--en:430cb597-->
[Analyse du passage à l'échelle sous PyTorch]{.kicker}

<!--en:01a6b062-->
Avec un nombre total de jetons par lot fixé à $B \times T = 65{,}536$, une couche idéale linéaire en temps présente une courbe parfaitement horizontale :

<!--en:437c2a0c-->
- **`GRU` séquentiel (profondeur en $O(T)$) :** le plus lent à chaque longueur, augmentant de $>15\times$ entre $T = 512$ et $16{,}384$ car doubler $T$ double le nombre d'appels de noyaux dépendants tout en divisant par deux le parallélisme de lot $B$.

<!--en:b207bae8-->
- **`minGRU` compilé (balayage par doublement) :** effectue $\lceil \log_2 T \rceil$ passes mémoire (de $9$ étapes pour $T = 512$ à $14$ étapes pour $T = 16{,}384$), n'augmentant que de moins de $50\%$ pour une longueur de séquence multipliée par $32\times$.

<!--en:8820fb37-->
- **Variante `attention` causale (travail en $O(T^2 d)$) :** demeure plate jusqu'à $T = 2{,}048$ tant que les projections et les surcoûts fixes dominent, croise le balayage par doublement vers $T = 4{,}096$ et grimpe vers un facteur $2\times$ par doublement, accusant un retard de **$2.5\times$ sur `minGRU` à $T = 16{,}384$**.

<!--en:aa6883e8-->
::: {.slide title="Balayage XLA efficace en travail face à l'attention fusionnée cuDNN" only="jax"}

<!--en:bb24bb81-->
[Analyse du passage à l'échelle sous JAX]{.kicker}

<!--en:01a6b062-2-->
Avec un nombre total de jetons par lot fixé à $B \times T = 65{,}536$, une couche idéale linéaire en temps présente une courbe parfaitement horizontale :

<!--en:054a52bf-->
- **`GRU` séquentiel (profondeur en $O(T)$) :** le plus lent à chaque longueur, augmentant de $>15\times$ entre $T = 512$ et $16{,}384$ car doubler $T$ double le nombre de pas séquentiels tout en divisant par deux la taille du lot $B$.

<!--en:4fa8a54c-->
- **`minGRU` efficace en travail (`jax.lax.associative_scan`) :** effectue $\sim 2T$ combinaisons terme à terme indépendamment de $T$, restant **parfaitement plat ($\sim 1.2\text{ ms}$) sur une multiplication par $32\times$ de la longueur de séquence** et surpassant l'attention à chaque longueur.

<!--en:facb1f20-->
- **`FusedAttention` cuDNN (travail en $O(T^2 d)$) :** plate jusqu'à $T = 2{,}048$, puis s'incurve à la hausse vers un facteur $2\times$ par doublement dès que le mélange quadratique par paires domine, accusant un retard d'**environ $14\times$ sur `minGRU` à $T = 16{,}384$**.

<!--en:54e3744e-->
::: {.slide title="Vérification des acquis : profondeur de balayage, stabilité et croisement"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:bac06233-->
Répondez à ces trois questions sur les récurrences linéaires et les balayages parallèles :

<!--en:403d9a05-->
1. Pour une séquence de longueur $T = 16{,}384$, combien d'étapes parallèles le balayage par doublement de Hillis–Steele effectue-t-il par rapport à une boucle séquentielle, et quel est le résultat de la combinaison binaire $(0.5, 1) \bullet (0.5, 2)$ ?

<!--en:dfa67805-->
2. Pourquoi une transition matricielle dense $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$ ($\mathbf{A}_t \in \mathbb{R}^{d \times d}$) devient-elle d'un coût prohibitif à balayer pour $d = 256$, bien que la composition matricielle soit associative ?

<!--en:5918dffe-->
3. Dans le banc d'essai à nombre constant de jetons ($B \times T = 65{,}536$, $d = 256$), pourquoi le temps d'exécution de `GRU` double-t-il chaque fois que $T$ double alors que son nombre total de FLOP $B T d^2$ reste constant ?

<!--en:557b98b6-->
**Réponses :**

<!--en:efc0d2c6-->
1. $\log_2 16{,}384 = \mathbf{14\text{ rounds}}$ (contre $16{,}383$ pas séquentiels) ; $(0.5, 1) \bullet (0.5, 2) = (0.5 \times 0.5,\; 0.5 \times 1 + 2) = \mathbf{(0.25, 2.5)}$.

<!--en:42982fcb-->
2. Composer deux transitions denses exige un produit matrice-matrice $\mathbf{A}_2 \mathbf{A}_1$ coûtant $O(d^3)$ FLOP au lieu de $O(d)$ multiplications terme à terme ($d^2 = 65{,}536\times$ plus de travail par combinaison).

<!--en:86ea1fb2-->
3. Chaque pas de `GRU` attend $\mathbf{h}_{t-1}$ et subit une latence fixe de lancement de noyau et de synchronisation, de sorte que doubler $T$ double la latence du chemin critique séquentiel.

<!--en:a87e6336-->
::: {.slide title="Résumé : récurrences linéaires et balayages associatifs"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:635ac7f1-->
| Mécanisme / Modèle | Définition mathématique | Propriété clé de passage à l'échelle et de modélisation |

<!--en:6918e6c9-->
| **Récurrence vectorielle affine** | $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ | Se déroule en $\sum_{s \le t} (\prod_{r=s+1}^t \mathbf{a}_r) \odot \mathbf{b}_s$ ; passe avant et gradient décroissent au même rythme |

<!--en:4c1e8020-->
| **GRU minimal (`MinGRU`)** | $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$, $\mathbf{b}_t = (1-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$ | Retire $\mathbf{h}_{t-1}$ des portes ($2d^2$ paramètres) ; à $0.03$ nat/octet d'un GRU à taille égale |

<!--en:36fa3d1f-->
| **Combinaison associative ($\bullet$)** | $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ | Compresse tout bloc de pas en un unique couple de largeur $d$ en un travail en $O(d)$ |

<!--en:031dfb5f-->
| **Balayage par doublement ou arborescent** | $\lceil \log_2 T \rceil$ contre $2\lceil \log_2 T \rceil$ étapes parallèles | $O(T \log T)$ contre $O(T)$ combinaisons ; temps réel quasi plat jusqu'à $T = 16{,}384$ |

<!--en:d24f1f6b-->
| **Croisement avec l'attention** | $8Td^2$ de projections contre $2T^2 d$ de scores d'attention | Le coût quadratique de l'attention domine dès $T \gtrsim 4d$ et croît linéairement avec $T$ par jeton |
