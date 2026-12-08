<!--en:2665d492-->
# Attention fenêtrée et attention linéaire

<!--en:41521434-->
Les noyaux fusionnés (:numref:`sec_attention-at-scale`) éliminent la matrice intermédiaire des scores en $O(n^2)$, mais leur nombre de FLOP en $\Theta(n^2 d)$ comme leur cache clé-valeur continuent de croître avec la longueur de séquence $n$. Lors du traitement d'un document de 100 000 jetons, la plupart des jetons dépendent toutefois principalement du contexte local, tandis que seules quelques recherches ponctuelles nécessitent une récupération à longue portée.

<!--en:db30ddfc-->
Deux grandes stratégies architecturales ramènent le coût de calcul de l'attention à $O(n)$ :

<!--en:be450e5b-->
1. L'**attention à fenêtre glissante** :cite:`child2019generating,beltagy2020longformer` restreint chaque requête à ses $w$ clés les plus récentes, ramenant le travail par couche à $O(nw)$ et bornant le cache clé-valeur à $w$ jetons.

<!--en:44fd3ece-->
2. L'**attention linéaire** :cite:`Katharopoulos.Vyas.Pappas.ea.2020` remplace le noyau softmax $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ par un noyau factorisé $\phi(\mathbf{q})^\top \phi(\mathbf{k})$, ce qui permet d'accumuler les clés et les valeurs dans une matrice d'état récurrent de taille fixe $d_h \times d_v$.

<!--en:535cd64b-->
Ces deux approches calculent une fonction différente de l'attention softmax dense. Cette section analyse comment les fenêtres glissantes échangent la portée en un seul saut contre la parcimonie par tuiles, établit les formes parallèle, récurrente et par blocs de l'attention linéaire, puis montre pourquoi les applications de caractéristiques factorisées sont dépourvues de l'effet de concentration par température propre au softmax.

<!--en:bb9568e1-->
## Attention à fenêtre glissante

<!--en:f7acf14d-->
### Le masque bande

<!--en:095cd014-->
Dans l'*attention à fenêtre glissante* causale de largeur $w$, la requête $i$ ne porte son attention sur la clé $j$ que si $j \le i$ et $i - j < w$. Cette conjonction de causalité et de localité remplace le triangle inférieur de $n(n+1)/2$ paires actives par une bande diagonale d'au plus $nw$ paires :

<!--en:f90d5f37-->
### Croissance du champ récepteur avec la profondeur

<!--en:32100ae2-->
Tout comme des convolutions empilées élargissent leur champ récepteur avec la profondeur (:numref:`chap_cnn`), empiler $L$ couches à fenêtre glissante de largeur $w$ permet à l'information de se propager de $w - 1$ pas vers l'arrière par couche, ce qui donne un champ récepteur théorique de

<!--en:1878f4e7-->
jetons. Par exemple, Mistral 7B v0.1 :cite:`Jiang.Sablayrolles.Mensch.ea.2023` utilisait $w = 4{,}096$ sur $L = 32$ couches, couvrant jusqu'à $131{,}041$ jetons. La portée théorique diffère toutefois d'une récupération directe : alors que l'auto-attention globale relie deux jetons quelconques en un seul saut, un empilement de fenêtres nécessite $\lceil \Delta / (w - 1) \rceil$ sauts séquentiels à travers les couches pour relayer un fait sur une distance $\Delta$. De plus, un fait relayé se dilue à chaque saut. La :numref:`fig_window-receptive-field` illustre le plus petit cas : sous une moyenne uniforme dans chaque fenêtre ($w = 4$, $L = 4$), un jeton situé à la frontière $\Delta = 12$ parvient le long d'un unique chemin de quatre sauts avec un poids de $(1/4)^4 = 1/256$, contre $1/13$ en une seule couche globale.

<!--en:ed7cdccc-->
![Fenêtres empilées face à une couche globale. À gauche : avec quatre couches fenêtrées de largeur $w = 4$, la sortie en haut à droite dépend d'un cône de positions antérieures, et l'entrée située $\Delta = 12$ positions en arrière l'atteint par un unique chemin de quatre sauts (en bleu), avec un poids $(1/4)^4 = 1/256$ sous des poids d'attention uniformes. À droite : une seule couche globale relie ces deux mêmes positions en un saut, avec un poids $1/13$.](../img/mdl-attention-window-receptive-field.svg)

<!--en:82b6aa27-->
### Couches globales

<!--en:a67aff3c-->
Afin de préserver la récupération à longue portée en un saut tout en conservant l'essentiel des gains de mémoire et de calcul des fenêtres locales, les architectures modernes à contexte long entrelacent $r$ couches fenêtrées avec une couche d'attention complète, dite *globale* : par exemple, Gemma 3 utilise $r = 5$ couches fenêtrées ($w = 1{,}024$) par couche globale :cite:`Gemma.Team.2025`. Comme une couche fenêtrée ne met en cache que les $\min(n, w)$ dernières clés et valeurs lors de la génération (:numref:`sec_kv-cache`), cet entrelacement ramène le cache KV total à la fraction

<!--en:36f18588-->
d'un empilement entièrement global ($\approx 27\%$ pour $n = 8{,}192$ et $1/6$ asymptotiquement pour $r = 5, w = 1{,}024$).

<!--en:93d6aeee-->
### Tuiles dans un noyau fusionné

<!--en:6f238f9d-->
Appliquer `window_mask` au sein d'une multiplication matricielle dense $n \times n$ calcule encore la totalité des $n^2$ scores. Pour atteindre effectivement un temps et une mémoire en $O(nw)$, une implémentation ne doit évaluer que la bande active, par exemple en regroupant les requêtes en blocs de taille $w$ et en ne consultant que le bloc de clés courant et celui qui le précède immédiatement ($2nw$ scores au total) :

<!--en:5d535bd9-->
Dans un noyau GPU tuilé tel que FlashAttention ou FlexAttention :cite:`Dong.Feng.Guessous.ea.2025`, le calcul procède par tuiles $b \times b$ ($b = 128$ par défaut dans FlexAttention), et une tuile n'est ignorée que lorsque *toutes* ses $b^2$ entrées sont masquées. Pour $n = 2{,}048$ et $b = w = 128$, le masque causal parcourt $T(T+1)/2$ des $T^2$ tuiles ($53.1\%$ pour $T = n/b = 16$), tandis que la fenêtre glissante ne parcourt que la tuile diagonale et sa voisine de gauche sur chaque ligne de tuiles ($2T - 1 = 31$ tuiles, soit $12.1\%$ ; :numref:`fig_window-tiles`) :

<!--en:3abe58c9-->
![Tuiles parcourues par un noyau fusionné pour $T = 16$ lignes de tuiles. Les entrées pleines représentent les scores autorisés, et le reste estompé d'un carré marque une tuile coupée par le masque mais que le noyau doit tout de même parcourir. Le masque causal (à gauche) parcourt $T(T+1)/2 = 136$ tuiles et ne coupe que les $16$ situées sur la diagonale. La fenêtre de largeur $w = b$ (à droite) parcourt la tuile diagonale et sa voisine de gauche sur chaque ligne, soit $2T - 1 = 31$ tuiles, et les coupe toutes.](../img/mdl-attention-window-tiles.svg)

<!--en:520c915c-->
Tant `windowed_attention` que le noyau fusionné à fenêtre glissante du framework coïncident avec la définition dense masquée à l'arrondi float32 près :

<!--en:c89c427d-->
Le noyau fusionné est `flex_attention` associé à `create_block_mask`.

<!--en:b1dc7d9b-->
Le noyau fusionné est `dot_product_attention` avec `local_window_size=(w - 1, 0)`.

<!--en:10b9afdb-->
### Comparaison entre noyaux fenêtrés et noyaux denses

<!--en:75e43f39-->
Avec $T = n / 128$ lignes de tuiles, le rapport entre le nombre de tuiles causales actives et le nombre de tuiles fenêtrées actives ($w = b = 128$) vaut $T(T + 1) / (2(2T - 1)) \approx T/4$, ce qui prédit une réduction théorique par $64\times$ du nombre de tuiles pour $n = 32{,}768$ ($T =
256$). Nous mesurons les performances des deux masques au sein du même noyau fusionné en bfloat16 pour $n \in [512, 32{,}768]$ ($H = 32$ têtes, $d_h = 64$) :

<!--en:d5394fd5-->
Au-delà de $n \approx 2{,}048$, le temps d'exécution causal dense croît quadratiquement tandis que le temps fenêtré croît linéairement, atteignant une accélération $> 30\times$ pour $n =
32{,}768$. Cela représente entre la moitié et les trois quarts du facteur $64\times$ prédit par le décompte de tuiles. Ce décompte attribue la même charge de travail à chaque tuile parcourue : il fournit donc un majorant du gain, et non une estimation directe.

<!--en:0005a3d1-->
Dans FlexAttention, chaque tuile parcourue d'une bande de largeur $b$ est coupée par la frontière du masque (:numref:`fig_window-tiles`) et paie le coût d'un masquage élément par élément, alors que les tuiles intérieures du triangle causal s'exécutent sans masquage.

<!--en:e92c71e0-->
cuDNN ne documente pas la manière dont il découpe en tuiles la matrice des scores ; $b = 128$ constitue donc ici notre hypothèse.

<!--en:245ed4f7-->
## Attention linéaire

<!--en:5dddedf6-->
### Noyautage du score

<!--en:837adff3-->
Plutôt que de restreindre quelles paires sont évaluées, l'*attention linéaire* :cite:`Katharopoulos.Vyas.Pappas.ea.2020` remplace la similarité exponentielle $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ par un noyau factorisé $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$ à l'aide d'une application de caractéristiques positive élément par élément $\phi: \mathbb{R}^{d_h} \to
\mathbb{R}_+^{d_h}$. Par associativité du produit matriciel,

<!--en:90221679-->
ce qui évite de former la matrice $n \times n$ $\phi(\mathbf{Q})\phi(\mathbf{K})^\top$ au profit d'une matrice résumée de taille $d_h \times d_v$. Sous un masque causal ($s \le t$), mettre $\phi(\mathbf{q}_t)^\top$ en facteur dans les sommes du numérateur et du dénominateur donne

<!--en:ca86aed8-->
Comme :citet:`Katharopoulos.Vyas.Pappas.ea.2020`, nous choisissons $\phi(x) =
\mathrm{elu}(x) + 1 > 0$ élément par élément (avec un petit terme $\epsilon = 10^{-6}$ au dénominateur contre le soupassement en float32). Les sommes préfixes $(\mathbf{S}_t,
\mathbf{z}_t)$ vérifient la récurrence linéaire

<!--en:715e1249-->
ce qui transforme l'attention causale en un RNN dont l'état caché est une matrice de mémoire associative $d_h \times d_v$ mise à jour par produits dyadiques (un *programmeur à poids rapides*, :cite:`Schlag.Irie.Schmidhuber.2021`). Nous pouvons évaluer l':eqref:`eq_linear-attn` soit en parallèle par sommes cumulées (`cumsum`), soit de façon récurrente pas à pas en mémoire $O(d_h d_v)$ :

<!--en:5dbd7fcc-->
### Calcul par blocs

<!--en:077f177e-->
Lors de l'entraînement sur GPU, matérialiser les $n$ matrices intermédiaires $\mathbf{S}_t \in \mathbb{R}^{d_h \times d_v}$ dans `linear_attention_parallel` consomme une mémoire en $O(n d_h d_v)$ (256 MiB par tête pour $n = 16{,}384, d_h = d_v
= 64$), tandis que `linear_attention_recurrent` exécute $n$ étapes vectorielles séquentielles qui sous-exploitent les unités matricielles du GPU. Partitionner la séquence en blocs (chunks) de longueur $c$ :cite:`Yang.Wang.Shen.ea.2024` combine les avantages des deux approches : pour un bloc commençant en $t_0$ avec l'état antérieur $(\mathbf{S}, \mathbf{z})$,

<!--en:1ffb2719-->
de sorte que tant l'attention intra-bloc ($c \times c$) que la propagation d'état inter-blocs s'appuient sur des multiplications matricielles denses en $O(nc(d_h + d_v) + n d_h d_v)$ FLOP et ne stockent que $n/c$ états de blocs :

<!--en:b56ce3a6-->
Les trois formes calculent exactement les mêmes sorties à l'arrondi float32 près, et l'état récurrent occupe une taille constante de 16 KiB par tête ($64 \times 64 + 64$ flottants), quelle que soit la longueur de la séquence :

<!--en:15de51ec-->
### Capacité et concentration

<!--en:546a03e8-->
Comprimer un nombre arbitraire de paires clé-valeur dans une matrice d'état $d_h \times d_v$ entraîne deux coûts fondamentaux :

<!--en:7f2398c8-->
1. **Capacité associative finie :** comme $\phi(\mathbf{k}_s) \in
   \mathbb{R}_+^{d_h}$ est à composantes positives, une requête ne peut isoler une unique valeur stockée sans diaphonie que si les vecteurs de caractéristiques des clés sont quasi orthogonaux (supports quasi disjoints), ce qui limite la récupération exacte à au plus $d_h$ clés.

<!--en:d4398c65-->
2. **Absence de concentration par température :** dans l'attention softmax, multiplier une requête par $\beta > 1$ exponentie les écarts de scores ($e^{\beta \Delta}$), poussant la distribution vers une sélection one-hot lorsque $\beta \to \infty$. Dans l'attention linéaire avec $\phi(x) = \mathrm{elu}(x) + 1$, multiplier $\mathbf{q}$ par un grand facteur $\beta$ donne $\phi(\beta \mathbf{q}) \approx \beta\,
   \mathrm{relu}(\mathbf{q})$, de sorte que le facteur d'échelle $\beta$ se simplifie entre le numérateur et le dénominateur (exercice :exref:`ex_attention-at-scale-feature-map`) :

<!--en:29ab3538-->
### Rappel selon chaque mécanisme

<!--en:e6db1d18-->
Ces deux limites, ainsi que celle d'une fenêtre, apparaissent dès la tâche de recherche la plus simple que nous puissions formuler. Nous stockons $N$ paires clé-valeur aléatoires de largeur $d_h = 64$, interrogeons la mémoire avec l'une des clés stockées et comptons un succès lorsque la sortie présente un produit scalaire plus grand avec la bonne valeur qu'avec toute autre valeur stockée. Quatre mécanismes répondent à la requête : l'attention softmax dense ; une fenêtre qui ne voit que les $w = 16$ dernières paires ; l'attention linéaire munie de l'application de caractéristiques elu+1 ; et l'*état par produit dyadique* $\mathbf{q}^\top \sum_i \mathbf{k}_i \mathbf{v}_i^\top$, qui correspond à l'attention linéaire avec l'application identité et sans normalisateur. Ce dernier met de côté l'application de caractéristiques afin d'isoler la capacité propre d'un état de taille $d_h
\times d_v$ :

<!--en:f41101d4-->
L'attention softmax retrouve la paire pour tout $N$. La fenêtre ne la retrouve que lorsqu'elle figure parmi les $w$ dernières positions, de sorte que son rappel vaut environ $w/N$ : parfait pour $N = 16$, un quart pour $N = 64$ et quelques pour cent pour $N = 1{,}024$. Plus frappant encore, l'attention linéaire elu+1 échoue dès $N = 16$, alors même que l'état compte quatre fois plus de lignes qu'il n'y a de paires à stocker. Ses poids ne pouvant pas se concentrer, la sortie reste proche de la moyenne de toutes les valeurs stockées, dont la bonne valeur se détache à peine.

<!--en:39c07a5c-->
L'état par produit dyadique obtient de bien meilleurs résultats et met clairement en évidence la limite de capacité. Pour la requête $\mathbf{q} = \mathbf{k}_j$, sa sortie vaut $\|\mathbf{k}_j\|^2\, \mathbf{v}_j \approx d_h \mathbf{v}_j$, à quoi s'ajoute la diaphonie $\sum_{i \ne j} (\mathbf{k}_j^\top \mathbf{k}_i)\, \mathbf{v}_i$ issue des autres paires. Chaque coefficient de diaphonie étant d'ordre $\sqrt{d_h}$, le rapport du bruit au signal est d'environ $\sqrt{(N - 1)/d_h}$. Le rappel est presque parfait jusqu'à $N \approx d_h$, descend aux environs des deux tiers pour $N = 4 d_h$ et s'effondre pour $N = 16 d_h$. L'attention softmax conserve l'ensemble des $N$ paires et assure le rappel pour tout $N$ ; un état de taille fixe n'assure le rappel que tant que $N$ demeure comparable à sa largeur.

<!--en:e1c036ad-->
## Choix d'un mécanisme

<!--en:06b82224-->
* **L'attention exacte fusionnée** constitue le choix par défaut pour les contextes courts à moyens, offrant une récupération exacte en un saut avec une mémoire de travail en $O(n)$.

<!--en:0d13a5f4-->
* **L'entrelacement de couches à fenêtre glissante et de couches globales** représente la norme pour les transformeurs à contexte long (par exemple Gemma 3), réduisant la mémoire du cache KV et les FLOP par tuiles dans les couches locales tout en préservant un routage global en un saut dans les couches globales périodiques.

<!--en:a42e3a7f-->
* **L'attention linéaire** requiert des portes d'oubli dépendant des données (afin que les anciennes entrées puissent être oubliées ; voir l'exercice :exref:`ex_attention-at-scale-decaying-state` et le :numref:`chap_modern_rnn`) ainsi qu'un entrelacement hybride avec des couches softmax complètes (par exemple MiniMax-01, :cite:`MiniMax.2025`) pour assurer un rappel associatif exact :cite:`Arora.Eyuboglu.Zhang.ea.2024,Yang.Wang.Shen.ea.2024`.

<!--en:30ac03ff-->
## Résumé

<!--en:1bd57f3e-->
L'attention à fenêtre glissante restreint chaque requête aux $w$ clés les plus récentes, réduisant le coût arithmétique à $O(nw)$ et la mémoire de cache à $O(w)$ tout en portant son champ récepteur effectif à $1 + L(w - 1)$ jetons sur $L$ couches ; les modèles modernes à contexte long entrelacent ces couches locales avec des couches périodiques d'attention globale afin de préserver la récupération en un seul saut. Sur GPU, les noyaux tuilés concrétisent cette accélération en ignorant les tuiles de scores $b \times b$ entièrement masquées, au surcoût près du masquage le long de la frontière. L'attention linéaire emprunte au contraire une voie algébrique en remplaçant le score exponentiel par un noyau de similarité factorisé $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ qui ramène l'attention causale à une récurrence en $O(n)$ sur un état matriciel fixe de taille $d_h \times d_v$, entraînable en parallèle par blocs. Comme un état de taille fixe muni de caractéristiques positives ne peut ni concentrer ses poids par changement d'échelle de la requête ni stocker plus de $O(d_h)$ clés orthogonales sans diaphonie, les architectures d'attention linéaire utilisées en pratique intègrent des portes d'oubli dépendant des données et des couches softmax hybrides.

<!--en:2294243a-->
## Exercices

<!--en:5486f914-->
1. [code] **Tuiles d'un noyau fusionné.** Un noyau fusionné opère sur des tuiles de $b \times b$ scores et n'ignore une tuile que si le masque l'exclut intégralement. Posons $T = n/b$.
    1. Montrez qu'un masque causal conserve $T(T+1)/2$ des $T^2$ tuiles, et qu'une fenêtre de largeur $w = kb$, pour un entier $k < T$, en conserve $T(k + 1) - k(k + 1)/2$. Vérifiez ces deux décomptes à l'aide de `tiles_visited`. Comment évolue ce nombre lorsque $w$ n'est pas un multiple de $b$ ?
    1. Plusieurs documents sont concaténés dans une même séquence de $n = 2048$ jetons, et le masque combine la causalité avec l'appartenance au « même document » comme dans les masques de la :numref:`sec_attention-scoring-functions`. À l'aide de `tiles_visited` pour $b = 128$, comparez quatre documents de 512 jetons à des documents de 1,000, 600, 300 et 148 jetons. Expliquez pourquoi des documents dont les frontières ne coïncident pas avec celles des tuiles coûtent davantage de tuiles.

<!--en:371f2083-->
1. [code] **L'application de caractéristiques.** L'application de caractéristiques $\phi(x) =
   \mathrm{elu}(x) + 1$ utilisée dans `phi` n'est qu'un choix parmi d'autres. Comparez-la à $\phi(x) = \mathrm{relu}(x)$ et à $\phi(x) = \exp(x)$, toutes deux appliquées élément par élément, sur $n = 512$ requêtes et clés aléatoires de largeur `d_h`.
    1. Pour chaque application, calculez la matrice des poids d'attention linéaire causale de coefficients
       $$\frac{\phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}{\sum_{s' \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_{s'})}, \qquad s \leq t,$$
       et mesurez son écart absolu maximal par rapport à la matrice des poids softmax causaux `d2l.masked_softmax(Q @ K.T / math.sqrt(d_h), d2l.causal_mask(n))`, ainsi que l'entropie moyenne de ses lignes.
    1. Sous quelle condition portant sur $\mathbf{q}_t$ et les clés $\mathbf{k}_1, \ldots, \mathbf{k}_t$ l'application ReLU produit-elle une ligne indéfinie ? Établissez la probabilité de cet événement pour la ligne $t$ lorsque tous les éléments suivent indépendamment une loi normale centrée réduite, et évaluez-la pour $t = 1$ en largeur $64$ et en largeur $4$.
    1. La section a multiplié les requêtes par $\beta \in \{1, 4, 16\}$ en observant le poids maximal. Répétez cette expérience pour les applications ReLU et exponentielle en mesurant cette fois l'entropie moyenne par ligne. Établissez, pour chacune des trois applications, la limite des poids normalisés lorsque $\beta \to \infty$, et expliquez pourquoi aucune d'elles ne devient one-hot là où le softmax le devient.
   :exlabel:`ex_attention-at-scale-feature-map`

<!--en:ffa857b6-->
1. **Une application de caractéristiques exacte.** ● Le noyau softmax $K(\mathbf{q},
   \mathbf{k}) = \exp(\mathbf{q}^\top \mathbf{k} / \sqrt{d_h})$ se factorise lui aussi, mais uniquement avec une infinité de caractéristiques.
    1. Développez $K$ en série entière de Taylor et montrez que le terme de degré $p$ s'écrit $\phi_p(\mathbf{q})^\top \phi_p(\mathbf{k})$ pour une application de caractéristiques $\phi_p$ de dimension $d_h^p$ construite à partir de la puissance tensorielle d'ordre $p$ de son argument.
    1. Tronquez la série après le degré $2$. Montrez que le noyau tronqué est strictement positif pour tout couple de vecteurs $\mathbf{q}$ et $\mathbf{k}$, de sorte que le normalisateur de l':eqref:`eq_linear-attn` ne peut pas s'annuler, et donnez la dimension de l'application de caractéristiques qui concatène $\phi_0$, $\phi_1$ et $\phi_2$. Pour $d_h = 64$ et des valeurs de largeur $64$, calculez la taille de l'état $(\mathbf{S}, \mathbf{z})$ en simple précision ainsi que la longueur $n$ à laquelle le cache clé-valeur d'une tête softmax atteint la même taille. Une troncature de ce type constitue l'application de caractéristiques de Based :cite:`Arora.Eyuboglu.Zhang.ea.2024`.
    1. Admettez que la matrice $n \times n$ de coefficients $K(\mathbf{x}_i, \mathbf{x}_j)$ est définie positive pour des points distincts $\mathbf{x}_1, \ldots, \mathbf{x}_n$. Montrez qu'aucune application de caractéristiques de dimension $D < n$ ne reproduit exactement $K$ sur ces points lorsque requêtes et clés coïncident.

<!--en:e3fd15be-->
1. [code] **Un état à décroissance.** ● Dotez l'état de l':eqref:`eq_linear-attn-recurrence` d'un facteur d'atténuation scalaire $\gamma \in (0, 1)$,
   $$\mathbf{S}_t = \gamma\, \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top, \qquad \mathbf{z}_t = \gamma\, \mathbf{z}_{t-1} + \phi(\mathbf{k}_t).$$
    1. Montrez que la forme parallèle pondère désormais la contribution de la position $s$ à la sortie en $t$ par $\gamma^{t-s}$, et implémentez-la en remettant à l'échelle les sommes cumulées de `linear_attention_parallel` par des puissances de $\gamma$.
    1. Ajoutez cette décroissance à `linear_attention_recurrent` et vérifiez que les deux formes concordent pour $n = 512$ et $\gamma = 0.99$.
    1. La remise à l'échelle multiplie la position $s$ par $\gamma^{-s}$ avant la somme cumulée. À partir de quel $n$ cela provoque-t-il un dépassement de capacité en simple précision pour $\gamma = 0.9$ et pour $\gamma = 0.5$ ?
    1. Ajoutez cette décroissance à `linear_attention_chunked` : remettez chaque position à l'échelle relativement au début de son bloc, et propagez l'état d'un bloc au suivant via la récurrence atténuée. Montrez qu'aucun facteur supérieur à $\gamma^{-c}$ n'apparaît, exécutez le résultat pour $\gamma = 0.5$, $n = 512$ et $c = 64$, puis comparez-le à la forme récurrente.
    1. Calculez le décalage à partir duquel le poids $\gamma^{t-s}$ passe sous $0.01$ pour $\gamma = 0.99$. Une tâche impose de rappeler un jeton situé $2000$ positions en arrière, tandis que les jetons intermédiaires ne sont que du remplissage. Expliquez pourquoi aucun $\gamma$ fixe ne convient simultanément à ce jeton et au remplissage, et ce que permettrait au contraire un facteur d'atténuation calculé à partir de l'entrée propre à chaque jeton.
   :exlabel:`ex_attention-at-scale-decaying-state`

<!--en:d968aeda-->
[Discussions](https://d2l.discourse.group/t/36882)

<!--en:5c10d5ce-->
Attention fenêtrée, parcimonieuse et linéaire<br>**masques à fenêtre glissante · champs récepteurs multi-sauts · parcimonie par tuiles · attention linéaire à noyau · formes récurrente et par blocs**

<!--en:d039d0df-->
::: {.slide title="Pourquoi l'attention exacte fusionnée coûte encore O(n²) en temps"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:d9617a11-->
- FlashAttention élimine la matrice des scores en $O(n^2)$ en mémoire HBM, mais pour $n = 32{,}768$ ($T = 256$ lignes de tuiles de $b = 128$), il parcourt encore $T(T+1)/2 = \mathbf{32{,}896}$ tuiles et met en cache les $32{,}768$ jetons KV.

<!--en:2069a223-->
- Pour abaisser le coût arithmétique sous $\Theta(n^2 d)$ et borner la mémoire en génération, il faut soit **évaluer moins de paires** (fenêtres : $511$ tuiles), soit **factoriser le noyau de similarité** (attention linéaire : état $d_h \times d_v$).

<!--en:c512d92b-->
::: {.slide title="Deux voies architecturales vers une attention en O(n)"}

<!--en:5d233c39-->
[Compromis de conception]{.kicker}

<!--en:c4f28ad4-->
- **Voie 1, attention à fenêtre glissante :** restreint chaque requête $i$ à ses $w$ clés les plus récentes ($i - w < j \le i$), préservant localement la concentration exacte du softmax pour un coût en $O(nw)$.

<!--en:9d141887-->
- **Voie 2, attention linéaire :** remplace $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ par un produit d'applications de caractéristiques positives $\phi(\mathbf{q})^\top\phi(\mathbf{k})$, comprimant toutes les clés et valeurs passées dans une matrice d'état fixe $d_h \times d_v$.

<!--en:4013534e-->
::: {.slide title="Attention à fenêtre glissante : le masque bande causal"}

<!--en:b0d9df37-->
[Attention locale]{.kicker}

<!--en:2edb9e62-->
Une fenêtre glissante causale de largeur $w$ autorise la requête $i$ à consulter la clé $j$ si et seulement si $j \le i$ (causalité) et $i - j < w$ (localité) :

<!--en:2e3195dd-->
- **Conjonction booléenne :** `window_mask(n, w)` est le ET logique (`&`) de `d2l.causal_mask(n)` et de la contrainte de décalage `i[:, None] - i[None, :] < w`.

<!--en:3838cff9-->
- **Nombre linéaire de paires :** alors que le triangle causal conserve $n(n+1)/2$ paires actives, la bande glissante n'en retient qu'au plus $nw$ ($\approx 4.2 \times 10^6$ contre $5.4 \times 10^8$ pour $n = 32{,}768, w = 128$).

<!--en:27a1a8a5-->
::: {.slide title="Croissance du champ récepteur à travers des couches fenêtrées"}

<!--en:74d84392-->
[Propagation multi-sauts]{.kicker}

<!--en:44a7314d-->
- Empiler $L$ couches à fenêtre glissante de largeur $w$ remonte jusqu'à $w - 1$ positions supplémentaires par couche :
  $$\textrm{Receptive Field}(L, w) = 1 + L(w - 1)$$

<!--en:5fa10706-->
- **Portée théorique et atténuation effective :** atteindre une distance $\Delta$ exige $\lceil \Delta / (w - 1) \rceil$ sauts à travers les couches ; sous des poids uniformes par fenêtre ($w = 4, L = 4$), un jeton au bord $\Delta = 12$ arrive avec le poids $(1/4)^4 = 1/256$.

<!--en:19fbeaa7-->
::: {.slide title="Entrelacer couches d'attention fenêtrées et globales"}

<!--en:e878e77c-->
[Architectures hybrides à contexte long]{.kicker}

<!--en:ac07ac06-->
- Les transformeurs modernes à contexte long entrelacent $r$ couches fenêtrées avec $1$ couche globale complète :
  $$\frac{\textrm{Hybrid Cache}}{\textrm{All-Global Cache}} = \frac{r \min(n, w) + n}{(r + 1)\,n} \;\xrightarrow{\;n \gg w\;}\; \frac{1}{r + 1}$$

<!--en:5f253d61-->
- **Gemma 3 ($r = 5, w = 1{,}024$) :** réduit le cache KV à **$17.3\%$** pour $n = 128\text{K}$ tout en garantissant un chemin d'attention globale en 1 saut toutes les 6 couches.

<!--en:8bb505fb-->
::: {.slide title="Atteindre le coût O(nw) par évaluation de bande par blocs"}

<!--en:bc1cb38c-->
[Implémentation par blocs]{.kicker}

<!--en:d4e67c74-->
Passer `window_mask(n, w)` à un produit matriciel dense $n \times n$ calcule encore les $n^2$ scores. Pour fonctionner véritablement en temps et en mémoire $O(nw)$, `windowed_attention` découpe les requêtes en blocs de taille $w$ et n'évalue chaque bloc que face à son propre bloc de clés et au bloc précédent ($2nw$ scores) :

<!--en:0f2239b1-->
::: {.slide title="Comment les noyaux fusionnés exploitent la parcimonie par tuiles"}

<!--en:507b5f02-->
[Saut matériel de tuiles]{.kicker}

<!--en:acca214e-->
- Les noyaux GPU tuilés (FlashAttention, noyaux de type flex-attention, cuDNN) découpent la matrice des scores $n \times n$ en tuiles $b \times b$ (typiquement $b = 128$) et n'ignorent une tuile **que si la totalité de ses $b^2$ entrées est masquée**.

<!--en:03709e14-->
- Pour $n = 2{,}048$ et $b = w = 128$ ($T = n/b = 16$ lignes de tuiles) :
  - **Masque causal :** parcourt $T(T+1)/2 = 136$ des $256$ tuiles (**$53.1\%$**).
  - **Fenêtre glissante ($w = 128$) :** ne parcourt sur chaque ligne que la tuile diagonale et sa voisine immédiate de gauche, soit $2T - 1 = 31$ tuiles (**$12.1\%$**).

<!--en:07b4d257-->
::: {.slide title="Banc d'essai : noyaux causaux fenêtrés face aux noyaux denses" layout="tight"}

<!--en:56da99b6-->
[Temps réel jusqu'à 32K]{.kicker}

<!--en:2dc398dd-->
- On chronomètre l'attention causale dense face à la fenêtre glissante ($w = 128$) au sein du même noyau fusionné compilé en `bfloat16` ($H = 32, d_h = 64$) de $n = 512$ à $n = 32{,}768$ :

<!--en:d7ba6423-->
- **Pente linéaire face à la pente quadratique :** au-delà de $n = 2{,}048$, le temps dense quadruple à chaque doublement de $n$, tandis que le temps fenêtré croît linéairement ($2\times$ par doublement).

<!--en:37e4d4b6-->
- **Accélération $> 30\times$ à $32\text{K}$ :** entre la moitié et les trois quarts du rapport de tuiles de $64.4\times$. Le décompte de tuiles attribuant un travail égal à chaque tuile parcourue, il constitue un majorant du gain.

<!--en:6a9ac9a5-->
::: {.slide title="Attention linéaire : factoriser le noyau de similarité"}

<!--en:eb42d192-->
[Noyaux factorisés]{.kicker}

<!--en:10813951-->
- L'**attention linéaire** (Katharopoulos et al., 2020) remplace $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ par $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$ avec $\phi(x) = \mathrm{elu}(x) + 1 > 0$ :
  $$\bigl(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\bigr)\,\mathbf{V} \;=\; \phi(\mathbf{Q})\,\bigl(\phi(\mathbf{K})^\top \mathbf{V}\bigr)$$

<!--en:2e7187ec-->
- **L'astuce d'associativité :** calculer d'abord $\phi(\mathbf{K})^\top \mathbf{V} \in \mathbb{R}^{d_h \times d_v}$ ramène le coût de $\Theta(n^2 d_h)$ à **$\Theta(n d_h d_v)$** sans jamais former de matrice $n \times n$.

<!--en:632b15be-->
::: {.slide title="L'attention linéaire causale vue comme RNN à poids rapides"}

<!--en:6cf6f5bb-->
[État matriciel récurrent]{.kicker}

<!--en:e39a46e9-->
- Sous un masque causal ($s \le t$), mettre $\phi(\mathbf{q}_t)^\top$ en facteur dans les sommes transforme l'attention linéaire causale en une récurrence exacte :
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}, \qquad \mathbf{S}_t = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top$$

<!--en:818751a9-->
- **État constant en génération :** $(\mathbf{S}_t, \mathbf{z}_t)$ conserve une taille fixe $d_h d_v + d_h$ ($16.25\text{ KiB}$ en `float32` pour $d_h = d_v = 64$) quelle que soit la longueur de séquence $n$.

<!--en:ebf61ddf-->
::: {.slide title="Attention linéaire parallèle et récurrente en code"}

<!--en:3e003ea9-->
[Deux évaluations équivalentes]{.kicker}

<!--en:70efb962-->
Comme la récurrence d'état $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ est une somme préfixe, on peut l'évaluer en parallèle via `cumsum` ou séquentiellement pas à pas. Forme parallèle pour l'entraînement :

<!--en:f1f2d486-->
::: {.slide title="Attention linéaire parallèle et récurrente en code (suite)"}

<!--en:3e003ea9-2-->
[Deux évaluations équivalentes]{.kicker}

<!--en:d9e27076-->
Forme récurrente pour la génération, qui maintient un état $(d_h, d_v)$ et le met à jour jeton par jeton :

<!--en:47f458fd-->
::: {.slide title="Attention linéaire par blocs : entraînement adapté au matériel"}

<!--en:2be2e366-->
[Forme parallèle par blocs]{.kicker}

<!--en:dc37a9db-->
- **Décomposition par blocs (Yang et al., 2024) :** découper la séquence en $n/c$ blocs de longueur $c$ ($c = 64$) ; pour un bloc débutant en $t_0$ avec l'état antérieur $(\mathbf{S}, \mathbf{z})$ :
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S} + \sum_{t_0 \le s \le t} \big(\phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)\big)\,\mathbf{v}_s^\top}{\phi(\mathbf{q}_t)^\top \mathbf{z} + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s) + \epsilon}$$

<!--en:11ae8593-->
- Exécute à la fois le terme inter-blocs ($\mathbf{Q}_p \mathbf{S}$) et le terme intra-bloc ($\mathrm{tril}(\mathbf{Q}_p \mathbf{K}_p^\top)\mathbf{V}_c$) sous forme de GEMM denses sur Tensor Cores tout en ne stockant que $n/c$ états de blocs.

<!--en:78c1bba5-->
::: {.slide title="Implémenter et vérifier l'attention linéaire par blocs"}

<!--en:7c74fdb6-->
[Code par blocs et équivalence]{.kicker}

<!--en:0cab97ec-->
`linear_attention_chunked` coïncide avec les deux autres formes à la précision `float32` ($\sim 10^{-7}$) :

<!--en:9b0ee779-->
::: {.slide title="Comparaison des trois modes d'exécution de l'attention linéaire"}

<!--en:eb93d8b3-->
[Comparaison système]{.kicker}

<!--en:86d14685-->
- **Parallèle (`cumsum`) :** matérialise les $n$ matrices d'état ($256\text{ MiB}$ pour $n = 16\text{K}$) ; utile uniquement pour de courtes séquences de mise au point.

<!--en:f301ba9f-->
- **Boucle récurrente :** état constant de $16\text{ KiB}$ ($O(1)$ par pas) ; idéal pour la génération jeton par jeton.

<!--en:ad504271-->
- **Par blocs ($c = 64$) :** combine les GEMM sur Tensor Cores avec une mémoire d'état $64\times$ plus compacte pour l'entraînement parallèle rapide et le préremplissage.

<!--en:c822fc80-->
::: {.slide title="Limites de l'attention linéaire : capacité et concentration"}

<!--en:beae4b52-->
[Limites fondamentales]{.kicker}

<!--en:a260c2f9-->
Comprimer un historique non borné de paires clé-valeur dans une matrice fixe $d_h \times d_v$ au moyen d'une application de caractéristiques finie $\phi$ entraîne deux pénalités fondamentales de récupération :

<!--en:a2443622-->
- **1. Capacité orthogonale finie ($\le d_h$ clés) :** comme $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ somme des produits dyadiques dans $\mathbb{R}^{d_h \times d_v}$, récupérer $\mathbf{v}_s$ sans diaphonie exige que $\phi(\mathbf{q}_t)$ soit orthogonal aux $\phi(\mathbf{k}_{s'})$ pour $s' \neq s$, ce qui n'est possible que pour au plus $d_h$ clés.

<!--en:da78c2d3-->
- **2. Absence de concentration par température :** avec le softmax, changer d'échelle $\mathbf{q} \mapsto \beta \mathbf{q}$ exponentie les écarts de scores ($e^{\beta\Delta} \to \infty$) et converge vers une sélection 1-hot. Pour $\phi(x) = \mathrm{elu}(x) + 1$, un grand $\beta$ donne $\phi(\beta \mathbf{q}) \approx \beta\,\mathrm{relu}(\mathbf{q})$, et $\beta$ **se simplifie entre numérateur et dénominateur**.

<!--en:aa1a6cf0-->
::: {.slide title="Guide d'ingénierie : choisir un mécanisme d'attention"}

<!--en:79da16e4-->
[Guide de décision architecturale]{.kicker}

<!--en:611485e1-->
- **Contextes courts ou moyens ($n \le 32\text{K}$) :** FlashAttention exact fusionné (temps en $\Theta(n^2 d)$, rappel complet en 1 saut).

<!--en:9aa817bd-->
- **Contextes longs ($n = 128\text{K}\text{--}1\text{M}$) :** entrelacement de fenêtres glissantes et de couches globales périodiques (par exemple le schéma $5{:}1$ de Gemma 3 ramène le cache KV à $17\%$).

<!--en:10dee32b-->
- **Flux continu à état constant :** attention linéaire à portes ou RNN modernes munis de portes d'oubli dépendant de l'entrée $\gamma_t$, combinés à des couches softmax hybrides.

<!--en:0ace03ab-->
::: {.slide title="Vérification des acquis : tuiles, caches et noyaux linéaires"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:e2f7e05b-->
1. **Fenêtre plus étroite qu'une tuile :** dans un noyau fusionné de taille de tuile $b = 128$ pour une longueur de séquence $n = 2{,}048$ ($T = 16$ lignes de tuiles), une fenêtre causale de largeur $w = 128$ parcourt $2T - 1 = 31$ tuiles. Combien de tuiles $128 \times 128$ le noyau parcourt-il si l'on réduit la fenêtre à $w = 32$ ?

<!--en:dacbd070-->
2. **Mise à l'échelle avec ReLU :** si l'on utilise $\phi(x) = \mathrm{relu}(x)$ dans l'attention linéaire et que l'on multiplie un vecteur de requête $\mathbf{q}_t$ par $\beta = 16$ (en supposant $\phi(\mathbf{q}_t)^\top \mathbf{z}_t > 0$), de combien changent les poids d'attention ?

<!--en:d80f2efd-->
3. **Développement de Taylor d'ordre 2 (Based) :** le développement $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h}) \approx 1 + \frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d_h}} + \frac{(\mathbf{q}^\top\mathbf{k})^2}{2d_h}$ se factorise en une application de caractéristiques de dimension $D = 1 + d_h + d_h^2$. Pour $d_h = 64$, quelle est la taille de l'état $\mathbf{S}_t \in \mathbb{R}^{D \times d_v}$ ($d_v = 64$), et à partir de quelle longueur de séquence $n$ un cache KV softmax la dépasse-t-il ?

<!--en:07dcea37-->
::: {.slide title="Vérification des acquis : tuiles, caches et noyaux linéaires (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:bc4d5998-->
1. **Toujours $31$ tuiles.** Comme un noyau n'ignore que les tuiles $128 \times 128$ entièrement vides, toute fenêtre $2 \le w \le 128$ franchit la frontière vers la tuile voisine de gauche et parcourt exactement les mêmes $2T - 1 = 31$ tuiles.

<!--en:31cbd9c5-->
2. **Aucun changement.** Comme $\mathrm{relu}(16x) = 16\,\mathrm{relu}(x)$ est positivement homogène de degré 1, le facteur $16$ se simplifie identiquement entre numérateur et dénominateur.

<!--en:356a13ac-->
3. **$D = 1 + 64 + 4{,}096 = 4{,}161$**, de sorte que $\mathbf{S}_t$ contient $4{,}161 \times 64$ flottants ($1.02\text{ MiB}$ en fp32), ce qui équivaut au cache KV softmax ($2 \times 64$ flottants par jeton) à **$n = 2{,}081$ jetons**.

<!--en:7da8e1ec-->
::: {.slide title="Résumé : attention fenêtrée et attention linéaire"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:51cbf751-->
| Concept / variante | Règle mathématique | Coût en temps et mémoire | Compromis clé / enseignement d'ingénierie |

<!--en:dd7faa32-->
| **Fenêtre glissante causale** | $j \le i$ et $i - j < w$ | $\Theta(nwd)$ FLOP, cache $O(wd)$ | $L$ couches atteignent $1 + L(w-1)$ jetons par relais multi-sauts |

<!--en:bd018e26-->
| **Hybride fenêtre + global** | $r$ couches fenêtrées pour $1$ couche globale | Fraction de cache $\to \dfrac{1}{r+1}$ pour $n \gg w$ | Préserve la récupération lointaine en 1 saut pour une fraction du cache KV |

<!--en:2a9e9fbf-->
| **Parcimonie par blocs tuilés** | Ignorer une tuile $b \times b$ ssi ses $b^2$ entrées valent `False` | Fenêtre $w=b$ : $2T-1$ tuiles contre $T(T+1)/2$ | Gain $> 30\times$ à $n=32\text{K}$ ; aligner $w$ et les documents sur la taille $b$ |

<!--en:b76af88d-->
| **Attention linéaire** | $\mathbf{o}_t^\top = \dfrac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}$ | $\Theta(n d_h d_v)$ FLOP, **état $O(d_h d_v)$** | L'associativité $(\phi(\mathbf{Q})\phi(\mathbf{K})^\top)\mathbf{V} = \phi(\mathbf{Q})(\phi(\mathbf{K})^\top\mathbf{V})$ élimine $n^2$ |

<!--en:1ed986e8-->
| **Forme linéaire par blocs** | Intra-bloc $c \times c$ + inter-blocs $\mathbf{Q}_p\mathbf{S}$ | $\Theta(nc d_h + n d_h d_v)$ FLOP | S'exécute sur Tensor Cores GPU sans stocker $n$ matrices d'état complètes |

<!--en:42af3a35-->
| **Capacité et concentration** | $\operatorname{rank}(\mathbf{S}_t) \le d_h$ ; $\beta$ s'annule pour $\mathrm{elu}+1$ | Stocke au plus $d_h$ clés orthogonales | Exige des portes d'oubli dépendant des données $\gamma_t$ et des couches softmax hybrides |
