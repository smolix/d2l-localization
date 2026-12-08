<!--en:21ed8922-->
# Le coût de l'attention

<!--en:16f930dc-->
Les modèles de langage à long contexte traitent des dizaines ou des centaines de milliers de jetons en une seule passe. Comme l'auto-attention dense évalue un score pour chaque paire de positions, tant son coût arithmétique que son empreinte mémoire naïve croissent de manière quadratique avec la longueur de séquence $n$. Pour $n = 8{,}192$, une seule tête évalue $6.7 \times 10^7$ paires requête-clé (256 MiB en float32).

<!--en:c0082157-->
Pendant plusieurs années, une mémoire en $O(n^2)$ a été largement considérée comme un coût inévitable de l'attention exacte. Puis :citet:`Rabe.Staats.2021` ont démontré, en s'appuyant sur l'algorithme de *softmax en ligne* (online softmax) proposé par :citet:`Milakov.Gimelshein.2018`, que l'attention exacte n'exige jamais de matérialiser la matrice de scores $n \times n$, et *FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` a transformé le softmax en ligne tuilé en un noyau GPU sensible aux entrées-sorties, à la fois plus rapide que l'attention naïve et linéaire en mémoire.

<!--en:48391ea4-->
Cette section dénombre les FLOP et la mémoire de l'attention dense, les évalue expérimentalement sur un GPU, établit le softmax en ligne par blocs et compare une implémentation par blocs ainsi que les noyaux FlashAttention fusionnés à la matérialisation matricielle naïve.

<!--en:7029e66f-->
## Temps et mémoire quadratiques

<!--en:6450278a-->
### Décompte des FLOP

<!--en:dfc24cb3-->
Pour une couche d'auto-attention multi-têtes de largeur $d$ comportant $H$ têtes de largeur $d_h = d/H$ sur $n$ jetons, le décompte de complexité multi-têtes (:numref:`sec_multihead-attention`) combiné au softmax ligne par ligne donne

<!--en:9cb0e42f-->
Le terme quadratique $4n^2 d$ ($2n^2 d_h$ pour $\mathbf{Q}\mathbf{K}^\top$ et $2n^2 d_h$ pour $\mathbf{A}\mathbf{V}$ sur l'ensemble des $H$ têtes) dépasse le terme linéaire de projection $8nd^2$ dès que $n > 2d$. Pour GPT-2 small ($d = 768$, $n =
1{,}024$), les projections dominent encore ; pour un modèle avec $d = 4{,}096$ à $n = 131{,}072$, on a $n / (2d) = 16$, de sorte que le calcul des scores et le mélange exigent $16\times$ plus de FLOP que les projections d'attention (et environ $5\times$ plus que le bloc transformeur complet une fois inclus le réseau à propagation avant du :numref:`chap_transformers`, ce qui déplace le seuil de croisement du bloc vers $n \approx 6d$).

<!--en:48a706c9-->
### Décompte de la mémoire

<!--en:edae7f4e-->
Sur les longs contextes, la mémoire devient souvent le goulot d'étranglement avant le calcul arithmétique. Une implémentation naïve matérialise à la fois la matrice de scores $n \times n$ et sa matrice de poids softmax $n \times n$, consommant $8n^2$ octets par tête et par séquence en float32 (contre $O(nd)$ pour les projections). Pour une tête de largeur $d_h = 64$ à $n = 8{,}192$, $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ n'occupent ensemble que 6 MiB tandis que les deux tampons $n \times n$ consomment 512 MiB ; à $n =
131{,}072$, une seule matrice d'attention en float32 exigerait 64 GiB. Lors de l'entraînement, sauvegarder les poids d'attention sur l'ensemble des 12 couches et des 12 têtes de GPT-2 small à $n = 8{,}192$ nécessiterait $144 \times 256\textrm{ MiB} = 36\textrm{
GiB}$ par séquence.

<!--en:d44239df-->
Nous vérifions l'empreinte mémoire temporaire de $8n^2$ octets sur une tête float32 ($d_h = 64$) à l'aide de `d2l.peak_memory` (:numref:`sec_use_gpu`) :

<!--en:2eb22e82-->
L'évaluation de `d2l.peak_memory(attention, Q, Q, Q)` pour les longueurs de séquence $n \in \{2048, 4096, 8192, 16384\}$ confirme que chaque doublement de $n$ quadruple l'allocation mémoire temporaire, exactement en accord avec $8n^2$ octets :

<!--en:5a6686fd-->
### Mesure du temps d'exécution

<!--en:ade9406e-->
Le chronométrage de la même passe avant avec `d2l.Benchmark` (:numref:`sec_use_gpu`) confirme la croissance quadratique du temps d'exécution dès que $n$ est assez grand pour amortir la latence de lancement des noyaux ($n \ge 8{,}192$) :

<!--en:046ed865-->
## Attention exacte sans matérialiser la matrice

<!--en:58795325-->
### Softmax en ligne par blocs

<!--en:9e4ecd91-->
À première vue, le dénominateur du softmax $\sum_{j'} \exp(a_{j'})$ et le maximum par ligne $\max_{j'} a_{j'}$ assurant la stabilité numérique (:numref:`subsec_softmax-implementation-revisited`) semblent exiger les $n$ scores avant qu'aucune valeur puisse être pondérée. Le *softmax en ligne* :cite:`Milakov.Gimelshein.2018` évite cette contrainte en deux passes en traitant les clés par blocs de taille $c$ et en tenant à jour trois statistiques courantes par requête : le score maximal courant $m$, la somme courante du dénominateur $s =
\sum_j e^{a_j - m}$ et l'accumulateur de sortie non normalisé $\mathbf{o} =
\sum_j e^{a_j - m} \mathbf{v}_j$.

<!--en:020f3bc1-->
Lorsqu'un nouveau bloc de scores $\{a_j\}$ et de valeurs $\{\mathbf{v}_j\}$ arrive, la mise à jour du maximum courant vers $m' = \max(m, \max_j a_j)$ impose de remettre à l'échelle la somme $s$ et la sortie $\mathbf{o}$ accumulées jusque-là d'un facteur $e^{m - m'}$ :

<!--en:fad3f39b-->
Par exemple, si le bloc 1 a pour scores $(1, 3)$, alors $m = 3$ et $s = e^{-2} +
e^0 \approx 1.135$. Si le bloc 2 a pour scores $(5, 2)$, le nouveau maximum vaut $m' =
5$ ; la somme du bloc 1 est donc multipliée par $e^{3 - 5} = e^{-2}$ puis augmentée de $e^{5 - 5} + e^{2 - 5}$, ce qui donne $s' = e^{-4} + e^{-2} + e^0 + e^{-3}
\approx 1.203$, résultat identique au dénominateur du softmax standard calculé en connaissant d'avance le maximum global $5$. Après le dernier bloc, $\mathbf{o} / s$ est égal à $\mathrm{softmax}(\mathbf{a})\mathbf{V}$ aux erreurs d'arrondi en virgule flottante près, tout en ne conservant en mémoire qu'une seule bande de scores $n \times c$ à la fois (:numref:`fig_online-softmax`, :cite:`Rabe.Staats.2021`).

<!--en:0bf51322-->
![Le softmax en ligne traite la matrice de scores un bloc de clés à la fois. Parmi les scores, seule la bande courante $n \times c$ réside en mémoire, à côté des maximums, sommes et sorties courants $\mathbf{m}, \mathbf{s}, \mathbf{O}$ de toutes les requêtes ; la matrice complète $n \times n$ n'est jamais stockée.](../img/mdl-attention-online-softmax.svg)

<!--en:c31639d0-->
### Une implémentation par blocs

<!--en:9d2dadf5-->
Nous comparons `causal_attention` sur matrice complète à `chunked_attention`, qui parcourt des blocs clé-valeur de largeur `chunk_size=512` à l'aide de l':eqref:`eq_online-softmax` (en initialisant $m$ et en masquant les positions futures avec `finfo(dtype).min` afin d'éviter $-\infty - (-\infty) = \mathrm{NaN}$ lorsqu'un bloc entier est masqué causalement ; voir l'exercice :exref:`ex_attention-at-scale-running-maximum`d).

<!--en:06220664-->
`chunked_attention` coïncide avec `causal_attention` à la précision float32 ($\sim
10^{-6}$) tout en réduisant le pic mémoire de $O(n^2)$ à $O(nc)$ :

<!--en:2275195b-->
La comparaison de `d2l.peak_memory` pour $n \in \{2048, 4096, 8192, 16384\}$ vérifie que `chunked_attention` remplace la courbe mémoire quadratique en $O(n^2)$ de `causal_attention` par une croissance linéaire en $O(nc)$ :

<!--en:764ff8bd-->
### Trafic mémoire et noyaux fusionnés

<!--en:d72194f6-->
Les unités de calcul d'un GPU exécutent l'arithmétique matricielle plusieurs ordres de grandeur plus vite que sa mémoire externe au processeur ne peut transférer les données (par exemple, sur une RTX 4090, $\sim 165$ TFLOP/s en float16 contre $\sim 1$ TB/s de bande passante mémoire ; voir le :numref:`chap_performance`). Les cartes de centre de données réalisent cette mémoire en mémoire à grande bande passante (HBM) et la RTX 4090 en GDDR6X. Nous suivons l'article FlashAttention et désignons par HBM la mémoire de l'accélérateur dans les deux cas. L'attention naïve est *limitée par la bande passante mémoire* : elle écrit la matrice de scores $n \times n$ en HBM, la relit pour le softmax, écrit les poids $n \times n$ en HBM et les relit encore pour multiplier par $\mathbf{V}$, déplaçant ainsi $4n^2$ flottants à travers la HBM avec une faible intensité arithmétique (exercices :exref:`ex_attention-at-scale-arithmetic-intensity` et :exref:`ex_attention-at-scale-tiled-traffic`). Comme une boucle Python telle que `chunked_attention` lance toujours des noyaux GPU distincts qui lisent et écrivent chaque bande $n \times c$ en HBM, elle réduit l'allocation mémoire maximale sans réduire le trafic total vers la HBM.

<!--en:ed6b492c-->
*FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` opère un *tuilage* (tiling) à la fois sur les requêtes et sur les clés de sorte que chaque bloc de scores et ses statistiques courantes $(m, s, \mathbf{o})$ résident entièrement dans la mémoire SRAM rapide sur puce tout au long de la boucle, sans jamais toucher la HBM. Pour la passe arrière, au lieu de sauvegarder $n \times n$ poids d'attention, la passe avant ne stocke que le log-normalisateur scalaire $\ell = m + \log s$ par requête (mémoire en $O(n)$) et recalcule les tuiles de scores sur puce lors de la rétropropagation.

<!--en:2713da21-->
Nous évaluons le noyau FlashAttention fusionné fourni par le framework face à `causal_attention` sur $B = 2$ séquences, $H = 8$ têtes, $d_h = 64$ et $n = 8{,}192$ en float16. L'ajout d'une exécution fusionnée non masquée permet de séparer l'accélération liée à la réduction du trafic HBM en $O(n^2)$ du gain d'environ $\sim 1.5\times$ obtenu en ignorant les tuiles causales triangulaires supérieures :

<!--en:65dda751-->
Le noyau fusionné est `F.scaled_dot_product_attention`.

<!--en:2eb60036-->
Le noyau fusionné est `jax.nn.dot_product_attention` avec `implementation='cudnn'`.

<!--en:68692f2e-->
Le noyau fusionné ramène la mémoire temporaire d'environ $\sim 4$ GiB ($16 \cdot 4n^2$ octets) à un petit multiple de la sortie de 16 MiB et s'exécute plusieurs fois plus vite, près du débit matriciel crête du GPU. Même avec des noyaux fusionnés, toutefois, l'attention exacte effectue toujours $\Theta(n^2 d)$ opérations arithmétiques ; atteindre une complexité temporelle linéaire impose de modifier le mécanisme d'attention lui-même (:numref:`sec_windowed-linear-attention`).

<!--en:30ac03ff-->
## Résumé

<!--en:4277568f-->
L'auto-attention dense exige $8nd^2 + 4n^2d$ FLOP par couche, de sorte que son travail quadratique de calcul des scores et de mélange dépasse les projections linéaires dès que $n > 2d$. Pire encore, matérialiser les matrices $n \times n$ de scores et de poids alloue $8n^2$ octets par tête en float32 et rend l'attention naïve limitée par la bande passante mémoire sur les GPU modernes. Le softmax en ligne élimine ces deux tampons $n \times n$ sans approximation en traitant les clés par blocs et en tenant à jour un maximum courant $m$, un normalisateur $s$ et un accumulateur de valeurs $\mathbf{o}$ dont les sommes partielles sont remises à l'échelle par $e^{m - m'}$ chaque fois que $m$ augmente. FlashAttention fusionne cette récurrence tuilée au sein de la mémoire SRAM rapide sur puce, réduisant la mémoire externe à $O(n)$ et procurant des accélérations d'exécution de plusieurs facteurs tout en préservant l'attention exacte et son décompte arithmétique en $\Theta(n^2 d)$.

<!--en:2294243a-->
## Exercices

<!--en:bb716442-->
1. **Softmax en ligne à la main.** Une requête rencontre quatre clés réparties en deux blocs de deux. Ses scores valent $(0, 2)$ dans le premier bloc et $(1, 3)$ dans le second, et les valeurs sont les nombres $1, 2$ dans le premier bloc et $3, 4$ dans le second.
    1. Appliquez l':eqref:`eq_online-softmax` bloc par bloc en partant de $m = -\infty$, $s = 0$ et $o = 0$. Notez $m$, $s$ et $o$ après chaque bloc, puis divisez pour obtenir la sortie.
    1. Calculez directement les quatre poids du softmax et vérifiez qu'ils donnent la même sortie.
    1. Après le dernier bloc, formez $\ell = m + \log s$ et recalculez chacun des quatre poids sous la forme $e^{a_j - \ell}$ à partir de son seul score. Vérifiez qu'ils coïncident avec les poids de la question précédente et que leur somme vaut un, puis expliquez pourquoi la passe arrière d'un noyau fusionné peut conserver $\ell$ au lieu de $m$ et $s$.

<!--en:c6f562c4-->
1. [code] **Le maximum courant.** Supprimez le maximum courant de `chunked_attention`, de sorte que l'état accumule simplement les sommes de $e^{a_j}$. Exécutez la fonction obtenue avec $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ ainsi que l'état $s$, $\mathbf{O}$ en float16, sur des requêtes multipliées par un facteur $10$.
    1. Avant l'exécution, calculez le plus grand exposant $x$ pour lequel $e^x$ reste fini en float16, et estimez la fraction des scores mis à l'échelle qui le dépassent lorsque des requêtes et des clés de largeur $64$ ont des coefficients indépendants suivant une loi normale centrée réduite.
    1. Exécutez la fonction modifiée et indiquez à quelle opération apparaît la première valeur infinie ou indéfinie.
    1. Expliquez pourquoi le maintien de $m$ majore chaque exposant par zéro. Un terme $e^{a_j - m'}$ inférieur au plus petit nombre float16 strictement positif s'arrondit à zéro. Majorez la contribution totale de tels termes à $s$, relativement au terme associé au plus grand score, pour une ligne de $n$ clés.
    1. `chunked_attention` initialise $m$ avec la valeur finie la plus négative du type de données et masque les scores avec cette même valeur. Prenez $n = 2c$ pour des blocs de $c$ clés et faites parcourir à la boucle les deux blocs de clés dans l'ordre inverse, de sorte que chaque score du premier bloc visité soit masqué pour une requête située dans le premier bloc. Suivez l'évolution de $m$, $s$ et $\mathbf{O}$ pour cette requête au fil des deux itérations et montrez que la sortie finale demeure exacte.
   :exlabel:`ex_attention-at-scale-running-maximum`

<!--en:e5f155a7-->
1. **Fusion d'états partiels.** Fixez une requête associée aux scores $a_j$ et aux valeurs $\mathbf{v}_j$. Pour un ensemble $B$ de clés, appelez état partiel de $B$ le triplet $(m_B, s_B,
   \mathbf{o}_B)$ produit par l':eqref:`eq_online-softmax` à partir des seules clés de $B$, de sorte que $\mathbf{o}_B / s_B$ soit la sortie d'attention restreinte à $B$.
    1. Établissez l'état partiel de $B \cup B'$ pour deux ensembles disjoints $B$ et $B'$ à partir de leurs deux états partiels, et montrez que l':eqref:`eq_online-softmax` correspond au cas particulier où $B'$ est un seul bloc.
    1. Montrez que cette fusion est associative et commutative. Déduisez-en que les blocs de clés peuvent être traités dans n'importe quel ordre, ou en parallèle puis fusionnés selon un arbre de profondeur $\lceil \log_2 (n/c) \rceil$ pour des blocs de $c$ clés, et expliquez pourquoi cette propriété est importante lorsqu'une unique requête interroge un long cache lors de la génération.
    1. Remplacez le couple $(m_B, s_B)$ par l'unique nombre $\ell_B = m_B +
       \log s_B$ et le triplet par $(\ell_B, \bar{\mathbf{o}}_B)$ avec $\bar{\mathbf{o}}_B = \mathbf{o}_B / s_B$. Exprimez les quantités fusionnées $\ell$ et $\bar{\mathbf{o}}$ en fonction de ces variables, et montrez que $\bar{\mathbf{o}}$ est une combinaison convexe de $\bar{\mathbf{o}}_B$ et $\bar{\mathbf{o}}_{B'}$ dont les poids ne dépendent que de $\ell_B$ et $\ell_{B'}$.

<!--en:98279925-->
1. **Intensité arithmétique de l'attention.** Considérez une tête comportant $n$ requêtes et clés de largeur $d_h$ ainsi que des valeurs de largeur $d_v$. Ses deux produits matriciels, $\mathbf{Q}\mathbf{K}^\top$ et le produit des poids par $\mathbf{V}$, coûtent $2n^2 d_h$ et $2n^2 d_v$ opérations en virgule flottante, tandis que le softmax coûte quelques opérations par score.
    1. Supposez que la matrice de scores soit écrite une fois en mémoire puis lue une fois par le softmax, dont la sortie est écrite une fois puis lue une fois par le produit avec les valeurs, le tout en simple précision. Comptez les octets déplacés par ces quatre passes, ainsi que par la lecture de $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ et l'écriture de la sortie.
    1. En négligeant l'arithmétique du softmax, formez le rapport du nombre d'opérations au nombre d'octets et faites tendre $n \to \infty$ à $d_h$ et $d_v$ fixés. Montrez que la limite vaut $(d_h + d_v)/8$, et indiquez comment la prise en compte de l'arithmétique du softmax la modifie.
    1. Reprenez le calcul de cette limite lorsque les entrées et les scores sont stockés dans un format sur 16 bits. Relevez le débit 16 bits et la bande passante mémoire d'un H100 ou d'un B200 dans le :numref:`tab_gpu_specs`, calculez le rapport d'opérations par octet et déterminez si l'attention avec $d_h = d_v = 64$ y est limitée par le calcul arithmétique ou par le trafic mémoire.
   :exlabel:`ex_attention-at-scale-arithmetic-intensity`

<!--en:54636535-->
1. **Trafic d'un ordonnancement tuilé.** ● D'après l'exercice :exref:`ex_attention-at-scale-arithmetic-intensity`a, la couche naïve déplace $4n^2$ flottants depuis et vers la mémoire principale au-delà des termes linéaires en $n$, puisque la matrice de scores et la matrice de poids sont chacune écrites une fois et lues une fois. Négligez tout trafic linéaire en $n$.
    1. Supposez que `chunked_attention` exécute une opération à la fois, chacune lisant ses entrées depuis la mémoire principale et y réécrivant sa sortie. Comptez, en fonction de $n$, $c$ et $d_h$, les flottants déplacés pour les bandes de scores, les flottants déplacés pour $\mathbf{Q}$ et l'accumulateur $\mathbf{O}$, ainsi que le nombre d'opérations lancées. Lesquelles de ces quantités le découpage en blocs réduit-il par rapport à la couche naïve ?
    1. Un noyau fusionné conserve au contraire une tuile de $b$ requêtes, leur accumulateur de sortie, ainsi qu'une tuile de $b$ clés et une tuile de $b$ valeurs dans une mémoire rapide de $M$ flottants, de sorte que $4bd_h \leq M$ ; les scores d'une tuile ainsi que les variables courantes $m$ et $s$ restent également en mémoire rapide. Il charge chaque tuile de requêtes une seule fois, fait défiler devant elle toutes les tuiles de clés et de valeurs, et écrit chaque tuile de sortie une seule fois. Montrez que son trafic au-delà des termes linéaires est de $2n^2 d_h / b$ flottants et que la plus grande tuile admissible donne $\Theta(n^2 d_h^2 / M)$, soit la borne établie par :citet:`Dao.Fu.Ermon.ea.2022` pour FlashAttention.
    1. Calculez le rapport du trafic fusionné au trafic naïf pour $d_h \in \{64, 128, 256\}$ avec $M = 2^{16}$, et précisez comment la largeur de tête limite le gain apporté par le tuilage.
   :exlabel:`ex_attention-at-scale-tiled-traffic`

<!--en:57c95bb8-->
[Discussions](https://d2l.discourse.group/t/36772)

<!--en:68620334-->
Passage à l'échelle de l'attention : bande passante mémoire, softmax en ligne et FlashAttention<br>**croissance quadratique des FLOP et de la mémoire · intensité arithmétique · softmax en ligne par blocs · tuilage en SRAM · FlashAttention**

<!--en:c754923b-->
::: {.slide title="Pourquoi l'attention à long contexte se heurte à un mur mémoire"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:bcbffd69-->
- **Empreinte temporaire quadratique ($8n^2$ octets/tête en FP32) :** matérialiser les matrices $n \times n$ de scores et de poids softmax consomme $8\text{ MiB}$ à $n = 1{,}024$, $512\text{ MiB}$ à $n = 8{,}192$ et **$128\text{ GiB}$ par tête** à $n = 131{,}072$.

<!--en:c300a3a8-->
- **Facteur multiplicatif à l'entraînement :** sauvegarder les poids sur les $144$ têtes de GPT-2 small à $n = 8{,}192$ exige $36\text{ GiB}$ par séquence.

<!--en:f28faad3-->
- **L'avancée décisive :** le softmax en ligne (Milakov et Gimelshein, 2018 ; Rabe et Staats, 2021) et **FlashAttention** (Dao et al., 2022) calculent l'attention *exacte* en **mémoire $O(n)$**.

<!--en:b965d9fe-->
::: {.slide title="Compter les FLOP : quand les scores dépassent les projections"}

<!--en:a6091560-->
[Passage à l'échelle arithmétique]{.kicker}

<!--en:2c16ea03-->
- **Décomposition des FLOP par couche :**
  $$\textrm{FLOPs} = 8 n d^2 + 4 n^2 d + O(H n^2)$$

<!--en:117c16eb-->
- **Rapport de croisement :** diviser le travail quadratique de score et de mélange ($4n^2d$) par le travail linéaire de projection ($8nd^2$) donne $n / (2d)$.

<!--en:d13ad3d5-->
- **Contextes courts ou longs :** à $d = 768, n = 1{,}024$, les projections dominent ($n/2d = 0.67$) ; à $d = 4{,}096, n = 131{,}072$, le calcul des scores et le mélange coûtent **$16\times$** plus de FLOP que toutes les projections réunies.

<!--en:09b52f6b-->
::: {.slide title="Compter la mémoire : l'empreinte temporaire de 8n² octets"}

<!--en:4c20aac5-->
[Allocation mémoire]{.kicker}

<!--en:743f1884-->
Pourquoi l'attention naïve alloue-t-elle $8n^2$ octets de mémoire temporaire par tête en `float32` ?

<!--en:ae373635-->
- **Deux matérialisations $n \times n$ :** `scores = Q @ K.T / sqrt(d_h)` alloue $4n^2$ octets, et `softmax(scores)` alloue un second tampon de $4n^2$ octets pour les poids avant la multiplication par `V`.

<!--en:14e5ccac-->
- **Des entrées minuscules en comparaison :** à $n = 8{,}192, d_h = 64$, les tenseurs d'entrée $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ n'occupent que $3 \times 8{,}192 \times 64 \times 4\text{ B} = 6\text{ MiB}$, tandis que les deux tampons $n \times n$ consomment **$512\text{ MiB}$** ($85\times$ plus).

<!--en:fc378388-->
::: {.slide title="Mesurer la mémoire et le temps quadratiques sur GPU"}

<!--en:05c5a477-->
[Bancs d'essai empiriques]{.kicker}

<!--en:25e85e8e-->
La mesure du pic de mémoire temporaire (`d2l.peak_memory`) et du temps réel d'exécution (`d2l.Benchmark`) sur une tête `float32` ($d_h = 64$) confirme l'empreinte exacte de $8n^2$ octets et un saut temporel de $4\times$ à chaque doublement de $n$ dès que $n \ge 8{,}192$ :

<!--en:8f6533fb-->
::: {.slide title="Pourquoi le softmax naïf semble exiger deux passes"}

<!--en:04fd6f49-->
[Le goulot d'étranglement à deux passes]{.kicker}

<!--en:28225dbf-->
- **Deux statistiques globales requises :** le softmax stable standard exige le maximum global de la ligne $m = \max_j a_j$ et le dénominateur $s = \sum_j \exp(a_j - m)$ avant de pondérer toute valeur $\mathbf{v}_j$.

<!--en:6042461a-->
- **Pourquoi conserver $m$ ?** Sans soustraire $m$, $\exp(a_j)$ dépasse la capacité de `float16` au-delà de $a_j \approx 11.09$ et celle de `float32` au-delà de $a_j \approx 88.7$.

<!--en:51bfce1e-->
- **L'idée du calcul en ligne :** traiter les clés par blocs et *remettre à l'échelle* les sommes courantes chaque fois qu'un nouveau bloc contient un maximum supérieur $m' > m$.

<!--en:61aea113-->
::: {.slide title="Établir le softmax en ligne par blocs"}

<!--en:3fefa837-->
[Récurrence du softmax en ligne]{.kicker}

<!--en:1080ebdb-->
- **Trois statistiques courantes par requête :** le maximum courant $m$, la somme non normalisée $s = \sum_j e^{a_j - m}$ et la sortie non normalisée $\mathbf{o} = \sum_j e^{a_j - m}\mathbf{v}_j$.

<!--en:fd64fed4-->
- **Règle de mise à jour par bloc :**
  $$m' = \max\!\big(m, \max_j a_j\big), \quad s' = s\,e^{m - m'} + \sum_j e^{a_j - m'}$$
  $$\mathbf{o}' = \mathbf{o}\,e^{m - m'} + \sum_j e^{a_j - m'}\mathbf{v}_j$$

<!--en:3c47feb3-->
- **Sortie exacte :** après tous les blocs, $\mathbf{o} / s = \mathrm{softmax}(\mathbf{a})\mathbf{V}$.

<!--en:93cef56d-->
::: {.slide title="Exemple détaillé : softmax en ligne sur deux blocs"}

<!--en:2d3436d4-->
[Suivi numérique pas à pas]{.kicker}

<!--en:01f5d34b-->
- **Bloc 1 (scores $1, 3$) :** fixe $m_1 = 3$ et $s_1 = e^{-2} + e^0 \approx 1.1353$.

<!--en:e9ce6919-->
- **Bloc 2 (scores $5, 2$) :** met à jour le maximum à $m_2 = \max(3, 5) = 5$, multiplie $s_1$ par $e^{3-5} = e^{-2}$ et ajoute $e^0 + e^{-3}$ pour obtenir $s_2 \approx 1.2034$.

<!--en:cc2c9131-->
- **Associatif et commutatif :** traiter le bloc 2 avant le bloc 1 maintient $m = 5$ ($e^{m-m'} = 1$) et produit exactement la même somme $1.2034$.

<!--en:2e6d6ac2-->
::: {.slide title="Visualiser la mémoire par bandes du softmax en ligne"}

<!--en:3e8c1625-->
[Mémoire de travail linéaire]{.kicker}

<!--en:484eb9dd-->
- **Une bande à la fois :** au lieu de matérialiser la matrice de scores $n \times n$, seule une bande de scores $n \times c$ est conservée pour le bloc courant de $c$ clés.

<!--en:928ee460-->
- **État courant des requêtes :** à côté de la bande sont stockés $\mathbf{m} \in \mathbb{R}^{n \times 1}$, $\mathbf{s} \in \mathbb{R}^{n \times 1}$ et $\mathbf{O} \in \mathbb{R}^{n \times d_v}$ ($O(n d_v)$ flottants au total).

<!--en:3b03e140-->
- **Réduction mémoire :** le pic mémoire des scores chute de $O(n^2)$ à $O(nc)$, soit une croissance **linéaire en $n$** à taille de bloc $c$ fixée.

<!--en:aa244c06-->
![Le softmax en ligne fait glisser une bande n × c sur les blocs de clés tout en mettant à jour m, s et O.](../img/mdl-attention-online-softmax.svg){.nostretch width=100%}

<!--en:4bd9c37f-->
::: {.slide title="Implémenter l'attention causale par blocs"}

<!--en:a4fbb6b9-->
[Implémentation en code]{.kicker}

<!--en:4a8689ba-->
La fonction de référence `causal_attention` matérialise la matrice complète de scores $n \times n$ ; c'est la base de comparaison que tout noyau plus rapide doit reproduire :

<!--en:0fd25624-->
::: {.slide title="Implémenter l'attention causale par blocs (suite)"}

<!--en:a4fbb6b9-2-->
[Implémentation en code]{.kicker}

<!--en:f976b9ab-->
Le masquage par `finfo(dtype).min`, et non par $-\infty$, préserve les blocs entièrement masqués de l'indétermination $-\infty - (-\infty) = \mathrm{NaN}$ :

<!--en:aead7d3a-->
::: {.slide title="Vérifier l'exactitude et la croissance linéaire de la mémoire"}

<!--en:478ce0c3-->
[Comparaison par blocs et matrice complète]{.kicker}

<!--en:261bbdbb-->
- **Exactitude à la précision machine :** à $n = 2{,}048, d_h = 64$, `chunked_attention` coïncide avec `causal_attention` à $\sim 10^{-7}$ près (arrondi `float32`) :

<!--en:78fb2402-->
- **Mémoire quadratique $\to$ linéaire :** à $n = 16{,}384$, l'attention sur matrice complète consomme $2{,}048\text{--}2{,}308\text{ MiB}$ ($>2\text{ GiB}$), tandis que `chunked_attention` ($c = 512$) utilise $\approx 36\text{--}132\text{ MiB}$ ($>17\times$ moins).

<!--en:dd7ffd54-->
::: {.slide title="Le goulot d'étranglement matériel : HBM du GPU face à la SRAM sur puce"}

<!--en:8b98d8a8-->
[Hiérarchie mémoire du GPU]{.kicker}

<!--en:f8d7fed5-->
- **Tensor Cores face à la HBM :** un GPU exécute $\sim 165$ à $1{,}000\text{ TFLOP/s}$ en arithmétique matricielle 16 bits, tandis que la mémoire externe ne transfère que $\sim 1.0\text{ TB/s}$ (GDDR6X, RTX 4090) à $3.35\text{ TB/s}$ (HBM, H100), soit $\sim 164$ FLOP par octet transféré sur la RTX 4090. Le terme HBM désigne ici les deux types.

<!--en:c858d87b-->
- **SRAM sur puce (dizaines de $\text{TB/s}$) :** les registres et la mémoire L1 ou partagée sont d'un ordre de grandeur plus rapides que la mémoire externe, mais ne contiennent au total qu'environ $\sim 0.1\text{ GB}$.

<!--en:f69776af-->
- **Pourquoi le découpage en Python reste lent :** lancer des noyaux séparés lit et écrit chaque bande $n \times c$ dans la HBM lente.

<!--en:2cffb5e2-->
::: {.slide title="Intensité arithmétique de l'attention naïve"}

<!--en:7a3f7d8a-->
[Analyse du modèle roofline]{.kicker}

<!--en:2ed823a4-->
- **Quatre passes HBM sur $n^2$ flottants :** l'attention naïve écrit $\mathbf{S}$ en HBM, relit $\mathbf{S}$ pour le softmax, écrit $\mathbf{A}$ en HBM et relit $\mathbf{A}$ pour multiplier par $\mathbf{V}$.

<!--en:4b5e2b29-->
- **Faible intensité arithmétique :**
  $$\textrm{Intensity} \;\xrightarrow{n \to \infty}\; \frac{d_h + d_v}{4}\;\textrm{FLOPs/byte (fp16)}$$

<!--en:89f5080f-->
- **Régime limité par la mémoire :** pour $d_h = d_v = 64$ en FP16, l'intensité n'est que de $32\text{ FLOPs/byte}$, bien en deçà du point de crête de $\sim 164\text{ FLOPs/byte}$ de la RTX 4090.

<!--en:35fa42c4-->
::: {.slide title="FlashAttention : tuiler les requêtes et les clés en SRAM"}

<!--en:fbf0f657-->
[Fusion de noyaux sensible aux entrées-sorties]{.kicker}

<!--en:fb37b88c-->
- **Zéro trafic HBM pour les scores :** FlashAttention charge une tuile de requêtes $\mathbf{Q}_i$ et $(m_i, s_i, \mathbf{O}_i)$ dans la SRAM sur puce, fait défiler les tuiles $(\mathbf{K}_j, \mathbf{V}_j)$ depuis la HBM et n'écrit $\mathbf{O}_i / s_i$ en HBM qu'une seule fois.

<!--en:60b5f14f-->
- **Borne sur le trafic HBM :** choisir une taille maximale de tuile $b \propto M / d_h$ réduit le trafic HBM quadratique de $4n^2$ à $\Theta(n^2 d_h^2 / M)$ flottants.

<!--en:38412659-->
- **Recalcul arrière en $O(n)$ :** sauvegarde uniquement $\ell_i = m_i + \log s_i$ ($1$ flottant par requête) et recalcule $\alpha_{ij} = \exp(a_{ij} - \ell_i)$ sur puce lors de la rétropropagation.

<!--en:e59d5454-->
::: {.slide title="Évaluer FlashAttention fusionné face à l'attention naïve" except="jax"}

<!--en:9e2a9d20-->
[Code et accélération en temps réel]{.kicker}

<!--en:4bd9411a-->
Comparaison de `causal_attention` au noyau FlashAttention fusionné du framework sur $B = 2$ séquences, $H = 8$ têtes, $d_h = 64$ et $n = 8{,}192$ en `float16` :

<!--en:28347c77-->
::: {.slide title="Évaluer FlashAttention fusionné face à l'attention naïve" only="jax"}

<!--en:9e2a9d20-2-->
[Code et accélération en temps réel]{.kicker}

<!--en:5d907989-->
Comparaison de `causal_attention` au noyau FlashAttention fusionné du framework. Le noyau cuDNN fusionné attend l'ordre (lot, longueur, têtes, largeur), de sorte que l'enveloppe permute les axes à l'entrée et à la sortie :

<!--en:d293a506-->
::: {.slide title="Évaluer FlashAttention fusionné face à l'attention naïve (suite)" only="jax"}

<!--en:9e2a9d20-3-->
[Code et accélération en temps réel]{.kicker}

<!--en:3bba3560-->
Chronométrage des trois variantes sur $B = 2$ séquences, $H = 8$ têtes, $d_h = 64$ et $n = 8{,}192$ en `float16` :

<!--en:e2db3b81-->
::: {.slide title="Analyser l'accélération du noyau fusionné et le saut causal"}

<!--en:68dd96c9-->
[Analyse du banc d'essai]{.kicker}

<!--en:19d334b2-->
La comparaison de `naive`, `fused` (causal) et `fused, no mask` isole deux sources distinctes d'accélération :

<!--en:6d83682e-->
- **1. Élimination du trafic HBM des scores (`naive` $\to$ `fused, no mask`) :** réduit le pic de mémoire temporaire de $\sim 4{,}096\text{ MiB}$ ($16 \times 4n^2$ octets) à un petit multiple du tenseur de sortie de $16\text{ MiB}$ (réduction mémoire $> 80\times$) et accélère l'exécution de plusieurs facteurs en opérant près du débit crête des Tensor Cores ($2.7 \times 10^{11}\text{ FLOPs}$).

<!--en:b50ce8b4-->
- **2. Saut des tuiles causales (`fused, no mask` $\to$ `fused`) :** comme un masque causal annule toutes les entrées au-dessus de la diagonale ($j > i$), un noyau tuilé ignore l'intégralité du triangle supérieur de tuiles vides sans les calculer.

<!--en:7a45ae72-->
- **Pourquoi le saut causal donne $\sim 1.5\times$ au lieu de $2\times$ :** les tuiles diagonales chevauchent $j = i$ et doivent appliquer un masquage élément par élément, et l'ordonnancement des blocs de fils sur des lignes causales de longueur variable induit un léger surcoût d'équilibrage de charge.

<!--en:25efbe7f-->
::: {.slide title="Ce que résolvent les noyaux fusionnés, et ce qui reste en O(n²)"}

<!--en:ad5ae2a9-->
[Perspective architecturale]{.kicker}

<!--en:a3855349-->
- **Ce que résout FlashAttention :** élimine les matrices HBM de scores et de poids en $\Theta(n^2)$, ramenant le pic de mémoire temporaire à $\Theta(n d_h)$ et le trafic HBM à $\Theta(n^2 d_h^2 / M)$.

<!--en:7eb39658-->
- **Ce qui reste en $\Theta(n^2)$ :** le total des FLOP arithmétiques croît toujours en $\Theta(n^2 d)$, et le cache KV autorégressif croît toujours en $O(n d)$, ce qui motive les **fenêtres glissantes** et l'**attention linéaire** (§{sec_windowed-linear-attention}).

<!--en:142a7c07-->
::: {.slide title="Vérification des acquis : softmax en ligne et trafic mémoire"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:e0943ca8-->
Réfléchir à ces trois questions système et algorithmiques :

<!--en:b7e59a4f-->
1. **Reconstruction arrière par log-somme-exp :** une fois que le dernier bloc du softmax en ligne a produit $(m, s, \mathbf{o})$, comment la passe arrière peut-elle retrouver le poids softmax exact $\alpha_j$ de la clé $j$ à partir de son score $a_j$ et de l'unique scalaire stocké $\ell = m + \log s$ ?

<!--en:a32b4380-->
2. **Dépassement en float16 sans maximum courant :** en `float16` (valeur finie maximale $65{,}504 \approx e^{11.09}$), que se passe-t-il si l'on accumule directement $\sum_j e^{a_j}$ sans soustraire le maximum courant $m$ lorsqu'un score mis à l'échelle atteint $a_j = 12$ ?

<!--en:c41e15d9-->
3. **Taille de tuile et largeur de tête :** d'après la borne de trafic HBM de FlashAttention $\Theta(n^2 d_h^2 / M)$ pour une SRAM sur puce de taille $M$, quel est l'effet d'un doublement de la largeur de tête de $d_h = 64$ à $d_h = 128$ (à largeur totale $d$ fixée) sur la taille maximale de tuile $b$ et sur le trafic HBM ?

<!--en:7d30ecd2-->
::: {.slide title="Vérification des acquis : softmax en ligne et trafic mémoire (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:152111f6-->
1. **$\alpha_j = \exp(a_j - \ell)$**, car $\exp(a_j - m - \log s) = \exp(a_j - m) / s = \alpha_j$, ce qui n'exige que $1$ flottant par requête au lieu de $(m, s)$ ou des $n$ poids.

<!--en:ac9cb8c1-->
2. **Dépassement immédiat vers `inf`**, suivi de `inf / inf = NaN` dans le normalisateur de sortie. Conserver $m$ garantit $a_j - m' \le 0$, de sorte que chaque exponentielle reste dans $(0, 1]$.

<!--en:d023f6f7-->
3. **La taille de tuile $b \le M / (4d_h)$ est divisée par deux**, ce qui impose deux fois plus de passes sur $\mathbf{K}, \mathbf{V}$ et multiplie par $4\times$ le trafic HBM quadratique par tête ; à largeur totale $d$ fixée, le nombre de têtes est divisé par deux, donc le trafic total double.

<!--en:9ef04be0-->
::: {.slide title="Résumé : le coût de calcul de l'attention"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:4f2a98da-->
- **Le mur HBM en $O(n^2)$ :** l'attention naïve alloue $8n^2$ octets par tête ($128\text{ GiB}$ à $n = 128\text{K}$) et est fortement limitée par la bande passante HBM.

<!--en:2d71fd16-->
- **Récurrence du softmax en ligne :** met à jour $(m, s, \mathbf{o})$ en une seule passe à la volée grâce au rééchelonnement par $e^{m - m'}$.

<!--en:c71d304e-->
- **Tuilage de FlashAttention :** fusionne $\mathbf{Q}\mathbf{K}^\top$, le softmax et $\mathbf{P}\mathbf{V}$ dans la SRAM sur puce en mémoire HBM $\Theta(n)$ tout en ignorant les tuiles causales triangulaires supérieures vides.
