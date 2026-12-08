<!--en:eff35701-->
# Fonctions de score d'attention et masquage

<!--en:79bcc1ee-->
À la :numref:`sec_attention-pooling`, les poids d'attention étaient déterminés par un noyau gaussien fixe portant sur la distance euclidienne dans l'espace d'entrée. Dans un modèle séquentiel, toutefois, la similarité doit être apprise : un verbe cherchant son sujet a besoin du mot qui joue ce rôle syntaxique, et non du plongement brut le plus proche. Transformer cette recherche pondérée en une couche de réseau entraînable soulève deux questions : quelle fonction de score $a(\mathbf{q}, \mathbf{k})$ la couche doit-elle calculer, et quelles paires requête-clé doivent être exclues de la recherche ?

<!--en:765f696d-->
Comme une tête lisant $n = 1{,}024$ jetons évalue $n^2 = 1{,}048{,}576$ paires requête-clé par séquence, le score doit être peu coûteux et s'adapter directement au matériel de multiplication matricielle. De plus, les paires invalides, telles que les jetons de *remplissage* (padding) dans un mini-lot de longueur variable ou les jetons futurs dans un modèle de langage autorégressif, doivent être annulées avant la normalisation.

<!--en:360b0c97-->
Cette section établit l'*attention par produit scalaire mis à l'échelle* ($\mathbf{q}^\top\mathbf{k}/\sqrt{d}$), explique comment le facteur $1/\sqrt{d}$ évite la saturation du softmax à l'initialisation, implémente le masquage booléen et la composition de masques, puis montre comment l'attention apprise retrouve des alignements de séquences à partir de la seule supervision sur les sorties.

<!--en:cc1a6ca7-->
## Attention par produit scalaire

<!--en:e084fc70-->
En développant l'opposé de la distance au carré du noyau gaussien de largeur de bande unité de la :numref:`sec_attention-pooling`, nous faisons apparaître un produit scalaire accompagné de deux normes au carré :

<!--en:2d46eee9-->
Comme $-\tfrac{1}{2}\|\mathbf{q}\|^2$ est constant sur toutes les clés $i$, la normalisation du softmax l'élimine. Si toutes les clés ont même norme, $-\tfrac{1}{2}\|\mathbf{k}_i\|^2$ s'élimine également. Supprimer ces deux termes de norme même lorsque les normes des clés varient donne le *score de produit scalaire* $\mathbf{q}^\top
\mathbf{k}_i$. Contrairement au noyau gaussien, qui pénalise les grandes valeurs de $\|\mathbf{k}_i\|$, le produit scalaire permet à la norme d'une clé de jouer le rôle d'un a priori multiplicatif : une clé plus longue attire un poids plus élevé de la part de toute requête alignée avec elle (exercice :exref:`ex_queries-keys-values-average-two-values`c).

<!--en:eedb06e3-->
Les premiers modèles neuronaux de traduction automatique utilisaient plutôt un MLP à une couche cachée appelé *attention additive* :cite:`Bahdanau.Cho.Bengio.2014` :

<!--en:8f9827da-->
avec des matrices apprises $\mathbf{W}_q \in \mathbb{R}^{r \times d_q}$ et $\mathbf{W}_k \in \mathbb{R}^{r \times d_k}$, ainsi qu'un vecteur de poids $\mathbf{w}_v \in \mathbb{R}^{r}$. Bien que les scores additif et par produit scalaire aient des nombres d'opérations asymptotiques comparables ($O(nmr)$ contre $O(nmd)$ pour $n$ requêtes et $m$ clés), l'attention additive doit matérialiser un tenseur $n \times m
\times r$ d'activations cachées et appliquer $\tanh$ élément par élément. L'attention par produit scalaire calcule l'ensemble des $n \times m$ scores en une seule multiplication matricielle $\mathbf{Q}\mathbf{K}^\top$. Un score bilinéaire est moins général qu'un MLP, mais cette perte est sans conséquence pratique lorsque les requêtes et les clés sont elles-mêmes issues de projections apprises $(\mathbf{W}_q \mathbf{q})^\top (\mathbf{W}_k \mathbf{k})$ (voir également l'exercice :exref:`ex_attention-scoring-additive-near-zero`).

<!--en:71931340-->
Il reste un facteur d'échelle crucial. Supposons que les coordonnées de $\mathbf{q},
\mathbf{k} \in \mathbb{R}^d$ soient des variables aléatoires indépendantes de moyenne $0$ et de variance $1$. Chaque terme $q_j k_j$ est alors de moyenne $0$ et de variance $1$, de sorte que la somme $\mathbf{q}^\top \mathbf{k}$ est de moyenne $0$ et de variance $d$ (soit un écart-type de $8$ pour $d = 64$). Afin d'empêcher les grands produits scalaires de pousser le softmax vers des zones de disparition du gradient lorsque $d$ est grand, :citet:`Vaswani.Shazeer.Parmar.ea.2017` divisent par $\sqrt{d}$ pour rétablir une variance unité, obtenant le score de *produit scalaire mis à l'échelle* :

<!--en:f42d7a71-->
Ici, $1/\sqrt{d}$ joue le rôle de la température inverse $1/\sigma^2$ de la :numref:`sec_attention-pooling`, calibrée automatiquement sur la largeur des vecteurs $d$. La normalisation par softmax fournit ensuite les poids d'attention

<!--en:1adb1c4c-->
et la sortie $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\, \mathbf{v}_i$.

<!--en:7bf4dd3f-->
### Un exemple détaillé

<!--en:5b1b13f5-->
Prenons $d = 4$ (de sorte que $1/\sqrt{d} = 1/2$) avec deux requêtes et trois paires clé-valeur :

<!--en:f0c0bafc-->
1. *Scores :* $\mathbf{q}_1$ a pour produits scalaires bruts $(4, 0, 0)$ avec les trois clés ; $\mathbf{q}_2$ a $(0, 2, 2)$.

<!--en:505fc8f6-->
2. *Mise à l'échelle :* la division par $\sqrt{4} = 2$ donne $(2, 0, 0)$ et $(0, 1, 1)$.

<!--en:fdae2e2b-->
3. *Softmax :* $\mathbf{q}_1$ attribue les poids $\big(e^2/(e^2 + 2),\, 1/(e^2 + 2),\, 1/(e^2 + 2)\big) \approx
   (0.787, 0.107, 0.107)$ ; $\mathbf{q}_2$ attribue $\big(1/(1 + 2e),\, e/(1 + 2e),\, e/(1 + 2e)\big) \approx
   (0.155, 0.422, 0.422)$.

<!--en:3b6ef542-->
4. *Somme pondérée :* $\mathbf{o}_1 = 0.787\,\mathbf{v}_1 + 0.107\,\mathbf{v}_2
   + 0.107\,\mathbf{v}_3 \approx (0.893, 0.213)$ et $\mathbf{o}_2 \approx
   (0.578, 0.845)$.

<!--en:916f53f1-->
Même une clé orthogonale reçoit un poids softmax non nul ($0.107$), et les clés ex æquo sur les coordonnées actives d'une requête ($\mathbf{k}_2$ et $\mathbf{k}_3$ sous $\mathbf{q}_2$) se partagent équitablement le poids restant. Omettre le facteur d'échelle $1/2$ concentrerait le poids de $\mathbf{q}_1$ sur $\mathbf{k}_1$ de $0.787$ à $e^4/(e^4 + 2) \approx 0.96$.

<!--en:7502f5a3-->
### Variance des scores et facteur $1/\sqrt{d}$

<!--en:31410242-->
Lorsqu'un score dépasse tous les autres d'une large marge, le vecteur de poids $\boldsymbol{\alpha}$ s'approche d'un vecteur one-hot et le softmax *sature*. La jacobienne de $\boldsymbol{\alpha} = \mathrm{softmax}(\mathbf{a})$,

<!--en:0e391e57-->
converge vers la matrice nulle lorsque $\boldsymbol{\alpha}$ devient one-hot (exercice :exref:`ex_attention-scoring-softmax-jacobian`). Dans une ligne saturée, les gradients rétropropagés par rapport aux scores s'annulent, ce qui empêche les clés non sélectionnées de gagner du poids au cours de l'entraînement.

<!--en:347a7a9e-->
Nous pouvons mesurer cet effet sur des requêtes aléatoires suivant une loi normale centrée réduite ($2{,}048$ requêtes portant chacune sur $64$ clés aléatoires) pour des dimensions $d \in
\{4, \ldots, 512\}$, en comparant les scores non mis à l'échelle aux scores multipliés par $1/\sqrt{d}$. Des poids uniformes sur $64$ clés ont une entropie de $\log 64 \approx
4.16$ nats, tandis qu'une distribution one-hot a une entropie de $0$.

<!--en:8c243bad-->
Faire varier la largeur de tête $d$ de $4$ à $512$ sur un axe logarithmique montre que l'attention par produit scalaire sans mise à l'échelle subit un effondrement rapide de l'entropie lorsque $d$ croît, tandis que le facteur $1/\sqrt{d}$ maintient l'entropie d'attention constante à toutes les largeurs :

<!--en:3ca69b1c-->
Le tableau ci-dessous présente l'entropie, le poids maximal moyen et la norme de Frobenius moyenne de la jacobienne du softmax pour cinq largeurs.

<!--en:72db801b-->
Avec la mise à l'échelle en $1/\sqrt{d}$, l'entropie reste proche de $\log 64 - \tfrac{1}{2}
\approx 3.66$ nats à toutes les largeurs (exercice :exref:`ex_attention-scoring-entropy-of-random-scores`), avec un poids maximal $\approx 0.11$ et une norme de la jacobienne $\approx 0.18$. Sans mise à l'échelle, l'écart-type des scores croît en $\sqrt{d}$ : dès $d = 512$, l'entropie s'effondre à $\approx 0.2$ nats, la clé dominante capte plus de $90\%$ du poids dès l'initialisation aléatoire et la norme de la jacobienne diminue de moitié. La mise à l'échelle par $1/\sqrt{d}$ découple la netteté initiale du softmax de la largeur de tête tout en laissant aux projections apprises la liberté d'affiner la concentration des poids pendant l'entraînement (une fois les requêtes et les clés alignées, les produits scalaires croissent en $O(d)$, ce qui motive l'échelle en $1/d$ de la paramétrisation à mise à jour maximale, :numref:`sec_scaling`). De nombreux modèles récents ne confient plus du tout la température aux projections : ils normalisent les requêtes et les clés à une norme unité et apprennent l'échelle des scores comme un paramètre séparé, selon une conception appelée *QK-norm* que nous retrouverons à la :numref:`sec_transformer-block`.

<!--en:a2344bb8-->
La mise à l'échelle stabilise la netteté vis-à-vis de la largeur $d$, mais pas vis-à-vis du nombre de clés $m$. Avec des scores de variance unité, l'entropie vaut environ $\log m -
\tfrac{1}{2}$, de sorte que les poids s'étalent sur environ $0.6\,m$ clés : une fraction fixe du contexte, quelle qu'en soit la longueur. Une recherche ponctuelle s'en trouve diluée de la même manière. Si la clé pertinente devance chacune des $m - 1$ autres clés d'un écart de score $g$, elle reçoit le poids $1/(1 + (m-1)e^{-g})$. Un écart de $g = 9$ donne environ $0.9$ parmi $1{,}000$ clés, mais moins de $0.1$ parmi $100{,}000$. Pour rester concentré, l'écart doit croître comme $\log m$. Un modèle entraîné à une longueur de contexte donnée porte donc une attention plus diffuse sur un contexte plus long, raison pour laquelle certains modèles augmentent l'échelle des scores avec la longueur du contexte (:numref:`sec_attention-further-reading`).

<!--en:c4d98b0a-->
## Masquage

<!--en:919f31c0-->
Deux situations courantes conduisent à exclure certaines paires requête-clé de l'attention :

<!--en:41702b19-->
1. **Remplissage :** lorsque des séquences de longueurs inégales sont complétées par des jetons `<blank>` pour former un mini-lot, aucune requête ne doit porter attention aux positions de remplissage.

<!--en:1ba4e8fa-->
2. **Causalité :** en modélisation de langage autorégressive, la requête à la position $t$ ne peut porter attention qu'aux clés situées aux positions $j \le t$.

<!--en:9e038af0-->
Ces deux contraintes sont représentées par un tenseur booléen de *masque* qui vaut `True` là où la requête $i$ est autorisée à porter attention à la clé $j$.

<!--en:f30dd2a1-->
### L'opération de softmax masqué

<!--en:f87fde03-->
Afin de conserver des tenseurs de formes denses, le *softmax masqué* remplace les scores exclus (`~mask`) par un grand nombre négatif avant d'appeler `softmax`. Le choix de cette valeur de remplacement exige de la prudence selon les formats en virgule flottante :

<!--en:441091d6-->
* Une constante codée en dur telle que $-10^6$ provoque un dépassement en float16 (dont la plus grande valeur finie en module vaut $65{,}504$).

<!--en:dad43285-->
* La valeur littérale $-\infty$ produit `NaN` dès qu'une ligne entière de requête est masquée, car le softmax numériquement stable soustrait le maximum de la ligne $-\infty$ et forme ainsi $-\infty - (-\infty) = \mathrm{NaN}$.

<!--en:d0d9c4e6-->
* Utiliser la valeur *finie* la plus négative du type de données du tenseur (`finfo(dtype).min`) ramène par soupassement les exponentielles exclues exactement à zéro en float16, bfloat16 et float32 sans produire de `NaN`. Pour toute ligne de requête dont toutes les clés sont masquées (`~mask.any(-1)`), `masked_softmax` met explicitement les poids correspondants à zéro.

<!--en:4991cabf-->
Comme `mask` doit seulement être compatible par diffusion (broadcasting) avec `X`, un masque de remplissage partagé par toutes les requêtes d'une même séquence peut être stocké avec la forme `(batch, 1, keys)`.

<!--en:774c6325-->
Sur un lot de deux séquences de scores nuls de longueur $4$, ayant pour longueurs valides $2$ et $3$, `masked_softmax` répartit le poids uniformément sur le préfixe valide de chaque ligne :

<!--en:7e834401-->
### Masquage causal

<!--en:a39c5cd9-->
Un masque causal autorise la requête $i$ à porter attention à la clé $j$ uniquement si $j \le i$, formant une matrice triangulaire inférieure qui exclut $n(n-1)/2$ des $n^2$ paires ($523{,}776$ paires à $n = 1{,}024$). Lorsque `num_queries < num_keys` (comme lors de la génération avec cache), `causal_mask` aligne les requêtes sur les dernières positions de la séquence.

<!--en:d6d880d9-->
### Composition de masques

<!--en:bec7b2ad-->
Lorsque plusieurs contraintes s'appliquent simultanément, une paire n'est valide que si chaque contrainte l'autorise ; les masques booléens se composent donc par ET logique (`&`) avec diffusion (:numref:`fig_mask-algebra`).

<!--en:cc20a6ce-->
![Les masques se composent par ET logique. Pour une séquence de longueur 6 dont la longueur valide vaut 3, le masque de remplissage stocke une seule ligne de clés que la diffusion répète pour chaque requête (en clair) ; le masque causal est un triangle inférieur ; leur ET logique n'autorise une paire que si les deux l'autorisent. Les lignes correspondent aux requêtes, les colonnes aux clés, et les cases pleines sont autorisées.](../img/mdl-attention-mask-algebra.svg)

<!--en:2eb80812-->
Combiner un masque de remplissage (longueurs valides $6$ et $3$) avec un masque causal sur des scores égaux produit un triangle causal complet pour la première séquence et tronque toutes les lignes de la seconde séquence à la clé $3$ :

<!--en:ae1132a4-->
Dans la séquence la plus courte, les requêtes $4$ à $6$ appartiennent elles-mêmes au remplissage, mais chacune conserve malgré tout des clés valides, car un triangle causal remonte toujours jusqu'à la clé $1$. C'est une propriété de cette géométrie particulière, et non de l'opérateur ET. Si nous avions combiné le masque de remplissage avec une *fenêtre glissante*, qui ne laisse chaque requête voir que ses quelques clés les plus récentes, une requête dont la fenêtre tomberait entièrement dans la zone de remplissage ne conserverait plus aucune clé valide. Des masques inoffensifs pris isolément peuvent ainsi laisser une ligne vide une fois combinés, et c'est précisément ce cas que `masked_softmax` met à zéro.

<!--en:8ad5fdf3-->
La même algèbre booléenne gère les *séquences compactées* (packed sequences), où plusieurs documents courts sont concaténés sur une même ligne afin d'éviter le surcoût du remplissage. Combiner par ET logique un indicateur d'appartenance au même document `doc[:, None] == doc[None, :]` avec `causal_mask` produit un masque causal bloc-diagonal :

<!--en:03ac08ca-->
## Attention sur un mini-lot

<!--en:041d0186-->
Empiler $n$ requêtes dans $\mathbf{Q} \in \mathbb{R}^{n \times d}$, $m$ clés dans $\mathbf{K} \in \mathbb{R}^{m \times d}$ et $m$ valeurs dans $\mathbf{V} \in \mathbb{R}^{m \times d_v}$ exprime l'attention par produit scalaire mis à l'échelle sous la forme de deux multiplications matricielles et d'un softmax ligne par ligne (:numref:`fig_attention-shapes`) :

<!--en:6e5479e4-->
![Formes des tenseurs dans l'attention par produit scalaire mis à l'échelle. $\mathbf{Q}\mathbf{K}^\top/\sqrt{d}$ contient les scores de toutes les $n \times m$ paires requête-clé ; le masquage et un softmax sur chaque ligne les transforment en poids $\mathbf{A}$ (ici avec un masque causal, qui laisse vide le triangle supérieur) ; la multiplication par $\mathbf{V}$ fournit une somme pondérée de valeurs par requête.](../img/mdl-attention-shapes.svg)

<!--en:c9b7dd2c-->
Pour des entrées groupées comportant en tête des axes de lot (et de têtes), le produit matriciel par lots `@` opère sur les deux dernières dimensions et diffuse automatiquement les axes de tête. Pour une tête de GPT-2 small ($n = m = 1{,}024$, $d = d_v =
64$), la matrice de scores contient $1{,}048{,}576$ flottants (4 MiB en fp32) et les deux produits exigent $4n^2 d \approx 0.27$ GFLOP, deux quantités quadratiques en $n$.

<!--en:e41b5f81-->
### La classe DotProductAttention

<!--en:639f1439-->
`DotProductAttention` implémente l':eqref:`eq_softmax_QK_V` avec un masquage optionnel et un dropout sur les poids d'attention ($0.0$ par défaut), tout en conservant les derniers poids calculés dans `attention_weights` à des fins d'inspection.

<!--en:e3a903ad-->
L'évaluation de `DotProductAttention` sur les vecteurs de la :numref:`subsec_attention-worked-example` reproduit notre calcul à la main :

<!--en:375cc14a-->
### Appariement des lettres de deux mots

<!--en:2cc0b42d-->
Pour observer ce qu'un appariement par contenu non projeté peut ou non distinguer, attribuons à chaque lettre distincte de `"attention"` et de `"translation"` un plongement aléatoire suivant une loi normale centrée réduite $\mathbf{e} \in \mathbb{R}^{32}$ et laissons les lettres de `"attention"` interroger celles de `"translation"`. Deux lettres identiques ont une espérance de score mis à l'échelle égale à $\mathbb{E}[\|\mathbf{e}\|^2]/\sqrt{32} = \sqrt{32}
\approx 5.7$, tandis que deux lettres distinctes ont un score d'espérance $0$ et de variance unité.

<!--en:a795a189-->
Trois comportements ressortent nettement :

<!--en:01396aaa-->
1. Les correspondances uniques (`i`, `o`) concentrent presque tout leur poids sur leur partenaire.

<!--en:0eab7449-->
2. Les correspondances répétées (`a`, `t`, `n`) partagent leur poids à parts égales entre toutes les occurrences de la lettre dans `"translation"`, car des clés fondées uniquement sur le contenu ne portent aucune identité de position.

<!--en:4c759120-->
3. Les requêtes sans correspondance (`e`) répartissent leur masse de probabilité sur des clés aléatoires, car la somme des poids du softmax doit valoir un même lorsqu'aucune clé pertinente n'existe (dans les modèles de langage entraînés, le premier jeton absorbe souvent cette masse inutilisée en jouant le rôle de *puits d'attention* (attention sink), :cite:`Xiao.Tian.Chen.ea.2024`).

<!--en:63642c6b-->
## L'attention comme alignement appris

<!--en:c9e9ee37-->
L'attention apprise est née en traduction automatique neuronale :cite:`Bahdanau.Cho.Bengio.2014` afin de lever le goulot d'étranglement du vecteur de taille fixe des RNN séquence-à-séquence (:numref:`sec_seq2seq`). À chaque pas de décodage, le décodeur interrogeait tous les états de l'encodeur, et les poids d'attention appris retrouvaient spontanément les alignements lexicaux entre langues source et cible : une diagonale monotone ponctuée de croisements hors diagonale là où l'ordre des mots différait (par exemple l'anglais *« black cat »* face au français *« chat noir »*).

<!--en:3c0d6ec8-->
Nous pouvons observer l'émergence de cet alignement sur un modèle minimal `ToyAligner`. Les séquences sources se composent de $8$ jetons tirés d'un vocabulaire de taille $16$, et la séquence cible applique une permutation fixe $\pi$ qui échange les positions $3$ et $4$. Chaque position de sortie $j$ dispose d'un vecteur de requête appris ; chaque clé source est une projection linéaire de la concaténation du jeton one-hot et de la position source one-hot ; et les valeurs sont les jetons sources one-hot.

<!--en:6c8b229e-->
Nous entraînons `ToyAligner` avec Adam pendant 100 pas en minimisant la log-vraisemblance négative des jetons cibles permutés.

<!--en:16659da1-->
La comparaison d'un modèle non entraîné avec trois entraînements indépendants sur $1{,}000$ séquences de test montre que la descente de gradient converge de manière fiable vers une exactitude de $100\%$, en plaçant plus de $99\%$ du poids sur $\pi(j)$ en moyenne sur les positions de sortie :

<!--en:866a051d-->
La visualisation de la matrice des poids d'attention sur la première séquence de test avant et après l'entraînement confirme que `ToyAligner` transforme une distribution initiale non structurée en la matrice de permutation exacte de $\pi$ (avec l'échange hors diagonale aux positions $3$ et $4$) :

<!--en:4372bdd8-->
La carte thermique d'attention entraînée retrouve exactement la matrice de permutation de $\pi$, même lorsque des jetons se répètent dans la séquence source, parce que les clés encodent la position en plus de l'identité du jeton. En modélisation de séquences générale, cependant, les requêtes doivent être construites à partir de la séquence elle-même, une même position peut devoir récupérer simultanément plusieurs valeurs distinctes (:numref:`sec_multihead-attention`), et les encodages positionnels doivent se généraliser à des longueurs de séquence variables (:numref:`sec_positional-information`).

<!--en:30ac03ff-->
## Résumé

<!--en:a38a4d0f-->
Le score de produit scalaire mis à l'échelle $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k} / \sqrt{d}$ abandonne les pénalités quadratiques de norme du noyau gaussien et évalue tous les scores par paires en une seule multiplication matricielle $\mathbf{Q}\mathbf{K}^\top$. La division par $\sqrt{d}$ préserve une variance de score unité pour des entrées de variance unité, évitant la saturation du softmax et l'annulation des gradients par rapport aux scores lorsque la largeur de tête $d$ augmente. Les contraintes structurelles telles que le remplissage des séquences et le décodage causal sont imposées à l'aide de masques booléens qui se composent par ET logique, en combinant `finfo(dtype).min` avec une mise à zéro explicite des lignes vides afin d'éviter les dépassements en `float16` et la propagation de `NaN`. Enfin, des clés fondées uniquement sur le contenu répartissent l'attention également entre jetons identiques, tandis que des clés intégrant la position permettent d'apprendre des alignements de séquences de bout en bout.

<!--en:2294243a-->
## Exercices

<!--en:e148c7aa-->
1. **Invariances du score.** Le score gaussien de l':eqref:`eq_gaussian-expansion` et le produit scalaire mis à l'échelle de l':eqref:`eq_dot_product_attention` définissent tous deux des poids d'attention par l'intermédiaire du softmax de l':eqref:`eq_attn-scoring-alpha`.
    1. Pour chacun de ces deux scores, déterminez lesquelles des transformations suivantes laissent les poids inchangés : ajouter un même vecteur $\mathbf{c}$ à chaque clé ; ajouter $\mathbf{c}$ à la requête ainsi qu'à chaque clé ; multiplier la requête et chaque clé par une même matrice orthogonale.
    1. Les requêtes et les clés sont habituellement calculées à partir des entrées par des applications affines, $\mathbf{q} = \mathbf{W}_q \mathbf{x} + \mathbf{b}_q$ et $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$. Développez $\mathbf{q}^\top \mathbf{k}_i$ en quatre termes et montrez que les poids ne dépendent pas de $\mathbf{b}_k$. Quel est le gradient de la perte par rapport à $\mathbf{b}_k$ ?
    1. Par lequel de ces quatre termes $\mathbf{b}_q$ influe-t-il sur les poids, et quelle préférence sur les clés peut-il exprimer que le score sans biais ne peut pas représenter ?

<!--en:32df9b25-->
1. [code] **La jacobienne du softmax.** `jacobian_norm` mesure la norme de Frobenius de la jacobienne donnée à l':eqref:`eq_softmax-jacobian`.
    1. Établissez l':eqref:`eq_softmax-jacobian` à partir de l':eqref:`eq_attn-scoring-alpha`, montrez que pour des scores finis son noyau est engendré par le vecteur formé uniquement de uns, et vérifiez la formule à l'aide de la différenciation automatique sur un vecteur de scores aléatoire.
    1. Calculez cette norme pour des poids répartis uniformément sur $k$ des $m$ clés, déterminez la valeur de $k$ qui la maximise et confirmez en échantillonnant des vecteurs de poids aléatoires qu'aucun ne dépasse ce maximum. Utilisez ce résultat pour expliquer pourquoi la norme sans mise à l'échelle du tableau augmente de $d = 4$ à $d = 16$ avant de diminuer.
   :exlabel:`ex_attention-scoring-softmax-jacobian`

<!--en:d9a976bb-->
1. **Lignes entièrement masquées.** `masked_softmax` remplace les scores exclus par la valeur finie la plus négative du type de données, puis met à zéro les lignes des requêtes qui n'ont aucune clé valide.
    1. Construisez une ligne de quatre scores dans laquelle chaque clé est exclue. Remplissez-la avec $-10^6$ en float16, avec $-\infty$ en float32 et avec `finfo(dtype).min` en float32, puis appliquez à chacune le softmax du framework sans la mise à zéro finale de `masked_softmax`. Indiquez ce que vous obtenez et détaillez chaque résultat à travers l'étape de soustraction du maximum de la ligne.
    1. Dans une couche d'auto-attention, dont les requêtes, les clés et les valeurs proviennent toutes de la même séquence, supposons qu'une requête située à une position de remplissage n'ait aucune clé valide, comme peuvent le produire les masques composites de la :numref:`subsec_composing-masks`, et que les scores exclus soient remplacés par $-\infty$, de sorte que la sortie à cette position vaille NaN. Cette sortie est écartée et, dans la couche d'attention suivante, chaque requête valide exclut la position de remplissage en tant que clé. Expliquez pourquoi ce NaN corrompt néanmoins les sorties de toutes les positions valides de cette séquence dans la couche suivante.

<!--en:f8004b14-->
1. **Masques composites.** La :numref:`subsec_composing-masks` combine des masques par ET logique et avertit que des masques inoffensifs pris séparément peuvent priver une requête de toute clé valide. Une fenêtre glissante causale de largeur $w$ autorise la requête à la position $t$ à porter attention aux clés situées aux positions $t - w + 1, \ldots,
   t$.
    1. Pour une séquence de longueur $6$ ayant une longueur valide de $3$, écrivez le masque de remplissage et la fenêtre glissante causale de largeur $2$ sous forme de matrices booléennes $6 \times 6$. Vérifiez que chacun laisse au moins une clé à chaque requête, et déterminez les requêtes dont la ligne dans le ET logique est vide.
    1. Montrez qu'un ET logique de masques ne comporte aucune ligne vide si chaque masque autorise toute requête à porter attention à sa propre position. Lesquels des masques de remplissage, causal, à fenêtre glissante et de séquences compactées vérifient cette condition, et qu'indique cette réponse au sujet des lignes vides trouvées précédemment ?
    1. Certaines implémentations ajoutent une matrice de biais dont les coefficients valent $0$ pour les paires autorisées et $c < 0$ pour les paires exclues, puis composent les masques en additionnant leurs biais. Prenez pour $c$ la valeur finie la plus négative en simple précision, environ $-3.4 \times 10^{38}$. Calculez la somme de deux tels biais en simple précision, et déterminez ce que renvoie le softmax pour une ligne où chaque clé est exclue par les deux masques, ainsi que pour une ligne où chaque clé est exclue mais certaines par un seul des deux masques.
   :exlabel:`ex_attention-scoring-composite-masks`

<!--en:ef81a0c6-->
1. **Entropie de scores aléatoires.** ● La courbe d'entropie mise à l'échelle ci-dessus demeure proche de $3.7$ nats, en dessous de la valeur uniforme $\log 64 \approx 4.16$. Fixez une requête $\mathbf{q} \in \mathbb{R}^d$ et tirez $m$ clés à coordonnées indépendantes suivant une loi normale centrée réduite, comme le fait `softmax_weights`.
    1. Montrez que les scores mis à l'échelle $a_i = \mathbf{q}^\top \mathbf{k}_i /
       \sqrt{d}$ sont des variables normales indépendantes de moyenne $0$ et de variance $s^2 = \|\mathbf{q}\|^2 / d$, et calculez l'espérance de $s^2$ lorsque $\mathbf{q}$ est tirée comme dans `softmax_weights`.
    1. L'entropie des poids s'écrit $H = \log Z - \sum_i \alpha_i a_i$ avec $Z = \sum_j \exp(a_j)$. Pour $m$ grand, remplacez $Z/m$ et $\sum_i \exp(a_i)\, a_i / m$ par leurs espérances et établissez
       $$H \approx \log m - \frac{s^2}{2}.$$
       Évaluez cette approximation pour $m = 64$ et $s = 1$.
    1. L'approximation suppose que $Z$ se concentre autour de sa moyenne. Calculez l'écart-type relatif de $Z$ en fonction de $s$ et $m$, et déduisez-en une condition sur $s^2$ sous laquelle l'approximation est valide. Les scores non mis à l'échelle vérifient $s^2 = \|\mathbf{q}\|^2$, dont l'espérance vaut $d$. Évaluez l'écart-type relatif pour $m = 64$ à $s^2 = 4$ et $s^2 = 8$, et comparez l'approximation aux entropies non mises à l'échelle tracées plus haut pour $d = 4$ et $d = 8$.
   :exlabel:`ex_attention-scoring-entropy-of-random-scores`

<!--en:3b849c69-->
1. [code] **Scores additifs au voisinage de zéro.** ● Le score additif de l':eqref:`eq_additive-attn` additionne la requête projetée et la clé projetée à l'intérieur d'une fonction $\tanh$.
    1. Remplacez $\tanh$ par l'identité et montrez que les poids d'attention ne dépendent alors plus de la requête.
    1. Développez $\tanh$ à l'ordre trois au voisinage de zéro, identifiez les termes de plus bas degré par lesquels les poids dépendent de la requête, et indiquez comment cette dépendance varie lorsque $\mathbf{W}_q$ et $\mathbf{W}_k$ sont toutes deux multipliées par un petit facteur $\epsilon$.
    1. Implémentez le score additif pour $3$ requêtes et $6$ clés dans $\mathbb{R}^8$ à coefficients normaux centrés réduits et une largeur cachée $r = 16$, en tirant $\mathbf{W}_q$, $\mathbf{W}_k$ et $\mathbf{w}_v$ selon une loi normale centrée réduite divisée par la racine carrée de leur largeur d'entrée. Multipliez $\mathbf{W}_q$ et $\mathbf{W}_k$ par $\epsilon \in \{1, 0.3, 0.1, 0.03\}$, mesurez la plus grande différence entre les lignes de poids des trois requêtes, moyennée sur un grand nombre de tirages, et vérifiez la loi d'échelle établie précédemment. Pour lesquelles de ces échelles les poids dépendent-ils sensiblement de la requête ?
   :exlabel:`ex_attention-scoring-additive-near-zero`

<!--en:c83eee72-->
1. [code] **Variantes d'alignement.** ● `ToyAligner` à la :numref:`subsec_learned-alignment` apprend la permutation $\pi$ à partir d'une requête apprise par position de sortie et de clés qui portent le jeton et la position.
    1. Supprimez la position one-hot des clés afin qu'elles ne dépendent plus que du jeton. Prédisez, avant l'entraînement, si la position de sortie $j$ peut encore placer son poids sur $\pi(j)$ et quelle exactitude approximative le modèle peut atteindre ; entraînez-le ensuite et comparez. Reliez ce résultat à l'expérience sur les lettres de la :numref:`subsec_cross-attention-alignment`.
    1. Remplacez le score par la règle additive de l':eqref:`eq_additive-attn` et comparez le nombre de pas nécessaires à chaque modèle pour atteindre $99\%$ d'exactitude. Avant l'entraînement, utilisez l'exercice :exref:`ex_attention-scoring-additive-near-zero` pour prédire le comportement initial du modèle additif lorsque ses projections sont initialisées à petite échelle, puis testez cette prédiction.
    1. Donnez aux requêtes et aux clés la largeur $d \in \{16, 256, 1024\}$ avec une initialisation selon une loi normale centrée réduite, et entraînez le modèle avec et sans le facteur $1/\sqrt{d}$. Reliez les courbes d'entraînement à l'entropie des poids à l'initialisation.
    1. Montrez que `ToyAligner` ne peut pas apprendre un réordonnancement qui dépend des jetons, tel que l'échange de deux voisins uniquement lorsque le premier appartient à un sous-ensemble désigné du vocabulaire. (Indication : son score est la somme d'un terme de jeton partagé par toutes les positions et d'un terme de position ; comparez les scores des deux voisins.) Précisez de quoi la requête, ou les clés, devraient dépendre.

<!--en:647c3ed8-->
[Discussions](https://d2l.discourse.group/t/36769)

<!--en:6eabebea-->
Fonctions de score d'attention, produit scalaire mis à l'échelle et masquage<br>**score par produit scalaire ou additif · mise à l'échelle de variance en 1/√d · jacobienne du softmax · algèbre des masques booléens · alignement appris**

<!--en:12f3d0f5-->
::: {.slide title="Deux exigences pour une couche d'attention entraînable"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:823659a1-->
- **1. Calcul de score rapide et apprenable ($n^2$ paires) :** une seule tête d'attention lisant $n = 1{,}024$ jetons évalue $1{,}024^2 = 1{,}048{,}576$ paires requête-clé par couche ; la règle de score $a(\mathbf{q}, \mathbf{k})$ doit s'exécuter directement sur les unités matérielles de multiplication matricielle dense du GPU.

<!--en:466d31de-->
- **2. Exclusion des paires invalides (masquage) :** les mini-lots complétés contiennent des jetons `<blank>`, et les modèles de langage causaux doivent bloquer $n(n-1)/2 = 523{,}776$ paires futures afin que la position $t$ ne puisse pas consulter les jetons $> t$.

<!--en:3bb14460-->
::: {.slide title="De la distance gaussienne au score de produit scalaire"}

<!--en:74227c94-->
[Établissement du score]{.kicker}

<!--en:a63b8a29-->
- **Développement de la distance gaussienne :**
  $$-\frac{1}{2}\|\mathbf{q} - \mathbf{k}_i\|^2 = \mathbf{q}^\top \mathbf{k}_i - \frac{1}{2}\|\mathbf{k}_i\|^2 - \frac{1}{2}\|\mathbf{q}\|^2$$

<!--en:19f1b5e3-->
- **Élimination de la norme de la requête :** comme $-\frac{1}{2}\|\mathbf{q}\|^2$ est constant sur toutes les clés $i$, l'invariance par translation du softmax l'annule.

<!--en:6c88bd63-->
- **Longueur de clé comme a priori :** supprimer $-\frac{1}{2}\|\mathbf{k}_i\|^2$ donne $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$, ce qui permet à $\|\mathbf{k}_i\|$ d'agir comme un a priori multiplicatif de saillance.

<!--en:920268df-->
::: {.slide title="Score additif (MLP) face au produit scalaire"}

<!--en:5c3066c9-->
[Efficacité matérielle]{.kicker}

<!--en:aed405b2-->
- **Attention additive (Bahdanau et al., 2014) :** $a_{\textrm{add}}(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k})$ matérialise un tenseur 3D $(n, m, r)$ d'activations intermédiaires.

<!--en:21b28dfd-->
- **Écueil des petits poids :** au voisinage de $0$, $\tanh(u) \approx u$ est linéaire, de sorte que les termes de requête $\mathbf{W}_q\mathbf{q}$ s'éliminent entre les clés dans le softmax.

<!--en:1284c47d-->
- **Produit scalaire mis à l'échelle ($\mathbf{Q}\mathbf{K}^\top / \sqrt{d}$) :** calcule les $n \times m$ scores en une seule opération GEMM sur Tensor Cores et couple $\mathbf{q}$ et $\mathbf{k}$ de façon bilinéaire à toutes les échelles.

<!--en:be5ae169-->
::: {.slide title="Pourquoi les produits scalaires non normalisés croissent en √d"}

<!--en:5b01b6a8-->
[Calibrage de la variance]{.kicker}

<!--en:8cae2414-->
- **Croissance linéaire de la variance :** pour des coordonnées indépendantes $q_j, k_j$ de variance unité :
  $$\mathbb{E}[\mathbf{q}^\top \mathbf{k}] = 0, \qquad \textrm{Var}(\mathbf{q}^\top \mathbf{k}) = d$$

<!--en:744c09b4-->
- **Dispersion croissante :** les produits scalaires non mis à l'échelle ont un écart-type $\sqrt{d}$ ($8$ à $d = 64$ ; $22.6$ à $d = 512$), poussant le softmax vers la saturation.

<!--en:665ea0f3-->
- **Température automatique ($1/\sqrt{d}$) :** diviser par $\sqrt{d}$ rétablit une variance unité des scores pour toutes les largeurs de tête $d$.

<!--en:a8c64602-->
::: {.slide title="Exemple détaillé : produit scalaire mis à l'échelle à la main"}

<!--en:525a8730-->
[Suivi pas à pas]{.kicker}

<!--en:219d3499-->
- **Configuration ($d = 4$, échelle $1/\sqrt{4} = 1/2$) :** les requêtes $\mathbf{q}_1 = (2,2,0,0)$ et $\mathbf{q}_2 = (0,0,2,0)$ interrogent les clés $\mathbf{k}_1 = (1,1,0,0)$, $\mathbf{k}_2 = (0,0,1,1)$ et $\mathbf{k}_3 = (0,0,1,-1)$.

<!--en:085448f3-->
- **Les clés orthogonales reçoivent tout de même un poids :** les clés $\mathbf{k}_2, \mathbf{k}_3$ ont un produit scalaire égal à $0$ avec $\mathbf{q}_1$, mais $e^0 = 1$ attribue $10.7\%$ de poids à chacune.

<!--en:d7a137ef-->
- **Effet de la mise à l'échelle :** omettre le facteur d'échelle $1/2$ fait passer le poids de $\mathbf{q}_1$ sur $\mathbf{k}_1$ de $0.787$ à $0.965$.

<!--en:20344e8d-->
::: {.slide title="Saturation et jacobienne du softmax"}

<!--en:1edfba85-->
[Dynamique des gradients]{.kicker}

<!--en:8dd8a272-->
- **Jacobienne symétrique du softmax :**
  $$\frac{\partial \boldsymbol{\alpha}}{\partial \mathbf{a}} = \mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$$

<!--en:2ec8c15e-->
- **Annulation aux sommets one-hot :** lorsque $\boldsymbol{\alpha} \to \mathbf{e}_{i^*}$, chaque terme diagonal $\alpha_i(1 - \alpha_i) \to 0$ et chaque terme hors diagonale $-\alpha_i \alpha_j \to 0$.

<!--en:bd314f0b-->
- **Conséquence pour l'entraînement :** dans une ligne saturée, les gradients rétropropagés par rapport aux scores $\partial \mathcal{L} / \partial \mathbf{a}$ s'annulent, figeant les clés non sélectionnées.

<!--en:06d3586d-->
::: {.slide title="Mesurer l'effondrement de l'entropie selon la largeur de tête"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:06c69923-->
- **Protocole expérimental :** $2{,}048$ requêtes issues d'une loi normale centrée réduite interrogent $m = 64$ clés issues d'une loi normale centrée réduite pour des largeurs $d \in \{4, \ldots, 512\}$.

<!--en:0fcbacf4-->
- **Invariance après mise à l'échelle :** avec $1/\sqrt{d}$, l'entropie des poids reste stable autour de $\log 64 - \frac{1}{2} \approx 3.66$ nats (soit un vivier effectif d'environ $\approx 39$ clés) à toutes les largeurs.

<!--en:fd6ad26a-->
- **Effondrement sans mise à l'échelle :** sans $1/\sqrt{d}$, l'entropie chute à $\approx 0.2$ nats dès $d = 512$, devenant quasi one-hot avant la moindre mise à jour de gradient.

<!--en:5f2ccfe6-->
::: {.slide title="Poids maximal et norme de la jacobienne selon la dimension d"}

<!--en:2a7ab2ed-->
[Diagnostics quantitatifs]{.kicker}

<!--en:7e57ca84-->
La comparaison du poids maximal moyen $\max_i \alpha_i$ et de la norme de Frobenius moyenne $\|\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top\|_F$ confirme comment $1/\sqrt{d}$ stabilise les gradients :

<!--en:1a0f193b-->
Pourquoi la norme de la jacobienne non mise à l'échelle augmente-t-elle de $d = 4$ ($\approx 0.26$) à $d = 16$ ($\approx 0.29$) avant de décroître ? $\|\mathbf{J}\|_F$ atteint son maximum lorsque le poids se répartit à parts égales entre $k = 2$ clés concurrentes ($\|\mathbf{J}\|_F = 1/2$), régime traversé transitoirement lorsque les poids passent d'une loi uniforme ($m = 64$) vers un vecteur one-hot ($k = 1$).

<!--en:393e1afa-->
::: {.slide title="Pourquoi les modèles séquentiels ont besoin de masques booléens"}

<!--en:f9fefd89-->
[Masquage de l'attention]{.kicker}

<!--en:1c74b1e4-->
La multiplication matricielle dense sur GPU évalue toutes les $n \times m$ paires requête-clé d'un seul coup ; les contraintes structurelles sont donc imposées en masquant les paires interdites avant la normalisation par softmax :

<!--en:fd603f17-->
- **1. Masques de remplissage (lots de longueurs variables) :** lorsque des séquences de longueurs $2, 3, 4$ sont complétées par des jetons `<blank>` pour partager un tenseur `(batch, 4)`, aucune requête ne doit jamais lire une clé `<blank>`.

<!--en:cd085010-->
- Une forme diffusée `(batch, 1, keys)` applique le même préfixe de clés valides à chaque requête d'une séquence.

<!--en:f26f02fa-->
- **2. Masques causaux (décodage autorégressif) :** lors de la prédiction du jeton $t + 1$ à partir des positions $\le t$, la requête $i$ ne peut porter attention à la clé $j$ que si $j \le i$.

<!--en:1386f54c-->
- Une matrice booléenne triangulaire inférieure de forme `(queries, keys)` exclut l'ensemble des $n(n-1)/2$ paires futures situées dans le triangle supérieur.

<!--en:9d84bd89-->
::: {.slide title="Piège : choisir la valeur de remplacement du softmax masqué"}

<!--en:15f6abbb-->
[Pièges en virgule flottante]{.kicker}

<!--en:8aa8c519-->
- **Constante figée `-1e6` :** dépasse la capacité de `float16` (dont la valeur finie maximale en valeur absolue vaut $65{,}504$).

<!--en:c273622f-->
- **Valeur littérale `-inf` :** sur toute ligne entièrement masquée (`all False`), le maximum de la ligne vaut $-\infty$, de sorte que la soustraction du maximum évalue $-\infty - (-\infty) = \mathrm{NaN}$ et contamine tous les jetons dans la multiplication GEMM de la couche suivante.

<!--en:8cc88e4e-->
- **`finfo(dtype).min` + mise à zéro :** ramène par soupassement les exponentielles exclues à `0.0` en `float16`, `bfloat16` et `float32`, tandis que `where(mask.any(-1))` annule proprement les lignes vides.

<!--en:62edf891-->
::: {.slide title="Implémenter un softmax masqué sûr et des masques de remplissage"}

<!--en:ce0f4436-->
[Implémentation]{.kicker}

<!--en:adab0fa1-->
`masked_softmax` remplace les entrées exclues par `finfo(X.dtype).min` et met explicitement à zéro toute ligne de requête dépourvue de clés valides :

<!--en:cb017247-->
::: {.slide title="Composer des masques par algèbre booléenne (ET logique)"}

<!--en:89b6052d-->
[Composition de masques]{.kicker}

<!--en:650106e1-->
- **Règle de conjonction :** lorsque plusieurs contraintes s'appliquent simultanément, la requête $i$ ne peut porter attention à la clé $j$ que si et seulement si *chaque* contrainte autorise $(i, j)$ :
  $$\texttt{mask} = \texttt{padding\_mask} \;\mathbin{\&}\; \texttt{causal\_mask}$$

<!--en:d060c208-->
- **Intersection par diffusion :** un masque de remplissage `(batch, 1, n)` et un masque causal `(n, n)` se diffusent proprement sous `&` vers `(batch, n, n)`.

<!--en:aebfc18b-->
![Les masques de remplissage et causaux se composent par ET logique avec diffusion.](../img/mdl-attention-mask-algebra.svg){.nostretch width=100%}

<!--en:029f94bf-->
::: {.slide title="Visualiser un masque composite de remplissage et de causalité"}

<!--en:3450d0fe-->
[Cartes thermiques de masques]{.kicker}

<!--en:c9078cc3-->
- **Remplissage `&` causalité :** sur des scores nuls uniformes, la ligne $i$ calcule la moyenne sur $\min(i+1, \ell_{\textrm{valid}})$ clés, tronquant la seconde séquence à la clé $3$.

<!--en:b8c656b8-->
::: {.slide title="Visualiser un masque de documents compactés"}

<!--en:3450d0fe-2-->
[Cartes thermiques de masques]{.kicker}

<!--en:6c7e3f1b-->
- **Compactage de documents :** concaténer des documents courts `doc = [0,0,0, 1,1, 2]` sur une seule ligne et calculer `(doc[:, None] == doc[None, :]) & causal_mask(6)` forme un masque causal bloc-diagonal sans aucune fuite entre documents.

<!--en:a2a0418b-->
::: {.slide title="L'attention par lots comme deux multiplications matricielles"}

<!--en:a276c29b-->
[Formulation matricielle]{.kicker}

<!--en:497641d8-->
- Empiler $n$ requêtes dans $\mathbf{Q} \in \mathbb{R}^{n \times d}$, $m$ clés dans $\mathbf{K} \in \mathbb{R}^{m \times d}$ et $m$ valeurs dans $\mathbf{V} \in \mathbb{R}^{m \times d_v}$ calcule les $n$ recherches en deux opérations GEMM :
  $$\textrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V} \in \mathbb{R}^{n \times d_v}$$

<!--en:7cbf99a2-->
- **Tête de GPT-2 small ($n=m=1{,}024, d=d_v=64$) :** la matrice de scores contient $1{,}024^2 = 1{,}048{,}576$ flottants ($4\text{ MiB}$ en `float32`) ; les deux produits coûtent $4n^2 d \approx 0.27\text{ GFLOPs}$.

<!--en:045d84f0-->
![Formes des tenseurs dans l'attention par produit scalaire mis à l'échelle par lots.](../img/mdl-attention-shapes.svg){.nostretch width=100%}

<!--en:1b29bfcf-->
::: {.slide title="Le module DotProductAttention"}

<!--en:f18ec381-->
[Implémentation du module]{.kicker}

<!--en:b6700a0e-->
En opérant sur les deux derniers axes, `DotProductAttention` propage tels quels tous les axes initiaux de lot et de têtes :

<!--en:724d1b22-->
::: {.slide title="Vérifier en code le calcul effectué à la main"}

<!--en:a7f9a231-->
[Vérification élémentaire]{.kicker}

<!--en:9f5cbd64-->
Fournir à `DotProductAttention` les deux requêtes $4\text{D}$ et les trois clés $4\text{D}$ de l'exemple détaillé reproduit exactement les poids et les sorties calculés à la main :

<!--en:0713de01-->
Toujours vérifier les modules personnalisés d'attention et de masquage sur de petites entrées dont les sorties softmax analytiques sont connues avant tout entraînement à grande échelle.

<!--en:f38af194-->
::: {.slide title="Ce que peut et ne peut pas faire l'appariement par seul contenu"}

<!--en:3e2f79c9-->
[Recherche par seul contenu]{.kicker}

<!--en:4ddfd593-->
- Attribuer à chaque lettre distincte de `"attention"` et `"translation"` un plongement aléatoire $\mathbf{e} \in \mathbb{R}^{32}$ (les lettres identiques obtiennent un score $\approx \sqrt{32} \approx 5.7$ ; les lettres distinctes $\approx 0 \pm 1$) :

<!--en:edecf18a-->
- **Correspondances uniques (`i`, `o`) :** concentrent près de $100\%$ de leur poids sur leur partenaire.

<!--en:6ca907e1-->
- **Correspondances répétées (`a`, `t`, `n`) :** partagent le poids *à parts égales* entre toutes les copies, car le contenu seul ne distingue pas les positions.

<!--en:21bc5566-->
- **Requête sans correspondance (`e`) :** contrainte à une somme égale à $1$, elle répartit sa masse sur des clés aléatoires (ce qui explique les **puits d'attention** dans les LLM).

<!--en:0c81e89e-->
::: {.slide title="Apprendre des alignements de séquences de bout en bout"}

<!--en:70791179-->
[Alignement appris]{.kicker}

<!--en:830e82e7-->
La descente de gradient peut-elle découvrir un réordonnancement de mots à partir de la seule supervision en sortie ? Dans `ToyAligner`, la position de sortie $j$ doit copier le jeton source $\pi(j)$ où $\pi = (0, 1, 2, 4, 3, 5, 6, 7)$ échange les positions $3$ et $4$ :

<!--en:309f8fff-->
- **Architecture du modèle :** chaque position de sortie $j$ possède une requête entraînable $\mathbf{q}_j \in \mathbb{R}^{16}$.

<!--en:4e94faa9-->
- **Clés sensibles à la position :** la position source $i$ concatène son jeton one-hot ($16\text{D}$) et sa position one-hot ($8\text{D}$) avant la multiplication par $\mathbf{W}_k \in \mathbb{R}^{24 \times 16}$.

<!--en:8d3af678-->
- **Valeurs :** jetons sources one-hot, de sorte que la sortie d'attention donne directement la distribution prédite sur les jetons.

<!--en:4dc63da9-->
::: {.slide title="Apprendre des alignements de séquences de bout en bout (suite)"}

<!--en:70791179-2-->
[Alignement appris]{.kicker}

<!--en:19c8173f-->
`ToyAligner` construit les clés sensibles à la position et laisse `DotProductAttention` lire les valeurs one-hot :

<!--en:4c9df242-->
::: {.slide title="Émergence de la matrice de permutation dans ToyAligner"}

<!--en:cba18bb6-->
[Résultats d'entraînement]{.kicker}

<!--en:4317ee1a-->
- Après $100$ pas d'Adam minimisant la log-vraisemblance négative sur des séquences aléatoires, les trois exécutions atteignent $100\%$ d'exactitude en test et placent en moyenne plus de $99\%$ de leur poids sur $\pi(j)$ :

<!--en:7ed93b49-->
- Même lorsque des jetons sources se répètent, la projection de clés apprise achemine proprement chaque requête vers $\pi(j)$, comme le montre l'échange hors diagonale aux positions $3$ et $4$ (en comptant à partir de $0$).

<!--en:ee26445c-->
::: {.slide title="Vérification des acquis : mise à l'échelle, masquage et invariances"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:5cdb4b26-->
Vérifier la compréhension du score par produit scalaire mis à l'échelle et du masquage booléen :

<!--en:8d24e785-->
1. **Rapport des poids sans mise à l'échelle :** dans une tête de largeur $d = 64$, deux clés sont séparées d'un écart-type en produit scalaire brut ($\Delta = \sqrt{64} = 8$). Quel est le rapport de leurs poids softmax sans $1/\sqrt{d}$ par rapport au cas avec $1/\sqrt{d}$ ?

<!--en:fa4d3979-->
2. **Invariance au biais affine des clés :** soit des clés produites par une couche affine $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$. Pourquoi le vecteur de biais $\mathbf{b}_k$ a-t-il un gradient nul ($\nabla_{\mathbf{b}_k} \mathcal{L} = \mathbf{0}$) dans l'attention par produit scalaire ?

<!--en:d823655e-->
3. **Écueil du masque composite fenêtre + remplissage :** pour une séquence 2 de longueur valide $3$ dans un tenseur complété de longueur $6$, si l'on applique `padding_mask & sliding_window(w=2)`. Qu'advient-il de la ligne du masque pour la requête à la position $i = 5$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:d8029ce2-->
1. **Sans mise à l'échelle :** $e^8 \approx 2{,}981 : 1$. **Mis à l'échelle par $1/\sqrt{64} = 1/8$ :** $\Delta' = 1$, soit $e^1 \approx 2.72 : 1$.

<!--en:74402cec-->
2. Le développement $\mathbf{q}^\top(\mathbf{W}_k\mathbf{y}_i + \mathbf{b}_k) = \mathbf{q}^\top\mathbf{W}_k\mathbf{y}_i + \mathbf{q}^\top\mathbf{b}_k$ montre que $\mathbf{q}^\top\mathbf{b}_k$ ne dépend pas de l'indice de clé $i$ ; l'invariance par translation du softmax l'élimine donc identiquement.

<!--en:2aa6f810-->
3. **La ligne $i = 5$ est entièrement vide (`all False`).** La fenêtre autorise les clés $\{4, 5\}$ tandis que le remplissage autorise $\{0, 1, 2\}$, dont l'intersection est $\emptyset$ ; c'est pourquoi `masked_softmax` doit mettre à zéro les lignes vides en toute sécurité.

<!--en:deddbddb-->
::: {.slide title="Résumé : fonctions de score d'attention et masquage"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:0f5d90b3-->
- **Produit scalaire mis à l'échelle ($\mathbf{q}^\top\mathbf{k} / \sqrt{d}$) :** évalue toutes les $n \times m$ paires en une seule opération GEMM ($2nmd$ FLOP) tout en maintenant $\textrm{Var}(a) = 1$, de sorte que la jacobienne du softmax $\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$ ne s'annule pas.

<!--en:a9850760-->
- **Score additif :** traite $d_q \neq d_k$ via $\mathbf{w}_v^\top \tanh(\mathbf{W}_q\mathbf{q} + \mathbf{W}_k\mathbf{k})$ au prix d'une mémoire en $O(nmr)$.

<!--en:e82be382-->
- **Algèbre sûre des masques :** combine masques de remplissage et masques causaux via l'opérateur booléen `&` et remplace les scores interdits avant le softmax.
