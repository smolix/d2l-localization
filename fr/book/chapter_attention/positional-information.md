<!--en:eaf2b34b-->
# Information positionnelle

<!--en:81c8f7a4-->
Les phrases anglaises *« dog bites man »* (le chien mord l'homme) et *« man bites dog »* (l'homme mord le chien) contiennent les trois mêmes mots. Traversant la couche d'auto-attention non masquée de la :numref:`sec_multihead-attention`, elles produisent exactement les mêmes vecteurs de sortie dans un ordre permuté, car les poids d'attention ne dépendent que du contenu des jetons. Pour distinguer l'ordre des mots, une information de position doit être injectée dans la représentation ou dans la règle de score.

<!--en:9437f17f-->
Les schémas positionnels se répartissent en trois grandes familles : ajouter un vecteur de position $\mathbf{p}_i$ au plongement de chaque jeton, faire tourner les requêtes et les clés selon des angles dépendant de la position par des *plongements positionnels rotatifs* (rotary position embeddings, RoPE), ou soustraire une pénalité de distance aux scores d'attention (ALiBi). Si ces trois approches distinguent les positions à l'intérieur de la longueur de contexte d'entraînement, elles se comportent très différemment lorsqu'il s'agit d'extrapoler à des séquences plus longues. Nous formalisons d'abord la symétrie par permutation de l'auto-attention, puis construisons et comparons cinq schémas positionnels sur un modèle de langage par octets à deux couches composé uniquement d'attention (`TinyCharLM`), entraîné à la longueur $128$ et évalué jusqu'à la longueur $512$.

<!--en:d55116c7-->
## Équivariance par permutation

<!--en:bbac62b1-->
Soit $\mathbf{X} \in \mathbb{R}^{n \times d}$ la matrice regroupant $n$ vecteurs de jetons et notons $f(\mathbf{X}) = \mathrm{softmax}(\mathbf{S})\,\mathbf{X}\mathbf{W}_v$, avec $\mathbf{S} = \mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top/\sqrt{d_h}$, l'auto-attention non masquée (:numref:`sec_multihead-attention`) lorsque le dropout est désactivé. Réordonner les $n$ jetons revient à multiplier $\mathbf{X}$ à gauche par une matrice de permutation $\boldsymbol{\Pi}$ de taille $n \times n$.

<!--en:588907e2-->
**Proposition (équivariance par permutation).** Pour toute matrice de permutation $\boldsymbol{\Pi}$, $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi}
f(\mathbf{X})$.

<!--en:1e186a78-->
**Démonstration.** Comme les projections linéaires agissent ligne par ligne, on a $(\boldsymbol{\Pi}\mathbf{X})\mathbf{W} = \boldsymbol{\Pi}(\mathbf{X}\mathbf{W})$ pour $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$. La matrice de scores devient $\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top$. Comme le softmax ligne par ligne commute avec les permutations de lignes et de colonnes, $\mathrm{softmax}(\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top) =
\boldsymbol{\Pi}\, \mathrm{softmax}(\mathbf{S})\, \boldsymbol{\Pi}^\top$. En multipliant par les valeurs permutées $\boldsymbol{\Pi}\mathbf{X}\mathbf{W}_v$ et en utilisant $\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$, on obtient $\boldsymbol{\Pi} f(\mathbf{X})$. La concaténation des têtes et l'application de $\mathbf{W}_o$ ligne par ligne préservent cette équivariance. $\blacksquare$

<!--en:a448c398-->
Nous vérifions numériquement l'équivariance par permutation sur une couche `MultiHeadAttention` à quatre têtes :

<!--en:7794bbee-->
Empiler des couches équivariantes ou des MLP appliqués jeton par jeton préserve l'équivariance. Remarquons toutefois qu'un *masque causal* brise la symétrie par permutation puisque la position $i$ porte attention à $i+1$ prédécesseurs, asymétrie exploitée par *NoPE* ci-dessous.

<!--en:8ed36138-->
## Plongements positionnels absolus

<!--en:8953f510-->
Le transformeur original :cite:`Vaswani.Shazeer.Parmar.ea.2017` brise la symétrie par permutation dès l'entrée en ajoutant un vecteur de position $\mathbf{p}_i
\in \mathbb{R}^d$ (ligne $i$ de $\mathbf{P}$) au plongement $\mathbf{x}_i$ de chaque jeton : permuter les jetons envoie $\mathbf{X} + \mathbf{P}$ sur $\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq
\boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$.

<!--en:f0d50527-->
### Positions apprises

<!--en:7382974a-->
Des modèles tels que BERT :cite:`Devlin.Chang.Lee.ea.2018` et GPT-2 :cite:`Radford.Wu.Child.ea.2019` traitent $\mathbf{P} \in \mathbb{R}^{L_{\max}
\times d}$ comme une table de plongements entraînable comportant une ligne de paramètres par position jusqu'à une longueur maximale fixée $L_{\max}$. Comme les lignes situées au-delà de la longueur de contexte d'entraînement ne reçoivent jamais de gradient, une table apprise ne peut pas extrapoler à des positions inédites.

<!--en:b383b8bf-->
### Encodages sinusoïdaux

<!--en:66cb9e89-->
Pour définir des vecteurs de position de longueur arbitraire sans paramètres appris, :citet:`Vaswani.Shazeer.Parmar.ea.2017` remplissent la ligne $i$ de $\mathbf{P}$ par des sinus et des cosinus à $d/2$ fréquences en progression géométrique $\omega_m =
10000^{-2m/d}$ :

<!--en:aa50e297-->
À mesure que $\omega_m$ décroît de $1$ radian par jeton ($m = 0$) vers $10^{-4}$ ($m = d/2 - 1$), les paires de colonnes agissent comme l'analogue continu d'un compteur binaire : les colonnes de faible indice oscillent rapidement afin de séparer les positions voisines, tandis que les colonnes d'indice élevé varient lentement à l'échelle de larges régions.

<!--en:bcda5c59-->
L'affichage de la matrice complète d'encodage `P` de taille $60 \times 32$ sous forme de carte thermique montre comment les paires de haute fréquence à oscillation rapide sur la gauche laissent place à des paires de basse fréquence variant lentement sur la droite, à l'image des chiffres binaires d'un compteur entier :

<!--en:69b3a8eb-->
### Les encodages sinusoïdaux vus comme des rotations

<!--en:d9fb6f03-->
D'après les formules trigonométriques d'addition des angles, décaler la position $i$ d'un pas $\delta$ applique à chaque paire fréquentielle $(2m, 2m+1)$ une rotation $2 \times 2$ qui ne dépend que de $\delta$ :

<!--en:ff9ec4d9-->
Cependant, comme $\mathbf{p}_i$ est *ajouté* à $\mathbf{x}_i$, le score d'attention bilinéaire avec $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top /
\sqrt{d_h}$ se développe en quatre termes :

<!--en:cff8dc2e-->
Les deux termes croisés couplent le contenu à la position *absolue* (ils varient lorsque $i$ et $j$ sont translatés ensemble), et même $\mathbf{p}_i^\top \mathbf{A}\,
\mathbf{p}_j$ ne dépend purement de $j - i$ que si $\mathbf{A}$ est diagonale par blocs avec des blocs $2 \times 2$ de rotation-homothétie (exercice :exref:`ex_positional-information-additive-codes`).

<!--en:31aead68-->
## Plongements positionnels rotatifs

<!--en:c5810dcc-->
Les *plongements positionnels rotatifs* (RoPE) :cite:`Su.Lu.Pan.ea.2021` appliquent les transformations de position de manière *multiplicative* aux requêtes et aux clés afin que chaque score ne dépende que du décalage relatif $j - i$ :

<!--en:5fdb4a90-->
Imposer $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ avec $\mathbf{R}_0$ de plein rang entraîne : (1) $\mathbf{R}_0 = \mathbf{I}$ (d'après $\mathbf{R}_0^\top
\mathbf{R}_0 = \mathbf{R}_0$) ; (2) $\mathbf{R}_i^\top \mathbf{R}_i =
\mathbf{I}$, de sorte que chaque $\mathbf{R}_i$ est orthogonale et préserve la norme ; et (3) $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$, d'où $\mathbf{R}_i =
\mathbf{R}_1^i$. Dans une base orthonormée appropriée (absorbable dans $\mathbf{W}_q, \mathbf{W}_k$), toute matrice orthogonale $\mathbf{R}_1$ se décompose en rotations planes $2 \times 2$. RoPE partitionne les $d_h$ coordonnées de chaque requête et de chaque clé en $d_h/2$ paires et fait tourner la paire $m$ à la position $i$ d'un angle $i\omega_m$ avec $\omega_m = 10000^{-2m/d_h}$ (:numref:`fig_rope-rotation`) :

<!--en:5c2cf492-->
Les valeurs ne subissent aucune rotation, ce qui garantit que la sortie de la couche reste invariante par translation globale des positions. RoPE est l'encodage positionnel standard des modèles de langage modernes à poids ouverts.

<!--en:71e13ed8-->
![Les plongements rotatifs font tourner chaque paire bidimensionnelle de caractéristiques de la requête et de la clé d'un angle proportionnel à la position. Décaler les deux positions d'une même quantité, ici de 3, fait tourner les deux vecteurs conjointement et laisse inchangé l'angle qui les sépare ($2\theta + \varphi$ dans les deux panneaux), donc le score d'attention. Ici, $\theta = \omega_m$ désigne l'angle de rotation de la paire $m$ par position, et $\varphi$ l'angle entre la requête et la clé avant rotation.](../img/mdl-attention-rope-rotation.svg)

<!--en:ebe96f42-->
Décaler toutes les positions d'une constante arbitraire laisse les scores RoPE identiques aux erreurs d'arrondi float32 près, tandis que les scores sinusoïdaux additifs varient en $O(1)$ à cause des termes croisés contenu-position de l':eqref:`eq_pos-four-terms` :

<!--en:8af2b07b-->
## Pénalités de distance et absence d'encodage

<!--en:34a5e94e-->
Deux schémas supplémentaires laissent intacts les vecteurs de jetons, de requêtes et de clés :

<!--en:20be502d-->
* **ALiBi** (Attention with Linear Biases, :cite:`Press.Smith.Lewis.2022`) soustrait directement une pénalité linéaire de distance aux scores d'attention causale dans la tête $h \in \{1, \ldots, H\}$ :

  $$
  \mathrm{score}_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}.
  $$
  :eqlabel:`eq_alibi-def`

  Les pentes géométriques $m_h$ (par exemple $1/4, 1/16, 1/64, 1/256$ pour $H = 4$) dotent les différentes têtes d'horizons de récence variés et n'exigent aucune taille maximale de table.

<!--en:e425cbf7-->
* **NoPE** (No Positional Encoding, :cite:`Kazemnejad.Padhi.Ramamurthy.ea.2023`) n'ajoute aucun signal positionnel explicite et s'appuie uniquement sur le masque causal (qui expose $i + 1$ clés à la position $i$) pour briser la symétrie par permutation.

<!--en:9d2f8ab2-->
## Extrapolation au-delà de la longueur d'entraînement

<!--en:8fa07ec4-->
Pour comparer le comportement de ces cinq schémas en distribution et lors de l'extrapolation à des contextes plus longs, nous entraînons le modèle à la longueur $L = 128$ octets et évaluons la perplexité aux longueurs $128$, $256$ et $512$.

<!--en:10838bd3-->
### Le modèle de langage TinyCharLM

<!--en:a32739ea-->
`TinyCharLM` plonge les 256 valeurs d'octet en largeur $d = 128$, applique deux blocs d'auto-attention causale ($H = 4$ têtes de largeur $d_h = 32$, sans MLP ni couche de normalisation afin que la position n'intervienne qu'à travers `pos`), puis reprojette vers les logits d'octets au moyen de poids de plongement partagés :cite:`Press.Wolf.2017`.

<!--en:bc8f79b0-->
Dans `embed`, la table sinusoïdale est multipliée par $1/\sqrt{d}$ afin que ses coefficients soient à la même échelle que les plongements de jetons $\mathcal{N}(0, 0.02^2)$, sans perturber les logits de sortie à poids partagés :

<!--en:ad338f01-->
Dans `attend`, RoPE fait tourner les requêtes et les clés, tandis qu'ALiBi ajoute le biais de distance $-m_h(i - j)$ aux scores avant le softmax :

<!--en:060eb7bf-->
### L'expérience

<!--en:336100b8-->
Nous entraînons trois graines aléatoires de chaque schéma pendant $3{,}000$ pas d'AdamW sur des fenêtres de 128 octets de `d2l.WikiText103` (:numref:`subsec_tinylm`).

<!--en:9d0ab10b-->
Nous évaluons la perplexité de validation sur les mêmes octets de validation regroupés en fenêtres de longueur $n \in \{128, 256, 512\}$, aux côtés d'une référence analytique par bigrammes d'octets.

<!--en:f4880414-->
Pour étalonner ces valeurs, nous calculons la perplexité exacte d'un modèle bigramme au niveau des octets sur les mêmes fenêtres de validation à partir des effectifs empiriques de transition du corpus d'entraînement lissés au sens de Laplace :

<!--en:cd2e6a1f-->
À la longueur d'entraînement ($n = 128$), RoPE obtient la plus faible perplexité ($7.3$), devant les positions apprises ($9.6$), l'encodage sinusoïdal ($9.7$ à $9.8$) et ALiBi ($9.9$ à $10.0$), qui améliorent tous la référence bigramme par octets ($11.6$) ; NoPE demeure au niveau du bigramme dans ce petit modèle à deux blocs.

<!--en:4bcb9820-->
À $n = 512$, les trois schémas dont les représentations rencontrent des valeurs hors domaine se dégradent fortement : les plongements appris atteignent des lignes non entraînées ($128$ à $511$), les colonnes lentes sinusoïdales prennent des valeurs inédites, et les paires de basse fréquence de RoPE tournent vers des angles jamais rencontrés à l'entraînement. La perplexité d'ALiBi reste stable à $9.9$. Pour comprendre pourquoi, nous mesurons la fraction du poids d'attention que les quatre têtes d'ALiBi placent sur les clés situées à une distance $\ge 128$, et la comparons au masquage strict de toutes les clés à distance $\ge 128$ :

<!--en:9876812d-->
Nous le vérifions directement avec `WindowedALiBi`, qui copie les poids entraînés d'ALiBi et masque strictement toutes les clés à distance $\ge 128$ (`window=train_len`) lors de l'évaluation à la longueur $T = 512$ :

<!--en:7a33f43c-->
Supprimer toutes les clés situées à une distance $\ge 128$ laisse la perplexité d'ALiBi inchangée : ses têtes à forte pente ignorent déjà les clés lointaines, et ses têtes à faible pente calculent une large moyenne pondérée par la récence qui ne tire aucun profit des octets situés au-delà de 128. Ainsi, une courbe d'extrapolation plate indique qu'un schéma évite de se dégrader face aux clés distantes, et non nécessairement qu'il en extrait une information à longue portée.

<!--en:a0e5a8a0-->
### Extension du contexte d'un modèle entraîné

<!--en:3430fec0-->
Pourquoi RoPE échoue-t-il au-delà de la longueur d'entraînement $L = 128$, et comment y remédier ? Pour une largeur de tête $d_h = 32$, les $16$ paires de coordonnées ont pour périodes $2\pi / \omega_m = 2\pi \cdot 10000^{m/16}$. Les $6$ premières paires, dites *rapides*, ont des périodes $\le 112 < 128$ et accomplissent déjà des tours complets à l'intérieur de la fenêtre d'entraînement ; les $10$ paires *lentes* restantes ont des périodes comprises entre $199$ et $35{,}000$ et tournent vers des secteurs angulaires inédits lorsque $n = 512$.

<!--en:16186e4c-->
L'*interpolation positionnelle* :cite:`Chen.Wong.Chen.ea.2023` multiplie tous les angles par $128 / 512 = 1/4$ afin de ramener la nouvelle plage de contexte dans l'intervalle entraîné $[0, 128)$. Toutefois, réduire les paires rapides sans réglage fin détruit les différences de phase locales servant à distinguer les octets voisins. Laisser les paires rapides intactes et ne réduire *que* les paires lentes, idée centrale de *YaRN* :cite:`Peng.Quesnelle.Fan.ea.2024` et de la *mise à l'échelle de type NTK* (qui augmente la base selon $b \mapsto b\, s^{d_h/(d_h - 2)}$), restaure l'essentiel de la perplexité en extrapolation sans aucun coût d'entraînement :

<!--en:ec44e8a7-->
Ne remettre à l'échelle que les paires lentes abaisse la perplexité à longueur 512 d'environ $27$ à environ $9$ sans mettre à jour un seul poids, et un bref réglage fin à la longueur cible élimine l'écart restant (exercice :exref:`ex_positional-information-position-interpolation`).

<!--en:30ac03ff-->
## Résumé

<!--en:767d02ff-->
L'auto-attention non masquée est équivariante par permutation et vérifie $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$ pour toute permutation $\boldsymbol{\Pi}$ des jetons. Les plongements positionnels additifs (appris ou sinusoïdaux) brisent cette symétrie dès l'entrée, mais introduisent des termes croisés contenu-position liés aux indices absolus et se dégradent au-delà de la longueur d'entraînement. Exiger que les scores d'attention ne dépendent que du décalage relatif $j - i$ impose des rotations planes orthogonales sur les requêtes et les clés (RoPE), tandis qu'*ALiBi* soustrait par tête une pénalité linéaire de distance $-m_h(i - j)$. Au-delà de la fenêtre d'entraînement, RoPE se dégrade spécifiquement sur les paires de coordonnées de basse fréquence dont la longueur d'onde excède la longueur d'entraînement, et interpoler sélectivement ces paires lentes tout en laissant intactes les paires de haute fréquence restaure les performances à long contexte.

<!--en:2294243a-->
## Exercices

<!--en:f3b22fbe-->
1. **Positions distinctes, codes distincts.** Soit $\mathbf{p}_i$ la ligne $i$ de la table sinusoïdale de l':eqref:`eq_sinusoidal-def` de largeur $d$, associée aux fréquences $\omega_m = 1/10000^{2m/d}$.
    1. Montrez que
       $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m),$$
       déduisez-en $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|^2$ et concluez que ces deux quantités ne dépendent que du décalage $\delta$.
    1. Déduisez-en que $\mathbf{p}_i = \mathbf{p}_{i'}$ seulement si $(i - i')\,\omega_m$ est un multiple de $2\pi$ pour tout $m$, et que deux positions entières distinctes ne partagent jamais la même ligne, quelle que soit la valeur de `max_len`.
    1. La paire la plus rapide a pour période $2\pi$ ; elle se répète donc presque aux décalages entiers proches des multiples de $2\pi$. Trouvez le décalage $\delta < 512$ pour lequel son angle s'approche le plus d'un multiple de $2\pi$, et donnez l'angle résiduel. Pour $d = 32$, comparez $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|$ en ce décalage à sa valeur pour $\delta = 1$, précisez quelles paires maintiennent séparées les deux positions de cette quasi-répétition, et reliez votre réponse au compteur binaire de la :numref:`subsec_pos-sinusoidal`.
   :exlabel:`ex_positional-information-distinct-positions-distinct-codes`

<!--en:0de0f84e-->
1. **Codes additifs dans le score.** Avec l'encodage additif de la :numref:`subsec_pos-sinusoidal`, une tête de première couche évalue les entrées aux positions $i$ et $j$ au moyen des quatre termes de l':eqref:`eq_pos-four-terms`, avec $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$.
    1. Soit $\mathbf{J}$ la rotation plane d'angle $\pi/2$. À l'aide de l':eqref:`eq_sinusoidal-rotation`, montrez que le terme position-position $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ ne dépend que de $j - i$ lorsque $\mathbf{A}$ est diagonale par blocs avec des blocs $2 \times 2$ de la forme $a_m \mathbf{I} + b_m \mathbf{J}$, un par paire de fréquences. L'exercice :exref:`ex_positional-information-distinct-positions-distinct-codes` traite le cas $\mathbf{A} = \mathbf{I}$. Montrez ensuite qu'un seul coefficient non nul de $\mathbf{A}$ couplant deux paires de fréquences différentes détruit cette propriété.
    1. Déterminez à quelle condition le terme contenu-position $\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j$ reste inchangé pour toute translation de $j$. Utilisez cette réponse pour expliquer la variation de score de l'encodage additif dans le test de translation de la :numref:`subsec_pos-rope`, ainsi que l'absence de terme contenu-position dans RoPE.
   :exlabel:`ex_positional-information-additive-codes`

<!--en:b50c4679-->
1. [code] **Où échoue l'extrapolation.** Les perplexités de la :numref:`subsec_pos-experiment` au contexte 512 moyennent la perte sur toutes les positions de chaque séquence.
    1. Vérifiez numériquement que, dans chacun des cinq modèles, les logits aux positions 0 à 127 d'une séquence de longueur 512 coïncident, aux erreurs d'arrondi en virgule flottante près, avec ceux calculés à partir de ses 128 premiers jetons seuls. Quelles deux propriétés de `TinyCharLM` garantissent ce résultat pour chaque schéma ?
    1. Calculez la perte de validation à chaque position des séquences de longueur 512 pour les cinq modèles, moyennez-la sur des fenêtres de 16 positions et tracez-la en fonction de la position. Pour chaque schéma, à quel endroit la courbe quitte-t-elle le niveau qu'elle maintient en dessous de la position 128, et la perte subit-elle un saut brutal à la position 128 ou croît-elle progressivement ?
    1. Restreignez chaque requête de `models['rope']` aux 128 clés les plus récentes, elle-même comprise, en ajoutant une contrainte de bande au masque causal dans une sous-classe qui redéfinit `attend`, copiez-y les poids entraînés et répétez la mesure. Comparez la courbe fenêtrée au-delà de la position 128 à la courbe non fenêtrée en deçà. Les décalages supérieurs à 127 expliquent-ils la dégradation de RoPE au contexte 512 ?
   :exlabel:`ex_positional-information-where-extrapolation-fails`

<!--en:dcdade14-->
1. **Biais préservant la symétrie.** ● Supposons qu'une matrice fixe $\mathbf{B} \in \mathbb{R}^{n \times n}$ soit ajoutée à la matrice de scores $\mathbf{S}$ de la démonstration avant le softmax, de sorte que la couche d'auto-attention (:numref:`sec_multihead-attention`) calcule $\mathrm{softmax}(\mathbf{S} + \mathbf{B})\, \mathbf{X}\mathbf{W}_v$.
    1. Montrez que la proposition reste vraie pour toute matrice de permutation $\boldsymbol{\Pi}$ vérifiant $\boldsymbol{\Pi}^\top \mathbf{B}
       \boldsymbol{\Pi} = \mathbf{B}$.
    1. Trouvez toutes les matrices $\mathbf{B}$ qui vérifient cette condition pour toute permutation, et décrivez comment chacune d'elles modifie les poids d'attention.
    1. Sans le masque causal, le biais ALiBi de l':eqref:`eq_alibi-def` s'étend symétriquement en $B_{ij} = -m_h\,|i - j|$. Déterminez les permutations qui préservent cette matrice, et indiquez ce que ce résultat implique pour une couche non masquée qui reçoit ce biais sans aucun autre signal positionnel. Expliquez pourquoi la version causale d'ALiBi de l':eqref:`eq_alibi-def` ne partage pas cette symétrie.

<!--en:2d2411b9-->
1. **Préférence de décalage dans RoPE.** ● Découpez une requête $\mathbf{q}$ et une clé $\mathbf{k}$ selon les $d_h/2$ paires bidimensionnelles $\mathbf{q}^{(m)},
   \mathbf{k}^{(m)} \in \mathbb{R}^2$ sur lesquelles agit l':eqref:`eq_rope-def`, et notez $\delta = j - i$ le décalage de la position de clé $j$ par rapport à la position de requête $i$.
    1. Montrez que le score RoPE de l':eqref:`eq_rope-goal` est égal à
       $$\sum_{m=0}^{d_h/2-1} \|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\| \cos(\delta\,\omega_m - \psi_m),$$
       où $\psi_m$ est l'angle orienté de $\mathbf{k}^{(m)}$ vers $\mathbf{q}^{(m)}$ (l'angle $\varphi$ de la :numref:`fig_rope-rotation` affecté du signe opposé).
    1. Choisissez les angles $\psi_m$ de façon que chaque paire apporte sa contribution maximale au décalage $\delta = -1$, correspondant au jeton précédent. Lorsque tous les produits $\|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\|$ valent $c$, montrez que le score, vu comme fonction de $\delta$, est égal à $c$ fois une copie translatée du produit scalaire $\mathbf{p}_i^\top
       \mathbf{p}_{i+\delta}$ de l'exercice :exref:`ex_positional-information-distinct-positions-distinct-codes` pour une table sinusoïdale de largeur $d_h$.
    1. Prenez $d_h = 32$ et la requête à la position 127, qui porte attention aux décalages $\delta = -127, \ldots, 0$. Supposons les logits d'attention égaux à ces scores, le facteur $1/\sqrt{d_h}$ étant absorbé dans $c$. Déterminez la valeur de $c$ pour laquelle le décalage $-1$ reçoit la moitié du poids du softmax, et identifiez les décalages qui entrent le plus en concurrence avec lui. Quelles paires fixent l'écart entre le score en $-1$ et les scores de ses voisins immédiats ?
   :exlabel:`ex_positional-information-offset-preference-rope`

<!--en:317a171f-->
1. [extended] **Interpolation positionnelle.** ● La dernière cellule de la :numref:`subsec_pos-context-extension` remet à l'échelle les angles des modèles RoPE entraînés sans aucun réentraînement. Cet exercice explique ce résultat, y ajoute le changement de base de la mise à l'échelle de type NTK et complète la méthode par un réglage fin.
    1. Montrez qu'une paire qui accomplit un tour complet parmi les décalages d'entraînement de 0 à 127 a déjà rencontré, à $\omega_m/2$ près modulo $2\pi$, tout angle produit par un décalage plus long. Calculez l'écart de l'exercice :exref:`ex_positional-information-offset-preference-rope` entre le score au décalage $-1$ et les scores de ses voisins pour $d_h = 32$, avant remise à l'échelle, après remise à l'échelle uniforme par $128/512$, et après remise à l'échelle des seules paires dont la période dépasse 128 positions. Reliez ce résultat aux perplexités obtenues au contexte 128 dans la cellule.
    1. Montrez que la base $b' = b\, s^{d_h/(d_h-2)}$ laisse $\omega_0$ inchangé et divise $\omega_{d_h/2-1}$ par $s$. Affectez cette base à `rope_base` dans `models['rope']` pour $s = 4$, évaluez à 128, 256 et 512 sans entraînement, et comparez avec les deux remises à l'échelle de la cellule.
    1. Effectuez un réglage fin pendant quelques centaines de pas au contexte 512 sur `d2l.WikiText103(batch_size=16, num_steps=512)` pour chacune des deux remises à l'échelle de la cellule, en partant à chaque fois d'une copie du modèle entraîné `models['rope']`. Réévaluez à 128, 256 et 512, puis comparez avec le modèle sans remise à l'échelle et avec le modèle ALiBi de l'expérience de la :numref:`subsec_pos-experiment` aux mêmes longueurs.
   :exlabel:`ex_positional-information-position-interpolation`

<!--en:b1c6e1ed-->
[Discussions](https://d2l.discourse.group/t/36771)

<!--en:5b235496-->
Information positionnelle : encodages sinusoïdaux, appris, RoPE et ALiBi<br>**équivariance par permutation · plongements absolus · plongements rotatifs (RoPE) · ALiBi et NoPE · extrapolation en longueur**

<!--en:7169724b-->
::: {.slide title="Pourquoi l'auto-attention seule est aveugle à l'ordre des mots"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:04bc160b-->
- **Cécité à l'ordre :** les phrases *« dog bites man »* et *« man bites dog »* contiennent les trois mêmes mots ; traversant une auto-attention non masquée, elles produisent exactement les mêmes vecteurs de sortie à des positions permutées.

<!--en:7ffa190c-->
- **Le défi de l'extrapolation en longueur :** des modèles comme GPT-2 small apprennent une table fixe de $1{,}024$ vecteurs de position ; le jeton $1{,}025$ n'a aucune représentation entraînée.

<!--en:75d51c34-->
- **Objectif :** injecter une information positionnelle qui préserve la distance relative et se généralise au-delà de la longueur de contexte d'entraînement.

<!--en:5339050d-->
::: {.slide title="Proposition : l'auto-attention non masquée est équivariante"}

<!--en:2eb43f08-->
[Symétrie par permutation]{.kicker}

<!--en:8d858e88-->
- **Équivariance par permutation :** pour toute matrice de permutation $\boldsymbol{\Pi}$ de taille $n \times n$ ($\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$) :
  $$f(\boldsymbol{\Pi}\mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$$

<!--en:4d6468e6-->
- **Mécanisme en quatre étapes :** les projections par ligne commutent avec $\boldsymbol{\Pi}$, les scores deviennent $\boldsymbol{\Pi}\mathbf{S}\boldsymbol{\Pi}^\top$, le softmax par ligne préserve $\boldsymbol{\Pi}\mathbf{A}\boldsymbol{\Pi}^\top$ et le produit par $\boldsymbol{\Pi}\mathbf{V}$ simplifie $\boldsymbol{\Pi}^\top\boldsymbol{\Pi} = \mathbf{I}$.

<!--en:06011a8a-->
- **Invariance en profondeur :** empiler un nombre quelconque de couches d'attention non masquée et de MLP préserve l'équivariance par permutation.

<!--en:916900c4-->
::: {.slide title="Vérifier en code l'équivariance par permutation"}

<!--en:7484a6ca-->
[Vérification empirique]{.kicker}

<!--en:5b455e43-->
Faire passer $8$ vecteurs de jetons aléatoires dans une couche `MultiHeadAttention` à $4$ têtes avant et après une permutation aléatoire produit des sorties identiques à l'arrondi `float32` près :

<!--en:0a33d6a6-->
Un **masque causal** brise la symétrie par permutation même sans vecteurs de position (**NoPE**), puisque la requête $i$ calcule une moyenne sur $i + 1$ prédécesseurs.

<!--en:be01a357-->
::: {.slide title="Plongements positionnels absolus : tables apprises"}

<!--en:542058a6-->
[Encodages absolus]{.kicker}

<!--en:5b60b768-->
- **Brisure de symétrie à l'entrée :** ajouter un vecteur de position $\mathbf{p}_i \in \mathbb{R}^d$ (ligne $i$ de $\mathbf{P}$) à chaque jeton $\mathbf{x}_i$ brise l'équivariance :
  $$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$$

<!--en:832853f3-->
- **Tables de positions apprises (BERT, GPT-2) :** traitent $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ comme une matrice libre de paramètres.

<!--en:d32a8900-->
- **Échec d'extrapolation par gradient nul :** après entraînement à la longueur $L = 128$, les lignes $128, \ldots, L_{\max}-1$ n'ont reçu aucun gradient et restent du bruit aléatoire.

<!--en:7107bb2b-->
::: {.slide title="Encodages positionnels sinusoïdaux multi-fréquences"}

<!--en:385c3c56-->
[Codes absolus déterministes]{.kicker}

<!--en:07d2de36-->
- Vaswani et al. (2017) remplissent la ligne $i$ de $\mathbf{P} \in \mathbb{R}^{n \times d}$ de sinus et cosinus à $d/2$ fréquences géométriques $\omega_m = 10000^{-2m/d}$ :
  $$p_{i, 2m} = \sin(i\,\omega_m)$$
  $$p_{i, 2m+1} = \cos(i\,\omega_m)$$

<!--en:a76addc7-->
- **Longueurs d'onde géométriques :** les périodes $2\pi / \omega_m$ croissent de $2\pi \approx 6.28$ jetons ($m = 0$) vers $2\pi \times 10^4$ jetons (environ $35{,}000$ en $m = d/2 - 1$ pour $d = 32$).

<!--en:a9bd3a1d-->
::: {.slide title="Les sinusoïdes comme compteur binaire continu"}

<!--en:50843f62-->
[Géométrie multi-échelle]{.kicker}

<!--en:5d4fefb7-->
- **Compteur binaire continu :** en binaire, le bit de poids faible alterne à chaque pas, le suivant tous les $2$ pas, puis tous les $4$ pas. Les paires de colonnes sinusoïdales font de même de façon continue sur le cercle unité.

<!--en:ca38b7ce-->
- **Produit scalaire fonction du seul décalage :** le produit scalaire entre deux lignes sinusoïdales ne dépend que de leur décalage relatif $\delta$ :
  $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m)$$

<!--en:5769ecc9-->
::: {.slide title="Décalages de position vus comme rotations planes 2×2"}

<!--en:1c761583-->
[Identité trigonométrique de décalage]{.kicker}

<!--en:0920a24c-->
- **Opérateur linéaire de décalage :** par addition des angles, le décalage $i \mapsto i + \delta$ applique une rotation $2 \times 2$ dépendant *uniquement* de $\delta$ :
  $$\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix} \begin{bmatrix} \sin(i \omega_m) \\ \cos(i \omega_m) \end{bmatrix} = \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}$$

<!--en:0a82d622-->
- **Les décalages relatifs résident dans $\mathbf{P}$ :** pour chaque paire fréquentielle $m$, le code en $i + \delta$ est une rotation linéaire fixe du code en $i$.

<!--en:b6e30302-->
::: {.slide title="Pourquoi l'addition de vecteurs de position pollue le score"}

<!--en:80cb6803-->
[Le développement à quatre termes]{.kicker}

<!--en:e5f0f791-->
- **Développer $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$** avec $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$ fait apparaître quatre termes bilinéaires.

<!--en:4883efba-->
- **Couplage absolu des termes croisés :** les termes croisés $\mathbf{x}_i^\top \mathbf{A}\,\mathbf{p}_j$ et $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{x}_j$ couplent directement le contenu des jetons aux vecteurs de position *absolue* et varient dès que $i$ et $j$ sont translatés ensemble.

<!--en:5edffb21-->
- **Mélange inter-fréquences :** même $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{p}_j$ perd l'invariance par translation lorsque $\mathbf{A}$ mélange différentes paires de fréquences.

<!--en:3d021a65-->
::: {.slide title="Établir RoPE à partir de l'invariance au décalage relatif"}

<!--en:973e861d-->
[Plongements positionnels rotatifs (RoPE)]{.kicker}

<!--en:07b02b83-->
Au lieu d'ajouter $\mathbf{p}_i$ à $\mathbf{x}_i$, les **plongements positionnels rotatifs** (Su et al., 2021) transforment les requêtes et les clés de manière *multiplicative* via des matrices $\mathbf{R}_i$ afin que tout produit scalaire ne dépende que de $j - i$ :

<!--en:766f7427-->
- **1. Identité en zéro ($i = j = 0$) :** $\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$ ; l'hypothèse de plein rang impose $\mathbf{R}_0 = \mathbf{I}$.

<!--en:73702c1b-->
- **2. Orthogonalité ($i = j$) :** $\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{R}_0 = \mathbf{I}$, de sorte que chaque $\mathbf{R}_i$ est orthogonale et préserve la norme des requêtes et clés.

<!--en:220abbf2-->
- **3. Morphisme de groupes :** $\mathbf{R}_{-i} = \mathbf{R}_i^\top$ et $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$, ce qui impose $\mathbf{R}_i = \mathbf{R}_1^i$ (puissances d'un unique générateur orthogonal $\mathbf{R}_1$, décomposable en rotations planes $2 \times 2$).

<!--en:adbef69c-->
::: {.slide title="RoPE : rotations planes 2×2 diagonales par blocs"}

<!--en:1f4fdb09-->
[Géométrie de RoPE]{.kicker}

<!--en:03977158-->
- Partitionner $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_h}$ en $d_h/2$ paires de coordonnées $(2m, 2m+1)$ et faire tourner la paire $m$ à la position $i$ de l'angle $i\,\omega_m$ avec $\omega_m = 10000^{-2m/d_h}$ :
  $$R(i\omega_m) = \begin{bmatrix} \cos(i\omega_m) & -\sin(i\omega_m) \\ \sin(i\omega_m) & \cos(i\omega_m) \end{bmatrix}$$

<!--en:cdc192dd-->
- **Invariance par translation :** décaler les deux positions de $+3$ fait tourner $\mathbf{q}$ et $\mathbf{k}$ exactement du même angle $3\omega_m$, laissant inchangés l'angle qui les sépare et leur produit scalaire.

<!--en:efdf3e51-->
- **Valeurs non tournées :** seules les requêtes et les clés subissent une rotation, ce qui préserve l'invariance par translation des vecteurs de valeurs.

<!--en:7456c787-->
![RoPE fait tourner chaque paire 2D de caractéristiques d'un angle proportionnel à la position, préservant les angles relatifs par translation.](../img/mdl-attention-rope-rotation.svg){.nostretch width=100%}

<!--en:fce52cc3-->
::: {.slide title="Implémenter RoPE et tester l'invariance par translation"}

<!--en:8e3495db-->
[Code et vérification]{.kicker}

<!--en:a2f437e0-->
- `rope` sépare les coordonnées paires (`0::2`) et impaires (`1::2`), applique la rotation $2 \times 2$ à l'aide d'angles calculés en `float32` puis convertis en `x.dtype`, et réentrelace les paires.

<!--en:60825335-->
- Décaler les $32$ positions de $1$, $17$ ou $480$ ne modifie les scores RoPE qu'à hauteur de l'arrondi `float32` ($\sim 10^{-6}$ à $10^{-5}$), alors que les scores sinusoïdaux additifs varient de $2.7$.

<!--en:12c12710-->
::: {.slide title="Pénalités de distance (ALiBi) et masque seul (NoPE)"}

<!--en:a58c6a2f-->
[Schémas alternatifs]{.kicker}

<!--en:97ca71f3-->
- **ALiBi (Press et al., 2022) :** soustrait une pénalité linéaire de distance aux scores causaux avant softmax dans la tête $h$ :
  $$\mathrm{score}_{ij}^{(h)} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \quad m_h = 2^{-8h/H}$$

<!--en:f7b00ff2-->
- **Pentes multi-horizons :** les têtes à forte pente ($m_1 = 1/4$) se concentrent localement, tandis que les têtes à faible pente ($m_4 = 1/256$) intègrent un contexte large.

<!--en:6642e74d-->
- **NoPE (Kazemnejad et al., 2023) :** s'appuie uniquement sur le masque causal (exposant $i + 1$ clés à la position $i$) pour briser la symétrie.

<!--en:d2cd6ea1-->
::: {.slide title="Cinq schémas positionnels dans TinyCharLM"}

<!--en:d1dbc8f7-->
[Architecture expérimentale]{.kicker}

<!--en:02e9aeb1-->
- **Modèle de référence (`TinyCharLM`) :** modèle de langage par octets à deux blocs d'attention seule ($d = 128, H = 4, d_h = 32$, tête de sortie à poids partagés) entraîné sur WikiText-103 à $n = 128$.

<!--en:206e2518-->
- **Schémas à l'entrée (`learned`, `sinusoidal`) :** ajoutent une seule fois les vecteurs de position dans `embed(X)`.

<!--en:4bb9935a-->
- **Schémas dans la couche d'attention (`rope`, `alibi`, `none`) :** laissent les plongements intacts et agissent dans l'appel `attend` de chaque bloc.

<!--en:f19504de-->
::: {.slide title="Implémenter embed, alibi et attend"}

<!--en:0b473ed6-->
[Implémentation de TinyCharLM]{.kicker}

<!--en:285cd9c6-->
RoPE fait tourner `q` et `k` dans chaque bloc ; ALiBi ajoute le biais `-m_h * (i - j)` aux scores :

<!--en:aebe575f-->
::: {.slide title="Entraîner court (128), évaluer long (128, 256, 512)"}

<!--en:4934aaaa-->
[Banc d'essai d'extrapolation]{.kicker}

<!--en:4e1116ab-->
Après l'entraînement de $3$ graines de chaque schéma pendant $3{,}000$ pas d'AdamW au contexte $n = 128$, évaluation de la perplexité par octet sur les mêmes octets de validation de WikiText-103 regroupés en fenêtres de $n \in \{128, 256, 512\}$ :

<!--en:d504b150-->
::: {.slide title="Analyser la perplexité en domaine et hors domaine"}

<!--en:de1bc839-->
[Pourquoi l'extrapolation échoue]{.kicker}

<!--en:f8f859e3-->
Comme le masquage causal garantit que les positions $0 \ldots 127$ calculent des logits identiques quelle que soit la longueur totale de la fenêtre, toute hausse de perplexité pour $n \in \{256, 512\}$ provient des positions $\ge 128$ :

<!--en:0f2a51f8-->
- **RoPE domine en domaine ($7.3$ à $n = 128$) mais se dégrade à $512$ ($\approx 27$) :** les rotations pures par décalage procurent le meilleur biais inductif dans la fenêtre entraînée, mais aux décalages $> 127$ les paires de basse fréquence tournent vers des secteurs angulaires inédits.

<!--en:041727e7-->
- **Appris ($9.6 \to 20$ à $25$) et sinusoïdal ($\approx 9.7 \to \approx 15.5$) :** les plongements appris rencontrent les lignes aléatoires non entraînées $128 \ldots 511$ ; les colonnes sinusoïdales lentes prennent des combinaisons inédites qui perturbent les termes croisés contenu-position.

<!--en:b7f585cf-->
- **NoPE plafonne au niveau du bigramme d'octets ($11.6$) :** sans code positionnel explicite, un modèle à deux blocs d'attention seule prédit presque exclusivement à partir de l'octet courant du flux résiduel.

<!--en:7b6c3b50-->
::: {.slide title="Piège : une perplexité plate prouve-t-elle l'usage du long contexte ?"}

<!--en:866a7db4-->
[Sonder ALiBi au-delà de la fenêtre]{.kicker}

<!--en:6ba9a296-->
La perplexité d'ALiBi reste parfaitement stable à $\approx 9.9$ de $n = 128$ à $n = 512$. ALiBi extrait-il réellement de l'information utile des octets situés $\ge 128$ positions en arrière, ou se contente-t-il de les ignorer ?

<!--en:2fe4c0bc-->
**Note diagnostique :** masquer strictement toutes les clés à distance $\ge 128$ (`WindowedALiBi`) laisse inchangée la perplexité d'ALiBi à $512$ ($9.9$). Les têtes raides ($1, 2$) attribuent un poids $0.000$ au-delà de $128$, tandis que les têtes douces ($3, 4$) calculent une moyenne large de récence. Une courbe d'extrapolation plate montre qu'un schéma *évite de se briser* sur les clés distantes, non qu'il y *récupère* de l'information.

<!--en:b42514ca-->
::: {.slide title="Pourquoi RoPE se dégrade : paires de fréquences rapides et lentes"}

<!--en:ef8b95ed-->
[Décomposition fréquentielle]{.kicker}

<!--en:92dc3930-->
- **6 paires rapides ($m = 0 \ldots 5$, périodes $\le 112 < 128$) :** effectuent des tours complets de $2\pi$ dans la fenêtre d'entraînement de $128$ octets ; tout angle au décalage $400$ a déjà été observé modulo $2\pi$.

<!--en:e41f760c-->
- **10 paires lentes ($m = 6 \ldots 15$, périodes de $199$ à $35{,}000 > 128$) :** tournent vers des régions angulaires inédites à $n = 512$, corrompant les produits scalaires QK.

<!--en:cdda6d8a-->
- **Rééchelonnement sélectif des paires lentes :** maintenir les paires rapides à l'échelle $1.0$ (préservant les phases locales entre octets) et multiplier uniquement les paires lentes par $128/512 = 0.25$.

<!--en:821a05f7-->
::: {.slide title="Extension de contexte sans réentraînement par réduction des paires lentes"}

<!--en:880d147a-->
[Interpolation sélective]{.kicker}

<!--en:4e52af0e-->
Laisser intactes les $6$ paires rapides (`scale = 1.0`) et multiplier *uniquement* les $10$ paires lentes par $128/512 = 0.25$ ramène la perplexité à longueur $512$ de $\approx 27$ à $\approx 9$ **sans mettre à jour un seul poids du modèle** :

<!--en:d280c1fc-->
Réduire uniformément toutes les paires (`all pairs`) sans réglage fin détruit la résolution locale entre octets à toutes les longueurs ($\sim 40\text{--}41$ de perplexité, pire qu'un bigramme), tandis que la mise à l'échelle sélective préserve les phases locales et ne comprime que les angles lents hors distribution.

<!--en:62ac33bb-->
::: {.slide title="Recettes de production : YaRN et mise à l'échelle de type NTK"}

<!--en:5ab26556-->
[Ingénierie des LLM à long contexte]{.kicker}

<!--en:6fc3f2cc-->
Les modèles de langage modernes à poids ouverts étendent les contextes RoPE de $4\text{K}$/$8\text{K}$ à $128\text{K}+$ grâce à deux techniques voisines de mise à l'échelle des fréquences :

<!--en:5704506c-->
- **Changement de base de type NTK :** remplace la base RoPE $b = 10000$ par $b' = b \cdot s^{d_h / (d_h - 2)}$ pour un facteur d'extension de contexte $s = L_{\textrm{new}} / L_{\textrm{train}}$.
  - La paire $m = 0$ conserve la fréquence $\omega_0 = (b')^0 = 1$ radian/jeton (résolution locale préservée).
  - La paire la plus lente $m = (d_h - 2)/2$ voit sa fréquence divisée par $(b'/b)^{(d_h-2)/d_h} = s$, faisant tenir le contexte $s$ fois plus long dans son arc angulaire entraîné.

<!--en:6d49bda8-->
- **YaRN (Yet another RoPE extensioN, Peng et al., 2024) :** garde les fréquences rapides inchangées ($\text{scale} = 1$), interpole linéairement les fréquences lentes ($\text{scale} = 1/s$), raccorde les fréquences intermédiaires par une rampe lisse et applique un facteur de température au softmax, suivi d'un bref réglage fin.

<!--en:2c379d9a-->
::: {.slide title="Vérification des acquis : symétrie, RoPE et extrapolation"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:fbc3c5d2-->
Vérifier la maîtrise des encodages positionnels et de l'extension de contexte :

<!--en:b47fd322-->
1. **Angle relatif dans RoPE :** la paire $m = 0$ tourne de $\omega_0 = 1\text{ rad/token}$. Si une requête et une clé partagent le même vecteur initial sur la paire $0$, quel angle sépare leurs vecteurs de paire $0$ lorsque la requête est en $i = 3$ et la clé en $j = 5$ ? Et lorsque $i = 1{,}003$ et $j = 1{,}005$ ?

<!--en:0dc7c8f7-->
2. **Termes croisés additifs :** dans $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$, quels termes changent lorsqu'on décale les deux jetons de $+17$ positions ($i \mapsto i+17$, $j \mapsto j+17$) ?

<!--en:463de279-->
3. **Calcul de base de type NTK :** pour étendre une tête de largeur $d_h = 64$ de $4\text{K}$ à $16\text{K}$ jetons ($s = 4$) par mise à l'échelle de type NTK à partir de la base $b = 10{,}000$, quelle est la nouvelle base $b'$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:2f75b359-->
1. **$2\text{ radians}$ dans les deux cas** ($(5 - 3)\omega_0 = (1005 - 1003)\omega_0 = 2$). Seul le décalage relatif $j - i$ influe sur l'angle et le produit scalaire.

<!--en:464c366f-->
2. **Les termes croisés contenu-position** $\mathbf{x}_i^\top\mathbf{A}\mathbf{p}_j$ et $\mathbf{p}_i^\top\mathbf{A}\mathbf{x}_j$ (ainsi que $\mathbf{p}_i^\top\mathbf{A}\mathbf{p}_j$, sauf si $\mathbf{A}$ est diagonale par blocs de rotations-homothéties $2 \times 2$).

<!--en:88789151-->
3. **$b' = 10{,}000 \times 4^{64/62} \approx 41{,}826$**, ce qui maintient $\omega_0 = 1$ inchangé tout en divisant la fréquence la plus lente $\omega_{31}$ par $4$.

<!--en:963d3627-->
::: {.slide title="Résumé : l'information positionnelle dans l'attention"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:037bce8a-->
| Schéma | Règle d'injection | Invariant au décalage relatif ? | PPL en domaine ($128$) | PPL extrap. ($512$) | Force principale et limite |

<!--en:771888a7-->
| **NoPE** | Masque causal $j \le i$ seul | s. o. | $\approx 11.7$ | $\approx 11.8$ | Surcoût nul, mais faible résolution positionnelle à faible profondeur |

<!--en:037bbfdf-->
| **Appris** | $\mathbf{x}_i + \mathbf{p}_i$ (table entraînable) | Non | $9.6$ | $20$ à $25$ | Simple et flexible en domaine ; les lignes $\ge L_{\textrm{train}}$ ont un gradient nul |

<!--en:aa6ceb2c-->
| **Sinusoïdal** | $\mathbf{x}_i + \mathbf{p}_i/\sqrt{d}$ (sinusoïdes fixes) | Non (termes croisés) | $\approx 9.7$ | $\approx 15.5$ | Compteur sans paramètres ; les termes croisés additifs varient par translation |

<!--en:c5d3ea58-->
| **ALiBi** | $s_{ij} - m_h(i - j)$ | Oui | $\approx 10$ | **$9.9$** | Extrapolation plate par biais de récence ; atténue les clés lointaines |

<!--en:e797bed4-->
| **RoPE** | $(\mathbf{R}_i\mathbf{q}_i)^\top(\mathbf{R}_j\mathbf{k}_j) = \mathbf{q}_i^\top\mathbf{R}_{j-i}\mathbf{k}_j$ | **Oui (exact)** | **$7.3$** | $\approx 27 \to \mathbf{\approx 9}^*$ | Meilleure qualité en domaine ; $*$la réduction des paires lentes / YaRN répare les longs contextes |
