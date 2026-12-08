<!--en:f389f79e-->
# Le bloc de transformeur

<!--en:243267c5-->
L'auto-attention (:numref:`chap_attention`) mélange l'information entre les positions d'une séquence : la sortie de chaque jeton est une moyenne pondérée des vecteurs de valeurs issus des positions sur lesquelles il porte son attention. Prise isolément, une couche d'attention n'applique toutefois que des projections linéaires ($W_Q, W_K, W_V, W_O$) autour de cette somme pondérée. Sans non-linéarité position par position, connexions résiduelles ni normalisation, un empilement de couches d'attention ne peut ni construire de caractéristiques hiérarchiques par jeton ni propager les signaux de manière fiable à travers des dizaines de couches.

<!--en:dd0fd990-->
Le **bloc de transformeur** :cite:`Vaswani.Shazeer.Parmar.ea.2017` associe l'attention multi-têtes à un **réseau à propagation avant (FFN)** position par position, entoure chaque sous-couche d'une **connexion résiduelle** additive :cite:`He.Zhang.Ren.ea.2016` et stabilise les activations au moyen d'une **normalisation par couche** (:numref:`fig_transformer-block`). Trois évolutions majeures distinguent les blocs modernes du transformeur original de 2017 :

<!--en:b735c7dc-->
1. **Placement de la normalisation :** déplacer la normalisation depuis le flux résiduel lui-même, en **post-normalisation** (post-norm), vers l'entrée de chaque sous-couche, en **pré-normalisation** (pre-norm), préserve un chemin identité non atténué en profondeur.

<!--en:e85f95c2-->
2. **Forme de la normalisation :** remplacer `LayerNorm` centrée sur la moyenne par la normalisation par moyenne quadratique (**`RMSNorm`**) et une **normalisation requêtes-clés (`QK-Norm`)** facultative par tête borne les activations et les logits d'attention avec un moindre coût en bande passante mémoire.

<!--en:9135e9ae-->
3. **Réseaux à propagation avant à portes :** remplacer le MLP ReLU/GELU à deux matrices ($d_{\textrm{ff}} = 4d$) par un réseau à portes **`SwiGLU`** ($d_{\textrm{ff}} \approx \frac{8}{3}d$) améliore la qualité des représentations pour exactement le même budget de $8d^2$ paramètres et FLOP.

<!--en:36d515b2-->
## Composants d'un bloc de transformeur

<!--en:4f960f94-->
Un bloc de transformeur opère sur un **flux résiduel** partagé $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$ (:numref:`sec_what-attention-computes`). Plutôt que d'écraser $\mathbf{X}$, deux sous-couches consécutives lisent dans le flux, calculent une mise à jour et réinjectent leur résultat par addition :

<!--en:dcd98a4b-->
- **L'attention multi-têtes (mélange des jetons)** est le seul endroit où les positions de la séquence interagissent : chaque jeton interroge la séquence (:numref:`sec_multihead-attention`) et ajoute à son flux le vecteur de contexte récupéré.

<!--en:76a8fffb-->
- **Le réseau à propagation avant position par position (mélange des canaux)** applique le même MLP indépendamment à chaque vecteur de jeton $\mathbf{x}_i \in \mathbb{R}^d$, transformant les caractéristiques accumulées par l'attention. Environ les deux tiers des paramètres d'un bloc dense résident dans le FFN.

<!--en:dcf28fc1-->
Dans l'agencement en **pré-normalisation** adopté par les transformeurs modernes (:numref:`fig_transformer-block`), chaque sous-couche normalise sa propre entrée avant de calculer sa mise à jour :

<!--en:dc8e315a-->
![Le bloc de transformeur : l'attention et un FFN position par position lisent dans le flux résiduel et y réinjectent leurs résultats. À gauche, l'agencement de 2017 : la normalisation est placée sur le flux lui-même, après chaque addition. À droite, l'agencement moderne : la normalisation se déplace sur chaque branche, et le flux court sans interruption de l'entrée à la sortie.](../img/mdl-transformers-block-anatomy.svg)

<!--en:3e8d0762-->
## Normalisation

<!--en:b8348ffb-->
### Pré-normalisation face à la post-normalisation

<!--en:4e2ee620-->
Le transformeur original de 2017 :cite:`Vaswani.Shazeer.Parmar.ea.2017` ainsi que BERT :cite:`Devlin.Chang.Lee.ea.2018` utilisaient la **post-normalisation**, en plaçant la normalisation *sur le flux résiduel lui-même* après chaque addition :

<!--en:a76eb4ef-->
Pourquoi les architectures modernes sont-elles passées de l':eqref:`eq_postln-block` à l':eqref:`eq_preln-block` ? Nous pouvons observer directement la différence dès l'initialisation, sans effectuer le moindre pas d'entraînement, à l'aide d'un bloc minimal `MiniBlock` dont l'indicateur `pre_norm` bascule entre les deux agencements :

<!--en:bc2135a5-->
### Propagation du signal et effondrement des jetons à l'initialisation

<!--en:11e790d5-->
Considérons le passage d'un lot de vecteurs de jetons aléatoires de variance unité $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times n \times d}$ à travers $L = 32$ blocs fraîchement initialisés. La fonction `signal_stats` ci-dessous tire chaque matrice de poids de la pile indépendamment, selon l'initialisation de Xavier comme dans le transformeur de 2017, ou avec des coefficients $\mathcal{N}(0, \textrm{std}^2)$ lorsque `std` est précisé. À chaque bloc $\ell \in \{1, \dots, L\}$, nous suivons trois grandeurs :

<!--en:bdc8c7f7-->
1. **L'écart-type du flux** sur l'ensemble des coefficients de $\mathbf{X}^{(\ell)}$ ;

<!--en:57f46e3e-->
2. **La dispersion des jetons** (token spread), mesurée par l'écart-type le long des $n$ positions de la séquence (qui s'annule si les $n$ jetons s'effondrent tous sur le même vecteur) ; et

<!--en:50534d1d-->
3. **La norme du gradient des requêtes** $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ rétropropagée depuis une perte scalaire unitaire située au sommet de la pile :

<!--en:c29f371c-->
Pourquoi la post-normalisation fait-elle disparaître la diversité des jetons au fil de la profondeur ? Décomposons chaque jeton entre la part commune à tous les jetons et sa part propre, $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$, où $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ désigne la moyenne sur les $n$ positions (:numref:`fig_mdl-transformers-token-collapse`). À l'initialisation, les poids d'attention sont proches de la loi uniforme, si bien que chaque jeton reçoit quasiment la même mise à jour $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ : les écarts se compensent en moyenne et seule la moyenne est transmise. Chacune des deux projections multiplie le carré de la norme de son entrée par $g^2 = d\sigma^2$, où $\sigma^2$ est la variance d'un coefficient de poids, et le vecteur aléatoire $\mathbf{u}$ est presque orthogonal à $\boldsymbol{\mu}$. L'énergie de la composante partagée croît donc d'un facteur $1 + g^4$, tandis que les écarts demeurent inchangés. La normalisation qui suit ne peut pas corriger ce déséquilibre : elle remet tous les jetons à l'échelle par le même facteur, ce qui rétablit la norme du flux mais non la proportion entre la moyenne et les écarts.

<!--en:9a6bb650-->
![Effondrement des jetons dans un bloc post-normalisé. Chaque jeton se décompose en la moyenne partagée $\boldsymbol{\mu}$ et son écart propre $\boldsymbol{\delta}_i$. Une attention quasi uniforme ajoute la même mise à jour $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ à chaque jeton, de sorte que seule la moyenne croît. La normalisation suivante remet tous les jetons à l'échelle par un même facteur, ce qui contracte les écarts. Tracé pour l'initialisation de Xavier ($g = 1$), où $\mathbf{u}$ a même norme que $\boldsymbol{\mu}$ et où le facteur vaut $1/\sqrt{2}$.](../img/mdl-transformers-token-collapse.svg)

<!--en:1e4e7366-->
Soit $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_i \|\boldsymbol{\delta}_i\|^2$ le rapport entre l'énergie partagée et l'énergie propre aux jetons. Chaque bloc multiplie $\rho$ par $1 + g^4$. La dispersion des jetons, fraction de la norme du flux portée par les écarts, vaut $s = (1 + \rho)^{-1/2}$, et $n$ jetons aléatoires indépendants démarrent à $\rho_0 = 1/(n-1)$. Après $k$ blocs, nous attendons donc

<!--en:f7e9a4c4-->
Dès que la moyenne domine, la dispersion se contracte d'un facteur $1/\sqrt{1 + g^4}$ par bloc, soit $1/\sqrt{2}$ sous l'initialisation de Xavier ($g = 1$). Remarquons que le FFN ne figure pas dans l':eqref:`eq_collapse-rate` : il agit séparément sur chaque jeton et ne distingue pas la moyenne des écarts, de sorte qu'il ne modifie pratiquement pas leur rapport (exercice :exref:`ex_transformer-block-ffn-width-rounding`).

<!--en:6e39a545-->
En pré-normalisation (:eqref:`eq_preln-block`), le flux résiduel n'est jamais divisé par un dénominateur de normalisation : dérouler $L$ blocs donne une somme directe $\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{2L} \mathbf{U}^{(\ell)}$. Comme $2L$ sorties indépendantes de sous-couches ajoutent de la variance au flux, la moyenne quadratique (RMS) du flux pré-normalisé sans mise à l'échelle croît avec la profondeur en $\sqrt{1 + 2\ell\sigma^2}$ (pour maintenir en $O(1)$ la variance totale déposée par les $2L$ sous-couches quelle que soit la profondeur $L$, GPT-2 :cite:`Radford.Wu.Child.ea.2019` multiplie par $1/\sqrt{2L}$ l'écart-type d'initialisation des projections de sortie résiduelle `W_o` et `W_2` de chaque bloc, comme nous l'implémentons à la :numref:`sec_gpt` et le vérifions dans l'exercice :exref:`ex_transformer-block-stream-variance`). Parallèlement, en post-normalisation, BERT :cite:`Devlin.Chang.Lee.ea.2018` ralentit l'effondrement décrit par l':eqref:`eq_collapse-rate` en initialisant tous les poids linéaires avec un écart-type plus faible $\sigma = 0.02$ (de sorte que $g^2 \approx 0.10$ et $g^4 \approx 0.01$ pour $d = 256$). Comparons ces trois configurations (`post-norm`, `pre-norm` et `post-norm, std 0.02`) sur 32 blocs :

<!--en:66cc7b98-->
Nous traçons la dispersion des jetons mesurée à travers les blocs $k = 1, \ldots, 32$ en regard de la prédiction de l':eqref:`eq_collapse-rate` pour les deux branches post-normalisées (en pointillés, avec $n = 64$) :

<!--en:93166c88-->
Sous post-normalisation standard de Xavier (`post-norm`), la dispersion des jetons s'effondre jusqu'à près de zéro ($\sim 10^{-4}$) dès le bloc 32, suivant étroitement la prédiction de l':eqref:`eq_collapse-rate` : tous les jetons de la séquence ont été comprimés en vecteurs quasi identiques. La courbe mesurée passe légèrement sous la courbe en pointillés, ce qui reflète la faible contribution du FFN. Réduire l'échelle d'initialisation en post-normalisation (`post-norm, std 0.02`) ralentit suffisamment la contraction par bloc pour préserver la dispersion des jetons sur 32 blocs. La pré-normalisation (`pre-norm`) n'y échappe pas totalement, puisque ses sous-couches d'attention alimentent elles aussi la moyenne partagée ; mais comme son flux croît avec la profondeur, chaque mise à jour pèse moins que la précédente et la dispersion décroît lentement : plus d'un tiers subsiste après 32 blocs, même à l'échelle de Xavier (la norme RMS du flux croît en revanche en $\sqrt{L}$ si elle n'est pas associée à la mise à l'échelle en $1/\sqrt{2L}$ des projections de sortie ; voir l'exercice :exref:`ex_transformer-block-stream-variance`).

<!--en:f45fd701-->
### Gradients à l'initialisation

<!--en:f7555db1-->
L'effondrement des jetons est une propriété de la passe avant, mais il détermine également quels poids sont en mesure d'apprendre. Nous traçons la norme du gradient $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ de la projection des requêtes en fonction de l'indice de bloc $\ell \in \{1, \dots, 32\}$ :

<!--en:32430eb0-->
Dans `post-norm`, le gradient des requêtes est maximal au bloc 1, autour de $10^{-2}$, et chute vers $10^{-9}$ au bloc 32. C'est l'exact opposé de la disparition du gradient dans un MLP profond, où ce sont les couches les plus éloignées de la perte qui reçoivent le moins de signal. Ici, le gradient ne se perd pas au retour : il disparaît à cause de ce que voient les blocs profonds à l'aller. Dès que les jetons entrant dans un bloc coïncident presque, chaque clé obtient le même score et chaque valeur est identique, si bien qu'une perturbation d'une requête ne change rien à la sortie. Le gradient des requêtes diminue par conséquent comme le carré de la dispersion des jetons – un premier facteur parce que les scores ne diffèrent qu'à travers les écarts $\boldsymbol{\delta}_i$, et un second parce qu'il en va de même des valeurs – et le gradient des clés s'effondre avec lui. Les autres poids ne sont pas touchés : au bloc 32, les gradients de `W_v` et `W_o` présentent le même ordre de grandeur dans `post-norm` et dans `pre-norm` (dernière ligne affichée ci-dessus pour chaque branche).

<!--en:8351bfcd-->
Dans `pre-norm`, le terme identité $I$ de $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(\ell)} = I + \cdots$ achemine le gradient de la perte jusqu'à chaque bloc. Le gradient de ses requêtes n'est pas non plus uniforme : il diminue d'un facteur d'environ 30 sur toute la pile, à mesure que la dispersion des jetons s'atténue lentement. Mais il demeure supérieur à $10^{-3}$ là où la post-normalisation perd plus de six ordres de grandeur. :citet:`xiong2020layer` analysent un autre déséquilibre des transformeurs post-normalisés à l'initialisation, à savoir de forts gradients sur les paramètres proches de la sortie, et montrent que c'est la raison pour laquelle l'entraînement post-normalisé exige un échauffement du taux d'apprentissage tandis que la pré-normalisation s'en passe.

<!--en:bb93ce31-->
### RMSNorm

<!--en:032a9029-->
La couche LayerNorm usuelle (:numref:`sec_batch_norm`) centre chaque vecteur de jeton $\mathbf{x} \in \mathbb{R}^d$ par sa moyenne $\mu = \frac{1}{d}\sum_j x_j$, le divise par son écart-type et lui applique un gain appris $\boldsymbol{\gamma}$ ainsi qu'un biais $\boldsymbol{\beta}$. :citet:`Zhang.Sennrich.2019` ont montré que le centrage sur la moyenne et le biais additif contribuent peu à la stabilité de l'entraînement : l'essentiel est de normaliser la moyenne quadratique. L'abandon de $\mu$ et de $\boldsymbol{\beta}$ conduit à **RMSNorm** :

<!--en:d9879676-->
où $\boldsymbol{\gamma} \in \mathbb{R}^d$ est initialisé à un vecteur de uns et $\epsilon = 10^{-5}$. Comme RMSNorm ne calcule qu'une seule réduction de moyenne des carrés $\frac{1}{d}\sum_j x_j^2$ par jeton au lieu de la moyenne et de la variance, elle effectue moins de réductions mémoire tout en égalant l'exactitude de LayerNorm :

<!--en:cbbe1c47-->
### Normalisation des requêtes et des clés (QK-Norm)

<!--en:beb09a8e-->
La pré-normalisation normalise l'entrée $\mathbf{X}$ qui pénètre dans la sous-couche d'attention, mais à l'intérieur de celle-ci les requêtes $\mathbf{Q} = \textrm{Norm}(\mathbf{X})\mathbf{W}_q$ et les clés $\mathbf{K} = \textrm{Norm}(\mathbf{X})\mathbf{W}_k$ sont multipliées par les matrices de projection apprises $\mathbf{W}_q, \mathbf{W}_k$. Si les valeurs singulières de $\mathbf{W}_q$ et $\mathbf{W}_k$ croissent au cours de l'entraînement, les logits du produit scalaire mis à l'échelle $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ croissent quadratiquement avec l'échelle des poids, poussant la fonction softmax jusqu'à une saturation quasi one-hot où ses gradients s'annulent :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`.

<!--en:37339a69-->
**QK-Norm** applique par tête une `RMSNorm` de largeur $d_h$ à $\mathbf{Q}$ et $\mathbf{K}$ juste avant le calcul des scores d'attention. D'après l'inégalité de Cauchy-Schwarz, le produit scalaire de deux vecteurs de RMS unité est majoré par $d_h$, de sorte que le logit mis à l'échelle $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ est borné en valeur absolue par $\sqrt{d_h}$ (et possède une variance unité pour des directions aléatoires) quelle que soit la croissance de $\|\mathbf{W}_q\|$ et de $\|\mathbf{W}_k\|$ :

<!--en:3cc4f5fd-->
Lorsque $Q$ et $K$ sont multipliés par $\lambda = 4\times$ puis $\lambda = 16\times$ sans QK-Norm, l'écart-type des logits bondit quadratiquement ($\approx 16$ et $\approx 256$) et l'entropie du softmax s'effondre vers zéro ; lorsque `rms_norm` est appliquée à $Q$ et $K$, la dispersion des logits et l'entropie d'attention demeurent totalement invariantes vis-à-vis de l'échelle des poids.

<!--en:ca6d3eb0-->
## Le réseau à propagation avant : de GELU à SwiGLU

<!--en:d639a04d-->
Le réseau à propagation avant du transformeur original est un MLP à deux couches qui étend la largeur de canaux de $d$ à $d_{\textrm{ff}} = 4d$, applique une activation élément par élément ($\textrm{ReLU}$ chez :citet:`Vaswani.Shazeer.Parmar.ea.2017`, $\textrm{GELU}$ dans GPT-2 et BERT), puis reprojette vers $d$ :

<!--en:b0fa6e7c-->
mobilisant ainsi $2 \cdot d \cdot 4d = 8d^2$ paramètres de poids.

<!--en:f916b73a-->
Suivant :citet:`Dauphin.Fan.Auli.ea.2017` et :citet:`Shazeer.2020`, les transformeurs modernes remplacent l':eqref:`eq_ffn` par une unité linéaire à portes **SwiGLU** sans biais, qui prend le produit élément par élément d'une projection de porte activée par $\textrm{SiLU}$, $\mathbf{x}\mathbf{W}_g$ ($\textrm{SiLU}(z) = z \sigma(z)$), et d'une sur-projection linéaire $\mathbf{x}\mathbf{W}_1$ avant de reprojeter vers $\mathbb{R}^d$ au moyen de $\mathbf{W}_2$ :

<!--en:618dc43c-->
Comme `SwiGLU` emploie *trois* matrices de formes $d \times d_{\textrm{ff}}$ ($\mathbf{W}_g, \mathbf{W}_1$) et $d_{\textrm{ff}} \times d$ ($\mathbf{W}_2$), choisir $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ donne $3 d d_{\textrm{ff}} \approx 8d^2$, égalant à la fois le nombre de paramètres et le nombre de FLOP du MLP GELU de largeur $4d$ :

<!--en:68a0e4ca-->
## Un bloc `TransformerBlock` configurable

<!--en:8df01549-->
Nous assemblons à présent `TransformerBlock` en combinant le choix pré-norm ou post-norm (`pre_norm`), `RMSNorm` ou `LayerNorm` (`norm`), le FFN `SwiGLU` ou `GELU` (`act`), l'activation des biais (`bias`), ainsi que les points d'ancrage modulaires `attn_factory` et `ffn_factory` (qui permettront aux sections suivantes d'insérer une attention causale avec RoPE à la :numref:`sec_gpt` ou des couches à mélange d'experts à la :numref:`sec_moe` sans réécrire le bloc) :

<!--en:bb6567af-->
### Nombre de paramètres

<!--en:e774321e-->
La comparaison entre le bloc moderne par défaut (`RMSNorm`, `SwiGLU`, `bias=False`) et les variantes de 2017/GPT-2 (`GELU`, `LayerNorm`, `bias=True`) pour $d = 256, H = 8$ confirme que chaque configuration comporte $\approx 12 d^2 = 786{,}432$ paramètres ($4d^2$ dans l'attention et $8d^2$ dans le FFN) :

<!--en:30ac03ff-->
## Résumé

<!--en:d646c5ec-->
Un **bloc de transformeur** sépare le **mélange des jetons** (attention multi-têtes à travers les positions de la séquence) du **mélange des canaux** (un réseau à propagation avant position par position sur les $d$ caractéristiques), en ajoutant ces deux mises à jour à un flux résiduel partagé. La **pré-normalisation** (:eqref:`eq_preln-block`) normalise uniquement l'entrée de chaque sous-couche et laisse au flux résiduel un chemin identité ininterrompu, tandis que la **post-normalisation** (:eqref:`eq_postln-block`) normalise le flux lui-même ; à l'échelle de Xavier, une pile profonde post-normalisée perd exponentiellement vite les différences entre jetons (:eqref:`eq_collapse-rate`) et affame les gradients des requêtes et des clés de ses blocs supérieurs, alors que la mise à l'échelle en $1/\sqrt{2L}$ des projections de sortie résiduelle de chaque bloc (`W_o` et `W_2`) maintient en $O(1)$ la variance du flux pré-normalisé à toute profondeur $L$. Les blocs modernes associent **RMSNorm** (:eqref:`eq_rmsnorm`), qui s'affranchit de la soustraction de la moyenne et du biais additif de LayerNorm, à une **QK-Norm** par tête afin de borner les logits d'attention par l'inégalité de Cauchy-Schwarz quelle que soit la croissance des poids de projection. Enfin, **SwiGLU** (:eqref:`eq_swiglu`) remplace le réseau à propagation avant à deux matrices de largeur $4d$ par un produit à portes à trois matrices de largeur $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$, respectant le budget de $8d^2$ paramètres et FLOP d'un FFN standard.

<!--en:2294243a-->
## Exercices

<!--en:ede77121-->
1. **Invariance d'échelle de RMSNorm et sa matrice jacobienne.** Soit $\mathbf{y} = \textrm{RMSNorm}(\mathbf{x})$ définie par l':eqref:`eq_rmsnorm` avec $\epsilon = 0$ et $\boldsymbol{\gamma} = \mathbf{1}$.
   1. Montrez que $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$ pour tout scalaire $c > 0$.
   2. Différentiez $\mathbf{y} = \sqrt{d}\, \mathbf{x} / \|\mathbf{x}\|_2$ pour montrer que sa matrice jacobienne vaut $J(\mathbf{x}) = \frac{\sqrt{d}}{\|\mathbf{x}\|_2}\bigl(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^\top}{\|\mathbf{x}\|_2^2}\bigr)$, et vérifiez que $J(\mathbf{x})\mathbf{x} = \mathbf{0}$. Pourquoi toute perturbation radiale colinéaire à $\mathbf{x}$ doit-elle appartenir au noyau de $J(\mathbf{x})$ ?

<!--en:c581ee64-->
2. **Flux résiduel déroulé et chemin identité du gradient.** Numérotez $f_1, f_2, \dots, f_{2L}$ les $2L$ sous-couches d'une pile pré-normalisée à $L$ blocs, les indices impairs désignant les sous-couches d'attention et les indices pairs les sous-couches FFN.
   1. Déroulez l':eqref:`eq_preln-block` afin d'exprimer explicitement $\mathbf{X}^{(L)}$ sous la forme $\mathbf{X}^{(0)} + \sum_{m=1}^{2L} f_m(\textrm{Norm}(\mathbf{X}^{(m-1)/2}))$.
   2. Appliquez la dérivation en chaîne pour écrire $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(0)}$ comme un produit de $2L$ jacobiennes, développez les premiers termes et opposez le terme identité $\mathbf{I}$ obtenu au produit post-normalisé dans lequel chaque facteur est prémultiplié par $J_{\textrm{Norm}}$.

<!--en:a9c38797-->
3. **QK-Norm au sein de `TransformerBlock`.** Écrivez une fonction `attn_factory` qui encapsule `d2l.MultiHeadAttention` et applique par tête une RMSNorm de largeur `d // h` aux requêtes et aux clés avant le calcul des scores d'attention. Vérifiez sur une pile de 16 blocs dont les poids de projection sont multipliés par $4\times$ (ou $16\times$) que l'entropie d'attention demeure minorée loin de zéro.

<!--en:9cad4238-->
4. **Budget de variance du flux en fonction de la profondeur.** En pré-normalisation, chaque sous-couche ajoute une mise à jour au flux résiduel. Modifiez `signal_stats` afin que `W_o` et `W_2` soient tirées avec un écart-type de $0.02/\sqrt{2L}$ et toutes les autres matrices avec un écart-type de $0.02$, puis comparez au cas où toutes les matrices ont un écart-type de $0.02$ pour $L \in \{8, 16, 32, 64\}$. Vérifiez que la norme RMS finale du flux croît avec $L$ sans mise à l'échelle mais demeure proche d'une constante sous la règle en $1/\sqrt{2L}$.
   :exlabel:`ex_transformer-block-stream-variance`

<!--en:b6f90639-->
5. **Taux d'effondrement des jetons.** La prédiction de l':eqref:`eq_collapse-rate` ne comporte aucun facteur lié au FFN, au motif que seule la sous-couche d'attention mélange les jetons entre eux tandis que le FFN agit position par position.
   1. Modifiez `MiniBlock` pour court-circuiter la sous-couche d'attention ($\mathbf{H} = \textrm{Norm}(\mathbf{X})$) de sorte que seul le FFN post-normalisé s'exécute, et relancez `signal_stats(pre_norm=False)` (retirez ses lignes de gradients, puisqu'aucun poids d'attention n'est plus utilisé). Quelle dispersion des jetons subsiste après 32 blocs ?
   2. Court-circuitez à présent le FFN en conservant la sous-couche d'attention. À quel point la dispersion mesurée se rapproche-t-elle de l':eqref:`eq_collapse-rate` en $k = 8, 16, 32$ ?
   3. La pile réduite aux seuls FFN se contracte tout de même légèrement. Quelle propriété de GELU permet à un réseau agissant position par position d'ajouter un petit vecteur commun à tous les jetons ?
   :exlabel:`ex_transformer-block-ffn-width-rounding`

<!--en:3cce5cba-->
[Discussions](https://d2l.discourse.group/t/36774)

<!--en:26de144d-->
Le bloc de transformeur : pré-normalisation, SwiGLU et propagation du signal<br>**flux résiduel · pré-normalisation face à la post-normalisation · effondrement des jetons · RMSNorm et QK-Norm · SwiGLU · décompte en 12d²**

<!--en:ddf34141-->
::: {.slide title="Pourquoi empiler l'attention seule échoue en profondeur"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:3bca3ab5-->
- **Absence de non-linéarité par jeton :** sans FFN position par position entre les couches d'attention, les projections linéaires se réduisent à une unique application de faible rang sur les canaux de chaque jeton.

<!--en:e7849f3e-->
- **Effondrement des jetons et gradients affamés :** empiler $L = 32$ blocs post-normalisés initialisés selon Xavier écrase la dispersion des jetons à $\sim 10^{-4}$ et fait chuter les gradients des requêtes du bloc 32, $\|\partial \mathcal{L} / \partial \mathbf{W}_q^{(32)}\|_F$, à $\sim 10^{-9}$.

<!--en:fd196e07-->
::: {.slide title="Mélange des jetons et mélange des canaux sur un flux résiduel"}

<!--en:37774c41-->
[Anatomie du bloc]{.kicker}

<!--en:a9005933-->
- **Flux résiduel partagé $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$ :** au lieu d'écraser les représentations, chaque sous-couche lit dans le flux, calcule une mise à jour dans $\mathbb{R}^{B \times n \times d}$ et l'y réinjecte.

<!--en:b15b71b1-->
- **Attention multi-têtes (mélange des jetons) :** le *seul* opérateur où les positions de séquence $1, \dots, n$ communiquent ($4d^2$ paramètres).

<!--en:87e27c8f-->
- **FFN position par position (mélange des canaux) :** applique un MLP identique à chaque vecteur de jeton $\mathbf{x}_i \in \mathbb{R}^d$ indépendamment, transformant le contexte agrégé par l'attention ($8d^2$ paramètres, soit les deux tiers du bloc).

<!--en:03cf153e-->
::: {.slide title="Placement de la normalisation : post-norm face à pré-norm"}

<!--en:c0dae5ea-->
[Placement de la normalisation]{.kicker}

<!--en:ba828e07-->
- **Post-normalisation (2017 / BERT) :** place la normalisation sur le flux résiduel principal lui-même :
  $$\mathbf{H} = \mathrm{Norm}_1(\mathbf{X} + \mathrm{Attn}(\mathbf{X})), \quad \mathbf{Y} = \mathrm{Norm}_2(\mathbf{H} + \mathrm{FFN}(\mathbf{H}))$$

<!--en:62335f5d-->
- **Pré-normalisation (GPT-2 / Llama / Qwen) :** déplace la normalisation sur la branche d'entrée de chaque sous-couche afin que le flux principal reste ininterrompu :
  $$\mathbf{H} = \mathbf{X} + \mathrm{Attn}(\mathrm{Norm}_1(\mathbf{X})), \quad \mathbf{Y} = \mathbf{H} + \mathrm{FFN}(\mathrm{Norm}_2(\mathbf{H}))$$

<!--en:755cfb88-->
::: {.slide title="Post-norm et pré-norm ne diffèrent que par deux lignes de code"}

<!--en:ce0f4436-->
[Implémentation]{.kicker}

<!--en:5d873470-->
Le bloc diagnostique `MiniBlock` emploie des poids identiques pour les deux placements, ne changeant que le point d'application de `norm1` et `norm2` (sur la somme résiduelle ou sur l'entrée des branches) :

<!--en:45f2a54f-->
Comme une pile non entraînée de $L$ blocs est une fonction aléatoire déterministe, on peut mesurer comment les deux placements propagent la variance du signal, la diversité inter-jetons et les gradients dès l'initialisation ($t = 0$).

<!--en:8041dbf5-->
::: {.slide title="Pourquoi la post-normalisation comprime les jetons entre eux en profondeur"}

<!--en:7b76940e-->
[Mécanisme d'effondrement des jetons]{.kicker}

<!--en:6d16f412-->
- Décomposer chaque vecteur de jeton $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$ en la moyenne de séquence $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ et l'écart propre au jeton $\boldsymbol{\delta}_i$.

<!--en:b1fd1ba4-->
- **L'attention aléatoire renforce $\boldsymbol{\mu}$ :** des poids initiaux uniformes ajoutent $\mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ à chaque jeton tandis que les écarts $\boldsymbol{\delta}_i$ s'annulent.

<!--en:517d8b6d-->
- **La post-normalisation contracte les écarts :** diviser chaque jeton par le même facteur rétablit la norme du flux mais réduit $\boldsymbol{\delta}_i$ par rapport à $\boldsymbol{\mu}$ à chaque couche (`LayerNorm` centre *les canaux*, non les jetons).

<!--en:c5b14f15-->
::: {.slide title="Prédire le taux exponentiel d'effondrement des jetons"}

<!--en:de057a66-->
[Établissement mathématique]{.kicker}

<!--en:ee777553-->
- Soit $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_{i=1}^n \|\boldsymbol{\delta}_i\|^2$ le rapport entre énergie commune et énergie distincte des jetons, de sorte que la dispersion relative vaut $s = (1 + \rho)^{-1/2}$.

<!--en:8ba6b756-->
- Avec un gain de variance par projection $g^2 = d\sigma^2$, chaque bloc post-normalisé amplifie $\rho \mapsto (1 + g^4)\rho$ :
  $$s_k \approx \left(1 + \frac{(1 + g^4)^k}{63}\right)^{-1/2}$$

<!--en:f722f38b-->
::: {.slide title="La dispersion mesurée des jetons suit la loi analytique"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:0a5054d9-->
- **Post-norm + Xavier (`C0`) :** la dispersion des jetons décroît exponentiellement en profondeur, tombant à $\sim 10^{-4}$ au bloc 32 (légèrement sous la courbe pointillée limitée à l'attention car la moyenne strictement positive de `GELU` ajoute aussi un petit vecteur partagé dans le FFN).

<!--en:c1be2f73-->
- **Post-norm + $\mathcal{N}(0, 0.02^2)$ (`C2`) :** de petits poids maintiennent $g^4 \approx 0.01$, gardant la dispersion des jetons à $0.97$ sur 32 couches pour une largeur $d = 256$.

<!--en:f14628e7-->
- **Pré-norm + Xavier (`C1`) :** même avec de grands poids de Xavier ($g = 1$), la pré-normalisation préserve une forte diversité des jetons ($s_{32} \approx 0.37$) sans effondrement exponentiel.

<!--en:0c156638-->
::: {.slide title="Piège : une échelle de poids fixe de 0,02 croît avec la largeur"}

<!--en:af5b852a-->
[Piège de mise à l'échelle en largeur]{.kicker}

<!--en:131ee3a1-->
- Pour $\mathbf{W} \in \mathbb{R}^{d \times d}$ à variance de coefficients fixée $\sigma^2 = 0.02^2$, le gain de variance par projection croît linéairement avec la largeur $d$ :
  $$g^2 = d \sigma^2 = 0.0004\,d$$

<!--en:42e34be6-->
- Un $\sigma = 0.02$ fixe n'est petit que pour $d \ll 2{,}500$ ; aux largeurs de pointe ($d = 4{,}096$), $g^2 = 1.64 > 1$ fait s'effondrer les piles post-normalisées plus vite encore que Xavier.

<!--en:ab1747ed-->
::: {.slide title="L'effondrement des jetons affame les gradients des requêtes et des clés"}

<!--en:f410a91e-->
[Propagation arrière du signal]{.kicker}

<!--en:a02928ae-->
- **Annulation des gradients de $\mathbf{W}_q, \mathbf{W}_k$ au sommet :** lorsque les jetons entrants $\mathbf{x}_1, \dots, \mathbf{x}_n$ au bloc 32 sont quasi identiques, perturber $\mathbf{W}_q$ ou $\mathbf{W}_k$ décale également tous les scores d'attention et laisse inchangée la moyenne pondérée du softmax ($\|\nabla_{\mathbf{W}_q^{(32)}} \mathcal{L}\|_F \sim 10^{-9}$).

<!--en:96c2d2a6-->
- **Pas une atténuation rétrograde :** le gradient post-normalisé de $\mathbf{W}_q$ est maximal au bloc 1 ($\sim 10^{-2}$) et décroît comme le carré de la dispersion des jetons ; les gradients de $\mathbf{W}_v$ et $\mathbf{W}_o$ au bloc 32 ont le même ordre de grandeur qu'en pré-normalisation. **La pré-normalisation** (`C1`) perd un facteur d'environ 30 sur 32 blocs, et non plus de six ordres de grandeur.

<!--en:887544c3-->
::: {.slide title="Flux pré-normalisé déroulé et mise à l'échelle résiduelle en 1/√(2L)"}

<!--en:ee2de8be-->
[Contrôle de variance en pré-normalisation]{.kicker}

<!--en:88fa45c7-->
- Dérouler $L$ blocs pré-normalisés fait apparaître une voie identité ininterrompue :
  $$\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{L} \bigl(\mathrm{Attn}_\ell(\mathrm{Norm}(\mathbf{X}^{(\ell-1)})) + \mathrm{FFN}_\ell(\mathrm{Norm}(\mathbf{H}^{(\ell)}))\bigr)$$

<!--en:d265f579-->
- **Règle d'échelle en $1/\sqrt{2L}$ de GPT-2 :** multiplier par $1/\sqrt{2L}$ l'écart-type initial des deux matrices d'écriture résiduelle par bloc (`W_o` et `W_2`) maintient la variance cumulée du flux $\sum_{m=1}^{2L} \frac{\sigma^2}{2L} = \sigma^2 = O(1)$ quelle que soit la profondeur $L$.

<!--en:6bdb215e-->
::: {.slide title="RMSNorm : abandonner le centrage sur la moyenne pour gagner en vitesse"}

<!--en:d25cce71-->
[Forme de la normalisation]{.kicker}

<!--en:2925b450-->
Zhang et Sennrich (2019) ont montré que la stabilité de `LayerNorm` provient du contrôle de la moyenne quadratique plutôt que du centrage sur la moyenne des canaux $\mu = \frac{1}{d}\sum_j x_j$ :

<!--en:10844088-->
**Invariance d'échelle et de translation :** les deux normes sont invariantes par changement d'échelle strictement positif ($\mathbf{x} \mapsto 3\mathbf{x}$), tandis que l'ajout d'un décalage constant ($\mathbf{x} \mapsto \mathbf{x} + 10$) modifie `RMSNorm` mais laisse `LayerNorm` inchangée. Omettre $\mu$ et $\boldsymbol{\beta}$ économise une passe de réduction HBM par jeton.

<!--en:36fa3566-->
::: {.slide title="La normalisation requêtes-clés (QK-Norm) borne les logits"}

<!--en:0821ecab-->
[Stabilité de l'attention]{.kicker}

<!--en:f7c75717-->
- **Explosion quadratique des logits :** si les normes spectrales de $\mathbf{W}_q$ et $\mathbf{W}_k$ croissent d'un facteur $\lambda$ pendant l'entraînement, les logits d'attention $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ croissent en **$\lambda^2$**, saturant le softmax.

<!--en:0d385a2e-->
- **`QK-Norm` par tête :** appliquer une `RMSNorm` de largeur $d_h$ aux requêtes et aux clés impose $\|\hat{\mathbf{q}}_i\|_2 = \|\hat{\mathbf{k}}_j\|_2 = \sqrt{d_h}$, fournissant une borne stricte de Cauchy-Schwarz :
  $$\frac{|\hat{\mathbf{q}}_i^\top \hat{\mathbf{k}}_j|}{\sqrt{d_h}} \le \sqrt{d_h}$$

<!--en:71030f11-->
::: {.slide title="Invariance empirique des logits et de l'entropie sous QK-Norm"}

<!--en:7a0e5db5-->
[Vérification de QK-Norm]{.kicker}

<!--en:18b06421-->
Multiplier $\mathbf{W}_q$ et $\mathbf{W}_k$ par $\lambda \in \{1, 4, 16\}$ sur $n = 64$ jetons aléatoires ($d_h = 64$, entropie uniforme $\ln 64 \approx 4.16$ nats) met en évidence l'effondrement du softmax et le rétablissement par `QK-Norm` :

<!--en:1175030b-->
::: {.slide title="QK-Norm maintient fixes la dispersion des logits et l'entropie"}

<!--en:7a0e5db5-2-->
[Vérification de QK-Norm]{.kicker}

<!--en:df5cff3c-->
Sans `QK-Norm`, une croissance des poids d'un facteur $16\times$ gonfle l'écart-type des logits de $16^2 = 256\times$ et écrase l'entropie d'attention vers $\approx 0.01\text{--}0.03$ nat (one-hot) ; avec `QK-Norm`, la dispersion des logits ($\approx 1.0$) et l'entropie ($\approx 3.7$) restent totalement invariantes.

<!--en:ef75e1ef-->
::: {.slide title="Le réseau à propagation avant vu comme mémoire clés-valeurs"}

<!--en:d1fa7d93-->
[Mélange des canaux]{.kicker}

<!--en:30ec0071-->
- Écrire le FFN à deux couches en fonction des colonnes $\mathbf{w}_{1,j} \in \mathbb{R}^d$ de $\mathbf{W}_1$ et des lignes $\mathbf{w}_{2,j} \in \mathbb{R}^d$ de $\mathbf{W}_2$ fait apparaître une banque mémoire adressée par le contenu (Geva et al., 2021) :
  $$\mathrm{FFN}_{\mathrm{GELU}}(\mathbf{x}) = \sum_{j=1}^{4d} \mathrm{GELU}(\mathbf{x}^\top \mathbf{w}_{1,j})\, \mathbf{w}_{2,j}$$

<!--en:62aa7037-->
- **Part dominante des paramètres :** deux matrices $d \times 4d$ totalisent $8d^2$ paramètres ($3{,}072$ détecteurs par bloc dans GPT-2 Small).

<!--en:c3d7788e-->
::: {.slide title="Des MLP GELU aux réseaux SwiGLU à portes"}

<!--en:05e292cd-->
[Réseaux à propagation avant à portes]{.kicker}

<!--en:0e6886c9-->
- Les transformeurs modernes remplacent le MLP `GELU` à deux matrices par un réseau à portes sans biais **`SwiGLU`** (Shazeer, 2020) :
  $$\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2$$

<!--en:091bf24c-->
- **Respect du budget en $8d^2$ :** ramener la largeur cachée de $4d$ à $d_{\text{ff}} = \operatorname{round}(\frac{8}{3}d)$ maintient le nombre de paramètres des 3 matrices à $3 \times d \times \frac{8}{3}d = 8d^2$.

<!--en:37fb06bc-->
::: {.slide title="Les deux variantes de FFN réunies à nombre égal de paramètres"}

<!--en:12e5b97f-->
[Implémentation de FeedForward]{.kicker}

<!--en:aea5dd9f-->
Le module `FeedForward` bascule proprement entre un MLP `GELU` de largeur $4d$ et un réseau `SwiGLU` de largeur $\frac{8}{3}d$ pour exactement le même budget de $8d^2$ paramètres et FLOP :

<!--en:9ff50588-->
Pour $d = 256$, `act='gelu'` utilise $2 \times 256 \times 1024 = 524{,}288$ paramètres, tandis que `act='swiglu'` utilise $3 \times 256 \times 683 = 524{,}544$ paramètres ($8.004\,d^2$ en raison de l'arrondi $\frac{8}{3}\cdot 256 = 682.67 \to 683$).

<!--en:61b15b2f-->
::: {.slide title="Un bloc TransformerBlock configurable et décompte des paramètres"}

<!--en:3deca60b-->
[Bloc unifié et décompte]{.kicker}

<!--en:a4a7966c-->
`TransformerBlock` unifie `norm` (`'rms'` ou `'layer'`), `act` (`'swiglu'` ou `'gelu'`), `pre_norm`, `bias` et des points d'ancrage modulaires `attn_factory` / `ffn_factory`, en conservant toujours $\approx 12d^2$ paramètres :

<!--en:c0bba112-->
**Règle empirique des $12d^2$ :** dans tout bloc dense vérifiant $H_{\text{kv}} = H$, l'attention multi-têtes rassemble **$4d^2$** paramètres ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$) et le FFN **$8d^2$** paramètres, soit **$12d^2$** par couche ($7.08\text{M}$ par bloc pour $d = 768$ dans GPT-2).

<!--en:f4f3c16f-->
::: {.slide title="Vérification des acquis : concevoir un bloc de transformeur"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:38a668a3-->
Résoudre les trois questions de conception suivantes :

<!--en:361209a4-->
1. **Piège d'ablation inéquitable :** on remplace un FFN `GELU` de largeur $4d$ pour $d = 768$ par un FFN `SwiGLU`, mais en oubliant de ramener la largeur cachée de $4d = 3{,}072$ à $\frac{8}{3}d = 2{,}048$. Combien de paramètres supplémentaires par bloc ont été ajoutés par inadvertance ?

<!--en:7a60198c-->
2. **Mise à l'échelle avec `QK-Norm` :** sans `QK-Norm`, par quel facteur la multiplication de $\mathbf{W}_q$ et $\mathbf{W}_k$ par $\lambda = 8$ multiplie-t-elle l'écart-type des logits d'attention ? Que devient ce facteur avec `QK-Norm` ?

<!--en:77c416a9-->
3. **Échelle en profondeur :** dans un modèle pré-normalisé à 32 blocs, par quel facteur GPT-2 multiplie-t-il l'écart-type initial de $\mathbf{W}_o$ et $\mathbf{W}_2$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:ca381658-->
1. **$+4d^2 \approx 2.36\text{M}$ de paramètres supplémentaires par bloc** ($12d^2 = 7.08\text{M}$ contre $8d^2 = 4.72\text{M}$, soit une hausse de $50\%$ de la taille du FFN), confondant qualité architecturale et capacité du modèle.

<!--en:fb855a40-->
2. **$\lambda^2 = 64\times$** sans `QK-Norm` (saturant le softmax en one-hot) ; **$1\times$ (invariant)** avec `QK-Norm`.

<!--en:8bcfa971-->
3. **$1 / \sqrt{2L} = 1 / \sqrt{64} = 1/8 = 0.125$**, maintenant en $O(1)$ la somme des variances des $2L = 64$ branches résiduelles.

<!--en:94e38d41-->
::: {.slide title="Résumé : anatomie et stabilité du bloc de transformeur"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:315df129-->
- **Mélange des jetons ($4d^2$) + mélange des canaux ($8d^2$) :** l'attention multi-têtes et le FFN `SwiGLU` ($d_{\text{ff}} = \frac{8}{3}d$) totalisent $12d^2$ paramètres par bloc.

<!--en:ad760aa0-->
- **Pré-normalisation + échelle de sortie en $1/\sqrt{2L}$ :** préserve l'autoroute identité du gradient tout en maintenant en $O(1)$ la variance cumulée du flux en profondeur $L$.

<!--en:19742837-->
- **`RMSNorm` et `QK-Norm` :** normalisation rapide d'échelle et borne de Cauchy-Schwarz sur les logits ($\le \sqrt{d_h}$).
