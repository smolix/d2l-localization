<!--en:17f19eff-->
# Récurrences à état matriciel

<!--en:1408ca56-->
Les modèles à espace d'états sélectifs de la :numref:`sec_mamba` décident, jeton par jeton, quoi retenir et pendant combien de temps, sans que nous nous soyons encore demandé combien d'associations distinctes un état de taille fixe peut stocker et récupérer. Une grande part de la modélisation du langage repose sur le *rappel associatif* (associative recall) : lier une clé à une valeur (`rate = 0.05`, ou *« Mira est l'ingénieure du vaisseau »*) puis récupérer cette valeur des centaines de jetons plus loin lorsque la clé réapparaît. Les transformeurs résolvent le rappel associatif en conservant toutes les clés et valeurs passées dans un cache KV croissant et en comparant la requête à chacune d'elles. Un état récurrent de taille fixe peut-il lui aussi stocker et récupérer des paires clé-valeur, et comment sa capacité passe-t-elle à l'échelle avec la taille de l'état ?

<!--en:7f17cf58-->
Oui, dès lors que l'état est une *matrice* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ mise à jour par addition de produits dyadiques $\mathbf{v}_t \mathbf{k}_t^\top$ et interrogée par multiplication matrice-vecteur $\mathbf{S}_t \mathbf{q}_t$. Nous avons déjà rencontré deux exemples de cette structure : l'attention linéaire non normalisée (:numref:`sec_windowed-linear-attention`) et la matrice canal par état de taille $H \times N$ de Mamba (:numref:`sec_mamba`). Dans cette section, nous établissons la loi d'échelle exacte de l'erreur de récupération et de la capacité des mémoires matricielles à produit dyadique, ajoutons une décroissance scalaire dépendant de l'entrée afin d'oublier les paires obsolètes, démontrons la *dualité d'espace d'états* entre récurrences matricielles atténuées et attention linéaire à masque causal, implémentons l'algorithme d'entraînement par blocs adapté au matériel (`chunked_linear_attention`), puis vérifions si des couches `GatedLinearAttention` entraînées obéissent à la loi théorique de capacité sur le rappel associatif multi-requêtes.

<!--en:0c392e24-->
## Une mémoire associative

<!--en:73238bd4-->
### Écriture et lecture de paires

<!--en:54eae992-->
La mémoire associative la plus simple stocke des paires en sommant des produits dyadiques. Pour une illustration élémentaire dans $\mathbb{R}^2$, associons les clés unitaires orthogonales $\mathbf{k}_1 = (1, 0)^\top$ et $\mathbf{k}_2 = (0, 1)^\top$ aux valeurs scalaires $v_1 = 3$ et $v_2 = 5$ dans le vecteur ligne $\mathbf{S} = v_1 \mathbf{k}_1^\top + v_2 \mathbf{k}_2^\top = (3, 5)$. La multiplication par l'une ou l'autre clé récupère sa valeur sans erreur : $\mathbf{S}\mathbf{k}_1 = 3$ et $\mathbf{S}\mathbf{k}_2 = 5$. Dès que nous ajoutons une troisième paire $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ avec $v_3 = 7$, en revanche, $\mathbf{k}_3$ chevauche $\mathbf{k}_1$ et $\mathbf{k}_2$ : $\mathbf{S}$ devient $(3 + 7/\sqrt{2}, 5 + 7/\sqrt{2}) \approx (7.95, 9.95)$, et interroger $\mathbf{k}_1$ renvoie $7.95$ au lieu de $3$. Deux dimensions de clé ne peuvent contenir au plus que deux clés orthogonales sans diaphonie (cross-talk).

<!--en:d9f524c8-->
En général, avec des vecteurs de clé $\mathbf{k}_t \in \mathbb{R}^{d_k}$, des vecteurs de valeur $\mathbf{v}_t \in \mathbb{R}^{d_v}$ et des vecteurs de requête $\mathbf{q}_t \in \mathbb{R}^{d_k}$, l'état est une matrice $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ mise à jour et lue à chaque pas selon :

<!--en:47fc06ed-->
Chaque écriture ajoute une matrice de rang un $\mathbf{v}_t \mathbf{k}_t^\top$ envoyant la direction $\mathbf{k}_t$ sur $\mathbf{v}_t$, où $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$ sont des projections linéaires apprises de la représentation du jeton.

<!--en:c9c1690f-->
### Attention linéaire

<!--en:22ff05d5-->
Dérouler l':eqref:`eq_ms-recurrence` à partir de $\mathbf{S}_0 = \mathbf{0}$ révèle qu'une récurrence matricielle additive calcule une attention linéaire causale non normalisée (:numref:`sec_windowed-linear-attention`, :citet:`Katharopoulos.Vyas.Pappas.ea.2020`) :

<!--en:6090a26e-->
Évaluée par la droite, chaque sortie $\mathbf{y}_t$ pondère chaque valeur passée $\mathbf{v}_s$ par la similarité par produit scalaire $\mathbf{k}_s^\top \mathbf{q}_t$ ; évaluée par la gauche, la somme de produits dyadiques est propagée dans l'état récurrent de taille fixe $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$.

<!--en:08d441d6-->
### Interférence

<!--en:bec15793-->
Combien de paires $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ peut-elle stocker avant que la diaphonie ne submerge le signal ? L'interrogation à l'aide d'une clé unitaire stockée $\mathbf{k}_j$ ($\|\mathbf{k}_j\| = 1$) sépare la valeur cible de l'interférence produite par les $n - 1$ autres paires :

<!--en:59a81a77-->
Une lecture exacte sans erreur requiert des clés mutuellement orthogonales, dont $\mathbb{R}^{d_k}$ n'admet au plus que $d_k$ éléments. Pour des clés unitaires aléatoires, nous pouvons calculer exactement l'interférence en espérance.

<!--en:85b1d5a3-->
**Proposition.** Soient $\mathbf{k}_1, \ldots, \mathbf{k}_n$ des vecteurs indépendants et uniformément distribués sur la sphère unité de $\mathbb{R}^{d_k}$, et soient $\mathbf{v}_1, \ldots, \mathbf{v}_n \in \mathbb{R}^{d_v}$ des vecteurs unitaires choisis indépendamment des clés. Alors l'erreur quadratique espérée de récupération en toute clé stockée vaut :

<!--en:e5f1234f-->
**Démonstration.** En développant le carré de la norme de $\sum_{i \neq j} (\mathbf{k}_i^\top \mathbf{k}_j)\mathbf{v}_i$, les termes croisés avec $i \neq l$ s'annulent en espérance car, conditionnellement à $\mathbf{k}_j$, les produits scalaires $\mathbf{k}_i^\top \mathbf{k}_j$ et $\mathbf{k}_l^\top \mathbf{k}_j$ sont indépendants et de moyenne nulle. Comme $\|\mathbf{v}_i\|^2 = 1$, il reste $n - 1$ termes diagonaux $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2]$. Par symétrie de rotation de la sphère unité dans $\mathbb{R}^{d_k}$, le carré espéré de chaque coordonnée de $\mathbf{k}_i$ vaut $1/d_k$, de sorte que $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2] = 1/d_k$. En sommant sur les $n - 1$ paires interférentes, on obtient $(n - 1)/d_k$. $\blacksquare$

<!--en:fde9db7b-->
Remarquez que l'erreur de récupération dépend du taux de charge $(n - 1)/d_k$ et non du *moment* où une paire a été écrite : une mémoire additive perd des paires par encombrement, non par vieillissement.

<!--en:696b0e5a-->
Pour tester empiriquement l':eqref:`eq_ms-capacity-law` en NumPy, `matrix_memory` écrit $n$ paires de clés unitaires et de valeurs issues d'un livre de codes (codebook) dans $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ (avec une corrélation facultative $\rho$ le long d'une direction partagée) et renvoie à la fois l'erreur quadratique moyenne de récupération et le rappel par plus proche voisin sur un livre de codes unitaire de 256 vecteurs :

<!--en:65fd7061-->
Nous évaluons `matrix_memory` pour des charges de paires $n \in \{8, 16, \ldots, 512\}$ avec des clés aléatoires indépendantes ($d_k \in \{32, 64, 128\}, \rho = 0$) et des clés corrélées ($d_k = 64, \rho = 0.5$), en traçant les erreurs quadratiques de lecture par rapport à la droite théorique $(n - 1)/d_k$ :

<!--en:c49f4300-->
Deux propriétés ressortent immédiatement de la figure et du tableau :

<!--en:21174fba-->
1. **Le rappel croît avec le nombre total d'éléments d'état $d_k d_v$ :** les courbes d'erreur quadratique s'alignent directement sur $(n - 1)/d_k$. Pourtant, en $n = d_k = d_v = 64$, où l'erreur quadratique totale vaut $\approx 1$ (aussi grande que le signal unitaire $\|\mathbf{v}_j\|^2 = 1$), le rappel par plus proche voisin atteint encore $1.00$ ($96\%$ en $n = 128$). Pourquoi ? Parce que le vecteur d'interférence se répartit de manière isotrope sur les $d_v$ dimensions de valeur, si bien que sa projection sur n'importe quel vecteur candidat du livre de codes présente une variance de $\approx n / (d_k d_v)$. Lorsque $d_v = d_k$, doubler $d_k$ quadruple le nombre d'éléments de l'état $d_k d_v$ et quadruple le nombre de paires rappelées à exactitude fixée ($96\%$ en $n = 32$ pour $d_k = 32$ et en $n = 128$ pour $d_k = 64$ ; $94\%$ en $n = 512$ pour $d_k = 128$ ; l'exercice :exref:`ex_ms-value-width` fait varier $d_k$ et $d_v$ indépendamment).

<!--en:af16c627-->
2. **La corrélation des clés crée un plancher d'erreur irréductible :** lorsque les clés partagent une direction commune avec un poids $\rho$, le recouvrement moyen entre paires de clés vaut $\approx \rho^2$, ce qui conduit à l'erreur quadratique espérée :

   $$
   \mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 \approx
   (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d_k}\Big)
   $$

   pour des valeurs centrées (plus un terme quadratique en $n$ dû à la moyenne empirique du livre de codes fini ; voir l'exercice :exref:`ex_ms-correlated-keys`). Comme $\rho^4$ ne diminue pas avec $d_k$, des clés corrélées ($\rho = 0.5$) réduisent le rappel en $n = d_k = 64$ de $1.00$ à $0.49$.

<!--en:f74a1750-->
## Décroissance

<!--en:707cfc85-->
### Oublier les anciennes paires

<!--en:fa3dd979-->
Sans décroissance, chaque paire écrite demeure dans $\mathbf{S}_t$ à plein poids, de sorte que l'interférence croît sans borne avec la longueur de séquence. Multiplier l'état par une décroissance scalaire $a_t \in (0, 1)$ avant chaque écriture estompe les paires les plus anciennes :

<!--en:8c2f15ff-->
Pour une décroissance constante $a$, une paire écrite il y a $\ell$ pas porte le poids $a^\ell$. La somme des poids vaut $1/(1 - a)$ (soit une fenêtre effective de $1/(1 - a)$ paires), tandis que les carrés des poids qui interviennent dans la variance d'interférence ont pour somme $1/(1 - a^2)$, ce qui borne l'interférence espérée en régime stationnaire par $1 / ((1 - a^2) d_k)$ quelle que soit la longueur totale de la séquence (exercice :exref:`ex_ms-sliding-window`). Calculer $a_t$ à partir du jeton d'entrée permet à chaque tête de maintenir son état tout au long d'un segment puis de le purger aux frontières de sujet ou de proposition. (Des variantes proches utilisent des décroissances fixes par tête dans RetNet :cite:`Sun.Dong.Huang.ea.2023`, des décroissances scalaires dépendant de l'entrée par tête dans Mamba-2 :cite:`Dao.Gu.2024`, ou des décroissances par vecteur selon chaque coordonnée de clé $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ dans Gated Linear Attention :cite:`Yang.Wang.Shen.ea.2024` ; nous retenons ici une décroissance scalaire dépendant de l'entrée par tête.)

<!--en:f49f0942-->
### Les modèles à espace d'états sélectifs comme mémoires matricielles

<!--en:524ea3a2-->
Empiler les $H$ états de canaux $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ du SSM sélectif de Mamba (:numref:`sec_mamba`, en omettant la connexion de saut $D_c x_{t,c}$) comme lignes d'une matrice $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ montre que Mamba est déjà une récurrence à état matriciel atténué :

<!--en:1f0370bd-->
En identifiant les termes à ceux de l':eqref:`eq_ms-decay`, le vecteur de valeur est $\mathbf{v}_t = \boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$, le vecteur de clé est $\mathbf{k}_t = \mathbf{B}_t \in \mathbb{R}^N$ et le vecteur de requête est $\mathbf{q}_t = \mathbf{C}_t \in \mathbb{R}^N$. La seule différence réside dans la matrice de décroissance $\mathbf{E}_t \in \mathbb{R}^{H \times N}$ de Mamba, qui varie à la fois selon les canaux et selon les états ; restreindre $\mathbf{E}_t$ à un unique scalaire $a_t$ par tête donne Mamba-2 :cite:`Dao.Gu.2024` (exercice :exref:`ex_ms-mamba`) et débloque la forme duale par multiplication matricielle ci-dessous.

<!--en:1d563f52-->
## La forme duale

<!--en:7bab332e-->
### Déroulement avec décroissance

<!--en:e662ade6-->
Dérouler l':eqref:`eq_ms-decay` à partir de $\mathbf{S}_0 = \mathbf{0}$ montre qu'une paire écrite au pas $s$ parvient au pas $t \ge s$ atténuée par le produit cumulé des décroissances $L_{ts} = a_{s+1} a_{s+2} \cdots a_t$ :

<!--en:aebf667d-->
Empiler $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, \mathbf{y}_t$ comme lignes de $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{Y}$ et poser $L_{ts} = 0$ pour $s > t$ conduit à la *forme duale* :

<!--en:5922a188-->
L':eqref:`eq_ms-semiseparable` correspond à une attention linéaire causale munie d'un *masque de décroissance appris et dépendant de l'entrée* $\mathbf{L}$, correspondance appelée *dualité d'espace d'états* (SSD) par :citet:`Dao.Gu.2024`. Évaluer l':eqref:`eq_ms-semiseparable` comme une récurrence pas à pas demande un travail en $O(T d_v d_k)$ et une mémoire en $O(d_v d_k)$ ; l'évaluer via la matrice complète $T \times T$, $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$, s'exécute au moyen de multiplications matricielles parallèles pour un travail en $O(T^2(d_k + d_v))$ et une mémoire en $O(T^2)$. Écrivons explicitement ces deux formes, en commençant par la récurrence séquentielle pas à pas `linear_attention_recurrent` :

<!--en:be53f146-->
Ensuite, `decay_mask(log_a)` construit la matrice triangulaire inférieure de décroissance $L_{ts} = \exp(\sum_{r=s+1}^t \log a_r)$ par sommes cumulées afin que `linear_attention_dual` puisse évaluer $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ sur toutes les positions simultanément :

<!--en:5dbd7fcc-->
### Calcul par blocs

<!--en:d5b3a7c5-->
Aucune des deux formes pures n'est idéale pour l'entraînement sur GPU : la récurrence au niveau du jeton exécute $T$ minuscules pas séquentiels, tandis que la forme duale complète matérialise une matrice $T \times T$ par tête. Le *découpage en blocs* (chunking) réunit le meilleur des deux mondes en partitionnant la séquence en $T / m$ blocs de longueur $m$ (:numref:`fig_ms-semiseparable`). Comme toute décroissance $L_{ts}$ entre deux blocs se factorise en (décroissance de la clé jusqu'à la fin de son bloc) $\times$ (décroissances des blocs intermédiaires) $\times$ (décroissance de la requête depuis le début de son bloc), chaque bloc hors diagonale de $\mathbf{L}$ est de rang $1$, et chaque bloc hors diagonale de $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ est de rang au plus $d_k$, entièrement résumé par la matrice d'état $d_v \times d_k$ transmise aux frontières des blocs (exercice :exref:`ex_ms-rank-one`).

<!--en:3d0629df-->
![Le masque $\mathbf{L}$ de l':eqref:`eq_ms-semiseparable` pour des décroissances aléatoires, partitionné en blocs. Les blocs diagonaux (encadrés en bleu) sont de petits produits d'attention masquée calculés en parallèle. Chaque bloc situé sous la diagonale (encadré en orange) est de rang 1 dans $\mathbf{L}$ et de rang au plus $d_k$ dans $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$, et se résume par l'état transmis d'un bloc au suivant (flèches) ; la teinte s'éclaircit à mesure que les décroissances se composent.](../img/mdl-modernrnn-semiseparable.svg)

<!--en:676da4f0-->
En indexant les positions à l'intérieur de chaque bloc de $1$ à $m$, `chunked_linear_attention` procède en trois étapes par lots :

<!--en:3047b8ac-->
1. **À l'intérieur des blocs (blocs diagonaux) :** évaluer la forme duale de l':eqref:`eq_ms-semiseparable` dans chaque bloc de longueur $m$ en parallèle à l'aide de son masque de décroissance $m \times m$.

<!--en:924f9621-->
2. **Entre les blocs (états aux frontières) :** soit $\gamma^{(c)} = a_1 \cdots a_m$ la décroissance totale du bloc $c$. L'état à la fin du bloc $c$ vérifie la récurrence linéaire au niveau des blocs

   $$\mathbf{S}^{(c)} = \gamma^{(c)}\, \mathbf{S}^{(c-1)} + \sum_{t=1}^{m}
   L_{mt}\, \mathbf{v}_t \mathbf{k}_t^\top,$$

   que `d2l.linear_scan` évalue sur l'ensemble des $T / m$ blocs en $\lceil \log_2(T/m) \rceil$ étapes.

<!--en:1260dfe1-->
3. **Lecture de l'état passé (blocs hors diagonale) :** ajouter $(a_1 \cdots a_t)\,\mathbf{S}^{(c-1)}\mathbf{q}_t$ à chaque position $t$ du bloc $c$.

<!--en:f7c00f01-->
La quasi-totalité des opérations en virgule flottante consiste désormais en multiplications de matrices denses, et l'empreinte maximale de mémoire de travail passe de $O(T^2)$ à $O(Tm + (T/m) d_v d_k)$.

<!--en:be75fd21-->
Vérifions que la récurrence séquentielle, la forme duale complète et l'algorithme par blocs pour des tailles de bloc $m \in \{16, 64, 256\}$ concordent en simple précision float32 sur une séquence de longueur $T = 512$.

<!--en:969fb426-->
Les trois formulations concordent à une erreur relative de $\sim 10^{-6}$ près (l'exercice :exref:`ex_ms-operations` analyse la taille de bloc optimale $m$).

<!--en:03ba5c53-->
## Une couche d'attention linéaire à portes

<!--en:2cdc020d-->
### La couche

<!--en:43fb5364-->
`GatedLinearAttention` encapsule l'attention linéaire multi-têtes par blocs dans un mélangeur de séquence. Pour chaque tête $h$, elle calcule une décroissance scalaire dépendant de l'entrée $a_{t,h} = \sigma(\mathbf{w}_h^\top \mathbf{x}_t + b_h)$, avec des biais initialisés via `init_decays` afin que les échelles de temps initiales $\tau_h$ ($a_{t,h} \approx e^{-1/\tau_h}$) couvrent $[4, 256]$ pas de façon log-uniforme entre les têtes.

<!--en:500c3b18-->
Nous isolons la mise à jour de la mémoire dans une méthode `memory` afin que la :numref:`sec_deltanet` puisse dériver une sous-classe de `GatedLinearAttention` et y substituer la règle delta sans dupliquer le reste du bloc. `heads_to_batch` et `batch_to_heads` replient et déplient l'axe des têtes dans l'axe du lot.

<!--en:1743c351-->
Lors de la passe avant (:numref:`fig_ms-gla-layer`) :

<!--en:6024ab52-->
1. Une convolution causale par canal de largeur 4 suivie d'une SiLU mélange les jetons adjacents dans $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ afin qu'un jeton de valeur à la position $t$ puisse se lier directement au jeton de clé situé à la position $t - 1$ au sein d'une seule couche (la :numref:`sec_hybrids` procède à l'ablation de cette convolution).

<!--en:906fcbd5-->
2. Les requêtes et les clés sont normalisées en norme $\ell_2$ à une longueur unitaire (conformément au cadre de l':eqref:`eq_ms-capacity-law`).

<!--en:69cd6401-->
3. La lecture de chaque tête subit une normalisation RMS, est filtrée par la porte $\textrm{SiLU}(\mathbf{W}_g \mathbf{x}_t)$, puis reprojetée vers la largeur $d$ :cite:`Yang.Wang.Shen.ea.2024`.

<!--en:a2fecba2-->
![La couche d'attention linéaire à portes. Une première projection et une convolution causale courte produisent les requêtes, clés et valeurs de chaque tête, et une seconde projection fournit à chaque tête sa décroissance $a_t$. La mémoire matricielle est calculée par blocs. Sa lecture est normalisée par RMS dans chaque tête, multipliée par une porte calculée à partir de l'entrée, puis reprojetée à la largeur $d$.](../img/mdl-modernrnn-gla-layer.svg)

<!--en:a9dfdd80-->
### Rappel associatif

<!--en:3520e417-->
Un réseau de neurones entraîné peuple-t-il son état matriciel conformément à la loi de capacité en $O(d_k d_v)$ établie pour des clés aléatoires ? Nous testons cette question à l'aide du banc d'essai synthétique de *rappel associatif multi-requêtes* :cite:`Arora.Eyuboglu.Timalsina.ea.2024`. Chaque séquence présente $n$ paires clé-valeur (un jeton de clé distinct suivi d'un jeton de valeur tiré parmi 4 classes), d'éventuels jetons de bourrage, puis enfin les $n$ clés à nouveau dans un ordre aléatoire en tant que requêtes. (Les options `num_rebound` et `gap` écrasent un sous-ensemble de clés par une nouvelle valeur et sont utilisées dans la :numref:`sec_deltanet`.)

<!--en:2313cf0b-->
Inspectons une courte séquence comportant 4 paires et 1 clé réassociée (les jetons `0..3` sont les valeurs, `4..515` sont les clés et `516` est le bourrage) :

<!--en:1110dfe7-->
Nous enregistrons la boucle d'entraînement `train_recall`, qui entraîne un modèle pendant 2000 pas d'AdamW (taux d'apprentissage maximal de $0.01$ avec échauffement et décroissance cosinus) en parcourant cycliquement les charges de paires $n \in \{4, 8, 16, 32, 64\}$, puis évalue le rappel pour chaque charge sur 1024 nouvelles séquences.

<!--en:d6b11775-->
Afin de faire varier la capacité de l'état matriciel *sans* modifier la largeur du modèle ni son nombre de paramètres, nous fixons un `SeqLM` à deux blocs de largeur $d = 32$ dans `memory_model(num_heads)` et partitionnons cette largeur en $h \in \{8, 4, 2\}$ têtes de dimension $e = d / h \in \{4, 8, 16\}$ :

<!--en:385f4e66-->
Comme chaque tête maintient une matrice d'état $e \times e$, le nombre total d'éléments d'état par couche évolue selon $h \cdot e^2 = d \cdot e \in \{128, 256, 512\}$ tandis que le nombre total de paramètres reste quasi identique (environ $37{,}000$). Nous entraînons deux exécutions de chaque configuration de têtes avec `train_recall` :

<!--en:83e54df0-->
Tracer et regrouper en tableau l'exactitude moyenne de rappel en fonction du nombre de paires $n \in \{4, 8, 16, 32, 64\}$ montre comment la capacité de récupération croît avec le nombre total d'éléments d'état :

<!--en:18be78bc-->
Les trois configurations résolvent le cas à 4 paires ($\ge 98\%$), et lorsque la charge en paires augmente, le rappel évolue directement avec le nombre d'éléments d'état : doubler la capacité de l'état de 128 éléments ($8 \times 4^2$) à 256 éléments ($4 \times 8^2$) double approximativement le nombre de paires rappelées à exactitude donnée (passant de $\sim 0.50$ à $\sim 0.75$ pour 64 paires), et 512 éléments ($2 \times 16^2$) surpasse 128 éléments sur toutes les charges $\ge 16$.

<!--en:25d350da-->
Un défaut structurel subsiste toutefois dans toute mémoire matricielle additive : écrire $\mathbf{v}_t \mathbf{k}_t^\top$ se contente d'*ajouter* ce terme à la valeur déjà stockée sous $\mathbf{k}_t$. Si une clé est liée une seconde fois à une nouvelle valeur, l'interrogation de cette clé renvoie une superposition de l'ancienne et de la nouvelle valeur. Apprendre à la mémoire à *écraser* la valeur associée à une clé fait l'objet de la :numref:`sec_deltanet`.

<!--en:30ac03ff-->
## Résumé

<!--en:a435fbad-->
Un état à valeurs matricielles $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ stocke des paires clé-valeur par écritures de produits dyadiques $\mathbf{v}_t \mathbf{k}_t^\top$ et les récupère par requêtes linéaires $\mathbf{S}_t \mathbf{q}_t$. Une fois déroulée, cette récurrence équivaut à l'attention linéaire causale, dont le SSM sélectif de Mamba constitue un cas particulier avec pour clé $\mathbf{B}_t$ et pour requête $\mathbf{C}_t$. Sous des clés unitaires aléatoires, la diaphonie entre paires engendre une erreur quadratique espérée de récupération égale à $(n - 1)/d_k$ après $n$ écritures, tandis que la capacité de rappel par plus proche voisin croît avec le nombre total d'éléments d'état $d_k d_v$. L'ajout d'une décroissance scalaire dépendant de l'entrée $a_t \in (0, 1)$ par tête estompe les anciennes paires et établit la *dualité d'espace d'états* avec l'attention linéaire à masque causal $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$. Évaluer cette forme duale par blocs combine des multiplications matricielles parallèles intra-bloc avec un balayage inter-blocs en mémoire $O(T)$. Sur le rappel associatif multi-requêtes à nombre de paramètres constant, doubler le nombre d'éléments d'état d'une couche `GatedLinearAttention` double approximativement le nombre de paires qu'elle peut rappeler, bien que des écritures purement additives restent incapables d'écraser une clé déjà associée.

<!--en:2294243a-->
## Exercices

<!--en:17cf6afe-->
1. **Mamba comme mémoire matricielle.** Sous la forme
   $\mathbf{S}_t = \mathbf{E}_t \odot \mathbf{S}_{t-1} +
   (\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\, \mathbf{B}_t^\top$ avec
   $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\,
   \boldsymbol{\Lambda})$, le logarithme de la décroissance est la matrice des taux dont la ligne $c$ est mise à l'échelle par la taille de pas $\Delta_{t,c}$.
    1. Sous quelles conditions sur $\boldsymbol{\Delta}_t$ et sur les taux $\boldsymbol{\Lambda}$ la matrice $\mathbf{E}_t$ est-elle un multiple scalaire de la matrice remplie de 1, de sorte que la mise à jour prenne la forme de l':eqref:`eq_ms-decay` ? Lesquelles de ces conditions Mamba-2 impose-t-il, et que conserve-t-il comme dépendant de l'entrée ?
    1. Pour chaque forme de décroissance étudiée dans cette section (RetNet, Mamba-2, attention linéaire à portes, Mamba), comptez le nombre de valeurs dépendant de l'entrée par jeton qui déterminent la décroissance d'une tête comportant $d_v \times d_k$ éléments.
   :exlabel:`ex_ms-mamba`

<!--en:00d905e4-->
1. **Blocs de rang un.** Soient $p_t = a_1 a_2 \cdots a_t$ les produits des décroissances dans l':eqref:`eq_ms-semiseparable`.
    1. Exprimez $L_{ts}$ en fonction des $p_t$, et montrez que toute sous-matrice de $\mathbf{L}$ dont tous les indices de lignes sont supérieurs ou égaux à tous ses indices de colonnes est de rang 1.
    1. Déduisez-en que tout bloc de $\mathbf{L} \odot
       \mathbf{Q}\mathbf{K}^\top$ qui couple un bloc de séquence à un bloc antérieur est de rang au plus $d_k$. Identifiez l'endroit où `chunked_linear_attention` applique les décroissances côté requête et côté clé d'un tel bloc.
    1. Avec une décroissance par coordonnée de clé, $\mathbf{S}_t = \mathbf{S}_{t-1}
       \textrm{diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t
       \mathbf{k}_t^\top$, aucun masque unique $\mathbf{L}$ ne multiplie $\mathbf{Q}\mathbf{K}^\top$. Écrivez le score atténué de la requête $t$ et de la clé $s$, et montrez qu'un bloc matriciel couplant deux blocs de la séquence demeure de rang au plus $d_k$.
   :exlabel:`ex_ms-rank-one`

<!--en:1b22bd61-->
1. **Décompte des opérations.** Comptez une multiplication-addition pour deux opérations en virgule flottante, posez $d_k = d_v = d$ et ne conservez que les termes dominants.
    1. Comptez les opérations de la récurrence, de la forme duale et de la forme par blocs pour une longueur $T$ et une taille de bloc $m$. Décomposez le décompte par blocs selon les trois étapes de l'algorithme.
    1. Montrez que la forme par blocs coûte au plus une petite constante fois la récurrence tant que $m \le d$, et calculez le rapport entre le nombre d'opérations de la forme par blocs et celui de la forme duale pour $T = 4096$, $d = 64$ et $m = 256$.
    1. Modélisez le temps d'exécution d'un schéma de calcul comme son nombre d'opérations divisé par un débit $P$, plus un temps fixe $\tau$ par étape séquentielle : $T$ étapes pour la récurrence et $T/m$ pour la forme par blocs. Trouvez la taille de bloc qui minimise le temps d'exécution par blocs, et évaluez-la pour $T = 4096$, $d = 64$, $P = 10^{13}$ opérations par seconde et $\tau = 5\,\mu\textrm{s}$. Quel gain de vitesse par rapport à la récurrence ce modèle prédit-il pour la forme par blocs ?
   :exlabel:`ex_ms-operations`

<!--en:5f715f8d-->
1. **Clés corrélées.** ● Les clés avec $\rho > 0$ dans `matrix_memory` sont des versions normalisées de $\sqrt{1-\rho^2}\, \mathbf{g}_i + \rho\,
   \mathbf{c}$, où les $\mathbf{g}_i$ sont des vecteurs unitaires aléatoires indépendants et $\mathbf{c}$ un vecteur unitaire partagé. La formule du texte modélise le recouvrement de deux clés distinctes par $\rho^2 + \epsilon_{ij}$, avec des variables indépendantes $\epsilon_{ij}$ de moyenne nulle et de variance $(1-\rho^2)^2/d_k$, en supposant des valeurs centrées.
    1. Les valeurs de `matrix_memory` proviennent d'un livre de codes de 256 vecteurs aléatoires dont la moyenne $\bar{\mathbf{v}}$ n'est pas exactement nulle. Montrez que cela ajoute à l'erreur quadratique espérée un terme proportionnel à $(n-1)(n-2)\,
       \|\bar{\mathbf{v}}\|^2$, puis comparez votre prédiction complète aux erreurs mesurées.
    1. Centrez le livre de codes (soustrayez sa moyenne, puis renormalisez chaque vecteur) et vérifiez que l'incurvation vers le haut de la courbe disparaît.
    1. Mesurez l'erreur et le rappel pour $\rho \in \{0, 0.25, 0.5,
       0.75\}$ en $d_k = 64$ et $d_k = 256$. Pour quelles valeurs de $\rho$ l'élargissement des clés reste-t-il bénéfique, et où l'erreur s'approche-t-elle de $(n-1)
       \rho^4$ ?
   :exlabel:`ex_ms-correlated-keys`

<!--en:711ec0c7-->
1. [code] **Clés et valeurs de largeurs différentes.** ● Dotez `matrix_memory` d'une largeur de valeur distincte `d_v`, de sorte que le livre de codes contienne 256 vecteurs unitaires aléatoires dans $\mathbb{R}^{d_v}$.
    1. Maintenez $n/(d_k d_v) = 1/32$ et mesurez le rappel pour $(d_k, d_v) = (64,
       64)$, $(256, 16)$ et $(16, 256)$. Le rappel dépend-il uniquement du produit $d_k d_v$ ?
    1. Montrez que l'erreur quadratique espérée de lecture ne dépend pas de $d_v$, et qu'elle ne peut donc pas expliquer vos mesures.
    1. Chaque élément du livre de codes est stocké sous environ $n/256$ clés. Montrez que leurs recouvrements avec la clé interrogée ajoutent une composante de variance d'environ $n/(256\, d_k)$ le long de cet élément, et servez-vous-en pour expliquer pour quelles formes la loi du produit cesse de s'appliquer.
   :exlabel:`ex_ms-value-width`

<!--en:2c2e8660-->
1. [code] **La décroissance comme fenêtre glissante.** ● Ajoutez une décroissance constante $a$ à `matrix_memory`, de sorte que la paire écrite $\ell$ pas avant la fin entre dans la mémoire finale avec le poids $a^\ell$.
    1. En $d_k = 64$ et $n = 256$, mesurez séparément le rappel pour le quart le plus ancien et le quart le plus récent des paires, pour $a \in \{1, 0.99,
       0.95, 0.9\}$. Qu'apporte la décroissance aux paires les plus récentes, et que coûte-t-elle aux plus anciennes ?
    1. En suivant la démonstration de la proposition, montrez que l'interférence quadratique espérée en toute clé vaut au plus $1 / ((1-a^2)\, d_k)$. Montrez que le nombre de paires dont le signal au carré $a^{2\ell}$ dépasse cette borne vaut au plus environ $d_k / e$, quelle que soit la valeur de $a < 1$.
   :exlabel:`ex_ms-sliding-window`

<!--en:8afd5e9c-->
[Discussions](https://d2l.discourse.group/t/36783)

<!--en:4bc4427d-->
Récurrences à état matriciel et attention linéaire à portes<br>**mémoire clé-valeur à produit dyadique · lois de capacité et d'interférence · dualité d'espace d'états · entraînement par blocs**

<!--en:6488f651-->
::: {.slide title="Des états vectoriels aux matrices associatives clé-valeur"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:02923d0a-->
- **Rappel associatif :** le langage et le code associent continuellement une clé à une valeur (`rate = 0.05`) puis la récupèrent des centaines de jetons plus loin.

<!--en:bc56dae6-->
- **État matriciel à produit dyadique :** passer de $\mathbf{h}_t \in \mathbb{R}^d$ à $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ inscrit des produits dyadiques de rang 1 adressés par clé et les interroge via $\mathbf{S}_t \mathbf{q}_t$.

<!--en:11907a2c-->
::: {.slide title="Écritures par produit dyadique et diaphonie en dimension 2"}

<!--en:9914b045-->
[Intuition géométrique]{.kicker}

<!--en:fd786e2a-->
- **Exact jusqu'à $d_k$ clés orthogonales :** dans $\mathbb{R}^2$, les clés orthogonales $\mathbf{k}_1 = (1, 0)^\top, \mathbf{k}_2 = (0, 1)^\top$ ne subissent aucune interférence ($\mathbf{k}_1^\top \mathbf{k}_2 = 0$).

<!--en:2808fd64-->
- **Diaphonie dès que $n > d_k$ :** l'ajout d'une 3e clé $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ avec $v_3 = 7$ fait fuir $7/\sqrt{2}$ dans $\mathbf{S}\mathbf{k}_1 \approx 7.95$.

<!--en:388564bc-->
::: {.slide title="La récurrence matricielle est une attention linéaire non normalisée"}

<!--en:6c58586f-->
[Associativité à gauche et à droite]{.kicker}

<!--en:351162c9-->
- **Association à gauche (récurrente) :** accumule $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ avec un état en $O(d_v d_k)$ et un coût en $O(d_v d_k)$ par jeton décodé.

<!--en:208b5b2c-->
- **Association à droite (attention) :** calcule les produits scalaires $\mathbf{k}_s^\top \mathbf{q}_t$ par blocs au moyen de GEMM parallèles sur Tensor Cores.

<!--en:8eec64e8-->
::: {.slide title="Loi exacte de l'erreur de récupération pour des clés unitaires aléatoires"}

<!--en:58524fa2-->
[Signal et interférence]{.kicker}

<!--en:10085186-->
- **Encombrement, non vieillissement :** pour des clés unitaires aléatoires sur la sphère de $\mathbb{R}^{d_k}$, chaque paire stockée subit une erreur quadratique espérée de $(n - 1)/d_k$.

<!--en:e0bc942f-->
- **Projection 1D sur le livre de codes :** le long de tout vecteur erroné $\mathbf{c} \in \mathbb{R}^{d_v}$ du livre de codes, la variance tombe à $(n - 1)/(d_k d_v)$.

<!--en:41026ef0-->
::: {.slide title="Erreur empirique et rappel sur livre de codes selon la charge n"}

<!--en:fe59451a-->
[Capacité théorique et capacité mesurée]{.kicker}

<!--en:da1bc446-->
Erreur quadratique mesurée et rappel par plus proche voisin (livre de codes de 256 vecteurs) comparés à la droite $(n - 1)/d_k$ :

<!--en:65db5244-->
::: {.slide title="Pourquoi le rappel par plus proche voisin croît en dk dv"}

<!--en:7d5a514d-->
[Projection isotrope de l'erreur]{.kicker}

<!--en:fd43d6bc-->
Observons la ligne $d_k = d_v = 64$ du tableau : à $n = 64$ paires, l'erreur quadratique vaut $(64-1)/64 \approx 1.0$ (aussi grande que le signal unitaire $\|\mathbf{v}_j\|^2 = 1$), et pourtant le rappel par plus proche voisin atteint **$1.00$** ($0.96$ à $n = 128$). Pourquoi ?

<!--en:1684dd86-->
- **Étalement isotrope sur les $d_v$ dimensions de valeur :** le vecteur d'interférence total a une norme au carré de $\approx n / d_k$, mais pointe dans une direction aléatoire de $\mathbb{R}^{d_v}$.

<!--en:78032b1c-->
- **Projection 1D sur tout vecteur erroné $\mathbf{c} \in \mathbb{R}^{d_v}$ du livre de codes :** seule la composante le long de $\mathbf{c}$ entre en concurrence avec la vraie valeur $\mathbf{v}_j$, et cette projection 1D a pour variance :
  $$\textrm{Var}\big(\mathbf{c}^\top (\mathbf{S}\mathbf{k}_j - \mathbf{v}_j)\big) = \frac{n - 1}{d_k\, d_v}$$

<!--en:9fdd3f65-->
- **La loi en $O(d_k d_v)$ éléments :** avec $d_v = d_k$, doubler $d_k$ **quadruple** le nombre d'éléments d'état $d_k^2$ et **quadruple** le nombre de paires rappelées à $\sim 95\%$ d'exactitude ($32 \to 128 \to 512$ paires).

<!--en:c451bfd7-->
::: {.slide title="Écueil : la corrélation des clés crée un plancher irréductible"}

<!--en:5ea86018-->
[Interférence anisotrope]{.kicker}

<!--en:514aa53b-->
- **Plancher de recouvrement non nul :** lorsque les clés partagent une direction commune $\mathbf{c}$ avec un poids $\rho > 0$, le plancher $(n - 1)\rho^4$ ne diminue jamais quand $d_k \to \infty$.

<!--en:6b04a845-->
- **Effondrement empirique :** en $d_k = 64, \rho = 0.5$, le rappel sur 64 paires chute de $1.00$ à $0.49$.

<!--en:1bf73291-->
::: {.slide title="Mémoire à interférence bornée par décroissance dépendant de l'entrée"}

<!--en:3fc613cb-->
[Oublier les paires obsolètes]{.kicker}

<!--en:aa7c9867-->
- **Fenêtre glissante effective :** à décroissance constante $a$, une paire écrite il y a $\ell$ pas porte le poids $a^\ell$, dont la somme vaut $\frac{1}{1 - a}$ ($10$ paires en $a = 0.9$ ; $100$ paires en $a = 0.99$).

<!--en:88fafa97-->
- **Interférence stationnaire bornée :** la somme des carrés des poids vaut $\frac{1}{1 - a^2}$, ce qui borne l'interférence quadratique espérée à toute longueur $T$ par $\frac{1}{(1 - a^2)d_k}$.

<!--en:2259d6f9-->
::: {.slide title="Mamba et Mamba-2 comme récurrences matricielles atténuées"}

<!--en:aed72d15-->
[Unifier SSM et attention linéaire]{.kicker}

<!--en:b2b5f05e-->
Empiler les $H$ états de canaux $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ du SSM sélectif de Mamba (§{sec_mamba}) comme lignes d'une matrice $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ met en évidence exactement la même structure de mémoire à produit dyadique :

<!--en:aa44cf48-->
| Architecture | Valeur $\mathbf{v}_t$ | Clé $\mathbf{k}_t$ et requête $\mathbf{q}_t$ | Structure de décroissance sur $\mathbf{S}_{t-1} \in \mathbb{R}^{d_v \times d_k}$ |

<!--en:f15cde86-->
| **Attention linéaire** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Aucune décroissance ($a_t = 1$) |

<!--en:01458323-->
| **RetNet** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Scalaire fixe $a \in (0, 1)$ par tête |

<!--en:086dc0b2-->
| **Mamba-2 / GLA scalaire** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Scalaire $a_t \in (0, 1)$ dépendant de l'entrée par tête |

<!--en:9588f14f-->
| **GLA à décroissance vectorielle** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Par coordonnée de clé $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ ($\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$) |

<!--en:2e9a9697-->
| **Mamba-1 (§{sec_mamba})** | $\boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$ | $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$ | Matrice pleine élément par élément $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\boldsymbol{\Lambda})$ |

<!--en:4ebdb208-->
::: {.slide title="Dualité d'espace d'états (SSD) : récurrence et forme duale masquée"}

<!--en:37aa3886-->
[Formes primale et duale]{.kicker}

<!--en:7a0e571c-->
- **Dualité d'espace d'états (Dao et Gu, 2024) :** la récurrence primale en $O(T d_v d_k)$, $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$, et la forme duale d'attention linéaire à masque causal en $O(T^2 d)$ calculent exactement la même sortie $\mathbf{Y}$ avec $L_{ts} = \prod_{r=s+1}^t a_r$.

<!--en:5d9bdb44-->
::: {.slide title="Structure semi-séparable par blocs et entraînement par blocs"}

<!--en:a1391d3c-->
[Découpage en blocs adapté au matériel]{.kicker}

<!--en:3e604d70-->
Partitionner $T$ jetons en $T/m$ blocs de longueur $m$ combine les GEMM sur Tensor Cores avec un passage à l'échelle linéaire :

<!--en:13cebff9-->
1. **Intra-bloc (blocs diagonaux bleus $m \times m$) :** évaluer $(\mathbf{L}_{\text{diag}} \odot \mathbf{Q}_c \mathbf{K}_c^\top)\mathbf{V}_c$ en parallèle sur tous les blocs par multiplication matricielle par lots.

<!--en:ca65f455-->
2. **Balayage inter-blocs (blocs hors diagonale orange) :** comme $L_{ts}$ se factorise aux frontières des blocs, chaque bloc hors diagonale de $\mathbf{L}$ est de **rang $1$** (et de rang $\le d_k$ dans $\mathbf{L}\odot\mathbf{Q}\mathbf{K}^\top$). Le balayage des états de fin de bloc $\mathbf{S}^{(c)} = \gamma^{(c)}\mathbf{S}^{(c-1)} + \text{writes}^{(c)}$ de taille $d_v \times d_k$ sur $T/m$ blocs s'effectue en $\lceil\log_2(T/m)\rceil$ étapes.

<!--en:5e3e535d-->
3. **Lecture de l'état passé :** ajouter $(a_1\cdots a_t)\mathbf{S}^{(c-1)}\mathbf{q}_t$ à chaque position du bloc.

<!--en:cc29b9e4-->
::: {.slide title="Vérifier l'équivalence des formes récurrente, duale et par blocs"}

<!--en:1b718c47-->
[Vérification numérique]{.kicker}

<!--en:6b4b4ab2-->
Comparaison de `linear_attention_recurrent` séquentielle, `linear_attention_dual` complète $T \times T$ et `chunked_linear_attention` ($m \in \{16, 64, 256\}$) pour $T = 512, d_k = d_v = 64$ :

<!--en:0af3e80b-->
Les trois algorithmes concordent à une erreur relative de $\sim 10^{-6}$ près tandis que le découpage en blocs ramène la mémoire de travail maximale de $O(T^2)$ à $O(Tm + (T/m)d_v d_k)$.

<!--en:3f70b439-->
::: {.slide title="Le mélangeur de séquence Gated Linear Attention (GLA)"}

<!--en:dc7d6db5-->
[Architecture de la couche]{.kicker}

<!--en:5ea195b5-->
- **Convolution causale de largeur 4 + SiLU :** lie les jetons adjacents de clé et de valeur $(t-1, t)$ avant l'écriture par produit dyadique.

<!--en:956f11f4-->
- **$\mathbf{Q}, \mathbf{K}$ normalisés en norme $\ell_2$ et décroissances log-uniformes :** impose des clés de norme unitaire et répartit les horizons initiaux des têtes sur $\tau_h \in [4, 256]$.

<!--en:354fabcf-->
- **RMSNorm par tête et porte SiLU :** stabilise l'échelle de lecture avant la projection de sortie $\mathbf{W}_o$.

<!--en:8532f0d7-->
::: {.slide title="Dispositif du banc d'essai de rappel associatif multi-requêtes"}

<!--en:00ffc4b0-->
[Test synthétique de résistance]{.kicker}

<!--en:806ac4e2-->
Un réseau de neurones entraîné obéit-il à la loi de capacité en $O(d_k d_v)$ établie pour des clés unitaires aléatoires ? Évaluation sur le **rappel associatif multi-requêtes** (Arora et al., 2024) :

<!--en:a4f0b65c-->
- **Format des séquences :** présentation de $n$ paires clé-valeur (jetons de clé distincts parmi $128$ clés possibles, suivis chacun d'un jeton de valeur issu de $4$ classes), puis de jetons de bourrage, et enfin des $n$ clés à nouveau selon une permutation aléatoire en tant que requêtes.

<!--en:a66ce3e5-->
::: {.slide title="Faire varier le nombre d'éléments d'état à nombre de paramètres constant"}

<!--en:a69fdbcb-->
[Protocole expérimental et résultats]{.kicker}

<!--en:7809603f-->
Fixons un `SeqLM` à 2 blocs de largeur $d = 32$ (environ $37{,}000$ paramètres) et partitionnons la largeur en $h \in \{8, 4, 2\}$ têtes de dimension $d_h = 32/h \in \{4, 8, 16\}$. Chaque tête maintient une matrice $d_h \times d_h$, de sorte que le nombre total d'éléments d'état par couche évolue selon $h \cdot d_h^2 \in \{128, 256, 512\}$ pour un **nombre de paramètres quasi identique** :

<!--en:da2dcc75-->
::: {.slide title="GLA entraîné obéit à la loi de capacité matricielle jusqu'à la réassociation"}

<!--en:691c7277-->
[Interprétation du rappel et étape suivante]{.kicker}

<!--en:5645bf42-->
Les courbes de rappel multi-requêtes confirment la loi d'échelle théorique et mettent en lumière un défaut persistant :

<!--en:9f5fb2eb-->
- **La capacité croît avec le nombre d'éléments d'état $h \cdot d_h^2$ :** à $4$ paires, les trois configurations de têtes atteignent $\ge 98\%$ d'exactitude. À $64$ paires, doubler les éléments d'état de $128$ ($8 \times 4^2$) à $256$ ($4 \times 8^2$) élève le rappel de $\sim 0.50$ à $\sim 0.75$, doublant approximativement le nombre de paires rappelées à exactitude fixée sans ajouter un seul paramètre entraînable.

<!--en:1102ea04-->
- **Le défaut d'écrasement additif :** comme $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ ne fait qu'*additionner* des produits dyadiques, réassocier une clé existante $\mathbf{k}$ à une nouvelle valeur $\mathbf{v}^{\text{new}}$ renvoie une superposition de l'ancienne et de la nouvelle valeur. Apprendre à l'état matriciel à **lire avant d'écrire** est l'objectif de §{sec_deltanet}.

<!--en:3245cd82-->
::: {.slide title="Vérification des acquis : capacité, mémoire par blocs et dualité"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:aa6b5a39-->
Résoudre les trois questions suivantes :

<!--en:5916cec1-->
1. À largeur $d = 256$, comparer le nombre d'éléments d'état par couche d'une couche `GatedLinearAttention` à 8 têtes ($d_h = 32$) et d'une couche à 4 têtes ($d_h = 64$). Laquelle stocke le plus de paires clé-valeur, et selon quel facteur ?

<!--en:793b0633-->
2. Pour une tête avec $T = 4{,}096$ et $d_k = d_v = 64$ en `float32` ($4$ octets), quelle mémoire occupe le masque dual complet $T \times T$, $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$, par rapport à une évaluation par blocs de taille $m = 64$ ?

<!--en:6a3e45e9-->
3. Sous une décroissance constante $a = 0.95$, quel est le nombre effectif de paires passées retenues $1/(1 - a)$, et quelle est l'interférence quadratique maximale espérée $1/((1 - a^2)d_k)$ en $d_k = 64$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:803a563c-->
1. $8$ têtes de $32 \times 32$ contiennent $8 \times 1{,}024 = \mathbf{8{,}192\text{ entries}}$ (éléments) ; $4$ têtes de $64 \times 64$ contiennent $4 \times 4{,}096 = \mathbf{16{,}384\text{ entries}}$, soit **deux fois plus d'éléments d'état et une capacité en paires $\sim 2\times$ supérieure** pour exactement le même nombre de paramètres dans $W_{qkv}$.

<!--en:3b09942a-->
2. Matrice duale complète : $4{,}096^2 \times 4\text{ B} = \mathbf{64\text{ MB}}$ ; par blocs ($64$ blocs de masques $64 \times 64$ + $64$ états de blocs $64 \times 64$) : $2 \times 64 \times 64^2 \times 4\text{ B} = \mathbf{2\text{ MB}}$ ($32\times$ plus compact, croissant linéairement avec $T$).

<!--en:056b13fc-->
3. Fenêtre effective : $1/(1 - 0.95) = \mathbf{20\text{ pairs}}$ ; borne d'interférence stationnaire : $1 / ((1 - 0.95^2) \times 64) \approx 1 / (0.0975 \times 64) \approx \mathbf{0.16}$.

<!--en:633073dc-->
::: {.slide title="Résumé : récurrences à état matriciel et attention linéaire"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:155c8c60-->
| Propriété / Mécanisme | Forme mathématique | Passage à l'échelle et rôle de modélisation |

<!--en:64c7f360-->
| **Mémoire à produit dyadique** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k}$, $\mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t$ | Équivalence avec l'attention linéaire causale $\sum_{s \le t} (\mathbf{k}_s^\top \mathbf{q}_t)\mathbf{v}_s$ |

<!--en:cd63b668-->
| **Interférence à clés aléatoires** | $\mathbb{E}\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\|^2 = (n - 1)/d_k$ | L'erreur isotrope se projette sur le livre de codes avec une variance $(n-1)/(d_k d_v)$ |

<!--en:583391e8-->
| **Échelle de capacité de rappel** | $n_{\max} \propto d_k d_v$ par tête ($d^2 / h$ par couche) | Moins de têtes mais plus larges stockent proportionnellement plus de paires à paramètres égaux |

<!--en:e7a535fd-->
| **Dualité d'espace d'états (SSD)** | $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$, $L_{ts} = \prod_{r=s+1}^t a_r$ | Unifie récurrence matricielle atténuée et attention linéaire masquée |

<!--en:de2f4c6a-->
| **Entraînement par blocs** | GEMM diagonaux de taille $m$ + balayage à $(T/m)$ pas | Exploite les blocs hors diagonale de rang 1 pour une mémoire en $O(T)$ et la vitesse des Tensor Cores |
