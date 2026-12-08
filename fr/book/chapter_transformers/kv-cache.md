<!--en:4ebbe344-->
# Le cache KV et la réduction de la mémoire cache

<!--en:a53c9ef7-->
Observons attentivement ce que fait `GPT.generate` (:numref:`subsec_gpt-sampling`) au pas de décodage $t$ : pour échantillonner le jeton $t+1$, la méthode exécute une passe avant complète sur l'intégralité du préfixe $x_{1:t}$ de longueur $t$, ne lit que le dernier vecteur de logits $\mathbf{z}_t \in \mathbb{R}^V$, ajoute $x_{t+1}$, puis au pas $t+1$ refait passer $x_{1:t+1}$ à travers l'ensemble des $L$ blocs depuis le début. Comme l'attention causale est triangulaire inférieure, la représentation en position $s \le t$ à chaque couche ne dépend que des jetons $1, \dots, s$ : recalculer au pas $t$ les clés et les valeurs aux positions $1, \dots, t-1$ reproduit donc très exactement les tenseurs déjà calculés au pas $t-1$. Sur $T$ jetons générés, ce recalcul redondant fait passer $O(T^2)$ jetons dans les matrices de poids là où $T$ suffiraient.

<!--en:c3194b5d-->
La conservation des clés et des valeurs passées dans une **mémoire cache clés-valeurs**, ou **cache KV** (KV cache), (:numref:`fig_kv-cache`) supprime cette redondance : au pas $t$, chaque couche ne projette que l'unique nouveau jeton $x_t$ en $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$, écrit $(\mathbf{k}_t, \mathbf{v}_t)$ dans l'emplacement $t$ d'un tampon préalloué et fait porter l'attention de $\mathbf{q}_t$ sur le préfixe mis en cache $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$.

<!--en:1062e509-->
L'élimination des FLOP redondants met toutefois à nu un goulot d'étranglement matériel : **la capacité mémoire et la bande passante mémoire**. Lors du décodage jeton par jeton, chaque jeton généré doit lire en flux continu à la fois les poids du modèle et l'intégralité du cache KV depuis la mémoire du GPU (HBM) afin d'effectuer quelques produits matrice-vecteur. Pour de longs contextes ou de grands lots, le cache KV atteint plusieurs dizaines de gigaoctets et plafonne le débit de décodage. La première moitié de cette section construit la passe avant avec cache et analyse le **préremplissage** (prefill), le **décodage** (decode) et la **mise en lots** sur le modèle roofline matériel. La seconde moitié (:numref:`sec_kv-cache-reduction`) comprime le cache KV selon ses trois dimensions : le nombre de têtes (**GQA/MQA**), la largeur de canal (**projections clés-valeurs de faible rang**) et la longueur de séquence (**fenêtres glissantes avec puits d'attention**).

<!--en:f6154d1c-->
## Du recalcul à la mise en cache

<!--en:27b3595e-->
![Un pas de décodage à la position $t$. La génération naïve recalcule chaque ligne de clés, de valeurs et de scores du préfixe pour n'utiliser ensuite que la dernière ligne. Avec un cache KV, les clés et valeurs passées sont lues en mémoire, et le pas ne calcule qu'une seule nouvelle clé, une nouvelle valeur et une nouvelle ligne de scores.](../img/mdl-transformers-kv-cache.svg)

<!--en:91a2b96a-->
### La passe avant avec cache

<!--en:f1eb1560-->
Pourquoi mettons-nous en cache les clés et les valeurs $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ dans chaque bloc plutôt que les requêtes $\mathbf{Q}_{1:t}$ ou les états résiduels $\mathbf{H}_{1:t}$ ? Sous masquage causal, la requête $\mathbf{q}_s$ ($s < t$) n'est utilisée qu'au moment d'émettre le jeton $s+1$ et n'est plus jamais consultée par la suite. De plus, mettre en cache les clés $\mathbf{k}_s$ *après rotation RoPE* ainsi que les valeurs $\mathbf{v}_s$ (chacune de forme $(B, H_{\textrm{kv}}, 1, d_h)$) évite d'avoir à reprojeter les jetons passés par $\mathbf{W}_k, \mathbf{W}_v$ ou à leur réappliquer RoPE.

<!--en:d56be464-->
`init_cache` préalloue des tampons de clés et de valeurs initialisés à zéro `ks, vs` de forme $(B, H_{\textrm{kv}}, T_{\max}, d_h)$ pour chacun des $L$ blocs. La :numref:`fig_mdl-transformers-kv-buffer` illustre un tel tampon en cours de génération : les emplacements antérieurs à la position $t$ sont remplis, le pas courant écrit dans l'emplacement $t$, et les emplacements suivants valent encore zéro et sont dissimulés par le masque.

<!--en:a47f30bc-->
![Le tampon de cache d'un bloc pendant le pas à la position $t$ (une séquence, une tête clés-valeurs). Les emplacements $0, \dots, t-1$ contiennent les clés et valeurs des pas précédents. Le pas écrit $\mathbf{k}_t$ et $\mathbf{v}_t$ dans l'emplacement $t$. Les emplacements après $t$ valent encore zéro et le masque les dissimule, de sorte que la requête $t$ porte son attention sur les emplacements $0, \dots, t$.](../img/mdl-transformers-kv-buffer.svg)

<!--en:718cb812-->
`forward_cached(model, X, ks, vs, t)` traite une tranche `X` de $n$ nouveaux jetons à partir du décalage de position `t` (en transmettant `offset=t` à RoPE ou en indexant `pos_emb[t:t+n]`), écrit leurs clés et valeurs dans `[:, :, t:t+n, :]` et calcule l'attention sur `[:, :, :t+n, :]` :

<!--en:b5e297bb-->
À l'aide de `forward_cached`, `generate_cached` scinde la génération en deux phases : (1) le **préremplissage**, qui traite l'intégralité de l'instruction de longueur $T_p$ en un seul appel parallèle (`t = 0, n = T_p`), et (2) le **décodage**, qui traite un unique nouveau jeton échantillonné par pas (`n = 1` aux décalages `t = T_p, T_p+1, ...`) :

<!--en:3cc1ed95-->
### Vérification de l'équivalence exacte

<!--en:55fda0b8-->
Avant de chronométrer `generate_cached`, nous vérifions que le préremplissage d'une instruction suivi d'une avancée jeton par jeton à travers le cache produit **exactement les mêmes logits** (à l'arrondi en virgule flottante près, $\sim 10^{-6}$) que l'exécution de `model(X)` en une seule fois sur la séquence complète, tant pour `pos='rope'` que pour `pos='learned'` :

<!--en:a5cbd2bb-->
Nous instancions à présent un `GPT` à 3 blocs avec plongements positionnels rotatifs (`pos='rope'`) puis absolus appris (`pos='learned'`), préremplissons les $16$ premiers jetons d'une séquence de $48$ jetons en un appel, parcourons les $32$ positions restantes un jeton à la fois et mesurons l'écart absolu maximal par rapport à la passe avant complète sans cache `model(x)` :

<!--en:5be1fa40-->
### Mesure de l'accélération du quadratique au linéaire

<!--en:ec74c8d8-->
Sur un modèle à 12 couches de la taille de GPT-2 ($d = 768, H = 12, L = 12$), la comparaison du temps réel d'exécution d'une passe avant sans cache sur $n$ jetons (`time_forward`, que le décodage naïf répète à *chaque* pas) avec celui d'un pas de décodage avec cache à une longueur de contexte $n$ (`time_decode`) montre pourquoi la mise en cache est indispensable pour la génération à long contexte :

<!--en:5833f957-->
Nous définissons ensuite deux fonctions de chronométrage à l'aide de `d2l.Benchmark` : `time_forward(model, n)` mesure une passe avant compilée sur un préfixe complet de $n$ jetons, tandis que `time_decode(model, batch_size, n)` calcule la latence réelle moyenne de $32$ pas de décodage avec cache d'un jeton à partir de la longueur de contexte $n$ :

<!--en:e5763145-->
Le balayage de la longueur de contexte $n$ selon les puissances de deux de $256$ à $4{,}032$ jetons met en contraste la croissance linéaire de chaque pas sans cache avec la latence quasi constante d'un pas de décodage avec cache :

<!--en:4b5ab363-->
Le tracé des deux courbes de latence par jeton en échelle log-log révèle un pas naïf dont le coût croît proportionnellement à la longueur de contexte $n$ et un pas avec cache pratiquement plat (la nouvelle requête est toujours comparée aux $n$ clés en cache, mais ce terme présente une constante très faible) :

<!--en:dfc965db-->
Cumulé sur la génération de bout en bout de $256$ nouveaux jetons après une instruction de $3{,}584$ jetons, le remplacement de `model.generate` par `model.generate_cached` procure une accélération en temps réel supérieure à un ordre de grandeur :

<!--en:cd91e1c8-->
## Capacité mémoire et modèle roofline matériel

<!--en:5f90fd33-->
Pour un modèle comportant $L$ blocs, une taille du lot $B$, une longueur de séquence $n$ et $H_{\textrm{kv}}$ têtes clés-valeurs de largeur $d_h$ stockées à raison de $b$ octets par nombre ($b = 4$ en FP32, $2$ en BF16/FP16, $1$ en FP8), chaque bloc conserve deux tenseurs ($\mathbf{K}$ et $\mathbf{V}$) de forme $(B, H_{\textrm{kv}}, n, d_h)$. L'empreinte mémoire totale du cache KV vaut donc

<!--en:f6881c86-->
L'évaluation de `kv_cache_bytes` sur notre modèle FP32 à 124M de paramètres pour $n = 4{,}096$ jetons confirme que les tampons de cache alloués coïncident avec l':eqref:`eq_kv-cache-bytes` ($288\textrm{ MiB}$) et dépassent déjà la moitié de l'empreinte de $471\textrm{ MiB}$ des poids du modèle :

<!--en:a97d9621-->
### Préremplissage face au décodage sur le modèle roofline

<!--en:a6320d44-->
Pourquoi le préremplissage de 2048 jetons a-t-il pris un temps par appel du même ordre de grandeur qu'une quinzaine de pas de décodage d'un seul jeton ? Le **modèle roofline** (:numref:`fig_kv-cache-roofline`) explique cet écart par l'**intensité arithmétique** (nombre de FLOP exécutés par octet transféré entre la mémoire HBM et les unités de calcul) :

<!--en:765b16fe-->
- **Préremplissage ($n = 2048$ jetons en parallèle, limité par le calcul) :** chaque matrice de poids $\mathbf{W}$ est lue une seule fois depuis la HBM et multipliée par $B n$ vecteurs de jetons ($2 B n N_{\textrm{params}}$ FLOP pour $b_w N_{\textrm{params}}$ octets de poids), ce qui donne une intensité arithmétique d'environ $\sim 2 B n / b_w \gg 80\textrm{ FLOPs/byte}$, bien au-dessus du point de crête du GPU, saturant ainsi les cœurs tensoriels.

<!--en:40694422-->
- **Décodage d'un flux unique ($B = 1, n = 1$ jeton par pas, limité par la bande passante mémoire) :** chaque pas n'exécute que $2 N_{\textrm{params}}$ FLOP matrice-vecteur tout en lisant **l'intégralité** des $b_w N_{\textrm{params}}$ octets de poids ainsi que $M_{\textrm{KV}}(n, 1)$ octets de cache depuis la HBM, soit une intensité arithmétique $\le 2 / b_w \approx 0.5\textrm{ FLOPs/byte}$ (en FP32, ou $1.0\textrm{ FLOP/byte}$ en BF16), plus de $100\times$ sous le plafond de calcul.

<!--en:4c39b888-->
![Le modèle roofline fp32 d'une RTX 4090. Le débit atteignable est le minimum entre le plafond de calcul, environ 83 TFLOP/s, et le produit de l'intensité arithmétique par la bande passante mémoire d'environ 1 To/s ; les deux se rejoignent au point de crête d'environ 82 FLOP par octet. Un pas de décodage d'un modèle de la taille de GPT-2 pour un contexte de 2048 jetons effectue 0,38 FLOP par octet et se situe très bas sur la pente de bande passante ; un préremplissage de 2048 jetons, à environ 780 en ne comptant que les poids et le cache, se situe sous le plafond de calcul.](../img/mdl-transformers-roofline.svg)

<!--en:dcb9f087-->
La comparaison des débits en jetons et des intensités arithmétiques résultants par rapport à un budget de bande passante HBM de $1\textrm{ TB/s}$ explique pourquoi le décodage d'un flux unique plafonne près de la limite de bande passante mémoire tandis qu'un préremplissage de $2{,}048$ jetons atteint un débit plus de $100\times$ supérieur :

<!--en:c463d52e-->
### Décodage par lots

<!--en:684fbc1b-->
Comme un pas de décodage sur un flux unique ($B = 1$) consacre l'essentiel de son temps à lire depuis la HBM les octets de poids du modèle $M_{\textrm{weights}} = b_w N_{\textrm{params}}$, décoder simultanément un lot de $B$ séquences réutilise chaque lecture de poids pour l'ensemble des $B$ jetons tout en lisant $B$ caches KV distincts ($B \, M_{\textrm{KV}}(n, 1)$ octets). Pour une bande passante mémoire $\mathcal{B}_{\textrm{HBM}}$ (octets/s), le débit de décodage limité par la bande passante (jetons/s) vaut

<!--en:d03e0ba6-->
Pour de petites valeurs de taille du lot ($B \, M_{\textrm{KV}} \ll M_{\textrm{weights}}$), le débit croît presque linéairement avec $B$ (« mise en lots gratuite ») ; lorsque $B$ ou $n$ devient grand ($B \, M_{\textrm{KV}} \gg M_{\textrm{weights}}$), les lectures du cache KV dominent le trafic HBM et le débit sature au **plafond de bande passante KV** $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$ :

<!--en:26ac2e35-->
## Réduction du cache KV

<!--en:aee8b43c-->
Comme la capacité mémoire (:eqref:`eq_kv-cache-bytes`) et le plafond de débit de décodage à grands lots (:eqref:`eq_kv-cache-batch-throughput`) dépendent tous deux de la taille du cache par séquence $M_{\textrm{KV}}(n, 1) = 2 b L n H_{\textrm{kv}} d_h$, les architectures modernes de transformeurs compriment le produit $n \cdot H_{\textrm{kv}} \cdot d_h$ selon trois axes orthogonaux :

<!--en:e2d3d42e-->
1. **Moins de têtes clés-valeurs ($H_{\textrm{kv}} < H$) :** l'attention à requêtes groupées (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` et l'attention multi-requêtes (MQA) :cite:`Shazeer.2019` partagent chaque tête clés-valeurs entre $G = H / H_{\textrm{kv}}$ têtes de requêtes (:numref:`fig_gqa`).

<!--en:7db8b26d-->
2. **Des représentations par jeton plus étroites ($2 H_{\textrm{kv}} d_h \to r$) :** les projections clés-valeurs de faible rang et l'attention latente multi-têtes (MLA) :cite:`Liu.Feng.Xue.ea.2024` compriment les clés et les valeurs de toutes les têtes en un vecteur latent de faible dimension (:numref:`subsec_kv-cache-low-rank`).

<!--en:16b2dd8a-->
3. **Un contexte mis en cache plus court ($n \to w + s$) :** l'attention à fenêtre glissante évince les jetons plus anciens qu'une fenêtre $w$, tout en conservant $s \ge 1$ jetons initiaux jouant le rôle de **puits d'attention** (attention sinks) :cite:`Xiao.Tian.Chen.ea.2024` afin que le dénominateur du softmax demeure stable (:numref:`subsec_kv-cache-sinks`).

<!--en:42bbda8c-->
![Les têtes de requêtes et les têtes clés-valeurs qu'elles lisent. L'attention multi-têtes attribue à chaque tête de requête sa propre tête clés-valeurs ; l'attention à requêtes groupées en partage une par groupe de têtes de requêtes ; l'attention multi-requêtes en partage une seule entre toutes les têtes. La taille du cache croît proportionnellement au nombre de têtes clés-valeurs.](../img/mdl-transformers-gqa.svg)

<!--en:3ba8b913-->
### Axe 1 : attention à requêtes groupées et adaptation de point de contrôle

<!--en:098f4fcb-->
Notre classe `CausalAttention` (:numref:`sec_gpt`) accepte déjà `num_kv_heads` : fixer $H_{\textrm{kv}} = H / G$ réduit $\mathbf{W}_{qkv}$ et divise $M_{\textrm{KV}}$ par un facteur $G = H / H_{\textrm{kv}}$. De plus, :citet:`Ainslie.Lee-Thorp.Jong.ea.2023` ont montré qu'un point de contrôle multi-têtes existant ($H_{\textrm{kv}} = H$) peut être converti en modèle GQA ou MQA par **pooling par moyenne** sur chaque groupe de $G$ têtes de projection de clés et de valeurs (`pool_heads`) suivi d'une **adaptation par poursuite d'entraînement** (uptraining) sur une faible fraction ($\sim 5\text{--}10\%$) du budget d'entraînement initial.

<!--en:e5952525-->
Nous comparons l'entraînement de zéro de notre `GPT` à 6 blocs au niveau de l'octet ($H = 8$) pendant 1000 pas pour $H_{\textrm{kv}} \in \{8, 2\}$ (ainsi que pour $H_{\textrm{kv}} = 2$ pendant seulement 50 pas) à la conversion du point de contrôle entraîné en $H_{\textrm{kv}} = 8$ vers $H_{\textrm{kv}} = 2$, par pooling par moyenne ou en ne conservant que la première tête de chaque groupe, aussi bien sans réentraînement (0 pas) qu'après 50 et 100 pas ($10\%$) de poursuite d'entraînement, sur deux exécutions :

<!--en:d61a3099-->
Nous entraînons à présent notre `GPT` à 6 blocs au niveau de l'octet sur `WikiText103` pour $H_{\textrm{kv}} \in \{8, 2\}$ et évaluons `pool_heads` avec un pooling `'mean'` ou `'first'` après $0$, $50$ et $100$ pas de poursuite d'entraînement :

<!--en:8a3f1ad0-->
Partager les clés et les valeurs entre 4 têtes de requêtes ($H_{\textrm{kv}} = 2$, soit un cache KV $4\times$ plus compact) n'entraîne aucune perte de qualité mesurable lorsque le modèle est entraîné de zéro (1,34 à 1,35 contre 1,34 nat/octet). Le regroupement de têtes démarre vers 2,8 nats/octet, et 100 pas de poursuite d'entraînement ramènent le modèle agrégé par moyenne à environ 1,47 nat/octet, comblant environ 90 % de l'écart, tandis que 50 pas en partant de zéro n'atteignent qu'environ 2,7 et que la conservation de la seule première tête de chaque groupe reste en retrait derrière le pooling par moyenne après adaptation.

<!--en:5303cab8-->
### Axe 2 : projections clés-valeurs de faible rang

<!--en:34edc0b3-->
Plutôt que de réduire le nombre de têtes $H_{\textrm{kv}}$, pouvons-nous comprimer le vecteur concaténé clés-valeurs de dimension $2 d$, $[\mathbf{k}_t; \mathbf{v}_t] \in \mathbb{R}^{2d}$, de chaque jeton à la couche $i$ dans un sous-espace de rang $r$ ($r \ll 2d$) ? Nous testons cette idée directement sur **GPT-2 Small** préentraîné (`124M`, où $d = 768$ et $2d = 1536$) sur un passage de $T = 1024$ jetons de *The Time Machine* :

<!--en:b25809ca-->
Afin d'intercepter et de transformer les clés et les valeurs au sein de chaque couche sans réécrire `GPT`, nous définissons `forward_blocks(model, X, attn_fn)`, qui délègue l'attention du bloc $i$ à une fonction de rappel `attn_fn(q, k, v, i)`, puis vérifions que l'attention causale standard coïncide avec `gpt2(x)` à $10^{-5}$ près tout en établissant notre perte de référence `tail_loss` sur les positions $512 \dots 1023$ :

<!--en:4138db14-->
L'utilisation des 1024 jetons suivants de l'ouvrage (`calib`) pour ajuster une base empirique d'analyse en composantes principales (ACP/SVD) $\mathbf{U}_i \in \mathbb{R}^{2d \times r}$ sur les lignes clés-valeurs concaténées de chaque couche (`fit_bases`), suivie de la projection des clés et valeurs du passage évalué `x` sur les $r \in \{512, 256, 128\}$ premières directions (`projected`), mesure à quel point le cache KV de GPT-2 est compressible même sans réentraînement :

<!--en:5e43661f-->
Comme chaque bloc calcule ses $2d$ clés et valeurs à partir d'une seule entrée de dimension $d$ au moyen d'une matrice et d'un biais uniques, celles-ci résident dans un sous-espace affine de dimension $d = 768$ seulement, ce qu'indique la mention « of 768 » dans la sortie. Même une projection linéaire post-hoc comprime les vecteurs KV de GPT-2 d'un facteur $6\times$ ($r = 256$ sur $2d = 1536$) sans dégradation mesurable (3,61 contre 3,58 nats), tandis que $r = 128$ coûte plus d'un demi-nat ; lorsque le goulot d'étranglement de faible rang est entraîné de bout en bout comme dans l'**attention latente multi-têtes (MLA)** de DeepSeek-V2/V3 :cite:`Liu.Feng.Xue.ea.2024`, un unique vecteur latent de dimension 512 remplace les clés et valeurs de toutes les têtes avec un taux de compression $>16\times$.

<!--en:69f7ea47-->
### Axe 3 : fenêtres glissantes et puits d'attention

<!--en:215527fd-->
Notre troisième axe borne la longueur de séquence $n$ conservée dans le cache à une fenêtre glissante des $w$ jetons les plus récents (:numref:`sec_windowed-linear-attention`). Toutefois, si nous appliquons une pure fenêtre glissante ($w = 256$) à GPT-2 préentraîné sur un passage de 1024 jetons, l'entropie croisée sur les derniers jetons ($t \ge 512$) bondit d'environ $\sim 3.6$ nats à plus de $8$ nats.

<!--en:b58bef88-->
Pour en comprendre la raison, `sink_mass` mesure la probabilité d'attention moyenne que les requêtes aux positions $t \ge 64$ attribuent au **jeton 0** (le tout premier jeton de la séquence) dans chacune des 12 couches de GPT-2 :

<!--en:9cb64c07-->
Dans les couches intermédiaires et supérieures de GPT-2, les requêtes placent **de 30 % à près de 60 % de la totalité de leur poids d'attention sur le jeton 0**, quel que soit le mot situé à la position 0. Comme la somme des probabilités du softmax doit valoir $1$, les têtes d'attention se servent du ou des tout premiers jetons, seules positions visibles par *chaque* requête causale, comme **puits d'attention** par défaut :cite:`Xiao.Tian.Chen.ea.2024` lorsqu'aucun jeton local ne correspond. Dès qu'une pure fenêtre glissante dépasse la position 0 ($t \ge w$), le retrait du jeton 0 du dénominateur du softmax reporte cette masse de probabilité de $30\text{--}60\%$ sur les jetons restants de la fenêtre et brouille le flux résiduel.

<!--en:b46ea181-->
Le simple maintien de $s \in \{1, 4\}$ jetons puits initiaux fixés en tête du cache aux côtés des $w = 256$ jetons les plus récents (soit $w + s$ jetons mis en cache au total) rétablit presque intégralement la perte de validation de GPT-2 à son niveau en contexte complet :

<!--en:4304831a-->
## Comparaison des méthodes de réduction du cache

<!--en:434460fc-->
:Synthèse des mécanismes de réduction du cache KV selon les trois facteurs de $M_{\textrm{KV}} = 2 b B L n H_{\textrm{kv}} d_h$.

<!--en:7fa37808-->
| Méthode | Facteur réduit | Nombres stockés par séquence | Entraînement requis ? |

<!--en:726b8869-->
| **Têtes KV partagées (GQA, MQA)** :cite:`Shazeer.2019,Ainslie.Lee-Thorp.Jong.ea.2023` | Têtes $H_{\textrm{kv}} < H$ | $2 L n H_{\textrm{kv}} d_h$ | Oui : entraînement de zéro ou adaptation ($\sim 5\text{--}10\%$) |

<!--en:68887846-->
| **Vecteur latent de faible rang (MLA)** :cite:`Liu.Feng.Xue.ea.2024` | Largeur $2 H_{\textrm{kv}} d_h \to r$ | $\approx L n r$ (plus une petite clé rotative) | Oui pour MLA ; une base SVD post-hoc fonctionne jusqu'à $\sim 6\times$ |

<!--en:54c1e51d-->
| **Fenêtre glissante avec puits** :cite:`Xiao.Tian.Chen.ea.2024` | Longueur $n \to w + s$ | $2 L (w + s) H_{\textrm{kv}} d_h$ | Fonctionne sans réentraînement sur modèles préentraînés dès $s \ge 1$ |

<!--en:30ac03ff-->
## Résumé

<!--en:6614a6e0-->
La **mise en cache KV** conserve les clés post-RoPE et les valeurs des jetons passés afin que chaque pas de décodage ne projette que l'unique nouveau jeton (`n = 1`), réduisant le travail de projection sur $T$ jetons générés de $O(T^2)$ à $O(T)$ évaluations de jetons (et le calcul des scores d'attention de $O(T^3)$ à $O(T^2)$) tout en produisant des logits identiques. Sur le modèle roofline matériel (:numref:`fig_kv-cache-roofline`), le service en inférence se scinde en un **préremplissage** limité par le calcul ($n = T_p$ jetons de l'instruction traités en parallèle à haute intensité arithmétique) et un **décodage** limité par la bande passante mémoire ($n = 1$ jeton par pas à faible intensité arithmétique). Le **décodage par lots** amortit la lecture des poids sur $B$ séquences simultanées (:eqref:`eq_kv-cache-batch-throughput`), faisant croître le débit linéairement avec $B$ jusqu'à ce que le trafic du cache KV domine et que le débit sature à $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$. Pour relever à la fois la capacité mémoire et le débit à grands lots, les architectures modernes compriment $M_{\textrm{KV}} = 2 b L n H_{\textrm{kv}} d_h$ (:eqref:`eq_kv-cache-bytes`) selon trois axes orthogonaux (:numref:`tab_kv-cache-reduction`) : le nombre de têtes (**GQA/MQA**), la largeur de canal (**KV de faible rang / MLA**) et la longueur de séquence (**fenêtres glissantes avec puits d'attention**).

<!--en:2294243a-->
## Exercices

<!--en:3ef60c5b-->
1. **Mémoire cache et limites de lot d'un modèle 70B.** Llama 3.1 70B possède $L = 80$ couches, une dimension cachée $d = 8192$, $H = 64$ têtes de requêtes ($d_h = 128$) et $H_{\textrm{kv}} = 8$ têtes clés-valeurs, stockées en BF16 ($b = 2$ octets).
   1. Utilisez l':eqref:`eq_kv-cache-bytes` pour calculer la taille du cache KV $M_{\textrm{KV}}(n, 1)$ d'une séquence unique à la longueur de contexte maximale $n = 131{,}072$ ($128\textrm{K}$), et comparez-la au coût qu'aurait ce cache sous MHA standard ($H_{\textrm{kv}} = 64$).
   2. Sur un nœud à 8 GPU disposant de $8 \times 80 = 640\textrm{ GB}$ de mémoire HBM totale (dont $140\textrm{ GB}$ contiennent les poids BF16 du modèle), quelle est la taille du lot maximale $B$ de séquences de $128\textrm{K}$ jetons qui peut tenir dans les $500\textrm{ GB}$ restants sous GQA ($H_{\textrm{kv}} = 8$) par rapport à MHA ($H_{\textrm{kv}} = 64$) ?
   :exlabel:`ex_kv-cache-70b`

<!--en:b7661909-->
2. **Débit de décodage par lots et plafond de bande passante KV.** Servez le modèle 70B de l'exercice :exref:`ex_kv-cache-70b` à la longueur de contexte $n = 32{,}768$ sur un système offrant une bande passante HBM agrégée $\mathcal{B}_{\textrm{HBM}} = 24\textrm{ TB/s}$ et $M_{\textrm{weights}} = 140\textrm{ GB}$.
   1. Évaluez la borne supérieure de bande passante de l':eqref:`eq_kv-cache-batch-throughput` pour des valeurs de taille du lot $B \in \{1, 8, 32, 128, 512\}$ tant pour GQA ($H_{\textrm{kv}} = 8$) que pour MHA ($H_{\textrm{kv}} = 64$).
   2. Pour quelle taille du lot $B_{1/2}$ chaque configuration atteint-elle la moitié de son plafond asymptotique $\lim_{B \to \infty} \textrm{Throughput}(B, n) = \mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$ ?
   :exlabel:`ex_kv-cache-70b-batch`

<!--en:6df49ae2-->
3. **Partage de préfixe entre $K$ complétions.** Supposons que $K = 16$ séquences d'un lot partagent une instruction système commune de $n_{\textrm{shared}} = 4096$ jetons et que chacune ait généré $n_{\textrm{unique}} = 256$ jetons propres. Modifiez le dénominateur de l':eqref:`eq_kv-cache-batch-throughput` lorsque le cache KV du préfixe partagé est stocké et lu **une seule fois** par pas pour l'ensemble des $K$ séquences, et calculez l'accélération de débit résultante en $K = 16$ pour le modèle 70B GQA.
   :exlabel:`ex_kv-cache-shared-reads`

<!--en:84ebd5d7-->
4. **Quantification INT8 / FP8 du cache KV.** Stockez les clés et les valeurs mises en cache de GPT-2 dans `forward_blocks` à l'aide d'une quantification entière symétrique sur 8 bits par jeton : pour chaque vecteur de jeton $\mathbf{u} \in \mathbb{R}^d$, calculez le facteur d'échelle $s = \max_j |u_j| / 127$, quantifiez $\tilde{\mathbf{u}} = s \cdot \textrm{round}(\mathbf{u} / s)$ et utilisez $\tilde{\mathbf{u}}$ dans l'attention. Mesurez la variation de `tail_loss` sur `x` lorsque les clés et valeurs sont quantifiées sur 8 bits ($4\times$ plus compact que le cache FP32, $2\times$ plus compact qu'en BF16) par rapport à 4 bits (`max / 7`, $8\times$ / $4\times$).
   :exlabel:`ex_kv-cache-quantization`

<!--en:0bdb69b2-->
5. **Puits d'attention et logit de puits virtuel ($\textrm{softmax}_1$).** :citet:`Xiao.Tian.Chen.ea.2024` et gpt-oss (:numref:`tab_modern-recipe`) observent qu'une tête a besoin d'un puits d'attention parce que le softmax usuel impose une somme des poids d'attention égale à $1$.
   1. Remplacez le softmax de `forward_blocks` par $\textrm{softmax}_1(\mathbf{s})_j = \frac{e^{s_j}}{e^{b} + \sum_{m} e^{s_m}}$ (en ajoutant au dénominateur un logit de puits hors jeton $b = 5.0$ sans ajouter de vecteur de valeur).
   2. Évaluez la pure fenêtre glissante ($w = 256, s = 0$ jeton puits conservé) sur GPT-2 avec $b = 5.0$. Quelle part de la flambée de perte observée pour $s = 0$ ce logit virtuel au dénominateur élimine-t-il ?
   :exlabel:`ex_kv-cache-sink-logit`

<!--en:08408049-->
6. **Absorption des reconstructions clés-valeurs de faible rang dans $\mathbf{W}_q$ et $\mathbf{W}_o$.** Supposons que la couche $\ell$ comprime chaque jeton $j$ en un unique vecteur latent $\mathbf{c}_j \in \mathbb{R}^r$ ($r \ll d_h H$), à partir duquel la clé et la valeur de la tête $m$ sont reconstruites via $\mathbf{k}_{j,m} = \mathbf{c}_j \mathbf{B}_{k,m}$ et $\mathbf{v}_{j,m} = \mathbf{c}_j \mathbf{B}_{v,m}$ ($\mathbf{B}_{k,m}, \mathbf{B}_{v,m} \in \mathbb{R}^{r \times d_h}$).
   1. Montrez que $\mathbf{q}_{t,m}\mathbf{k}_{j,m}^\top = (\mathbf{x}_t \mathbf{W}_{q,m} \mathbf{B}_{k,m}^\top)\mathbf{c}_j^\top$ et que $\bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{v}_{j,m}\bigr)\mathbf{W}_{o,m} = \bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{c}_j\bigr)(\mathbf{B}_{v,m}\mathbf{W}_{o,m})$.
   2. Expliquez pourquoi l'absorption de $\mathbf{B}_{k,m}^\top$ dans $\mathbf{W}_{q,m}$ et de $\mathbf{B}_{v,m}$ dans $\mathbf{W}_{o,m}$ lors du décodage évite de jamais matérialiser en HBM les clés complètes $\mathbf{k}_{j,m}$ ou les valeurs complètes $\mathbf{v}_{j,m}$, puis expliquez pourquoi DeepSeek-V2/V3 applique RoPE à une clé étroite découplée distincte $\mathbf{k}_j^{\textrm{RoPE}}$ plutôt que de faire tourner $\mathbf{c}_j \mathbf{B}_{k,m}$.
   :exlabel:`ex_kv-cache-absorbed`

<!--en:a3c66b42-->
7. **Implémentation d'un cache circulaire de taille fixe pour le flux continu.** Écrivez une variante `StreamingCache` de `init_cache` et de `forward_cached` qui ne préalloue que $s + w$ emplacements de jetons par couche (en conservant les $s = 4$ premières positions puits dans les emplacements $0 \dots s-1$ et en écrasant les emplacements $s + ((t - s) \bmod w)$ dans un tampon circulaire pour $t \ge s$), puis vérifiez qu'elle engendre 2048 jetons avec une mémoire cache constante en $O(s + w)$. Comme `gpt2` ne possède que 1024 positions apprises, utilisez soit un modèle à positions rotatives (`pos='rope'`), dont l'indice de position peut croître sans borne, soit attribuez à chaque jeton de `gpt2` la position de son emplacement dans le cache, selon le procédé employé par :citet:`Xiao.Tian.Chen.ea.2024`.
   :exlabel:`ex_kv-cache-streaming`

<!--en:9f984824-->
[Discussions](https://d2l.discourse.group/t/36776)

<!--en:003eaccb-->
Le cache KV, le modèle roofline matériel et la réduction du cache<br>**mise en cache KV · préremplissage face au décodage · intensité arithmétique · débit par lots · GQA et sur-entraînement · MLA de faible rang · puits d'attention**

<!--en:e58995e3-->
::: {.slide title="La génération naïve effectue 250× de travail redondant"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:b40bd735-->
- **`GPT.generate` naïf (travail en $O(T^2)$) :** réexécute le préfixe complet $3{,}584, 3{,}585, \dots, 3{,}839$ à chaque jeton généré ($950{,}144$ évaluations de jetons).

<!--en:8f8de9a3-->
- **Pourquoi le recalcul du passé est redondant :** sous un masque causal, $(\mathbf{k}_s, \mathbf{v}_s)$ à la position $s < t$ ne change jamais lorsque le jeton $t$ arrive.

<!--en:8f1123af-->
- **Génération avec cache (travail en $O(T)$) :** traite une seule fois l'instruction et une seule fois chaque nouveau jeton ($3{,}840$ évaluations, soit **$250\times$ moins de travail**).

<!--en:0e978d61-->
::: {.slide title="La causalité fige les clés et les valeurs passées"}

<!--en:e49b26ee-->
[Principe de la mise en cache]{.kicker}

<!--en:af8f48dd-->
- **Que mettre en cache dans chaque bloc :** la requête $\mathbf{q}_s$ ($s < t$) ne sert qu'à émettre le jeton $s+1$ et n'est plus jamais réutilisée. Seules les clés post-RoPE $\mathbf{K}_{1:t}$ et les valeurs $\mathbf{V}_{1:t}$ sont lues aux pas suivants.

<!--en:845101a4-->
- **Phase 1 – Préremplissage ($n = T_p$ jetons) :** traite toute l'instruction en une passe avant parallèle (`offset = 0`), remplissant les emplacements $0, \dots, T_p - 1$ du cache.

<!--en:5dce16dd-->
- **Phase 2 – Décodage ($n = 1$ jeton/pas) :** ne projette que le dernier jeton $x_t$ en $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$, écrit dans l'emplacement $t$ et fait porter l'attention de $\mathbf{q}_t$ sur $(\mathbf{K}_{0:t}, \mathbf{V}_{0:t})$ en cache.

<!--en:d9855c47-->
::: {.slide title="Tampons statiques préalloués et décalages de position"}

<!--en:a67ece75-->
[Architecture des tampons]{.kicker}

<!--en:5675e9a5-->
- **Allocation de tampons de forme fixe (`init_cache`) :** préalloue par bloc des tenseurs nuls `ks[i], vs[i]` de forme $(B, H_{\text{kv}}, T_{\max}, d_h)$ avant le début de la génération.

<!--en:6a6ecab7-->
- **Décalage de position `t` et masque booléen :** fait tourner requêtes et clés au décalage $t$ et masque les emplacements non écrits $> t$ (`arange(T_max) <= pos[:, None]`), gardant des formes statiques afin que le compilateur ne compile le pas de décodage **qu'une seule fois**.

<!--en:796ed340-->
::: {.slide title="Le pas avec cache : écrire une case, lire le préfixe" only="pytorch"}

<!--en:ce0f4436-->
[Implémentation]{.kicker}

<!--en:d1dc40ac-->
Dans `forward_cached`, chaque bloc pré-normalisé ne projette que les nouveaux jetons `X`, écrit en place `k, v` en `pos = t + arange(T)` et calcule l'attention sur le tampon :

<!--en:5c86a123-->
Marquer les tenseurs du cache avec `torch._dynamo.mark_static_address(u)` permet à `torch.compile` avec `triton.cudagraphs=True` de rejouer tout le pas de décodage avec un surcoût d'appel Python quasi nul.

<!--en:cfef7cd4-->
::: {.slide title="Le pas avec cache : écrire une case, lire le préfixe" only="jax"}

<!--en:ce0f4436-2-->
[Implémentation]{.kicker}

<!--en:7b6f6602-->
Dans `forward_cached`, chaque bloc pré-normalisé ne projette que les nouveaux jetons `X`, met à jour la tranche `(0, t, 0, 0)` de `ks[i], vs[i]` et calcule l'attention sur le tampon :

<!--en:311d0222-->
Passer `donate_argnames=('ks', 'vs')` à `@jax.jit` autour de `jax.lax.fori_loop` autorise XLA à modifier en place les tampons de cache KV cédés sans allouer de copies.

<!--en:05debd3e-->
::: {.slide title="Vérifier l'équivalence exacte des logits"}

<!--en:8cd49386-->
[Vérification d'exactitude]{.kicker}

<!--en:f630b905-->
La mise en cache KV **n'est pas une approximation** : préremplir $16$ jetons puis avancer de $32$ jetons un par un donne **les mêmes logits** qu'une unique passe sans cache sur les $48$ jetons (à l'arrondi près, $\sim 10^{-6}$), pour les positions rotatives comme apprises :

<!--en:bd7b7215-->
::: {.slide title="Accélération empirique : plus de 20× plus rapide à 4000 jetons"}

<!--en:974e8e9e-->
[Banc d'essai en temps réel]{.kicker}

<!--en:e58adc22-->
- **Le temps par pas naïf croît linéairement avec le contexte $n$ :** recalculer tout le préfixe sur un modèle à 124M de paramètres atteint $33\text{--}53\text{ ms/token}$ en $n = 4{,}032$, portant une suite de 256 jetons à plus de $8\text{ seconds}$.

<!--en:1fa95fb7-->
- **Le temps par pas avec cache reste plat ($\sim 1\text{ ms/token}$) :** projeter un seul jeton prend $0.8\text{--}1.3\text{ ms}$ sur toute la plage de $4{,}096$ jetons.

<!--en:ae501d39-->
::: {.slide title="Formule de l'empreinte mémoire du cache KV"}

<!--en:55c7ed9c-->
[Comptabilité mémoire]{.kicker}

<!--en:10482bf3-->
- Stocker à la fois $\mathbf{K}$ et $\mathbf{V}$ sur $L$ blocs, une taille du lot $B$, une longueur $n$ et $H_{\text{kv}}$ têtes de largeur $d_h$ à $b$ octets/élément exige :
  $$M_{\mathrm{KV}}(n, B) = 2 \, b \, B \, L \, n \, H_{\mathrm{kv}} \, d_h \;\;\text{bytes}$$

<!--en:c93815c9-->
- Dans GPT-2 Small (FP32, $72\text{ KiB/token}$), $n = 4{,}096$ occupe $288\text{ MiB}$ pour $B = 1$ et **$4.5\text{ GiB}$ pour $B = 16$** ($10\times$ les poids).

<!--en:2c081b7b-->
::: {.slide title="Pourquoi le décodage d'un jeton est limité par la bande passante mémoire"}

<!--en:463ae47f-->
[Le plancher de bande passante]{.kicker}

<!--en:e7761e84-->
- **Calcul face aux transferts mémoire :** sur GPT-2 Small ($B = 1$), $2N \approx 2.5 \times 10^8\text{ FLOPs}$ ne prennent que $0.003\text{ ms}$ à $83\text{ TFLOP/s}$, mais lire $498\text{ MB}$ de poids FP32 via une HBM à $1\text{ TB/s}$ impose un plancher incompressible de transfert de **$0.50\text{ ms/token}$**.

<!--en:6de07444-->
- **Latence mesurée ($0.8\text{--}1.3\text{ ms/token}$) :** se situe à environ $1.6\text{--}2.6\times$ du plancher de lecture des poids (et plus près encore dès que l'on compte les octets du cache à long contexte).

<!--en:efcc2cae-->
::: {.slide title="Préremplissage face au décodage sur le modèle roofline matériel"}

<!--en:eacee862-->
[Le modèle roofline]{.kicker}

<!--en:ef22d533-->
- **Intensité arithmétique ($I = \text{FLOPs} / \text{Bytes}$) :** le rapport entre puissance de calcul crête ($83\text{ TFLOP/s}$) et bande passante HBM ($1\text{ TB/s}$) définit le **point de crête** matériel en $I^* \approx 82\text{ FLOPs/byte}$.

<!--en:09c131c4-->
- **Décodage ($n = 1, B = 1$) :** effectue $2N$ FLOP tout en lisant $4N + M_{\text{KV}}$ octets ($I \approx 0.38\text{ FLOPs/byte}$ au contexte $2{,}048$), soit $200\times$ sous le point de crête (**limité par la bande passante**).

<!--en:e0900634-->
- **Préremplissage ($n = 2{,}048$ en parallèle) :** réutilise chaque lecture de poids sur $2{,}048$ jetons ($I \approx 780\text{ FLOPs/byte}$), bien au-dessus du point de crête (**limité par le calcul**).

<!--en:e0184ea1-->
::: {.slide title="Mesurer le débit de préremplissage face au débit de décodage"}

<!--en:d66f3092-->
[Vérification roofline]{.kicker}

<!--en:a1ad9234-->
- Mesurer un préremplissage de 2048 jetons face à un pas de décodage d'un jeton au contexte $2{,}048$ confirme l'écart d'un facteur $100\times$ entre les deux régimes de service :

<!--en:0939a94e-->
- Le **TTFT** est gouverné par le préremplissage limité par le calcul, tandis que l'**ITL** est gouverné par le décodage limité par la bande passante mémoire.

<!--en:674445eb-->
::: {.slide title="Décodage par lots et plafond de bande passante KV"}

<!--en:e5656e41-->
[Amortir la lecture des poids]{.kicker}

<!--en:d490a647-->
Décoder simultanément $B$ séquences ne lit les poids du modèle $M_{\text{weights}}$ **qu'une seule fois** par pas pour l'ensemble des $B$ jetons, mais doit toujours lire $B$ caches KV distincts ($B \cdot M_{\text{KV}}(n, 1)$ octets) :

<!--en:c8d0e459-->
- **Régime des petits lots ($B \, M_{\text{KV}} \ll M_{\text{weights}}$) :** la lecture des poids domine le trafic HBM, de sorte que le débit total croît presque linéairement avec $B$ (« mise en lots gratuite »).

<!--en:868a4297-->
- **Taille du lot de demi-saturation ($B_{1/2} = M_{\text{weights}} / M_{\text{KV}}(n, 1)$) :** taille du lot où le volume total des caches KV égale celui des poids du modèle ($B_{1/2} \approx 53$ en $n = 128$, mais $B_{1/2} \approx 6.6$ en $n = 1{,}024$).

<!--en:e12c7117-->
::: {.slide title="Débit de décodage mesuré en fonction de la taille du lot"}

<!--en:e5656e41-2-->
[Amortir la lecture des poids]{.kicker}

<!--en:aa7aa3d9-->
::: {.slide title="Trois axes orthogonaux pour réduire le cache KV"}

<!--en:4a87d871-->
[Vue d'ensemble de la compression du cache]{.kicker}

<!--en:cba7b250-->
- Comme la capacité VRAM et le plafond de débit à grands lots $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n, 1)$ varient tous deux en raison inverse de $M_{\text{KV}}(n, 1) = 2 b L n H_{\text{kv}} d_h$, les LLM modernes compriment ces trois facteurs :
  1. **Nombre de têtes ($H_{\text{kv}}$) :** GQA et MQA ($4\text{--}8\times$).
  2. **Largeur de caractéristiques ($2 H_{\text{kv}} d_h$) :** SVD de faible rang / MLA ($6\text{--}16\times$).
  3. **Longueur de séquence ($n$) :** fenêtre glissante $w$ + $s$ puits.

<!--en:e87cb65e-->
::: {.slide title="Axe 1 : attention à requêtes groupées (GQA) et multi-requêtes"}

<!--en:7f410f60-->
[Partage des têtes clés-valeurs]{.kicker}

<!--en:7c95c119-->
- **Attention multi-têtes (MHA, $H_{\text{kv}} = H$) :** chaque tête de requête dispose de sa propre tête de clés et de valeurs.

<!--en:c768d884-->
- **Attention multi-requêtes (MQA, $H_{\text{kv}} = 1$, Shazeer 2019) :** les $H$ têtes de requêtes partagent une unique tête de clés et de valeurs, divisant le cache par $H\times$.

<!--en:0cfd992d-->
- **Attention à requêtes groupées (GQA, $1 < H_{\text{kv}} < H$, Ainslie et al. 2023) :** partitionne les $H$ têtes de requêtes en $H_{\text{kv}}$ groupes de taille $G = H / H_{\text{kv}}$, divisant le cache par $G\times$ tout en égalant la qualité de MHA (utilisé dans Llama 3 et Qwen3).

<!--en:e1735094-->
::: {.slide title="Convertir des points de contrôle MHA par adaptation vers GQA"}

<!--en:933f125e-->
[Adaptation de point de contrôle]{.kicker}

<!--en:dc081b09-->
Peut-on convertir un point de contrôle multi-têtes déjà entraîné ($H_{\text{kv}} = H$) en un modèle GQA ($H_{\text{kv}} = H/G$) sans tout réentraîner de zéro ?

<!--en:cffe9aaf-->
- **Entraîné de zéro :** GQA ($H_{\text{kv}} = 2$, cache $4\times$ plus petit) égale MHA ($H_{\text{kv}} = 8$) à **$1.34\text{ nats/byte}$**.

<!--en:9c3e11f6-->
- **Pooling par moyenne + adaptation sur $5\text{--}10\%$ :** la conversion directe démarre vers $2.8\text{ nats}$, mais $100$ pas seulement ($10\%$) de poursuite d'entraînement ramènent la perte à **$1.47\text{--}1.48\text{ nats}$**, loin devant la conservation de la seule première tête (`first`) ou un entraînement de zéro sur 50 pas ($2.7\text{ nats}$).

<!--en:a28cf49e-->
::: {.slide title="Axe 2 : sous-espaces KV de faible rang et attention latente (MLA)"}

<!--en:24d8b5d1-->
[Compression KV de faible rang]{.kicker}

<!--en:daa261e7-->
- **Projection SVD post-hoc ($6\times$) :** projeter le vecteur $[\mathbf{k}_t; \mathbf{v}_t]$ de dimension $1{,}536$ de GPT-2 sur ses $r = 256$ premiers vecteurs singuliers préserve la perplexité ($37$ contre $36$).

<!--en:5f36d824-->
- **Attention latente multi-têtes (MLA, DeepSeek-V2/V3) :** met en cache un vecteur latent partagé $\mathbf{c}_t \in \mathbb{R}^{r}$ ($r = 512$) et absorbe les sur-projections dans $\mathbf{W}_q$ et $\mathbf{W}_o$ lors du décodage.

<!--en:d090ebf8-->
::: {.slide title="Axe 3 : les fenêtres glissantes échouent sans puits d'attention"}

<!--en:b249eb03-->
[Le phénomène de puits d'attention]{.kicker}

<!--en:6a3f98f2-->
- Sur GPT-2 préentraîné, une pure fenêtre glissante ($w = 256, s = 0$) fait bondir la perplexité finale de **$36$ à $\approx 3{,}840$**.

<!--en:7f9ea3c9-->
- **Pourquoi ?** Comme la somme des poids du softmax vaut $1$, les têtes inactives placent $30\%\text{--}57\%$ de leur poids sur le **jeton 0**. Évincer le jeton 0 dès que $t \ge w$ brouille le flux résiduel.

<!--en:f8b4fed1-->
::: {.slide title="Rétablir la perplexité en fenêtre glissante grâce aux jetons puits"}

<!--en:c1175535-->
[StreamingLLM et puits]{.kicker}

<!--en:835ccf30-->
Conserver en permanence seulement $s \in \{1, 4\}$ jetons initiaux de **puits d'attention** dans les emplacements $0 \dots s-1$ du cache aux côtés des $w = 256$ emplacements de la fenêtre glissante ($w + s$ jetons en cache au total, Xiao et al. 2024) corrige l'effondrement sans réentraînement :

<!--en:722b1ecc-->
Garder un seul jeton puits ($s = 1$) ramène la perplexité de $\approx 3{,}840$ à $47$ ($s = 4$ atteint $43$, contre $36$ pour l'attention complète sur $1{,}024$ jetons). Les architectures récentes (comme `gpt-oss`) vont plus loin en dotant chaque tête d'attention d'un biais de puits virtuel apprenable au dénominateur du softmax.

<!--en:89811416-->
::: {.slide title="Vérification des acquis : roofline et dimensionnement du cache KV"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:c216c9f9-->
Traiter ces trois calculs de service en inférence :

<!--en:34afe91d-->
1. **Empreinte du cache GQA d'un modèle 70B :** Llama 3.1 70B comporte $L = 80$ couches, $H = 64$ têtes de requêtes, $H_{\text{kv}} = 8$ têtes KV de largeur $d_h = 128$, ainsi que des poids ($140\text{ GB}$) et un cache en BF16 ($b = 2\text{ B}$). Combien de kilooctets par jeton son cache KV consomme-t-il, et à quelle longueur de contexte $n$ le cache d'une seule séquence atteint-il les $140\text{ GB}$ des poids (avec GQA face à MHA) ?

<!--en:5b77ce44-->
2. **Taille du lot de demi-saturation :** pour GPT-2 Small en FP32 ($M_{\text{weights}} \approx 498\text{ MB}$, $72\text{ KiB/token}$), à quelle taille du lot $B_{1/2}$ le trafic du cache KV égale-t-il le trafic des poids au contexte $n = 4{,}096$, et quel est le plafond asymptotique de débit de décodage à $1\text{ TB/s}$ ?

<!--en:579607ca-->
3. **Mémoire fenêtre + puits :** quelle quantité de mémoire un cache de flux continu avec une fenêtre $w = 256$ et $s = 4$ puits utilise-t-il sur GPT-2 Small (FP32) lors de la génération de $100{,}000$ jetons ?

<!--en:46176696-->
::: {.slide title="Vérification des acquis : roofline et dimensionnement du cache KV (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:e81fb346-->
1. **$2 \times 2 \times 80 \times 8 \times 128 = 327{,}680\text{ B} = 320\text{ KiB/token}$** sous GQA ($8\times$ plus petit que les $2.5\text{ MiB/token}$ de MHA). Une séquence égale les $140\text{ GB}$ de poids à **$n \approx 427\text{K}$ jetons** avec GQA, contre seulement **$53\text{K}$ jetons** avec MHA.

<!--en:841e163f-->
2. En $n = 4{,}096$, un cache occupe $302\text{ MB}$, donc **$B_{1/2} = 498 / 302 \approx 1.6$ séquence**, et le débit ne peut jamais dépasser $10^{12} / (3.02 \times 10^8) \approx \mathbf{3{,}310\text{ tokens/s}}$ quelle que soit la taille du lot.

<!--en:86430f96-->
3. **Constante égale à $(256 + 4) \times 72\text{ KiB} = 18.3\text{ MiB}$** quelle que soit la longueur de séquence (contre $6.9\text{ GiB}$ pour un cache non fenêtré de $100\text{K}$).

<!--en:8ae0b12a-->
::: {.slide title="Résumé : régimes de service et compression du cache KV"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:043ae25d-->
| Concept / méthode | Relation mathématique / règle | Enseignement système et architectural |

<!--en:c5e28c2c-->
| **Décodage avec cache** | Mettre en cache $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ post-RoPE, avancer avec $n = 1$ | Réduit les FLOP de poids d'une génération de $T$ jetons de $O(T^2)$ à $O(T)$ avec des logits identiques |

<!--en:e033a9e7-->
| **Empreinte du cache KV** | $M_{\text{KV}}(n, B) = 2 b B L n H_{\text{kv}} d_h$ | Croît linéairement avec le lot $B$ et le contexte $n$ ($288\text{ MiB}$ en $n = 4096$ sur GPT-2) |

<!--en:87d891f9-->
| **Préremplissage face au décodage** | $I_{\text{prefill}} \approx \frac{2Bn}{b_w} \gg I^*$ ; $I_{\text{decode}} \le \frac{2}{b_w} \ll I^*$ | Préremplissage **limité par le calcul** ($>10^5\text{ tok/s}$) ; décodage **limité par la bande passante** ($\sim 10^3\text{ tok/s}$) |

<!--en:8574c720-->
| **Décodage par lots** | $\text{Throughput}(B,n) \le \frac{B \mathcal{B}_{\text{HBM}}}{M_{\text{weights}} + B M_{\text{KV}}(n,1)}$ | Accélération linéaire pour $B \ll B_{1/2}$ ; sature à $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n,1)$ |

<!--en:755966f5-->
| **GQA / MQA** | Partager 1 tête KV entre $G = H / H_{\text{kv}}$ têtes de requêtes | Divise le cache par $G\times$ ; conversion depuis MHA par pooling par moyenne + $5\text{--}10\%$ d'adaptation |

<!--en:f4776996-->
| **Faible rang / MLA et puits** | Vecteur latent de rang $r$ $\mathbf{c}_t \in \mathbb{R}^r$ ; fenêtre $w + s$ puits | Comprime la largeur de $6\text{--}16\times$ ; $s \ge 1$ jetons puits évitent l'effondrement du softmax en fenêtre glissante |
