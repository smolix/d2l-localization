<!--en:74dd50bf-->
# Modèles à espace d'états sélectifs

<!--en:71a1a449-->
La couche S4D de la :numref:`sec_ssm` traite chaque jeton situé à un décalage $k$ de manière identique : une entrée remontant à $k$ pas de temps contribue à la sortie courante avec le poids de convolution fixe $K_k$, qu'il s'agisse du nom clé d'un paragraphe ou d'une simple virgule. Le langage naturel exige une *sélection fondée sur le contenu* : la plupart des jetons peuvent être écartés rapidement, tandis que quelques jetons décisifs doivent être inscrits fortement en mémoire et conservés pendant des centaines de pas, à des positions qui varient d'une phrase à l'autre. Un modèle à espace d'états peut-il décider, jeton par jeton, quoi retenir et pendant combien de temps ?

<!--en:3df61953-->
Deux modèles vus dans les sections précédentes détiennent chacun la moitié de la réponse :

<!--en:d6694381-->
- `MinGRU` (:numref:`sec_linear-recurrence`) calcule sa porte de décroissance à partir du jeton d'entrée courant, ce qui lui permet de conserver un jeton et d'écraser le suivant, mais ses portes débutent avec une demi-vie d'un seul pas et chaque canal ne contient qu'un unique état scalaire.

<!--en:f8e4f3e1-->
- `S4D` (:numref:`sec_ssm`) débute avec des demi-vies s'étendant de $1$ à $\sim 700$ pas sur $N$ états par canal, mais sa dynamique est invariante dans le temps.

<!--en:c765368b-->
Les modèles à espace d'états *sélectifs*, introduits avec l'architecture Mamba par :citet:`Gu.Dao.2023`, unifient ces deux approches : la taille du pas $\Delta_t$ du SSM discrétisé, ainsi que le vecteur d'écriture $\mathbf{B}_t$ et le vecteur de lecture $\mathbf{C}_t$, deviennent des fonctions de l'entrée courante $\mathbf{x}_t$. Faire tendre $\Delta_t \to 0$ fige l'état et ignore un jeton de bourrage (filler token) non informatif ; donner une grande valeur à $\Delta_t$ inscrit un jeton saillant et atténue ce que l'état contenait auparavant. Comme la dynamique varie désormais à chaque pas, la convolution par FFT ne s'applique plus, mais le balayage parallèle associatif de la :numref:`sec_linear-recurrence` entraîne toujours la couche en $O(\log_2 T)$ étapes. Dans ce qui suit, nous évaluons `S4D` et `MinGRU` sur une tâche de copie sélective, montrons qu'un SSM sélectif à 1 état est mathématiquement équivalent à une porte de `MinGRU`, construisons `SelectiveSSM` et `Mamba` avec un balayage arrière personnalisé économe en mémoire (`adjoint_scan`), inspectons la façon dont une couche Mamba entraînée peuple son état et l'évaluons sur WikiText-103 au niveau de l'octet.

<!--en:f8143667-->
## Copie sélective

<!--en:7291086b-->
Le banc d'essai synthétique de *copie sélective* (selective copying) proposé par :citet:`Gu.Dao.2023` isole la rétention dépendante du contenu (:numref:`fig_selective_copy`). Dans notre dispositif, une séquence se compose de $1{,}024$ jetons de bourrage (`0`), parmi lesquels $4$ symboles marqués (tirés uniformément parmi les jetons `2..9`) sont insérés à des positions *aléatoires*, suivis de $4$ jetons de requête (`1`) à la fin. Au $j$-ième jeton de requête, le modèle doit produire en sortie le $j$-ième symbole marqué dans l'ordre (exactitude au hasard de $1/8 = 0.125$). Comme les positions des symboles varient aléatoirement d'une séquence à l'autre, tout filtre invariant dans le temps qui pondère les entrées uniquement selon le décalage $T - s$ est voué à l'échec.

<!--en:07424092-->
![La tâche de copie sélective. Quelques symboles marqués (en couleur) sont dispersés parmi des jetons de bourrage (en gris) à des positions qui changent d'une séquence à l'autre ; aux jetons de requête, le modèle doit restituer les symboles dans l'ordre.](../img/mdl-modernrnn-selective-copy.svg)

<!--en:6f064d9f-->
Pour évaluer les modèles sur la copie sélective, `train_copy` entraîne un réseau pendant 1500 pas d'Adam (`lr=3e-3`, taille du lot de 64) à l'aide de `d2l.train_queries` et mesure l'exactitude sur les requêtes à travers 1024 nouvelles séquences de test :

<!--en:dd4944da-->
La fonction englobante `copy_runs` entraîne `num_runs=2` graines aléatoires indépendantes d'une architecture, affiche son nombre de paramètres ainsi que ses exactitudes de test, puis renvoie les modèles entraînés :

<!--en:24462ae2-->
Nous comparons tout d'abord des modèles `d2l.SeqLM` à deux blocs de largeur $d = 48$ utilisant comme mélangeur de séquence (sequence mixer) `d2l.S4D`, invariant dans le temps, face à `d2l.MinGRU`, sélectif selon l'entrée :

<!--en:ecb89d7b-->
Comme prévu, le modèle invariant dans le temps `S4D` reste proche du hasard ($\le 0.20$), tandis que le modèle sélectif `minGRU` atteint entre environ $0.75$ et $0.95$ selon l'exécution. Remarquez pourquoi `minGRU` réussit ici bien que ses portes débutent avec des demi-vies d'un seul pas (ce qui avait échoué sur le rappel à délai fixe de 1000 pas dans la :numref:`sec_ssm`) : en copie sélective, certains symboles marqués tombent occasionnellement près des requêtes, fournissant des gradients à court horizon qui apprennent progressivement aux portes à retenir les symboles sur de plus longues plages de bourrage (exercice :exref:`ex_mamba-short-memories`).

<!--en:c7b30ca8-->
## Dynamique sélective

<!--en:13ac8514-->
### Tailles de pas dépendant de l'entrée

<!--en:d15b8501-->
Nous construisons le SSM sélectif en deux étapes. Considérons d'abord un unique canal doté d'un seul état ($N = 1$) au taux $\lambda = -1$ sous bloqueur d'ordre zéro (:numref:`subsec_zoh`) : $h_t = e^{-\Delta} h_{t-1} + (1 - e^{-\Delta}) x_t$. Au lieu de traiter $\Delta$ comme un paramètre fixe, calculons $\Delta_t = \textrm{softplus}(s_t) = \log(1 + e^{s_t}) > 0$ à partir d'une projection linéaire $s_t = \mathbf{w}^\top \mathbf{x}_t + b$ du jeton courant. Prendre l'exponentielle de $-\Delta_t$ fournit une identité algébrique exacte :

<!--en:1e1018f9-->
Poser $z_t = \sigma(-s_t)$ transforme la mise à jour ZOH en $h_t = z_t h_{t-1} + (1 - z_t) x_t$, soit la combinaison convexe exacte de `MinGRU` (:numref:`subsec_mingru`, théorème 1 proposé par :citet:`Gu.Dao.2023`). Lorsqu'un jeton de bourrage produit $s_t = -4.6$, on a $\Delta_t \approx 0.01$ et $z_t = 0.99$ (conservant $99\%$ de l'état, soit une demi-vie de 69 pas) ; lorsqu'un symbole marqué produit $s_t = 2$, on a $\Delta_t \approx 2.1$ et $z_t \approx 0.12$ (écrasant l'état avec le nouveau symbole). Paramétrer la porte via $\Delta_t = \textrm{softplus}(s_t)$ rend également immédiate l'initialisation à échelles de temps multiples de S4D : choisir le biais $b$ de sorte que $\textrm{softplus}(b) \in [0.001, 0.1]$ fait démarrer la porte avec des demi-vies allant de $7$ à $693$ pas et, point crucial, une seule taille de pas par canal $\Delta_{t,c}$ peut piloter simultanément $N$ états aux taux distincts $\lambda_1, \ldots, \lambda_N$.

<!--en:b5f04c69-->
### Vecteurs d'écriture et de lecture

<!--en:3bac1b6d-->
Dotons maintenant chacun des $H$ canaux de la couche ($H = 2d$ dans Mamba) d'un vecteur d'état de dimension $N$, $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$, avec des taux $\boldsymbol{\lambda} = (\lambda_1, \ldots, \lambda_N)^\top$ initialisés à $(-1, \ldots, -N)^\top$. À partir de l'entrée courante $\mathbf{x}_t$ de dimension $H$, la couche calcule des tailles de pas par canal $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$ ainsi qu'une direction d'écriture partagée $\mathbf{B}_t \in \mathbb{R}^N$ et une direction de lecture partagée $\mathbf{C}_t \in \mathbb{R}^N$ :

<!--en:6dcae741-->
Chaque canal $c \in \{1, \ldots, H\}$ met ensuite à jour ses $N$ états et calcule sa sortie selon :

<!--en:e9179c3d-->
![Un pas du SSM sélectif. À partir de l'entrée $\mathbf{x}_t$ à $H$ canaux, trois projections calculent les tailles de pas $\boldsymbol{\Delta}_t$ (une par canal), le vecteur d'écriture $\mathbf{B}_t$ et le vecteur de lecture $\mathbf{C}_t$ (chacun de longueur $N$). La ligne $c$ de l'état $H \times N$ décroît d'un facteur $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ et reçoit $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$ ; la sortie $y_{t,c}$ lit cette ligne avec $\mathbf{C}_t$ et ajoute le terme de saut $D_c\, x_{t,c}$.](../img/mdl-modernrnn-selective-ssm.svg)

<!--en:5947f02d-->
La :numref:`fig_selective_ssm` montre où agissent les trois projections : $\boldsymbol{\Delta}_t$ met à l'échelle les lignes de l'état, à raison d'une par canal, tandis que $\mathbf{B}_t$ et $\mathbf{C}_t$ agissent le long de ses colonnes et sont partagés entre tous les canaux. À la suite des travaux menés par :citet:`Gu.Dao.2023`, l':eqref:`eq_selective_ssm` conserve la décroissance ZOH exacte $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ tout en approchant le poids d'entrée ZOH $(e^{\Delta\lambda} - 1)/\lambda$ par le poids d'Euler du premier ordre $\Delta_{t,c}$ (qui coïncide lorsque $\Delta|\lambda| \ll 1$ et permet aux grands pas $\Delta_{t,c}$ d'écrire avec un poids supérieur à $1/|\lambda|$ ; voir l'exercice :exref:`ex_mamba-approximate-write`). Les formes de toutes les grandeurs intervenant dans l':eqref:`eq_selective_ssm` sont résumées ci-dessous :

<!--en:46679d73-->
| Grandeur | Forme | Calculée à partir de |

<!--en:2e3f1cfe-->
| entrée $\mathbf{x}_t$ | $H$ | l'entrée de la couche au pas $t$ |

<!--en:835819c6-->
| tailles de pas $\boldsymbol{\Delta}_t$ | $H$, une par canal | $\mathbf{x}_t$, via $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ factorisée au rang $R$ |

<!--en:5eddf2e4-->
| vecteurs d'écriture et de lecture $\mathbf{B}_t$, $\mathbf{C}_t$ | $N$ chacun, partagés par tous les canaux | $\mathbf{x}_t$, via $\mathbf{W}_B, \mathbf{W}_C \in \mathbb{R}^{N \times H}$ |

<!--en:10a71d35-->
| taux $\boldsymbol{\lambda}$ | $N$ par canal | paramètres appris initialisés à $-1, \ldots, -N$ |

<!--en:f54727a9-->
| état $\mathbf{h}_t^{(1)}, \ldots, \mathbf{h}_t^{(H)}$ | $H \times N$ | la récurrence de l':eqref:`eq_selective_ssm` |

<!--en:0a63a890-->
| sortie $\mathbf{y}_t$ | $H$ | lecture par $\mathbf{C}_t$ plus saut $D_c x_{t,c}$ |

<!--en:11df5dd5-->
## La couche Mamba

<!--en:7838f754-->
### Projections, convolution et porte

<!--en:dd8885ff-->
Le bloc `Mamba` :cite:`Gu.Dao.2023` encapsule le SSM sélectif entre des projections mélangeant les canaux, une convolution causale par canal (depthwise) de largeur 4 et une porte de sortie multiplicative de type SwiGLU (:numref:`fig_mamba_block`) :

<!--en:11710b31-->
1. Une projection d'entrée $\mathbf{W}_\textrm{in}$ étend l'entrée de dimension $d$ en deux branches de largeur $H = 2d$.

<!--en:68104803-->
2. La première branche traverse une convolution causale par canal de largeur 4 et une activation SiLU avant d'entrer dans le SSM sélectif, ce qui permet à $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ de dépendre d'une fenêtre locale de 4 jetons plutôt que d'un unique jeton isolé.

<!--en:9b3c8a18-->
3. La sortie du SSM est multipliée élément par élément par l'activation SiLU de la seconde branche, puis reprojetée vers la largeur $d$ via $\mathbf{W}_\textrm{out}$.

<!--en:fde4c352-->
4. Pour économiser des paramètres, $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ est factorisée à travers un goulot d'étranglement de rang $R = \lceil d / 16 \rceil$.

<!--en:ce92a697-->
![La couche Mamba. L'entrée est projetée vers deux branches de largeur $H = 2d$ ; l'une traverse une convolution causale courte, une SiLU et le SSM sélectif, dont les tailles de pas et les vecteurs d'écriture et de lecture sont calculés à partir de son entrée ; l'autre, à travers une SiLU, filtre le résultat par une porte. Une projection finale ramène à la largeur $d$.](../img/mdl-modernrnn-mamba-block.svg)

<!--en:7f9cb1aa-->
### Entraînement par balayage

<!--en:b56096ab-->
Comme l':eqref:`eq_selective_ssm` demeure une récurrence affine $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ sur l'état de taille $H \times N$ à chaque pas, `d2l.linear_scan` évalue les $T$ états en parallèle. Toutefois, étendre l'état à $H \times N$ nombres par jeton multiplie la mémoire des activations par $2N$ : différentier naïvement à travers les $\lceil \log_2 T \rceil$ étapes d'un balayage par doublement conserve $\sim 2\lceil \log_2 T \rceil$ tenseurs de forme $(B, T, H, N)$ (soit déjà $\sim 2\textrm{ GB}$ par couche dans notre petit modèle de copie, et plusieurs centaines de gigaoctets à l'échelle d'un LLM).

<!--en:75fe9810-->
Nous pouvons éviter de stocker les étapes intermédiaires du balayage en remarquant que le gradient d'état rétropropagé $\mathbf{g}_t = \partial \ell / \partial \mathbf{h}_t$ vérifie la récurrence affine en temps inverse :

<!--en:ba632191-->
avec les gradients par rapport aux paramètres $\partial \ell / \partial \mathbf{b}_t = \mathbf{g}_t$ et $\partial \ell / \partial \mathbf{a}_t = \mathbf{g}_t \odot \mathbf{h}_{t-1}$. Ainsi, la passe arrière se réduit à un second appel à `linear_scan` exécuté en temps inverse, qui ne requiert que les décroissances $\mathbf{a}$ et les états $\mathbf{h}$ de la passe avant (deux tenseurs au lieu de $\sim 20$ ; le noyau CUDA fusionné de Mamba va encore plus loin en conservant $\mathbf{h}$ dans la mémoire SRAM sur puce et en le recalculant lors de la passe arrière, comme examiné dans la :numref:`sec_memory_precision`). Implémentons `adjoint_scan` avec une passe arrière personnalisée et vérifions-le par rapport à la différentiation automatique standard.

<!--en:887f27cc-->
Nous vérifions sur des séquences aléatoires de longueur $T = 100$ que la différentiation de `adjoint_scan` coïncide en simple précision float32 avec la différentiation automatique standard à travers `d2l.linear_scan` :

<!--en:d4f06fae-->
Le gradient personnalisé par balayage en temps inverse coïncide avec la différentiation automatique à $\sim 10^{-6}$ près.

<!--en:869d223f-->
### Implémentation

<!--en:70333e7b-->
`SelectiveSSM` implémente l':eqref:`eq_selective_ssm`, en initialisant `dt_bias` de sorte que $\textrm{softplus}(\textrm{dt\_bias})$ suive une loi log-uniforme sur $[\textrm{dt\_min}, \textrm{dt\_max}] = [0.001, 0.1]$. Passer `selective=False` remplace $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ par des constantes apprises par canal (un témoin LTI logé exactement dans le même bloc Mamba).

<!--en:4ffe2f84-->
Nous ajoutons ensuite `log_coefficients` pour calculer à chaque pas les log-décroissances $\Delta_{t,c}\boldsymbol{\lambda}$ et les écritures $\Delta_{t,c} u_{t,c}\mathbf{B}_t$ de forme `(batch_size, T, H, N)`, ainsi que la passe avant de la couche qui exécute `adjoint_scan` et contracte les états avec $\mathbf{C}_t$ :

<!--en:0ec0e493-->
Le module `Mamba` intègre `SelectiveSSM` dans l'architecture à deux branches de la :numref:`fig_mamba_block`, en étendant la largeur $d$ à $2H = 4d$ via `W_in`, en appliquant la convolution causale par canal `conv` et SiLU sur la branche SSM, en filtrant par la porte `silu(Z)`, puis en reprojetant via `W_out` :

<!--en:4134d059-->
## Modèles Mamba entraînés

<!--en:6b8f7e8a-->
### Copie sélective avec Mamba

<!--en:9d5b5988-->
Entraînons maintenant `Mamba` ($N = 4$ états par canal) aux côtés de son ablation non sélective `Mamba, not selective` (`selective=False`, qui conserve exactement les mêmes projections, la même convolution de largeur 4 et la même porte SiLU) sur la tâche de copie sélective :

<!--en:2a4d0b44-->
`Mamba` copie presque tous les symboles : son exactitude atteint $95\%$ ou davantage et approche le plus souvent $100\%$, devançant `minGRU`. Le témoin non sélectif perd plus de $30$ points de pourcentage et fluctue fortement d'une exécution à l'autre, ce qui correspond à l'ablation rapportée par :citet:`Gu.Dao.2023`. Les projections, la convolution et la porte étant identiques dans les deux modèles, l'écart provient uniquement de la sélection. L'exercice :exref:`ex_mamba-longer-sequences` teste l'extrapolation sans réentraînement à une longueur de $4{,}096$ jetons de bourrage.

<!--en:d256100e-->
### Contributions à l'état

<!--en:26e52489-->
Pour observer *comment* `Mamba` conserve les quatre symboles marqués tout en ignorant le bourrage, nous décomposons l'état final au premier jeton de requête selon la contribution de chaque position antérieure $s \le T$. Dans la récurrence déroulée $\mathbf{h}_T = \sum_{s=1}^T (\prod_{r=s+1}^T \mathbf{a}_r) \odot \mathbf{b}_s$, la norme euclidienne du terme atténué issu de la position $s$, $\|\exp(\sum_{r=s+1}^T \log \mathbf{a}_r) \odot \mathbf{b}_s\|_2$, mesure la part de l'écriture effectuée à la position $s$ qui subsiste dans l'état au pas $T$.

<!--en:6d8bc512-->
L'ajout de `log_coefficients` à `d2l.S4D` expose ses log-décroissances et ses écritures par pas dans le même format `(batch_size, T, d, N)` que `SelectiveSSM` :

<!--en:ca84bbf6-->
Laquelle des deux couches devons-nous examiner ? Rien dans l'entraînement n'impose au modèle l'endroit où opérer sa sélection ; nous sondons donc les deux couches. `layer_contributions` exécute les blocs situés sous une couche donnée, extrait les log-décroissances et les écritures de cette couche sur une séquence de test `X` tronquée au premier jeton de requête (`X[:, :-3]`), puis évalue `state_contributions`. Nous l'appliquons aux deux couches de `S4D` ainsi qu'aux deux exécutions entraînées de `Mamba` :

<!--en:6a43e6bd-->
Comme la convolution causale de largeur 4 étale chaque symbole marqué sur jusqu'à 4 positions consécutives, `symbol_windows` regroupe la fenêtre de 4 positions débutant à chaque symbole ($\le 1.6\%$ de la séquence). Pour chaque couche, nous affichons la part de l'état final issue de ces fenêtres. Pour chaque modèle, nous traçons ensuite la contribution des $1{,}025$ positions dans la couche présentant la part la plus élevée :

<!--en:dd011d86-->
Cette part dépend de l'endroit où les symboles tombent dans une séquence donnée. Une mesure locale est le *rapport de pic* (spike ratio) : la contribution maximale à l'intérieur de la fenêtre de 4 pas d'un symbole, divisée par la contribution du jeton de bourrage qui la précède immédiatement. Nous calculons sa médiane sur les symboles de 64 nouvelles séquences de test, là encore dans les deux couches :

<!--en:cb5123e9-->
Le profil de `S4D` suit la récence : il croît régulièrement vers la fin de la séquence, et les fenêtres des symboles ne fournissent que quelques pour cent de l'état, guère plus que leur proportion parmi les positions. Un symbole ressort certes par rapport au bourrage qui le précède, d'un facteur de quelques dizaines tout au plus, car un filtre fixe peut répondre plus fortement à un jeton qu'à un autre. En revanche, il ne peut pas retenir ce jeton plus longtemps. Dans `Mamba`, une couche sélective hisse les symboles au-dessus des jetons de bourrage voisins d'un facteur allant de plusieurs centaines à plusieurs dizaines de milliers, et les quatre fenêtres fournissent une grande partie de son état, souvent la majorité. L'entraînement ne détermine pas à l'avance quelle couche joue ce rôle. Dans certaines exécutions, les deux couches sélectionnent ; dans d'autres, une seule le fait, indifféremment la première ou la seconde, et le rapport de pic de l'autre couche n'excède alors pas celui de `S4D`. C'est pourquoi les tableaux présentent les deux couches et la figure illustre la plus sélective.

<!--en:b5f6e63a-->
Comment une couche produit-elle un tel pic ? L'intuition naturelle voudrait qu'elle effectue un grand pas sur chaque symbole, ce qui écrirait le symbole tout en vidant le bourrage accumulé avant lui. Les tailles de pas des modèles entraînés racontent une tout autre histoire. En moyenne sur les $H = 96$ canaux, le pas sur un symbole n'est généralement pas plus grand que le pas sur un jeton de bourrage. La sélection est l'œuvre d'un tout petit nombre de canaux : chaque symbole est pris en charge par deux ou trois d'entre eux. Sur le bourrage, ces canaux adoptent des pas $\Delta_{t,c}$ d'environ $10^{-5}$, de sorte qu'ils ne décroissent ni n'écrivent, et que leur état reste figé. Sur le symbole, ces mêmes canaux prennent des pas compris entre environ $0.1$ et $1.5$ ; comme l'écriture $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$ est proportionnelle au pas, le symbole entre dans l'état à pleine intensité. Un tel pas atténue aussi ce que le canal contenait auparavant, mais seulement d'un facteur modeste, et l'effacement du bourrage précédent ne contribue presque pas au pic. La sélection consiste ici en une écriture forte dans quelques canaux figés, et non en une purge de l'état.

<!--en:adb5ad39-->
### Modélisation du langage

<!--en:986607fd-->
Enfin, nous comparons `Mamba`, `minGRU` et `attention` sur notre banc d'essai WikiText-103 au niveau de l'octet (`d2l.SeqLM`, 4 blocs de largeur $d = 256$, fenêtres de 128 octets, 1000 pas). Chargeons tout d'abord le flux `WikiText103` par fenêtres de 128 octets :

<!--en:ac9e82df-->
Nous définissons ensuite `text_model(mixer, d)` et configurons les quatre variantes expérimentales `arms`, dont une variante `minGRU, d=309` à budget de paramètres égal ($3.99\textrm{M}$ de paramètres) qui s'aligne sur le nombre de paramètres à canaux étendus de `Mamba` :

<!--en:6d9eadb8-->
L'appel à `d2l.text_table` entraîne deux graines aléatoires de chaque architecture pendant $1{,}000$ pas et présente sous forme de tableau la perte de validation par tranches de positions dans la fenêtre, accompagnée de la latence par pas :

<!--en:72084a19-->
`Mamba` atteint $1.30$ nats/octet, égalant les réseaux `LSTM` et `GRU` complets de la :numref:`subsec_deep-rnn` tout en s'entraînant par balayage parallèle, et surpassant `minGRU` à largeur égale de $0.05$ nat/octet ainsi que `minGRU, d=309` à nombre de paramètres égal de $0.03$ nat/octet. Comme `Mamba` balaie un état de $H \times N = 512 \times 16 = 8{,}192$ nombres par jeton ($32\times$ plus grand que l'état de 256 nombres de `minGRU`), son pas d'entraînement non fusionné prend $2\times$ à $4\times$ plus de temps que celui de `minGRU`, bien qu'à l'inférence cet état de $32d$ nombres (plus $6d$ nombres pour le tampon de convolution de largeur 4) équivaille au cache KV de seulement 19 jetons d'attention multi-têtes. De plus, interpréter l'état $H \times N$ de Mamba comme une mémoire matricielle à produit dyadique $\mathbf{S}_t$ mise à jour par $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ et interrogée par $\mathbf{C}_t$ conduit directement aux récurrences à état matriciel et à l'entraînement par multiplications matricielles par blocs de la :numref:`sec_matrix-state`.

<!--en:30ac03ff-->
## Résumé

<!--en:f723656f-->
Les modèles à espace d'états invariants dans le temps pondèrent les entrées passées uniquement selon leur décalage et échouent sur les tâches exigeant une sélection selon le contenu, telles que la copie sélective. Les modèles à espace d'états sélectifs calculent des tailles de pas par canal $\boldsymbol{\Delta}_t = \textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ ainsi que des vecteurs partagés d'écriture et de lecture $\mathbf{B}_t, \mathbf{C}_t$ à partir de chaque jeton d'entrée. Pour un état unique ($N = 1$), $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ retrouve la porte de mise à jour de `MinGRU` ; avec $N$ états initialisés aux taux $-1, \ldots, -N$ et des biais de $\Delta$ log-uniformes, `Mamba` associe sélection du contenu et mémoire à échelles de temps multiples. Différentier le balayage parallèle au moyen d'un balayage en temps inverse (`adjoint_scan`) évite de stocker les $O(\log_2 T)$ étapes intermédiaires de doublement. Sur la copie sélective, `Mamba` atteint une exactitude de $95\%$ ou davantage (chutant de $>30$ points lorsque la sélectivité est désactivée), performance qu'il doit à quelques canaux qui restent figés sur le bourrage et inscrivent chaque symbole avec un grand pas ; sur WikiText-103 au niveau de l'octet, il égale les réseaux LSTM et GRU complets tout en surpassant de $0.03$ nat/octet un `MinGRU` à nombre de paramètres égal.

<!--en:2294243a-->
## Exercices

<!--en:a04cb1a8-->
1. **L'écriture approchée.** Mamba conserve la décroissance $e^{\Delta\lambda}$ du bloqueur d'ordre zéro, mais écrit avec le poids $\Delta$ au lieu de $(e^{\Delta\lambda} - 1)/\lambda$.
   :exlabel:`ex_mamba-approximate-write`
    1. Pour $\lambda = -1$, déterminez la plus grande valeur de $\Delta$ pour laquelle les deux poids diffèrent de moins de 10 %.
    1. Pour un seul état avec $\lambda = -1$, un vecteur d'écriture égal à 1 et le poids exact, montrez qu'un état partant de zéro demeure dans l'intervalle engendré par zéro et les entrées qu'il a reçues. Trouvez une séquence d'entrées dans $[-1,
       1]$ pour laquelle l'état utilisant le poids $\Delta$ quitte cet intervalle. Qu'est-ce qui maintient les valeurs d'un modèle Mamba entraîné dans une plage bornée ?

<!--en:bc69a30c-->
1. **Mémoire du balayage.** Pour une couche Mamba comportant $H$ canaux et $N$ états, un mini-lot de $B$ séquences de longueur $T$ et des nombres sur 32 bits, comptez les octets que la rétropropagation stocke pour le balayage : (a) à travers les étapes du balayage par doublement, (b) avec le balayage adjoint et (c) avec un noyau qui ne stocke que les entrées de la couche et recalcule les états. Évaluez ces trois quantités pour $H = 4096$, $N = 16$, $B = 8$ et $T =
   8192$, puis comparez-les à la mémoire d'un GPU.

<!--en:690e2632-->
1. [code] **Séquences plus longues.** Évaluez le modèle Mamba entraîné avec 1024 positions avant les requêtes sur des séquences comportant 2048 et 4096 positions de bourrage (`num_fillers`), sans réentraînement.
   :exlabel:`ex_mamba-longer-sequences`
    1. Copie-t-il encore les symboles ? Comparez avec le minGRU.
    1. Pour chaque canal de la couche la plus sélective, calculez la décroissance de son état le plus lent sur 1000 jetons de bourrage. Combien de canaux peuvent transporter un symbole à travers 4096 jetons de bourrage ?

<!--en:1c64297d-->
1. [code] **Quelle partie doit être sélective ?** ●
    1. Entre les deux modèles Mamba de cette section s'en glissent deux autres : des tailles de pas dépendant de l'entrée avec des vecteurs d'écriture et de lecture fixes $\mathbf{B}$ et $\mathbf{C}$, et des tailles de pas fixes avec des vecteurs $\mathbf{B}_t$ et $\mathbf{C}_t$ dépendant de l'entrée. Entraînez les deux variantes, deux fois chacune. Lesquelles résolvent la tâche ? Reliez ce résultat aux rapports de pic mesurés plus haut.
    1. Dans le modèle Mamba entraîné, remplacez les tailles de pas des deux couches aux quatre positions débutant à chaque symbole (les fenêtres mesurées ci-dessus) par leur médiane sur les positions de bourrage, afin qu'aucune couche ne puisse écrire les symboles avec un grand pas. De combien l'exactitude chute-t-elle ? Répétez l'expérience en remplaçant les tailles de pas à toutes les autres positions par leur médiane sur les fenêtres, afin qu'aucune couche ne puisse ignorer le bourrage. Intervenez ensuite sur une seule couche à la fois. Le résultat concorde-t-il avec les parts mesurées ci-dessus ?

<!--en:81b109d3-->
1. [code] **Génération.** Ajoutez une méthode `step` à `SelectiveSSM` et à `Mamba` qui traite un seul jeton à partir de l'état du SSM et des trois dernières entrées de la convolution, puis renvoie la sortie et le nouvel état. Vérifiez que l'avancement pas à pas le long d'une séquence reproduit les sorties de la passe avant. Combien de nombres la couche transporte-t-elle d'un jeton au suivant ?

<!--en:c8772a6f-->
1. [code] **Mémoires initiales courtes.** Le minGRU a appris à copier bien que ses portes débutent avec une mémoire d'environ un pas. Testez l'explication selon laquelle les symboles les plus proches des requêtes éduquent les portes.
   :exlabel:`ex_mamba-short-memories`
    1. Enregistrez les portes du minGRU sur les jetons de bourrage avant et après l'entraînement, ainsi que, pour le modèle entraîné, son exactitude sur chaque requête séparément, triée selon la distance entre le symbole et sa requête. Quels symboles copie-t-il le mieux ?
    1. Entraînez le modèle Mamba avec des tailles de pas initialisées entre 0,5 et 1 (`dt_min=0.5, dt_max=1.0`), de sorte que chaque état débute avec une mémoire d'au plus deux pas. Apprend-il à copier les symboles dans le budget d'entraînement imparti ? Si oui, tracez les tailles de pas de la première couche sur les jetons de bourrage avant et après l'entraînement.
    1. Répétez ces deux expériences avec 4096 positions avant les requêtes, où la présence d'un symbole près d'une requête est plus rare, ainsi qu'avec le minGRU initialisé comme dans l'expérience de rappel à longue portée de la :numref:`sec_ssm`.

<!--en:5b6bf7a0-->
[Discussions](https://d2l.discourse.group/t/36782)

<!--en:c42b91b5-->
Modèles à espace d'états sélectifs (Mamba)<br>**copie sélective · tailles de pas dépendant de l'entrée · dualité softplus–sigmoïde · VJP adjoint par balayage inverse · contributions à l'état**

<!--en:8c4b3d87-->
::: {.slide title="Pourquoi les SSM invariants dans le temps échouent à sélectionner le contenu"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:79883ac6-->
- **Le défaut des noyaux à décalage fixe :** dans §{sec_ssm}, `S4D` pondère tout jeton situé $k$ pas en arrière par le coefficient de convolution fixe $K_k$, que ce jeton soit une entité clé ou un bourrage non informatif.

<!--en:73347de6-->
- **Le langage naturel sélectionne selon le contenu :** un lecteur doit inscrire fortement les noms saillants en mémoire et les maintenir à travers des propositions de longueur variable tout en ignorant les jetons de bourrage intermédiaires.

<!--en:8308fd11-->
- **Pourquoi aucune convolution LTI ne résout la copie sélective :** lorsque les symboles cibles apparaissent à des positions aléatoires qui changent d'une séquence à l'autre, aucun poids de décalage fixe $K_k$ ne peut s'aligner sur les cibles.

<!--en:3197f7d5-->
::: {.slide title="Combiner la sélectivité de minGRU et les échelles de temps multiples de S4D"}

<!--en:ed2509af-->
[Unifier deux paradigmes]{.kicker}

<!--en:3653a55f-->
- **Ce que possède `MinGRU` (§{sec_linear-recurrence}) :** une porte dépendant de l'entrée $\mathbf{z}_t(\mathbf{x}_t)$, mais un seul scalaire $N = 1$ par canal débutant à $\tau_{1/2} = 1$.

<!--en:6dc38fc1-->
- **Ce que possède `S4D` (§{sec_ssm}) :** $N = 16$ taux de décroissance $-1, \ldots, -16$ par canal avec des pas log-uniformes selon les canaux (demi-vies de $0.4$ à $693$ entre canaux), mais une taille de pas LTI fixe $\Delta_c$.

<!--en:3eed9347-->
- **Ce qu'unifie `Mamba` (§{sec_mamba}) :** des projections $(\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t)$ dépendant du jeton sur un état $H \times N$ à échelles de temps multiples, entraîné par balayages parallèle et adjoint.

<!--en:97bc5d37-->
::: {.slide title="Le banc d'essai de copie sélective : décalages aléatoires des symboles"}

<!--en:00ffc4b0-->
[Test synthétique de résistance]{.kicker}

<!--en:0f986767-->
`copy_batch` évalue la sélection fondée sur le contenu sur un horizon de $1{,}028$ jetons :

<!--en:2393cf88-->
- **Structure de la séquence :** $1{,}024$ jetons de bourrage (`0`) parmi lesquels $4$ symboles marqués (tirés uniformément parmi les jetons `2..9`) sont dispersés à des **positions aléatoires**, suivis de $4$ jetons de requête (`1`) aux pas $1{,}025 \ldots 1{,}028$.

<!--en:b06ff76c-->
- **Cible de prédiction :** au $j$-ième jeton de requête, restituer le $j$-ième symbole marqué dans l'ordre (exactitude au hasard $= 1/8 = 0.125$).

<!--en:5ad85082-->
::: {.slide title="Test de référence : S4D invariant dans le temps face à minGRU sélectif"}

<!--en:d48e8fc2-->
[Résultats de référence]{.kicker}

<!--en:c6827c56-->
Entraînement d'un `SeqLM` à 2 blocs ($d = 48$) pendant $1{,}500$ pas d'Adam ($\text{lr} = 3 \times 10^{-3}$, taille du lot $64$, deux exécutions chacun) :

<!--en:498aa7b0-->
- **`S4D` reste proche du hasard ($\le 0.20$) :** des poids de décalage fixes ne peuvent pas suivre des symboles dont les positions se déplacent aléatoirement d'une séquence à l'autre.

<!--en:d747e48e-->
- **Pourquoi `minGRU` réussit ($\approx 0.75$–$0.95$) malgré des portes initiales à 1 pas :** contrairement au rappel à délai fixe de $1{,}000$ pas (§{sec_ssm}), le placement aléatoire situe parfois des symboles marqués à quelques pas seulement des requêtes, fournissant des gradients à courte portée qui apprennent progressivement aux portes à rester fermées sur les jetons de bourrage `0`.

<!--en:8aaa421c-->
::: {.slide title="Dualité exacte : les tailles de pas softplus sont des portes sigmoïdes"}

<!--en:55c9f799-->
[Théorème 1 (Gu et Dao, 2023)]{.kicker}

<!--en:1c97577e-->
- **Équivalence 1D exacte ($N = 1, \lambda = -1$) :** discrétiser $h'(t) = -h(t) + x(t)$ avec un pas $\Delta_t = \textrm{softplus}(s_t)$ donne $h_t = z_t h_{t-1} + (1 - z_t)x_t$ (`MinGRU`).

<!--en:ee45d29d-->
- **Modulation d'horloge :** les jetons de bourrage ($s_t = -4.6 \implies \Delta_t \approx 0.01, z_t \approx 0.99$) figent l'état ; les symboles marqués ($s_t = +2.0 \implies \Delta_t \approx 2.13, z_t \approx 0.12$) l'écrasent.

<!--en:45d00d72-->
::: {.slide title="Dynamique du SSM sélectif : Δt, Bt et Ct par jeton"}

<!--en:34f219aa-->
[Équations du SSM sélectif]{.kicker}

<!--en:48b69c47-->
- **Projections dépendant de l'entrée :** à partir de $\mathbf{x}_t \in \mathbb{R}^H$, calcul de tailles de pas de rang $R$, $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$, ainsi que des vecteurs partagés $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$.

<!--en:0377c6c0-->
- **Facteur d'écriture d'Euler :** conserve la décroissance ZOH exacte $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ avec une écriture du premier ordre $\Delta_{t,c} x_{t,c}\mathbf{B}_t$.

<!--en:8cfe9031-->
::: {.slide title="Formes des tenseurs et projection de bas rang des tailles de pas"}

<!--en:b6285020-->
[Détails de paramétrisation]{.kicker}

<!--en:c164efbf-->
Chaque tenseur de `SelectiveSSM` joue un rôle structurel précis sur les $H = 2d$ canaux étendus et les $N$ dimensions d'état :

<!--en:94d07df3-->
| Grandeur | Forme | Paramétrisation et calcul |

<!--en:0d86ba93-->
| **Entrée par canal** $\mathbf{x}_t$ | $(H,)$ | Sortie de la convolution causale de largeur 4 + SiLU sur la branche étendue |

<!--en:646bbaa1-->
| **Tailles de pas** $\boldsymbol{\Delta}_t$ | $(H,)$ | $\textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ avec goulot d'étranglement de rang $R$, $\mathbf{W}_\Delta \in \mathbb{R}^{H \times R} \times \mathbb{R}^{R \times H}$, $R = \lceil d/16 \rceil$ |

<!--en:e8bcd9a2-->
| **Biais initial** $\mathbf{b}_\Delta$ | $(H,)$ | Choisi pour que $\textrm{softplus}(\mathbf{b}_\Delta) \in [0.001, 0.1]$ de façon log-uniforme (`dt + log(-expm1(-dt))`) |

<!--en:b8c2ab85-->
| **Écriture et lecture** $\mathbf{B}_t, \mathbf{C}_t$ | $(N,)$ chacun | Projections linéaires $\mathbf{W}_B \mathbf{x}_t$ et $\mathbf{W}_C \mathbf{x}_t$ partagées entre les $H$ canaux |

<!--en:ef5a1a73-->
| **Taux de décroissance** $\boldsymbol{\lambda}$ | $(H, N)$ | $-\exp(\text{log\_neg\_rate})$, initialisés à $-1, -2, \ldots, -N$ dans chaque canal |

<!--en:6789646f-->
| **État récurrent** $\mathbf{h}_t$ | $(H, N)$ | Mis à jour par décroissance élément par élément $e^{\Delta_{t,c}\lambda_{c,n}}$ et écriture dyadique de rang 1 $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ |

<!--en:59c4e371-->
::: {.slide title="Anatomie du bloc Mamba complet"}

<!--en:25c78882-->
[Architecture du bloc]{.kicker}

<!--en:8a324631-->
1. **Expansion d'entrée ($\mathbf{W}_\textrm{in}$) :** projette la largeur $d$ vers deux branches $(\mathbf{U}, \mathbf{Z})$, chacune de largeur étendue $H = 2d$.

<!--en:9c5b3585-->
2. **Convolution causale courte :** une `Conv1d` causale par canal de largeur $4$ suivie de $\textrm{SiLU}$ mélange $4$ jetons consécutifs avant le calcul de $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$, afin que la sélection puisse inspecter le contexte local.

<!--en:490d7a79-->
3. **SSM sélectif et porte de type SwiGLU :** multiplie $\textrm{SSM}(\mathbf{U}) \odot \textrm{SiLU}(\mathbf{Z})$ puis reprojette vers la largeur $d$ via $\mathbf{W}_\textrm{out}$.

<!--en:a776225f-->
::: {.slide title="Écueil : explosion de la mémoire des activations dans les balayages 4D"}

<!--en:2fc3255e-->
[Goulot d'étranglement système]{.kicker}

<!--en:97b78b22-->
- **Pas de raccourci FFT :** la variation temporelle de $\boldsymbol{\Delta}_t$ brise la convolution LTI, imposant un balayage parallèle 4D sur $(B, T, H, N)$.

<!--en:7681259a-->
- **Expansion d'état 32× ($H = 2d, N = 16$) :** la différentiation automatique naïve stocke $\sim 20$ tenseurs intermédiaires de doublement, consommant $\sim 2\text{ GB}$ par couche sur de petits modèles et $\sim 190\text{ GB}$ par couche à l'échelle d'un LLM.

<!--en:879dbab0-->
::: {.slide title="Le balayage adjoint : différentier par un balayage en temps inverse"}

<!--en:30b2cfb2-->
[Rétropropagation économe en mémoire]{.kicker}

<!--en:2966c4d5-->
- **Récurrence linéaire en temps inverse :** évalue $\mathbf{g}_{T:1}$ par un unique appel inversé à `linear_scan`.

<!--en:63d58673-->
- **Réduction mémoire d'un facteur 10× (`adjoint_scan`) :** ne sauvegarde que $2$ tenseurs $(\mathbf{a}, \mathbf{h})$ au lieu de $\sim 20$ étapes intermédiaires de balayage.

<!--en:2e4a6ea6-->
::: {.slide title="Vérifier le VJP personnalisé du balayage adjoint face à autograd"}

<!--en:5a9f82c4-->
[Vérification du gradient]{.kicker}

<!--en:859ae12c-->
Comparaison des gradients $\partial \ell / \partial \mathbf{a}$ et $\partial \ell / \partial \mathbf{b}$ issus de `adjoint_scan` avec la différentiation automatique standard à travers `linear_scan` sur un lot de longueur $T = 100$ :

<!--en:785bef0c-->
Le balayage adjoint en temps inverse produit exactement les mêmes gradients à la précision `float32` près ($\sim 10^{-6}$) pour une fraction de la mémoire des activations.

<!--en:9310a8a7-->
::: {.slide title="Copie sélective : Mamba face à l'ablation non sélective"}

<!--en:337d8cee-->
[Ablation contrôlée]{.kicker}

<!--en:86e36aea-->
Entraînement de `Mamba` à 2 blocs ($N = 4$) aux côtés de `Mamba, not selective` (`selective=False`, conservant exactement les mêmes projections d'entrée et de sortie, la convolution causale de largeur 4 et la porte de sortie SiLU, mais en fixant $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ comme constantes apprises par canal) :

<!--en:569bfac3-->
**La sélectivité est le mécanisme décisif :** `Mamba` atteint **une exactitude de $0.95$ ou plus**, le plus souvent proche de $1.00$, tandis que figer $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ au sein d'un bloc identique fait chuter l'exactitude de **$>30$ points de pourcentage** (avec une forte dispersion selon la graine).

<!--en:6f6c6828-->
::: {.slide title="Décomposer l'état final par position de jeton"}

<!--en:0d7e8d09-->
[Interprétabilité mécaniste]{.kicker}

<!--en:a7348a4c-->
- **Norme survivante par position :** `state_contributions` mesure la norme euclidienne de l'écriture atténuée issue de la position $s$ au sein de $\mathbf{h}_T$.

<!--en:e093d374-->
- **Fenêtres convolutives de largeur 4 :** chaque symbole marqué s'étale sur $\{s, \ldots, s+3\}$ ($\le 1.6\%$ des $1{,}025$ jetons).

<!--en:7f0da91b-->
::: {.slide title="Mamba culmine aux symboles marqués ; S4D suit la récence"}

<!--en:ac37ff83-->
[Profil des contributions à l'état]{.kicker}

<!--en:350b591a-->
Part de l'état final provenant des fenêtres des symboles ($1.6\%$ des positions) pour chaque couche, et contribution des $1{,}025$ positions dans la couche la plus sélective de chaque modèle :

<!--en:a315ceb3-->
::: {.slide title="Quantifier la sélection : le rapport de pic symbole sur bourrage"}

<!--en:5acea507-->
[Grands pas dans quelques canaux]{.kicker}

<!--en:094e1515-->
Le **rapport de pic** est la contribution maximale dans la fenêtre de 4 jetons d'un symbole, divisée par la contribution du jeton de bourrage qui la précède immédiatement. Médiane sur les symboles de $64$ séquences de test, dans les deux couches :

<!--en:e7522159-->
- **Amplification de plusieurs ordres de grandeur :** dans une couche sélective, les symboles de `Mamba` dominent le bourrage adjacent d'un facteur allant de **quelques centaines à plusieurs dizaines de milliers**. `S4D` plafonne à quelques dizaines : un filtre fixe peut réagir plus fortement à un jeton qu'à un autre, mais ne peut pas le retenir plus longtemps. Les deux couches peuvent sélectionner, ou une seule, laquelle variant d'une exécution à l'autre.

<!--en:416bdf3d-->
- **Quelques canaux assurent le filtrage :** chaque symbole est porté par **deux ou trois des $H = 96$ canaux**. Sur le bourrage, ils adoptent $\Delta_{t,c} \approx 10^{-5}$, ce qui fige leur état et n'écrit presque rien ; sur le symbole, ils prennent $\Delta_{t,c} \approx 0.1$ à $1.5$, ce qui **l'inscrit fortement** ($\Delta_{t,c} x_{t,c}\mathbf{B}_t$). Ce pas n'atténue l'état antérieur que d'un faible facteur : le pic résulte d'une écriture forte dans des canaux figés, non d'une purge.

<!--en:403564a1-->
::: {.slide title="Mamba sur WikiText-103 à l'octet face à minGRU et à l'attention"}

<!--en:a94e4287-->
[Banc d'essai de modélisation du langage]{.kicker}

<!--en:0d92956e-->
Comparaison à 4 blocs entre `Mamba`, `minGRU`, `attention` causale ($d = 256$) et un `minGRU, d=309` à nombre de paramètres égal ($3.99\text{M}$ de paramètres) sur des fenêtres WikiText-103 de 128 octets :

<!--en:323f8488-->
`Mamba` atteint **$1.30$ nats/octet**, égalant les LSTM et GRU séquentiels complets de §{sec_lstm} tout en s'entraînant par balayage parallèle, et devançant `minGRU, d=309` à budget égal de **$0.03$ nat/octet**.

<!--en:dfd1fd50-->
::: {.slide title="Vérification des acquis : portes softplus, taille d'état et adjoint"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:aa6b5a39-->
Résoudre les trois questions suivantes :

<!--en:a6c53d9c-->
1. Dans un SSM sélectif à 1 état ($N = 1, \lambda = -1$), quelle pré-activation de pas $s_t$ produit un facteur de rétention discret $z_t = e^{-\textrm{softplus}(s_t)} = 0.999$ (demi-vie $\approx 693$ pas) ?

<!--en:5c336082-->
2. Pour une couche `Mamba` de largeur $d = 256$ ($H = 2d = 512$, $N = 16$, convolution causale de largeur 4), combien de nombres au total la couche conserve-t-elle par séquence lors de la génération autorégressive, et à combien de jetons d'un cache KV d'attention ($2d$ nombres par jeton) cela correspond-il ?

<!--en:10174a7c-->
3. Pourquoi `adjoint_scan` réduit-il la mémoire des activations du balayage de $O(B T H N \log_2 T)$ à $O(B T H N)$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:eff4cdaf-->
1. Comme $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t) = 0.999$, il faut $-s_t = \log(0.999 / 0.001) = \log 999 \approx 6.91 \implies \mathbf{s_t \approx -6.91}$ ($\Delta_t \approx 0.001$).

<!--en:e716cf2a-->
2. L'état du SSM contient $H \times N = 512 \times 16 = 8{,}192 = 32d$ nombres ($16$ jetons de cache KV), auxquels s'ajoutent les $3$ dernières entrées de convolution de largeur $H = 2d$ ($3 \times 2d = 6d$ nombres, soit $3$ jetons de cache KV) : **$38d = 9{,}728$ nombres au total, soit l'équivalent de seulement $19$ jetons de cache KV d'attention** quelle que soit la longueur de séquence.

<!--en:f22b1e91-->
3. La différentiation automatique standard sauvegarde la sortie de chaque étape de doublement ($\lceil \log_2 T \rceil$ étapes), tandis que `adjoint_scan` ne sauvegarde que les états finaux $\mathbf{h}$ et les décroissances $\mathbf{a}$ de la passe avant et calcule $\mathbf{g}_t = \mathbf{g}_t^{\text{direct}} + \mathbf{a}_{t+1}\odot \mathbf{g}_{t+1}$ au moyen d'un unique balayage en temps inverse.

<!--en:d63c43f8-->
::: {.slide title="Résumé : modèles à espace d'états sélectifs (Mamba)"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:2d580cec-->
| Composant / Modèle | Mécanisme mathématique | Capacité clé et résultat empirique |

<!--en:2e27813e-->
| **Identité softplus–porte** | $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ | Relie la taille de pas continue $\Delta_t$ et la porte de mise à jour $z_t$ de `MinGRU` |

<!--en:43566dd1-->
| **SSM sélectif (`Mamba`)** | $\mathbf{h}_t^{(c)} = e^{\Delta_{t,c}\boldsymbol{\lambda}} \odot \mathbf{h}_{t-1}^{(c)} + \Delta_{t,c} x_{t,c}\mathbf{B}_t$ | $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ dépendant du jeton + taux multi-échelles $\lambda_n = -n$ |

<!--en:22e64d30-->
| **VJP du balayage adjoint** | $\mathbf{g}_t = \nabla_{\mathbf{h}_t}\ell + \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1}$ | Différentie le balayage par un balayage inverse ; stocke $2$ tenseurs au lieu de $\sim 20$ |

<!--en:bd861032-->
| **Copie sélective** | $4$ symboles à positions aléatoires parmi $1{,}024$ bourrages | `Mamba` obtient **$0.95$ ou plus** (`S4D` $\le 0.20$ ; Mamba non sélectif perd $>30$ pts) |

<!--en:f2045d14-->
| **Octets WikiText-103** | `SeqLM` à 4 blocs ($d = 256$, $128$ octets) | `Mamba` atteint **$1.30$ nats/octet** (égale LSTM/GRU ; bat `minGRU, d=309` de $0.03$) |
