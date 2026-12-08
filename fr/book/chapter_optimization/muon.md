<!--en:ec4f9b5c-->
# Muon

<!--en:2de61e91-->
Tous les optimiseurs étudiés jusqu'ici (la SGD, le momentum et AdamW) traitent les paramètres d'un réseau de neurones comme un vecteur plat non structuré. Même AdamW maintient deux moyennes scalaires $(m_{t,ij}, v_{t,ij})$ indépendamment pour chaque élément $W_{ij}$ d'une matrice de poids $\mathbf{W}$ : si les éléments de $\mathbf{W}$ étaient permutés de façon arbitraire, AdamW effectuerait exactement les mêmes pas.

<!--en:5e701ddc-->
Pourtant, plus de $80\%$ des paramètres d'un transformeur résident dans des matrices cachées de projection bidimensionnelles $\mathbf{W} \in \mathbb{R}^{m \times n}$ qui agissent comme des opérateurs linéaires transformant les activations de couche $\mathbf{x} \in \mathbb{R}^n$ en $\mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$. Quelle est la direction de plus forte pente pour une matrice de poids *considérée comme un opérateur linéaire* ?

<!--en:fa3eee24-->
Comme le soulignent :citet:`Bernstein.Newhouse.2024`, la descente de plus forte pente se définit relativement à la norme choisie pour borner le pas de mise à jour. Mesurer ce pas avec la norme euclidienne ($\ell_2$) redonne la direction du gradient brut de la SGD ; le mesurer avec la norme boîte $\ell_\infty$ par coordonnée conduit à la descente par le signe, limite sans mémoire d'Adam. Si nous bornons en revanche la variation maximale qu'une mise à jour $\Delta\mathbf{W}$ peut induire sur la sortie de la couche $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$, autrement dit la **norme spectrale** $\|\Delta\mathbf{W}\|_2$, la direction de plus forte pente remplace chaque valeur singulière non nulle de la matrice de gradient par $1$, produisant le **gradient orthogonalisé** $\mathbf{U}\mathbf{V}^\top$.

<!--en:7de100ae-->
Calculer une décomposition en valeurs singulières (SVD) exacte à chaque pas est trop lent sur GPU, mais un polynôme matriciel impair à cinq étapes (**itération de Newton-Schulz**) approche $\mathbf{U}\mathbf{V}^\top$ à l'aide des seules multiplications matricielles. Appliqué aux accumulateurs de momentum de Nesterov sur les matrices de poids cachées 2D (tout en confiant les plongements, les paramètres 1D et la tête de sortie à AdamW), ce principe donne naissance à **Muon** (*Momentum Orthogonalized by Newton-Schulz*, :citet:`Jordan.Jin.Boza.ea.2024`). Dans cette section, nous établissons la descente de plus forte pente sur les boules de norme euclidienne, $\ell_\infty$ et spectrale, analysons l'itération quintique réglée de Newton-Schulz, implémentons de zéro l'optimiseur hybride Muon+AdamW et le comparons à AdamW sur `TinyLM`.

<!--en:d6c2575c-->
## Normes et descente de plus forte pente

<!--en:0db74f83-->
### Descente de plus forte pente sur une boule de norme

<!--en:abd395cc-->
Étant donné le développement de Taylor à l'ordre un $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle \mathbf{g}, \mathbf{d} \rangle$ de gradient $\mathbf{g} = \nabla f(\mathbf{x})$, le pas de plus forte pente de rayon $\eta > 0$ pour une norme $\|\cdot\|$ résout

<!--en:a2e52008-->
Des géométries de norme différentes conduisent à des directions de mise à jour fondamentalement distinctes :cite:`Bernstein.Newhouse.2024` (:numref:`fig_opt_norm_balls` et :numref:`tab_muon_norms`) :

<!--en:ec32b180-->
1. **Boule euclidienne ($\|\mathbf{d}\|_2 \le \eta$) :** d'après l'inégalité de Cauchy-Schwarz, le minimiseur s'aligne sur l'opposé du gradient, $\mathbf{d}^\star = -\eta\,\mathbf{g}/\|\mathbf{g}\|_2$, diminuant l'objectif linéarisé de $\eta\|\mathbf{g}\|_2$ (la direction de la SGD).

<!--en:f5ff7920-->
2. **Pavé par coordonnée ($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$) :** minimiser $\sum_i g_i d_i$ sous la contrainte $|d_i| \le \eta$ pousse chaque coordonnée jusqu'à sa borne, $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$, diminuant l'objectif linéarisé de la norme duale $\ell_1$ égale à $\eta\|\mathbf{g}\|_1$. C'est la descente par le signe, limite sans mémoire ($\beta_1 = \beta_2 = 0$) d'Adam (:numref:`sec_adam`).

<!--en:857bbe50-->
### Matrices et norme spectrale

<!--en:979843e1-->
Pour une matrice de poids cachée $\mathbf{W} \in \mathbb{R}^{m \times n}$ associant $\mathbf{x} \mapsto \mathbf{W}\mathbf{x}$, une perturbation $\Delta\mathbf{W}$ déplace la sortie d'au plus $\|\Delta\mathbf{W}\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2 \|\mathbf{x}\|_2$, où $\|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$ est la **norme spectrale** (norme d'opérateur, :numref:`subsec_lin-alg-eigenvalues`). Soit $\mathbf{G} \in \mathbb{R}^{m \times n}$ la matrice de gradient, de décomposition en valeurs singulières réduite (:numref:`sec_mdl-svd-low-rank`)

<!--en:f0bd4b85-->
où $\mathbf{U} \in \mathbb{R}^{m \times r}$ et $\mathbf{V} \in \mathbb{R}^{n \times r}$ sont à colonnes orthonormées et $\sigma_1 \ge \cdots \ge \sigma_r > 0$. Remarquez que la norme de Frobenius $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ (norme euclidienne de la matrice aplatie) peut dépasser la norme spectrale $\sigma_1$ d'un facteur allant jusqu'à $\sqrt{\min(m, n)}$ lorsque les valeurs singulières sont d'ordres comparables.

<!--en:976b8dc3-->
Résoudre l':eqref:`eq_muon-ball` sous la contrainte en norme spectrale $\|\Delta\mathbf{W}\|_2 \le \eta$ fournit le **gradient orthogonalisé** :

<!--en:67bdc3a1-->
qui fixe chaque valeur singulière non nulle de $\mathbf{G}$ à $1$. La démonstration est immédiate : pour toute matrice $\mathbf{A}$ telle que $\|\mathbf{A}\|_2 \le 1$, l'invariance cyclique de la trace donne

<!--en:a8bc9ce4-->
puisque $\|(\mathbf{U}^\top \mathbf{A} \mathbf{V})\|_2 \le \|\mathbf{A}\|_2 \le 1$ entraîne $|(\mathbf{U}^\top \mathbf{A} \mathbf{V})_{ii}| \le 1$ (exercice :exref:`ex_muon-diagonal-entry`). Poser $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ donne $\mathbf{U}^\top\mathbf{A}\mathbf{V} = -\mathbf{I}_r$, atteignant ainsi le minimum $-\eta\sum_i \sigma_i = -\eta\|\mathbf{G}\|_*$ (la **norme nucléaire** duale).

<!--en:85910aca-->
![Directions de plus forte pente sous trois boules de norme : la boule euclidienne $\ell_2$ (direction du gradient), le pavé $\ell_\infty$ par coordonnée (descente par le signe) et la norme spectrale $\|\cdot\|_2$ (gradient orthogonalisé $\mathbf{U}\mathbf{V}^{\top}$, où chaque valeur singulière active vaut $1$).](../img/mdl-opt-norm-balls.svg)

<!--en:25b7a7e1-->
Alors qu'Adam égalise l'amplitude des mises à jour à travers les *éléments individuels de la matrice* (ce qui peut malgré tout s'effondrer sur une direction de rang $1$, puisque $\operatorname{sign}\!\begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix} = \begin{bmatrix}1 & 1\\ 1 & 1\end{bmatrix}$ a pour valeurs singulières $2$ et $0$), la descente de plus forte pente en norme spectrale $-\eta\mathbf{U}\mathbf{V}^\top$ avance avec une taille de pas identique $\eta$ le long de chaque direction singulière active $(\mathbf{u}_i, \mathbf{v}_i)$ du gradient. La :numref:`fig_opt_muon_spectrum` montre l'effet produit sur le spectre : un gradient dominé par quelques directions devient une mise à jour qui les pondère toutes à égalité.

<!--en:289952b7-->
![Valeurs singulières d'une matrice de gradient $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ rapportées à la plus grande, $\sigma_i/\sigma_1$ (à gauche), et de son orthogonalisation $\mathbf{U}\mathbf{V}^\top$ (à droite). L'orthogonalisation conserve les vecteurs singuliers et fixe chaque valeur singulière non nulle à $1$, de sorte que la mise à jour avance de $\eta$ le long de chacun d'eux.](../img/mdl-opt-muon-spectrum.svg)

<!--en:16789a4c-->
:Descente de plus forte pente sous trois géométries de norme.

<!--en:6558932e-->
| Boule de norme sur la mise à jour | Direction de plus forte pente | Diminution linéarisée (norme duale) | Groupe de paramètres adapté |

<!--en:db71bc3b-->
| Euclidienne ($\|\mathbf{d}\|_2 \leq \eta$) | $-\eta\, \mathbf{g} / \|\mathbf{g}\|_2$ | $\eta\, \|\mathbf{g}\|_2$ | Vecteur non structuré (SGD) |

<!--en:82087f1e-->
| Pavé par coordonnée ($\|\mathbf{d}\|_\infty \leq \eta$) | $-\eta\, \mathrm{sign}(\mathbf{g})$ | $\eta\, \|\mathbf{g}\|_1$ | Coordonnées hétérogènes / plongements (AdamW) |

<!--en:312654d2-->
| Spectrale ($\|\Delta \mathbf{W}\|_2 \leq \eta$) | $-\eta\, \mathbf{U}\mathbf{V}^\top$ | $\eta \|\mathbf{G}\|_* = \eta \sum_i \sigma_i$ | Matrices de poids cachées 2D denses (Muon) |

<!--en:8733ed8a-->
### Lien avec les préconditionneurs matriciels (Shampoo) et partitionnement des paramètres

<!--en:1a572e43-->
Le gradient orthogonalisé $\mathbf{U}\mathbf{V}^\top$ apparaît également comme la limite sans mémoire du préconditionnement matriciel factorisé de Kronecker. **Shampoo** :cite:`Gupta.Koren.Singer.2018` accumule les matrices de Gram gauche et droite $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ et $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$ et préconditionne le gradient par $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$. Évaluées sur un unique gradient $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ sans accumulation historique, les valeurs singulières se simplifient exactement :

<!--en:e600834e-->
En appliquant l'orthogonalisation à un accumulateur standard de momentum d'ordre un au lieu de stocker et d'inverser $\mathbf{L}_t$ et $\mathbf{R}_t$, Muon bénéficie d'un préconditionnement matriciel complet au prix d'un seul accumulateur de momentum par matrice (:numref:`subsec_mdl-preconditioning-ladder`).

<!--en:7e131a93-->
Comme la géométrie de la norme spectrale s'adresse spécifiquement aux applications linéaires denses entre espaces d'activations, Muon n'est appliqué **qu'aux matrices de poids cachées 2D** (poids `qkv`/`proj` de l'attention et matrices du MLP). Les tables de plongements (qui effectuent des lectures de lignes par indicatrice), les biais 1D et gains de LayerNorm ainsi que la tête finale de lecture sur le vocabulaire sont optimisés par AdamW :cite:`Jordan.Jin.Boza.ea.2024`.

<!--en:adae62e2-->
## Orthogonalisation par Newton-Schulz

<!--en:4fd247fa-->
Calculer $\mathbf{U}\mathbf{V}^\top$ au moyen d'une SVD explicite est d'une lenteur rédhibitoire en cours d'entraînement. Observons plutôt que tout **polynôme matriciel impair** agit indépendamment sur les valeurs singulières de $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ tout en préservant ses vecteurs singuliers :

<!--en:2c498b6f-->
puisque $\mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$. Normaliser au préalable $\mathbf{X} \leftarrow \mathbf{X} / \|\mathbf{X}\|_F$ garantit que toutes les valeurs singulières appartiennent à $[0, 1]$. Itérer un polynôme scalaire impair $p(x)$ qui envoie $(0, 1]$ vers $1$ (**itération de Newton-Schulz**, :numref:`subsec_mdl-orthogonalized-updates`) orthogonalise donc $\mathbf{X}$ uniquement par des multiplications matricielles rapides.

<!--en:2a0774f7-->
Plutôt que le polynôme cubique classique $p(x) = \frac{3}{2}x - \frac{1}{2}x^3$ (dont la pente modeste $p'(0) = 1.5$ relève trop lentement les petites valeurs singulières en $5$ étapes), :citet:`Jordan.Jin.Boza.ea.2024` utilisent un polynôme quintique réglé doté d'une forte pente initiale $p'(0) = 3.4445$ :

<!--en:328dcff1-->
Comme l'illustre la :numref:`fig_opt_ns_maps`, cinq compositions de l':eqref:`eq_muon-quintic` portent toute valeur singulière de $[0.01, 1]$ dans l'étroite bande $[0.68, 1.13]$ (et toute valeur singulière supérieure à $0.0015$ à au moins $0.68$), échangeant la convergence asymptotique exacte vers $1$ contre un relèvement rapide en $5$ étapes des petites directions singulières.

<!--en:1afde417-->
![Polynômes de Newton-Schulz agissant sur les valeurs singulières. À gauche : une application du polynôme cubique classique comparée au polynôme quintique réglé de l':eqref:`eq_muon-quintic`. À droite : cinq itérations composées sur $[10^{-3}, 1]$ (en regard de la variante multipolynomiale Polar Express :cite:`Amsel.Persson.Musco.ea.2026`).](../img/mdl-opt-ns-maps.svg)

<!--en:252a0f4f-->
Pour une matrice $m \times n$ ($m \le n$) et une taille du lot en jetons $B$, cinq itérations de Newton-Schulz coûtent $5(4m^2n + 2m^3)$ FLOP contre $6mnB$ FLOP pour la passe avant et la passe arrière, soit un surcoût d'environ $\sim 5m/B$ ($<1\%$ aux tailles du lot en production $B \sim 5 \times 10^5$, et $\sim 12\%$ sur `TinyLM` pour $B = 4{,}096$). Appliquer `newton_schulz` à une matrice gaussienne $96 \times 64$ illustre comment ces itérations resserrent le spectre des valeurs singulières : dans $[0.68, 1.20]$ dès $k = 3$ et dans $[0.68, 1.13]$ pour $k = 5$ :

<!--en:10a6c2b9-->
Sur les gradients réels d'un réseau, deux aspects jouent en faveur de Muon : premièrement, Muon orthogonalise l'accumulateur de momentum de Nesterov $\mathbf{G}_t + \beta\mathbf{M}_t$ (moyenné sur environ $\sim 1/(1-\beta) = 20$ pas pour $\beta = 0.95$) plutôt qu'un gradient bruité issu d'un seul lot ; deuxièmement, toute valeur singulière inférieure à $0.15\%$ de la norme de Frobenius (où $3.4445^5 \approx 485$ ne suffit pas pour atteindre $0.68$) est amplifiée linéairement au lieu d'être poussée jusqu'à $1$, ce qui amortit naturellement les directions de bruit pur en queue de spectre.

<!--en:c8b784e4-->
## Muon de zéro

<!--en:64a6cdef-->
### Mise à jour et alignement du RMS

<!--en:59724c9e-->
Pour une matrice de poids cachée $\mathbf{W}$ de taille $m \times n$ et de gradient $\mathbf{G}_t$, Muon met à jour l'accumulateur de momentum $\mathbf{M}_t$ ($\beta = 0.95$) et applique cinq itérations de Newton-Schulz $\mathrm{NS}_5$ au gradient anticipé de Nesterov $\mathbf{G}_t + \beta\mathbf{M}_t$, en l'associant à la décroissance découplée des poids :cite:`Liu.Su.Yao.ea.2025` :

<!--en:f833cb5b-->
Pourquoi multiplier par $0.2\sqrt{\max(m, n)}$ ? Une matrice orthogonale $\mathbf{U}\mathbf{V}^\top$ de taille $m \times n$ possède $\min(m, n)$ valeurs singulières égales à un, une norme de Frobenius $\sqrt{\min(m, n)}$ et un RMS élément par élément égal à $\sqrt{\min(m, n)/(mn)} = 1/\sqrt{\max(m, n)}$. Multiplier par $0.2\sqrt{\max(m, n)}$ confère à la mise à jour un RMS par élément égal à $0.2\,\eta$ quelles que soient les dimensions de la matrice, aligné sur le pas RMS par élément empirique d'environ $\sim 0.2\,\eta$ mesuré pour AdamW dans la :numref:`sec_adam`, de sorte que les deux optimiseurs puissent partager le même taux d'apprentissage $\eta$ et la même décroissance des poids $\lambda$ :cite:`Liu.Su.Yao.ea.2025`.

<!--en:ce156b91-->
Nous avons écrit Muon nous-mêmes afin d'en examiner chaque étape, mais le framework en fournit également une implémentation. Comment ses réglages se rapportent-ils au facteur $0.2\sqrt{\max(m, n)}$ de l':eqref:`eq_muon-update` ? Pour le vérifier, effectuons un unique pas à partir de poids nuls sur un gradient gaussien $96 \times 64$, une fois avec notre implémentation et une fois avec celle de la bibliothèque, puis comparons les deux mises à jour :

<!--en:4e9314eb-->
Les deux mises à jour concordent à environ un pour cent près, et présentent toutes deux un RMS par élément d'environ $0.18\,\eta$. Cette valeur est légèrement inférieure au niveau nominal $0.2\,\eta$ parce que cinq itérations de Newton-Schulz laissent les valeurs singulières réparties entre $0.68$ et $1.13$, et non exactement en $1$. Les expériences qui suivent conservent notre propre implémentation.

<!--en:2aed377b-->
`torch.optim.Muon` n'accepte que des paramètres 2D, de sorte que les biais, les paramètres de normalisation et les plongements requièrent toujours un second optimiseur. Son option `adjust_lr_fn='match_rms_adamw'` correspond au facteur $0.2\sqrt{\max(m, n)}$ ; la valeur par défaut, `'original'`, multiplie à la place par $\sqrt{\max(1, m/n)}$, et la décroissance des poids par défaut vaut $0.1$. La bibliothèque exécute Newton-Schulz en bfloat16, ce qui explique l'écart d'environ un pour cent entre les deux mises à jour.

<!--en:b096c4d0-->
`optax.contrib.muon` reçoit la constante du facteur sous l'argument `consistent_rms` : la valeur $0.2$ donne $0.2\sqrt{\max(m, n)}$, et en son absence la mise à jour est multipliée par $\sqrt{\max(1, \text{fan-out}/\text{fan-in})}$. Il applique Muon aux paramètres 2D et Adam à tous les autres, de sorte que le modèle entier peut lui être confié directement.

<!--en:4daae54f-->
### Groupes de paramètres et optimiseur hybride

<!--en:97795973-->
Sur `TinyLM`, confier les $8$ matrices internes des blocs (`qkv`, `proj`, `mlp1`, `mlp2` réparties sur $2$ blocs) à Muon et les $22$ autres tenseurs (plongements, vecteurs de LayerNorm, biais et tête de sortie) à AdamW affecte $393{,}216$ des $470{,}784$ paramètres ($84\%$) à Muon. Comme Muon ne stocke qu'un seul accumulateur de momentum par paramètre au lieu des deux moments d'AdamW, l'optimiseur hybride réduit de $42\%$ la mémoire totale occupée par l'état de l'optimiseur.

<!--en:058ac43a-->
Nous réunissons ensuite `Muon` (avec décroissance découplée des poids sur les matrices cachées 2D) et `AdamW` (sans décroissance des poids sur les autres paramètres) en un unique optimiseur hybride via `muon_adamw` :

<!--en:c87b66e2-->
### Comparaison avec AdamW

<!--en:192729aa-->
Nous comparons l'hybride Muon+AdamW à AdamW standard sur la grille $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 10^{-1}\}$ avec $\lambda = 0.1$ sur les matrices cachées pendant $2{,}000$ pas à partir de poids initiaux partagés, en évaluant la perte de validation tous les $250$ pas. Exécutons d'abord le balayage de référence `adamw` à l'aide de `run_lm` :

<!--en:fda4616d-->
Balayons ensuite l'hybride `muon_adamw` exactement sur la même grille de taux d'apprentissage `lrs` et avec la même graine initiale `seed` :

<!--en:bd9a3371-->
En comparant chaque optimiseur à son meilleur taux d'apprentissage en validation (`best_adamw` et `best_muon`), nous traçons les courbes lissées d'entraînement et de validation et relevons le pas auquel la perte de validation passe sous $1.6$ nat ainsi que la fenêtre utilisable de taux d'apprentissage :

<!--en:08ca519c-->
Sur `TinyLM`, Muon+AdamW creuse une avance supérieure à $>0.1$ nat en validation dès le pas $500$, franchit le seuil de $1.6$ nat au moins un point de sauvegarde ($250$ pas) plus tôt qu'AdamW et élargit la fenêtre utilisable de taux d'apprentissage jusqu'à $\eta = 3 \times 10^{-2}$ (taux auquel AdamW termine nettement au-dessus de $2$ nats car les premiers gradients de rang $1$ normalisés élément par élément peuvent présenter une norme spectrale $\sqrt{\min(m, n)}$ fois plus élevée qu'une mise à jour orthogonalisée).

<!--en:425d6803-->
À plus grande échelle, l'avantage est plus modeste et moins bien documenté. Avec une décroissance complète du taux d'apprentissage, :citet:`Wen.Hall.Ma.ea.2025` mesurent par rapport à un AdamW finement réglé des réductions du nombre de pas qui s'amenuisent à mesure que le modèle grandit, passant d'environ $1.4\times$ à $0.1\text{B}$ paramètres à environ $1.1\times$ à $1.2\text{B}$. :citet:`Liu.Su.Yao.ea.2025` rapportent quant à eux une efficacité de calcul environ double de celle d'AdamW dans leurs propres expériences de passage à l'échelle. Le modèle Kimi K2 à mille milliards de paramètres a été entraîné avec Muon et un écrêtage des logits d'attention :cite:`Kimi.Team.2025`, mais aucun entraînement équivalent sous AdamW n'existe à cette taille pour établir la comparaison. L'économie de mémoire sur l'état de l'optimiseur, proche de la moitié, ne dépend en revanche pas de l'échelle.

<!--en:30ac03ff-->
## Résumé

<!--en:79bec545-->
La descente de plus forte pente se définit par rapport à la boule de norme qui borne la mise à jour : la boule euclidienne $\ell_2$ donne la SGD, le pavé $\ell_\infty$ par coordonnée donne la descente par le signe (lissée par Adam) et la boule de norme spectrale $\|\Delta\mathbf{W}\|_2 \le \eta$ donne le gradient orthogonalisé $-\eta\mathbf{U}\mathbf{V}^\top$, qui avance d'un pas égal selon chaque direction singulière active d'un opérateur matriciel. **Muon** approche $\mathbf{U}\mathbf{V}^\top$ sur l'accumulateur de momentum de Nesterov de chaque matrice de poids cachée 2D au moyen de cinq itérations d'un polynôme quintique réglé de Newton-Schulz (:eqref:`eq_muon-quintic`), met la mise à jour à l'échelle par $0.2\sqrt{\max(m, n)}$ afin de s'aligner sur le pas RMS élément par élément d'AdamW, et applique la décroissance découplée des poids tout en confiant les plongements, les vecteurs 1D et la tête de lecture à AdamW. Sur `TinyLM`, cet hybride Muon+AdamW accélère la convergence initiale, demeure stable à des taux d'apprentissage $3\times$ plus élevés qu'AdamW et réduit de $42\%$ la mémoire consacrée à l'état de l'optimiseur.

<!--en:2294243a-->
## Exercices

<!--en:9a685631-->
1. **Majoration des éléments diagonaux et unicité du pas spectral.** Soient $\mathbf{U} \in \mathbb{R}^{m \times r}$ et $\mathbf{V} \in \mathbb{R}^{n \times r}$ deux matrices à colonnes orthonormées. Montrez que $\|\mathbf{U}^\top\mathbf{A}\mathbf{V}\|_2 \le \|\mathbf{A}\|_2$ et $|(\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii}| \le \|\mathbf{A}\|_2$, puis déterminez à quelle condition le minimiseur $\Delta\mathbf{W}^\star = -\eta\mathbf{U}\mathbf{V}^\top$ dans l':eqref:`eq_muon-spectral-step` est unique.
   :exlabel:`ex_muon-diagonal-entry`

<!--en:c75f5092-->
1. [code] **RMS empirique des mises à jour et spectre des valeurs singulières.** Instrumentez `Muon` sur `TinyLM` pour suivre le RMS élément par élément de $\Delta\mathbf{W} / \eta$ sur $2{,}000$ pas et comparez le spectre des valeurs singulières d'un gradient de mini-lot unique $\mathbf{G}_t$ à celui de l'accumulateur de momentum $\mathbf{M}_t$ au pas $0$ et au pas $500$.
   :exlabel:`ex_muon-step-size`

<!--en:6560717a-->
1. [code] **Nombre d'itérations et degré polynomial de Newton-Schulz.** Comparez `num_iters` $\in \{1, 3, 5, 10\}$ avec le polynôme quintique réglé de l':eqref:`eq_muon-quintic` à $5$ itérations du polynôme cubique classique $p(x) = 1.5x - 0.5x^3$ sur `TinyLM`, en relevant la perte de validation et le temps réel d'exécution par pas.
   :exlabel:`ex_muon-iterations`

<!--en:b648b5d9-->
1. [code] **Pourquoi les plongements restent confiés à AdamW.**
   :exlabel:`ex_muon-embeddings`
    1. Si une matrice de gradient $\mathbf{M}$ de taille $m \times n$ ne possède que $r \le n$ lignes non nulles linéairement indépendantes (correspondant à $r$ jetons distincts dans un mini-lot), montrez que chaque ligne active de $\mathbf{U}\mathbf{V}^\top$ a une norme $\ell_2$ égale à un, que son jeton soit apparu une seule fois ou $500$ fois.
    1. Déplacez `token_emb` dans le groupe de paramètres de Muon sur `TinyLM` et vérifiez empiriquement que la perplexité de validation se dégrade par rapport au maintien de `token_emb` dans le groupe d'AdamW.

<!--en:cd9d3531-->
[Discussions](https://d2l.discourse.group/t/36764)

<!--en:c6c95b7f-->
Préconditionnement matriciel et Muon<br>**descente de plus forte pente sur boules de norme · norme spectrale et UVᵀ · quintique de Newton-Schulz · alignement RMS · hybride Muon+AdamW**

<!--en:d7fc58d1-->
::: {.slide title="Les matrices de poids sont des opérateurs linéaires, non des vecteurs plats"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:b53781d0-->
- **Cécité aux permutations des méthodes élément par élément :** la SGD, le momentum et AdamW traitent $\mathbf{W} \in \mathbb{R}^{m \times n}$ comme $mn$ coordonnées indépendantes ; mélanger les éléments de $\mathbf{W}$ laisse les pas d'AdamW inchangés.

<!--en:f52b4369-->
- **Géométrie d'opérateur ($83.5\%$ de `TinyLM`) :** les matrices de poids internes 2D transforment les activations de couche selon $\mathbf{x} \in \mathbb{R}^n \mapsto \mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$.

<!--en:29776c00-->
- **Question centrale :** quelle est la direction de plus forte pente lorsqu'on borne le déplacement des activations $\Delta\mathbf{y} = \Delta\mathbf{W}\,\mathbf{x}$ ?

<!--en:861bf260-->
::: {.slide title="La descente de plus forte pente dépend de la boule de norme"}

<!--en:847a5857-->
[Géométrie de la plus forte pente]{.kicker}

<!--en:06b9879f-->
À partir du développement de Taylor à l'ordre un $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle\mathbf{g}, \mathbf{d}\rangle$, le pas de plus forte pente de rayon $\eta > 0$ pour une norme $\|\cdot\|$ résout (Bernstein et Newhouse, 2024) :

<!--en:d499e476-->
- **1. Boule euclidienne ($\|\mathbf{d}\|_2 \le \eta$) :** minimum atteint le long de l'opposé du gradient $\mathbf{d}^\star = -\eta\,\frac{\mathbf{g}}{\|\mathbf{g}\|_2}$ (direction de la **SGD**).

<!--en:0f68f2a3-->
- **2. Pavé par coordonnée ($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$) :** pousse chaque coordonnée dans son coin $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$ (**descente par le signe**, lissée par **Adam**).

<!--en:8fd1ec29-->
::: {.slide title="Mesurer les pas matriciels avec la norme spectrale d'opérateur"}

<!--en:1197854b-->
[Géométrie d'opérateur matriciel]{.kicker}

<!--en:c145343f-->
- **La norme spectrale borne la variation des activations :**
  $$\|\Delta\mathbf{W}\,\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2\,\|\mathbf{x}\|_2, \quad \|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$$

<!--en:e77f880f-->
- **SVD face à la norme de Frobenius :** pour $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$, $\|\mathbf{G}\|_2 = \sigma_1$ mesure l'étirement directionnel maximal, tandis que $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ surestime d'un facteur $\sqrt{128} \approx 11.3\times$ une mise à jour orthogonale de rang $r=128$.

<!--en:51faf65e-->
::: {.slide title="En norme spectrale, la direction de plus forte pente est UVᵀ"}

<!--en:f1b01b59-->
[Le gradient orthogonalisé]{.kicker}

<!--en:44525c27-->
- **La plus forte pente spectrale remplace chaque valeur singulière active par $1$ :**
  $$\Delta\mathbf{W}^\star = \operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\; \langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$$

<!--en:669a550c-->
- **Démonstration par dualité de la trace :** pour $\|\mathbf{A}\|_2 \le 1$, $\langle\mathbf{G}, \mathbf{A}\rangle = \sum_{i=1}^r \sigma_i (\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii} \ge -\sum_{i=1}^r \sigma_i = -\|\mathbf{G}\|_*$, borne atteinte en $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$.

<!--en:88cb1f6d-->
::: {.slide title="Pourquoi la descente par le signe élément par élément peut tomber au rang 1"}

<!--en:3135b2f3-->
[Égalisation par élément ou égalisation spectrale]{.kicker}

<!--en:3c1b954f-->
- Considérons $\mathbf{G} = \begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix}$ ($\sigma_1 \approx 3.41, \sigma_2 \approx 0.59$) :
  - **Euclidienne ($-\mathbf{G}/\|\mathbf{G}\|_F$) :** valeurs singulières $(0.99, 0.17)$, délaissant la seconde direction.
  - **Pavé par coordonnée ($-\operatorname{sign}(\mathbf{G}) = -\mathbf{1}\mathbf{1}^\top$) :** valeurs singulières $(2.00, 0.00)$, qui **s'effondrent au rang 1**.
  - **Spectrale ($-\mathbf{U}\mathbf{V}^\top = -\mathbf{I}_2$) :** valeurs singulières **$(1.00, 1.00)$**, effectuant un pas complet selon chaque mode orthogonal de caractéristiques.

<!--en:a79a30f8-->
::: {.slide title="Trois géométries de norme et lien avec Shampoo"}

<!--en:18db82cd-->
[Unification des préconditionneurs]{.kicker}

<!--en:22e5bdca-->
| Contrainte de norme sur le pas | Direction de plus forte pente | Diminution linéarisée | Groupe de paramètres adapté |

<!--en:4e1b7052-->
| **Euclidienne ($\|\mathbf{d}\|_2 \le \eta$)** | $-\eta\,\mathbf{g}/\|\mathbf{g}\|_2$ | $\eta\,\|\mathbf{g}\|_2$ | Vecteur non structuré (SGD) |

<!--en:ce778d11-->
| **Pavé par coordonnée ($\|\mathbf{d}\|_\infty \le \eta$)** | $-\eta\,\operatorname{sign}(\mathbf{g})$ | $\eta\,\|\mathbf{g}\|_1$ | Plongements, normes/biais 1D, tête de sortie (AdamW) |

<!--en:5f8f20a8-->
| **Spectrale ($\|\Delta\mathbf{W}\|_2 \le \eta$)** | $-\eta\,\mathbf{U}\mathbf{V}^\top$ | $\eta\,\|\mathbf{G}\|_* = \eta\sum_i \sigma_i$ | Matrices cachées 2D denses de projection (Muon) |

<!--en:dab4bb0b-->
- **Muon est la version sans mémoire de Shampoo :** **Shampoo** (Gupta et al., 2018) accumule les matrices de Gram gauche et droite $\mathbf{L}_t = \sum_{s \le t}\mathbf{G}_s\mathbf{G}_s^\top$ et $\mathbf{R}_t = \sum_{s \le t}\mathbf{G}_s^\top\mathbf{G}_s$ pour préconditionner via $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$. Évalué sur une seule matrice $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ :
  $$(\mathbf{G}\mathbf{G}^\top)^{-1/4}\,\mathbf{G}\,(\mathbf{G}^\top\mathbf{G})^{-1/4} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top \cdot \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \cdot \mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top = \mathbf{U}\mathbf{V}^\top$$

<!--en:0dd6c57f-->
::: {.slide title="Orthogonaliser sans SVD : polynômes matriciels impairs"}

<!--en:90ef9d24-->
[Itération de Newton-Schulz]{.kicker}

<!--en:d65255f4-->
- **Les polynômes matriciels impairs préservent les vecteurs singuliers :** pour $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ et $\mathbf{A} = \mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$ :
  $$p(\mathbf{X}) = (a\mathbf{I} + b\mathbf{A} + c\mathbf{A}^2)\mathbf{X} = \mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$$

<!--en:3cc3ded6-->
- **Recette sur GPU en deux étapes :**
  1. Normaliser $\mathbf{X}_0 = \mathbf{G} / (\|\mathbf{G}\|_F + \epsilon)$ pour que $\sigma_i \in [0, 1]$.
  2. Appliquer $\mathbf{X}_{k+1} = p(\mathbf{X}_k)$ durant $5$ étapes rapides de produits matriciels afin d'obtenir $p^{(5)}(\sigma_i) \approx 1$.

<!--en:4e979f50-->
::: {.slide title="Le polynôme quintique réglé de Newton-Schulz de Jordan et al."}

<!--en:e4128d7a-->
[Sacrifier la limite exacte au profit de la rapidité en 5 pas]{.kicker}

<!--en:0a704b16-->
- Le polynôme cubique classique $p(x) = 1.5x - 0.5x^3$ converge asymptotiquement vers $1$, mais sa faible pente à l'origine ($p'(0) = 1.5$, soit $1.5^5 \approx 7.6$) relève beaucoup trop lentement les petites valeurs singulières en $5$ itérations.

<!--en:1aa93dc7-->
- **Le polynôme quintique réglé de Muon** (Jordan et al., 2024) maximise la pente à l'origine $p'(0) = 3.4445$ (amplification de $3.4445^5 \approx 485\times$) :
  $$p(x) = 3.4445\,x - 4.7750\,x^3 + 2.0315\,x^5$$

<!--en:8b9c617b-->
- Au bout de $5$ itérations, toute valeur singulière appartenant à $[0.0015, 1]$ atterrit dans la bande **$[0.68, 1.13]$**.

<!--en:5438a9aa-->
::: {.slide title="Implémenter Newton-Schulz et évaluer son coût en FLOP"}

<!--en:ea34d214-->
[Orthogonalisation rapide sur GPU]{.kicker}

<!--en:bf01a058-->
- **Transposition des matrices hautes ($m > n$) :** lorsque $m > n$, on transpose $\mathbf{X} \leftarrow \mathbf{M}^\top$ afin que la matrice de Gram $\mathbf{A} = \mathbf{X}\mathbf{X}^\top$ ait la plus petite dimension $\min(m,n) \times \min(m,n)$.

<!--en:1b2e0861-->
- **Surcoût en FLOP négligeable à grande échelle :**
  - Pour une matrice $m \times n$ ($m \le n$) et une taille du lot de $B$ jetons, $5$ étapes de Newton-Schulz coûtent $5(4m^2 n + 2m^3)$ FLOP contre $6mnB$ FLOP pour les passes avant et arrière.
  - Le surcoût vaut $\sim \frac{5m}{B}$ : **$<1\%$** aux tailles du lot en production ($B \sim 5 \times 10^5$ jetons) et $\sim 12\%$ sur `TinyLM` ($m = 128, B = 4{,}096$).

<!--en:40019407-->
::: {.slide title="Écrasement du spectre des valeurs singulières sous Newton-Schulz"}

<!--en:3aff906a-->
[Aplatissement du spectre]{.kicker}

<!--en:8abffa1c-->
- L'application de `newton_schulz` à une matrice gaussienne $96 \times 64$ $\mathbf{G}$ (dont les valeurs singulières normalisées s'étendent sur $[0.02, 0.22]$) montre un resserrement rapide du spectre :
  - **$k = 1$ :** amplification allant jusqu'à $3.44\times$.
  - **$k = 3$ :** spectre entier comprimé dans $[0.68, 1.20]$.
  - **$k = 5$ :** spectre aplati dans $[0.68, 1.13]$.

<!--en:549e8cc9-->
- **Amortissement intégré du bruit :** toute petite valeur singulière résiduelle sous $0.15\%$ de $\|\mathbf{G}\|_F$ ($0.68 / 3.4445^5 \approx 0.0014$) demeure faible au lieu d'être poussée à $1$.

<!--en:5b4296f8-->
::: {.slide title="Mise à jour complète de Muon et alignement du RMS par élément"}

<!--en:e14d8b60-->
[Alignement sur le taux d'apprentissage d'AdamW]{.kicker}

<!--en:e129c287-->
- **Mise à jour de Muon ($\beta = 0.95$, Liu et al., 2025) :**
  $$\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\;\mathrm{NS}_5(\mathbf{G}_t + \beta\mathbf{M}_t)$$

<!--en:408df713-->
- **Pourquoi moyenner avant $\mathrm{NS}_5$ ?** Extrait les directions singulières persistantes sur $20$ pas avant d'appliquer l'orthogonalisation non linéaire.

<!--en:8b31d973-->
- **Pourquoi $0.2\sqrt{\max(m, n)}$ ?** Comme $\text{RMS}(\mathbf{U}\mathbf{V}^\top) = 1/\sqrt{\max(m,n)}$, ce facteur fixe le RMS par élément du pas à **$0.2\,\eta$**, s'alignant sur AdamW pour partager un même $\eta$ et un même $\lambda$.

<!--en:757b8914-->
::: {.slide title="Implémenter Muon de zéro"}

<!--en:a4fbb6b9-->
[Implémentation en code]{.kicker}

<!--en:57287f91-->
`Muon` ne conserve qu'**un seul accumulateur de momentum (`buf`) par paramètre**, soit la moitié de l'état d'AdamW :

<!--en:184a948b-->
::: {.slide title="Partitionner les paramètres : l'hybride Muon + AdamW"}

<!--en:493c4f4c-->
[Architecture hybride]{.kicker}

<!--en:8fcdee72-->
- La géométrie en norme spectrale s'applique spécifiquement aux transformations linéaires denses entre vecteurs continus d'activations :
  - **Confiés à Muon ($8$ tenseurs, $393{,}216$ param., $83.5\%$) :** toutes les matrices internes 2D des blocs (`qkv`, `proj`, `mlp1`, `mlp2` sur les deux blocs transformeurs), avec décroissance découplée des poids $\lambda = 0.1$.
  - **Confiés à AdamW ($22$ tenseurs, $77{,}568$ param., $16.5\%$) :** tables de plongements de jetons et de positions, biais 1D et gains de LayerNorm, ainsi que la tête de sortie `head` sur le vocabulaire ($\lambda = 0$).

<!--en:2183e6e8-->
- **Réduction de 42 % de la mémoire d'état de l'optimiseur :** stocker 1 accumulateur sur $83.5\%$ des paramètres et 2 accumulateurs sur $16.5\%$ utilise $0.835(1) + 0.165(2) = 1.165$ accumulateur/paramètre au lieu de $2.0$ ($58\%$ de la mémoire d'état d'AdamW).

<!--en:b3f612d1-->
::: {.slide title="Évaluation comparée de Muon + AdamW et d'AdamW sur TinyLM"}

<!--en:6a8b4076-->
[Trajectoires d'entraînement et de validation]{.kicker}

<!--en:6b52c6b0-->
- Balayage conjoint de `AdamW` et de l'hybride `Muon + AdamW` sur $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}, 10^{-1}\}$ ($\lambda = 0.1$ sur les matrices cachées, $2{,}000$ pas depuis des poids initiaux identiques) :
  - **Progression initiale rapide :** au pas $500$, Muon+AdamW devance AdamW de **$>0.10$ nat** en validation (environ $1.7$ à $1.75$ contre $1.88$ nat).
  - **Franchissement anticipé du seuil :** passe sous $1.60$ nat en validation au moins **$250$ pas plus tôt** qu'AdamW.

<!--en:dc723930-->
::: {.slide title="Stabilité à fort taux : Muon+AdamW s'entraîne à un taux 3× supérieur"}

<!--en:ad21732d-->
[Fenêtre utilisable de taux d'apprentissage]{.kicker}

<!--en:9d986920-->
- **Balayage du taux d'apprentissage sous AdamW :**
  - À $\eta = 0.03$ ($3\times$ au-dessus du haut de sa fenêtre utilisable, $\eta = 0.01$), AdamW stagne au-dessus de $2.4$ nats car les premières mises à jour par le signe de rang 1 ont une norme spectrale $\sqrt{\min(m,n)} \approx 11\times$ supérieure à une mise à jour orthogonalisée de même RMS par élément.

<!--en:921a2dde-->
- **Balayage de l'hybride Muon + AdamW :**
  - En bornant la norme spectrale de chaque mise à jour de matrice cachée, l'hybride reste entraînable à $\eta = 0.03$ (perte de validation d'environ $1.67$), élargissant vers le haut la fenêtre de taux utilisables d'un facteur $3\times$.

<!--en:8b35c6c5-->
::: {.slide title="Passage à l'échelle de Muon sur de longs préentraînements et QK-Clip"}

<!--en:e52359b6-->
[Précautions pour les longs préentraînements]{.kicker}

<!--en:5cd76a59-->
- **La réduction du nombre de pas diminue avec la taille : de ≈ 1,4× à 0,1B jusqu'à ≈ 1,1× à 1,2B de paramètres (Wen et al., 2025).** Kimi K2 (1T, 2025) est entraîné avec Muon, sans équivalent AdamW pour comparer. Les longs entraînements exigent deux garde-fous :

<!--en:43e4deb9-->
- **1. La décroissance découplée des poids ($\lambda > 0$) est obligatoire :** comme $\mathrm{NS}_5$ normalise les valeurs singulières autour de $\sim 1$ à chaque pas, les normes $\|\mathbf{W}\|_F$ croissent sans borne en l'absence du rétrécissement $(1-\eta\lambda)$.

<!--en:8e631e30-->
- **2. QK-Clip bilinéaire :** les logits d'attention $\mathbf{q}^\top\mathbf{k} = \mathbf{x}^\top\mathbf{W}_Q^\top\mathbf{W}_K\mathbf{x}$ forment un produit de deux matrices ; remettre $\mathbf{W}_Q, \mathbf{W}_K$ à l'échelle lorsque les logits maximaux dépassent $100$ évite la saturation du softmax.

<!--en:3ef29bd6-->
::: {.slide title="Vérification des acquis : norme spectrale, quintique et échelle RMS"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:8e74b271-->
Déterminez la réponse numérique exacte pour chacune de ces questions sur la conception de Muon :

<!--en:3b5d9f15-->
1. **Alignement du RMS par élément :** pour la première matrice du MLP de `TinyLM`, $\mathbf{W} \in \mathbb{R}^{512 \times 128}$, que valent la norme de Frobenius et le RMS par élément d'une matrice orthogonale exacte $\mathbf{U}\mathbf{V}^\top \in \mathbb{R}^{512 \times 128}$, et à quelle valeur le facteur $0.2\sqrt{\max(512, 128)}$ porte-t-il ce RMS par élément ?

<!--en:aab193ca-->
2. **Pourquoi les plongements restent sous AdamW :** supposons qu'un mini-lot contienne $500$ fois le jeton $A$ et une seule fois le jeton $B$, de sorte que la matrice de gradient des plongements $\mathbf{G}$ possède deux lignes non nulles $\mathbf{g}_A \perp \mathbf{g}_B$ vérifiant $\|\mathbf{g}_A\|_2 = 500\,\|\mathbf{g}_B\|_2$. Quel est l'effet de l'orthogonalisation exacte $\mathbf{U}\mathbf{V}^\top$ sur ces deux lignes, et que fait AdamW à la place ?

<!--en:80584480-->
3. **Portée de Newton-Schulz en 3 pas ou en 5 pas :** sachant que la pente initiale du polynôme quintique vaut $p'(0) = 3.4445$, quelle valeur minimale une valeur singulière normalisée $\sigma / \|\mathbf{G}\|_F$ doit-elle avoir pour atteindre $0.68$ en $3$ itérations par rapport à $5$ itérations ?

<!--en:de3e4419-->
::: {.slide title="Vérification des acquis : norme spectrale, quintique et échelle RMS (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:d475a1b7-->
1. $\mathbf{U}\mathbf{V}^\top$ possède $\min(512, 128) = 128$ valeurs singulières unitaires, d'où $\|\mathbf{U}\mathbf{V}^\top\|_F = \sqrt{128}$ réparti sur $512 \times 128 = 65{,}536$ éléments, soit un RMS par élément égal à $\sqrt{\frac{128}{512 \times 128}} = \frac{1}{\sqrt{512}} \approx 0.0442$. Multiplier par $0.2\sqrt{512} \approx 4.525$ donne un RMS par élément exact de **$0.2$**.

<!--en:c5cbd933-->
2. Les deux lignes actives de $\mathbf{U}\mathbf{V}^\top$ reçoivent une norme $\ell_2$ égale à un (couplant les directions des jetons rares et fréquents à travers le vocabulaire), tandis qu'AdamW normalise indépendamment chaque coefficient de ligne par sa propre EMA historique $\sqrt{\hat{v}_{t,ij}}$.

<!--en:b66c8e38-->
3. Trois étapes amplifient les petites valeurs d'au plus $3.4445^3 \approx 40.9$, exigeant $\sigma/\|\mathbf{G}\|_F \ge 0.68/40.9 \approx$ **$1.66\%$** ; cinq étapes amplifient d'un facteur $3.4445^5 \approx 485$, descendant jusqu'à **$0.14\%$**.

<!--en:cdd0014a-->
::: {.slide title="Résumé : boules de norme, Newton-Schulz et Muon"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:6e132752-->
| Concept / composant | Formule mathématique | Propriété de calcul et de mémoire | Rôle en apprentissage profond |

<!--en:cfebe371-->
| **Plus forte pente spectrale** | $\operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$ | Fixe toutes les valeurs singulières actives de $\mathbf{G}$ à $1$ ; gain $\eta\|\mathbf{G}\|_*$ | Borne la variation d'activation au pire cas $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2 \le \eta$ |

<!--en:d6207780-->
| **Quintique de Newton-Schulz** | $p(\mathbf{X}) = 3.4445\mathbf{X} - 4.7750\mathbf{A}\mathbf{X} + 2.0315\mathbf{A}^2\mathbf{X}$ | $5$ itérations matricielles portent $\sigma/\|\mathbf{G}\|_F \ge 0.15\%$ dans $[0.68, 1.13]$ | Approche $\mathbf{U}\mathbf{V}^\top$ sur GPU avec un surcoût en FLOP $\sim 5m/B < 1\%$ |

<!--en:6394cbe8-->
| **Mise à jour et échelle de Muon** | $\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\,\mathrm{NS}_5(\mathbf{G}_t+\beta\mathbf{M}_t)$ | $1$ accumulateur de momentum par matrice ($\beta = 0.95$) ; RMS par élément $\approx 0.2\eta$ | Partage $\eta$ et $\lambda$ avec AdamW ; réduit la mémoire d'état de $42\%$ |

<!--en:9496eb5e-->
| **Hybride Muon + AdamW** | Muon sur matrices cachées 2D ($84\%$) ; AdamW sur plong./tête/1D ($16\%$) | Taux haut stable $3\times$ supérieur sur `TinyLM` ; $\approx 1.4\times$ moins de pas à 0,1B, $\approx 1.1\times$ à 1,2B | À associer à $\lambda > 0$ découplé (et QK-Clip aux échelles extrêmes) |
