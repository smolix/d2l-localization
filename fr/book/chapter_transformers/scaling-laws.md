<!--en:b7e6a72e-->
# Lois d'échelle

<!--en:c4c0d6c2-->
Lors du préentraînement d'un modèle de langage à transformeur (:numref:`sec_gpt`), deux grandeurs macroscopiques déterminent la facture de calcul : le nombre de **paramètres hors plongements $N$** contenus dans les $L$ blocs de transformeur et le nombre de **jetons d'entraînement $D$** transmis à l'optimiseur. Comme chaque jeton exige un nombre prévisible d'opérations en virgule flottante (FLOP) par paramètre, un budget fixé de calcul d'entraînement $C$ (en FLOP) impose un arbitrage direct entre la taille du modèle $N$ et le budget de données $D$ : faut-il entraîner un modèle plus grand sur moins de pas, ou un modèle plus compact sur davantage de jetons ?

<!--en:71ccda42-->
Les **lois d'échelle neuronales** empiriques (neural scaling laws) :cite:`kaplan2020scaling` ont révélé que la perte d'entropie croisée de validation suit une surface régulière en loi de puissance $\mathcal{L}(N, D)$ sur plusieurs ordres de grandeur de $N$ et de $D$. :citet:`hoffmann2022training` ont ensuite démontré que la minimisation de la perte à budget de préentraînement fixé $C \approx 6 N D$ impose de faire croître les paramètres du modèle $N^*(C)$ et les jetons d'entraînement $D^*(C)$ **dans les mêmes proportions** ($N^* \propto C^{1/2}, D^* \propto C^{1/2}$, avec environ $D^* / N^* \approx 20$ jetons par paramètre, :numref:`fig_mdl-transformers-chinchilla`). Cette section établit le décompte des paramètres $N \approx 12 L d^2$ ainsi que la règle de FLOP $C \approx 6 N D$, vérifie ces deux formules à l'aide de compteurs exacts d'opérateurs, exécute une grille de mise à l'échelle de 15 modèles croisant 5 tailles et 3 budgets de jetons sur WikiText-103, puis explique pourquoi la prise en compte du **coût d'inférence** conduit les modèles ouverts modernes à entraîner des modèles plus petits bien au-delà du rapport de Chinchilla.

<!--en:b9a7e99d-->
## Décompte des paramètres ($N \approx 12 L d^2$) et des FLOP ($C \approx 6 N D$)

<!--en:73aba09e-->
### Blocs et plongements

<!--en:3160c592-->
Dans un `GPT` dense à $L$ blocs de largeur cachée $d$ doté d'une attention multi-têtes standard ($H_{\textrm{kv}} = H$) et d'une largeur `SwiGLU` $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ (:numref:`sec_transformer-block`) :

<!--en:d6cebebe-->
- Chaque sous-couche d'attention contient quatre matrices de projection de taille $d \times d$ ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$) : **$4 d^2$** paramètres.

<!--en:fdce0f52-->
- Chaque FFN `SwiGLU` contient trois matrices ($\mathbf{W}_g, \mathbf{W}_1 \in \mathbb{R}^{d \times \frac{8}{3}d}$ et $\mathbf{W}_2 \in \mathbb{R}^{\frac{8}{3}d \times d}$) : **$8 d^2$** paramètres.

<!--en:6a6fc888-->
- Chaque bloc contient par conséquent **$12 d^2$** paramètres matriciels (plus $2d$ gains de `RMSNorm`), et $L$ blocs réunissent

  $$N \;=\; 12 L d^2$$

  paramètres matriciels hors plongements, tandis que la table liée de plongements de jetons ajoute $V d$ paramètres :

<!--en:8a9d89b6-->
Nous vérifions que le nombre de paramètres hors plongements vaut bien $12 L d^2$ (aux termes négligeables en $O(Ld)$ des gains de normalisation et des biais près) aussi bien sur notre `GPT` à 6 blocs au niveau de l'octet que sur GPT-2 Small à 12 blocs :

<!--en:da12482e-->
### Six FLOP par paramètre et par jeton ($C \approx 6 N D$)

<!--en:ab1ec4af-->
Pourquoi un jeton d'entraînement consomme-t-il approximativement $6 N$ FLOP à travers les $N = 12 L d^2$ paramètres de projections linéaires ?

<!--en:b42a6bac-->
1. **Passe avant ($2 N$ FLOP/jeton) :** multiplier un vecteur de jeton $\mathbf{x} \in \mathbb{R}^{d_{\textrm{in}}}$ par une matrice de poids $\mathbf{W} \in \mathbb{R}^{d_{\textrm{in}} \times d_{\textrm{out}}}$ effectue $d_{\textrm{in}} d_{\textrm{out}}$ multiplications-additions $= 2 P$ FLOP (où $P = d_{\textrm{in}} d_{\textrm{out}}$ désigne le nombre de paramètres de la matrice). En sommant sur les $N$ paramètres matriciels et sur $D$ jetons, on obtient $2 N D$ FLOP en passe avant.

<!--en:3811d602-->
2. **Passe arrière ($4 N$ FLOP/jeton) :** la rétropropagation à travers $\mathbf{Y} = \mathbf{X}\mathbf{W}$ exige *deux* multiplications matricielles de taille $P$ par jeton : $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ ($2P$ FLOP) et $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ($2P$ FLOP), soit un total de $4 N D$ FLOP en passe arrière.

<!--en:6753554b-->
L'addition de la passe avant et de la passe arrière fournit l'approximation fondamentale du coût de calcul d'entraînement :cite:`kaplan2020scaling` :

<!--en:c4d8ba6a-->
(L'inclusion des produits scalaires des scores d'attention $Q K^\top$ et $A V$ sur une fenêtre de contexte de longueur $T$ ajoute $12 L T d D$ FLOP, multipliant $6 N D$ par $1 + \frac{T}{6d}$, facteur proche de $1$ dès que $T \ll 6d$. Une implémentation qui omet la moitié masquée d'une matrice d'attention causale divise par deux cette correction.)

<!--en:e35a756b-->
### Vérification du calcul face aux compteurs matériels

<!--en:b0e9cd2e-->
Nous pouvons confronter directement l':eqref:`eq_six_nd` au décompte exact des FLOP du framework sur un pas d'entraînement de `gpt(256, act='gelu')` :

<!--en:be97e161-->
`FlopCounterMode` de PyTorch comptabilise les FLOP de chaque opérateur.

<!--en:2f0d4996-->
L'analyse de coût de XLA comptabilise les FLOP du programme compilé sur le CPU.

<!--en:3a148e0d-->
La passe arrière mesurée représente environ le double de la passe avant ($2.0\text{--}2.1\times$), et $6 N D$ (une fois pris en compte la tête de sortie liée et le terme de scores d'attention $12 L T d D$) coïncide avec le décompte exact d'opérateurs à quelques pour cent près.

<!--en:84b18ab8-->
## Une étude miniature de lois d'échelle sur WikiText-103

<!--en:be99b4fa-->
### Cinq tailles de modèle sur trois budgets de données

<!--en:1a4381eb-->
Pour observer concrètement le comportement d'échelle, nous entraînons une grille de **15 modèles** sur WikiText-103 : cinq architectures couvrant $N \in [0.3\textrm{M}, 14\textrm{M}]$ paramètres hors plongements (`(d, L, H)` allant de `(96, 3, 4)` à `(384, 8, 8)`) croisées avec trois budgets de pas $s \in \{500, 1000, 2000\}$ (correspondant à $D \in \{4.10\textrm{M}, 8.19\textrm{M}, 16.38\textrm{M}\}$ octets d'entraînement) :

<!--en:6f3071c2-->
Une fois le corpus chargé, nous entraînons l'ensemble des $5 \times 3 = 15$ configurations `(size, budget)` à l'aide de taux d'apprentissage maximaux mis à l'échelle selon la largeur $\eta = 2 \times 10^{-3} \cdot (256 / d)$ et relevons pour chaque modèle le nombre de paramètres hors plongements `Ns` ainsi que l'entropie croisée de validation `val` :

<!--en:99d9b157-->
### Perte en fonction de la taille du modèle, du budget de données et du calcul

<!--en:544bdad0-->
Traçons l'entropie croisée de validation en fonction des paramètres hors plongements $N$ sur un axe logarithmique pour chaque budget de jetons $D$, ainsi qu'en fonction du calcul total d'entraînement $C = 6 N D$ :

<!--en:32fec6eb-->
Le nouveau tracé de ces mêmes 15 pertes de validation en fonction du calcul total d'entraînement $C = 6 N D$ (accompagné de l'affichage de trois exécutions de budget comparable, $C \approx 2\text{--}3 \times 10^{14}\textrm{ FLOPs}$ à un facteur $2\times$ près) montre comment la taille optimale de modèle à budget de calcul fixé progresse vers le haut à mesure que le budget de FLOP augmente :

<!--en:9c2394cd-->
Deux constats ressortent nettement :

<!--en:800641f1-->
1. Au plus grand budget de jetons ($2{,}000$ pas, $D = 16.4\textrm{M}$ d'octets), la perte de validation décroît presque linéairement avec $\log N$ sur les modèles petits et moyens avant de s'aplatir sur le plus grand modèle ($N = 14.16\textrm{M}$), pour lequel $2{,}000$ pas ($D/N \approx 1.2$ octet par paramètre) manquent cruellement de données au regard de ses $14\textrm{M}$ de paramètres.

<!--en:0d8dc7f6-->
2. Lorsque les 15 exécutions sont reportées en fonction des FLOP totaux d'entraînement $C = 6 N D$, leur enveloppe inférieure dessine la **frontière de calcul optimale au sens de Pareto** : à faible budget de calcul, les petits modèles l'emportent ; à budget plus élevé, les modèles plus grands les dépassent dès qu'ils disposent d'assez de pas.

<!--en:0caaf108-->
## Allocation optimale à budget de calcul fixé (loi de Chinchilla)

<!--en:fa3d0698-->
### La loi paramétrique de Chinchilla

<!--en:dcf8a1fa-->
:citet:`hoffmann2022training` (ainsi que le réajustement proposé par :citet:`Besiroglu.Erdil.Barnett.ea.2024`) modélisent la surface de perte de validation $\mathcal{L}(N, D)$ comme la somme d'un plancher irréductible d'entropie du texte $L_\infty$ et de deux pénalités en loi de puissance en $N$ et en $D$ :

<!--en:0bd0635c-->
### La répartition optimale en calcul ($N^*(C)$ et $D^*(C)$)

<!--en:e67a1825-->
La minimisation de l':eqref:`eq_chinchilla_law` par rapport à $N$ et $D$ sous la contrainte $C = 6 N D$ (en substituant $D = C / (6N)$ et en posant $\partial \mathcal{L} / \partial N = 0$) conduit à des lois de puissance pour la taille optimale du modèle $N^*(C)$ comme pour le budget optimal de jetons $D^*(C)$ :

<!--en:b48111c1-->
où

<!--en:3c95af28-->
![Courbes de niveau de perte de la loi de Chinchilla avec les constantes réajustées de Besiroglu et al. (2024), introduites ci-dessous, en fonction des paramètres et des jetons d'entraînement. Tirets : budgets de calcul égal $C = 6ND$ ; points : modèle optimal en calcul pour chaque budget ; orange : chemin optimal en calcul. Le carré de Chinchilla repose sur l'optimum de son budget et recouvre son point ; Llama 3 8B, entraîné avec un budget proche de celui de Chinchilla, se situe loin du chemin, à un dixième de la taille optimale.](../img/mdl-transformers-chinchilla.svg)

<!--en:fa5e0893-->
Comme $\alpha \approx \beta \approx 0.34\text{--}0.37$, les exposants vérifient $a \approx b \approx 0.5$ : lorsque le calcul d'entraînement $C$ est multiplié par $100\times$, la taille du modèle $N^*$ et le nombre de jetons d'entraînement $D^*$ sont tous deux multipliés par $\sim 10\times$, ce qui maintient approximativement constant le rapport optimal en calcul $D^* / N^* \approx 20$ jetons par paramètre.

<!--en:c3d85ec4-->
Telle n'avait pas été la première réponse apportée à cette question. Deux ans plus tôt, :citet:`kaplan2020scaling` avaient ajusté des lois de puissance de même nature et conclu que l'essentiel de tout budget de calcul supplémentaire devait aller au modèle : $N^* \propto C^{0.73}$, ce qui ne laisse que $D^* \propto C^{0.27}$ pour les données (:numref:`fig_mdl-transformers-kaplan-chinchilla`). Le désaccord entre les deux études tient principalement au programme de taux d'apprentissage. Kaplan et al. utilisaient un programme unique pour toutes les exécutions et relevaient les pertes des petits budgets de jetons sur des points de contrôle intermédiaires où le taux d'apprentissage n'avait pas encore décru. L'entraînement sur moins de jetons paraît alors moins bon qu'il ne l'est réellement, de sorte que les données semblent apporter moins qu'en réalité. Leurs modèles étaient en outre modestes, au plus $1.5\textrm{B}$ de paramètres. Hoffmann et al. ont entraîné des modèles allant jusqu'à $16\textrm{B}$ de paramètres en adaptant le programme cosinusoïdal à la durée de chaque exécution. Notre grille ci-dessus a suivi ce principe, raison pour laquelle chacune de ses 15 exécutions dispose de son propre horizon cosinusoïdal (l'exercice :exref:`ex_scaling-laws-frozen-learning-rate` mesure ce qu'il advient dans le cas contraire).

<!--en:6bd3bd5e-->
![Taille optimale du modèle en fonction du calcul d'entraînement selon les deux exposants publiés, $0.73$ (Kaplan et al.) et $0.5$ (Hoffmann et al.). Les deux droites passent par le même modèle à $10^{18}$ FLOP, et seules leurs pentes proviennent des articles. Un budget $100\times$ supérieur appelle un modèle $29\times$ plus grand selon le premier exposant et $10\times$ plus grand selon le second. Le carré indique Chinchilla.](../img/mdl-transformers-kaplan-chinchilla.svg)

<!--en:d1633d65-->
La fonction `optimum` ci-dessous évalue l':eqref:`eq_chinchilla_optimum` au budget d'entraînement de Chinchilla, $C = 5.76 \times 10^{23}$ FLOP, une première fois avec les constantes publiées par Hoffmann et al. et une seconde fois avec le réajustement de Besiroglu et al. :

<!--en:5168d889-->
### Entraînement au-delà de l'optimum de Chinchilla pour l'inférence

<!--en:e7c562b1-->
Pourquoi Llama 3 8B (:numref:`fig_mdl-transformers-chinchilla`) a-t-il entraîné un modèle de 8B de paramètres sur $15\textrm{T}$ de jetons ($D / N \approx 1{,}875$ jetons par paramètre, soit près de $100\times$ le rapport de Chinchilla) au lieu d'entraîner un modèle optimal au sens de Chinchilla de $70\textrm{B}$ sur $1.4\textrm{T}$ de jetons pour le même budget de préentraînement $C \approx 7 \times 10^{23}$ FLOP ?

<!--en:1fcebce4-->
Parce que Chinchilla minimise **les seuls FLOP de préentraînement $6 N D$**, en ignorant les $2 N D_{\textrm{inf}}$ FLOP d'inférence ainsi que la mémoire du cache KV consommés pour servir le modèle après son déploiement :cite:`Sardana.Portes.Doubov.ea.2024`. Se déplacer le long d'une courbe d'iso-perte $\mathcal{L}(N, D) = \mathcal{L}_{\textrm{target}}$ montre qu'un modèle de 8B sur-entraîné sur $15\textrm{T}$ de jetons atteint une perte proche de celle d'un modèle de $30\textrm{B}\text{--}40\textrm{B}$ alloué selon Chinchilla tout en rendant chaque jeton d'inférence ultérieur $4\text{--}5\times$ moins coûteux à servir :

<!--en:30ac03ff-->
## Résumé

<!--en:ac4cdbb6-->
Un transformeur dense à $L$ couches de largeur $d$ doté de SwiGLU ($d_{\textrm{ff}} \approx \frac{8}{3}d$) comporte **$N \approx 12 L d^2$** paramètres matriciels hors plongements ($4 L d^2$ dans l'attention et $8 L d^2$ dans le FFN) et consomme **$C \approx 6 N D$** FLOP d'entraînement sur $D$ jetons ($2 N D$ en passe avant et $4 N D$ en passe arrière, :eqref:`eq_six_nd`). Selon la **loi d'échelle de Chinchilla** $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ (:eqref:`eq_chinchilla_law`), la minimisation de la perte de validation à budget de préentraînement fixé $C = 6 N D$ fait croître les paramètres et les jetons avec les exposants $a = \beta/(\alpha+\beta) \approx 0.5$ et $b = \alpha/(\alpha+\beta) \approx 0.5$ (:eqref:`eq_chinchilla_optimum`–:eqref:`eq_chinchilla_allocation`), donnant environ $D^* / N^* \approx 20$ jetons par paramètre. La prise en compte du **calcul d'inférence sur le cycle de vie** ($2 N D_{\textrm{inf}}$) et de la latence de service déplace l'optimum de calcul total le long de la courbe d'iso-perte vers des modèles plus compacts $N$ sur-entraînés à hauteur de centaines ou de milliers de jetons par paramètre.

<!--en:2294243a-->
## Exercices

<!--en:517384ad-->
1. **Correction des FLOP des scores d'attention ($1 + T / (6d)$).** L':eqref:`eq_six_nd` omet les produits scores/valeurs d'attention $\mathbf{Q}\mathbf{K}^\top$ et $\mathbf{A}\mathbf{V}$, ainsi que la tête de sortie $\mathbf{H}^{(L)}\mathbf{E}^\top$.
   1. Montrez que dans un modèle à $L$ blocs de largeur $d$ et de fenêtre de longueur $T$, les produits scalaires d'attention en passe avant effectuent $4 L T^2 d$ FLOP par fenêtre ($4 L T d$ FLOP par jeton), et que l'ensemble passe avant + passe arrière des produits scalaires d'attention effectue $12 L T d$ FLOP par jeton (ou $6 L T d$ lorsque la symétrie causale est exploitée par FlashAttention).
   2. Formez le rapport entre $6 L T d$ et $6 N = 72 L d^2$ afin de montrer que l'attention causale ajoute une fraction relative de FLOP égale à $T / (12 d)$ (ou $T / (6 d)$ sans saut des tuiles causales). À quelle longueur de contexte $T^*$ l'attention égale-t-elle les FLOP des projections linéaires de Llama 3 8B ($d = 4096$) ?

<!--en:f84661f4-->
2. **Paramètres totaux et paramètres hors plongements dans la grille d'échelle.** Chaque modèle du balayage à 5 tailles sur WikiText-103 employait un vocabulaire d'octets ($V = 256$), où $V d$ représente au plus environ $7\%$ de $12 L d^2$. Reprenez `census` pour les cinq mêmes architectures `(d, L, H)` si elles utilisaient à la place un vocabulaire BPE de $V = 128{,}256$ jetons (Llama 3). Quelle part des paramètres totaux la table de plongements représenterait-elle dans le plus petit modèle (`d=96, L=3`) par rapport au plus grand (`d=384, L=8`), et pourquoi :citet:`kaplan2020scaling` ajustent-ils leurs lois de puissance en fonction de $N_{\textrm{non-emb}} = 12 L d^2$ plutôt que de $N_{\textrm{total}}$ ?
   :exlabel:`ex_scaling-laws-embedding-count`

<!--en:8e91ef28-->
3. **Horizon de décroissance cosinusoïdale adapté face à un horizon fixe de pas.** Dans l'étude d'échelle à 15 exécutions, chaque budget $s \in \{500, 1000, 2000\}$ suivait son propre programme cosinusoïdal ramenant le taux d'apprentissage à zéro au pas $s$ (adapter le programme à la durée de l'exécution fut la correction cruciale apportée par :citet:`hoffmann2022training` aux résultats publiés par :citet:`kaplan2020scaling`). Réexécutez les trois budgets pour le modèle médian `(192, 4, 6)` en fixant un unique horizon cosinusoïdal `num_steps=2000` dans `LMOptimizer` et en relevant simplement la perte de validation aux pas 500, 1000 et 2000. De combien l'absence de décroissance complète du taux d'apprentissage en $s = 500$ et $s = 1000$ surestime-t-elle la perte des exécutions courtes ?
   :exlabel:`ex_scaling-laws-frozen-learning-rate`

<!--en:a47d04bb-->
4. **Ajustement de la loi de Chinchilla sur la grille de 15 points.** À l'aide de `scipy.optimize.minimize` (ou d'une recherche sur grille suivie de moindres carrés non linéaires), ajustez les paramètres $(L_\infty, A, B, \alpha, \beta)$ de l':eqref:`eq_chinchilla_law` aux 15 points `(N, D, val_loss)` mesurés lors du balayage sur WikiText-103. Quels exposants d'échelle $a = \beta/(\alpha+\beta)$ et $b = \alpha/(\alpha+\beta)$ cette grille de 15 points au niveau de l'octet produit-elle ?
   :exlabel:`ex_scaling-laws-fit-grid`

<!--en:a20fe21b-->
5. **Optimisation du calcul sur le cycle de vie avec une demande d'inférence $D_{\textrm{inf}}$.** Un modèle de taille $N$ entraîné sur $D$ jetons et déployé pour servir $D_{\textrm{inf}}$ jetons d'inférence consomme sur son cycle de vie un total de FLOP égal à $C_{\textrm{tot}}(N, D) = 6 N D + 2 N D_{\textrm{inf}}$.
   1. En appliquant la méthode des multiplicateurs de Lagrange sous la contrainte $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta} = \mathcal{L}_{\textrm{target}}$, montrez qu'au minimum de calcul sur le cycle de vie $(N^*, D^*)$, le rapport marginal vérifie

      $$\frac{\beta B (D^*)^{-\beta}}{\alpha A (N^*)^{-\alpha}} \;=\; \frac{6 N^* D^*}{6 N^* D^* + 2 N^* D_{\textrm{inf}}} \;=\; \frac{1}{1 + \frac{D_{\textrm{inf}}}{3 D^*}}.$$

   2. Vérifiez que pour $D_{\textrm{inf}} = 0$ on retrouve l'équilibre de Chinchilla $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$, puis déterminez numériquement $(N^*, D^*)$ pour $\mathcal{L}_{\textrm{target}} = \mathcal{L}(70\textrm{B}, 1.4\textrm{T})$ lorsque $D_{\textrm{inf}} \in \{10\textrm{T}, 100\textrm{T}, 500\textrm{T}\}$ de jetons.
   :exlabel:`ex_scaling-laws-training-for-inference`

<!--en:ad025382-->
6. **Sauvegarde sélective des activations et règle en $8 N D$.** La sauvegarde sélective des activations par bloc complet ne sauvegarde que l'entrée $\mathbf{X}^{(\ell-1)}$ de chaque bloc lors de la passe avant ($2 N D$ FLOP) et recalcule une fois la passe avant de chaque bloc au cours de la rétropropagation avant d'effectuer les produits matriciels arrière ($4 N D$ FLOP). Montrez que la sauvegarde sélective des activations fait passer la formule du calcul de préentraînement de $C \approx 6 N D$ à $C \approx 8 N D$, et déterminez comment le remplacement de $6$ par $8$ dans l':eqref:`eq_chinchilla_optimum` modifie $N^*(C)$ et $D^*(C)$ à budget de FLOP $C$ fixé.

<!--en:128c43b6-->
[Discussions](https://d2l.discourse.group/t/36780)

<!--en:e771fb7a-->
Lois d'échelle neuronales et entraînement optimal en calcul (Chinchilla)<br>**N ≈ 12Ld² et C ≈ 6ND · grille d'échelle à 15 modèles · courbes IsoFLOP · optimum de Chinchilla · sur-entraînement pour l'inférence**

<!--en:01b31777-->
::: {.slide title="Pourquoi un entraînement à 10²⁵ FLOP doit se planifier avant de démarrer"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:57bce442-->
- Préentraîner un modèle de langage de pointe représente un investissement unique et non répétable mobilisant des milliers de GPU pendant des mois ($3.8 \times 10^{25}\text{ FLOPs}$ pour Llama 3 (405B)).

<!--en:c7f196dd-->
- **La question fondamentale d'allocation :** à budget de calcul d'entraînement fixé $C \approx 6 N D$, comment répartir $C$ entre les paramètres du modèle $N$ et les jetons d'entraînement $D$ pour minimiser la perte de validation $\mathcal{L}(N, D)$ ?

<!--en:6e893d87-->
::: {.slide title="Décompte des paramètres : blocs (12Ld²) et plongements (Vd)"}

<!--en:90b25bbf-->
[Comptabilité des paramètres]{.kicker}

<!--en:4fe3c052-->
Dans un transformeur dense à $L$ blocs de largeur $d$ avec $H_{\text{kv}} = H$ et `SwiGLU` ($d_{\text{ff}} \approx \frac{8}{3}d$), chaque bloc contient $4d^2$ poids d'attention et $8d^2$ poids de FFN :

<!--en:c85e2d1a-->
- **Petit vocabulaire ($V = 256$ octets) :** la table de plongements ne représente que $1.4\%$ du modèle à $4.79\text{M}$ de paramètres ($N_{\text{blocks}} = 12.01\,L d^2$).

<!--en:d5514c9c-->
- **Grand vocabulaire BPE ($V = 50{,}257$ dans GPT-2 Small) :** les tables de plongements et de positions rassemblent $39.4\text{M}$ ($31.6\%$) des $124.4\text{M}$ de paramètres, tandis que les 12 blocs en contiennent $85.0\text{M}$ ($12.02\,L d^2$).

<!--en:fd08bfb3-->
::: {.slide title="Implémenter le décompte des paramètres"}

<!--en:90b25bbf-2-->
[Comptabilité des paramètres]{.kicker}

<!--en:445b2c32-->
::: {.slide title="Pourquoi l'entraînement coûte six FLOP par paramètre et par jeton"}

<!--en:65fdc80c-->
[La loi C ≈ 6ND]{.kicker}

<!--en:4998f802-->
- Pour chaque projection linéaire $\mathbf{Y} = \mathbf{X}\mathbf{W}$ à $P = d_{\text{in}} d_{\text{out}}$ paramètres sur $D$ jetons :
  $$C \approx \underbrace{2 N D}_{\text{forward}} + \underbrace{4 N D}_{\text{backward}} = 6 N D$$

<!--en:3f5f8bbe-->
- **Passe avant ($2P$ FLOP/jeton) :** $\mathbf{Y} = \mathbf{X}\mathbf{W}$.

<!--en:d3bf5a09-->
- **Passe arrière ($4P$ FLOP/jeton) :** gradient d'activation $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ ($2P$) + gradient des poids $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ($2P$).

<!--en:80ec9019-->
::: {.slide title="Prise en compte des produits scalaires des scores d'attention"}

<!--en:547e34fe-->
[Le terme de FLOP d'attention]{.kicker}

<!--en:b0e8eced-->
- Dans chaque bloc, l'attention calcule aussi $\mathbf{Q}\mathbf{K}^\top$ et $\mathbf{A}\mathbf{V}$ ($4Td$ FLOP avant/jeton contre $24d^2$ FLOP de projections linéaires/jeton), soit une correction relative de $T / (6d)$ (ou $T / (12d)$ en omettant les tuiles causales masquées).

<!--en:8416a8ec-->
- **Contexte court ($T \ll 6d$) :** seulement $\approx +8\%$ dans le GPT au niveau de l'octet ($T = 128, d = 256$).

<!--en:5e7f7910-->
- **Croisement à long contexte ($T \ge 6d$) :** égale les FLOP de projection en $T = 6d = 24{,}576$ jetons dans Llama 3 8B ($d = 4{,}096$).

<!--en:04d9fdad-->
::: {.slide title="Vérifier C ≈ 6ND face aux compteurs matériels exacts" only="pytorch"}

<!--en:f795cc80-->
[Audit empirique des FLOP]{.kicker}

<!--en:6eebfcbf-->
La mesure d'un pas complet avant + arrière de `gpt(256, act='gelu')` sur un lot $(64, 128)$ ($D_{\text{step}} = 8{,}192$ jetons) avec `FlopCounterMode` confirme le calcul analytique :

<!--en:447e8b6d-->
Le compte exact de FLOP de multiplications matricielles s'établit à **$1.082 \times 6 N D$**, coïncidant avec $1 + \frac{4 L T d}{2 N} = 1.082$ à trois décimales près, et le rapport arrière/avant vaut **$\mathbf{2.00}$** ($4 N D$ contre $2 N D$).

<!--en:1bfbea00-->
::: {.slide title="Vérifier C ≈ 6ND face aux compteurs matériels exacts" only="jax"}

<!--en:f795cc80-2-->
[Audit empirique des FLOP]{.kicker}

<!--en:83d14f1a-->
La mesure d'un pas complet avant + arrière de `gpt(256, act='gelu')` sur un lot $(64, 128)$ ($D_{\text{step}} = 8{,}192$ jetons) via `cost_analysis()` HLO du pas compilé confirme le calcul analytique :

<!--en:518ebe35-->
L'analyse de coût HLO indique **$1.116 \times 6 N D$** et un rapport arrière/avant de **$2.06$**, quelques pour cent au-dessus de la prédiction matricielle $1 + \frac{4 L T d}{2 N} = 1.082$ et du rapport $2$ ($4 N D$ contre $2 N D$).

<!--en:25750c16-->
::: {.slide title="Une étude empirique d'échelle à 15 modèles sur WikiText-103"}

<!--en:e531ac0c-->
[Conception de la grille d'échelle]{.kicker}

<!--en:43d4b08f-->
Pour observer directement les lois d'échelle neuronales, entraînement d'une grille $5 \times 3$ de **15 GPT au niveau de l'octet** couvrant une plage d'un facteur $43\times$ en paramètres hors plongements $N$ et trois budgets de données $D$ :

<!--en:7e8a068b-->
| Axe expérimental | Valeurs dans la grille de 15 exécutions | Portée et objectif |

<!--en:bdfc8c0d-->
| **5 tailles d'architecture `(d, L, H)`** | `(96, 3, 4)`, `(128, 3, 4)`, `(192, 4, 6)`, `(256, 6, 8)`, `(384, 8, 8)` | $N \in [0.33\text{M},\; 14.16\text{M}]$ paramètres hors plongements (étendue $43\times$) |

<!--en:b44b3ffd-->
| **3 budgets de pas ($s$ pas)** | $500$, $1{,}000$, $2{,}000$ pas ($8{,}192$ octets/pas) | $D \in \{4.1\text{M},\; 8.2\text{M},\; 16.4\text{M}\}$ d'octets ($\le 6\%$ du corpus de $270\text{M}$) |

<!--en:0844045d-->
| **Taux d'apprentissage crête mis à l'échelle** | $\eta_{\max}(d) = 2 \times 10^{-3} \cdot (256 / d)$ | Le taux optimal d'AdamW varie en raison inverse de la largeur $d$ |

<!--en:d94ec85a-->
| **Horizon cosinusoïdal adapté** | Échauffement $\max(100, s/10)$, décroissance cosinusoïdale jusqu'à $0$ au pas $s$ | Chaque exécution est évaluée au terme de son propre programme recuit |

<!--en:c95a1b47-->
::: {.slide title="Piège : un horizon fixe fausse les exposants d'échelle"}

<!--en:80b628f4-->
[Piège méthodologique expérimental]{.kicker}

<!--en:2db1feaa-->
- **Correction apportée par Hoffmann et al. (2022) à Kaplan et al. (2020) :** dans un unique programme cosinusoïdal de $2{,}000$ pas, le taux d'apprentissage au pas $500$ est encore proche de son pic ($\eta_{500} \approx 0.9\,\eta_{\max}$).

<!--en:46964393-->
- **Biais systématique sur les petits budgets :** relever des points de contrôle intermédiaires d'un programme non recuit gonfle artificiellement la perte des exécutions courtes, faisant paraître des jetons supplémentaires $D$ moins utiles que des paramètres supplémentaires $N$.

<!--en:9b405c36-->
::: {.slide title="Résultats de la grille : rendements décroissants en N seul"}

<!--en:3819a9f6-->
[Surface d'échelle empirique]{.kicker}

<!--en:96a546c8-->
- **Augmenter $N$ à budget de jetons $D$ fixé :** tripler la taille du modèle de $0.59\text{M} \to 1.77\text{M}$ abaisse la perte de $0.05\text{--}0.09\text{ nats}$, tandis que tripler de $4.72\text{M} \to 14.16\text{M}$ ne fait gagner que $0.02\text{--}0.04\text{ nats}$ car $500\text{--}2{,}000$ pas sous-alimentent en données le modèle de $14.16\text{M}$.

<!--en:c6ff6572-->
- **Augmenter $D$ à taille $N$ fixée :** quadrupler les jetons ($4.1\text{M} \to 16.4\text{M}$) abaisse la perte de validation de **$0.20\text{--}0.27\text{ nats}$** pour toutes les tailles de modèle.

<!--en:dc0bfcc0-->
::: {.slide title="Arbitrage IsoFLOP : des modèles plus petits entraînés plus longtemps gagnent"}

<!--en:cc89a756-->
[La frontière de calcul de Pareto]{.kicker}

<!--en:4a2a1b2c-->
- **Tracé des 15 exécutions en fonction des FLOP totaux $C = 6 N D$ :** là où les courbes de différentes tailles se recouvrent en calcul $C$, le **modèle plus petit entraîné sur davantage de jetons** obtient systématiquement une perte de validation plus basse.

<!--en:e41fb840-->
- **Comparaison IsoFLOP concrète :**
  - $N = 14.16\text{M}$ sur $D = 4.1\text{M}$ ($C = 3.5 \times 10^{14}$) : **$1.42\text{ nats}$**
  - $N = 4.72\text{M}$ sur $D = 8.2\text{M}$ ($C = 2.3 \times 10^{14}$) : **$1.34\text{ nats}$**
  - $N = 1.77\text{M}$ sur $D = 16.4\text{M}$ ($C = 1.7 \times 10^{14}$) : **$1.29\text{ nats}$** (perte minimale pour *la moitié* des FLOP).

<!--en:aa7ee6b2-->
::: {.slide title="La loi d'échelle paramétrique de Chinchilla"}

<!--en:ad7f80de-->
[Surface paramétrique de perte]{.kicker}

<!--en:87174072-->
- Hoffmann et al. (2022) décomposent la perte de validation $\mathcal{L}(N, D)$ en trois termes additifs :
  $$\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

<!--en:d00ebf57-->
- **Plancher d'entropie ($L_\infty \approx 1.7\text{--}1.8$) :** entropie irréductible du langage naturel.

<!--en:c0b133b6-->
- **Capacité du modèle ($A / N^\alpha$) et échantillon de données ($B / D^\beta$) :** pénalités en loi de puissance avec $\alpha \approx 0.35, \beta \approx 0.37$.

<!--en:65d4d0d7-->
::: {.slide title="Établir la répartition optimale en calcul N*(C) et D*(C)"}

<!--en:96ee8bde-->
[Optimisation sous contrainte]{.kicker}

<!--en:6a370cef-->
Pour minimiser $\mathcal{L}(N, D)$ sous un budget de calcul fixé $C = 6 N D$, substituer $D = C / (6N)$ dans $\mathcal{L}(N, C/(6N))$ et annuler la dérivée par rapport à $N$ :

<!--en:73fcc85d-->
- **Égalisation des rendements marginaux ($\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$) :** à l'optimum de calcul, la pénalité de modèle fini et la pénalité de données finies décroissent à des rythmes proportionnels :
  $$N^*(C) = G\left(\frac{C}{6}\right)^a, \qquad D^*(C) = G^{-1}\left(\frac{C}{6}\right)^b$$
  où $a = \frac{\beta}{\alpha + \beta}$, $b = \frac{\alpha}{\alpha + \beta}$ et $G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$.

<!--en:293c5ae9-->
- **Mise à l'échelle symétrique ($a \approx b \approx 0.5$) :** comme $\alpha \approx \beta$, multiplier le calcul $C$ par $100\times$ multiplie **à la fois $N^*$ et $D^*$ par $\sim 10\times$**.

<!--en:837229fa-->
::: {.slide title="Courbes IsoFLOP et chemin optimal en calcul"}

<!--en:9914b045-->
[Intuition géométrique]{.kicker}

<!--en:8e4846b4-->
- **Droites de budget IsoFLOP (tirets, pente $-1$ en axes log-log) :** droites de calcul d'entraînement constant $C = 6 N D$.

<!--en:8c24a580-->
- **Crête optimale en calcul (droite orange, pente $\approx +1$) :** relie les points de tangence $(N^*(C), D^*(C))$ où chaque droite de budget effleure la courbe d'iso-perte la plus basse possible.

<!--en:a3700fa1-->
- **Règle des 20 jetons par paramètre :** le long du chemin orange, $D^* / N^* \approx 20$ jetons par paramètre (`Chinchilla` 70B sur $1.4\text{T}$ de jetons).

<!--en:bc13df1d-->
::: {.slide title="Courbes IsoFLOP et chemin optimal en calcul (suite)"}

<!--en:9914b045-2-->
[Intuition géométrique]{.kicker}

<!--en:6c12c439-->
Évaluation de l'optimum explicite $N^*(C), D^*(C)$ pour deux ajustements publiés au budget de Chinchilla $C = 5.76 \times 10^{23}$ FLOP :

<!--en:9569ad11-->
::: {.slide title="Réconcilier Kaplan (2020) et Chinchilla (2022)"}

<!--en:13b166b0-->
[Pourquoi les exposants ont changé]{.kicker}

<!--en:f3ded24d-->
- **Kaplan et al. (2020) :** ont obtenu $N^* \propto C^{0.73}, D^* \propto C^{0.27}$ en lisant les pertes intermédiaires de programmes de taux d'apprentissage non recuits et en omettant les paramètres de plongement $V d$.

<!--en:019278e0-->
- **Chinchilla (2022) et réplications :** adapter l'horizon de décroissance cosinusoïdale à chaque budget $s$ et comptabiliser le total des paramètres et des FLOP donne $N^* \propto C^{0.50}, D^* \propto C^{0.50}$ ($D^* / N^* \approx 20$).

<!--en:d0c703e0-->
::: {.slide title="Pourquoi les modèles déployés dépassent largement le rapport de Chinchilla"}

<!--en:acef1204-->
[Mise à l'échelle orientée inférence]{.kicker}

<!--en:b34a3f48-->
Examiner où se situent les modèles récents à poids ouverts par rapport à leur optimum de préentraînement de Chinchilla :

<!--en:4f730c05-->
- **Chinchilla n'optimise que le coût de préentraînement ($6 N D$) :** il attribue un **coût nul** aux FLOP d'inférence ($2 N$ par jeton généré) et à la VRAM consacrée au service après publication.

<!--en:f49b6d65-->
- **Courbes d'iso-perte plates près de l'optimum :** entraîner `Llama 3 8B` sur $15\text{T}$ de jetons ($1{,}875\text{ tokens/param}$, soit $0.10\times$ la taille optimale de Chinchilla pour ce budget) ne coûte que $+0.054\text{ nats}$ face à un modèle optimal d'environ $\sim 80\text{B}$ tout en rendant **chaque jeton d'inférence $\sim 10\times$ moins coûteux** à générer.

<!--en:8f110e0c-->
::: {.slide title="Calcul sur tout le cycle de vie : équilibrer préentraînement et service"}

<!--en:ffcf5006-->
[Coût total de possession]{.kicker}

<!--en:dc1a06a2-->
- Le calcul total sur le cycle de vie pour $D$ jetons d'entraînement et $D_{\text{inf}}$ jetons générés en inférence vaut :
  $$C_{\mathrm{lifetime}}(N, D) = 6 N D + 2 N D_{\mathrm{inf}}$$

<!--en:f82da7cc-->
- **Seuil d'amortissement de Llama 3 8B ($D = 15\text{T}$) face à un modèle Chinchilla 34B de même perte :** le surcoût initial de $5.9 \times 10^{23}$ FLOP d'entraînement économise $5.2 \times 10^{10}\text{ FLOPs}$ par jeton généré, s'amortissant dès **$D_{\text{inf}} \approx 11.3\text{T}$ de jetons d'inférence**.

<!--en:3fd13d7a-->
::: {.slide title="Vérification des acquis : comptabilité des FLOP et allocation de budget"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:025f4585-->
Vérifier la maîtrise des lois d'échelle à l'aide de trois calculs :

<!--en:684dcdda-->
1. **Calcul de GPT-2 Small et correction d'attention :** GPT-2 Small possède $N = 124\text{M}$ de paramètres au total ($d = 768$) et a été entraîné sur environ $D = 10\text{B}$ de jetons à la longueur de contexte $T = 1{,}024$. Estimer ses FLOP d'entraînement en $6ND$ ainsi que la correction relative des scores d'attention $T / (6d)$.

<!--en:26099519-->
2. **Expansion d'un facteur 100× du budget de calcul :** si un laboratoire multiplie par $100\times$ son budget de calcul de préentraînement $C$ (de $10^{23}$ à $10^{25}\text{ FLOPs}$), par quels facteurs doit-il multiplier les paramètres du modèle $N^*$ et les jetons d'entraînement $D^*$ pour rester sur le chemin optimal de Chinchilla ($a \approx b \approx 0.5$) ?

<!--en:86abd34e-->
3. **Sauvegarde sélective des activations ($8ND$) :** la sauvegarde sélective des activations par bloc complet recalcule une fois la passe avant ($2ND$) lors de la rétropropagation ($4ND$). Comment cela modifie-t-il la formule du coût d'entraînement par jeton ?

<!--en:557b98b6-->
**Réponses :**

<!--en:8f73aac5-->
1. **$C \approx 6 \times (1.24 \times 10^8) \times 10^{10} \approx \mathbf{7.4 \times 10^{18}\text{ FLOPs}}$**, et le terme d'attention ajoute $T / (6d) = 1024 / (6 \times 768) \approx \mathbf{22.2\%}$ au-dessus des projections linéaires.

<!--en:59176b1f-->
2. $N^*$ et $D^*$ sont tous deux multipliés par **$100^{0.5} = \mathbf{10\times}$**, laissant invariant le rapport $D^* / N^* \approx 20$ jetons par paramètre.

<!--en:055a1c49-->
3. Le calcul total d'entraînement augmente de $33\%$, passant de $C \approx 6 N D$ à **$C \approx (2 + 2 + 4) N D = \mathbf{8 N D}$**, en échange d'une mémoire d'activations en $O(1)$ par couche.

<!--en:e3222d32-->
::: {.slide title="Résumé : lois d'échelle des paramètres, des FLOP et de Chinchilla"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:8702d295-->
| Loi / grandeur | Formule | Signification pratique et règle empirique |

<!--en:e6dac5e6-->
| **Paramètres hors plongements** | $N \approx 12 L d^2$ ($4 L d^2$ attn $+ 8 L d^2$ FFN) | Exact à $<1\%$ près pour les modèles denses ; ajouter $V d$ pour les plongements liés |

<!--en:a9c049c2-->
| **FLOP d'entraînement** | $C \approx 6 N D \cdot \bigl(1 + \frac{T}{6d}\bigr)$ | $2ND$ avant $+ 4ND$ arrière ; l'attention ne domine que lorsque $T \gtrsim 6d$ |

<!--en:9d4de3d2-->
| **Surface de perte de Chinchilla** | $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ | Décomposition additive entre plancher d'entropie, erreur de capacité et erreur de données |

<!--en:02db57ea-->
| **Répartition optimale en calcul** | $N^*(C) \propto C^{\frac{\beta}{\alpha+\beta}} \approx C^{0.5},\; D^*(C) \propto C^{0.5}$ | Faire croître $N$ et $D$ pareillement avec $\sqrt{C}$ ; maintenir $D^* / N^* \approx 20\text{ tokens/param}$ |

<!--en:93494dbf-->
| **Décalage optimal pour l'inférence** | Minimiser $6 N D + 2 N D_{\text{inf}}$ sur $\mathcal{L}(N,D)=\mathcal{L}_0$ | Entraîner des modèles plus compacts jusqu'à $200\text{--}2{,}000\text{ tokens/param}$ pour réduire le coût de service |
