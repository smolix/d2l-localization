<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:45df84d7-->
Cette section relie l'algèbre linéaire développée dans ce chapitre à l'analyse numérique, à la théorie des matrices aléatoires et aux applications en apprentissage profond, avant de proposer une sélection d'ouvrages et de cours couvrant la matière fondamentale du chapitre. Si vous vous intéressez avant tout à l'apprentissage profond, commencez par les projections aléatoires, les solveurs itératifs, les matrices aléatoires et la profondeur entraînable, ainsi que l'esquisse matricielle, puis passez directement aux deux dernières rubriques consacrées au bas rang dans l'attention et aux optimiseurs en norme spectrale. Aucune autre partie du livre ne dépend de cette section.

<!--en:699aefbb-->
## Géométrie et applications linéaires

<!--en:73d04265-->
### Autres produits scalaires : les méthodes à noyaux

<!--en:82d3bfd8-->
La règle de la moyenne la plus proche de la :numref:`subsec_mdl-nearest-mean` classe une image de test en la comparant aux moyennes de deux classes au moyen d'un unique produit scalaire, ce qui contraint la frontière de décision à être un hyperplan plat. Cette simplicité échoue dès qu'une classe est incurvée ou scindée en plusieurs groupes, comme lorsqu'il s'agit de distinguer des t-shirts et des chemises. Les méthodes à noyaux conservent exactement la même règle géométrique et ne changent que le produit scalaire : nous remplaçons $\mathbf{x}\cdot\mathbf{x}_i$ par une fonction de similarité $k(\mathbf{x},\mathbf{x}_i)$ correspondant à un véritable produit scalaire dans un autre espace de caractéristiques, éventuellement de dimension infinie. La moyenne de classe devient une moyenne dans cet espace caché, chaque exemple d'entraînement vote avec le poids $k(\mathbf{x},\mathbf{x}_i)$, et la frontière obtenue peut s'incurver librement dans l'espace d'entrée initial. Demander quels points d'entraînement ont réellement besoin d'un poids non nul conduit directement aux machines à vecteurs de support. :citet:`Scholkopf.Smola.2002` ouvrent leur ouvrage par ce classifieur précis et bâtissent toute la théorie des méthodes à noyaux à partir de lui.

<!--en:d94e6320-->
### Projections aléatoires

<!--en:ce2bf907-->
Dans la :numref:`sec_mdl-geometry-linear-algebraic-ops`, nous avons constaté que des directions tirées au hasard dans un espace de grande dimension $\mathbb{R}^d$ sont presque orthogonales deux à deux. De façon surprenante, cette particularité géométrique permet de réduire la dimension d'un jeu de données sans même regarder les données. Le lemme de Johnson-Lindenstrauss :cite:`Johnson.Lindenstrauss.1984` garantit que, pour toute famille de $n$ points, la multiplication par une matrice aléatoire gaussienne convenablement mise à l'échelle vers un espace de dimension $k$ de l'ordre de $\varepsilon^{-2}\log n$ préserve l'ensemble des $\binom{n}{2}$ distances mutuelles à un facteur $1\pm\varepsilon$ près, avec grande probabilité. Contrairement à l'analyse en composantes principales (:numref:`subsec_mdl-pca`), une projection aléatoire est totalement indépendante des données, et sa dimension cible $k$ ne dépend même pas de la dimension ambiante $d$. L'astuce est donc d'autant plus avantageuse que $d$ est très supérieur à $\varepsilon^{-2}\log n$. :citet:`Dasgupta.Gupta.2003` en donnent une démonstration remarquablement courte accompagnée de constantes explicites ; de son côté, :citet:`Vershynin.2018` replace ce lemme dans le cadre plus général de la concentration des vecteurs aléatoires.

<!--en:ae60100d-->
### Résolution de systèmes linéaires à grande échelle

<!--en:2b99d2ca-->
Dans la :numref:`subsec_mdl-numerical-issues`, nous avons résolu des systèmes linéaires par factorisation LU et relevé que l'inverse d'une grande matrice creuse est généralement pleine. Pourquoi l'élimination de Gauss avec pivot partiel fonctionne-t-elle avec une telle fiabilité en arithmétique à virgule flottante, alors même qu'il existe des matrices pathologiques dans le pire des cas ? :citet:`Trefethen.Bau.1997` donnent une explication éclairante de cet écart entre stabilité dans le pire cas et stabilité en pratique, et :citet:`Higham.2002` fournit l'analyse de référence des erreurs d'arrondi.

<!--en:aaacf8de-->
À grande échelle, les solveurs creux ne forment jamais $\mathbf{A}^{-1}$ et évitent même souvent de construire des facteurs LU pleins. Les méthodes directes creuses réordonnent soigneusement les inconnues afin que l'élimination introduise aussi peu de nouveaux coefficients non nuls que possible. Les méthodes itératives vont plus loin encore et n'accèdent à la matrice qu'à travers des produits matrice-vecteur $\mathbf{A}\mathbf{x}$, tout comme la méthode de la puissance itérée (:numref:`subsec_mdl-power-iteration`). Lorsque $\mathbf{A}$ est symétrique définie positive, la méthode du gradient conjugué introduite par :citet:`Hestenes.Stiefel.1952` réduit l'erreur après $k$ étapes d'au moins un facteur $2\bigl((\sqrt\kappa-1)/(\sqrt\kappa+1)\bigr)^k$ pour la norme induite par $\mathbf{A}$, où $\kappa$ est le nombre de conditionnement défini à la :numref:`subsec_mdl-condition-number`. :citet:`Golub.Van-Loan.1996` traitent en détail le gradient conjugué et les méthodes apparentées.

<!--en:e7fb8fcf-->
### Ordre de contraction et décompositions tensorielles

<!--en:f7838f1a-->
La notation `einsum` de la :numref:`subsec_mdl-einsum` spécifie le résultat mathématique de la contraction de plusieurs tenseurs, mais laisse ouvert l'ordre dans lequel les contractions deux à deux sont effectuées. Or ce choix peut changer radicalement le coût : pour des matrices $n\times n$, le calcul de $(\mathbf{A}\mathbf{B})\mathbf{x}$ demande environ $n^3$ multiplications, tandis que $\mathbf{A}(\mathbf{B}\mathbf{x})$ n'en demande que $2n^2$. Lorsque de nombreux facteurs interviennent, trouver l'ordre le moins coûteux devient un problème de recherche sur les parenthésages, qu'automatisent `np.einsum(..., optimize=True)` et le paquet `opt_einsum` :cite:`Smith.Gray.2018`.

<!--en:efaab0e0-->
L'idée d'approximation de bas rang s'étend également au-delà des matrices aux tenseurs d'ordre supérieur, mais avec une réserve de taille. Un tenseur d'ordre trois peut s'écrire comme somme de produits dyadiques de rang un $\mathbf{a}_i\otimes\mathbf{b}_i\otimes\mathbf{c}_i$ (la décomposition CP), comme un petit tenseur cœur multiplié par une matrice de facteurs le long de chaque mode (la décomposition de Tucker), ou encore comme une chaîne de cœurs d'ordre trois (le train de tenseurs introduit par :citet:`Oseledets.2011`). Malheureusement, aucun résultat aussi net que le théorème d'Eckart-Young n'est vrai en général pour les tenseurs : déterminer le rang CP est NP-difficile, et la meilleure approximation d'un rang CP donné peut même ne pas exister. L'article de synthèse publié par :citet:`Kolda.Bader.2009` demeure la référence classique sur les décompositions CP et de Tucker ainsi que sur leurs algorithmes.

<!--en:058d0ee7-->
## Valeurs propres et spectres

<!--en:e07275d5-->
### Calcul des valeurs propres en pratique

<!--en:192071c2-->
Il n'existe aucune formule par radicaux donnant les racines d'un polynôme général de degré supérieur ou égal à cinq ; tout solveur spectral utilisé en pratique procède donc par itérations. Pis encore, aucune bibliothèque de production ne forme le polynôme caractéristique de la :numref:`subsec_mdl-finding-eigenvalues`, car les racines d'un polynôme peuvent être extraordinairement sensibles à d'infimes erreurs d'arrondi sur ses coefficients. À la place, `eig` commence par appliquer des transformations orthogonales de similitude pour réduire la matrice à la forme de Hessenberg (nulle partout sous la première sous-diagonale), ce qui coûte $O(n^3)$ opérations. Elle exécute ensuite l'algorithme QR avec décalage : factoriser $\mathbf{H}-\mu\mathbf{I}=\mathbf{Q}\mathbf{R}$, former $\mathbf{R}\mathbf{Q}+\mu\mathbf{I}$, et recommencer. Chaque étape étant une similitude, les valeurs propres ne changent jamais, tandis que les éléments sous-diagonaux tendent vers zéro et que la diagonale dévoile le spectre (les paires de valeurs propres complexes conjuguées d'une matrice réelle se stabilisent sous forme de blocs diagonaux $2\times 2$). Pour les matrices symétriques, la forme de Hessenberg est tridiagonale, et `eigh` exploite cette structure pour accélérer considérablement le calcul. :citet:`Trefethen.Bau.1997` établissent proprement l'algorithme QR à partir de la méthode de la puissance itérée sur des sous-espaces, et :citet:`Golub.Van-Loan.1996` en exposent les détails d'implémentation industrielle.

<!--en:60662639-->
### Pseudospectres et théorème matriciel de Kreiss

<!--en:4f407776-->
Dans la :numref:`subsec_mdl-pseudospectra`, nous avons vu que, pour une matrice non normale, des valeurs propres situées à l'intérieur du disque unité n'empêchent pas une forte croissance transitoire de $\|\mathbf{A}^k\|_2$. Le théorème matriciel de Kreiss traduit l'intuition visuelle des pseudospectres en un encadrement quantitatif. En définissant la constante de Kreiss par $K(\mathbf{A})=\sup_{|z|>1}(|z|-1)\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2$, le théorème encadre la norme maximale des puissances de toute matrice $n\times n$ : $K(\mathbf{A})\le\sup_k\|\mathbf{A}^k\|_2\le e\,n\,K(\mathbf{A})$. Vous pouvez démontrer la borne inférieure dans un exercice de la :numref:`sec_mdl-spectra-in-practice` ; la borne supérieure garantit qu'une matrice dont les pseudospectres épousent étroitement le disque unité ne peut pas connaître de croissance transitoire non bornée. :citet:`Trefethen.Embree.2005` développent cette théorie en profondeur, y compris son application classique aux écoulements fluides qui basculent vers la turbulence alors même que toutes les valeurs propres linéarisées sont strictement stables.

<!--en:9172f9f3-->
### Temps de mélange et trou spectral

<!--en:5fbf65b9-->
Dans la chaîne de Markov à deux pages de la :numref:`sec_mdl-eigendecompositions`, la distance à la loi stationnaire est divisée par 4 à chaque clic car la seconde valeur propre vaut $1/4$. De combien d'étapes une chaîne de Markov générale a-t-elle besoin pour se mélanger ? Pour une chaîne réversible, notons $\lambda_\star$ le plus grand module parmi toutes les valeurs propres distinctes de $1$. Le nombre d'étapes nécessaires pour s'approcher à une distance en variation totale $\varepsilon$ de la loi stationnaire est encadré, inférieurement et supérieurement, par des multiples de $1/(1-\lambda_\star)$, où les constantes dépendent de $\varepsilon$ et de la plus petite probabilité stationnaire. Pour une chaîne paresseuse (c'est-à-dire une chaîne qui reste dans son état courant avec probabilité d'au moins $1/2$), toutes les valeurs propres sont positives ou nulles, de sorte que $\lambda_\star$ n'est autre que la deuxième valeur propre $\lambda_2$. L'inégalité de Cheeger relie alors des deux côtés le trou spectral $1-\lambda_2$ à la *conductance* de la chaîne, soit le plus petit flux de probabilité quittant un sous-ensemble rapporté à sa masse stationnaire. Autrement dit, vous pouvez lire directement la vitesse de convergence sur les goulets d'étranglement du graphe. :citet:`Levin.Peres.2017` exposent cette théorie avec une grande clarté, aux côtés des résultats de convergence repris à :citet:`Horn.Johnson.2012` dans la :numref:`subsec_mdl-pagerank`.

<!--en:5b7bc8fd-->
### Matrices aléatoires et profondeur entraînable

<!--en:8132756a-->
Dans la :numref:`subsec_mdl-jacobian-products`, nous avons constaté que les rayons spectraux des jacobiennes individuelles de chaque couche ne gouvernent pas le comportement d'un long produit de jacobiennes. Qu'est-ce qui détermine alors si un réseau très profond peut être entraîné dès son initialisation ? :citet:`Saxe.McClelland.Ganguli.2014` résolvent exactement la dynamique d'apprentissage des réseaux linéaires profonds et montrent que des poids initiaux orthogonaux maintiennent le temps d'entraînement indépendant de la profondeur, tandis que des poids gaussiens mis à l'échelle ralentissent l'apprentissage à mesure que la profondeur augmente. Étendant l'analyse aux réseaux non linéaires, :citet:`Pennington.Schoenholz.Ganguli.2017` font appel aux probabilités libres pour calculer la distribution complète des valeurs singulières de la jacobienne entrée-sortie. Ils montrent que l'*isométrie dynamique*, le régime dans lequel toutes les valeurs singulières se concentrent étroitement autour de $1$, peut être atteinte avec des poids orthogonaux et des activations $\tanh$, mais non avec ReLU, et que les réseaux initialisés dans ce régime s'entraînent nettement plus vite à grande profondeur.

<!--en:71964f0e-->
### Spectres des poids entraînés

<!--en:529080ae-->
La loi de Marchenko-Pastur de la :numref:`subsec_mdl-sample-covariance-mp` décrit le spectre des valeurs singulières d'une matrice de pur bruit indépendant, ce à quoi ressemblent les matrices de poids d'un réseau fraîchement initialisé. :citet:`Martin.Mahoney.2021` comparent les spectres des poids de réseaux de neurones entraînés à cette référence issue des matrices aléatoires et observent que l'entraînement fait émerger à la fois des valeurs aberrantes détachées et une queue lourde en loi de puissance. Ils interprètent l'exposant de queue comme la signature d'une autorégularisation implicite. Bien que cet écart par rapport à la loi de Marchenko-Pastur s'observe systématiquement sur de nombreuses architectures, utiliser l'exposant de queue pour classer la qualité de modèles sans les évaluer sur des données de test demeure une corrélation empirique plutôt qu'un théorème démontré.

<!--en:ca1c595c-->
## Le bas rang au-delà de la SVD tronquée

<!--en:74a64460-->
### Complétion de matrices et norme nucléaire

<!--en:89c3f7a7-->
Dans une matrice de notes de films, seuls quelques pour cent des éléments sont observés, alors que le théorème d'Eckart-Young (:numref:`subsec_mdl-eckart-young`) suppose toute la matrice connue au départ. La complétion de matrices comble ce fossé en minimisant la *norme nucléaire* $\|\mathbf{Z}\|_*=\sum_i\sigma_i$, qui joue le rôle de substitut convexe du rang matriciel tout comme la norme $\ell_1$ sert de substitut à la parcimonie d'un vecteur, sous la contrainte de coïncider avec tous les éléments observés. :citet:`Candes.Recht.2009` démontrent que ce problème d'optimisation convexe reconstitue exactement une matrice sous-jacente de bas rang, avec grande probabilité, à partir d'un nombre d'entrées observées aléatoirement bien inférieur à $n^2$, pourvu que ses vecteurs singuliers soient répartis sur l'ensemble des coordonnées plutôt que concentrés sur quelques pics. L'algorithme Soft-Impute :cite:`Mazumder.Hastie.Tibshirani.2010` résout la version pénalisée de ce problème en alternant une étape de remplissage et un seuillage doux des valeurs singulières.

<!--en:b8f801e1-->
### Décompositions CUR et esquisse matricielle

<!--en:a57c7e9f-->
Bien que la SVD tronquée soit optimale au sens de l'erreur d'approximation, ses vecteurs singuliers mélangent toutes les lignes et toutes les colonnes, ce qui les rend difficiles à interpréter, et le calcul de la SVD complète d'une matrice $m\times n$ coûte $O(mn\min(m,n))$ opérations. Une décomposition CUR construit au contraire une approximation à partir de vraies colonnes $\mathbf{C}$ et de vraies lignes $\mathbf{R}$ de la matrice de données, reliées par une petite matrice cœur $\mathbf{U}$. Dans la :numref:`subsec_mdl-eckart-young`, nous avons vu que la stratégie naïve consistant à retenir les colonnes de plus grande norme s'incline lourdement devant la SVD tronquée. :citet:`Mahoney.Drineas.2009` montrent comment corriger ce défaut : échantillonner colonnes et lignes selon leurs *scores de levier* (leverage scores), c'est-à-dire le carré de la norme de leurs projections sur les premiers vecteurs singuliers, permet d'approcher l'erreur d'Eckart-Young à un petit facteur constant près avec grande probabilité.

<!--en:b110febd-->
Plus généralement, l'algorithme aléatoire d'approximation de l'image présenté à la :numref:`subsec_mdl-spectrum-control` :cite:`Halko.Martinsson.Tropp.2011` constitue un exemple d'*esquisse matricielle* (sketching) : multiplier une grande matrice par une matrice aléatoire fine, puis résoudre le problème sur l'esquisse beaucoup plus petite ainsi obtenue. :citet:`Woodruff.2014` passe en revue la façon dont cette même idée accélère les moindres carrés et la régression, en renvoyant une solution à un facteur $1+\varepsilon$ de l'optimum à partir d'une esquisse comptant bien moins de lignes que le jeu de données initial.

<!--en:660c6dd9-->
### Variantes d'adaptateurs

<!--en:7c0a009a-->
LoRA (:numref:`subsec_mdl-low-rank-updates`) initialise sa mise à jour de bas rang $\mathbf{B}\mathbf{A}$ avec $\mathbf{B}=\mathbf{0}$ et une matrice aléatoire $\mathbf{A}$, ce qui signifie que les tout premiers pas de gradient ne voient l'entrée qu'à travers un sous-espace aléatoire de dimension $k$ sans lien avec la matrice de poids préentraînée. Plusieurs variantes modifient simplement cette initialisation ou cette paramétrisation. PiSSA :cite:`Meng.Wang.Zhang.2024` initialise $\mathbf{B}\mathbf{A}$ par la SVD tronquée au rang $k$ des poids préentraînés et fige le résidu, de sorte que le réglage fin adapte d'emblée les directions principales de la matrice d'origine. DoRA :cite:`Liu.Wang.Yin.ea.2024` décompose chaque colonne de poids en une amplitude scalaire et une direction unitaire, entraîne directement les amplitudes et n'applique la mise à jour de bas rang qu'aux directions.

<!--en:c20051e6-->
### Le bas rang dans l'attention

<!--en:b677cf9a-->
L'auto-attention sur une séquence de $n$ jetons forme une matrice de scores de taille $n\times n$, et plusieurs architectures efficaces étudiées dans les chapitres sur l'attention remplacent soit cette matrice, soit son cache clé-valeur par une factorisation de bas rang. L'attention linéaire (:numref:`sec_windowed-linear-attention`) exprime les scores d'attention sous forme de produits scalaires de caractéristiques $\phi(\mathbf{q})\cdot\phi(\mathbf{k})$, plafonnant ainsi le rang de la matrice de scores à la dimension des caractéristiques. L'attention latente multi-têtes (:numref:`subsec_kv-cache-low-rank`) :cite:`DeepSeek-AI.2024` compresse le cache en ne stockant qu'un unique vecteur latent de faible dimension par jeton au lieu de clés et de valeurs distinctes pour chaque tête. Linformer :cite:`Wang.Li.Khabsa.ea.2020` part du constat empirique que les matrices d'attention entraînées présentent des valeurs singulières à décroissance rapide, et projette clés et valeurs le long de la dimension séquentielle vers une longueur fixe.

<!--en:89b36b62-->
### Plus forte pente pour d'autres normes

<!--en:48a7c0f1-->
Dans la :numref:`subsec_mdl-orthogonalized-updates`, nous avons calculé le facteur polaire $\mathbf{U}\mathbf{V}^\top$ d'une matrice de gradients. Géométriquement, cette matrice donne la direction de plus forte pente lorsque la longueur des pas est mesurée en norme spectrale plutôt qu'en norme euclidienne. :citet:`Bernstein.Newhouse.2024` font de cette observation une grille de lecture unificatrice des optimiseurs de l'apprentissage profond : une fois leurs moyennes mobiles désactivées, Adam se ramène à la descente par le signe (plus forte pente pour la norme $\ell_\infty$), tandis que Shampoo se ramène à la descente de plus forte pente pour la norme spectrale. De ce point de vue, choisir la bonne norme pour chaque couche constitue la décision de conception centrale, dont la règle de mise à jour découle automatiquement. L'optimiseur en norme spectrale fondé sur cette idée est développé à la :numref:`sec_muon`.

<!--en:4bf0c8ae-->
## Ouvrages, cours et notes

<!--en:f3e47eb0-->
**Ouvrages**

<!--en:da56012a-->
- [Mathematics for Machine Learning](https://mml-book.github.io/) de Deisenroth, Faisal et Ong : un manuel gratuit dont les chapitres 2 (algèbre linéaire), 3 (géométrie analytique) et 4 (décompositions matricielles) couvrent la matière de ce chapitre sous l'angle de l'apprentissage automatique.

<!--en:b9fd7f74-->
- [Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares](https://web.stanford.edu/~boyd/vmls/) de Boyd et Vandenberghe : un ouvrage gratuit accompagné de diapositives et de code, articulé autour des moindres carrés et des données, qui complète bien la :numref:`sec_mdl-geometry-linear-algebraic-ops` et la :numref:`sec_mdl-svd-low-rank`.

<!--en:8a9663f0-->
- [Introduction to Linear Algebra, 6th ed.](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html) et [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/) de Gilbert Strang : l'introduction classique bâtie autour de la vision par colonnes et des quatre sous-espaces fondamentaux, ainsi que son pendant centré sur la SVD pour l'analyse de données et l'optimisation.

<!--en:1bdf237e-->
- [Linear Algebra Done Right, 4th ed.](https://linear.axler.net/) de Sheldon Axler : un exposé gratuit, sans déterminants, consacré aux valeurs propres, aux opérateurs et au théorème spectral (:numref:`sec_mdl-eigendecompositions`).

<!--en:0fc9888a-->
- [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html) de Trefethen et Bau : un exposé accessible du conditionnement, de la stabilité, de la factorisation QR et des algorithmes en virgule flottante sous-jacents à `solve`, `eig` et `svd`.

<!--en:6eeb657c-->
**Cours et tutoriels**

<!--en:ab5ecc55-->
- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) et [MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) de Gilbert Strang : cours magistraux complets avec notes de cours et feuilles d'exercices.

<!--en:72749a6f-->
- [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) de 3Blue1Brown et [Singular Value Decomposition](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv) de Steve Brunton : cours visuels sur les applications linéaires, les déterminants, les vecteurs propres et la SVD.

<!--en:f2a84ae3-->
- [Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf) de Kolter et Do (cours CS229 de Stanford) et [Immersive Linear Algebra](http://immersivemath.com/ila/index.html) de Ström, Åström et Akenine-Möller.

<!--en:161de105-->
[Discussions](https://d2l.discourse.group/t/36856)
