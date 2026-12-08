<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:d2ffd1d7-->
Tout au long de ce chapitre, nous avons démontré nos résultats principaux sous des hypothèses régulières que la pratique de l'apprentissage profond contourne quotidiennement : un réseau ReLU regorge de points anguleux, une bande d'enregistrement en mode inverse peut aisément dépasser la mémoire du GPU, et une intégrale en dimension mille ne peut être évaluée sur une grille. Les brèves notes ci-dessous résument ce qui se produit lorsque ces hypothèses tombent en défaut, avant une sélection commentée d'ouvrages, de cours et de tutoriels couvrant la matière centrale du chapitre. Deux sujets touchent directement à l'entraînement quotidien et méritent d'être lus en priorité : les champs conservatifs, qui expliquent en quel sens la rétropropagation à travers des points anguleux demeure valide, et la sauvegarde récursive de points de contrôle, qui maintient l'empreinte mémoire à un niveau gérable lors des longs calculs. Aucune autre partie du livre ne dépend de cette section.

<!--en:6b973d86-->
## Dérivées aux points anguleux

<!--en:aff6a25c-->
### Champs conservatifs

<!--en:358b97f6-->
Comme l'illustre la :numref:`sec_mdl-single_variable_calculus`, adopter la convention usuelle $\mathrm{ReLU}'(0)=0$ conduit à une curieuse anomalie : si nous écrivons la fonction identité sous la forme $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)=x$, la rétropropagation renvoie une pente $0$ en $x=0$, valeur qui n'est ni la vraie dérivée ni même un sous-gradient valide de $x$. Les sous-différentiels classiques ne permettent pas d'expliquer ce comportement, car leurs règles de somme et de composition ne valent plus que sous forme d'inclusions d'ensembles dès que les fonctions composantes cessent d'être convexes. Pour combler cette lacune, :citet:`Bolte.Pauwels.2021` introduisent les *champs conservatifs* (conservative fields), généralisations multivoques de la dérivée qui vérifient par construction la règle de la chaîne et coïncident avec le gradient ordinaire partout en dehors d'un ensemble de mesure nulle. La rétropropagation, quel que soit le choix fixe de pente retenu en chaque point anguleux, renvoie toujours un élément d'un tel champ. Et pourquoi l'ensemble exceptionnel des points anguleux est-il suffisamment petit pour rester inoffensif ? D'après le théorème de Rademacher :cite:`Rademacher.1919`, toute fonction lipschitzienne sur $\mathbb R^n$ est différentiable presque partout, de sorte que les points anguleux de la perte d'un réseau ReLU occupent un ensemble de mesure nulle.

<!--en:303b85df-->
Ces mêmes travaux tranchent la question pratique de savoir si la descente de gradient stochastique guidée par ces valeurs issues de la rétropropagation converge toujours. Pour des pertes construites à partir de couches usuelles de réseaux de neurones, en supposant des itérés bornés et les conditions habituelles sur les pas et le bruit du gradient, les itérés convergent vers l'ensemble des points critiques où le champ conservatif contient zéro. Cette garantie vaut en arithmétique exacte, tandis qu'en virgule flottante à précision finie, les itérés tombent bel et bien sur des points anguleux. La :numref:`sec_mdl-single_variable_calculus` indique la fréquence de ce phénomène selon trois précisions numériques, telle que mesurée par :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` et corrigée dans leur erratum de 2023, et montre à quel point le choix de $\mathrm{ReLU}'(0)$ influe peu sur l'entraînement au bout du compte.

<!--en:6e481674-->
### Méthodes de sous-gradient

<!--en:862dfc2d-->
L'optimisation lisse repose sur le lemme de descente, qui garantit qu'un petit pas dans la direction opposée au gradient abaisse la fonction objectif. Les fonctions non lisses brisent cette garantie : au minimum de $|x|$, le sous-gradient valide $\tfrac12$ pointe en réalité vers le haut, comme le montre la :numref:`sec_mdl-single_variable_calculus`. Fait remarquable, la méthode de sous-gradient converge malgré tout, car son analyse suit la distance euclidienne à un minimiseur plutôt que la valeur de l'objectif elle-même. Avec des pas décroissants vérifiant $\sum_t\eta_t=\infty$ et $\sum_t\eta_t^2<\infty$, la meilleure valeur de l'objectif observée jusqu'alors converge vers le minimum. Obtenir la vitesse de convergence optimale appelle un autre réglage : pour une fonction convexe dont les sous-gradients ont une norme au plus égale à $G$, en partant à distance $R$ d'un minimiseur, un pas constant $R/(G\sqrt T)$ amène le meilleur de $T$ itérés à moins de $RG/\sqrt T$ du minimum. Lorsque la dimension dépasse $T$, aucune méthode reposant uniquement sur des sous-gradients ne peut améliorer cette vitesse à plus d'un facteur constant près :cite:`Nesterov.2018`. Pour un exposé systématique du calcul sous-différentiel, y compris les conditions exactes sous lesquelles la règle de somme vaut avec égalité, voir :citet:`Rockafellar.1970`.

<!--en:44bd0467-->
## Dérivées d'applications vectorielles et matricielles

<!--en:f29c7da0-->
### Le théorème des accroissements finis pour les fonctions à valeurs vectorielles

<!--en:4a2725c0-->
En dimension un, le théorème des accroissements finis de la :numref:`sec_mdl-single_variable_calculus` garantit l'existence d'un point intermédiaire $\xi$ tel que $f(b)-f(a)=f'(\xi)(b-a)$. Il est tentant de supposer que la même égalité reste vraie pour des courbes à valeurs vectorielles $\boldsymbol\gamma:\mathbb R\to\mathbb R^n$, mais elle échoue complètement. Prenons le cercle unité $\boldsymbol\gamma(t)=(\cos t,\sin t)$ : après un tour complet en $t=2\pi$, la courbe revient à son point de départ de sorte que $\boldsymbol\gamma(2\pi)-\boldsymbol\gamma(0)=\mathbf 0$, alors que le vecteur vitesse $\boldsymbol\gamma'(\xi)$ est de norme unité et ne vaut jamais $\mathbf 0$ quel que soit $\xi$. Ce qui subsiste en dimension supérieure n'est que l'*inégalité des accroissements finis*, $\|\boldsymbol\gamma(b)-\boldsymbol\gamma(a)\|\le\sup_\xi\|\boldsymbol\gamma'(\xi)\|\,|b-a|$ (théorème 5.19 chez :citet:`Rudin.1976`). Heureusement, les majorations de Taylor de la :numref:`sec_mdl-multivariable_calculus` n'ont jamais besoin d'une version vectorielle du théorème, car elles restreignent une perte scalaire à un segment de droite, sur lequel le théorème ordinaire à une variable s'applique directement.

<!--en:9d2f8415-->
### Matrices jacobiennes d'applications à valeurs matricielles

<!--en:792c9e0f-->
Dans la :numref:`sec_mdl-matrix-calculus`, nous dérivons des pertes scalaires, si bien que chaque gradient possède commodément la même forme que sa variable matricielle. Dès que nous dérivons en revanche une fonction à valeurs matricielles par rapport à une entrée matricielle, la dérivée complète devient un tableau à quatre indices. Une façon classique de ramener l'algèbre à un cadre linéaire familier consiste à aplatir les deux matrices au moyen de l'opérateur d'empilement des colonnes $\operatorname{vec}$, transformant le tenseur à quatre indices en une matrice jacobienne ordinaire. Sous cet aplatissement, une différentielle matricielle $d\mathbf F=\mathbf A\,d\mathbf X\,\mathbf B$ devient $d\operatorname{vec}\mathbf F=(\mathbf B^\top\otimes\mathbf A)\,d\operatorname{vec}\mathbf X$, et la règle de la chaîne se réduit à multiplier des produits de Kronecker. :citet:`Giles.2008b` propose un catalogue commode de règles de différentiation en mode direct et en mode inverse pour les produits matriciels, inverses, déterminants et décompositions matricielles usuelles.

<!--en:0a27cc09-->
## Différentiation automatique

<!--en:e876fc98-->
### Accumulation optimale des matrices jacobiennes

<!--en:e9f3b586-->
Comme le montre la :numref:`sec_mdl-matrix-calculus`, changer simplement l'ordre dans lequel nous multiplions une chaîne de matrices jacobiennes peut modifier le coût de calcul d'un facteur de l'ordre de la largeur de couche. Pour une chaîne linéaire de $K$ facteurs, trouver le parenthésage le moins coûteux est le problème classique du produit matriciel en chaîne, que la programmation dynamique résout en temps $O(K^3)$. Un graphe de calcul général comportant des embranchements et des connexions résiduelles ouvre un espace bien plus vaste d'ordres d'élimination : chaque nœud intermédiaire peut être éliminé en multipliant les dérivées partielles portées par ses arêtes entrantes et sortantes, dans n'importe quel ordre. Déterminer l'ordre d'élimination minimisant le nombre de multiplications s'avère NP-complet :cite:`Naumann.2008`. Les frameworks d'apprentissage profond ne tentent donc pas d'optimiser globalement l'ordre d'élimination ; ils fournissent plutôt le mode direct, le mode inverse et leurs compositions, en laissant le choix du mode à l'utilisateur. :citet:`Griewank.Walther.2008` développent en toute généralité l'élimination de sommets, d'arêtes et de faces, et passent en revue les heuristiques employées par les compilateurs différentiels.

<!--en:a06624e4-->
### Sauvegarde récursive de points de contrôle

<!--en:094675ad-->
Le schéma de sauvegarde sélective des activations à un seul niveau étudié dans la :numref:`sec_mdl-matrix-calculus-autodiff` ramène le pic de mémoire d'activation à $T/s+s$ états stockés, atteignant $2\sqrt T$ pour la taille de bloc optimale $s$ au prix d'une passe avant supplémentaire :cite:`Chen.Xu.Zhang.ea.2016`. Pour de très longues séquences ou des solveurs itératifs déroulés, même une mémoire en $O(\sqrt T)$ peut rester excessive. Appliquer récursivement la même idée à l'intérieur de chaque segment recalculé abaisse la mémoire jusqu'à $O(\log T)$ au prix d'un recalcul en $O(T\log T)$ :cite:`Griewank.1992`. Lorsque tous les pas ont le même coût, l'ordonnancement binomial des points de contrôle de Griewank est optimal de manière démontrable pour tout budget mémoire fixé :cite:`Griewank.Walther.2008`. En pratique, les utilitaires de sauvegarde de points de contrôle implémentent un niveau de sauvegarde par bloc annoté.

<!--en:17f669c1-->
PyTorch fournit `torch.utils.checkpoint`.

<!--en:27148441-->
TensorFlow fournit `tf.recompute_grad`.

<!--en:9ff8db7f-->
JAX fournit `jax.checkpoint` ; imbriquer ces blocs vous permet de construire manuellement un ordonnancement récursif.

<!--en:ddd1af4b-->
### Mode de Taylor

<!--en:73310c4e-->
Calculer une dérivée directionnelle d'ordre $k$ en imbriquant $k$ fois la différentiation automatique en mode direct est dispendieux, car chaque imbrication double l'état et transporte $2^k$ composantes par valeur. Le *mode de Taylor* évite cette explosion exponentielle en remplaçant les nombres duaux par des séries entières tronquées $a_0+a_1\varepsilon+\cdots+a_k\varepsilon^k$ soumises à $\varepsilon^{k+1}=0$. Chaque opération élémentaire propage les $k+1$ coefficients en une seule passe : la multiplication effectue la convolution des deux suites de coefficients en $O(k^2)$ opérations, et les fonctions transcendantes telles que $\exp$, $\log$ et $\sin$ découlent de relations de récurrence du même coût $O(k^2)$ :cite:`Griewank.Walther.2008`. L'exercice portant sur le calcul des dérivées secondes en une seule passe avant dans la :numref:`sec_mdl-matrix-calculus-autodiff` correspond au cas $k=2$.

<!--en:1ffe76e6-->
`jax.experimental.jet` implémente le mode de Taylor pour un ordre arbitraire $k$.

<!--en:d48bdc26-->
### Gradients directs

<!--en:40b1e987-->
La différentiation en mode inverse impose de conserver en mémoire une bande de valeurs intermédiaires, tandis que le mode direct évite cette bande mais exige une passe par paramètre d'entrée. :citet:`Baydin.Pearlmutter.Syme.ea.2022` contournent ces deux coûts en exécutant une unique passe avant suivant un vecteur tangent gaussien aléatoire $\mathbf v\sim\mathcal N(\mathbf 0,\mathbf I)$ et en prenant $(\nabla\ell^\top\mathbf v)\,\mathbf v$ comme estimation stochastique du gradient. Comme $\mathbb{E}[\mathbf v\mathbf v^\top]=\mathbf I$, l'estimateur est sans biais, et pour $n$ paramètres son erreur quadratique moyenne vaut $(n+1)\|\nabla\ell\|^2$. La bande mémoire disparaît complètement, mais la contrepartie est sévère : l'erreur d'estimation typique vaut environ $\sqrt n$ fois la norme du vrai gradient, ce qui reste gérable pour de petits modèles mais devient rédhibitoire à l'échelle des réseaux de neurones modernes.

<!--en:3484711e-->
## Intégration

<!--en:76ccb530-->
### L'intégrale de Lebesgue

<!--en:3afd9d00-->
L'intégrale de Riemann découpe l'ensemble de départ en intervalles, stratégie qui échoue sur des fonctions fortement discontinues : comme le montre la :numref:`sec_mdl-integral_calculus`, l'indicatrice des nombres rationnels produit des sommes pointées qui ne se stabilisent jamais, et même une limite simple de fonctions intégrables au sens de Riemann ne le reste pas nécessairement. L'intuition de Lebesgue consiste à découper l'ensemble d'arrivée plutôt que l'ensemble de départ : mesurer la taille de l'ensemble où $f$ dépasse chaque seuil de hauteur, puis additionner ces mesures. Les ensembles de mesure nulle, tels que les nombres rationnels ou la demi-droite $\theta=0$ en coordonnées polaires, n'apportent aucune contribution, si bien que l'indicatrice des rationnels s'intègre proprement en $0$. Tant la :numref:`sec_mdl-integral_calculus` que la :numref:`sec_mdl-expectation-gradients` invoquent sans démonstration trois théorèmes fondamentaux de cette théorie : Fubini-Tonelli, le changement de variables en dimension $n$ et la dérivation sous le signe intégral sur un domaine infini. Tous trois reposent sur les théorèmes de convergence monotone et de convergence dominée, qui précisent quand une limite peut être permutée avec une intégrale : si $f_k\to f$ simplement et $|f_k|\le g$ pour une même fonction intégrable $g$, alors $\int f_k\to\int f$ :cite:`Folland.1999`.

<!--en:aa9afb07-->
### Méthodes de quasi-Monte-Carlo

<!--en:380436fc-->
Dans la :numref:`subsec_mdl-monte-carlo`, nous avons comparé une grille du second ordre, dont l'erreur décroît en $N^{-2/d}$, à l'intégration de Monte-Carlo, dont l'erreur décroît en $N^{-1/2}$ quelle que soit la dimension. Des échantillons aléatoires purs laissent toutefois inévitablement des amas fortuits et des zones vides. Les ensembles de points *à faible discrépance* (low-discrepancy) – tels que les suites de Sobol, les suites de Halton et les règles de réseaux – sont construits pour remplir le cube unité de manière beaucoup plus régulière, atteignant une erreur en $O(N^{-1}(\log N)^d)$ pour des intégrandes à variation bornée (au sens de Hardy et Krause). Prise uniquement comme garantie dans le pire des cas, cette borne invite à la prudence : constantes mises à part, elle ne passe sous $N^{-1/2}$ qu'au-delà de plusieurs milliers de points pour $d=2$ et au-delà de $10^{15}$ points pour $d=5$. En pratique, le quasi-Monte-Carlo surpasse néanmoins souvent le Monte-Carlo ordinaire même en grande dimension, généralement parce que les intégrandes réels ne dépendent fortement que d'un petit nombre de coordonnées effectives à la fois. Comme un ensemble de points déterministe ne fournit aucune barre d'erreur intégrée, le *quasi-Monte-Carlo randomisé* décale ou brouille aléatoirement les points afin que des réplications indépendantes livrent une estimation sans biais de la variance. :citet:`Owen.2013` traite à la fois les méthodes déterministes et randomisées aux chapitres 15–17.

<!--en:26a4906a-->
### Estimateurs de gradient au-delà de la fonction de score et de la reparamétrisation

<!--en:aca1b809-->
Dans la :numref:`sec_mdl-expectation-gradients`, nous avons établi l'estimateur par fonction de score et l'estimateur trajectoriel par reparamétrisation, puis réduit la variance de l'estimateur par fonction de score à l'aide d'une ligne de base constante. Des variables de contrôle plus élaborées exploitent la structure même du modèle : REBAR :cite:`Tucker.Mnih.Maddison.ea.2017` retranche de l'estimateur par fonction de score le gradient trajectoriel d'une relaxation continue et rajoute son espérance analytique, abaissant la variance tout en conservant un estimateur sans biais pour des variables aléatoires discrètes. Les relaxations continues elles-mêmes, telles que Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` et les estimateurs directs (straight-through) :cite:`Bengio.Leonard.Courville.2013`, offrent une faible variance au prix de l'introduction d'un biais par rapport à l'objectif discret initial. Une troisième approche, les *dérivées à valeurs mesures*, exprime la dérivée d'une densité de probabilité comme la différence pondérée de deux densités et estime le gradient en échantillonnant suivant chacune d'elles. :citet:`Mohamed.Rosca.Figurnov.ea.2020` réunissent ces trois familles dans un cadre unifié et détaillent les conditions d'application de chacune.

<!--en:5fd245f8-->
## Ouvrages, cours et tutoriels

<!--en:f3e47eb0-->
**Ouvrages**

<!--en:68dc8bfa-->
- [Mathematics for Machine Learning](https://mml-book.github.io/) par Deisenroth, Faisal et Ong : le chapitre 5 (« Vector Calculus ») couvre les gradients, les matrices jacobiennes et la règle de la chaîne pour l'apprentissage automatique (:numref:`sec_mdl-single_variable_calculus` et :numref:`sec_mdl-multivariable_calculus`).

<!--en:22f58cb0-->
- [Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/) par Gilbert Strang (MIT OpenCourseWare) : un manuel gratuit dont les chapitres sur les intégrales, le théorème fondamental de l'analyse et les intégrales multiples accompagnent la :numref:`sec_mdl-integral_calculus`.

<!--en:04840500-->
- [The Matrix Cookbook](https://archive.org/details/imm3274) par Petersen et Pedersen : un formulaire d'identités de dérivation matricielle utile pour vérifier les résultats établis par la méthode différentielle (:numref:`sec_mdl-matrix-calculus`).

<!--en:b4291163-->
- [Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation](https://epubs.siam.org/doi/book/10.1137/1.9780898717761) par Griewank et Walther, ainsi que [The Art of Differentiating Computer Programs](https://epubs.siam.org/doi/book/10.1137/1.9781611972078) par Naumann : les monographies de référence sur les modes direct et inverse, les produits VJP et JVP, la sauvegarde de points de contrôle et les compilateurs différentiels (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:6eeb657c-->
**Cours et tutoriels**

<!--en:0fa7dd2a-->
- [Essence of Calculus](https://www.3blue1brown.com/topics/calculus) par 3Blue1Brown, [Single Variable Calculus (18.01SC)](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/) et [Multivariable Calculus (18.02SC)](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) sur MIT OpenCourseWare.

<!--en:fc48b701-->
- [Matrix Calculus for Machine Learning and Beyond (18.S096)](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/) par Edelman et Johnson (MIT OCW), [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/) par Parr et Howard, et [matrixcalculus.org](https://www.matrixcalculus.org/) par Laue, Mitterreiter et Giesen.

<!--en:8c4697b5-->
- [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/) par Christopher Olah, [Automatic Differentiation in Machine Learning: a Survey](https://www.jmlr.org/papers/volume18/17-468/17-468.pdf) par Baydin et al., [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) et [Autodidax](https://docs.jax.dev/en/latest/autodidax.html) dans la documentation JAX (:numref:`sec_mdl-matrix-calculus-autodiff`), ainsi que [Monte Carlo Gradient Estimation in Machine Learning](https://jmlr.org/papers/v21/19-346.html) par Mohamed et al. pour l'estimateur par fonction de score (REINFORCE), la reparamétrisation trajectorielle et la réduction de variance par variables de contrôle (:numref:`sec_mdl-expectation-gradients`).

<!--en:9b6632a7-->
[Discussions](https://d2l.discourse.group/t/36858)
