<!--en:124938d3-->
# Méthodes de gradient stochastique

<!--en:68dc6425-->
L'entraînement d'un réseau de neurones n'utilise presque jamais le gradient exact de sa fonction de perte. Au lieu de parcourir l'intégralité du jeu de données à chaque mise à jour, chaque pas évalue le gradient sur un mini-lot aléatoire de quelques centaines d'exemples. Toutes les sections précédentes supposaient des gradients exacts, cadre dans lequel la courbure gouverne le nombre de pas et la convexité transforme tout point stationnaire en minimiseur global. Un gradient sur mini-lot pointe en moyenne dans la bonne direction, mais il est entaché de bruit, et ce bruit déplace la question centrale de l'optimisation : il ne s'agit plus seulement de savoir combien de pas demande une exécution, mais jusqu'à quelle proximité du minimiseur elle peut s'approcher. Cette section examine ce que coûte le bruit de gradient et comment le surmonter.

<!--en:106f3fd0-->
Même la perte la plus simple possible révèle ce coût. Considérons $f(x) = \tfrac12 x^2$, de minimiseur $0$, et supposons que nous ajoutions à chaque gradient un bruit indépendant de variance unité tout en effectuant des pas constants de taille $\eta = 0.1$. Avec des gradients exacts, chaque pas contracterait $x$ d'un dixième, rapprochant l'itéré de $0$ autant que souhaité. Avec des gradients bruités, l'itéré ne se stabilise jamais : son carré moyen converge vers $0.1/1.9 \approx 0.053$, de sorte qu'il erre à une distance d'environ $0.23$ du minimiseur quel que soit le nombre de pas effectués. Trois grandeurs déterminent jusqu'où la perte peut descendre : l'ampleur du bruit, la taille du pas et le nombre de pas que notre budget autorise.

<!--en:aad476a7-->
Nous commençons par quantifier le bruit d'un gradient sur mini-lot. Sur un objectif quadratique, nous calculons ensuite le niveau auquel un pas fixe plafonne et le nombre d'itérations nécessaire pour l'atteindre. Nous montrons après cela comment des pas décroissants éliminent cette stagnation et quelle constante exige un programme en $1/k$, avant de borner l'erreur obtenue par un pas constant réglé sur un budget fixe, tant sur des pertes convexes que non convexes. Enfin, nous montrons comment annuler le bruit sur un ensemble d'entraînement fini à l'aide d'un gradient de référence mémorisé. Trois enseignements méritent d'être gardés à l'esprit tout au long de la section : le plancher de bruit est proportionnel à la taille du pas, un programme en $1/k$ requiert une constante suffisamment grande pour atteindre sa vitesse asymptotique, et un budget fixe de $K$ pas appelle un pas proportionnel à $1/\sqrt{K}$. La dernière sous-section consacrée à la réduction de variance peut être sautée en première lecture.

<!--en:b8c3634a-->
## Gradients par mini-lots

<!--en:3bf0eee5-->
### Le coût d'un gradient complet

<!--en:3712bc78-->
Un objectif d'entraînement typique prend la moyenne des pertes sur $n$ exemples,

<!--en:ee182e18-->
où $f_i$ désigne la perte sur l'exemple $i$ et $\mathbf{x} \in \mathbb{R}^d$ regroupe les paramètres du modèle. Comme son gradient $\nabla f = \tfrac1n \sum_i \nabla f_i$ est lui aussi une moyenne, l'évaluer mobilise la totalité des $n$ exemples. Lorsque $n = 10^9$, un seul pas de descente de gradient exige une passe complète sur le jeu de données, alors que la descente de gradient demande typiquement des milliers de pas. Même sur l'exemple fil conducteur de ce chapitre, $\tfrac12(x_1^2 + 1000\,x_2^2)$, dont les courbures diffèrent d'un facteur $1000$, le pas fixe optimal requiert environ $7{,}000$ itérations pour réduire l'erreur d'un facteur un million (:numref:`sec_mdl-gradient-based-optimization`). La **descente de gradient stochastique** (SGD, stochastic gradient descent) évite ce coût en remplaçant la moyenne complète par la moyenne sur un **mini-lot** (minibatch) aléatoire $\mathcal{B}$ de $b$ indices,

<!--en:74d18f65-->
Chaque pas n'inspecte désormais que $b$ exemples au lieu de $n$ : un mini-lot de taille $b = 256$ parmi $10^9$ exemples est environ quatre millions de fois moins coûteux qu'une passe complète. Dans toute cette section, $k$ indexe les pas de l'optimiseur, et la taille de pas $\eta_k$ peut varier avec $k$. Pour notre analyse, nous tirons à chaque pas un nouveau mini-lot dont les $b$ indices sont indépendants et uniformes sur $\{1, \ldots, n\}$ (tirage avec remise). Les boucles d'entraînement réelles mélangent généralement le jeu de données et tirent sans remise, ce qui multiplie la variance du gradient établie ci-dessous par $(n-b)/(n-1)$, un facteur très proche de un dès que $b \ll n$ (:numref:`sec_sgd`).

<!--en:9a7d8915-->
### Absence de biais et loi en $1/b$

<!--en:479aa5c1-->
Quelle est la précision d'un gradient sur mini-lot ? Deux quantités résument sa qualité : son espérance, qui indique s'il pointe en moyenne dans la bonne direction, et son écart quadratique moyen au vrai gradient, que nous appelons sa *puissance de bruit*. Cette puissance de bruit dépend de la dispersion des gradients individuels autour de leur moyenne, mesurée par leur matrice de covariance.

<!--en:7cd31abb-->
**Proposition (absence de biais et puissance de bruit en $\operatorname{tr}\boldsymbol{\Sigma}/b$ des gradients sur mini-lot).** *Fixons $\mathbf{x}$ et soit*

<!--en:d2f03285-->
*la matrice de covariance du gradient d'un seul exemple tiré uniformément. Si les $b$ indices de $\mathcal{B}$ sont indépendants et uniformes sur $\{1, \ldots, n\}$, alors*

<!--en:646b3c13-->
**Démonstration.** Pour un indice unique $i$ tiré uniformément, $\mathbb{E}[\nabla f_i(\mathbf{x})] = \tfrac1n \sum_i \nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x})$. Chaque terme du mini-lot a donc pour espérance $\nabla f(\mathbf{x})$, et leur moyenne également. Comme les $b$ indices sont indépendants et que chaque terme a pour covariance $\boldsymbol{\Sigma}$, la covariance de leur somme vaut $b\boldsymbol{\Sigma}$, et diviser par $b$ multiplie la covariance par $1/b^2$, ce qui donne $\boldsymbol{\Sigma}/b$. Enfin, l'espérance de la norme au carré de tout vecteur aléatoire centré égale la trace de sa matrice de covariance. $\blacksquare$

<!--en:b8659d9e-->
Au cours de l'optimisation, $\mathbf{x}$ est l'itéré courant $\mathbf{x}_k$ et le mini-lot est tiré indépendamment des pas antérieurs, de sorte que ces deux identités valent conditionnellement à $\mathbf{x}_k$. Remarquez que l'absence de biais repose sur l'uniformité du tirage : si un échantillonneur tire l'exemple $i$ avec probabilité $p_i$, chaque gradient doit être repondéré par $1/(np_i)$ pour préserver un estimateur sans biais.

<!--en:c887a8a8-->
Comme la puissance de bruit décroît en $1/b$, son amplitude quadratique moyenne ne décroît qu'en $1/\sqrt{b}$ : diviser par dix le bruit de gradient exige cent fois plus d'exemples par pas. En parallèle, le signal du vrai gradient garde pour norme au carré $\|\nabla f\|^2$ quelle que soit la taille du lot. Signal et bruit ont même puissance pour la taille du lot $b_{\textrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f\|^2$, que le corps de l'ouvrage appelle l'*échelle du bruit de gradient* (gradient-noise scale) (:numref:`sec_batch_size`) ; l'exercice :exref:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl` établit son analogue pondéré par la courbure.

<!--en:2f5eeac2-->
Pour observer concrètement l'ampleur de ce bruit sur des données, construisons un petit problème de régression logistique que nous réutiliserons plus loin dans l'expérience sur la taille de pas. Il comporte $n = 200$ exemples $\mathbf{a}_i \in \mathbb{R}^5$ à caractéristiques gaussiennes centrées réduites, des étiquettes $y_i \in \{-1, +1\}$ engendrées par un modèle logistique de vrais poids $(1, -2, 1.5, 0, 2)$, et la perte régularisée

<!--en:dc84b34d-->
La pénalité quadratique rend $f$ fortement convexe avec $\mu \ge 0.1$. Le gradient associé à l'exemple $i$ vaut $\nabla f_i(\mathbf{x}) = -y_i s_i \mathbf{a}_i + 0.1\,\mathbf{x}$, où $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$ est la probabilité attribuée par le modèle à la mauvaise étiquette. La cellule ci-dessous engendre le jeu de données et définit la perte ainsi qu'une fonction auxiliaire vectorisée renvoyant les $n$ gradients individuels sous la forme des lignes d'une matrice $n \times d$.

<!--en:d50682b6-->
La proposition étant exacte, la simulation sert principalement de vérification et permet d'illustrer l'échelle réelle de $\operatorname{tr}\boldsymbol{\Sigma}$ sur ce problème. Ci-dessous, nous évaluons $10{,}000$ mini-lots aléatoires de chaque taille en $\mathbf{x} = \mathbf{0}$ et comparons l'erreur empirique à $\operatorname{tr}\boldsymbol{\Sigma}/b$.

<!--en:a4f13276-->
La puissance de bruit par exemple individuel $\operatorname{tr}\boldsymbol{\Sigma}$ vaut environ $1.1$, et sur les quatre tailles du lot l'erreur mesurée coïncide avec $\operatorname{tr}\boldsymbol{\Sigma}/b$ à quelques pour cent de fluctuation d'échantillonnage près. Connaissant le bruit injecté par un pas unique, nous pouvons maintenant examiner l'effet de ce bruit sur l'ensemble d'une trajectoire d'optimisation.

<!--en:349f11f8-->
### Le plancher de bruit

<!--en:f875d0eb-->
Le bruit de gradient se moyenne-t-il au fil des itérations, ou bien s'accumule-t-il ? La :numref:`sec_sgd` a mesuré le nuage dans lequel la SGD se stabilise au fond d'une vallée et en a établi le rayon. Ici, nous résolvons toute la trajectoire sous forme fermée, ce qui indique également combien de pas sont nécessaires pour rejoindre ce nuage. Le cas le plus simple renferme déjà tout le mécanisme : une seule coordonnée d'une forme quadratique, $f(x) = \tfrac12 \lambda x^2$, de courbure $\lambda > 0$ et de minimiseur $0$. Modélisons le gradient stochastique comme la somme du vrai gradient $\lambda x_k$ et d'un bruit aléatoire $\xi_k$ centré sachant $x_k$ et de variance $\sigma^2$. Ici, $\sigma^2$ joue le rôle d'un coefficient diagonal de $\boldsymbol{\Sigma}/b$, si bien que toute quantité proportionnelle à $\sigma^2$ varie comme $1/b$. Un pas de SGD s'écrit

<!--en:2d999506-->
À chaque pas, la partie déterministe attire l'itéré vers le minimiseur d'un facteur $\rho$, exactement comme la descente de gradient exacte, tandis que la partie stochastique lui imprime une impulsion aléatoire $-\eta\xi_k$. Pour suivre l'amplitude de l'itéré, étudions son moment d'ordre deux $e_k = \mathbb{E}[x_k^2]$. En élevant la mise à jour au carré et en prenant l'espérance, le terme croisé $-2\rho\eta\,\mathbb{E}[x_k \xi_k]$ s'annule puisque $\xi_k$ est centré conditionnellement à $x_k$, ce qui laisse

<!--en:4ee61622-->
Chaque pas contracte le moment d'ordre deux d'un facteur $\rho^2$ et injecte une nouvelle puissance de bruit $\eta^2\sigma^2$. Presque tous les résultats de cette section se lisent sur cette unique récurrence. Une récurrence linéaire avec terme source constant se résout en cherchant son point fixe $V$, vérifiant $V = \rho^2 V + \eta^2\sigma^2$. Soustraire cette équation de point fixe à la récurrence montre que l'écart $e_k - V$ se contracte d'un facteur $\rho^2$ à chaque pas, d'où

<!--en:aea47cfe-->
avec le **plancher de bruit** (noise floor)

<!--en:d78d590b-->
Ce plancher croît linéairement avec la taille du pas et la variance du bruit, et décroît en raison inverse de la courbure. Les deux formules exigent $0 < \eta < 2/\lambda$, soit le même plafond de stabilité que la descente de gradient exacte sur une forme quadratique ; au-delà, le moment d'ordre deux diverge même sans bruit.

<!--en:96613c93-->
La trajectoire se scinde nettement en deux phases. Le terme transitoire $\rho^{2k}(e_0 - V)$ décroît géométriquement, tout comme en descente de gradient déterministe, tandis que le plancher $V$ est un pur effet du bruit. Loin du minimiseur, le transitoire domine et la SGD se comporte presque comme la descente de gradient. Près du minimiseur, le rappel $\eta\lambda x$ vers le centre s'affaiblit alors que les impulsions aléatoires conservent la même variance $\eta^2\sigma^2$, jusqu'à ce que les deux effets s'équilibrent en $e = V$. À partir de là, l'itéré ne converge plus : sa loi se stabilise dans une **boule de bruit** (noise ball) stationnaire autour du minimiseur, dont le rayon quadratique moyen, environ $\sqrt{\eta\sigma^2/(2\lambda)}$, varie en $\sqrt{\eta}$. La :numref:`fig_mdl-opt-sgd-noise-ball` illustre ces deux phases sur une cuvette quadratique bidimensionnelle.

<!--en:b7a105de-->
![Descente de gradient et SGD à pas fixe sur $\tfrac12\|\mathbf{x}\|^2$ avec $\eta=0.15$ et un bruit de gradient d'écart-type $0.6$. La trajectoire en lot complet converge vers le minimiseur, tandis que la SGD descend d'abord comme la descente de gradient avant de fluctuer dans une boule de bruit. Les cercles en tirets délimitent la boule de bruit pour ce pas et pour un pas divisé par deux ; leurs rayons, tracés à trois fois l'écart quadratique moyen par coordonnée $\sqrt{\eta\sigma^2/(2\lambda)}$ afin d'englober le nuage, diffèrent d'un facteur $\sqrt{2}$.](../img/mdl-opt-sgd-noise-ball.svg)

<!--en:8766c256-->
En pratique, nous nous intéressons à la perte en espérance plutôt qu'au carré de la distance. Comme $\mathbb{E} f(x_k) = \tfrac12 \lambda e_k$, le plancher de perte vaut

<!--en:cbc1ce30-->
De façon surprenante, pour de petits pas, la courbure $\lambda$ s'élimine complètement : une direction plus plate laisse l'itéré s'écarter plus loin, très exactement du facteur dont sa platitude réduit l'impact sur la perte.

<!--en:016b8601-->
Sur une forme quadratique en dimension $d$, les coordonnées dans la base des vecteurs propres de la hessienne se découplent en $d$ copies indépendantes de cette récurrence scalaire, chacune munie de sa valeur propre $\lambda_i$ et de sa variance de bruit $\sigma_i^2$. Le plancher total de perte en espérance est donc la somme $\sum_i \eta\sigma_i^2/(2(2 - \eta\lambda_i))$. Comme les $\sigma_i^2$ sont les coefficients diagonaux de $\boldsymbol{\Sigma}/b$ dans la base propre, leur somme vaut $\operatorname{tr}\boldsymbol{\Sigma}/b$. Dès que chaque $\eta\lambda_i \ll 1$, le plancher total de perte se simplifie en environ $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$, qui ne dépend de la taille de pas et de la taille du lot qu'à travers leur rapport $\eta/b$. Diviser le pas par deux ou doubler la taille du lot abaisse donc le plancher du même facteur : c'est le couplage qui sous-tend les règles de mise à l'échelle du taux d'apprentissage pour grands lots de la :numref:`sec_batch_size`.

<!--en:86ad2857-->
À quelle vitesse une exécution rejoint-elle son plancher ? Prenons $\lambda = \sigma = 1$, comme dans l'exemple d'ouverture où $\eta = 0.1$ donnait $V = 0.053$. Porter le pas à $\eta = 0.3$ relève le plancher à $V = 0.176$ (un peu plus du triple, avec un plancher de perte de $0.088$). En partant de $x_0 = 3$ ($e_0 = 9$), le terme transitoire $e_k - V$ passe sous un dixième de $V$ après $36$ pas pour $\eta = 0.1$ ($\rho^2 = 0.81$), contre seulement $9$ pas pour $\eta = 0.3$ ($\rho^2 = 0.49$). Diviser le pas par trois divise le plancher par environ trois, mais exige quatre fois plus de pas pour l'atteindre. Toutes les méthodes de la suite de cette section constituent autant de façons d'arbitrer ce compromis entre vitesse et précision.

<!--en:639cb270-->
Revenons maintenant à notre exemple fil conducteur $\tfrac12(x_1^2 + 1000\,x_2^2)$, en modélisant directement le bruit par l'ajout, à chaque pas, d'un bruit indépendant centré de variance $\sigma^2 = 1$ sur chaque coordonnée du gradient $(x_1, 1000\,x_2)$. Les deux coordonnées obéissent à la récurrence scalaire avec $\lambda_1 = 1$ et $\lambda_2 = 1000$. Fixons $\eta = 1/L = 10^{-3}$, soit la moitié du plafond de stabilité $2/1000$. La coordonnée raide vérifie $\rho_2 = 0$ : un seul pas efface entièrement son transitoire et la dépose sur son plancher $V_2 = 10^{-3}/1000 = 10^{-6}$. La coordonnée lente vérifie $\rho_1 = 0.999$ avec un plancher $V_1 = 10^{-3}/1.999 = 5.0 \times 10^{-4}$, et son transitoire met $\log 1000/(-2\log 0.999) \approx 3{,}450$ pas à diminuer d'un facteur mille. Le plancher total de perte vaut $7.5 \times 10^{-4}$, réparti entre $2.5 \times 10^{-4}$ provenant de la coordonnée lente et $5 \times 10^{-4}$ provenant de la coordonnée raide. Savourez l'ironie : la coordonnée raide, que la descente de gradient élimine en un seul pas, représente les deux tiers du plancher de perte, car en $\eta\lambda_2 = 1$ son plancher de perte vaut $\eta\sigma^2/2$, soit le double de la valeur à petit pas $\eta\sigma^2/4$. Le mauvais conditionnement ralentit la direction plate, tandis que le bruit rehausse la perte le long des deux directions.

<!--en:253c1ab5-->
Notre expression fermée du plancher n'est exacte que pour une forme quadratique soumise à un bruit additif. Vérifions à présent si la loi d'échelle « plancher proportionnel à $\eta$ » subsiste sur la perte logistique non quadratique, et voyons comment des pas décroissants permettent de franchir ce plancher.

<!--en:86123d71-->
## Décroissance du pas

<!--en:27d5de3d-->
### Les conditions de Robbins–Monro

<!--en:f15c05a1-->
Comme le plancher de bruit croît linéairement avec $\eta$, converger véritablement vers le minimiseur impose de faire tendre la taille du pas vers zéro. Si on la réduit trop vite, toutefois, l'itéré s'immobilise avant d'atteindre le but : avec des gradients de norme unité, la distance totale parcourue ne peut pas excéder $\sum_k \eta_k$. Les conditions classiques formulées par :citet:`Robbins.Monro.1951` traduisent simultanément ces deux exigences,

<!--en:4e2d00f5-->
La première condition garantit que l'itéré peut s'éloigner arbitrairement loin de son point initial, tandis que la seconde maintient finie la variance cumulée injectée par le bruit, $\sigma^2 \sum_k \eta_k^2$. Le programme $\eta_k = c/k$ vérifie ces deux conditions, alors que $\eta_k = c/\sqrt{k}$ et un pas constant ne satisfont que la première. Jointes à des gradients sans biais dont la variance croît au plus quadratiquement avec la distance au minimiseur, ces deux conditions garantissent la convergence de la SGD vers le minimiseur de toute perte fortement convexe :cite:`Robbins.Monro.1951,Bottou.Curtis.Nocedal.2018`.

<!--en:204d3a0c-->
Sur notre modèle quadratique scalaire, la convergence en moyenne quadratique exige en réalité un peu moins. Dérouler la récurrence montre que $e_k \to 0$ dès que $\eta_k \to 0$ et $\sum_k \eta_k = \infty$ (avec $\eta_k < 2/\lambda$) ; en particulier, $\eta_k = c/\sqrt{k}$ donne $e_k \approx c\sigma^2/(2\lambda\sqrt{k})$, qui suit simplement le plancher instantané associé au pas courant. La condition plus forte de sommabilité des carrés est requise par le théorème général afin d'assurer la convergence presque sûre le long de chaque trajectoire individuelle.

<!--en:6d72e248-->
Deux questions demeurent pour un objectif non quadratique : le plancher de bruit varie-t-il encore linéairement avec $\eta$, et un programme décroissant permet-il de descendre en dessous ? Pour le vérifier sur notre problème de régression logistique, nous calculons d'abord l'optimum de référence $f^\star$ au moyen de $4{,}000$ pas en gradient complet, puis définissons une boucle de SGD par mini-lots enregistrant à chaque pas l'écart de sous-optimalité $f(\mathbf{x}_k) - f^\star$.

<!--en:4bd8e5d1-->
Si le modèle quadratique offre un guide fiable, diviser par deux un pas fixe devrait diviser par deux l'écart auquel plafonne la SGD. Nous exécutons $4{,}000$ pas avec $b = 8$ pour les pas constants $\eta = 0.8$ et $\eta = 0.4$, aux côtés du programme décroissant $\eta_k = 80/(k + 100) = 0.8/(1 + k/100)$, qui débute lui aussi à $0.8$. La cellule affiche l'écart moyen sur les $1{,}000$ derniers pas de chaque exécution, calcule leurs rapports et trace des moyennes glissantes sur $100$ pas en échelle log–log.

<!--en:b78def87-->
Les deux exécutions à pas fixe plafonnent. Pour $\eta = 0.8$, l'écart moyen sur les $1{,}000$ derniers pas se stabilise autour de $1$ à $2 \times 10^{-2}$, et diviser le pas par deux réduit cet écart d'environ moitié : d'une répétition à l'autre, le rapport fluctue entre environ $1.7$ et $2.8$, centré sur le facteur $2$ prédit par le modèle quadratique bien que la perte logistique ne soit pas quadratique. Parallèlement, le programme décroissant termine environ $20$ à $90$ fois sous le plancher de $\eta = 0.8$, et sa courbe en axes log–log poursuit sa descente malgré les fluctuations dues aux mini-lots. Ses grands pas initiaux parcourent rapidement la distance jusqu'au minimiseur, tandis que ses petits pas finaux contractent la boule de bruit.

<!--en:ae41e77f-->
### La constante d'un programme en $1/k$

<!--en:2063355a-->
Le programme $\eta_k = c/(k + k_0)$ satisfait les deux conditions de Robbins–Monro pour tout $c > 0$, le décalage $k_0$ maintenant les premiers pas nettement sous le plafond de stabilité. Tout choix de $c$ atteint-il pour autant une vitesse en $O(1/k)$ ? La forme quadratique scalaire de courbure $\lambda = \mu$ apporte une réponse exacte. En posant $t = k + k_0$, la récurrence du moment d'ordre deux s'écrit

<!--en:13054f88-->
Ici, la contraction s'affaiblit en $1/t$, tandis que la puissance de bruit injectée décroît en $1/t^2$. L'effet dominant dépend crucialement de $c$ : si $c$ est trop petit, le pas diminue plus vite que l'itéré ne parvient à se contracter vers le minimiseur, si bien que le programme lui-même – et non plus le bruit – devient le goulet d'étranglement.

<!--en:3f79e238-->
**Proposition (la constante d'un programme en $1/k$).** *Sur le modèle scalaire de courbure $\mu$ muni des pas $\eta_k = c/(k + k_0)$, si $2c\mu > 1$, alors $k\, e_k \to A$, où*

<!--en:657a49ca-->
*Si $2c\mu < 1$, alors $e_k$ décroît comme $k^{-2c\mu}$, strictement moins vite que $1/k$, et au cas limite $2c\mu = 1$ il décroît comme $\log k / k$. Pour tout $c > 0$, on a $e_k \to 0$.*

<!--en:3bf90d9d-->
Nous omettons ici la démonstration complète, en établissant la constante $A$ par identification des termes dominants et en esquissant informellement les deux autres régimes ; l'exercice :exref:`ex_mdl-gradient-based-optimization-one-over-k-constant` en propose une démonstration complète par récurrence au-dessus du seuil et par déroulement explicite en dessous.

<!--en:9ad4b89a-->
**Calcul de la constante.** Essayons le comportement asymptotique $e_k \approx A/t$. Le membre de gauche de la récurrence vaut $A/(t+1) \approx A/t - A/t^2$. Au membre de droite, développer $(1 - c\mu/t)^2 \approx 1 - 2c\mu/t$ donne $A/t - 2c\mu A/t^2 + c^2\sigma^2/t^2$ à des termes d'ordre $t^{-3}$ près. Les termes en $1/t$ s'identifient automatiquement, et égaler les coefficients en $1/t^2$ fournit $-A = -2c\mu A + c^2\sigma^2$, soit $A(2c\mu - 1) = c^2\sigma^2$. Remarquez le terme subtil à gauche : avancer de $t$ à $t+1$ apporte $-A/t^2$, terme du même ordre que la contraction et responsable du seuil $2c\mu > 1$. Négliger ce décalage prédirait à tort $A = c\sigma^2/(2\mu)$ pour tout $c > 0$.

<!--en:b3e3f3b7-->
**Sous le seuil (esquisse informelle).** Lorsque $2c\mu < 1$, la contraction cumulée fixe la vitesse de décroissance tant de l'erreur initiale que du bruit injecté aux premiers pas. Comme $\log(1 - u) \approx -u$ et $\sum_{j \le t} 1/j \approx \log t$, le produit des contractions se comporte comme $\prod_{j}(1 - c\mu/(j + k_0))^2 \approx (k_0/t)^{2c\mu}$, qui décroît plus lentement que $1/t$. À la frontière $2c\mu = 1$, le bruit injecté au pas $j$ survit au pas $t$ avec un poids d'environ $c^2\sigma^2/(jt)$, et sommer sur $j$ fait apparaître le facteur supplémentaire $\log k$.

<!--en:945084b5-->
Pour mesurer concrètement cette sensibilité, prenons $\mu = \sigma = 1$. Poser $c = 1$ donne $A = 1$, et itérer la récurrence depuis $e_0 = 1$ avec $k_0 = 10$ produit $k\, e_k = 1.0001$ en $k = 10^6$. Doubler à $c = 2$ n'augmente la constante que modérément, à $A = 4/3$. Passer sous le seuil est autrement plus pénalisant : $c = 0.25$ donne une pente log–log de $-0.50$ entre $k = 10^5$ et $10^6$, et $c = 0.1$ une pente d'à peine $-0.20$. Minimiser $A$ par rapport à $c$ fournit la constante optimale $c = 1/\mu$, pour laquelle $A = \sigma^2/\mu^2$ et $e_k \approx \sigma^2/(\mu^2 k)$. Fait remarquable, moyenner les itérés d'une exécution à pas constant atteint très exactement cette même constante optimale sans jamais réduire le pas (exercice :exref:`ex_mdl-stochastic-gradient-methods-iterate-averaging`). Ce seuil abrupt en $c = 1/(2\mu)$ rend les programmes en $1/k$ fragiles en pratique : la plus petite courbure $\mu$ est rarement connue, et sous-estimer $c$ dégrade l'exposant même de la vitesse de convergence. Cette fragilité est l'une des principales raisons pour lesquelles les programmes de taux d'apprentissage utilisés en pratique décroissent plus lentement que $1/k$.

<!--en:8887ac2d-->
Sur l'exemple fil conducteur $\tfrac12(x_1^2 + 1000\,x_2^2)$, le décalage $k_0$ soulève une seconde difficulté. La stabilité dès le tout premier pas impose $c/k_0 < 2/L$, soit $k_0 > cL/2$. Choisir la constante optimale $c = 1/\mu = 1$ pour la coordonnée lente oblige donc à prendre $k_0 > 500$. Avec $k_0 = 1000$ et $\mathbf{x}_0 = (1, 1)$, le transitoire de la coordonnée lente conserve encore une fraction $(k_0/(k + k_0))^2 \approx 0.008$ de son erreur initiale après $k = 10^4$ pas, laissant la perte en espérance à $4.2 \times 10^{-3}$, plus de cinq fois pire que le plancher à pas constant de $7.5 \times 10^{-4}$. Les petits pas initiaux exigés par la coordonnée raide affament la coordonnée lente, et le nombre de conditionnement ressurgit à travers $k_0$.

<!--en:e50c62a9-->
### Profils de décroissance sous la récurrence exacte

<!--en:03db2ab2-->
L'entraînement moderne recourt rarement à une décroissance en $1/k$ ; en pratique, on lui préfère la décroissance cosinusoïdale et le programme échauffement–plateau–décroissance, que la :numref:`sec_scheduler` compare sur des réseaux de neurones. Bien qu'aucun théorème général ne hiérarchise ces programmes sur les réseaux profonds, notre modèle quadratique permet de calculer exactement la perte en espérance de *n'importe quel* programme, sans échantillonnage ni aléa de simulation. Comme notre calcul précédent de la récurrence du moment d'ordre deux reste valable pas par pas même lorsque $\eta_k$ varie, nous avons simplement

<!--en:83ba5d3f-->
Itérer cette relation fournit la courbe exacte de perte en espérance sur un budget de $K$ pas en $K$ multiplications. Comparons quatre profils sur un même budget $K$, illustrés dans la :numref:`fig_mdl-opt-schedule-zoo` : un pas constant $\eta_0$ ; le programme en $1/k$ égal à $c/(k + k_0)$ avec $c = \eta_0 k_0$ afin qu'il parte lui aussi de $\eta_0$ ; la **décroissance cosinusoïdale** (cosine decay) :cite:`Loshchilov.Hutter.2016` ; et le programme **échauffement–plateau–décroissance** (WSD, warmup–stable–decay) :cite:`Hu.Tu.Han.ea.2024`, qui maintient $\eta_0$ constant sur les premiers $80\%$ du budget avant de décroître linéairement jusqu'à zéro :

<!--en:f4b96de3-->
Tant le profil cosinusoïdal que WSD partent de $\eta_0$ et s'achèvent à zéro, mais le cosinus décroît continûment tout au long de l'exécution tandis que WSD repousse toute la décroissance au dernier cinquième. Nous omettons la brève rampe initiale d'échauffement (abordée dans la :numref:`subsec_mdl-schedules-warmup`) car le modèle quadratique est déjà stable en $\eta_0$ dès le pas zéro. Le profil WSD est prisé en préentraînement à grande échelle pour une raison opérationnelle : n'importe quel point de sauvegarde issu de son plateau constant peut être prolongé par une phase de décroissance vers n'importe quel horizon, évitant d'avoir à figer le budget total à l'avance. Notre modèle quadratique évalue uniquement la perte finale en espérance, et non cette souplesse opérationnelle.

<!--en:f6b32a42-->
![Profils de pas sur un budget $K$ : pas constant, décroissance en $1/k$ (étiquetée $c/k$), cosinus et échauffement–plateau–décroissance (WSD), chacun précédé d'un court échauffement linéaire omis dans le calcul ci-dessous. La figure trace les suites de tailles de pas ; la perte en espérance produite par chacune sur le modèle quadratique est calculée ci-dessous.](../img/mdl-opt-schedule-zoo.svg)

<!--en:0f81b771-->
Lequel de ces quatre programmes atteint la plus basse perte finale ? Il vaut la peine de formuler un pronostic avant de lancer le calcul. La cellule ci-dessous itère la récurrence exacte pour $\lambda = \sigma = 1$, $K = 2000$, $\eta_0 = 0.3$, $x_0 = 3$ et $k_0 = 50$ pour le programme en $1/k$, en affichant la perte en espérance à $80\%$ du budget puis au terme de l'exécution avant de tracer $\mathbb{E} f(x_k)$.

<!--en:bdf5ba8a-->
La récurrence étant déterministe, les nombres sont identiques à chaque exécution. Le pas constant s'installe à moins d'un dixième de son plancher de perte $0.0882$ dès le pas $9$ et n'en bouge plus. Le programme WSD *coïncide* avec l'exécution à pas constant tant que sa phase de décroissance n'a pas débuté, de sorte qu'à $80\%$ du budget il repose exactement sur ce même plancher ; ses $400$ derniers pas abaissent ensuite la perte d'un facteur $14.4$, jusqu'à $6.1 \times 10^{-3}$, concentrant l'intégralité de son gain. La décroissance cosinusoïdale et la décroissance en $1/k$ terminent au coude-à-coude à $1.7 \times 10^{-3}$ et $1.9 \times 10^{-3}$, environ trois à quatre fois plus bas que WSD.

<!--en:774ed9a5-->
La valeur finale du profil en $1/k$ concorde étroitement avec notre proposition : ici $c = 0.3 \cdot 50 = 15$, ce qui donne $A = 225/29 \approx 7.8$ et $\mathbb{E} f(x_K) \approx \tfrac12 A/(K + k_0) = 1.9 \times 10^{-3}$. Gardons à l'esprit que ce classement est exact pour ces paramètres quadratiques et ne se transpose pas nécessairement tel quel aux réseaux de neurones. Sur la forme quadratique elle-même, maintenir un plateau constant n'améliore pas la perte finale : allonger la phase de décroissance de WSD abaisse la perte finale de manière monotone, atteignant $2.7 \times 10^{-3}$ pour une décroissance linéaire étendue à toute l'exécution.

<!--en:70947fb4-->
## Vitesses de convergence à budget fixé

<!--en:0b9296e6-->
Un programme décroissant est conçu pour une exécution de durée indéfinie. En pratique, toutefois, nous connaissons généralement à l'avance notre budget de calcul $K$, ce qui reformule la question : quelle taille de pas constante devons-nous choisir pour $K$ pas, et quelle exactitude garantit-elle ? Sans forte convexité, il n'y a ni facteur de contraction géométrique ni plancher de bruit exact ; nous démontrons donc des bornes supérieures plutôt que des trajectoires exactes. Les deux bornes ci-dessous partagent la même structure à deux termes : un terme transitoire qui décroît en $1/(\eta K)$ plus un terme de bruit qui croît en $\eta$. L'équilibre entre les deux conduit à choisir $\eta \propto 1/\sqrt{K}$, comme le montre la :numref:`fig_mdl-opt-budget-tradeoff`.

<!--en:c3535668-->
![La borne à deux termes $D^2/(2\eta K)+\eta G^2/2$ de l':eqref:`eq_mdl-opt-convex-averaged` tracée en fonction de la taille du pas $\eta$ pour $D=G=1$ et deux budgets. Le terme transitoire diminue avec $\eta$ tandis que le plancher augmente avec lui ; leur somme atteint son minimum $DG/\sqrt{K}$ en $\eta^\star=D/(G\sqrt{K})$, de sorte qu'un budget $100\times$ plus grand abaisse à la fois le pas optimal et la borne d'un facteur $10\times$.](../img/mdl-opt-budget-tradeoff.svg)

<!--en:fb89b6ef-->
### Itérés moyennés sur des pertes convexes

<!--en:2242c28f-->
Notre première borne ne requiert rien de plus que la convexité, appliquée par l'intermédiaire de l'inégalité du sous-gradient de la :numref:`sec_mdl-convexity` : $f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{s}^\top(\mathbf{y} - \mathbf{x})$ pour tout $\mathbf{y}$ et tout sous-gradient $\mathbf{s} \in \partial f(\mathbf{x})$ (qui se réduit à $\nabla f(\mathbf{x})$ partout où $f$ est différentiable).

<!--en:f2105440-->
**Proposition (SGD sur une perte convexe, itéré moyenné).** *Soit $f$ une fonction convexe admettant un minimiseur $\mathbf{x}^\star$ et une valeur optimale $f^\star = f(\mathbf{x}^\star)$. Exécutons $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$ à partir d'un point initial vérifiant $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$, où chaque gradient stochastique vérifie $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] \in \partial f(\mathbf{x}_k)$ et $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$. Alors l'itéré moyenné $\bar{\mathbf{x}}_K = \frac1K \sum_{k=0}^{K-1} \mathbf{x}_k$ vérifie*

<!--en:eb25d4cd-->
*et le choix $\eta = D/(G\sqrt{K})$ donne $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le DG/\sqrt{K}$.*

<!--en:d5458c98-->
**Démonstration.** Nous suivons le carré de la distance au minimiseur. Le développement d'une mise à jour donne

<!--en:9145b8b2-->
Prenons maintenant l'espérance conditionnelle sachant $\mathbf{x}_k$. En posant $\mathbf{s}_k = \mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k]$, le terme croisé devient $-2\eta\, \mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star)$. D'après l'inégalité du sous-gradient en $\mathbf{y} = \mathbf{x}^\star$, $\mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) \ge f(\mathbf{x}_k) - f^\star$. Tout le raisonnement repose sur cette étape : dès que l'écart de perte est grand, le gradient s'aligne avec le déplacement depuis $\mathbf{x}^\star$ et rapproche l'itéré de celui-ci. En majorant le dernier terme par $\eta^2 G^2$, en prenant l'espérance totale et en posant $r_k = \mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$, nous obtenons

<!--en:8ce85456-->
La sommation sur $k = 0, \ldots, K-1$ fait se télescoper les distances et, puisque $r_0 - r_K \le r_0 \le D^2$, nous avons $2\eta \sum_{k<K} \mathbb{E}[f(\mathbf{x}_k) - f^\star] \le D^2 + K\eta^2 G^2$. En divisant par $2\eta K$ et en appliquant l'inégalité de Jensen à la fonction convexe $f$, $f(\bar{\mathbf{x}}_K) \le \frac1K \sum_{k<K} f(\mathbf{x}_k)$, on obtient l':eqref:`eq_mdl-opt-convex-averaged`. Les deux termes coïncident en $\eta = D/(G\sqrt{K})$, où chacun vaut $DG/(2\sqrt{K})$. $\blacksquare$

<!--en:fb34963d-->
La signification des deux termes est transparente : $D^2/(2\eta K)$ représente le coût transitoire pour parcourir la distance $D$ en $K$ pas de taille $\eta$, tandis que $\eta G^2/2$ est le plancher de bruit injecté à chaque pas. Notons que la démonstration ne requiert aucune régularité, de sorte que la borne reste valable même pour des pertes non lisses présentant des coins, telles que la perte charnière. Multiplier le budget par $100$ divise d'un facteur $10$ tant la taille de pas optimale que l'erreur garantie. Cette vitesse en $O(1/\sqrt{K})$ ne peut être améliorée dans le pire des cas : sur la classe de problèmes de la proposition, aucun algorithme n'observant que des gradients stochastiques sans biais tels que $\mathbb{E}\|\mathbf{g}\|^2 \le G^2$ ne peut garantir mieux qu'un multiple constant de $DG/\sqrt{K}$ :cite:`Nemirovski.Yudin.1983`.

<!--en:3cdda828-->
L'ajout de la forte convexité modifie radicalement le comportement d'échelle. Sur notre quadratique scalaire, le pas constant optimal pour un budget $K$ atteint $e_K = \Theta(\log K / K)$, car la forte convexité contracte le terme transitoire géométriquement en $\rho^{2K}$ plutôt qu'algébriquement en $1/(\eta K)$.

<!--en:77f44c7c-->
Deux réserves méritent d'être soulignées. Premièrement, la proposition borne l'itéré *moyenné* $\bar{\mathbf{x}}_K$ ; le dernier itéré obéit à une borne plus faible et, pour le dernier itéré sur un budget connu, le programme optimal au sens du pire cas décroît linéairement jusqu'à zéro :cite:`Defazio.Cutkosky.Mehta.ea.2023`. Deuxièmement, l'hypothèse $\mathbb{E}\|\mathbf{g}_k\|^2 \le G^2$ exclut les pertes à gradient non borné telles qu'une quadratique sur $\mathbb{R}^d$ tout entier, même si elle est vérifiée pour les pertes lipschitziennes à caractéristiques bornées (comme la régression logistique non régularisée) ou dès que les itérés demeurent dans un ensemble borné. S'agissant d'une borne dans le pire des cas, elle peut aussi se révéler prudente sur des problèmes favorables : sur notre tâche de régression logistique restreinte à une boule, elle surestime l'écart réel d'environ un ordre de grandeur.

<!--en:08ae0cc9-->
### Itérés aléatoires sur des pertes non convexes

<!--en:3e6e76c0-->
Les réseaux de neurones nous confrontent simultanément à des pertes non convexes *et* à des gradients bruités, alors que nos résultats jusqu'ici n'ont abordé qu'une seule difficulté à la fois. Pour une fonction $f$ dont le gradient est $L$-lipschitzien (une fonction $L$-lisse), la surface de perte se situe partout sous une parabole tangente de courbure $L$ :

<!--en:509f5529-->
Avec des gradients exacts et $\eta = 1/L$, cette majoration quadratique fournit $\min_{k<K}\|\nabla f(\mathbf{x}_k)\|^2 \le 2L\Delta/K$ sans aucune hypothèse de convexité, où $f^\star$ est un minorant de $f$ et $\Delta = f(\mathbf{x}_0) - f^\star$ (:numref:`sec_mdl-gradient-based-optimization`). Avec des gradients bruités sur une quadratique, un pas constant stagne sur un plancher de bruit. Le théorème établi par :citet:`Ghadimi.Lan.2013` réunit ces deux ingrédients. Modélisons chaque pas de SGD par $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$, où le gradient stochastique vérifie

<!--en:21b82625-->
Autrement dit, le gradient stochastique est sans biais et la puissance de son bruit est uniformément bornée par $\sigma^2$. D'après l':eqref:`eq_mdl-opt-variance`, un gradient de mini-lot satisfait ces deux hypothèses avec $\sigma^2 = \sup_{\mathbf{x}} \operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x})/b$, pourvu que cette borne supérieure soit finie. Elle est finie pour le modèle $\tanh$ borné ci-dessous, bien qu'elle soit infinie pour les moindres carrés sur $\mathbb{R}^d$ tout entier, où le bruit du gradient croît avec la distance au minimiseur.

<!--en:05131c66-->
**Proposition (la SGD trouve des points stationnaires approchés).** *Soit $f$ une fonction $L$-lisse minorée par $f^\star$. Posons $\Delta = f(\mathbf{x}_0) - f^\star$ et exécutons la SGD avec des gradients stochastiques vérifiant l':eqref:`eq_mdl-opt-sgd-oracle` ainsi qu'une taille de pas constante $\eta \le 1/L$. Alors*

<!--en:987691d9-->
*et le choix $\eta = \min\bigl(1/L,\ \sqrt{2\Delta/(L\sigma^2 K)}\bigr)$ garantit que, pour un indice $R$ tiré uniformément dans $\{0, \ldots, K-1\}$ indépendamment de l'exécution,*

<!--en:1c68af5a-->
**Démonstration.** Appliquons la majoration de $L$-régularité au pas effectif $\mathbf{y} - \mathbf{x} = -\eta\, \mathbf{g}_k$ :

<!--en:1835e6e4-->
Prendre l'espérance conditionnelle sachant $\mathbf{x}_k$ accomplit deux choses à la fois : l'absence de biais transforme le terme médian en $-\eta\,\|\nabla f(\mathbf{x}_k)\|^2$, et la décomposition de la variance sépare le terme quadratique en signal plus bruit, $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] = \|\nabla f(\mathbf{x}_k)\|^2 + \mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$. En regroupant les termes, on obtient

<!--en:e9dbe493-->
Il s'agit du lemme de descente usuel augmenté d'une pénalité de variance $\tfrac12 L\eta^2\sigma^2$ par pas. Dès que $\eta \le 1/L$, on a $1 - \tfrac{L\eta}{2} \ge \tfrac12$. En prenant l'espérance totale et en sommant sur $k = 0, \ldots, K-1$, les pertes se télescopent selon $\mathbb{E}[f(\mathbf{x}_K)] - f(\mathbf{x}_0) \ge -\Delta$ ; diviser les deux membres par $\eta K/2$ fournit l':eqref:`eq_mdl-opt-ghadimi-lan`. Le membre de gauche est précisément $\mathbb{E}[\|\nabla f(\mathbf{x}_R)\|^2]$ pour un indice $R$ choisi uniformément au hasard. Enfin, pour la taille de pas équilibrée, deux cas se présentent. Si $\sqrt{2\Delta/(L\sigma^2 K)} \le 1/L$, les deux termes de l':eqref:`eq_mdl-opt-ghadimi-lan` sont égaux et valent chacun $\sigma\sqrt{2L\Delta/K}$. Sinon, $\eta = 1/L$ et $\sigma^2 < 2L\Delta/K$, de sorte que la borne vaut $2L\Delta/K + \sigma^2 \le 2L\Delta/K + \sigma\sqrt{2L\Delta/K}$. Les deux cas sont majorés par l':eqref:`eq_mdl-opt-ghadimi-lan-balanced`. $\blacksquare$

<!--en:29cba9ab-->
Lorsque $\sigma = 0$, le second terme disparaît et nous retrouvons la vitesse déterministe $2L\Delta/K$. En présence de bruit et lorsque le budget est suffisamment grand pour que $K > 2L\Delta/\sigma^2$ (donc $\eta < 1/L$), le terme de bruit domine et ne décroît qu'en $K^{-1/2}$. Pour $L = \Delta = \sigma = 1$ et $K = 10^4$, par exemple, le pas équilibré vaut $\eta \approx 0.014$ et la borne s'écrit $2 \times 10^{-4} + 0.028$ : le terme de bruit est $140$ fois plus grand que le terme déterministe. Remarquons également que cette borne contrôle le *carré* de la norme du gradient : multiplier le budget par $100$ divise $\mathbb{E}\|\nabla f\|^2$ par un facteur $10$, ce qui signifie que réduire la norme du gradient elle-même d'un facteur $10$ exige $10^4$ fois plus de pas. Si l'estimateur du gradient est biaisé, un produit scalaire supplémentaire subsiste dans la démonstration et ajoute un plancher constant qui ne s'annule jamais avec $K$ (exercice :exref:`ex_mdl-stochastic-gradient-methods-biased-estimators`).

<!--en:a36a82af-->
Pourquoi le théorème renvoie-t-il un itéré *aléatoire* $\mathbf{x}_R$ plutôt que le meilleur ? Avec des gradients exacts, nous observons $\|\nabla f(\mathbf{x}_k)\|$ à chaque pas et pouvons simplement retenir l'itéré présentant le plus petit gradient. Avec des gradients stochastiques, la véritable norme du gradient est cachée à l'algorithme ; tirer un indice $R$ uniformément au hasard constitue une règle implémentable, et la moyenne temporelle de l':eqref:`eq_mdl-opt-ghadimi-lan` correspond exactement à l'espérance du carré de la norme de son gradient.

<!--en:0bbf68e5-->
Par rapport au cas convexe, deux éléments ont changé : nous bornons le carré de la norme du gradient au lieu de l'écart de perte, et nous évaluons en un itéré aléatoire plutôt qu'en la moyenne. Sans convexité, un petit gradient est tout ce qu'une méthode du premier ordre peut certifier, puisqu'un point stationnaire n'est pas nécessairement un minimiseur global. Tout comme la borne convexe, cette vitesse en $K^{-1/2}$ est optimale au sens du pire cas pour toute méthode n'ayant accès qu'à des gradients stochastiques vérifiant l':eqref:`eq_mdl-opt-sgd-oracle` :cite:`Arjevani.Carmon.Duchi.ea.2023`.

<!--en:54e7bbe8-->
### La vitesse sur un seul neurone $\tanh$

<!--en:26448d82-->
La proposition étant une borne supérieure, une expérience ne peut pas prouver que la vitesse est serrée ; elle permet seulement de vérifier comment des exécutions réelles se comportent par rapport au plafond en $K^{-1/2}$. Ci-dessous, nous mesurons à la fois la quantité associée à l'itéré aléatoire et le meilleur itéré sur un petit problème non convexe : l'ajustement au sens des moindres carrés d'un unique neurone $\tanh$ sur $n = 64$ exemples bruités en dimension cinq :

<!--en:24085b56-->
Chaque composante est lisse et bornée, mais aucune n'est convexe car $\tanh$ sature en plateaux plats pour les grands arguments. La cellule ci-dessous crée les données et définit une fonction auxiliaire vectorisée qui calcule le gradient complet exact pour un lot de vecteurs de paramètres, à raison d'un par ligne de `X`.

<!--en:83c756c9-->
Nous exécutons la SGD à un seul exemple pour des budgets $K \in \{125, 500, 2000, 8000\}$ avec la loi d'échelle du théorème $\eta = 0.5/\sqrt{K}$, en lançant $20$ exécutions indépendantes en parallèle correspondant aux lignes de `X`. Pour chaque budget, la cellule enregistre tant la moyenne de $\|\nabla f(\mathbf{x}_k)\|^2$ sur l'exécution (la métrique de l'itéré aléatoire) que son minimum (le meilleur itéré), affiche leurs pentes log-log en fonction de $K$, et trace la courbe de l'itéré aléatoire à côté d'une pente de référence égale à $-1/2$.

<!--en:c2182db9-->
Lorsque le budget est multiplié par $64$, la métrique de l'itéré aléatoire chute d'un facteur d'environ $12$ (typiquement entre $9$ et $16$ selon les exécutions), ce qui correspond à une pente log-log proche de $-0.6$. C'est légèrement plus raide que la borne supérieure $-1/2$ du théorème, comme attendu. Le meilleur itéré décroît beaucoup plus vite, avec une pente d'environ $-1$ ou plus raide encore, mais comme nous l'avons noté plus haut, un algorithme qui n'observe que des gradients bruités n'a aucun moyen de l'identifier.

<!--en:57adbd24-->
## Réduction de variance

<!--en:50a04b06-->
### Variables de contrôle

<!--en:44a8c81e-->
Faire décroître la taille du pas élimine le plancher de bruit en réduisant $\eta$, mais uniquement au prix d'un ralentissement à une vitesse algébrique. Lorsque l'objectif est une somme *finie* sur $n$ exemples, une seconde option s'offre à nous : éliminer le bruit du gradient lui-même. Au minimiseur $\mathbf{x}^\star$, le gradient complet s'annule, alors que les gradients individuels par exemple $\nabla f_i(\mathbf{x}^\star)$ ne s'annulent généralement pas, et ces gradients composants non nuls constituent précisément le bruit qu'une taille de pas constante continue d'injecter.

<!--en:4502628c-->
Un régime important ne nécessite aucun correctif. Si un modèle interpole l'ensemble d'entraînement (en ajustant chaque exemple avec une perte nulle), alors chaque $\nabla f_i(\mathbf{x}^\star)$ s'annule au minimiseur, et la SGD à pas constant sur un objectif fortement convexe converge linéairement sans plancher de bruit (exercice :exref:`ex_mdl-stochastic-gradient-methods-interpolation`). Les grands réseaux de neurones interpolent souvent leur ensemble d'entraînement, ce qui contribue à expliquer pourquoi la SGD à pas constant y obtient de bien meilleurs résultats que ne le prédit le plancher de bruit additif.

<!--en:ed1bdd42-->
Lorsque les gradients composants ne s'annulent pas en $\mathbf{x}^\star$, nous devons compenser directement leur variance. Une astuce classique de Monte-Carlo le permet : à l'estimateur bruité $\nabla f_i(\mathbf{x})$, retranchons une variable aléatoire corrélée dont nous connaissons la moyenne exacte, puis rajoutons cette moyenne. Une telle correction s'appelle une **variable de contrôle** (control variate) ; nous la retrouverons dans la ligne de base des méthodes de gradient de politique (:numref:`sec_baselines`). Sur une somme finie, une variable de contrôle naturelle est le gradient $\nabla f_i(\tilde{\mathbf{x}})$ du même exemple évalué en un point de référence enregistré $\tilde{\mathbf{x}}$, dont la moyenne sur tous les $i$ n'est autre que le gradient complet $\nabla f(\tilde{\mathbf{x}})$, calculé une fois par passage sur le jeu de données. On obtient ainsi l'estimateur **SVRG** (stochastic variance-reduced gradient) :cite:`Johnson.Zhang.2013`,

<!--en:006d52a0-->
En d'autres termes, SVRG part du gradient complet exact au point de référence et l'ajuste selon la variation du gradient d'un seul exemple entre $\tilde{\mathbf{x}}$ et $\mathbf{x}$. Pour un indice $i$ tiré uniformément, l'estimateur demeure sans biais,

<!--en:f2883d79-->
tandis que sa variance tend vers zéro à mesure que l'itéré et le point de référence convergent.

<!--en:5381b9e7-->
**Proposition (la variance de SVRG est bornée par la distance au point de référence).** *Si chaque composante $f_i$ admet un gradient $L_i$-lipschitzien et si $L_{\max} = \max_i L_i$, alors pour un indice $i$ tiré uniformément,*

<!--en:5a05afbe-->
**Démonstration.** Le membre de gauche est la variance du vecteur aléatoire $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})$, dont l'espérance vaut $\nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}})$. Comme la variance de tout vecteur aléatoire est inférieure ou égale à son moment d'ordre deux, la première inégalité s'ensuit immédiatement. L'application de la borne $L_i$-lipschitzienne à chaque terme du moment d'ordre deux donne la seconde inégalité. $\blacksquare$

<!--en:7fa77dc6-->
Puisque la puissance du bruit est majorée par un multiple de $\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$, elle s'annule automatiquement lorsque $\mathbf{x}$ et $\tilde{\mathbf{x}}$ s'approchent tous deux de $\mathbf{x}^\star$, supprimant le plancher de bruit même à taille de pas constante. Intuitivement, évaluer le même exemple en deux points proches produit des gradients affectés d'un bruit quasi identique ; prendre leur différence annule ce bruit commun tout en conservant la faible variation réelle du gradient.

<!--en:3214065c-->
### SVRG et SAGA

<!--en:3c760daa-->
Pour que la borne de l':eqref:`eq_mdl-opt-svrg-variance` continue de diminuer, le point de référence doit périodiquement rattraper l'itéré ; or recalculer un gradient complet à chaque pas irait à l'encontre de l'objectif même de l'optimisation stochastique. SVRG résout ce dilemme en fonctionnant par époques. Au début de chaque époque, il enregistre l'itéré courant comme point de référence $\tilde{\mathbf{x}}$ et calcule son gradient complet $\nabla f(\tilde{\mathbf{x}})$. Il effectue ensuite $m$ mises à jour internes $\mathbf{x} \leftarrow \mathbf{x} - \eta\, \tilde{\mathbf{g}}_i(\mathbf{x})$ avec de nouveaux indices aléatoires, puis choisit le dernier itéré interne comme nouveau point de référence. Une époque coûte donc $n + 2m$ évaluations de gradients individuels. :citet:`Johnson.Zhang.2013` (théorème 1) démontrent que si chaque $f_i$ est convexe à gradient $L_{\max}$-lipschitzien, si $f$ est $\mu$-fortement convexe, si $\eta < 1/(4L_{\max})$ et si $m$ est assez grand pour que le facteur de contraction par époque soit strictement inférieur à un, alors la sous-optimalité espérée $\mathbb{E}[f(\tilde{\mathbf{x}})] - f^\star$ décroît géométriquement avec le nombre d'époques. (Le théorème sélectionne un itéré interne aléatoire comme point de référence suivant ; notre implémentation utilise le dernier itéré, qui se comporte de manière similaire en pratique.)

<!--en:6153c599-->
Nous testons SVRG sur la régression ridge, une somme finie fortement convexe avec $f_i(\mathbf{x}) = \tfrac12(\mathbf{a}_i^\top\mathbf{x} - y_i)^2 + \tfrac{0.1}{2}\|\mathbf{x}\|^2$, $n = 300$ exemples et $d = 12$ paramètres. Son minimiseur exact résout les équations normales, et chaque gradient composant est $L_i$-lipschitzien avec $L_i = \|\mathbf{a}_i\|^2 + 0.1$. La cellule ci-dessous génère les données, définit les gradients individuels et le gradient complet, puis affiche $L_{\max}$ ainsi que le plafond théorique de la taille du pas $1/(4L_{\max})$.

<!--en:99ec77a2-->
Selon les tirages aléatoires des données, $L_{\max}$ se situe typiquement entre $25$ et $40$, ce qui place le plafond théorique de la taille du pas $1/(4L_{\max})$ approximativement entre $0.006$ et $0.01$.

<!--en:d800ba14-->
Comparons ensuite SVRG ($m = n$) à la SGD à un seul exemple pour la même taille de pas constante $\eta = 0.02$ (plus du double de la borne du théorème) sur $12$ époques coûtant chacune $3n$ évaluations de gradients par exemple. Nous testons également sur la SGD notre formule antérieure du plancher quadratique : son écart de perte en régime stationnaire doit être égal à la somme des termes $\eta\sigma_i^2/(2(2 - \eta\lambda_i))$ sur les vecteurs propres de la hessienne, où $\sigma_i^2$ désigne la variance des gradients individuels en $\mathbf{x}^\star$ le long du vecteur propre $i$.

<!--en:8c40b589-->
La SGD décroît d'abord rapidement avant de plafonner à quelques multiples de $10^{-2}$, exactement là où notre formule du plancher le prédit. D'une exécution à l'autre, le plateau mesuré se situe entre environ $10\%$ en dessous et $40\%$ au-dessus de la prédiction, un peu plus souvent au-dessus qu'en dessous car la formule n'évalue la variance du gradient qu'en $\mathbf{x}^\star$, tandis que les gradients individuels se dispersent légèrement davantage loin du minimiseur. SVRG part derrière et termine loin devant. Après sa première époque (qui n'effectue que $n$ pas internes ancrés au point de départ), son écart dépasse encore celui de la SGD. À partir de l'époque $2$, en revanche, il est divisé d'un facteur d'environ huit par époque (entre cinq et treize selon les exécutions), atteignant $10^{-13}$ à $10^{-8}$ dès l'époque $12$. Notons qu'il parvient à cette convergence linéaire pour une taille de pas supérieure au double de la limite du théorème, montrant que la condition théorique sur le pas est suffisante et non nécessaire. Gardons à l'esprit les trois hypothèses à l'origine de ce gain : une somme finie, plusieurs passages sur celle-ci et la forte convexité pour obtenir une vitesse linéaire. Sur un flux de données où chaque exemple n'est observé qu'une seule fois, il n'existe pas de somme finie dont on puisse enregistrer un point de référence.

<!--en:25b7e2e5-->
**SAGA** :cite:`Defazio.Bach.Lacoste-Julien.2014` évite complètement les passages périodiques complets en remplaçant le point de référence par une table $\mathbf{t}_1, \ldots, \mathbf{t}_n$ qui conserve le dernier gradient évalué pour chaque exemple. À chaque pas, il forme l'estimateur $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n\sum_j \mathbf{t}_j$, puis remplace $\mathbf{t}_i$ par $\nabla f_i(\mathbf{x})$. SAGA ne calcule qu'un seul nouveau gradient individuel par pas, au prix du stockage de $n \times d$ nombres (ou d'un seul scalaire par exemple pour les modèles linéaires généralisés ; voir l'exercice :exref:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`).

<!--en:41a6b8c6-->
Sur les réseaux de neurones profonds, malheureusement, ni SVRG ni SAGA n'ont apporté de gains constants : la variable de contrôle devient vite obsolète lorsque le paysage de perte évolue rapidement ou lorsque l'augmentation de données perturbe chaque exemple à chaque passage. Parallèlement, une seconde limitation nous accompagne depuis la vallée mal conditionnée : toutes les méthodes de cette section appliquent une unique taille de pas globale à l'ensemble des coordonnées, forçant la direction la plus raide de notre exemple fil conducteur à plafonner $\eta$ à $2/1000$. Dans la section suivante, nous levons ce goulet d'étranglement en laissant chaque coordonnée adapter sa propre taille de pas à partir des gradients qu'elle a observés.

<!--en:30ac03ff-->
## Résumé

<!--en:c8f63e5d-->
Un gradient de mini-lot de taille $b$ est un estimateur sans biais de $\nabla f$ dont la puissance de bruit vaut $\operatorname{tr}\boldsymbol{\Sigma}/b$. Sur une fonction quadratique, une taille de pas fixe $\eta$ conduit géométriquement le moment d'ordre deux de chaque coordonnée, au taux $(1 - \eta\lambda)^2$, vers le plancher de bruit $\eta\sigma^2/(\lambda(2 - \eta\lambda))$, et les planchers de perte par coordonnée $\eta\sigma^2/(2(2 - \eta\lambda))$ s'additionnent sur l'ensemble des dimensions. Comme le plancher croît linéairement avec $\eta$ tandis que le régime transitoire se contracte plus vite lorsque $\eta$ est grand, aucun pas constant n'atteint le minimiseur, et toutes les techniques de cette section gèrent ce compromis. Un programme de Robbins–Monro supprime ce plancher, $\eta_k = c/k$ n'atteignant $O(1/k)$ que lorsque $c > 1/(2\mu)$. Sur un budget fixé de $K$ pas, un pas constant $\eta \propto 1/\sqrt{K}$ garantit $DG/\sqrt{K}$ pour l'itéré moyenné sur des pertes convexes et $O(\sigma\sqrt{L\Delta/K})$ pour l'espérance du carré de la norme du gradient en un itéré aléatoire sur des pertes non convexes lisses. Enfin, sur une somme finie, la variable de contrôle de SVRG reste sans biais avec une variance au plus égale à $L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$, ce qui permet à une taille de pas fixe de converger linéairement sur les problèmes fortement convexes.

<!--en:2294243a-->
## Exercices

<!--en:00e82327-->
1. [code] **Échelle de bruit et taille de lot critique.** ● De combien un pas de mini-lot abaisse-t-il la perte, et comment ce gain dépend-il de $b$ ? Notez $\mathbf{g} = \nabla f(\mathbf{x})$ et $\mathbf{H} = \nabla^2 f(\mathbf{x})$, et approchez la perte après le pas $\mathbf{x} - \eta\,\hat{\mathbf{g}}_b$ de l':eqref:`eq_mdl-opt-minibatch` par son développement de Taylor à l'ordre deux en $\mathbf{x}$. L'analyse suit :citet:`McCandlish.Kaplan.Amodei.ea.2018`.
    1. Utilisez la covariance $\boldsymbol{\Sigma}/b$ de $\hat{\mathbf{g}}_b$, établie dans la démonstration de l':eqref:`eq_mdl-opt-variance`, pour montrer que la perte espérée après le pas est minimisée par $\eta_{\textrm{opt}}(b) = \eta_{\max} / (1 + B_{\textrm{noise}}/b)$, avec une amélioration espérée égale à $\Delta_{\max} / (1 + B_{\textrm{noise}}/b)$, où

       $$
       \eta_{\max} = \frac{\|\mathbf{g}\|^2}{\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       \Delta_{\max} = \frac{\|\mathbf{g}\|^4}{2\,\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       B_{\textrm{noise}} = \frac{\operatorname{tr}(\mathbf{H} \boldsymbol{\Sigma})}{\mathbf{g}^\top \mathbf{H} \mathbf{g}}.
       $$

    1. La règle de mise à l'échelle linéaire proposée par :citet:`Goyal.Dollar.Girshick.ea.2017` multiplie $\eta$ par le même facteur que $b$. Pour quelles valeurs de la taille du lot cette règle découle-t-elle de $\eta_{\textrm{opt}}(b)$ ? Que gagne un lot plus grand par pas une fois que $b \gg B_{\textrm{noise}}$ ?
    1. Lorsque $\mathbf{H}$ est proportionnelle à l'identité, $B_{\textrm{noise}}$ se réduit à $B_{\textrm{simple}} = \operatorname{tr}\boldsymbol{\Sigma} / \|\mathbf{g}\|^2$, l'échelle de bruit du gradient $b_{\textrm{noise}}$ introduite dans le texte. Calculez $B_{\textrm{simple}}$ et $B_{\textrm{noise}}$ pour le problème de régression logistique de cette section en $\mathbf{x} = \mathbf{0}$, puis après $5$, $10$ et $20$ pas de gradient complet avec $\eta = 0.5$, en utilisant `example_grads` et la hessienne $\mathbf{H}(\mathbf{x}) = \frac1n \sum_i s_i(1 - s_i)\,\mathbf{a}_i \mathbf{a}_i^\top + 0.1\,\mathbf{I}$ avec $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$. Comment l'échelle de bruit évolue-t-elle à mesure que les itérés s'approchent de l'optimum ? Considérez $B_{\textrm{noise}}$ comme la taille du lot critique séparant les deux régimes de (b). Comment la taille du lot devrait-elle évoluer au cours d'un entraînement ?
   :exlabel:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl`

<!--en:a4e9acd2-->
1. [code] **La constante d'un programme en $1/k$.** ●● Le texte a déterminé au premier ordre la constante $A$ de l':eqref:`eq_mdl-opt-one-over-k-constant`. Cet exercice rend ce calcul rigoureux et l'applique à l'exemple fil conducteur.
    1. Soit $t = k + k_0$ et supposez $u_{k+1} \le (1 - a/t)\, u_k + q/t^2$ pour tout $k \ge 0$, avec $a > 1$, $q > 0$, $u_k \ge 0$ et $k_0 \ge a$. Démontrez par récurrence que $u_k \le \nu/(k + k_0)$ avec $\nu = \max\{q/(a - 1),\ k_0 u_0\}$. (Indication : $1 - a/t \ge 0$ et $1/t - 1/t^2 \le 1/(t + 1)$.)
    1. Appliquez ce lemme à la récurrence $e_{k+1} = (1 - c\mu/t)^2 e_k + c^2\sigma^2/t^2$. Montrez que $(1 - c\mu/t)^2 \le 1 - (2c\mu - (c\mu)^2/k_0)/t$ pour $t \ge k_0$, de sorte que tout choix vérifiant $2c\mu > 1$ donne $e_k = O(1/k)$ dès que $k_0$ est assez grand. Identifiez $a$ et $q$, puis montrez que $q/(a - 1) \to A$ lorsque $k_0 \to \infty$.
    1. Pour $2c\mu < 1$, montrez que $e_k = \Theta(k^{-2c\mu})$ à partir du produit $\prod_{j<k}(1 - c\mu/(j + k_0))^2$ et de la somme de bruit déroulée.
    1. Itérez la récurrence avec $\mu = \sigma = 1$, $k_0 = 10$ et $e_0 = 1$ jusqu'à $k = 10^6$ pour $c \in \{0.1, 0.25, 0.5, 1, 2\}$. Indiquez la pente log-log entre $k = 10^5$ et $10^6$ ainsi que la valeur de $k\, e_k$ en $10^6$. Qu'est-ce qui coûte le plus cher : une constante égale au double du minimiseur de $A$ ou à sa moitié ?
    1. Sur l'exemple fil conducteur $\tfrac12(x_1^2 + 1000\,x_2^2)$ avec un bruit unitaire par coordonnée, la stabilité au premier pas impose $c/k_0 < 2/1000$. Prenez $c = 1/\mu = 1$, $k_0 = 1000$, $\mathbf{x}_0 = (1, 1)$ et $K = 10^4$. Calculez la perte espérée à l'aide de la récurrence à deux coordonnées (elle vaut environ $4.2 \times 10^{-3}$) et comparez-la au pas constant $\eta = 10^{-3}$ ($7.5 \times 10^{-4}$) ainsi qu'à la décroissance cosinus partant du même $\eta_0$ ($1.0 \times 10^{-4}$). Quelle coordonnée la décroissance en $1/k$ prive-t-elle de progrès, et pourquoi le nombre de conditionnement réapparaît-il dans $k_0$ ?
   :exlabel:`ex_mdl-gradient-based-optimization-one-over-k-constant`

<!--en:113e341b-->
1. [code] **Boucle interne de SVRG et SAGA.** Utilisez les données de régression ridge ainsi que les fonctions `component_grad`, `full_grad_sum` et `objective` de cette section avec un budget de $36n = 10{,}800$ évaluations de gradients individuels, soit le budget correspondant aux $12$ époques présentées dans la cellule SVRG. Évaluez chaque exécution par le nombre d'évaluations nécessaires pour faire passer l'écart sous $10^{-10}$, en vérifiant une fois par époque.
    1. Faites tourner la boucle interne sur $m$ pas, de sorte qu'une époque coûte $n + 2m$ évaluations, et faites varier $m \in \{10, 30, 75, 300, 1200\}$ pour $\eta \in \{0.01, 0.02\}$. Quel choix de $m$ est le meilleur pour chaque taille de pas ? Expliquez le compromis entre l'amortissement du gradient au point de référence et l'obsolescence de la variable de contrôle, ainsi que la raison pour laquelle le meilleur $m$ évolue avec $\eta$.
    1. Implémentez SAGA : conservez une table contenant le gradient le plus récent de chaque exemple, initialisée en $\mathbf{x}_0$ pour un coût de $n$ évaluations, et utilisez $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n \sum_j \mathbf{t}_j$ comme estimateur, où $\mathbf{t}_i$ désigne l'entrée de la table associée à l'exemple $i$. Comparez SAGA à la meilleure exécution de SVRG pour les deux tailles de pas. Combien de nombres la table contient-elle pour ce problème, et combien suffiraient si vous ne stockiez que le scalaire $\mathbf{a}_i^\top\mathbf{x} - y_i$ par exemple ?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`

<!--en:2fa32718-->
1. **Estimateurs de gradient biaisés.** ● Conservez la borne de variance de l':eqref:`eq_mdl-opt-sgd-oracle`, désormais mesurée autour de la moyenne conditionnelle, mais remplacez l'absence de biais par $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k$ avec $\|\boldsymbol{\delta}_k\| \le \delta$.
    1. Reprenez la démonstration de l':eqref:`eq_mdl-opt-ghadimi-lan` pour $\eta \le 1/L$ et montrez que

       $$\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right] \;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2 + \delta^2.$$

       Utilisez $L\eta \le 1$ sur le terme $\tfrac{L\eta^2}{2}\|\nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k\|^2$ avant de le développer.
    1. Montrez que le terme $\delta^2$ ne peut pas être éliminé : donnez une fonction unidimensionnelle $f$ et un biais constant pour lesquels la SGD avec $\sigma = 0$ converge vers un point où $|f'|^2 = \delta^2$.
    1. Un unique mini-lot tiré uniformément sans remise reste un estimateur sans biais du gradient complet. Lesquels des estimateurs suivants sont biaisés en ce sens : le gradient d'un exemple lors d'un pas de remélange aléatoire (:numref:`sec_sgd`), qui parcourt chaque exemple une fois par époque dans un nouvel ordre aléatoire ; un gradient stochastique écrêté à une norme maximale fixe ; le gradient évalué en l'itéré situé $\tau$ pas plus tôt, comme dans l'entraînement asynchrone ?
   :exlabel:`ex_mdl-stochastic-gradient-methods-biased-estimators`

<!--en:e19e5fb3-->
1. [code] **Moyennage des itérés.** ● :citet:`Polyak.Juditsky.1992` ont montré que moyenner les itérés d'une exécution à pas lentement décroissant ou constant permet d'atteindre la meilleure constante possible. Considérez le modèle scalaire à pas constant $\eta \in (0, 2/\lambda)$, initialisé dans sa distribution stationnaire.
    1. Montrez que $\textrm{Cov}(x_j, x_k) = V\rho^{|j - k|}$.
    1. Montrez que la moyenne $\bar{x}_K = \frac1K \sum_{k<K} x_k$ vérifie $\mathbb{E}[\bar{x}_K^2] = \frac{V}{K}\cdot\frac{1 + \rho}{1 - \rho} - O(K^{-2})$, et que $V(1 + \rho)/(1 - \rho) = \sigma^2/\lambda^2$ pour tout $\eta$ de cet intervalle : au premier ordre, l'itéré moyenné ne dépend pas du pas.
    1. Vérifiez-le par simulation avec $K = 2000$ et $4{,}000$ exécutions pour $\eta = 0.3$ et $\eta = 0.1$, avec $\lambda = \sigma = 1$. Vous devriez trouver $\mathbb{E}[\bar{x}_K^2] \approx 5 \times 10^{-4}$ dans les deux cas, contre des planchers du dernier itéré égaux à $0.18$ et $0.053$.
    1. Lorsqu'on part plutôt de $x_0 = 3$, la moyenne garde la mémoire du régime transitoire. Montrez que sa contribution à $\mathbb{E}[\bar{x}_K^2]$ vaut environ $(x_0/(\eta\lambda K))^2$, et déterminez quand il est préférable de ne moyenner que la seconde moitié de l'exécution.
    1. Comparez avec le meilleur programme en $1/k$, dont la constante vaut $A = \sigma^2/\mu^2$. Qu'exige chacune des deux voies menant à la vitesse $\sigma^2/(\mu^2 K)$ ?
   :exlabel:`ex_mdl-stochastic-gradient-methods-iterate-averaging`

<!--en:7e4cfcab-->
1. [code] **Interpolation et convergence linéaire.** ●● Supposez que chaque $f_i$ soit convexe à gradient $L_i$-lipschitzien, que $f$ soit $\mu$-fortement convexe et que toutes les $f_i$ atteignent leur minimum au même point $\mathbf{x}^\star$, comme lorsqu'un modèle ajuste exactement chaque exemple d'entraînement. L'analyse suit :citet:`Vaswani.Bach.Schmidt.2019`.
    1. Montrez que $\mathbb{E}_i\|\nabla f_i(\mathbf{x})\|^2 \le 2L_{\max}(f(\mathbf{x}) - f^\star)$. (Indication : une fonction convexe $L$-lisse $h$ minimisée en $\mathbf{x}^\star$ vérifie $\|\nabla h(\mathbf{x})\|^2 \le 2L(h(\mathbf{x}) - h(\mathbf{x}^\star))$.)
    1. Déduisez-en que la SGD à un seul exemple avec un pas constant $\eta \le 1/L_{\max}$ vérifie $\mathbb{E}\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2 \le (1 - \eta\mu)\,\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$, soit une convergence linéaire sans plancher. Que vaut $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ dans ce cas ?
    1. Vérifiez ce résultat sur les moindres carrés avec $n = 50$ exemples et $d = 100$ paramètres, $\eta = 1/L_{\max}$ et $\mathbf{x}_0 = \mathbf{0}$. Les itérés demeurent dans l'espace engendré par les lignes de $\mathbf{A}$, où $f$ est fortement convexe, de sorte que (b) s'y applique. Montrez que l'écart décroît linéairement avec des étiquettes cohérentes mais aussi avec des étiquettes corrompues par un bruit d'écart-type $0.5$, et expliquez pourquoi ce bruit n'a pas d'incidence ici.
    1. Répétez l'expérience avec $n = 200$ et $d = 100$. Désormais, les étiquettes bruitées font réapparaître le plancher. Pourquoi ?
   :exlabel:`ex_mdl-stochastic-gradient-methods-interpolation`

<!--en:f363d5b5-->
[Discussions](https://d2l.discourse.group/t/36859)

<!--en:a462aad3-->
Méthodes de gradient stochastique<br>**Variance par mini-lots · plancher de bruit stationnaire · décroissance de Robbins–Monro · vitesses à budget fixe · réduction de variance**

<!--en:d371db32-->
::: {.slide title="Pourquoi le bruit de mini-lot change la question d'optimisation"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:ce6c5c4d-->
L'entraînement d'un modèle de fondation sur $n = 10^9$ exemples n'évalue jamais le gradient exact $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$ :

<!--en:0284c14c-->
- **Coût des gradients exacts :** atteindre six chiffres de précision sur $\tfrac12(x_1^2 + 1000\,x_2^2)$ demande $\approx 7{,}000$ pas en lot complet, soit $7 \times 10^{12}$ évaluations d'exemples.

<!--en:e6d49404-->
- **Raccourci par mini-lot :** moyenner sur un mini-lot aléatoire $\mathcal{B}$ de taille $b = 256$ coûte environ $4 \times 10^6$ fois moins cher par pas et pointe en moyenne dans la bonne direction.

<!--en:e5ddccb6-->
- **Prix du bruit de gradient :** sur $f(x) = \tfrac12 x^2$ avec un bruit de gradient de variance unité et un pas constant $\eta = 0.1$, l'itéré ne converge jamais vers $x^\star = 0$.

<!--en:2312c6a9-->
- Son carré moyen se stabilise au contraire en $\mathbb{E}[x_k^2] \to \frac{0.1}{1.9} \approx 0.053$, errant indéfiniment à une distance $\approx 0.23$ du minimum.

<!--en:09729137-->
Le bruit de gradient déplace la question centrale : non plus *combien de pas* demande un optimiseur, mais *jusqu'à quelle proximité du minimum* conduisent un pas et un budget donnés.

<!--en:c40a7d86-->
::: {.slide title="Gradients sur mini-lot et loi de variance en 1/b"}

<!--en:6c734e16-->
[Statistiques des mini-lots]{.kicker}

<!--en:32a924db-->
Pour $b$ gradients d'exemples indépendants de covariance individuelle $\boldsymbol{\Sigma}$, la moyenne sur mini-lot $\hat{\mathbf{g}}_b(\mathbf{x}) = \frac{1}{b}\sum_{i \in \mathcal{B}}\nabla f_i(\mathbf{x})$ est sans biais et de variance :

<!--en:73030be0-->
- **Loi d'amplitude en racine carrée :** l'amplitude quadratique moyenne du bruit décroît en $1/\sqrt{b}$, de sorte que réduire le bruit d'un facteur $10\times$ exige des lots $100\times$ plus grands.

<!--en:b8f12646-->
- **Échelle du bruit de gradient :** signal et bruit ont même puissance pour $b_{\mathrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f(\mathbf{x})\|^2$.

<!--en:742f5caa-->
::: {.slide title="Vérification empirique de la loi de bruit en 1/b"}

<!--en:6c734e16-2-->
[Statistiques des mini-lots]{.kicker}

<!--en:5d112051-->
Sur une régression logistique régularisée en $\ell_2$ ($n = 200$ exemples, $d = 5$ caractéristiques) évaluée en $\mathbf{x} = \mathbf{0}$, la puissance de bruit d'un exemple vaut $\operatorname{tr}\boldsymbol{\Sigma} \approx 1.1$, et $10{,}000$ mini-lots aléatoires par taille épousent $\operatorname{tr}\boldsymbol{\Sigma}/b$ à toutes les échelles :

<!--en:59e01eb8-->
Le tirage sans remise (mélange standard par époque) multiplie cette variance par le facteur de population finie $(n - b)/(n - 1)$, très proche de $1$ dès que $b \ll n$.

<!--en:7c59f2d0-->
::: {.slide title="Récurrence exacte du moment d'ordre deux sous bruit de gradient"}

<!--en:ee17cedc-->
[Le plancher de bruit]{.kicker}

<!--en:93bb3ed2-->
Sur un mode scalaire $f(x) = \tfrac12\lambda x^2$ muni du gradient bruité $g_k = \lambda x_k + \xi_k$ ($\mathbb{E}[\xi_k \mid x_k] = 0, \mathbb{E}[\xi_k^2 \mid x_k] = \sigma^2$), le moment d'ordre deux $e_k = \mathbb{E}[x_k^2]$ vérifie ($\rho = 1 - \eta\lambda$) :

<!--en:e775cb25-->
- **Injection orthogonale du bruit :** le terme croisé $\mathbb{E}[x_k\xi_k] = 0$ s'annule par espérance conditionnelle.

<!--en:58698df9-->
- **Bilan physique :** chaque pas contracte la variance existante d'un facteur $\rho^2$ tout en injectant une nouvelle puissance de bruit $\eta^2\sigma^2$.

<!--en:895d9304-->
::: {.slide title="Trajectoire sous forme fermée et boule de bruit stationnaire"}

<!--en:ee17cedc-2-->
[Le plancher de bruit]{.kicker}

<!--en:2a555e82-->
Lorsque $0 < \eta < 2/\lambda$ ($|\rho| < 1$), la récurrence linéaire $e_{k+1} = \rho^2 e_k + \eta^2\sigma^2$ admet un unique point fixe stationnaire $V = \rho^2 V + \eta^2\sigma^2$ :

<!--en:fc29bf0b-->
- **Le plancher de bruit stationnaire :**
  $$V = \frac{\eta^2\sigma^2}{1 - \rho^2} = \frac{\eta\,\sigma^2}{\lambda(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:d55cb483-->
- **Dynamique à deux phases :** un terme transitoire déterministe $\rho^{2k}(e_0 - V)$ décroît géométriquement vers une **boule de bruit** stationnaire de rayon quadratique moyen $\sqrt{V} \propto \sqrt{\eta}$.

<!--en:413c96fb-->
::: {.slide title="Planchers de perte additifs et mise à l'échelle linéaire selon le lot"}

<!--en:ee17cedc-3-->
[Le plancher de bruit]{.kicker}

<!--en:dc11521d-->
En apprentissage profond, c'est l'écart de sous-optimalité en espérance $\mathbb{E}[f(\mathbf{x}_k)] - f^\star$ qui importe plutôt que la distance sur les paramètres :

<!--en:eab309cc-->
- **Élimination de la courbure dans le plancher de perte :** pour un mode scalaire $f(x) = \tfrac12\lambda x^2$, multiplier $V$ par $\tfrac12\lambda$ élimine $\lambda$ dans le régime des petits pas ($\eta\lambda \ll 1$) :
  $$\mathbb{E}[f(x_\infty)] = \tfrac12\lambda V = \frac{\eta\,\sigma^2}{2(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{4}$$
  Les directions plus plates laissent l'itéré s'éloigner davantage ($\propto 1/\lambda$), très exactement du facteur dont leur platitude atténue la perte ($\propto \lambda$).

<!--en:e409ef6b-->
- **Sommation sur les $d$ modes propres :** sur $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ avec covariance sur mini-lot $\boldsymbol{\Sigma}/b$, la somme des variances modales vaut $\sum_{i=1}^d \sigma_i^2 = \operatorname{tr}\boldsymbol{\Sigma}/b$, ce qui donne le plancher total de perte en espérance :
  $$\mathbb{E}[f(\mathbf{x}_\infty)] = \sum_{i=1}^d \frac{\eta\,\sigma_i^2}{2(2 - \eta\lambda_i)} \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}}{4b}$$

<!--en:8d130fd2-->
- **Règle de mise à l'échelle linéaire :** comme le plancher ne dépend de $(\eta, b)$ qu'à travers $\eta/b$, doubler la taille du lot $b$ ou diviser par deux le taux d'apprentissage $\eta$ abaisse le plancher de bruit exactement du même facteur.

<!--en:e1e2f17c-->
::: {.slide title="Vitesse et précision sur la vallée à κ = 1000"}

<!--en:44c0ed7b-->
[Exemple fil conducteur]{.kicker}

<!--en:e5afd9ac-->
Sur $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ avec $\eta = 1/L = 10^{-3}$ et un bruit unité ($\sigma_1^2 = \sigma_2^2 = 1$) :

<!--en:13ffae0c-->
- **Mode plat ($\lambda_1 = 1$) :** se contracte à $\rho_1 = 0.999$, mettant $\approx 3{,}450$ pas à amortir son transitoire jusqu'au plancher $\tfrac12\lambda_1 V_1 = 2.5 \times 10^{-4}$ ($33\%$).

<!--en:0a75a11d-->
- **Mode raide ($\lambda_2 = 1000$) :** se contracte en $1$ pas ($\rho_2 = 0$), mais comme $2 - \eta\lambda_2 = 1$, il contribue à hauteur de $\tfrac12\lambda_2 V_2 = 5.0 \times 10^{-4}$ ($67\%$ du plancher de perte total de $7.5 \times 10^{-4}$).

<!--en:97154522-->
::: {.slide title="Franchir le plancher : les conditions de Robbins–Monro"}

<!--en:b4e3c4d2-->
[Décroissance du pas]{.kicker}

<!--en:63b1de23-->
Pour franchir le plancher de bruit du pas constant, un programme décroissant $\eta_k \to 0$ doit équilibrer deux séries :

<!--en:6dfdf5d9-->
- **Portée infinie ($\sum \eta_k = \infty$) :** garantit que l'itéré peut parcourir une distance arbitrairement grande depuis $\mathbf{x}_0$ pour rejoindre $\mathbf{x}^\star$.

<!--en:1fafee8b-->
- **Bruit cumulé fini ($\sum \eta_k^2 < \infty$) :** garantit que la variance totale injectée $\sigma^2\sum \eta_k^2$ demeure finie (condition vérifiée par $\eta_k = c/(k + k_0)$).

<!--en:8825d460-->
::: {.slide title="Pas fixes face à la décroissance en 1/k sur la régression logistique"}

<!--en:b4e3c4d2-2-->
[Décroissance du pas]{.kicker}

<!--en:4fcddd80-->
Sur le problème de référence de régression logistique régularisée en $\ell_2$ ($n = 200, d = 5, b = 8$), comparaison des pas constants $\eta = 0.8$ et $\eta = 0.4$ au programme décroissant $\eta_k = 0.8 / (1 + k/100)$ :

<!--en:580c606e-->
- Diviser le pas constant par deux de $0.8$ à $0.4$ réduit de moitié le plateau asymptotique de perte (confirmant $V \propto \eta$ sur un objectif non quadratique), tandis que le programme en $1/k$ descend $20\times$–$90\times$ plus bas et poursuit sa décroissance.

<!--en:b3c76e56-->
::: {.slide title="Pourquoi la constante c d'un programme en c/k est critique"}

<!--en:b4e3c4d2-3-->
[Décroissance du pas]{.kicker}

<!--en:a5256da1-->
Injecter $\eta_k = c/t$ ($t = k + k_0$) dans la récurrence du moment d'ordre deux donne :

<!--en:042f1b7d-->
- **Seuil critique ($2c\mu > 1$) :** identifier $e_k \approx A/t$ fournit $A = \frac{c^2\sigma^2}{2c\mu - 1}$, minimisé en $c^\star = 1/\mu$ ($e_k \approx \frac{\sigma^2}{\mu^2 k}$).

<!--en:7270ed55-->
- **Ralentissement catastrophique ($2c\mu < 1$) :** les pas diminuent plus vite que l'itéré ne se contracte, dégradant la vitesse en $\Theta(k^{-2c\mu})$.

<!--en:2f44c245-->
::: {.slide title="Sensibilité des programmes en 1/k et nombre de conditionnement"}

<!--en:b4e3c4d2-4-->
[Décroissance du pas]{.kicker}

<!--en:2632880f-->
Le seuil $2c\mu > 1$ explique pourquoi une décroissance brute en $1/k$ est fragile en apprentissage profond et pourquoi les chaînes d'entraînement modernes privilégient des décroissances plus lentes ou le moyennage des itérés :

<!--en:c29bfdf7-->
- **Constante optimale $c^\star = 1/\mu$ :** minimiser $A(c) = \frac{c^2\sigma^2}{2c\mu - 1}$ sur $c > \frac{1}{2\mu}$ sélectionne $c^\star = \frac{1}{\mu}$, atteignant le taux minimax $e_k \approx \frac{\sigma^2}{\mu^2 k}$.

<!--en:565d2ec2-->
- **Sensibilité asymétrique :** choisir $c$ deux fois trop grand ($c = 2/\mu$) n'augmente $A$ que de $33\%$ ($A = \frac{4}{3}\frac{\sigma^2}{\mu^2}$), alors que choisir $c$ quatre fois trop petit ($c = 1/(4\mu)$) dégrade l'exposant de $O(k^{-1})$ à $O(k^{-1/2})$.

<!--en:bb1d19ed-->
- **Retour du mauvais conditionnement via $k_0$ :** sur $\tfrac12(x_1^2 + 1000\,x_2^2)$, fixer $c = 1/\mu = 1$ pour le mode plat tout en imposant $\eta_0 = c/k_0 < 2/L = 2/1000$ pour le mode raide oblige à prendre $k_0 > 500$, privant le mode plat de progression initiale.

<!--en:1b54064e-->
::: {.slide title="Profils modernes de décroissance : cosinus et WSD"}

<!--en:11d04aca-->
[Programmes pratiques]{.kicker}

<!--en:1020a938-->
Sur un horizon d'entraînement fixé à $K$ pas à partir d'un taux d'apprentissage de base $\eta_0$, le préentraînement moderne privilégie des profils qui restent grands au début avant de décroître régulièrement jusqu'à zéro en $k = K$ :

<!--en:126fc50f-->
- **Décroissance cosinusoïdale :**
  $$\eta_k^{\mathrm{cos}} = \tfrac12\eta_0\left(1 + \cos\frac{\pi k}{K}\right)$$

<!--en:175ff53d-->
- **Échauffement–plateau–décroissance (WSD) :** maintient $\eta_0$ constant pendant $80\%$ du budget, puis décroît linéairement sur les $20\%$ restants, permettant de ramifier tout point de sauvegarde du plateau vers un horizon $K$ quelconque.

<!--en:2cfdde8d-->
::: {.slide title="Classer les profils de pas grâce à la récurrence exacte"}

<!--en:11d04aca-2-->
[Programmes pratiques]{.kicker}

<!--en:8e43cead-->
Comme $e_{k+1} = (1 - \eta_k\lambda)^2 e_k + \eta_k^2\sigma^2$ reste exact pas par pas pour toute suite variable $\eta_k$, on peut calculer la courbe exacte de perte en espérance $\mathbb{E}[f(x_k)] = \tfrac12\lambda e_k$ sur $K = 2000$ pas sans le moindre bruit d'échantillonnage :

<!--en:99c47225-->
- WSD demeure sur le plancher à pas constant ($0.0882$) pendant les $1{,}600$ premiers pas, puis chute d'un facteur $14.4\times$ durant son refroidissement linéaire de $400$ pas ; les profils cosinus et $c/(k+k_0)$ décroissent continûment jusqu'à atteindre $\approx 1.8 \times 10^{-3}$.

<!--en:8216e6dd-->
::: {.slide title="Budgets de calcul fixes : équilibre entre régime transitoire et bruit"}

<!--en:c0824b57-->
[Vitesses à budget fixe]{.kicker}

<!--en:e25f4053-->
Lorsque le budget de calcul $K$ est fixé à l'avance et que $\mu = 0$ (sans forte convexité), quel taux d'apprentissage constant $\eta$ minimise l'erreur finale ?

<!--en:b3b02a38-->
- **Structure universelle de borne à deux termes :**
  $$\text{Error}(K, \eta) \le \underbrace{\frac{\text{Initial Gap}}{\eta K}}_{\text{transient progress}} + \underbrace{\eta \cdot (\text{Noise Scale})}_{\text{stationary noise floor}}$$

<!--en:f510a72e-->
- **Mise à l'échelle optimale selon le budget :** équilibrer ces deux termes antagonistes sélectionne systématiquement $\eta^\star \propto 1/\sqrt{K}$, conduisant à une vitesse globale de convergence en $O(1/\sqrt{K})$.

<!--en:966e63b1-->
::: {.slide title="Démontrer le taux O(1/√K) pour la SGD convexe"}

<!--en:071badcc-->
[Démonstration convexe à budget fixe]{.kicker}

<!--en:0cf0e045-->
Pour $f$ convexe avec $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ et $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$, télescoper le développement de la distance et appliquer l'inégalité de Jensen à $\bar{\mathbf{x}}_K = \frac{1}{K}\sum_{k=0}^{K-1}\mathbf{x}_k$ donne :

<!--en:57187788-->
- **Pas minimax à budget fixe :** poser $\eta^\star = \frac{D}{G\sqrt{K}}$ égalise les deux termes et garantit $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ sans exiger de régularité.

<!--en:16621c28-->
::: {.slide title="SGD non convexe : la borne de stationnarité de Ghadimi–Lan"}

<!--en:6c18aace-->
[Démonstration non convexe à budget fixe]{.kicker}

<!--en:1b191a1e-->
Pour des réseaux de neurones non convexes, soit $f$ une fonction $L$-lisse avec $\Delta = f(\mathbf{x}_0) - f^\star$, et des gradients stochastiques vérifiant $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k)$ et $\mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \sigma^2$ :

<!--en:ce00f77f-->
- **Étape 1 : lemme de descente stochastique :** injecter $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$ dans la majoration quadratique de $L$-régularité et utiliser $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$ :
  $$\mathbb{E}\big[f(\mathbf{x}_{k+1}) \mid \mathbf{x}_k\big] \le f(\mathbf{x}_k) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{x}_k)\|^2 + \frac{L\eta^2\sigma^2}{2}$$

<!--en:3c3d4e79-->
- **Étape 2 : télescopage pour $\eta \le 1/L$ (d'où $1 - L\eta/2 \ge \tfrac12$) :** sommer sur $k = 0, \ldots, K-1$ et diviser par $\eta K / 2$ borne la moyenne du carré de la norme du gradient :
  $$\frac{1}{K}\sum_{k=0}^{K-1}\mathbb{E}\big[\|\nabla f(\mathbf{x}_k)\|^2\big] \le \frac{2\Delta}{\eta K} + L\eta\sigma^2$$

<!--en:58446edf-->
::: {.slide title="Pas non convexe optimal et complexité en échantillons"}

<!--en:6c18aace-2-->
[Démonstration non convexe à budget fixe]{.kicker}

<!--en:1a805b41-->
Renvoyer un itéré tiré uniformément $\mathbf{x}_R$ ($R \sim \mathrm{Uniform}\{0, \ldots, K-1\}$) avec $\eta^\star = \min\!\big(\frac{1}{L}, \sqrt{\frac{2\Delta}{L\sigma^2 K}}\big)$ certifie :

<!--en:f8f93e0b-->
- **Pourquoi un arrêt aléatoire ?** La SGD ne peut pas observer $\|\nabla f(\mathbf{x}_k)\|$ exactement pour sélectionner le meilleur itéré ; tirer $R$ transforme donc la moyenne temporelle en espérance.

<!--en:7f8afc9f-->
- **Complexité en échantillons en $O(1/\epsilon^4)$ :** réduire $\mathbb{E}\|\nabla f\|^2$ d'un facteur $100\times$ (abaissant le gradient quadratique moyen d'un facteur $10\times$) requiert $10^4\times$ plus de pas.

<!--en:fd43fb6a-->
::: {.slide title="Mesurer la vitesse non convexe sur un neurone tanh"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:332a7917-->
L'entraînement d'un modèle de régression non convexe à un seul neurone $f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \big(\tanh(\mathbf{a}_i^\top\mathbf{x}) - y_i\big)^2$ ($n = 64, d = 5$) avec $\eta = 0.5/\sqrt{K}$ pour des budgets $K \in \{125, 500, 2000, 8000\}$ suit la loi théorique en $K^{-1/2}$ :

<!--en:40a5f0df-->
- La métrique de l'itéré aléatoire $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2$ décroît avec une pente log-log $\approx -0.60$, suivant de près la garantie $-0.50$ dans le pire des cas.

<!--en:0094a7b9-->
::: {.slide title="Objectifs en somme finie et interpolation face au bruit"}

<!--en:b789c329-->
[Réduction de variance]{.kicker}

<!--en:4a2b9b1a-->
Pourquoi la SGD à pas constant stagne-t-elle sur un plancher de bruit ? Au minimiseur global $\mathbf{x}^\star$, le gradient moyen s'annule ($\nabla f(\mathbf{x}^\star) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$), mais les gradients individuels par exemple $\nabla f_i(\mathbf{x}^\star)$ ne s'annulent généralement pas :

<!--en:4fc00667-->
- **Régime d'interpolation ($\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ pour tout $i$) :** lorsqu'un réseau surparamétré ajuste chaque exemple d'entraînement avec une perte nulle, chaque gradient individuel s'annule en $\mathbf{x}^\star$. La variance du bruit $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ s'annule automatiquement à l'optimum, et la SGD à pas constant converge linéairement sans plancher de bruit.

<!--en:5b2143c3-->
- **Sommes finies sans interpolation ($\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$) :** lorsque les exemples individuels sont en désaccord en $\mathbf{x}^\star$, on peut éliminer leur variance persistante à l'aide d'une **variable de contrôle** de Monte-Carlo, en soustrayant un gradient corrélé dont la moyenne exacte sur les $n$ exemples est connue.

<!--en:5fa884bb-->
::: {.slide title="SVRG : réduire la variance par variables de contrôle"}

<!--en:b789c329-2-->
[Réduction de variance]{.kicker}

<!--en:7552b150-->
**SVRG** enregistre périodiquement un point de référence $\tilde{\mathbf{x}}$ muni de son gradient complet exact $\nabla f(\tilde{\mathbf{x}})$ et forme l'estimateur sans biais à variable de contrôle :

<!--en:0a22239d-->
- **Variance qui s'annule :** par $L_{\max}$-régularité de chaque $f_i$, $\mathbb{E}_i\|\tilde{\mathbf{g}}_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2 \le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$.

<!--en:f30c382d-->
- **Convergence linéaire à $\eta$ fixé :** lorsque $\mathbf{x}, \tilde{\mathbf{x}} \to \mathbf{x}^\star$, le bruit du gradient s'annule sans faire décroître $\eta$.

<!--en:e0d0bbd9-->
::: {.slide title="SVRG face à la SGD sur la régression ridge"}

<!--en:b789c329-3-->
[Réduction de variance]{.kicker}

<!--en:0de87909-->
Comparaison de la SGD à un seul exemple et de SVRG pour le même pas constant $\eta = 0.02$ et le même budget de $3n$ gradients par exemple et par époque sur la régression ridge ($n = 300, d = 12$) :

<!--en:c3ea56e4-->
- **SGD** stagne indéfiniment sur le plancher de bruit théorique exact $\sum_i \frac{\eta\sigma_i^2}{2(2-\eta\lambda_i)} \approx 2 \times 10^{-2}$, tandis que **SVRG** se contracte géométriquement d'un facteur $\sim 8\times$ par époque jusqu'à la précision machine ($10^{-11}$).

<!--en:3f1f0a04-->
::: {.slide title="Vérification des acquis : planchers de bruit, programmes et budgets"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:68138b72-->
Vérifier la maîtrise de la dynamique du gradient stochastique :

<!--en:9be41fd0-->
1. Sur une quadratique scalaire avec $\lambda = \sigma = 1$, quel est le plancher de perte espéré pour $\eta = 0.3$, et de quel facteur ce plancher diminue-t-il si l'on divise simultanément $\eta$ par deux à $0.15$ tout en doublant la taille du lot $b$ ?

<!--en:1235f100-->
2. Soit un objectif fortement convexe de courbure minimale $\mu = 0.25$. Quelle condition $c$ doit-il vérifier pour que le programme $\eta_k = c/(k + k_0)$ atteigne une vitesse en $O(1/k)$, et quel choix de $c$ minimise la constante asymptotique ?

<!--en:9ea21079-->
3. Pour une perte non convexe lisse avec $L = \Delta = \sigma = 1$ et un budget $K = 10^6$, quelle taille de pas $\eta$ et quelle borne de stationnarité le théorème de Ghadimi-Lan prescrit-il ?

<!--en:fe1b9715-->
**Réponses :** **(1)** Pour $\eta = 0.3$, le plancher de perte vaut $\frac{\eta\sigma^2}{2(2 - \eta\lambda)} = \frac{0.3}{3.4} \approx 0.0882$. Diviser $\eta$ par deux et doubler $b$ réduit $\eta/b$ d'un facteur **$4\times$** (et légèrement plus, $\approx 4.3\times$, car $2 - \eta\lambda$ passe de $1.7$ à $1.85$). **(2)** Exiger $2c\mu > 1$ avec $\mu = 0.25$ impose **$c > 2$** ; en dessous de $c = 2$, la convergence ralentit en $O(k^{-c/2})$. La constante optimale est $c^\star = 1/\mu = \mathbf{4}$. **(3)** $\eta = \sqrt{2\Delta/(L\sigma^2 K)} = \sqrt{2} \times 10^{-3} \approx \mathbf{0.00141}$, ce qui garantit $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le 2 \times 10^{-6} + 2\sqrt{2} \times 10^{-3} \approx \mathbf{0.00283}$.

<!--en:af620c2d-->
::: {.slide title="Résumé : méthodes de gradient stochastique et vitesses"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:a5f23339-->
| Régime / algorithme | Taille du pas / estimateur | Vitesse de convergence / plancher | Mécanisme clé et enseignement pratique |

<!--en:8cc0715e-->
| **SGD à pas constant** | $\eta \in (0, 2/L)$ fixé, mini-lot $b$ | Transitoire $\rho^{2k} \to$ plancher de perte $\approx \frac{\eta \operatorname{tr}\boldsymbol{\Sigma}}{4b}$ | Descente initiale rapide, stagne dans une boule de bruit $\propto \eta/b$ |

<!--en:41e774e8-->
| **Décroissance de Robbins–Monro** | $\eta_k = \frac{c}{k + k_0}$ avec $2c\mu > 1$ | $\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2 \approx \frac{c^2\sigma^2}{(2c\mu - 1)k}$ | Brise le plancher de bruit ; se dégrade en $O(k^{-2c\mu})$ si $c < \frac{1}{2\mu}$ |

<!--en:3fe24b99-->
| **Budget fixé convexe** | $\eta = \frac{D}{G\sqrt{K}}$ fixé, moyenné $\bar{\mathbf{x}}_K$ | $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ | Optimal au sens minimax en $O(K^{-1/2})$ sans régularité |

<!--en:360c82e9-->
| **Budget fixé non convexe** | $\eta = \sqrt{\frac{2\Delta}{L\sigma^2 K}}$ fixé, aléatoire $\mathbf{x}_R$ | $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le \frac{2L\Delta}{K} + 2\sigma\sqrt{\frac{2L\Delta}{K}}$ | Certifie une stationnarité approchée en $O(1/\epsilon^4)$ pas |

<!--en:baf08874-->
| **SVRG / SAGA** | $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})$ | Variance $\le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2 \to 0$ ; vitesse linéaire | Élimine le plancher de bruit en somme finie à $\eta$ constant |
