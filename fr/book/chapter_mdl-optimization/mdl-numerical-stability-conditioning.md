<!--en:19cb6299-->
# Stabilité numérique et conditionnement

<!--en:93276587-->
Depuis le début de ce chapitre, tous nos calculs se sont exécutés en virgule flottante, et nous en avons lu les résultats comme s'il s'agissait de nombres réels exacts. La plupart du temps, cette fiction commode tient bon. Parfois, cependant, une perte d'entraînement bascule soudain en `NaN`, ou un solveur linéaire renvoie une réponse tout à fait plausible mais gravement fausse. Dans cette section, nous examinons à quel moment l'arithmétique à précision finie, plutôt que l'algorithme d'optimisation, dicte le résultat, et ce que nous pouvons faire pour y remédier.

<!--en:a75f84f1-->
Deux petits exemples illustrent les deux manières dont surviennent les difficultés numériques. Premièrement, les trois logits $(1000, 1001, 1002)$ définissent un softmax tout à fait ordinaire, de probabilités $(0.09, 0.24, 0.67)$. Pourtant, si nous évaluons telle quelle la formule des manuels, elle renvoie trois fois `NaN`, même en double précision (fp64). Deuxièmement, `np.linalg.solve` appliqué à un système linéaire $12\times12$ renvoie une réponse erronée de 30 %, bien qu'elle soit la solution exacte d'un système qui ne diffère de celui posé qu'à la dix-septième décimale. La première défaillance interrompt net l'entraînement avec une perte `NaN` ; la seconde passe totalement inaperçue.

<!--en:0a0b2a1b-->
Ces deux échecs ont des causes fondamentalement différentes. La formule naïve du softmax passe par $e^{1000}$, un nombre trop grand pour être représenté dans aucun format standard à virgule flottante, alors qu'une réécriture algébriquement équivalente évitant de former $e^{1000}$ est précise à quelques unités près sur le dernier chiffre. À l'inverse, le système linéaire $12\times12$ est si sensible qu'une erreur d'arrondi à la seizième décimale de ses données déplace déjà le premier chiffre de la solution, et aucune réécriture du solveur ne peut effacer cette sensibilité.

<!--en:c6fc45f0-->
Pour distinguer ces deux situations, nous commençons par examiner comment un ordinateur stocke les nombres réels et quelle erreur introduit chaque arrondi. Nous réécrivons ensuite le softmax et l'entropie croisée afin qu'ils ne passent jamais par des nombres irreprésentables dans le format choisi, puis la variance afin qu'elle ne soustraie jamais deux grands nombres presque égaux. Nous introduisons alors une mesure de sensibilité – le nombre de conditionnement d'une fonction – qui sépare un mauvais algorithme d'un problème intrinsèquement difficile. Enfin, nous voyons comment le nombre de conditionnement d'un système linéaire gouverne à la fois le nombre de chiffres significatifs qu'une résolution aux moindres carrés peut préserver et, comme dans la :numref:`sec_mdl-gradient-based-optimization`, le nombre de pas requis par la descente de gradient. Tandis que la :numref:`sec_numerics` montre comment l'entraînement moderne exploite en pratique les formats à basse précision, nous établissons ici les raisons pour lesquelles les calculs effectués dans ces formats réussissent ou échouent.

<!--en:f908a5f0-->
Trois idées comptent davantage que n'importe quelle formule prise isolément : le modèle d'arrondi relatif de l'arithmétique en virgule flottante, le principe selon lequel un algorithme instable fait transiter un problème bien conditionné par une étape intermédiaire mal conditionnée, et la borne reliant l'erreur sur la solution d'un solveur à la sensibilité du problème. Les sous-sections consacrées à l'ordre de sommation et à la régularisation ridge peuvent être sautées en première lecture.

<!--en:57f84458-->
## Arithmétique en virgule flottante

<!--en:b0a7f44b-->
### Représentation et espacement

<!--en:d58287d2-->
Que stocke réellement un ordinateur lorsque nous lui demandons d'enregistrer $1.1$ ? Le mécanisme se lit le plus aisément dans un format binaire jouet qui ne conserve que deux bits après la virgule binaire. Entre $1$ et $2$, ce format ne peut représenter que quatre valeurs : $(1.00)_2=1$, $(1.01)_2=1.25$, $(1.10)_2=1.5$ et $(1.11)_2=1.75$. Multiplier ces quatre valeurs par des puissances de deux remplit les autres intervalles : $2, 2.5, 3, 3.5$ entre $2$ et $4$, et $0.5, 0.625, 0.75, 0.875$ entre $0.5$ et $1$. Chaque *octave* – un intervalle $[2^e, 2^{e+1})$ compris entre deux puissances de deux consécutives – contient exactement quatre valeurs, de sorte que l'écart absolu entre deux nombres adjacents double chaque fois que l'ordre de grandeur double.

<!--en:5990a4c7-->
Tout nombre réel tombant entre deux points de la grille est arrondi au plus proche : $1.1\mapsto1$ (erreur relative de $-0.091$), $1.3\mapsto1.25$ (erreur de $-0.038$) et $3.3\mapsto3.5$ (erreur de $+0.061$). Les points médians correspondent aux cas d'égalité, que l'arithmétique standard départage en faveur du voisin dont le dernier bit vaut $0$ : le milieu $1.125$ s'arrondit donc à $1$, soit une erreur de $-0.111$. Remarquez qu'aucune erreur relative ne dépasse $1/8$. L'arrondi déplace un nombre d'au plus un demi-pas de grille, et dans chaque octave un demi-pas représente $1/8$ de la plus petite valeur de l'octave. La :numref:`fig_mdl-opt-fp-number-line` esquisse cette grille sur la droite réelle.

<!--en:920b2144-->
![Nombres à virgule flottante sur la droite réelle pour un format jouet à deux bits de mantisse (quatre valeurs par octave, $\varepsilon_{\mathrm{mach}}=1/4$, plus petit nombre normal $0.25$). L'écart absolu entre voisins double à chaque puissance de deux tandis que l'écart relatif demeure proche de $\varepsilon_{\mathrm{mach}}$. En dessous du plus petit nombre normal, les nombres sous-normaux prolongent la grille avec le même espacement jusqu'à zéro ; après la coupure d'axe, les formats réels s'arrêtent à leur seuil de dépassement de capacité (fp16 à $65504$, fp32 vers $3.4\times10^{38}$).](../img/mdl-opt-fp-number-line.svg)

<!--en:963c18da-->
Les formats réels à virgule flottante fonctionnent exactement de la même manière, simplement avec davantage de bits. Un nombre à virgule flottante s'écrit en notation scientifique en base deux avec un budget fixe de $p$ chiffres binaires après la virgule binaire,

<!--en:3312f236-->
défini par un bit de signe $s$, des bits de *mantisse* $b_1,\ldots,b_p$ et un exposant entier $e$ choisi dans une plage fixée. L'exposant fixe l'étendue des ordres de grandeur représentables par le format, tandis que la mantisse détermine sa précision relative. Au sein de l'octave $[2^e, 2^{e+1})$, deux valeurs adjacentes sont espacées de $2^{e-p}$. L'écart entre $1$ et le nombre représentable immédiatement supérieur, $\varepsilon_{\mathrm{mach}}=2^{-p}$, s'appelle l'*epsilon machine* ; notre format jouet vérifie $p=2$ et $\varepsilon_{\mathrm{mach}}=1/4$.

<!--en:946ccf0c-->
Arrondir un nombre réel $x$ à la valeur représentable la plus proche le déplace d'au plus un demi-pas, soit $2^{e-p-1}$. Comme $|x|\ge2^e$ sur toute l'octave, l'erreur relative est au plus égale à $2^{-p-1}$. En qualifiant de *normal* un nombre qui s'écrit sous la forme de l':eqref:`eq_mdl-opt-float-format` avec un exposant dans la plage autorisée, tout réel $x$ qui s'arrondit vers un nombre normal vérifie

<!--en:31669e4b-->
Autrement dit, chaque arrondi perturbe un nombre d'au plus une part sur $2^{p+1}$ : une part sur $8$ pour notre format jouet, environ une part sur 17 millions pour fp32 ($p=23$) et une part sur $256$ pour bf16 ($p=7$). La borne $u$ s'appelle l'*unité d'arrondi* (unit roundoff). L'arithmétique standard IEEE arrondit le résultat de chaque opération élémentaire à la valeur représentable la plus proche, de sorte que la somme calculée $x\oplus y$ vaut $(x+y)(1+\delta)$ avec $|\delta|\le u$, et la même garantie s'applique à $-$, $\times$ et $/$ :cite:`IEEE.754.2019,Goldberg.1991`.

<!--en:b6e3c76c-->
Ce modèle relatif épuré comporte trois exceptions. Les résultats dépassant la capacité maximale du format subissent un *dépassement de capacité* (overflow) vers $\infty$. Les résultats inférieurs au plus petit nombre normal subissent un *soupassement* (underflow), descendant par paliers à travers les nombres *sous-normaux* qui comblent l'intervalle restant jusqu'à zéro. Les opérations indéterminées, telles que $0/0$ ou $\infty/\infty$, produisent `NaN`. Ces trois phénomènes relèvent de l'échelle absolue plutôt que de la précision relative, et nous y reviendrons juste après avoir présenté les formats standards.

<!--en:85b851a3-->
### Formats

<!--en:b71f496e-->
L'apprentissage profond s'appuie sur cinq formats plus étroits que la double précision (fp64). Inspectons directement à l'aide de la bibliothèque l'epsilon machine $\varepsilon_{\mathrm{mach}}$, le plus petit nombre normal et la plus grande valeur finie de chaque format :

<!--en:012e7947-->
Le format **fp32** conserve $p=23$ bits de mantisse (environ sept chiffres décimaux) et monte jusqu'à $3.4\times10^{38}$. Le format **fp16** garde $p=10$ bits (environ trois chiffres décimaux) mais dispose d'une plage d'exposants étroite : il dépasse sa capacité au-delà de $65504$, et sous $2^{-14}\approx6.1\times10^{-5}$ ses valeurs deviennent sous-normales. Le format **bf16** (`bfloat16` dans les bibliothèques) opère le compromis inverse. Il conserve les huit bits d'exposant de fp32, préservant ainsi son immense plage dynamique, au prix d'une mantisse réduite à $p=7$ bits ($\varepsilon_{\mathrm{mach}}=2^{-7}\approx
0.0078$, soit environ deux à trois chiffres décimaux). Remarquez que la valeur $2^{-8}$ souvent citée pour bf16 correspond à son unité d'arrondi $u=\varepsilon_{\mathrm{mach}}/2$. Les deux formats fp8 poussent ce compromis encore plus loin : E4M3 garde trois bits de mantisse (environ un chiffre décimal) et plafonne à $448$, tandis que E5M2 garde deux bits de mantisse avec la plage d'exposants de fp16. Avec une plage dynamique aussi réduite, fp8 n'est utilisable en pratique qu'associé à un facteur d'échelle distinct par tenseur ou par bloc de valeurs.

<!--en:61a367c8-->
Comme un nombre bf16 n'est autre que la tranche des 16 bits de poids fort d'un nombre fp32 – même bit de signe, mêmes huit bits d'exposant et sept premiers bits de mantisse –, convertir de fp32 vers bf16 revient à arrondir les 16 bits de poids faible. Nous pouvons implémenter cet arrondi directement en arithmétique entière sur la représentation binaire brute. Le point médian des 16 bits écartés étant `0x8000`, nous ajoutons `0x7FFF` (une unité sous le point médian), plus un si le bit conservé de poids le plus faible vaut $1$, avant de mettre à zéro les 16 bits de poids faible. Cette addition propage une retenue dans les bits conservés si et seulement si la partie écartée est strictement supérieure au point médian, ou tombe exactement sur ce point médian avec un bit conservé impair. C'est l'arrondi au plus proche avec choix du pair en cas d'égalité (round-to-nearest, ties-to-even) réalisé en une seule ligne de manipulation binaire ; l'exercice :exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding` construit l'arrondi stochastique sur cette même base. Vérifions-le sur une entrée située au-dessus d'un point médian et sur deux cas d'égalité exacte :

<!--en:9abf08b0-->
Comme prévu, la première entrée se situe au-dessus du milieu entre $1$ et $1+2^{-7}$ et s'arrondit par excès. La deuxième tombe pile sur ce milieu et s'arrondit par défaut vers le voisin pair $1$, tandis que la troisième tombe sur le milieu entre $1+2^{-7}$ et $1+2^{-6}$ et s'arrondit par excès vers le voisin pair $1+2^{-6}$. Vérifions ensuite cette même règle de départage en fp32, observons comment l'espacement croît avec l'ordre de grandeur, et déterminons le plus grand logit que chaque format peut exponentier sans dépassement de capacité :

<!--en:51acfb70-->
Ici, $1+\varepsilon_{\mathrm{mach}}/2$ est exactement le milieu entre $1$ et son voisin supérieur, de sorte que la règle du pair en cas d'égalité le renvoie sur $1$. L'erreur d'arrondi du pire cas, égale à un demi-pas, est donc bel et bien atteinte, donnant une erreur relative de $u/(1+u)$, tout juste sous la borne $|\delta|\le u$. Parallèlement, le pas de grille en $2^{20}$ vaut $2^{20}$ fois (environ un million de fois) celui en $1$. Enfin, les trois dernières lignes indiquent le seuil précis au-delà duquel $e^x$ dépasse la capacité : au-dessus de $11.09$ en fp16, $88.72$ en fp32 et $709.78$ en fp64.

<!--en:1ee0eae1-->
### Dépassement, soupassement et petites mises à jour

<!--en:eb8be9e2-->
Comme l'exponentielle transforme une échelle additive en échelle multiplicative, même des logits modérés peuvent provoquer un dépassement de capacité. En fp16, le plafond $\log 65504\approx11.09$ se situe largement dans la plage habituelle des scores non normalisés d'un classifieur.

<!--en:5ea23b76-->
À l'autre extrémité, $e^{-x}$ subit un soupassement. En dessous du plus petit nombre normal, un format parcourt les nombres sous-normaux, qui conservent le même espacement absolu tout en perdant un à un leurs bits significatifs, jusqu'à ce que les valeurs s'arrondissent purement et simplement à $0$. Prendre ensuite $\log 0$ produit $-\infty$, et la passe arrière se remplit de `inf` ou de `NaN`. En fp16, les sous-normaux commencent sous $2^{-14}\approx6.1\times10^{-5}$, le plus petit sous-normal vaut $2^{-24}\approx6\times10^{-8}$, et toute quantité inférieure à $2^{-25}\approx3\times10^{-8}$ s'arrondit directement à zéro.

<!--en:0f82036a-->
L'addition introduit un second seuil absolu qui touche directement l'entraînement. Un pas de gradient remplace un poids $w$ par $w-\eta g$. Si la mise à jour $\eta g$ est petite devant l'espacement de la grille autour de $w$, la somme s'arrondit simplement à $w$, et le pas disparaît sans laisser de trace.

<!--en:3fb63396-->
**Proposition (disparition des petites mises à jour).** *Soit $w>0$ un nombre à virgule flottante vérifiant $2^e\le w<2^{e+1}$ dans un format à $p$ bits de mantisse, et soit $\Delta$ un réel. Si $|\Delta|<2^{e-p-1}$, alors $\mathrm{fl}(w+\Delta)=w$, sauf lorsque $w=2^e$ et $\Delta<0$, auquel cas la même conclusion vaut pour $|\Delta|<2^{e-p-2}$.*

<!--en:6aae5b88-->
**Démonstration.** Sur $[2^e, 2^{e+1}]$, les nombres représentables sont espacés de $2^{e-p}$, de sorte que les voisins de $w$ sont $w\pm2^{e-p}$, à ceci près qu'en dessous de $w=2^e$ commence l'octave inférieure $[2^{e-1},2^e)$, où l'espacement est divisé par deux et vaut $2^{e-p-1}$. L'arrondi au plus proche renvoie $w$ dès que $w+\Delta$ est plus proche de $w$ que du point de grille adjacent situé du même côté, c'est-à-dire dès que $|\Delta|$ est strictement inférieur à la moitié de cet écart. $\blacksquare$

<!--en:3c50f933-->
Pour une mise à jour de poids $\Delta=-\eta g$ avec $2^e<w<2^{e+1}$, la proposition s'écrit

<!--en:6d4aca2a-->
En bref, toute mise à jour inférieure à environ $u|w|$ est perdue. Le modèle relatif de l':eqref:`eq_mdl-opt-rounding-model` décrit fidèlement les produits et les quotients, mais lorsqu'on additionne deux nombres d'ordres de grandeur très différents, il masque cette coupure absolue brutale.

<!--en:4cb6d3c5-->
Un poids situé exactement sur une puissance de deux, tel que $w=1$, relève du cas particulier de la proposition : comme l'espacement diminue de moitié sous $1$, une augmentation disparaît en deçà de $u$ (comme le teste la :numref:`sec_numerics`), tandis qu'une diminution disparaît seulement en deçà de $u/2$. En bf16, un poids égal à $1$ ignore donc toute diminution inférieure à $2^{-9}\approx0.002$, si bien qu'un taux d'apprentissage de $10^{-3}$ associé à un gradient d'ordre $1$ laisse ce poids totalement figé. Le seuil correspondant vaut $2^{-12}\approx2.4\times10^{-4}$ en fp16 et $2^{-25}\approx3\times10^{-8}$ en fp32, raison pour laquelle l'entraînement en précision mixte conserve une copie maîtresse des poids en fp32. Testons des pas situés de part et d'autre de ces seuils (en calculant les mises à jour bf16 en fp32 avant d'arrondir avec `to_bf16`) :

<!--en:5cdce19b-->
Effectivement, un pas de $10^{-3}$ laisse le poids bf16 bloqué à $1$, alors que $2\times10^{-3}$ franchit le seuil de $0.00195$ et saute au voisin $1-2^{-8}=0.99609375$. De même, fp16 absorbe $10^{-4}$ et réagit à $3\times10^{-4}$ en passant à $1-2^{-11}\approx0.9995$, tandis que fp32 conserve l'intégralité de la mise à jour.

<!--en:04cbc3df-->
Les gradients, eux, se heurtent au seuil de soupassement. En fp16, les gradients inférieurs à $6.1\times10^{-5}$ perdent en précision et ceux inférieurs à $3\times10^{-8}$ s'annulent purement et simplement. Multiplier la perte par un facteur constant $S$ avant la passe arrière multiplie chaque gradient par $S$ et le remonte dans la plage normale ; diviser ensuite par $S$ en fp32 rétablit l'échelle véritable (la :numref:`subsec_loss_scaling` présente la procédure pratique, et l'exercice :exref:`ex_mdl-numerical-stability-conditioning-loss-scale-window` détermine la fenêtre admissible pour $S$).

<!--en:71c6493a-->
L'*arrondi stochastique* :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015` supprime différemment ce seuil de perte des mises à jour. Au lieu d'arrondir systématiquement au point de grille le plus proche, il arrondit aléatoirement par excès ou par défaut avec des probabilités choisies pour que l'espérance de la valeur stockée coïncide avec le résultat exact. Des mises à jour bien trop petites pour l'arrondi au plus proche continuent alors de s'accumuler en espérance au fil des itérations (exercice :exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`).

<!--en:3e18a123-->
## Softmax et entropie croisée stables

<!--en:bfc0b8aa-->
Le softmax, le log-somme-exp et l'entropie croisée exponentient tous des logits, et entrent donc frontalement en collision avec les seuils de dépassement et de soupassement que nous venons de calculer. Pour rester concret, nous suivrons un même exemple fil conducteur tout au long de cette sous-section : un classifieur à deux classes de logits $\mathbf z=(0,t)$ dont la véritable étiquette est la classe peu probable $0$. Ses probabilités valent $\mathrm{softmax}(\mathbf z)=\bigl(1/(1+e^t),\, e^t/(1+e^t)\bigr)$, son log-somme-exp vaut $\log(1+e^t)$, et la perte d'entropie croisée pour la classe $0$ vaut $\log(1+e^t)\approx t$ lorsque $t$ est grand. Aucune de ces sorties n'est extrême : même pour $t=100$, les probabilités valent $3.7\times10^{-44}$ et $1$, et la perte vaut simplement $100$.

<!--en:63c7097f-->
### Le décalage par le maximum

<!--en:04c1aa93-->
Pour des logits $\mathbf z\in\mathbb R^n$, le vecteur softmax est défini par

<!--en:693f8d27-->
En $t=100$, l'évaluation directe de cette formule calcule $e^{100}$, qui franchit le plafond de dépassement $88.72$ de fp32. La seconde coordonnée devient `inf/inf` (`NaN`) et la première s'effondre en $1/\infty=0$. Remarquez que les véritables probabilités tiennent pourtant sans difficulté en fp32 ; seule l'exponentielle intermédiaire déborde.

<!--en:a67ec9f0-->
Heureusement, multiplier le numérateur et le dénominateur par une même constante strictement positive $e^{-c}$ laisse le quotient inchangé : le softmax est donc *invariant par translation* :

<!--en:9386abc8-->
Mettre $e^c$ en facteur dans la somme sous le logarithme fournit l'identité jumelle pour la fonction **log-somme-exp**, $\mathrm{lse}(\mathbf{z}) = \log \sum_j e^{z_j}$, qui n'est autre que le logarithme du dénominateur du softmax :

<!--en:4722c154-->
Les deux identités valent pour tout $c\in\mathbb{R}$, et choisir $c=\max_j z_j$ sécurise simultanément les deux calculs. Chaque exposant décalé $z_j-c$ est alors inférieur ou égal à $0$, ce qui rend tout dépassement de capacité impossible. Parallèlement, le plus grand terme vaut $e^0=1$, garantissant que la somme appartient à $[1,n]$ et que son logarithme ne peut jamais subir de soupassement vers $-\infty$. Testons cela sur $(0, 100)$ en fp32, sur le triplet d'ouverture $(1000, 1001, 1002)$ en fp64, ainsi que sur $(0, 10)$ où les deux versions restent finies : renvoient-elles exactement les mêmes bits dans ce dernier cas ?

<!--en:c69f462c-->
En $t=100$, le softmax décalé renvoie $(3.8\times10^{-44}, 1)$, soit la vraie valeur $3.7\times10^{-44}$ arrondie sur la grille sous-normale avec cinq bits significatifs restants, tandis que la formule directe renvoie $0$ et `NaN`. Passer en plus haute précision ne résout rien : les logits $(1000, 1001, 1002)$ de l'ouverture font déborder $e^{1000}$ même en fp64, transformant la formule directe en trois `NaN` là où la version décalée renvoie proprement $(0.09, 0.24, 0.67)$. En $t=10$, les deux formules coïncident au dernier bit près ou ne diffèrent que d'une ou deux unités sur le dernier chiffre (ulp, units in the last place), car des identités vraies sur les réels ne garantissent pas des ordres d'arrondi identiques. Un cas limite subsiste néanmoins : le décalage par le maximum ne peut pas sauver des logits non finis ; si toute une ligne vaut $-\infty$, alors $c=-\infty$ et $z_j-c$ est indéfini.

<!--en:a4fdf6c5-->
### Encadrement du log-somme-exp

<!--en:dc518a84-->
La fonction log-somme-exp est le log-normalisateur de tout modèle de la famille exponentielle (:numref:`sec_mdl-exponential-family`) et, à une simple soustraction près, elle coïncide avec la perte d'entropie croisée. Le décalage de l':eqref:`eq_mdl-opt-stable-lse` indique immédiatement à quelle distance elle se tient du plus grand logit :

<!--en:54859883-->
**Proposition (encadrement du log-somme-exp).** *Pour tout $\mathbf{z} \in \mathbb{R}^n$,*

<!--en:02a523bb-->
**Démonstration.** Posons $c = \max_j z_j$ dans l':eqref:`eq_mdl-opt-stable-lse`. Chaque exponentielle $e^{z_j - c}$ appartient à $(0, 1]$ et le terme réalisant le maximum vaut $1$, de sorte que la somme appartient à $[1, n]$ et son logarithme à $[0, \log n]$. Ajouter $c$ fournit les deux bornes. $\blacksquare$

<!--en:28d87fc7-->
La fonction log-somme-exp constitue donc un *maximum adouci*. Dans notre exemple à deux classes, $\mathrm{lse}(0,t)=\log(1+e^t)$ demeure à moins de $\log 2\approx0.69$ de $\max(0,t)$, atteignant l'écart maximal en $t=0$ lorsque les deux logits sont ex æquo et épousant étroitement le maximum à mesure que $|t|$ grandit (:numref:`fig_mdl-opt-softplus-max`).

<!--en:5d4fa22b-->
![La fonction log-somme-exp comme maximum adouci : $\mathrm{lse}(0,t)=\log(1+e^t)$ reste à une distance au plus $\log 2$ de $\max(0,t)$, conformément à l'encadrement pour $n=2$. L'écart culmine en $t=0$, où les deux logits sont égaux, et tend vers zéro lorsque $|t|$ augmente.](../img/mdl-opt-softplus-max.svg)

<!--en:3a908ff0-->
De plus, son gradient n'est autre que le softmax lui-même, $\partial\,\mathrm{lse}(\mathbf z)/\partial z_i=e^{z_i}/\sum_j e^{z_j}=\mathrm{softmax}(\mathbf z)_i$. C'est pourquoi le gradient de l'entropie croisée par rapport aux logits, pour l'étiquette $y$, se simplifie en $\mathrm{softmax}(\mathbf z)-\mathbf e_y$ ; la :numref:`sec_mdl-convexity` montre également que la fonction log-somme-exp est convexe.

<!--en:8a0f0472-->
Retrancher le log-somme-exp décalé au logit décalé fournit le **log-softmax**, qui calcule directement les log-probabilités sans jamais former les probabilités elles-mêmes :

<!--en:6ec1c224-->
Comme nous n'exponentions jamais le résultat final, une probabilité minuscule ne risque pas de subir un soupassement vers zéro avant le passage au logarithme. Remarquez un détail subtil dans l':eqref:`eq_mdl-opt-log-softmax` : la forme algébriquement équivalente $z_i-\mathrm{lse}(\mathbf z)$ est sensiblement moins précise en virgule flottante, car elle forme d'abord le grand nombre $\mathrm{lse}=c+\log\sum_j e^{z_j-c}$ avant de le soustraire au grand nombre $z_i$. Quelle différence ce parenthésage entraîne-t-il ? Comparons les deux écritures en fp32 sur les logits $(1000, 1001, 1002)$ :

<!--en:092b2f36-->
Le calcul direct déborde en `inf` – comme il le ferait même en fp64 puisque $1000>709.78$, ce qui avait transformé `inf/inf` en trois `NaN` en ouverture. La valeur décalée $\mathrm{lse}=1002.4076$ se loge confortablement dans l'encadrement $[1002, 1002+\log 3]$. Plus intéressant encore, les deux formules du log-softmax divergent : ré-exponentier $z_i-\mathrm{lse}$ donne des probabilités de somme $1.0000132$, tandis que l':eqref:`eq_mdl-opt-log-softmax` donne une somme égale à $1.0000000$.

<!--en:4f332160-->
Pourquoi $z_i-\mathrm{lse}$ a-t-il perdu en précision ? Aussi surprenant que cela paraisse, la soustraction elle-même n'a commis aucune erreur. Dès que deux nombres à virgule flottante sont dans un rapport inférieur ou égal à deux, leur différence est représentable exactement, car tous deux sont des multiples du pas de grille du plus petit et leur différence ne requiert aucun bit supplémentaire (lemme de Sterbenz, exercice :exref:`ex_mdl-numerical-stability-conditioning-exact-subtraction`).

<!--en:08da1cd3-->
L'erreur s'est introduite plus tôt, lors du stockage de $\mathrm{lse}$. Au voisinage de $1002$, les nombres fp32 sont espacés de $2^{-14}\approx6.1\times10^{-5}$, de sorte que la vraie valeur $1002.4076060$ est arrondie par défaut de $1.32\times10^{-5}$. Chaque log-probabilité calculée par $z_i-\mathrm{lse}$ est donc surestimée de $1.32\times10^{-5}$, chaque probabilité obtenue est gonflée d'un facteur $e^{1.32\times10^{-5}}$, et leur somme dépasse $1$ de $1.32\times10^{-5}$. Une erreur absolue sur un exposant se mue après exponentiation en erreur relative de même ampleur, et la soustraction n'a fait que révéler une erreur déjà présente dans son entrée, thème central de la :numref:`subsec_mdl-catastrophic-cancellation`.

<!--en:e14528f0-->
### Entropie croisée à partir des logits

<!--en:e26906d7-->
La perte d'entropie croisée associée à l'étiquette $y$ est simplement l'opposé du log-softmax ; l':eqref:`eq_mdl-opt-log-softmax` permet donc de l'exprimer directement à partir des logits :

<!--en:8478d5c1-->
Calculer la perte de cette façon ne requiert qu'un log-somme-exp stable et une soustraction, sans jamais former la moindre probabilité. Sur notre exemple fil conducteur, la perte pour la classe $0$ vaut $\mathrm{lse}(0,t)-0=\log(1+e^t)$. Si nous calculons d'abord les probabilités, la probabilité de la vraie classe $e^{-t}/(1+e^{-t})\approx e^{-t}$ quitte la plage normale de fp32 dès que $t>87.3$ et subit un soupassement complet vers zéro vers $t=104$, envoyant l'opposé de son logarithme en $\infty$. Comparons ces deux voies à l'aide des fonctions intégrées de la bibliothèque, pour $t=103$ et $104$ situés de part et d'autre de cette falaise :

<!--en:9cc2a2e6-->
Calculée directement à partir des logits, la perte vaut $t$ sur chaque ligne, et la voie passant par les probabilités coïncide avec elle en $t=20$ et $60$. En $t=103$, en revanche, la probabilité $e^{-103}$ tombe dans la plage sous-normale, et la suite dépend de la façon dont la bibliothèque traite les nombres sous-normaux.

<!--en:c4ef2297-->
L'exponentielle de MXNet ramène les résultats sous-normaux à $0$, de sorte que la probabilité devient $0$ et que la perte saute à `inf` dès $t=103$, tout comme en $104$.

<!--en:9e2a6759-->
PyTorch préserve les sous-normaux : $e^{-103}\approx1.32\times2^{-149}$ s'arrondit au plus petit sous-normal fp32, $2^{-149}$. Un seul bit significatif survit, si bien que la perte affiche $149\log 2=103.2789$, erronée dès la première décimale sans le moindre avertissement. En $t=104$, $e^{-104}<2^{-150}$ s'arrondit à $0$ et la perte devient `inf`.

<!--en:4767a835-->
Le softmax de TensorFlow ramène les sous-normaux à zéro, produisant `inf` en $t=103$ comme en $104$. La colonne de droite montre que Keras masque ce même échec au lieu de le signaler : avec `from_logits=False`, il écrête les probabilités dans $[10^{-7}, 1-10^{-7}]$ avant de prendre le logarithme et renvoie $16.1181=-\log 10^{-7}$ pour tout $t$ supérieur à environ $16$, soit une perte constante – et donc un gradient nul – qui ignore les logits du modèle.

<!--en:dccb67c2-->
XLA exécute les opérations compilées en ramenant les sous-normaux à zéro, de sorte que la probabilité devient $0$ et que la perte saute à `inf` aussi bien en $t=103$ qu'en $104$.

<!--en:11607b72-->
La règle pratique à retenir est simple : conservez pertes, vraisemblances et lois a posteriori dans le domaine logarithmique tant que vous n'avez pas réellement besoin d'une probabilité. C'est pour cette raison que la perte fusionnée de la :numref:`subsec_softmax-implementation-revisited` implémente l':eqref:`eq_mdl-opt-ce-from-logits`, tandis que la :numref:`sec_mdl-information_theory` interprète ce que mesure l'entropie croisée et que la :numref:`sec_mdl-naive_bayes` additionne des centaines de log-probabilités par pixel afin d'éviter ce même soupassement.

<!--en:6ec8ec1c-->
## Annulation catastrophique

<!--en:40cd247f-->
### Le nombre de conditionnement d'une fonction

<!--en:773db722-->
En fp32, évaluer $\log(1+x)$ en $x=10^{-8}$ renvoie $0$ – soit une erreur relative de 100 % –, tandis que la fonction de bibliothèque `log1p` renvoie $10^{-8}$. La fonction $\log(1+x)$ au voisinage de $x=0$ est-elle intrinsèquement difficile à calculer, ou est-ce la formule employée qui est en cause ? Pour trancher systématiquement ce genre de question, il nous faut une grandeur mesurant l'intensité avec laquelle une fonction amplifie les erreurs sur son entrée, indépendamment de tout algorithme particulier.

<!--en:64352b8f-->
Le **nombre de conditionnement relatif** d'une fonction différentiable $f$ en un point $x$ tel que $f(x)\ne0$ est le facteur par lequel une petite perturbation relative sur $x$ se traduit en perturbation relative sur $f(x)$. Perturber $x$ en $x(1+\delta)$ modifie la sortie, au premier ordre, en $f(x(1+\delta))\approx f(x)+xf'(x)\,\delta$. Diviser cette variation par $f(x)$ fournit le facteur d'amplification

<!--en:51306372-->
Par exemple, l'exponentielle vérifie $\kappa_f(x)=|x|$ : en $x=88$, une erreur d'entrée d'une unité d'arrondi devient $88$ unités en sortie. C'est très exactement le mécanisme observé plus haut dans la cellule sur le log-softmax, où une erreur absolue sur un exposant se transformait en erreur relative de même taille sur la probabilité. Remarquez que $\kappa_f$ est une propriété au premier ordre de la fonction mathématique exacte. Il ne dit rien de la manière dont $f$ est évaluée, et cesse d'être défini là où $f(x)=0$, l'erreur relative n'y ayant pas de sens.

<!--en:eb7dcffa-->
La soustraction prend deux entrées, et le même raisonnement au premier ordre s'applique au couple. Supposons que $\hat a=a(1+\delta_a)$ et $\hat b=b(1+\delta_b)$ portent des erreurs relatives $|\delta_a|,|\delta_b|\le u$, et que l'opération de soustraction elle-même soit exacte. Alors $\hat a-\hat b=(a-b)+(a\delta_a-b\delta_b)$, de sorte que l'inégalité triangulaire majore l'erreur relative sur la différence par

<!--en:5a88b0b9-->
Le facteur $(|a|+|b|)/|a-b|$ est le nombre de conditionnement de la soustraction, qui explose dès que $a\approx b$. Soustraire deux nombres presque égaux déjà entachés d'erreurs d'arrondi s'appelle une **annulation catastrophique** : les chiffres de tête exacts s'annulent mutuellement, propulsant le bruit des chiffres de queue aux premiers rangs significatifs du résultat. À titre de repère, le tableau ci-dessous rassemble les nombres de conditionnement de plusieurs problèmes courants :

<!--en:5f99fd35-->
| problème | $\kappa_f$ | régime |

<!--en:1b0faddd-->
| $a-b$ | $(\lvert a\rvert+\lvert b\rvert)/\lvert a-b\rvert$ | grand lorsque $a\approx b$ |

<!--en:59aef46c-->
| $\log(1+x)$ | $x/((1+x)\log(1+x))$ | $1.000$ en $x=10^{-8}$, $0.82$ en $x=0.5$ |

<!--en:450096ac-->
| $e^x$ | $\lvert x\rvert$ | grand lorsque $\lvert x\rvert$ est grand |

<!--en:5e63c704-->
| $1-\cos x$ | $x\sin x/(1-\cos x)$ | tend vers $2$ quand $x\to0$ |

<!--en:649d0cbe-->
| $\sqrt x$ | $1/2$ | toujours |

<!--en:3615bfdb-->
| variance de données de moyenne $m$ et dispersion $s$ | au plus $2(1+\lvert m\rvert/s)$ | établi plus bas |

<!--en:fca99b2d-->
La deuxième ligne tranche notre question initiale : $\log(1+x)$ au voisinage de $x=0$ est parfaitement bien conditionné ($\kappa_f\approx 1$). L'algorithme naïf `log(1 + x)` échoue parce qu'il fait un détour par une étape intermédiaire mal conditionnée. Il forme d'abord $y=1+x$, puis évalue $\log y$ en $y\approx 1$, où le logarithme présente $\kappa_{\log}(y)=1/|\log y|\approx 1/x=10^8$. L'arrondi de $1+x$ introduit sur $y$ une erreur relative d'ordre $u$, que $\log$ amplifie d'un facteur $10^8$, soit plus de 100 % en fp32. À l'opposé, `log1p` est conçu de telle sorte que l'erreur d'arrondi de $1+x$ n'intervienne jamais dans le résultat ; pour un $x$ minuscule, il renvoie simplement $x$.

<!--en:acca7b6a-->
Nous tenons là le principe directeur de toute la section : *un algorithme instable fait transiter un problème bien conditionné par une étape intermédiaire mal conditionnée.* Dès que $\kappa_f$ est petit mais que la réponse calculée est mauvaise, l'algorithme est en faute et nous devons le réécrire. Dès que $\kappa_f$ lui-même est grand, aucun algorithme ne peut sauver la réponse : c'est le problème lui-même qu'il faut modifier, objet de la :numref:`subsec_mdl-conditioning-revisited`.

<!--en:ab05494f-->
### Soustraction de nombres presque égaux

<!--en:e7a6f330-->
Vérifions cela dans le code. La cellule ci-dessous répète l'expérience sur $\log(1+x)$, puis soustrait deux nombres fp32 qui coïncident sur leurs sept premiers chiffres décimaux, $1.0002344$ et $1.0002341$, dont la vraie différence vaut $3.0\times10^{-7}$ :

<!--en:726a9abc-->
Entre $1$ et $2$, toute différence en fp32 est un multiple entier de $\varepsilon_{\mathrm{mach}}=1.19\times10^{-7}$, et la vraie différence $3.0\times10^{-7}$ ne tombe pas sur cette grille. La soustraction a renvoyé deux ulps, $2.38\times10^{-7}$ (20 % trop bas), sans avoir pourtant commis la moindre erreur propre. Les entrées avaient été stockées sous les valeurs $1.0002343655$ et $1.0002341270$, et c'est leur différence exacte que la cellule a affichée ; l'erreur était déjà figée dans les entrées mémorisées. Ici, le facteur d'annulation de l':eqref:`eq_mdl-opt-cancellation-factor` vaut $2.0005/(3\times10^{-7})\approx7\times10^6$. Multiplié par $u\approx6\times10^{-8}$, il autorise une erreur relative allant jusqu'à $0.4$, et l'erreur observée de $0.2$ s'inscrit nettement dans cette borne.

<!--en:d3db0741-->
Cette même annulation survient dans $\log(1+x)$ et $e^x-1$ près de $0$ (où `log1p` et `expm1` l'évitent), dans $1-\cos x$ près de $0$ (réécrit $2\sin^2(x/2)$), ainsi que dans la formule des racines du trinôme lorsque $b^2\gg 4|ac|$ (exercice :exref:`ex_mdl-numerical-stability-conditioning-blame`). Dans chacun de ces cas, une réécriture algébrique élimine la soustraction fautive.

<!--en:6f93aff2-->
Les différences finies constituent le seul cas où l'on ne peut pas supprimer la soustraction et où il faut accepter un compromis. Une vérification numérique de gradient compare la différentiation automatique à la différence progressive $(f(x+h)-f(x))/h$. Jusqu'où réduire le pas $h$ ? D'après la formule de Taylor, l'erreur mathématique de troncature vaut environ $\tfrac h2|f''(x)|$, qui diminue lorsque $h\to 0$. En parallèle, chaque évaluation de fonction porte une erreur d'arrondi d'environ $u|f(x)|$, et diviser leur différence par $h$ amplifie cette erreur à environ $2u|f(x)|/h$, qui explose lorsque $h\to 0$. L'erreur totale est minimisée là où les deux termes s'équilibrent, en

<!--en:27c8e225-->
Comme l'erreur optimale varie en $\sqrt{u}$, la meilleure différence progressive possible ne préserve qu'environ la moitié des chiffres significatifs du format. Pour $f=\sin$ en $x=1$, cela prédit $h^\star\approx2\times10^{-8}$ (erreur $1.8\times10^{-8}$) en fp64 et $h^\star\approx5\times10^{-4}$ en fp32. Balayons $h$ de $10^{-2}$ jusqu'à $10^{-12}$ dans les deux formats pour observer directement ce compromis :

<!--en:9c48668a-->
En fp64, l'erreur décroît linéairement avec $h$, passant de $4\times10^{-3}$ en $h=10^{-2}$ (où la troncature domine) à environ $10^{-8}$ vers $h=10^{-8}$ (la valeur exacte en un $h$ donné fluctuant au gré du bruit d'arrondi), avant de remonter à $4\times10^{-5}$ en $h=10^{-12}$ lorsque l'annulation prend le dessus. En fp32, la zone optimale entre $h=10^{-3}$ et $10^{-4}$ ne laisse qu'environ trois chiffres exacts ; à partir de $h=10^{-8}$ et en dessous, $1+h$ s'arrondit directement à $1$, annulant le taux d'accroissement à $0$ et portant l'erreur à la dérivée tout entière, $\cos 1=0.54$. Voilà pourquoi les vérifications numériques de gradient doivent toujours être exécutées en fp64.

<!--en:9ba266c6-->
Remarquez également que passer en précision supérieure ne guérit jamais l'annulation catastrophique : cela ne fait que repousser la défaillance vers des entrées plus petites. La dernière ligne de la cellule `log1p` précédente montrait que `log(1 + 1e-20)` renvoyait $0$ en fp64 exactement comme fp32 en $10^{-8}$, tandis que `log1p` restait précis dans les deux cas. Reformuler l'expression supprime l'étape mal conditionnée elle-même :cite:`Higham.2002`.

<!--en:470e738f-->
### Variance en une passe

<!--en:c4da07cc-->
L'annulation catastrophique se dissimule aussi dans des formules d'apparence totalement inoffensive. Le calcul d'une variance empirique en offre l'exemple classique, et il importe directement en apprentissage profond, où les couches de normalisation et les chaînes de prétraitement des données calculent continuellement des variances.

<!--en:a2ca96f6-->
Pour des données $x_1,\ldots,x_N$ de moyenne $m$ et d'écart-type $s$, l'identité classique

<!--en:fa423436-->
incite à calculer la variance en une seule passe en n'accumulant que la somme des $x_i$ et celle des $x_i^2$. En arithmétique exacte, l'identité est irréprochable ; en virgule flottante, c'est un piège. Dès que $s\ll|m|$, les deux termes de droite avoisinent $m^2$ alors que leur différence vaut $s^2$, si bien que le facteur d'annulation de l':eqref:`eq_mdl-opt-cancellation-factor` est de l'ordre de $2m^2/s^2$. Pour $m=10^9$ et $s=1$, ce facteur atteint $2\times10^{18}$, soit deux ordres de grandeur au-delà des $10^{16}$ que fp64 peut encaisser.

<!--en:3813abd9-->
Quelle part de cette perte est imposée par le problème lui-même ? Calculons le nombre de conditionnement de la variance. Perturbons chaque entrée $x_i$ d'une erreur relative $\delta_i$ telle que $|\delta_i|\le u$, en remplaçant $x_i$ par $x_i+x_i\delta_i$. La dérivée de la variance par rapport à $x_i$ vaut $\tfrac2N(x_i-m)$, car la variation induite sur $m$ multiplie $\sum_i(x_i-m)=0$. En écrivant $x_i=(x_i-m)+m$, la variation au premier ordre de la variance vaut donc

<!--en:1bdba575-->
La première somme est de module au plus $2s^2 u$. D'après l'inégalité de Cauchy–Schwarz, la seconde est de module au plus $2|m|u\cdot\frac1N\sum_i|x_i-m|\le 2|m|s\,u$. Diviser par $s^2$ montre que le nombre de conditionnement relatif de la variance vaut au plus $2(1+|m|/s)\approx 2|m|/s$, soit environ $2\times10^9$ ici (choisir $\delta_i=u\,\mathrm{sign}(x_i-m)$ donne $1.6\,|m|/s$ sur des données gaussiennes). Le problème lui-même n'autorise donc qu'une erreur de $2\times10^9 u\approx 2\times10^{-7}$, laissant environ sept chiffres exacts. La formule naïve en une passe, en revanche, subit une erreur d'ordre $(m/s)^2 u$ : elle *élève au carré* le nombre de conditionnement, exactement comme les équations normales élèveront au carré le nombre de conditionnement d'une matrice dans la :numref:`subsec_mdl-conditioning-revisited`.

<!--en:4b4b5842-->
Un algorithme stable en une passe maintient tous les écarts à l'échelle $s$ plutôt que $m^2$. :citet:`Welford.1962` tient à jour une moyenne courante $m_k$ et une somme courante de carrés *centrés* $M_k = \sum_{i \le k} (x_i - m_k)^2$, en actualisant l'une et l'autre à partir de l'écart $d_k=x_k-m_{k-1}$ entre chaque nouvel échantillon et la moyenne précédente :

<!--en:5d9cb0a3-->
Remarquez l'asymétrie dans la mise à jour de $M_k$ : elle multiplie l'écart à l'*ancienne* moyenne par l'écart à la *nouvelle* moyenne. C'est précisément cette asymétrie qui rend la récurrence exacte :

<!--en:61e61a8c-->
**Proposition (récurrence de Welford).** *Avec $m_0 = M_0 = 0$, les récurrences de l':eqref:`eq_mdl-opt-welford` vérifient, pour tout $k \ge 1$ et en arithmétique exacte,*

<!--en:1bb85142-->
**Démonstration.** L'identité sur la moyenne $k\, m_k = (k-1)\, m_{k-1} + x_k$ découle immédiatement de la première récurrence. Pour $M_k$, nous procédons par récurrence sur $k$. À l'aide de $m_k - m_{k-1} = d_k/k$ et de $x_k - m_k = d_k\,(k-1)/k$, isolons le $k$-ième terme et recentrons les $k-1$ premiers termes autour de $m_{k-1}$ :

<!--en:8b2bcf95-->
Le terme croisé s'annule puisque $\sum_{i \le k-1} (x_i - m_{k-1}) = 0$, et l'hypothèse de récurrence identifie la première somme à $M_{k-1}$. Regrouper les deux termes restants donne $\frac{k-1}{k}\,d_k^2 = d_k \cdot d_k\frac{k-1}{k} = d_k(x_k - m_k)$, soit très exactement ce qu'ajoute la récurrence. $\blacksquare$

<!--en:d784671e-->
Démontrer que la récurrence de Welford demeure également précise en virgule flottante constitue l'étape la plus délicate, dont nous n'esquissons ici que l'intuition (voir :citet:`Higham.2002` pour l'analyse complète). À première vue, la mise à jour de Welford soustrait encore de grands nombres, puisque $x_k$ et $m_{k-1}$ avoisinent tous deux $10^9$. D'après le lemme de Sterbenz, toutefois, cette soustraction est exacte, et $x_k$ est une donnée d'entrée exacte, de sorte que la seule erreur sur $d_k$ provient de la moyenne courante, soit au plus quelques dizaines d'ulps à l'échelle $|m|$ sur $10^5$ pas. Chaque quantité ajoutée à $M_k$ est donc un écart d'échelle $s$, si bien que les erreurs d'arrondi des mises à jour s'introduisent relativement à $s^2$ et non à $m^2$. Même un décalage constant $\varepsilon$ sur la moyenne ne modifie une somme de carrés centrés que de $N\varepsilon^2$, car le terme du premier ordre multiplie $\sum_i(x_i-m)=0$. En pratique, l'erreur de Welford épouse la sensibilité intrinsèque du problème, $u|m|/s\approx 1.1\times10^{-7}$, tandis que la formule naïve en une passe accuse une erreur de $(m/s)^2 u\approx 100$.

<!--en:9e758a61-->
Comparons ces trois méthodes – formule naïve en une passe, Welford et référence en deux passes – sur $10^5$ échantillons fp64 de moyenne $10^9$ et de variance $1$ :

<!--en:fbc5c2b1-->
L'estimation naïve en une passe ressort comme un multiple exact de $128$ (typiquement $0$, $\pm128$ ou $\pm256$), sans aucun rapport avec la vraie variance $1$, et fréquemment strictement négative. Pourquoi $128$ ? Tant $\frac1N\sum x_i^2$ que $m^2$ appartiennent à $[2^{59}, 2^{60})$, où deux nombres fp64 adjacents sont espacés de $2^{59-52}=128$ ; leur différence ne peut donc être qu'un multiple de $128$, soit notre erreur prédite d'environ $100$ quantifiée sur la grille. La récurrence de Welford, en revanche, coïncide avec la référence en deux passes sur au moins sept chiffres – et souvent huit ou neuf, car des erreurs d'arrondi de signes opposés se compensent partiellement au fil de la somme.

<!--en:f6f531f6-->
La même prudence s'impose chaque fois qu'une variance est accumulée en une passe, par exemple lors du calcul de statistiques en flux sur un jeu de données. (Les moments courants maintenus par la normalisation par lots pour l'inférence sont des moyennes mobiles exponentielles, voir la :numref:`sec_batch_norm`, qui ne soustraient pas de grandes sommes cumulées.)

<!--en:3442b58e-->
### Ordre de sommation

<!--en:235baa6a-->
Tant la variance naïve que la référence en deux passes additionnent $10^5$ nombres, et en virgule flottante l'ordre d'addition compte. Chaque addition introduit un facteur $(1+\delta_k)$, de sorte que dans une simple somme de gauche à droite le premier terme traverse la totalité des $n-1$ arrondis. Au premier ordre en $u$, une somme de gauche à droite vérifie

<!--en:0f7b4446-->
Comme les premiers termes accumulent l'erreur d'arrondi de toutes les additions ultérieures, l'erreur du pire cas croît linéairement avec $n$. La sommation *par paires* évite cela en sommant récursivement les deux moitiés du tableau : chaque terme ne traverse ainsi que $\log_2 n$ additions et la borne se réduit à $u\log_2 n\sum_i|x_i|$ ; la fonction `sum` de NumPy utilise une variante par blocs de ce principe. La sommation compensée de Kahan va encore plus loin en conservant l'erreur d'arrondi de chaque addition dans une variable de correction courante pour obtenir une borne d'erreur indépendante de $n$ (exercice :exref:`ex_mdl-numerical-stability-conditioning-summation-error-growth`). Additionnons $10^7$ copies de la valeur fp32 $0.1$ (dont la valeur stockée vaut $0.100000001490\ldots$) à la fois de gauche à droite et par paires, en complétant le tableau par des zéros jusqu'à $2^{24}$ entrées avant d'additionner itérativement les paires adjacentes :

<!--en:fb42a8b3-->
La somme de gauche à droite s'achève à $1{,}087{,}937$ – près de 9 % trop haut, bien que toujours à l'intérieur de sa borne $(n-1)u\sum_i|x_i|\approx6\times10^5$. La sommation par paires aboutit à $1{,}000{,}000$, à moins de $0.015$ de la somme exacte et largement sous sa borne $u\log_2 n\sum_i|x_i|\approx1.4$.

<!--en:5daecbfb-->
Le responsable de la dérive de gauche à droite est ce même effet de grille qui effaçait les petites mises à jour de poids : chaque terme ajouté est arrondi selon l'espacement de la somme partielle courante. Dès que la somme franchit $2^{19}=524{,}288$, les nombres fp32 sont espacés de $1/16$, si bien que $0.1$ représente $1.6$ pas de grille et que chaque addition s'arrondit par excès à deux pas, soit $0.125$ – une surestimation de 25 %. Au-dessus de $2^{20}$, l'espacement double à $1/8$ et chaque terme s'arrondit encore à $0.125$ ; plus tôt, entre $2^{17}$ et $2^{19}$, il s'arrondissait par défaut à $0.09375$. Comme l'addition en virgule flottante n'est pas associative, une réduction parallèle sur des fils d'exécution GPU ne produit pas nécessairement les mêmes bits d'un périphérique ou d'une exécution à l'autre. Heureusement, la récurrence de Welford se prête elle aussi à une réduction par paires : la règle de fusion de l'exercice :exref:`ex_mdl-numerical-stability-conditioning-pairwise-merge` combine les statistiques de deux sommes partielles, mécanisme utilisé en entraînement distribué pour fusionner les moments courants entre périphériques.

<!--en:38d6e966-->
## Conditionnement

<!--en:032fc82d-->
Le nombre de conditionnement d'une matrice et les facteurs de filtrage de la régression ridge sont développés dans la :numref:`sec_mdl-svd-low-rank`. Ce qui est nouveau ici, ce sont les notions d'erreur directe et d'erreur rétrograde, une formule mesurant l'erreur rétrograde, ainsi que le coût en chiffres significatifs des équations normales.

<!--en:a4111e72-->
### Deux droites presque parallèles

<!--en:cd772604-->
Jusqu'ici, le résultat d'un calcul était un scalaire. Pour un système linéaire, c'est un vecteur, et la :numref:`subsec_mdl-condition-number` a montré sur le système

<!--en:b664cc5e-->
à quel point un tel résultat peut être fragile. La solution est $(1,1)$, et augmenter le second membre de la deuxième équation de $10^{-4}$ – une variation relative des données de $3.5\times10^{-5}$ – la déplace en $(0,2)$. Chaque équation représente une droite du plan, et la solution est leur point d'intersection. Ces deux droites ont pour pentes $-1$ et $-0.9999$ et se coupent sous un angle de $0.003^\circ$, de sorte qu'un infime décalage de l'une fait glisser le point d'intersection très loin le long de l'autre (:numref:`fig_mdl-opt-two-lines`).

<!--en:f1cc3981-->
![Un système linéaire est sensible lorsque ses droites sont presque parallèles. (a) Deux droites perpendiculaires se coupent en $(1,1)$ ; décaler la seconde de $0.1$ déplace l'intersection de 5 % : amplification $1$, $\kappa=1$. (b) Les droites $x_1+x_2=2$ et $x_1+1.1x_2=2.1$ se coupent aussi en $(1,1)$, mais ce même décalage envoie l'intersection en $(0,2)$, soit une variation de 100 % issue d'une variation de 3,4 % sur $\mathbf{b}$ : amplification $29$, majorée par $\kappa\approx42$. Le système du texte, avec $1.0001$ au lieu de $1.1$, présente la même géométrie sous un angle de $0.003^\circ$ avec $\kappa\approx4\times10^4$.](../img/mdl-opt-two-lines.svg)

<!--en:f1eb4ff3-->
Lisons à présent ces mêmes nombres en sens inverse. Supposons qu'un solveur ait renvoyé $\hat{\mathbf x}=(0,2)$ pour le système initial. Son **erreur directe**, c'est-à-dire la distance à la vraie solution, atteint 100 %. Pourtant, $(0,2)$ est la solution exacte d'un problème voisin, celui dont la coordonnée $b_2$ a été modifiée de $10^{-4}$. La plus petite perturbation des données possédant cette propriété s'appelle l'**erreur rétrograde**. Un solveur présentant une erreur rétrograde minuscule a résolu exactement un problème très proche, tout en pouvant rester fort loin de la vraie réponse.

<!--en:80af0f46-->
L'ampleur possible de cet écart est une propriété du problème, et non du solveur. C'est de nouveau le nombre de conditionnement de la :numref:`subsec_mdl-relative-condition-number`, appliqué cette fois à la fonction $\mathbf b\mapsto\mathbf A^{-1}\mathbf b$ : le plus grand facteur par lequel une variation relative de l'entrée peut se traduire en variation relative de la sortie, pris sur tous les seconds membres et toutes les directions de perturbation. Pour une matrice de valeurs singulières $\sigma_1\ge\cdots\ge\sigma_d>0$, ce facteur vaut $\kappa(\mathbf A)=\sigma_1/\sigma_d$ (:numref:`subsec_mdl-condition-number`), soit environ $4\times10^4$ pour nos deux droites. Le décalage $(0,10^{-4})$ en réalise $2.8\times10^4$, car il n'est pas exactement aligné avec la direction d'amplification maximale.

<!--en:87a0dc96-->
### Erreur rétrograde et erreur directe

<!--en:eccc0dbf-->
Pour un système linéaire $\mathbf A\mathbf x=\mathbf b$ et une solution calculée $\hat{\mathbf x}$, l'erreur directe vaut $\|\hat{\mathbf x}-\mathbf x\|/\|\mathbf x\|$ et l'erreur rétrograde est la taille de la plus petite modification des données rendant $\hat{\mathbf x}$ exacte. Un algorithme est **stable au sens rétrograde** (backward stable) si son erreur rétrograde est de l'ordre de $u$, c'est-à-dire s'il renvoie la solution exacte d'un problème qui ne diffère du problème posé que d'environ un arrondi sur les données. La décomposition en valeurs singulières (SVD) et la décomposition QR sont stables au sens rétrograde, tout comme l'est en pratique la décomposition LU avec pivotage utilisée par `np.linalg.solve`. La variance naïve en une passe ne l'est pas : la variance de tout jeu de données étant positive ou nulle, une sortie strictement négative n'est la variance exacte d'aucun jeu de données.

<!--en:cc361c56-->
La définition demande de minimiser sur l'ensemble des perturbations possibles des données. Heureusement, pour les perturbations portant sur la matrice, ce minimum admet une expression fermée calculable à partir du résidu.

<!--en:ff31aac7-->
**Proposition (erreur rétrograde à partir du résidu).** *Soient $\hat{\mathbf x}\ne\mathbf 0$ et $\mathbf r=\mathbf b-\mathbf A\hat{\mathbf x}$. La plus petite norme $\|\Delta\mathbf A\|_2$ telle que $(\mathbf A+\Delta\mathbf A)\hat{\mathbf x}=\mathbf b$ vaut $\|\mathbf r\|/\|\hat{\mathbf x}\|$, atteinte par $\Delta\mathbf A=\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$.*

<!--en:74d7a271-->
**Démonstration.** Toute matrice $\Delta\mathbf A$ de ce type vérifie $\Delta\mathbf A\hat{\mathbf x}=\mathbf b-\mathbf A\hat{\mathbf x}=\mathbf r$, d'où $\|\mathbf r\|\le\|\Delta\mathbf A\|\,\|\hat{\mathbf x}\|$. La matrice de rang un $\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$ envoie bien $\hat{\mathbf x}$ sur $\mathbf r$, et sa norme vaut $\|\mathbf r\|\,\|\hat{\mathbf x}\|/\|\hat{\mathbf x}\|^2=\|\mathbf r\|/\|\hat{\mathbf x}\|$. $\blacksquare$

<!--en:84c565ec-->
Rapportée à la norme de $\mathbf A$, l'erreur rétrograde relative s'écrit

<!--en:90c920f0-->
Un petit résidu certifie une petite erreur rétrograde, quel que soit le conditionnement du problème. Pour $\hat{\mathbf x}=(0,2)$ dans le système des deux droites, $\mathbf r=(0,-10^{-4})$ et $\omega=10^{-4}/(2.00005\cdot2)=2.5\times10^{-5}$. La variante qui perturbe également $\mathbf b$ est due à Rigal et Gaches (voir :citet:`Higham.2002`). En virgule flottante, le résidu est lui-même évalué avec des erreurs d'arrondi, de sorte que les valeurs affichées de $\omega$ inférieures à environ $u$ ne sont que du bruit numérique.

<!--en:3101d10e-->
Le nombre de conditionnement convertit l'erreur rétrograde en erreur directe. C'est le résultat essentiel à retenir, et sa démonstration n'utilise que les deux normes $\|\mathbf A\|=\sigma_1$ et $\|\mathbf A^{-1}\|=1/\sigma_d$ (:numref:`sec_mdl-svd-low-rank`).

<!--en:a36ca097-->
**Proposition (erreur directe $\le$ nombre de conditionnement $\times$ erreur rétrograde).** *Soit $\mathbf{A}$ inversible, soit $\mathbf{A}\mathbf{x} = \mathbf{b}$, et supposons que le vecteur calculé $\hat{\mathbf{x}}$ résolve exactement un système voisin, $(\mathbf{A} + \Delta\mathbf{A})\,\hat{\mathbf{x}} = \mathbf{b}$ avec $\|\Delta\mathbf{A}\| \le \omega \|\mathbf{A}\|$. Alors*

<!--en:a024330e-->
**Démonstration.** Retrancher $\mathbf{A}\mathbf{x} = \mathbf{b}$ de $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ donne $\mathbf{A}(\hat{\mathbf{x}} - \mathbf{x}) = -\Delta\mathbf{A}\,\hat{\mathbf{x}}$, d'où $\hat{\mathbf{x}} - \mathbf{x} = -\mathbf{A}^{-1}\Delta\mathbf{A}\,\hat{\mathbf{x}}$ et

<!--en:c58a8be2-->
L'erreur est ici mesurée relativement à $\hat{\mathbf x}$, le vecteur dont nous disposons. Relativement à la vraie solution $\mathbf x$, substituer $\|\hat{\mathbf x}\|\le\|\mathbf x\|+\|\hat{\mathbf x}-\mathbf x\|$ puis résoudre en $\|\hat{\mathbf x}-\mathbf x\|$ fournit la borne $\kappa\omega/(1-\kappa\omega)$ lorsque $\kappa\omega<1$, identique au premier ordre. Sur le système des deux droites, $\kappa\omega=4\times10^4\cdot
2.5\times10^{-5}=1.0$, et l'erreur rapportée à $\hat{\mathbf x}$ vaut $\|(-1,1)\|/\|(0,2)\|=0.71$, bien à l'intérieur de la borne. Pour une perturbation portant sur le second membre plutôt que sur la matrice, la borne correspondante figure dans la :numref:`subsec_mdl-condition-number`.

<!--en:7df9ad92-->
Un solveur stable au sens rétrograde vérifie $\omega\approx u$, et passer au logarithme décimal $\log_{10}$ de la borne donne la règle empirique

<!--en:e62bc217-->
Cette règle exprime un pire cas. Une matrice vérifiant $\kappa=10^3$ peut faire perdre trois des sept chiffres décimaux de fp32. L'exemple fil conducteur du chapitre $\tfrac12(x_1^2+1000x_2^2)$ possède ce même $\kappa$ sans pourtant perdre aucun chiffre : sa matrice étant diagonale, chaque inconnue ne demande qu'une seule division correctement arrondie.

<!--en:110825a9-->
### Exemple : la matrice de Hilbert

<!--en:d25a6d9b-->
La **matrice de Hilbert** $\mathbf H_{ij}=1/(i+j-1)$, $i,j=1,\ldots,n$, présente un nombre de conditionnement qui croît exponentiellement avec $n$ : ses lignes deviennent presque parallèles, tout comme nos deux droites ci-dessus. Nous résolvons $\mathbf H\mathbf x=\mathbf b$ avec $\mathbf b=\mathbf H\mathbf 1$, dont la solution exacte est $\mathbf 1$, et comparons l'erreur directe à la règle empirique ainsi qu'à l'erreur rétrograde de l':eqref:`eq_mdl-opt-residual-backward-error`. Une mise en garde s'impose avant de juger le solveur. Calculer $\mathbf b=\mathbf H\mathbf 1$ en fp64 arrondit chaque coordonnée de $\mathbf b$, introduisant une modification relative des données de taille $u$ avant même le lancement du solveur. (Arrondir les coefficients $1/3$, $1/7$, … ne nuit pas ici, puisque $\mathbf b$ est construit à partir de la matrice telle qu'elle est stockée.) Combien cet arrondi initial coûte-t-il à lui seul ? Tout nombre fp64 étant rationnel, le système stocké peut aussi être résolu sans le moindre arrondi par élimination de Gauss–Jordan sur des coefficients `Fraction`. Le tableau juxtapose l'erreur de cette résolution exacte à celle de `np.linalg.solve`.

<!--en:4f47b596-->
Pour les dimensions $n \in \{4, 6, 8, 10, 12\}$, nous construisons maintenant la matrice de Hilbert $n \times n$ `H` et le second membre `b = H @ x_true`, en comparant le solveur en virgule flottante `np.linalg.solve(H, b)` à `solve_exact(H, b)` selon le nombre de conditionnement, l'erreur directe, le nombre de chiffres conservés et l'erreur rétrograde :

<!--en:256bf733-->
Le nombre de chiffres conservés chute d'environ $13$ pour $n=4$ à nettement moins d'un chiffre pour $n=12$, tandis que l'erreur rétrograde demeure inférieure ou égale à environ $10^{-16}$ : chaque vecteur calculé résout un système qui ne diffère du système stocké qu'au seizième ou dix-septième chiffre. Faut-il alors incriminer le solveur pour ces chiffres perdus ? La dernière colonne l'acquitte entièrement. La résolution exacte du système stocké, qui ne commet aucune erreur d'arrondi, manque $\mathbf 1$ d'une erreur du même ordre sur chaque ligne, soit environ $10^{-7}$, $10^{-4}$ et $10^{-1}$ pour $n=8$, $10$ et $12$. Les chiffres ont été perdus au moment où $\mathbf b$ a été stocké, avant même l'intervention du moindre solveur. La règle empirique se révèle pessimiste d'environ un chiffre (d'un demi-chiffre à un chiffre et demi selon la ligne), car l'erreur n'est pas alignée avec la direction la plus amplifiée. En $n=12$, $\kappa u\approx2$ et la borne ne contraint plus rien. Les dernières décimales varient selon la version de LAPACK, mais la tendance reste identique.

<!--en:15aeb25f-->
### Conditionnement des équations normales

<!--en:1975569c-->
Le problème des moindres carrés $\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2$ pour une matrice $\mathbf A\in\mathbb R^{n\times d}$ de plein rang colonne est résolu par les équations normales $\mathbf{A}^\top\mathbf{A}\mathbf{w}=\mathbf{A}^\top\mathbf{b}$. C'est un chemin algébriquement équivalent qui transite par une matrice moins bien conditionnée (:numref:`subsec_mdl-condition-number`) :

<!--en:01dee8d8-->
Nous avons déjà rencontré ce phénomène avec la variance en une passe : la formule commode élève au carré le nombre de conditionnement du problème. D'après la règle empirique, les équations normales peuvent perdre environ $2\log_{10}\kappa$ chiffres. Une résolution par factorisation QR ($\mathbf A=\mathbf Q\mathbf R$ avec $\mathbf Q$ à colonnes orthonormées et $\mathbf R$ triangulaire) ou par SVD opère directement sur $\mathbf A$ et ne perd qu'environ $\log_{10}\kappa$ chiffres, *lorsque le résidu $\mathbf b-\mathbf A\mathbf w$ est petit*. En présence d'un grand résidu, le problème des moindres carrés est lui-même plus sensible : son nombre de conditionnement vaut environ $\kappa+\kappa^2\tan\theta$, où $\theta$ désigne l'angle entre $\mathbf b$ et l'espace colonne de $\mathbf A$. Les méthodes QR et SVD perdent alors elles aussi près de $2\log_{10}\kappa$ chiffres, mais jamais plus que ce qu'impose le problème, tandis que les équations normales en perdent autant quel que soit le résidu.

<!--en:88ed4838-->
L'exemple fil conducteur du chapitre est trop bien conditionné pour illustrer cet écart : sa matrice vérifie $\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$, soit $\kappa(\mathbf A)=\sqrt{1000}\approx32$. La cellule suivante construit donc des matrices plus ardues, vérifiant $\kappa(\mathbf A)=10^3$ et $10^6$, à partir de facteurs orthonormés aléatoires et d'un second membre appartenant à l'espace colonne (résidu nul). Nous attendons des écarts de trois et de six chiffres :

<!--en:9764538f-->
Pour $\kappa(\mathbf A)=10^3$, les équations normales conservent environ $10$ à $12$ chiffres contre environ $14$ pour `lstsq`, et pour $10^6$ environ $4$ à $6$ chiffres contre $11$ à $13$. Les nombres exacts fluctuent d'un ou deux chiffres d'une exécution à l'autre, mais l'écart se répartit autour de $\log_{10}\kappa$, le plus souvent à moins d'un chiffre près. C'est pourquoi `lstsq` et la pseudo-inverse de la :numref:`subsec_mdl-pseudoinverse` s'appuient sur la SVD plutôt que sur $(\mathbf A^\top\mathbf A)^{-1}\mathbf A^\top$.

<!--en:be001942-->
### Régularisation ridge et conditionnement

<!--en:0264bb49-->
Lorsque $\kappa(\mathbf A)$ lui-même est grand, parce que les caractéristiques sont quasi colinéaires ou que la matrice est déficiente en rang, aucun choix d'algorithme ne suffit : il faut modifier le problème. Une première transformation préserve la solution. Un **préconditionneur** effectue un changement de variables rendant le nouveau problème mieux conditionné tout en permettant de ramener sa solution à celle du problème initial. Diviser chaque colonne de $\mathbf A$ par sa norme en est un exemple (exercice :exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`), et les pas adaptés coordonnée par coordonnée de la :numref:`sec_mdl-adaptive-stochastic-methods` jouent ce même rôle au cœur d'un optimiseur.

<!--en:67ffd154-->
La régularisation ridge modifie également la solution elle-même. Elle minimise $\tfrac12\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2+\tfrac\lambda2\|\mathbf{w}\|^2$, dont le minimiseur est

<!--en:4da7b455-->
soit la solution ridge de la :numref:`subsec_mdl-pseudoinverse`. Soient $\sigma_1\ge\cdots\ge\sigma_d\ge0$ les valeurs singulières de $\mathbf A\in\mathbb R^{n\times d}$, avec $\sigma_i=0$ au-delà de son rang. La matrice $\mathbf A^\top\mathbf A+\lambda\mathbf I$ partage les vecteurs propres de $\mathbf A^\top\mathbf A$ avec pour valeurs propres $\sigma_i^2+\lambda\ge\lambda>0$. Elle est donc définie positive, et par suite inversible même lorsque $\mathbf A$ est déficiente en rang, avec

<!--en:93033a34-->
Dès que $\sigma_1>\sigma_d$, ce rapport décroît strictement avec $\lambda$ (sa dérivée vaut $(\sigma_d^2-\sigma_1^2)/(\sigma_d^2+\lambda)^2<0$) et tend vers $1$ lorsque $\lambda\to\infty$. Ajouter $\lambda$ relève le plancher du spectre. Tant que $\lambda\ll\sigma_1^2$, le plafond bouge à peine, si bien que $\kappa$ décroît approximativement en $1/\lambda$ dès que $\lambda\gg\sigma_d^2$. Le terme d'amortissement des optimiseurs du second ordre et la régularisation diagonale (jitter) ajoutée à une matrice à noyau en régression par processus gaussiens (:numref:`chap_gp`) ne sont autres que ce terme $\lambda\mathbf I$ sous d'autres noms.

<!--en:85d189e6-->
Le prix à payer est un changement de minimiseur. Avec nos notations actuelles, où les $\mathbf v_i$ désignent les vecteurs singuliers droits de $\mathbf A$ et $\mathbf w_0=\mathbf A^+\mathbf b$ la solution des moindres carrés de norme minimale, les facteurs de filtrage de la :numref:`subsec_mdl-pseudoinverse` s'écrivent

<!--en:77623d71-->
La régularisation ridge amortit surtout les directions associées à de petites valeurs singulières $\sigma_i$, qui sont précisément celles où la résolution non régularisée amplifie les erreurs sur les données d'un facteur $1/\sigma_i$. La :numref:`fig_mdl-opt-conditioning-ellipse` montre cet effet sur les lignes de niveau ; chaque panneau étant centré sur son propre minimiseur, le déplacement du minimiseur vers l'origine n'y est pas représenté.

<!--en:7782d3d5-->
![Lignes de niveau de l'objectif des moindres carrés avant et après ajout du terme ridge $\tfrac\lambda2\|\mathbf{w}\|^2$, tracées pour $\kappa=16$ afin que les deux panneaux restent lisibles (le choix $\kappa=1000$ de l'exemple fil conducteur apparaîtrait comme un segment). La pénalité relève de $\lambda$ chaque valeur propre de $\mathbf{A}^\top\mathbf{A}$ ; les demi-axes, proportionnels à $1/\sqrt{\sigma_i^2+\lambda}$, s'allongent là où la courbure est faible, et la vallée s'arrondit en cuvette. En orange : itérés de la descente de gradient issus du même point initial avec le meilleur pas fixe de chaque panneau ; flèches vertes : axes principaux, étiquetés par leur courbure.](../img/mdl-opt-conditioning-ellipse.svg)

<!--en:d195e7b3-->
Ce même $\kappa$ gouverne le nombre de pas de la descente de gradient sur l'objectif ridge. Munie du meilleur pas fixe, la descente de gradient sur une forme quadratique de nombre de conditionnement $\kappa>1$ contracte l'erreur d'un facteur $\rho=(\kappa-1)/(\kappa+1)$ à chaque pas (:numref:`sec_mdl-gradient-based-optimization`). Partant de l'origine, où l'erreur initiale vaut $-\mathbf w^\star$, son erreur relative vérifie $\|\mathbf w_k-\mathbf w^\star\|/\|\mathbf w^\star\|\le\rho^k$ après $k$ pas, de sorte qu'une tolérance $0<\mathrm{tol}<1$ est atteinte en au plus

<!--en:29cd6653-->
La seconde inégalité découle de $\log\frac{\kappa+1}{\kappa-1}=2\,\mathrm{artanh}(1/\kappa)\ge2/\kappa$. Pour gagner six chiffres décimaux, elle prévoit $\tfrac12\log10^6=6.9$ pas par unité de $\kappa$ ; une exécution en dimension supérieure à deux peut se terminer plus tôt (exercice :exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`).

<!--en:6070516e-->
Combien de pas une valeur donnée de $\lambda$ permet-elle d'économiser, et à quel prix ? Mesurons ces deux aspects sur notre exemple fil conducteur. Son objectif $\tfrac12(w_1^2+1000w_2^2)-w_1-1000w_2$ correspond à un problème de moindres carrés avec $\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$ et $\mathbf A^\top\mathbf b=(1,1000)$. Son minimiseur étant $(1,1)$, le minimiseur ridge affiche directement les deux facteurs de filtrage. La fonction `gd_iterations` exécute la descente de gradient au meilleur pas fixe et renvoie le nombre d'itérations ainsi que le minimiseur ridge :

<!--en:b01eb3fd-->
Le nombre de conditionnement tombe de $1000$ à $2$ lorsque $\lambda$ passe de $0$ à $1000$, et le nombre de pas chute de concert, passant de $6{,}908$ à $13$. Le rapport du nombre de pas à $\kappa$ reste voisin de $6.9$ (pour un petit $\kappa$, l'approximation $2/\kappa$ devient lâche et l'arrondi à l'entier supérieur compte). La dernière colonne indique le prix de cette économie. Pour $\lambda=1$, la direction lente ($\sigma^2=1$) est réduite de moitié à $0.5$, tandis que la direction raide ($\sigma^2=1000$) ne bouge que de $0.1\%$. Pour $\lambda=1000$, la direction raide est elle aussi réduite de moitié. Un balayage en $\lambda$ trace conjointement $\kappa$ et le nombre de pas :

<!--en:b0662800-->
En échelle log–log, les deux courbes demeurent parallèles, espacées d'un facteur $6.9$, avec une pente proche de $-1$ tant que $\lambda$ se situe nettement entre les valeurs propres $1$ et $1000$. La régularisation ridge améliore ainsi simultanément le conditionnement de la résolution linéaire et celui de la descente de gradient, au prix d'une contraction de la solution. La :numref:`subsec_mdl-weight-decay-duality` montre que la pénalité $\tfrac\lambda2\|\mathbf w\|^2$ équivaut à une contrainte sur $\|\mathbf w\|$, si bien qu'un paramètre $\lambda$ choisi pour des raisons statistiques fixe du même coup le conditionnement numérique du calcul.

<!--en:3ce0d1d9-->
Aucun de ces outils ne couvre toutefois une erreur qui s'amplifie au fil de nombreuses étapes successives, telle que la propagation d'un gradient à travers une centaine de couches ; la :numref:`sec_numerical_stability` aborde cette question.

<!--en:30ac03ff-->
## Résumé

<!--en:0a12b873-->
Un format en virgule flottante stocke les nombres avec environ $p$ bits de précision relative et une plage d'exposants finie. Chaque arrondi introduit une erreur relative d'au plus $u=2^{-p-1}$, tandis que le dépassement de capacité, le soupassement et l'effacement d'une petite mise à jour constituent des effets absolus que le modèle relatif ne montre pas. Le softmax et l'entropie croisée échouent lorsqu'ils transitent par des valeurs irreprésentables dans le format choisi, et la variance en une passe parce qu'elle soustrait deux grands nombres presque égaux, alors qu'aucune de leurs sorties finales n'est extrême. Le décalage par le maximum, le calcul de l'entropie croisée directement à partir des logits et la récurrence de Welford évitent ces détours. Le nombre de conditionnement relatif $\kappa_f=|xf'/f|$ distingue un mauvais algorithme d'un problème difficile : lorsqu'il est petit mais que le résultat calculé est mauvais, c'est l'algorithme qui est en cause. Pour un système linéaire, $\kappa(\mathbf A)$ majore l'erreur directe par $\kappa$ fois l'erreur rétrograde – certifiée par le résidu –, de sorte qu'environ $\log_{10}\kappa$ chiffres sont perdus, et le double en passant par les équations normales. La régularisation ridge ajoute $\lambda$ au carré de chaque valeur singulière, abaissant $\kappa$ tant pour la résolution linéaire que pour la descente de gradient, au prix d'une contraction de la solution par les facteurs de filtrage $\sigma_i^2/(\sigma_i^2+\lambda)$.

<!--en:2294243a-->
## Exercices

<!--en:54106c70-->
1. **Fenêtre de mise à l'échelle de la perte.** La mise à l'échelle de la perte multiplie la perte par un facteur $S$, ce qui multiplie chaque gradient par $S$, puis divise les gradients par $S$ après leur conversion en fp32. En fp16, le plus petit nombre normal vaut $2^{-14} \approx 6.1 \times 10^{-5}$, le plus petit nombre sous-normal vaut $2^{-24} \approx 6.0 \times 10^{-8}$ (les valeurs sous $2^{-25}$ s'arrondissent à zéro), et le plus grand nombre fini vaut $65504$. Supposez que les coefficients non nuls exacts du gradient d'un réseau aient des modules compris entre $10^{-9}$ et $10^{-1}$, et que la passe arrière calcule les gradients mis à l'échelle en fp16.
    1. Trouvez toutes les puissances de deux $S$ pour lesquelles chaque gradient mis à l'échelle est un nombre normal en fp16.
    1. Les gradients d'un réseau plus profond ont des modules compris entre $10^{-12}$ et $10^{-1}$. Montrez qu'aucun facteur d'échelle ne permet de les maintenir tous dans la plage normale. Prenez la plus grande puissance de deux $S$ évitant tout dépassement de capacité. Combien de bits significatifs conserve alors un gradient mis à l'échelle dont le module initial vaut $10^{-12}$, et quelle est son erreur d'arrondi relative ?
    1. La mise à l'échelle dynamique de la perte (:numref:`subsec_loss_scaling`) choisit le plus grand facteur évitant le dépassement de capacité et sacrifie par conséquent les plus petits gradients. Pourquoi est-il préférable de sacrifier cette extrémité-là ?
    1. Comment changent les réponses aux deux premières sous-questions lorsque les gradients sont calculés en bf16 ?
   :exlabel:`ex_mdl-numerical-stability-conditioning-loss-scale-window`

<!--en:622686bd-->
1. [code] **Incriminer le problème ou l'algorithme.** Chacune des expressions ci-dessous est évaluée en fp32. Pour chacune d'elles, calculez le nombre de conditionnement relatif de l':eqref:`eq_mdl-opt-kappa-f` associé à la *fonction* dans le régime indiqué, ainsi que le facteur d'annulation de l':eqref:`eq_mdl-opt-cancellation-factor` de la *formule telle qu'elle est écrite*. Déterminez si le problème ou l'algorithme est en faute, puis réécrivez la formule afin que son erreur corresponde à celle du problème. Confrontez les deux écritures à fp64.
    1. La racine de plus petit module de $ax^2 + bx + c = 0$ pour $b > 0$ et $b^2 \gg 4|ac|$, vue comme fonction de $c$, par exemple pour $a = c = 1$ et $b = 10^4$. (Indication : multipliez par l'expression conjuguée.)
    1. La fonction $\log(1 - e^{-x})$ pour $x > 0$, qui calcule $\log(1 - q)$ à partir de $\log q = -x$, en $x \in \{10^{-6}, 10^{-3}, 1, 20\}$. Trouvez une formulation précise pour les petits $x$ et une autre précise pour les grands $x$, puis choisissez un point de bascule.
    1. L'entropie croisée binaire d'un logit $t$ associé à l'étiquette $1$, $\log(1+e^{-t})$, pour $t\in\{-800,-50,0,50\}$. Pour lesquelles de ces valeurs la formule écrite telle quelle dépasse-t-elle la capacité, et pour lesquelles renvoie-t-elle $0$ ? Montrez que $\max(-t,0)+\mathrm{log1p}(e^{-|t|})$ lui est égale, ne déborde jamais et ne perd aucun chiffre. À quelle partie de l'encadrement du log-somme-exp correspond-elle ?
    1. $\sqrt{x+1}-\sqrt x$ en $x=10^8$.
   :exlabel:`ex_mdl-numerical-stability-conditioning-blame`

    *La question 2 est adaptée de Martin Mächler, [Accurately Computing log(1 − exp(−|a|))](https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf), section 2.*

<!--en:47f4de5d-->
1. [code] **Équations normales en virgule flottante.** Les équations normales élèvent le nombre de conditionnement au carré selon l':eqref:`eq_mdl-opt-kappa-squared`.
    1. Pour $\tau > 0$, la matrice $\mathbf{A}$ de taille $(m + 1) \times m$ introduite par :citet:`Lauchli.1961` comporte une première ligne de uns surmontant $\tau\mathbf{I}$. Calculez $\mathbf{A}^\top\mathbf{A}$, les valeurs singulières de $\mathbf{A}$ et $\kappa(\mathbf{A})$. Montrez que pour $\tau = 10^{-8}$, la matrice $\mathbf{A}^\top\mathbf{A}$ s'arrondit en une matrice singulière en fp64. Combien de chiffres exacts la règle empirique de la :numref:`subsec_mdl-conditioning-revisited` prédit-elle pour une résolution aux moindres carrés par factorisation QR avec cette matrice $\mathbf{A}$ lorsque $\mathbf b$ appartient à l'image de $\mathbf A$ ? Qu'est-ce qui change dans cette prédiction lorsque le résidu est grand ?
    1. Modifiez la cellule `#numerical-stability-conditioning-normal-equations` afin de balayer $\kappa(\mathbf{A}) = 10^k$ pour $k = 2, \ldots, 10$. Tracez le nombre de chiffres exacts des équations normales et de `lstsq` en fonction de $k$, aux côtés des deux droites issues de la règle empirique $16-2k$ et $16-k$. À partir de quel $k$ la règle prédit-elle que les équations normales ne conservent plus aucun chiffre exact, et qu'observez-vous en ce point ?

<!--en:8cfb82fe-->
1. [code] **Mise à l'échelle des caractéristiques comme préconditionnement.** Des caractéristiques mesurées dans des unités différentes confèrent aux colonnes d'une matrice de design des normes très disparates. Soit $\mathbf{X}$ une matrice $200 \times 5$ à entrées gaussiennes centrées réduites, posez $\mathbf{A} = \mathbf{X}\,\mathrm{diag}(1, 3, 10, 30, 100)$ et $\mathbf{b} = \mathbf{A}\mathbf{w}^\star$ pour un vecteur $\mathbf{w}^\star$ aléatoire.
    1. Appliquez `gd_iterations` de la cellule `#numerical-stability-conditioning-ridge`, qui prend en argument $\mathbf A^\top\mathbf A$ et $\mathbf A^\top\mathbf b$, à cette matrice pour $\lambda = 0$. Calculez $\kappa(\mathbf{A}^\top\mathbf{A})$ et comparez le nombre de pas à la borne de l':eqref:`eq_mdl-opt-gd-iteration-bound`. Expliquez l'écart observé à l'aide des composantes de l'erreur initiale selon les deux vecteurs propres extrêmes de $\mathbf A^\top\mathbf A$.
    1. Divisez chaque colonne de $\mathbf{A}$ par sa norme et répétez la mesure. Comment le minimiseur du problème remis à l'échelle permet-il de retrouver $\mathbf{w}^\star$ ?
    1. La question 2 de l'exercice :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any` de la :numref:`sec_mdl-curvature-methods` réécrit la descente de gradient dans de nouvelles coordonnées $\mathbf{u}$ liées par $\mathbf{w} = \mathbf T\mathbf{u}$ comme une descente de gradient sur le problème initial préconditionnée par une matrice définie positive $\mathbf P$, selon la mise à jour $\mathbf{w} \leftarrow \mathbf{w} - \eta\,\mathbf{P}^{-1}\nabla f(\mathbf{w})$. Quelles matrices $\mathbf T$ et $\mathbf P$ correspondent à la normalisation des colonnes ? Quel lien unit $\mathbf P$ à la diagonale de $\mathbf{A}^\top\mathbf{A}$ ?
   :exlabel:`ex_mdl-numerical-stability-conditioning-feature-scaling`

<!--en:4f1001d2-->
1. [code] **Arrondi stochastique.** ● L'arrondi stochastique :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015` arrondit un nombre réel $x$ situé entre deux valeurs représentables adjacentes $x_- < x_+$ vers $x_+$ avec probabilité $q = (x - x_-)/(x_+ - x_-)$ et vers $x_-$ sinon.
    1. Montrez que la valeur arrondie a pour espérance $x$ et pour variance $q(1 - q)\Delta^2 \le \Delta^2/4$, où $\Delta = x_+ - x_-$.
    1. Un poids bf16 part de $w = 1$ et reçoit $K = 1000$ mises à jour égales à $-10^{-4}$, chacune suivie d'un arrondi stochastique. Le poids demeure dans $[0.5, 1]$, où l'espacement bf16 vaut $\Delta = 2^{-8}$. Montrez que les erreurs d'arrondi commises à des pas distincts sont non corrélées, et prédisez l'espérance ainsi que l'écart-type du poids final. Quel poids final produit l'arrondi au plus proche ?
    1. Pour un nombre fp32 strictement positif, ajouter un entier tiré uniformément dans $\{0, \ldots, 2^{16} - 1\}$ à sa représentation binaire puis mettre à zéro les 16 bits de poids faible réalise un arrondi stochastique vers bf16. Expliquez pourquoi. Implémentez cet arrondi à côté de la fonction `to_bf16` de la :numref:`subsec_mdl-floating-point` et vérifiez les prédictions de la sous-question précédente sur 1000 exécutions indépendantes. Comparez avec une copie maîtresse en fp32 recevant les mêmes mises à jour.
   :exlabel:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`

<!--en:a75cd6c3-->
1. **Soustraction exacte.** ● Une soustraction peut être exacte tout en renvoyant une différence imprécise.
    1. Montrez que la borne de l':eqref:`eq_mdl-opt-cancellation-factor` est atteinte pour un choix convenable de $\delta_a$ et $\delta_b$ vérifiant $|\delta_a|,|\delta_b|\le u$.
    1. Démontrez le lemme de Sterbenz :cite:`Sterbenz.1974` : si $a$ et $b$ sont des nombres à virgule flottante au format de l':eqref:`eq_mdl-opt-float-format` tels que $b/2 \le a \le 2b$, alors $a - b$ est lui-même un nombre à virgule flottante, de sorte que la différence calculée est exacte. Supposez que le format inclut les nombres sous-normaux.
    1. Dans la cellule `#numerical-stability-conditioning-log1p`, la différence fp32 $a - b$ manque la vraie valeur $3.0 \times 10^{-7}$ d'environ 20 pour cent. Utilisez le lemme de Sterbenz et le nombre d'ulps affiché pour vérifier que la soustraction a été exacte, calculez les erreurs relatives sur les valeurs stockées de $a$ et $b$, et vérifiez que la borne de la première sous-question couvre bien l'erreur observée.
   :exlabel:`ex_mdl-numerical-stability-conditioning-exact-subtraction`

<!--en:7565325a-->
1. [code] **Fusion de moments courants.** ● L'entraînement à parallélisme de données calcule des statistiques sur des fragments de données avant de les combiner. Supposez que le fragment $A$ contienne $k_A$ valeurs de moyenne $m_A$ et de somme des carrés centrés $M_A$, et que le fragment $B$ contienne $k_B$ valeurs associées à $m_B$ et $M_B$.
    1. Établissez les formules exactes donnant la moyenne $m$ et la somme des carrés centrés $M$ de la réunion des deux fragments en fonction de $k_A$, $m_A$, $M_A$, $k_B$, $m_B$ et $M_B$.
    1. Montrez que le cas particulier $k_B = 1$ redonne la récurrence de Welford de l':eqref:`eq_mdl-opt-welford`.
    1. Découpez les $10^5$ échantillons de la cellule `#numerical-stability-conditioning-welford` en $2^j$ fragments de tailles quasi égales (`np.array_split`) pour $j \in \{1, 4, 8\}$. Calculez les statistiques de chaque fragment à l'aide de la récurrence de Welford, fusionnez-les par paires le long d'un arbre binaire, et comparez la variance obtenue à la référence en deux passes. Fusionnez une seconde fois ces fragments en additionnant leurs sommes $\sum_i x_i$ et $\sum_i x_i^2$ puis en appliquant la formule en une passe. Expliquez la différence.
   :exlabel:`ex_mdl-numerical-stability-conditioning-pairwise-merge`

<!--en:a1bf28f2-->
1. [code] **Croissance de l'erreur de sommation.** ● Posez $S_n = \sum_{i=1}^n x_i$ et notez $\hat S_n$ sa valeur calculée. La sommation séquentielle dans l'ordre vérifie dans le pire cas $|\hat S_n - S_n| \le (n - 1)\,u \sum_i |x_i| + O(u^2)$.
    1. Pour $n = 2^k$, la sommation récursive par paires scinde les termes en deux moitiés, somme récursivement chaque moitié, puis additionne les deux résultats. Démontrez qu'elle vérifie $|\hat S_n - S_n| \le u \log_2(n) \sum_i |x_i| + O(u^2)$.
    1. Pour $n \in \{2^4, 2^8, 2^{12}, 2^{16}, 2^{20}\}$ nombres aléatoires uniformes sur $[0, 1)$ stockés en fp32, mesurez les erreurs relatives de la sommation séquentielle (`np.cumsum(x)[-1]`), de `np.sum` (une sommation par paires par blocs) et de la sommation compensée de Kahan :cite:`Kahan.1965` par rapport à une référence en float64. La méthode de Kahan maintient une correction $c$ : après chaque addition $t = s + y$, elle pose $c = (t - s) - y$ et retranche $c$ au terme suivant. Tracez les trois erreurs en fonction de $n$ aux côtés des deux bornes théoriques.
    1. Comment croît l'erreur mesurée de la sommation séquentielle en fonction de $n$ par rapport à sa borne du pire cas, et pourquoi ? Pourquoi la somme de $10^7$ copies de $0.1$ étudiée dans le texte est-elle beaucoup plus proche du pire cas ?
    1. Qu'est-ce qui limite l'erreur des deux méthodes précises lorsque $n$ est grand ?
   :exlabel:`ex_mdl-numerical-stability-conditioning-summation-error-growth`

    *Adapté de Steven G. Johnson, [MIT 18.335 Introduction to Numerical Methods, Problem Set 1](https://ocw.mit.edu/courses/18-335j-introduction-to-numerical-methods-spring-2019/6e6730885b20bd046cbde805d15a4835_MIT18_335JS19_pset1.pdf), problème 4.*

<!--en:67278b54-->
1. [code] **Raffinement itératif en précision mixte.** ●● L'entraînement en précision mixte exécute l'essentiel de son arithmétique en basse précision tout en conservant en haute précision les quantités qui accumulent de petites corrections. Le raffinement itératif :cite:`Moler.1967,Carson.Higham.2018` applique ce même partage au système $\mathbf{A}\mathbf{x} = \mathbf{b}$ : la factorisation en $O(n^3)$ s'exécute en basse précision et seul le calcul de résidu en $O(n^2)$ s'effectue en haute précision. Partant d'une solution initiale $\mathbf{x}_0$ en fp32, il répète
   $$
   \mathbf{r}_k = \mathbf{b} - \mathbf{A}\mathbf{x}_k, \qquad
   (\mathbf{A} + \Delta\mathbf{A}_k)\,\mathbf{d}_k = \mathbf{r}_k, \qquad
   \mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{d}_k,
   $$
   où le résidu et la mise à jour sont calculés en fp64 tandis que la correction $\mathbf{d}_k$ provient d'une résolution en fp32.
    1. Modélisez la résolution en fp32 comme stable au sens rétrograde, $\|\Delta\mathbf{A}_k\| \le c\,u_{32}\,\|\mathbf{A}\|$ avec $u_{32} = 2^{-24}$ et une constante modérée $c$, en négligeant les erreurs d'arrondi en fp64. Montrez que l'erreur $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}$ vérifie $\mathbf{e}_{k+1} = (\mathbf{A} + \Delta\mathbf{A}_k)^{-1}
       \Delta\mathbf{A}_k\,\mathbf{e}_k$. Établissez un facteur de contraction en fonction de $c\,\kappa(\mathbf{A})\,u_{32}$, et précisez quand il est strictement inférieur à $1$.
    1. Implémentez cette itération sur les matrices de Hilbert de la cellule `#numerical-stability-conditioning-hilbert` pour $n = 3, \ldots, 10$, en utilisant `np.linalg.solve` sur des copies fp32 de $\mathbf{H}$ et $\mathbf{r}_k$ pour calculer la correction. Enregistrez l'erreur directe sur dix itérations et comparez sa valeur finale à celle d'une résolution directe en fp64. Pour quelles valeurs de $n$ le raffinement atteint-il la précision de la résolution en fp64 ? Pour quelles valeurs de $n$ converge-t-il encore, mais trop lentement pour atteindre cette précision en dix itérations ? Pour quelles valeurs de $n$ l'erreur croît-elle ?
    1. Estimez le facteur de contraction mesuré par itération pour chaque $n$ et comparez-le à $\kappa(\mathbf{H})\,u_{32}$ ainsi qu'au rayon spectral de $\mathbf{I} - \hat{\mathbf{H}}^{-1}\mathbf{H}$, où $\hat{\mathbf{H}}$ désigne la copie fp32 de $\mathbf{H}$ et où l'inverse est appliqué en fp64. Quelle perturbation domine $\Delta\mathbf{A}_k$ dans cette expérience, et à quel point la borne de la première sous-question est-elle pessimiste ?

<!--en:351e4bc4-->
[Discussions](https://d2l.discourse.group/t/36832)

<!--en:c2095750-->
Stabilité numérique et conditionnement<br>**Virgule flottante IEEE · softmax décalé par le maximum · annulation catastrophique · variance de Welford · conditionnement matriciel et ridge**

<!--en:0b96827f-->
::: {.slide title="Deux visages de l'échec numérique : NaN et dérive silencieuse"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:18fe607c-->
- **Algorithme instable sur un problème simple :** le softmax naïf sur $\mathbf{z} = (1000, 1001, 1002)$ provoque le dépassement $e^{1000} = \infty \implies \text{NaN}$, entièrement éliminé par la réécriture avec décalage par le maximum $\mathbf{z} - \max(\mathbf{z})$.

<!--en:128cf7f9-->
- **Solveur stable sur un problème mal conditionné :** sur un système de Hilbert $12 \times 12$ ($\kappa \approx 1.7 \times 10^{16}$), `np.linalg.solve` présente une erreur rétrograde $\omega \approx 10^{-16}$ mais renvoie une solution fausse de $30\%$, ce qui impose de régulariser le problème.

<!--en:d9df6427-->
::: {.slide title="Grille binaire en virgule flottante et espacement relatif"}

<!--en:591b2f21-->
[Arithmétique en virgule flottante]{.kicker}

<!--en:8d1abec1-->
Un nombre normal à virgule flottante s'écrit en notation scientifique de base 2 avec $p$ bits de mantisse après la virgule binaire et un exposant entier $e$ :

<!--en:9a59973f-->
- **Espacement relatif constant :** chaque octave $[2^e, 2^{e+1})$ contient $2^p$ points de grille régulièrement espacés de $2^{e-p}$.

<!--en:3b6616cf-->
- **Epsilon machine et unité d'arrondi :** l'écart juste au-dessus de $1$ vaut $\varepsilon_{\mathrm{mach}} = 2^{-p}$. Arrondir tout réel $x$ au point de grille le plus proche le déplace d'au plus un demi-pas, d'où $\mathrm{fl}(x) = x(1 + \delta)$ avec une erreur relative bornée par l'unité d'arrondi $u$ :
  $$|\delta| \le u = \tfrac12\varepsilon_{\mathrm{mach}} = 2^{-p-1}$$

<!--en:366c8863-->
::: {.slide title="Formats de l'apprentissage profond : plage dynamique et précision"}

<!--en:591b2f21-2-->
[Arithmétique en virgule flottante]{.kicker}

<!--en:9b14c73c-->
L'apprentissage profond moderne arbitre entre précision de mantisse ($p$) et plage dynamique d'exposant à travers cinq formats plus compacts que `fp64` ($p = 52$, $u \approx 1.1 \times 10^{-16}$) :

<!--en:6ff83557-->
- **`fp16` face à `bfloat16` :** `fp16` conserve $p = 10$ bits de mantisse ($\sim 3$ chiffres décimaux) mais seulement $5$ bits d'exposant, dépassant sa capacité dès $65{,}504$. `bfloat16` conserve les $8$ bits d'exposant de `fp32` (atteignant $3.4 \times 10^{38}$) tout en tronquant la mantisse à $p = 7$ bits ($\varepsilon_{\mathrm{mach}} = 2^{-7} \approx 7.8 \times 10^{-3}$, $u = 2^{-8} \approx 3.9 \times 10^{-3}$).

<!--en:2033f2d9-->
::: {.slide title="Arrondi au plus proche pair et plafonds de dépassement"}

<!--en:591b2f21-3-->
[Arithmétique en virgule flottante]{.kicker}

<!--en:d335d38b-->
Comme `bfloat16` correspond simplement aux 16 bits de poids fort d'un mot `fp32`, convertir de `fp32` vers `bfloat16` arrondit les 16 bits de poids faible en départageant les cas médians exacts (`0x8000`) vers le voisin dont le dernier bit conservé est pair ($0$) :

<!--en:35443918-->
::: {.slide title="Quand les petites mises à jour de gradient disparaissent"}

<!--en:591b2f21-4-->
[Arithmétique en virgule flottante]{.kicker}

<!--en:695c6b71-->
Alors que la multiplication et la division obéissent au modèle relatif $\mathrm{fl}(x \odot y) = (x \odot y)(1 + \delta)$, ajouter une petite mise à jour $\Delta = -\eta g$ à un poids $w \in (2^e, 2^{e+1})$ se heurte à un seuil absolu net dès que $|\eta g|$ est inférieur au demi-pas de grille $2^{e-p}$ autour de $w$ :

<!--en:c6d24978-->
En `bfloat16` ($p = 7$), un poids en $w = 1$ ignore toute diminution inférieure à $2^{-9} \approx 0.00195$, restant totalement figé pour $\eta g = 10^{-3}$. L'entraînement en précision mixte accumule donc les mises à jour dans une **copie maîtresse des poids en `fp32`** (ou recourt à un **arrondi stochastique** sans biais).

<!--en:b90f940c-->
::: {.slide title="Invariance par translation et softmax décalé par le maximum"}

<!--en:72b516e2-->
[Softmax stable]{.kicker}

<!--en:76d9a7e6-->
Évaluer directement $\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}$ provoque un dépassement dès qu'un logit excède $\log(\text{max float})$ ($11.09$ en `fp16`, $88.72$ en `fp32`, $709.78$ en `fp64`). Multiplier numérateur et dénominateur par $e^{-c}$ laisse le softmax invariant pour tout $c \in \mathbb{R}$ :

<!--en:1604dad1-->
- **Pourquoi $c = \max_j z_j$ est optimal :** chaque exposant décalé vérifie $z_j - c \le 0$ (rendant tout dépassement impossible), tandis que le terme dominant vaut $e^0 = 1$, maintenant la somme du dénominateur dans $[1, n]$ (rendant tout soupassement du dénominateur vers $0$ impossible).

<!--en:3eac45ac-->
::: {.slide title="Encadrement du log-somme-exp comme maximum adouci"}

<!--en:72b516e2-2-->
[Softmax stable]{.kicker}

<!--en:61daf60d-->
Poser $c = \max_j z_j$ dans $\mathrm{lse}(\mathbf{z}) = c + \log\sum_{j=1}^n e^{z_j - c}$ montre que $\mathrm{lse}(\mathbf{z})$ est un majorant lisse du maximum exact :

<!--en:8266eafe-->
- **Démonstration :** comme chaque $e^{z_j - c} \in (0, 1]$ et que le terme maximal vaut $1$, la somme appartient à $[1, n]$ et son logarithme à $[0, \log n]$.

<!--en:6b5b663a-->
- **Gradient et entropie croisée :** $\nabla\mathrm{lse}(\mathbf{z}) = \mathrm{softmax}(\mathbf{z})$, et pour $n = 2$ avec $\mathbf{z} = (0, t)$, $\mathrm{lse}(0, t) = \log(1 + e^t)$ est l'activation **softplus** (à moins de $\log 2 \approx 0.693$ de $\mathrm{ReLU}(t) = \max(0, t)$).

<!--en:c942f1e2-->
::: {.slide title="Parenthéser le log-softmax pour éviter les pertes d'arrondi"}

<!--en:72b516e2-3-->
[Softmax stable]{.kicker}

<!--en:53a24fa2-->
Pour calculer les log-probabilités $\log\mathrm{softmax}(\mathbf{z})_i$ sans provoquer de soupassement sur les petites probabilités, comparaison de deux formules algébriquement identiques avec $c = \max_j z_j$ et $s = \log\sum_{j=1}^n e^{z_j - c} \in [0, \log n]$ :

<!--en:76a28ee6-->
- **Où $z_i - \mathrm{lse}(\mathbf{z})$ a-t-il perdu en précision ?** Près de $c = 1002$, les points de la grille `fp32` sont espacés de $2^{-14} \approx 6.1 \times 10^{-5}$. Former $c + s = 1002.4076$ arrondit $s$ sur la grille grossière autour de $1002$, perdant $1.32 \times 10^{-5}$ avant la soustraction de $z_i$.

<!--en:a5a110bf-->
::: {.slide title="Entropie croisée sur les logits face au soupassement des probabilités" only="pytorch"}

<!--en:72b516e2-4-->
[Softmax stable]{.kicker}

<!--en:9e4dbcaf-->
La perte d'entropie croisée pour la vraie classe $y$ vaut $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Sur $\mathbf{z} = (0, t)$ avec la vraie étiquette $y = 0$, la perte exacte est $\log(1 + e^t) \approx t$. Si l'on calcule d'abord les probabilités `softmax`, $p_0 \approx e^{-t}$ subit un soupassement vers les sous-normaux au-delà de $t = 87.3$ puis vers $0$ en $t = 104$ :

<!--en:a3b4d8de-->
En $t = 103$, PyTorch arrondit $e^{-103} \approx 1.32 \times 2^{-149}$ au plus petit sous-normal `fp32` $2^{-149}$ (ne conservant que 1 bit), ce qui renvoie $149\log 2 = 103.2789$. En $t = 104$, $p_0 = 0$ et $-\log p_0 = \infty$, alors que `F.cross_entropy` sur les logits reste exacte.

<!--en:559bdcd6-->
::: {.slide title="Entropie croisée sur les logits face au soupassement des probabilités" only="mxnet"}

<!--en:72b516e2-5-->
[Softmax stable]{.kicker}

<!--en:26d1b3ac-->
La perte d'entropie croisée pour la vraie classe $y$ vaut $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Sur $\mathbf{z} = (0, t)$ avec la vraie étiquette $y = 0$, la perte exacte est $\log(1 + e^t) \approx t$. Si l'on calcule d'abord les probabilités `softmax`, $p_0 \approx e^{-t}$ subit un soupassement sous la limite normale de `fp32` pour $t > 87.3$ :

<!--en:771d0a75-->
Comme MXNet ramène directement à $0$ les exponentielles sous-normales, la probabilité intermédiaire $p_0$ s'annule et $-\log p_0$ explose en `inf` dès $t = 103$, alors que `-npx.log_softmax(logits)` demeure exacte.

<!--en:dae12fc6-->
::: {.slide title="Entropie croisée sur les logits face au soupassement des probabilités" only="tensorflow"}

<!--en:72b516e2-6-->
[Softmax stable]{.kicker}

<!--en:0c523279-->
La perte d'entropie croisée pour la vraie classe $y$ vaut $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Sur $\mathbf{z} = (0, t)$ avec la vraie étiquette $y = 0$, la perte exacte est $\log(1 + e^t) \approx t$. Comparaison entre l'entropie croisée directe sur les logits et celle calculée sur les probabilités :

<!--en:3a58adf3-->
TensorFlow ramène les probabilités sous-normales à $0$ (`inf` en $t = 103$). Pis encore, Keras avec `from_logits=False` écrête les probabilités à $10^{-7}$, figeant la perte à $-\log 10^{-7} = 16.1181$ avec un **gradient nul** pour tout $t > 16$.

<!--en:31cbe8e9-->
::: {.slide title="Entropie croisée sur les logits face au soupassement des probabilités" only="jax"}

<!--en:72b516e2-7-->
[Softmax stable]{.kicker}

<!--en:04b69c67-->
La perte d'entropie croisée pour la vraie classe $y$ vaut $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Sur $\mathbf{z} = (0, t)$ avec la vraie étiquette $y = 0$, la perte exacte est $\log(1 + e^t) \approx t$. Si l'on calcule d'abord les probabilités `softmax`, $p_0 \approx e^{-t}$ subit un soupassement sous la plage normale de `fp32` pour $t > 87.3$ :

<!--en:02fedcd4-->
Comme XLA ramène à zéro les valeurs sous-normales en virgule flottante, `jax.nn.softmax` renvoie $p_0 = 0$ et $-\log p_0 = \infty$ dès $t = 103$, alors que `optax.softmax_cross_entropy_with_integer_labels` sur les logits bruts est exacte.

<!--en:6a8cbd16-->
::: {.slide title="Nombre de conditionnement relatif d'une fonction mathématique"}

<!--en:551086e2-->
[Annulation catastrophique]{.kicker}

<!--en:75debe66-->
Pour distinguer un mauvais algorithme d'un problème mathématique intrinsèquement sensible, le **nombre de conditionnement relatif** $\kappa_f(x)$ mesure le facteur par lequel une petite perturbation relative d'entrée $\delta$ est amplifiée sur la sortie relative $\frac{f(x(1+\delta)) - f(x)}{f(x)} \approx \frac{x f'(x)}{f(x)}\delta$ :

<!--en:034a9f70-->
| Problème mathématique $f$ | Nombre de conditionnement relatif $\kappa_f$ | Régime sensible |

<!--en:e87ef20d-->
| **Soustraction** $a - b$ | $(|a| + |b|) / |a - b|$ | Mal conditionnée lorsque $a \approx b$ (**annulation catastrophique**) |

<!--en:df57ba83-->
| **Logarithme décalé** $\log(1 + x)$ | $\left|\frac{x}{(1+x)\log(1+x)}\right|$ | Bien conditionné près de $x = 0$ ($\kappa_f \to 1$ quand $x \to 0$) |

<!--en:03deb5c8-->
| **Exponentielle** $e^x$ | $|x|$ | Mal conditionnée pour $|x|$ grand (erreur absolue sur $x$ $\to$ erreur relative) |

<!--en:a593e7e3-->
| **Variance empirique** (moyenne $m$, écart-type $s$) | $\le 2(1 + |m|/s)$ | Perd $\approx \log_{10}(|m|/s)$ chiffres lorsque $s \ll |m|$ |

<!--en:c95c1374-->
::: {.slide title="Séparer un algorithme instable d'un problème intrinsèquement difficile"}

<!--en:551086e2-2-->
[Annulation catastrophique]{.kicker}

<!--en:0dca5efc-->
- **Problème bien conditionné :** $f(x) = \log(1 + x)$ près de $x = 0$ vérifie $\kappa_f(x) = \left|\frac{x}{(1+x)\log(1+x)}\right| \to 1$.

<!--en:858d0631-->
- **Détour intermédiaire instable :** évaluer `log(1.0 + x)` en $x = 10^{-8}$ en `fp32` arrondit $y = \mathrm{fl}(1 + 10^{-8}) = 1.0$, et $\log(y)$ près de $y = 1$ a pour nombre de conditionnement $\kappa_{\log}(y) = 1/|\log y| = 10^8$, amplifiant l'erreur d'arrondi de $10^{-8}$ en une erreur de $100\%$.

<!--en:6505bb90-->
- **Série directe (`log1p`) :** évalue directement $x - x^2/2 + \cdots$ à la pleine précision machine.

<!--en:0baf3579-->
::: {.slide title="Lemme de Sterbenz et annulation dans les entrées mémorisées"}

<!--en:551086e2-3-->
[Annulation catastrophique]{.kicker}

<!--en:b0609ddc-->
Soustraire deux nombres `fp32` presque égaux $a = 1.0002344$ et $b = 1.0002341$ (vraie différence $3.0 \times 10^{-7}$) renvoie $2.384 \times 10^{-7}$, soit une erreur de $20\%$ :

<!--en:bec4deb2-->
- **Lemme de Sterbenz (1974) :** dès que deux nombres à virgule flottante vérifient $b/2 \le a \le 2b$, leur différence $a - b$ est *exactement représentable* sans aucune erreur d'arrondi.

<!--en:a7388e42-->
- **Pourquoi le résultat reste erroné de $20\%$ :** l'opération de soustraction elle-même n'a commis aucune erreur ; elle a simplement annulé les bits de poids fort communs et mis à nu les erreurs d'arrondi antérieures commises lors du stockage initial de $a$ et $b$ sur la grille de pas $2^{-23} \approx 1.19 \times 10^{-7}$.

<!--en:90492529-->
::: {.slide title="Troncature et annulation dans les différences finies" layout="tall-output"}

<!--en:551086e2-4-->
[Annulation catastrophique]{.kicker}

<!--en:059b19c9-->
Lors d'une vérification numérique du gradient par différence progressive $\frac{f(x + h) - f(x)}{h}$, il est impossible d'éliminer algébriquement la soustraction de nombres presque égaux :

<!--en:5c938723-->
- **Pas optimal $h^\star = 2\sqrt{\frac{u|f(x)|}{|f''(x)|}}$ :** minimiser la somme donne une erreur minimale $\approx 2\sqrt{u|f(x)f''(x)|} \propto \sqrt{u}$, qui ne conserve que **la moitié des chiffres** du format ($\sim 8$ chiffres en $h^\star \approx 10^{-8}$ en `fp64`, contre $\sim 3.5$ chiffres en $h^\star \approx 5 \times 10^{-4}$ en `fp32`).

<!--en:d8b0ba63-->
::: {.slide title="Pourquoi la variance naïve en une passe élève le conditionnement au carré"}

<!--en:551086e2-5-->
[Annulation catastrophique]{.kicker}

<!--en:5d8a02c6-->
Les couches de normalisation et chaînes de traitement calculent continuellement des variances empiriques $s^2 = \frac{1}{N}\sum_{i=1}^N (x_i - m)^2$. Lorsque la dispersion $s$ est petite devant la moyenne $|m|$, comparaison entre la sensibilité intrinsèque du problème et la formule classique en une passe :

<!--en:7e1f2f73-->
- **Nombre de conditionnement du problème de variance :** perturber chaque entrée $x_i \mapsto x_i(1 + \delta_i)$ avec $|\delta_i| \le u$ modifie la variance de $\frac{2}{N}\sum_i (x_i - m)x_i\delta_i$, donnant un nombre de conditionnement relatif $\kappa_{\mathrm{var}} \le 2(1 + |m|/s) \approx 2|m|/s$. Pour $m = 10^9, s = 1$ en `fp64` ($u \approx 1.1 \times 10^{-16}$), le problème autorise $\approx 7$ chiffres exacts ($\kappa_{\mathrm{var}} u \approx 2 \times 10^{-7}$).

<!--en:ec042b93-->
- **Annulation catastrophique dans $\frac{1}{N}\sum x_i^2 - m^2$ :** les deux termes sont d'ordre $\approx m^2 = 10^{18}$ alors que leur différence vaut $s^2 = 1$ ; le nombre de conditionnement de la soustraction atteint donc $\frac{2m^2}{s^2} = 2 \times 10^{18} > 1/u$, **élevant le nombre de conditionnement au carré** et détruisant tous les chiffres significatifs.

<!--en:91d77491-->
::: {.slide title="Récurrence stable de Welford pour la variance en une passe"}

<!--en:551086e2-6-->
[Annulation catastrophique]{.kicker}

<!--en:125ddb9f-->
**L'algorithme de Welford (1962)** met à jour la moyenne courante $m_k$ et la somme des carrés centrés $M_k = \sum_{i=1}^k(x_i - m_k)^2$ en une seule passe en flux :

<!--en:a2c70e62-->
- **Zéro annulation :** chaque incrément $d_k(x_k - m_k)$ est un écart centré d'échelle $s^2 = O(1)$ plutôt que $m^2 = 10^{18}$, atteignant l'erreur optimale $O(u|m|/s)$.

<!--en:7488d29d-->
::: {.slide title="Variance naïve face à Welford autour d'une moyenne de 10⁹"}

<!--en:551086e2-7-->
[Annulation catastrophique]{.kicker}

<!--en:e8c2d166-->
Sur $N = 10^5$ échantillons `fp64` tirés selon $\mathcal{N}(10^9, 1)$, comparaison entre la formule naïve en une passe $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$, la récurrence en une passe de Welford et la référence en deux passes :

<!--en:89ba5b2a-->
- Comme $10^{18} \in [2^{59}, 2^{60})$, deux nombres `fp64` adjacents sont espacés de $2^{59-52} = 128$, si bien que la formule naïve ne peut renvoyer que des multiples entiers de $128$ (souvent $0$ ou une valeur strictement négative), alors que Welford coïncide avec la référence en deux passes sur $7+$ chiffres.

<!--en:0fc65029-->
::: {.slide title="Ordre de sommation : de gauche à droite ou par arbres de paires"}

<!--en:c9e670ba-->
[Stabilité de la sommation]{.kicker}

<!--en:78f4d6b4-->
En virgule flottante, l'addition n'est pas associative : lorsqu'on additionne $n$ nombres, l'arbre d'accumulation détermine combien d'arrondis traverse chaque terme :

<!--en:14671154-->
- **Pourquoi la somme de gauche à droite dérive de $+8.8\%$ sur $10^7$ copies de $0.1$ :** dès que la somme courante en `fp32` dépasse $2^{19} = 524{,}288$, le pas de grille vaut $1/16 = 0.0625$, de sorte que chaque $+0.1$ s'arrondit par excès à deux pas de grille ($+0.125$). La sommation par paires maintient des sommes partielles de même échelle, réduisant la borne d'erreur d'un facteur $O(n / \log_2 n)$.

<!--en:1edcf4ae-->
::: {.slide title="Conditionnement géométrique des systèmes linéaires"}

<!--en:3243a144-->
[Conditionnement matriciel]{.kicker}

<!--en:c2e6d914-->
Soit un système linéaire $\mathbf{A}\mathbf{x} = \mathbf{b}$ où les deux équations $x_1 + x_2 = 2$ et $x_1 + 1.0001\,x_2 = 2.0001$ représentent deux droites presque parallèles se coupant en $\mathbf{x} = (1, 1)$ :

<!--en:46f1c087-->
- **Sensibilité extrême :** perturber $b_2$ de $+10^{-4}$ (une variation relative des données de $3.5 \times 10^{-5}$) déplace l'intersection en $\hat{\mathbf{x}} = (0, 2)$, soit une **erreur directe de $100\%$**.

<!--en:1e8ee805-->
- **Erreur directe et erreur rétrograde :** pour le système initial, $\hat{\mathbf{x}} = (0, 2)$ présente une **erreur directe** de $100\%$, alors que son **erreur rétrograde** (la plus petite perturbation relative des données dont $\hat{\mathbf{x}}$ est solution exacte) vaut seulement $3.5 \times 10^{-5}$.

<!--en:8c973a5d-->
::: {.slide title="Erreur rétrograde, résidus et stabilité rétrograde"}

<!--en:3243a144-2-->
[Conditionnement matriciel]{.kicker}

<!--en:0cf9bcf7-->
Un algorithme résolvant $\mathbf{A}\mathbf{x} = \mathbf{b}$ est **stable au sens rétrograde** si sa solution calculée $\hat{\mathbf{x}}$ est la solution exacte d'un système voisin $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ avec une erreur rétrograde relative $\omega = \|\Delta\mathbf{A}\|_2 / \|\mathbf{A}\|_2 = O(u)$ :

<!--en:b0e85cb9-->
- **Formule exacte de l'erreur rétrograde à partir du résidu $\mathbf{r} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}}$ :**
  - Toute perturbation vérifiant $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ envoie $\Delta\mathbf{A}\hat{\mathbf{x}} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}} = \mathbf{r}$, d'où $\|\mathbf{r}\|_2 \le \|\Delta\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2$.
  - La perturbation de rang un $\Delta\mathbf{A}^\star = \frac{\mathbf{r}\hat{\mathbf{x}}^\top}{\|\hat{\mathbf{x}}\|_2^2}$ atteint l'égalité avec la norme spectrale $\|\Delta\mathbf{A}^\star\|_2 = \frac{\|\mathbf{r}\|_2}{\|\hat{\mathbf{x}}\|_2}$, ce qui donne l'erreur rétrograde relative exacte :
    $$\omega = \min_{(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}} \frac{\|\Delta\mathbf{A}\|_2}{\|\mathbf{A}\|_2} = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2}$$

<!--en:95e29308-->
- **Certificat de qualité du solveur :** un petit résidu relatif $\omega \approx u$ prouve que le solveur a accompli sa tâche à la précision machine près, quelle que soit l'ampleur de l'erreur directe finale.

<!--en:5f2e81ea-->
::: {.slide title="Borne sur l'erreur directe et règle des chiffres perdus"}

<!--en:3243a144-3-->
[Conditionnement matriciel]{.kicker}

<!--en:05b09151-->
Avec l'erreur rétrograde relative $\omega = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\|\hat{\mathbf{x}}\|_2}$ et $\kappa(\mathbf{A}) = \sigma_1/\sigma_d$ :

<!--en:91de36b3-->
- **Règle empirique des chiffres perdus :** pour tout solveur stable au sens rétrograde ($\omega \approx u$), $\hat{\mathbf{x}}$ conserve environ $\log_{10}(1/u) - \log_{10}\kappa(\mathbf{A})$ chiffres décimaux exacts.

<!--en:2f446046-->
::: {.slide title="Acquitter le solveur sur la matrice de Hilbert"}

<!--en:3243a144-4-->
[Conditionnement matriciel]{.kicker}

<!--en:0c43be50-->
La matrice de Hilbert $H_{ij} = \frac{1}{i + j - 1}$ a un nombre de conditionnement $\kappa(\mathbf{H})$ croissant en $O\big((1 + \sqrt{2})^{4n}/\sqrt{n}\big)$. Résoudre $\mathbf{H}\mathbf{x} = \mathbf{b}$ ($\mathbf{b} = \mathbf{H}\mathbf{1}$, vraie solution $\mathbf{1}$) en `fp64` face à l'arithmétique rationnelle exacte (`Fraction`) révèle où les chiffres sont réellement perdus :

<!--en:2f88cc97-->
- Pour $n = 12$ ($\kappa \approx 1.7 \times 10^{16}$), `np.linalg.solve` affiche une erreur rétrograde $\omega \approx 10^{-16}$, et une résolution rationnelle *exacte* du système `fp64` stocké manque encore $\mathbf{1}$ de $14\%$, soit le même ordre de grandeur que les $30\%$ d'erreur directe : les chiffres avaient déjà été perdus lors de l'arrondi de $\mathbf{b} = \mathbf{H}\mathbf{1}$ en `fp64`.

<!--en:a3b5fe35-->
::: {.slide title="Pourquoi les équations normales élèvent κ(A) au carré"}

<!--en:db5e899a-->
[Conditionnement des moindres carrés]{.kicker}

<!--en:8f0b087a-->
Pour résoudre les moindres carrés linéaires $\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$ ($\mathbf{A} \in \mathbb{R}^{n \times d}$ de plein rang colonne), former les équations normales $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ élève au carré les valeurs singulières $\sigma_i(\mathbf{A}^\top\mathbf{A}) = \sigma_i(\mathbf{A})^2$ et **élève au carré le nombre de conditionnement** :

<!--en:294e5b76-->
- Pour $\kappa(\mathbf{A}) = 10^6$ en `fp64`, résoudre $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ conduit à $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$ et ne préserve qu'environ $\sim 5$ chiffres, tandis que SVD/QR (`np.linalg.lstsq`) opère directement sur $\mathbf{A}$ et conserve $\sim 11$–$12$ chiffres.

<!--en:11551a76-->
::: {.slide title="La régularisation ridge relève le plancher spectral"}

<!--en:55a5d972-->
[Régularisation et conditionnement]{.kicker}

<!--en:a4d05eeb-->
Lorsque $\kappa(\mathbf{A})$ lui-même est gigantesque, aucun algorithme de résolution ne peut empêcher l'amplification du bruit des données ; il faut régulariser le problème. Ajouter $\tfrac{\lambda}{2}\|\mathbf{w}\|_2^2$ translate chaque valeur propre de $\mathbf{A}^\top\mathbf{A}$ vers le haut de $\lambda > 0$ :

<!--en:254ef1e2-->
- **Facteurs de filtrage SVD :** avec $\mathbf{w}_0 = \mathbf{A}^+\mathbf{b}$,
  $$\mathbf{w}_\lambda = \sum_{i=1}^d \frac{\sigma_i^2}{\sigma_i^2 + \lambda}\,(\mathbf{v}_i^\top\mathbf{w}_0)\,\mathbf{v}_i$$
  La pénalité ridge amortit les directions bruitées ($\sigma_i^2 \ll \lambda$) tout en préservant les directions fortes ($\sigma_i^2 \gg \lambda$).

<!--en:8880a73f-->
::: {.slide title="Comment la pénalité ridge accélère aussi la descente de gradient"}

<!--en:55a5d972-2-->
[Régularisation et conditionnement]{.kicker}

<!--en:52db86eb-->
Le nombre de conditionnement $\kappa(\lambda) = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ régit *à la fois* la sensibilité numérique de la résolution linéaire et le nombre d'itérations $k \le \big\lceil\frac{\kappa(\lambda)}{2}\log\frac{1}{\mathrm{tol}}\big\rceil$ de la descente de gradient au pas $\eta^\star = \frac{2}{L + \mu}$ :

<!--en:74d63f4c-->
- Sur l'exemple de référence du chapitre $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ de vrai minimiseur non régularisé $\mathbf{w}_0 = (1, 1)$, poser $\lambda = 100$ abaisse $\kappa$ de $1000$ à $10.9$ et réduit le nombre de pas de GD de $6{,}908$ à $76$, au prix d'un biais contractant la coordonnée plate du facteur de filtrage $\frac{1}{1 + 100} \approx 0.0099$.

<!--en:3b09d6e8-->
::: {.slide title="Loi d'échelle log–log du nombre de conditionnement et des pas de GD"}

<!--en:55a5d972-3-->
[Régularisation et conditionnement]{.kicker}

<!--en:3f15247e-->
Balayer $\lambda$ de $10^{-2}$ à $10^3$ sur $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ montre que le nombre d'itérations de GD nécessaire pour atteindre une erreur relative de $10^{-6}$ suit fidèlement $\kappa(\lambda) = \frac{1000 + \lambda}{1 + \lambda}$ sur trois ordres de grandeur :

<!--en:2144e451-->
- Les deux courbes demeurent parallèles en axes log–log, séparées par le facteur constant $\tfrac12\ln(10^6) \approx 6.9$ pas par unité de $\kappa$.

<!--en:c7bfaa81-->
::: {.slide title="Vérification des acquis : précision, annulation et κ"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:0a026afb-->
Questions de synthèse sur l'arithmétique en virgule flottante, l'annulation et le conditionnement :

<!--en:a6d48ecb-->
1. Un paramètre vaut $w = 1.0$, et la descente de gradient applique une mise à jour $\eta g = 10^{-3}$. Le paramètre stocké change-t-il en `bfloat16` ($p = 7$) ? Et en `fp16` ($p = 10$) ?

<!--en:7ecff7c9-->
2. En `fp64` ($u \approx 1.1 \times 10^{-16}$), pourquoi la formule de variance en une passe $\frac{1}{N}\sum x_i^2 - m^2$ échoue-t-elle complètement sur des données de moyenne $m = 10^9$ et d'écart-type $s = 1$, alors que l'algorithme en une passe de Welford conserve $\sim 7$ chiffres ?

<!--en:4fc68537-->
3. Si une matrice de design $\mathbf{A}$ a pour nombre de conditionnement $\kappa(\mathbf{A}) = 10^6$ avec un résidu nul, environ combien de chiffres décimaux exacts conservent les équations normales $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ et les méthodes QR/SVD en `fp64` ($\sim 16$ chiffres) ?

<!--en:334b7de8-->
**Réponses :** **(1) `bfloat16` : non.** Décroître depuis $w = 1$ exige $|\eta g| > 2^{-p-2} = 2^{-9} \approx 0.00195 > 10^{-3}$, d'où $\mathrm{fl}(1 - 10^{-3}) = 1$. **`fp16` : oui.** Son seuil sous $1$ vaut $2^{-12} \approx 2.44 \times 10^{-4} < 10^{-3}$, passant à $0.99902$. **(2)** Le problème de la variance vérifie $\kappa_{\mathrm{var}} \approx 2|m|/s = 2 \times 10^9$, faisant perdre $9$ des $16$ chiffres de `fp64` ($\sim 7$ chiffres conservés par Welford). La formule naïve soustrait deux nombres d'ordre $m^2 = 10^{18}$, élevant le facteur de conditionnement au carré à $2m^2/s^2 = 2 \times 10^{18} > 1/u$ (pas de grille $128$). **(3) Les équations normales** élèvent $\kappa$ au carré en $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$, ne gardant qu'environ $16 - 12 = \mathbf{4\text{ digits}}$. **QR/SVD** opère directement sur $\mathbf{A}$ ($\kappa = 10^6$), conservant environ $16 - 6 = \mathbf{10\text{ digits}}$.

<!--en:8090bf9d-->
::: {.slide title="Résumé : stabilité numérique et conditionnement"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:556b738b-->
| Phénomène / Tâche | Voie naïve / instable | Mode de défaillance numérique | Algorithme stable / Remède |

<!--en:8a100c9b-->
| **Mises à jour basse précision** | Mise à jour directe en `bf16`/`fp16` | $\mathrm{fl}(w - \eta g) = w$ quand $|\eta g| < u\,2^e$ | Poids maîtres en `fp32` + mise à l'échelle de la perte / arrondi stochastique |

<!--en:099e2547-->
| **Softmax et log-somme-exp** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ et $\log\sum_j e^{z_j}$ | $e^{z_i} \to \infty$ (`NaN`) pour $z_i > 88.7$ (`fp32`) | Décalage par le max $c = \max_j z_j$ : $\mathrm{lse}(\mathbf{z}) = c + \log\sum_j e^{z_j - c}$ |

<!--en:b76a3998-->
| **Perte d'entropie croisée** | $-\log(\mathrm{softmax}(\mathbf{z})_y)$ | $p_y \to 0 \implies -\log p_y = \infty$ | Perte fusionnée sur logits $(c - z_y) + \log\sum_j e^{z_j - c}$ |

<!--en:ef615e2b-->
| **Voisinage de zéro et variance** | $\log(1 + x)$ et $\frac{1}{N}\sum x_i^2 - m^2$ | Annulation catastrophique ($\kappa \to \kappa^2$) | `log1p(x)` et récurrence centrée de Welford $M_k = M_{k-1} + d_k(x_k - m_k)$ |

<!--en:9b6958c0-->
| **Sommes de grands tableaux** | Boucle de gauche à droite $\sum_{i=1}^n x_i$ | Croissance linéaire de l'erreur : $(n-1)u\sum |x_i|$ | Sommation en arbre par paires ($u\log_2 n\sum|x_i|$) ou compensation de Kahan |

<!--en:8e5ede0c-->
| **Moindres carrés et ridge** | Équations normales $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ | Élève le nombre de conditionnement au carré $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ | QR/SVD (`lstsq`) + amortissement ridge $\kappa = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ |
