<!--en:59be8661-->
# Variables aléatoires

<!--en:8312be12-->
Dans la :numref:`sec_prob`, nous avons construit les probabilités par dénombrement. Un dé possède six faces, une étiquette appartient à l'une des dix classes possibles, et la probabilité d'un événement n'est autre que la somme des probabilités de ses issues. La plupart des grandeurs manipulées par un réseau de neurones ne relèvent toutefois pas de ce schéma. L'intensité d'un pixel, un poids tiré à l'initialisation ou le bruit gaussien qu'un modèle de diffusion ajoute à une image peuvent chacun prendre n'importe quelle valeur d'un intervalle, et ces valeurs sont bien trop nombreuses pour être énumérées une à une. Quelle est alors la probabilité d'une valeur prise isolément ?

<!--en:30c68742-->
Imaginons une fléchette lancée vers une cible circulaire avec si peu d'adresse qu'elle a autant de chances d'atterrir en n'importe quel point de la cible, et supposons qu'elle se fige à mi-rayon du centre. Si l'on nous demandait quelle en était la probabilité, nous arrondirions la distance (disons entre $0.45$ et $0.55$ rayon), ce qui se produit environ une fois sur dix. Exiger une décimale de précision supplémentaire divise cette probabilité par dix, et une décimale de plus la divise encore par dix. Avec une infinité de décimales, la probabilité tombe à zéro, alors même que la fléchette a bel et bien atterri quelque part.

<!--en:a104fe7b-->
L'issue consiste à ne plus demander la probabilité d'un point isolé, mais la vitesse à laquelle la probabilité s'accumule à son voisinage. Chaque fois que nous rétrécissons l'intervalle d'un facteur dix, sa probabilité diminue elle aussi d'un facteur dix, de sorte que le rapport entre probabilité et largeur demeure constant. Cette probabilité par unité de longueur s'appelle la *densité*. Grâce à elle, tous les outils des probabilités discrètes se transposent aux grandeurs variant continûment, en remplaçant les sommes par des intégrales.

<!--en:80bd6322-->
Une partie de ce qui suit reprend la :numref:`sec_prob` en l'étendant aux variables continues, démonstrations à l'appui : comme nous y avons déjà motivé la moyenne et la variance, nous passerons directement à leurs formulations continues et à leurs propriétés algébriques. Nous introduirons parallèlement la notion même de densité, une méthode générale de tirage d'échantillons à partir de la fonction de répartition, les bornes de queue de Markov et de Tchebychev, ainsi qu'une densité en cloche dont les queues sont si lourdes que ces deux bornes deviennent inopérantes. Si vous ne deviez retenir que deux résultats de cette section, gardez le lien entre la densité et la fonction de répartition de l':eqref:`eq_mdl-cdf_deriv` ainsi que l'inégalité de Markov de l':eqref:`eq_mdl-markov`, dont découlent toutes les autres bornes de queue de ce chapitre. Le lancer de fléchette nous servira de fil conducteur à travers un unique nombre, sa distance au centre ; ses deux coordonnées dans le plan et les changements de variables sur les densités seront abordés dans la :numref:`sec_mdl-joint-distributions`.

<!--en:dda2e5ce-->
## Densités

<!--en:57cc73a4-->
Nous développons la notion de densité en trois étapes : d'abord en un point donné, comme limite de classes d'histogramme de plus en plus étroites ; ensuite sur un intervalle, comme aire sous une courbe ; enfin par l'intermédiaire de la fonction qui cumule cette aire, laquelle nous fournira du même coup un procédé concret pour engendrer des échantillons aléatoires.

<!--en:6498ae3d-->
### Des intervalles élémentaires à la densité

<!--en:103b29bd-->
Pour donner un sens précis à la « probabilité par unité de longueur », il nous faut d'abord exprimer la probabilité que la fléchette atterrisse dans une plage donnée de distances. Soit $R$ la distance de la fléchette au centre d'une cible de rayon $1$. La fléchette se trouve à une distance au plus $r$ du centre dès lors qu'elle frappe le disque de rayon $r$. Toutes les régions de la cible étant équiprobables, cette probabilité est tout simplement la fraction de l'aire totale occupée par ce disque :

<!--en:508cb5eb-->
La moitié intérieure du rayon ne concentre qu'un quart de la probabilité, puisqu'elle ne couvre qu'un quart de l'aire. Un intervalle de largeur $\epsilon$ centré en $0.5$ a par conséquent une probabilité égale à $(0.5+\epsilon/2)^2-(0.5-\epsilon/2)^2=\epsilon$, d'où les valeurs de notre exemple introductif :

<!--en:9d99c0bd-->
| intervalle | largeur $\epsilon$ | probabilité | probabilité $/\ \epsilon$ |

<!--en:7a713eb4-->
Chaque réduction de largeur d'un facteur dix divise la probabilité par dix, laissant le rapport inchangé. C'est précisément ce rapport limite que nous souhaitons nommer. La *densité de probabilité* d'une variable aléatoire $X$ au point $x$ est la probabilité par unité de longueur au voisinage de $x$,

<!--en:016cbcc1-->
partout où cette limite existe. De façon équivalente, sur un court intervalle, la probabilité vaut approximativement sa longueur multipliée par la densité,

<!--en:f8774122-->
avec une erreur qui tend vers zéro plus vite que $\epsilon$. Cette caractérisation décrit la densité point par point, ce qui nous suffit dans l'immédiat ; nous en donnerons la définition formelle par les intervalles à la sous-section suivante. Pour notre fléchette à toute distance $r$ de $(0,1)$, l'intervalle $[r,r+\epsilon)$ a pour probabilité $(r+\epsilon)^2-r^2=2r\epsilon+\epsilon^2$. En divisant par la largeur $\epsilon$, on obtient $2r+\epsilon$, et le passage à la limite $\epsilon\to 0$ donne

<!--en:d89b4852-->
La densité croît linéairement du centre vers le bord, à l'image de la circonférence du cercle de rayon $r$ : la surface de cible disponible est tout simplement plus vaste à mesure que l'on s'éloigne du centre. En $r=0.5$, la densité vaut $1$, conformément au rapport obtenu dans le tableau ci-dessus.

<!--en:728a9fed-->
Remarquons qu'une densité n'est pas une probabilité. En $r=0.9$, la densité de la fléchette vaut $1.8$, et une variable uniformément répartie sur $[0,0.1]$ possède une densité égale à $10$ sur cet intervalle, puisqu'elle concentre une probabilité totale de $1$ sur une longueur de $0.1$. Une densité peut prendre toute valeur positive ou nulle, même si elle ne peut dépasser $10$ que sur un ensemble de longueur totale strictement inférieure à $1/10$, sans quoi la probabilité de cet ensemble excéderait $1$. Voyez la densité comme un taux, à la manière d'une vitesse. La vitesse d'une voiture vous indique à quel rythme la distance s'accumule, et non le chemin déjà parcouru. De même, une densité de $1.8$ en $r=0.9$ indique à quel rythme la probabilité s'accumule lorsque $r$ franchit $0.9$, et non quelle masse de probabilité réside au point $0.9$ lui-même.

<!--en:accf86e3-->
Comme un point isolé est de longueur nulle, il porte également une probabilité nulle. Pour tout $\epsilon>0$, le point $x$ appartient à $[x,x+\epsilon)$, de sorte que $P(X=x)$ vaut au plus environ $\epsilon\,p(x)$, quantité qui s'annule lorsque $\epsilon$ tend vers zéro. Ainsi, pour toute variable aléatoire admettant une densité,

<!--en:e2863b97-->
Voilà qui résout notre paradoxe initial : la fléchette atterrit à la distance exacte $0.5$ avec une probabilité nulle, tout comme à n'importe quelle autre distance exacte, alors même qu'elle atterrit nécessairement quelque part. En probabilités continues, un événement de probabilité nulle n'est pas impossible.

<!--en:e96f051d-->
Un point isolé qui porte effectivement une probabilité strictement positive est appelé un *atome*. Une variable à densité est dépourvue d'atomes, tandis qu'une variable discrète telle qu'un lancer de dé est entièrement constituée d'atomes. Certaines variables combinent les deux aspects. Par exemple, la sortie d'une unité ReLU alimentée par une entrée suivant la loi normale centrée réduite vaut $0$ avec probabilité $\tfrac12$ (un atome) et répartit continûment la moitié restante de sa masse de probabilité sur $(0,\infty)$ selon une densité (l'exercice :exref:`ex_mdl-random-variables-rectified-gaussian` en détaille le calcul).

<!--en:7de9bcf5-->
Le tableau qui précède reposait sur une formule d'aire exacte, mais une simulation n'a besoin d'aucune formule. Pour lancer uniformément des fléchettes sur la cible circulaire, un ordinateur peut les tirer uniformément dans le carré englobant $[-1,1]^2$ et ne conserver que celles qui tombent à l'intérieur du cercle, ce qui préserve l'équiprobabilité sur toute la cible. Ci-dessous, nous mesurons la proportion de fléchettes tombant dans chacun de nos trois intervalles et la divisons par la largeur correspondante.

<!--en:e4425d73-->
Comme attendu, chaque réduction de largeur d'un facteur dix divise la proportion observée par dix tout en maintenant le rapport proche de $1=p(0.5)$. Ce que masquait le tableau exact, en revanche, c'est le bruit d'échantillonnage qui affecte en pratique un intervalle très étroit. Environ $3.1$ millions des quatre millions de fléchettes atteignent la cible, et à peine $3{,}000$ d'entre elles environ tombent dans l'intervalle de largeur $0.001$, si bien que le dernier rapport fluctue de quelques pour cent d'une exécution à l'autre.

<!--en:3400f33b-->
### La probabilité comme aire

<!--en:f94348e3-->
Jusqu'ici, nous avons lu la densité à partir des probabilités de minuscules intervalles. Inversons à présent le point de vue : connaissant une densité, comment déterminer la probabilité d'un intervalle quelconque ? Découpons la droite réelle en intervalles $[\epsilon i,\epsilon(i+1))$ de largeur $\epsilon$. D'après l':eqref:`eq_mdl-pdf_def`, chacun possède une probabilité proche de $\epsilon\,p(\epsilon i)$ et, comme ces intervalles sont disjoints, leurs probabilités s'additionnent. Sommer ces produits de largeurs par des hauteurs forme une somme de Riemann qui converge vers l'aire sous la courbe, autrement dit vers l'intégrale (:numref:`sec_mdl-integral_calculus`), lorsque $\epsilon$ tend vers zéro. Puisque $X$ prend nécessairement une valeur réelle, la réunion de tous les intervalles est de probabilité égale à un :

<!--en:7b9ae1b7-->
Ne sommer que les intervalles compris entre $a$ et $b$ suggère que la probabilité d'un segment n'est autre que l'aire située sous la densité au-dessus de ce segment. À strictement parler, ce raisonnement constitue une motivation plutôt qu'une démonstration : on compte environ $1/\epsilon$ intervalles, et leurs erreurs individuelles, bien que petites devant $\epsilon$, ne donnent une somme négligeable que si elles décroissent uniformément en $x$. Pour asseoir la théorie sur une base rigoureuse, nous érigeons cette formule d'aire en définition formelle.

<!--en:24c47a5d-->
**Définition.** Une variable aléatoire $X$ *admet pour densité* $p$ lorsque $p\ge0$ et que, pour tous $a<b$,

<!--en:90a800ba-->
En faisant tendre $a\to-\infty$ et $b\to\infty$, on vérifie que l'aire totale sous toute densité vaut $1$. En réalité, ces deux seules conditions, positivité ($p\ge 0$) et aire totale unité, suffisent pour qu'une fonction constitue une densité valide. La :numref:`fig_mdl-prob-pdf-area` illustre cette définition pour une densité bimodale. Notre fléchette satisfait elle aussi à ce critère : pour $0\le a<b\le 1$, l'intégrale $\int_a^b 2r\,dr=b^2-a^2$ redonne bien la probabilité géométrique $P(a<R\le b)$, confirmant que $2r$ est effectivement sa densité. En particulier, la probabilité d'atterrir dans la moitié extérieure du rayon vaut $\int_{0.5}^1 2r\,dr=1-0.25=0.75$ : trois quarts de la cible se situent à plus d'un demi-rayon du centre.

<!--en:de85b065-->
![Une densité de probabilité $p(x)$. L'aire totale sous la courbe vaut $1$ ; la probabilité que $X$ tombe dans l'intervalle allant de $a$ à $b$ est l'aire de la bande colorée située au-dessus, $\int_a^b p(x)\,dx$. La densité elle-même n'est pas une probabilité (elle peut dépasser $1$) ; seule son intégrale sur un intervalle en est une.](../img/mdl-prob-pdf-area.svg)

<!--en:b8e5444e-->
### La fonction de répartition

<!--en:079a7c09-->
Il est souvent commode de travailler avec une fonction dont les valeurs sont de véritables probabilités et qui traite de la même manière variables discrètes et variables continues. La *fonction de répartition* de $X$ donne la probabilité que $X$ prenne une valeur inférieure ou égale à $x$. Lorsque $X$ admet une densité, il s'agit simplement de l'aire sous la densité à gauche de $x$ :

<!--en:d09f4650-->
Autrement dit, $F$ balaye la droite réelle de gauche à droite en cumulant la probabilité au fil de sa progression. Elle part de $0$ lorsque $x\to-\infty$ et monte jusqu'à $1$ lorsque $x\to\infty$. Elle ne peut jamais décroître, car la densité positive ou nulle $p$ ne fait qu'ajouter de l'aire, et dès que $X$ possède une densité, $F$ est continue. Pour notre fléchette, nous l'avions calculée dès le départ : $F(r)=0$ pour $r<0$, $F(r)=r^2$ pour $0\le r\le 1$ et $F(r)=1$ pour $r>1$. C'est de cette fonction que nous sommes partis, et la densité $2r$ en découlait directement.

<!--en:26458abf-->
Contrairement à la densité, la fonction de répartition est définie pour toute variable aléatoire. Une pièce équilibrée renvoyant $0$ ou $1$ a pour fonction de répartition

<!--en:73d6689d-->
qui forme un *escalier* sautant vers le haut d'une hauteur égale à la probabilité de chaque atome. Comme $F(x)=P(X\le x)$ inclut tout atome situé exactement en $x$, la fonction prend la valeur supérieure à chaque saut. Plus généralement, toute fonction de répartition est *continue à droite*, au sens où $\lim_{y\downarrow x}F(y)=F(x)$. Une variable mixte conjugue les deux comportements : la sortie ReLU évoquée plus haut possède une fonction de répartition égale à $0$ pour $x<0$, qui saute à $\tfrac12$ en $x=0$, puis croît régulièrement vers $1$. Une seule et même notion unifie ainsi les variables aléatoires discrètes, continues et mixtes ; la :numref:`fig_mdl-prob-cdf-types` en présente un exemple de chaque type.

<!--en:76d489a4-->
![Trois fonctions de répartition. (a) Distance de la fléchette au centre : $F(r)=r^2$ croît continûment de $0$ à $1$. (b) Pièce équilibrée valant $0$ ou $1$ : fonction en escalier sautant de $\tfrac12$ en chaque atome et y prenant sa valeur haute (points pleins). (c) Sortie ReLU d'une gaussienne centrée réduite : $F$ vaut $0$ pour $x<0$, saute à $\tfrac12$ en $x=0$, puis suit la fonction de répartition gaussienne $\Phi(x)$.](../img/mdl-prob-cdf-types.svg)

<!--en:c2867aa6-->
Lorsqu'une densité existe, la fonction de répartition et la densité renferment exactement la même information : intégrer $p$ produit $F$, et dériver $F$ restitue $p$. Nous retrouvons ainsi notre limite initiale d'intervalles de plus en plus fins, désormais établie sous forme de théorème.

<!--en:8c227fd5-->
**Proposition (la densité est la dérivée de la fonction de répartition).** *Si $X$ admet une densité $p$ continue en $x$, alors $F$ est dérivable en $x$ et*

<!--en:3fa09c75-->
*En particulier, la probabilité par unité de longueur $P(x\le X<x+\epsilon)/\epsilon$ tend vers $p(x)$ lorsque $\epsilon\downarrow0$.*

<!--en:33f7c6ac-->
**Démonstration.** D'après l':eqref:`eq_mdl-cdf_def`, $F$ est la fonction d'aire cumulée associée à $p$. Le théorème fondamental de l'analyse stipule que la dérivée d'une intégrale fonction de sa borne supérieure coïncide avec l'intégrande en tout point où ce dernier est continu (:numref:`sec_mdl-integral_calculus`). Pour la seconde assertion, le point isolé $x$ a une probabilité majorée par $\int_{x-\delta}^{x}p(t)\,dt$ pour tout $\delta>0$, et ces intégrales tendent vers zéro avec $\delta$. Inclure ou exclure une extrémité ne change donc rien, de sorte que $P(x\le X<x+\epsilon)=F(x+\epsilon)-F(x)$, et le rapport considéré n'est autre qu'un taux d'accroissement de $F$. $\blacksquare$

<!--en:e20d9020-->
Pour la fléchette, $F'(r)=2r$ sur $(0,1)$, ce qui redonne bien la densité déduite des petits intervalles. La :numref:`fig_mdl-prob-pdf-cdf` met les deux courbes en regard : l'aire colorée $\int_a^b p$ à gauche est égale à l'accroissement vertical $F(b)-F(a)$ à droite.

<!--en:d589375f-->
![À gauche : une densité $p$ dont l'aire au-dessus de l'intervalle allant de $a$ à $b$ est colorée. À droite : la fonction de répartition correspondante $F(x)=\int_{-\infty}^x p$, courbe croissante de $0$ à $1$ ; l'accroissement $F(b)-F(a)$ est égal à l'aire colorée de gauche. La densité est la pente de la fonction de répartition $\left(F'=p\right)$ et la fonction de répartition est l'aire cumulée sous la densité.](../img/mdl-prob-pdf-cdf.svg)

<!--en:046ae7f7-->
### Quantiles et échantillonnage par inversion

<!--en:183dd68d-->
Les ordinateurs fournissent directement des nombres pseudo-aléatoires ayant autant de chances de tomber n'importe où entre $0$ et $1$. Pour simuler la fléchette, ou toute autre loi continue, il nous faut un procédé transformant ces tirages uniformes en échantillons suivant la loi cible.

<!--en:c6f80010-->
Notre brique de base est la plus simple des densités. Une variable aléatoire $U$ suit la *loi uniforme sur $[0,1]$* si sa densité vaut $1$ sur $[0,1]$ et $0$ partout ailleurs. Tout sous-intervalle de $[0,1]$ a alors une probabilité égale à sa longueur, et sa fonction de répartition est simplement $F_U(u)=u$ pour $0\le u\le 1$.

<!--en:20552630-->
La fonction de répartition associe à une valeur $x$ un niveau de probabilité $u$. Inverser cette correspondance, c'est-à-dire chercher la valeur en dessous de laquelle se trouve une fraction donnée $u$ de la probabilité, définit la *fonction quantile*. Dès lors que $F$ est continue et strictement croissante sur l'intervalle $I$ où $0<F<1$, elle réalise une bijection de $I$ sur $(0,1)$, et sa réciproque $F^{-1}:(0,1)\to I$ est la fonction quantile. Ses valeurs en $u=0.25, 0.5, 0.75$ sont les *quartiles*, le quartile central $F^{-1}(0.5)$ étant la *médiane*. Pour notre fléchette, $F(r)=r^2$ s'inverse en $F^{-1}(u)=\sqrt{u}$, ce qui donne des quartiles égaux à $0.5$, $0.707$ et $0.866$. Remarquons que la distance médiane de la fléchette se situe à $0.707$, bien au-delà du demi-rayon, car les trois quarts de la cible s'étendent au-delà de $0.5$.

<!--en:e3299ad4-->
Fait remarquable, la fonction quantile constitue également un générateur universel d'échantillons.

<!--en:5b0bf111-->
**Proposition (échantillonnage par inversion).** *Soit $F$ une fonction de répartition continue, strictement croissante sur l'intervalle $I$ où $0<F<1$, et soit $U$ une variable uniforme sur $[0,1]$. Alors $X=F^{-1}(U)$ a pour fonction de répartition $F$.*

<!--en:a501ce81-->
**Démonstration.** Avec probabilité un, $U$ appartient à $(0,1)$, de sorte que $X$ est bien définie et prend ses valeurs dans $I$. Pour tout $x$ de $I$, les événements $F^{-1}(U)\le x$ et $U\le F(x)$ coïncident, puisque $F$ est croissante sur $I$. Comme $U$ est uniforme sur $[0,1]$, la probabilité du second événement est égale à la longueur de $[0,F(x)]$ :

<!--en:a93a3515-->
Pour $x$ situé à gauche de $I$, on a $F(x)=0$ et toujours $X>x$ ; pour $x$ situé à droite de $I$, on a $F(x)=1$ et toujours $X\le x$. $\blacksquare$

<!--en:2cea06af-->
Notons que cette hypothèse autorise $F$ à être constante en dehors d'un intervalle, exactement comme pour la fléchette ($F=0$ pour $r<0$ et $F=1$ pour $r>1$). Remplacer $F^{-1}$ par l'*inverse généralisée* $F^{-}(u)=\min\{x:F(x)\ge u\}$ permet même de lever toute hypothèse et d'échantillonner aussi bien les fonctions de répartition en escalier.

<!--en:4b30b511-->
Pour la fléchette, l'échantillonnage par inversion donne $R=\sqrt{U}$. On pourrait être tenté d'emprunter le raccourci $R=U$, mais on voit immédiatement pourquoi il échoue sans même exécuter une seule ligne de code : $R=U$ place la moitié des fléchettes dans $r<0.5$, là où un quart seulement devrait se trouver. La :numref:`fig_mdl-prob-inverse-transform` illustre la géométrie du procédé sur notre densité à deux bosses. Partout où la densité est élevée, la fonction de répartition monte abruptement, de sorte qu'un ensemble régulier de niveaux sur l'axe vertical se trouve comprimé en un amas resserré d'échantillons sur l'axe horizontal.

<!--en:75343d2a-->
![Échantillonnage par inversion. Des niveaux uniformes $U$ sur l'axe vertical (à gauche) se réfléchissent sur la fonction de répartition $F$ pour redescendre vers les valeurs $x=F^{-1}(U)$ sur l'axe horizontal. Là où $F$ est raide, c'est-à-dire là où la densité $p=F'$ est grande, une grille régulière de niveaux est comprimée en un amas dense d'échantillons, si bien que l'histogramme des points projetés reproduit $p$.](../img/mdl-prob-inverse-transform.svg)

<!--en:cb474090-->
Nous disposons désormais de deux méthodes radicalement différentes pour engendrer la distance de la fléchette : tirer des points dans le carré en ne gardant que ceux qui atteignent le disque, ou calculer directement $\sqrt{U}$. La cellule ci-dessous confronte ces deux approches au raccourci naïf $R=U$.

<!--en:5fc29ee2-->
Les deux méthodes valides concordent parfaitement. Toutes deux placent un quart des distances sous $0.5$ et affichent une distance moyenne proche de $0.667$, valeur que nous établirons par le calcul à la sous-section suivante. Le raccourci naïf $U$ place quant à lui la moitié de ses échantillons sous $0.5$, car il répartit uniformément les rayons sur $[0,1]$ sans tenir compte du fait que la cible offre beaucoup plus de surface près du bord que près du centre.

<!--en:bab057e7-->
## Moyenne et variance

<!--en:c06c4294-->
Une densité caractérise entièrement une loi de probabilité, mais deux valeurs résumées suffisent souvent à nous livrer l'essentiel : l'endroit autour duquel la distribution est centrée et l'ampleur de sa dispersion. La :numref:`sec_prob` a introduit ces deux quantités dans le cas discret et en a motivé l'usage ; nous les étendons ici aux densités et démontrons les règles algébriques sur lesquelles nous nous appuyons.

<!--en:a7abf451-->
### La moyenne

<!--en:16abd423-->
La moyenne pondère les valeurs prises par $X$ par leurs probabilités respectives. Pour une variable à densité, découper comme précédemment la droite réelle en sous-intervalles de largeur $\epsilon$ montre que l'intervalle situé en $\epsilon
i$ apporte une contribution égale à sa valeur $\epsilon
i$ multipliée par sa probabilité, environ $\epsilon\,p(\epsilon i)$, et que la somme correspondante converge vers une intégrale. La *moyenne*, ou *espérance*, de $X$ est par conséquent

<!--en:0cacd263-->
Tout comme dans le cas discret, la moyenne joue le rôle de point d'équilibre : une fine tige dont la masse linéique est donnée par $p$ tient en équilibre en $\mu_X$. Pour que cette définition ait un sens, nous exigeons $\sum_i|x_i|\,p_i<\infty$ dans le cas discret et $\int|x|\,p(x)\,dx<\infty$ pour une densité. Lorsque cette condition fait défaut, l'espérance n'existe pas, et nous rencontrerons bientôt une densité concrète présentant ce comportement. Les mêmes poids de probabilité permettent de moyenner directement toute fonction $g(X)$,

<!--en:4a3aceff-->
sous réserve, là encore, que la somme ou l'intégrale de $|g|$ soit finie. Mesurez toute la commodité de cette formule : nous pondérons les valeurs de $g$ par les probabilités de $X$ sans avoir à déterminer au préalable la loi de la variable transformée $g(X)$. Cette règle porte le nom célèbre de *loi du statisticien inconscient* (ou théorème de transfert), tant son application paraît si naturelle qu'on oublie volontiers qu'il s'agit d'un théorème et non de la définition même de $\mathbb{E}[g(X)]$. Gardez à l'esprit que $\mathbb{E}[g(X)]$ diffère en général de $g(\mathbb{E}[X])$ ; lorsque $g$ est convexe, l'inégalité de Jensen (:numref:`subsec_mdl-jensen`) précise laquelle de ces deux quantités domine l'autre.

<!--en:9cc3fe99-->
Pour notre fléchette,

<!--en:89da6252-->
La distance moyenne vaut $0.667$, et non $0.5$, toujours parce que la cible offre davantage de surface près du bord que près du centre. Remarquons également que la moyenne se situe légèrement en deçà de la médiane $0.707$ : les fléchettes relativement peu nombreuses qui tombent près du centre tirent davantage la moyenne vers le bas qu'elles ne déplacent la valeur médiane.

<!--en:c55e32f7-->
La propriété de l'espérance dont nous nous servons le plus souvent est sa linéarité. Nous l'avons admise dans la :numref:`sec_prob` ; démontrons-la à présent.

<!--en:1d547a72-->
**Proposition (linéarité de l'espérance).** *Pour toutes variables aléatoires $X,Y$ admettant une espérance et toutes constantes $c,d$,*

<!--en:5db89b9c-->
**Démonstration.** Les deux identités découlent de la linéarité de la somme (ou de l'intégrale) qui définit l'espérance. Pour la première, $\mathbb{E}[cX+d]=\sum_i(cx_i+d)p_i = c\sum_i x_i p_i + d\sum_i p_i =
c\,\mathbb{E}[X]+d$, en utilisant $\sum_i p_i=1$. Pour la seconde, notons $p_{ij}$ la probabilité que $(X,Y)=(x_i,y_j)$, c'est-à-dire la loi conjointe du couple telle qu'introduite dans la :numref:`sec_prob`. En scindant la somme en deux et en reconnaissant les lois marginales $\sum_j p_{ij}=P(X=x_i)$ et $\sum_i p_{ij}=P(Y=y_j)$, nous obtenons

<!--en:fdc7f154-->
Pour des densités, exactement le même calcul s'effectue au moyen d'intégrales sur une densité conjointe, analogue continu de $p_{ij}$ défini dans la :numref:`sec_mdl-joint-distributions`. $\blacksquare$

<!--en:1c6c0f78-->
Point essentiel, la seconde identité ne requiert aucune hypothèse d'indépendance : l'espérance d'une somme est égale à la somme des espérances, quelle que soit l'intensité de la dépendance entre $X$ et $Y$. Chaque fois que nous exprimons l'espérance de la perte sous la forme d'une moyenne sur un jeu de données, nous exploitons cette propriété.

<!--en:8c574509-->
### Variance et écart-type

<!--en:ef9bf0db-->
La moyenne indique où se situe une distribution, mais ne dit rien de sa concentration autour de cette valeur. Comme dans la :numref:`sec_prob`, nous mesurons la dispersion par l'écart quadratique moyen à l'espérance, appelé *variance*,

<!--en:9ee94c83-->
qui est définie dès que $\mathbb{E}[X^2]<\infty$. En développant le carré et en appliquant la linéarité de l':eqref:`eq_mdl-exp_linear`, $\mu_X$ étant traitée comme une constante, on obtient une expression le plus souvent bien plus commode à calculer : la moyenne du carré diminuée du carré de la moyenne,

<!--en:272c24ec-->
Pour une variable à densité, la moyenne et la variance sont donc données par les deux intégrales

<!--en:f1c89a4e-->
Pour la fléchette, $\mathbb{E}[R^2]=\int_0^1 r^2\cdot 2r\,dr=\tfrac12$, d'où $\textrm{Var}(R)=\tfrac12-\tfrac49=\tfrac1{18}\approx 0.056$. Pour la variable uniforme $U$ sur $[0,1]$, on trouve $\mu_U=\int_0^1 u\,du=\tfrac12$ et $\textrm{Var}(U)=\tfrac13-\tfrac14=\tfrac1{12}$.

<!--en:3587c835-->
Changer d'unité ou centrer des données revient à appliquer une transformation affine. Sous l'effet d'une application affine $cX+d$, la translation $d$ disparaît de la variance tandis que le facteur d'échelle $c$ ressort élevé au carré. En effet, la linéarité donne $\mu_{cX+d}=c\mu_X+d$, si bien que l'écart à la moyenne vaut $(cX+d)-\mu_{cX+d}=c(X-\mu_X)$ ; en élevant au carré et en prenant l'espérance, il vient

<!--en:c21c3ea8-->
Deux autres propriétés méritent d'être gardées à l'esprit. Premièrement, une variance n'est jamais strictement négative, et elle s'annule si et seulement si $X$ est constante avec probabilité un, puisque l'espérance de la grandeur positive ou nulle $(X-\mu_X)^2$ ne peut s'annuler que lorsque cette grandeur est nulle avec probabilité un. Deuxièmement, les variances de variables aléatoires indépendantes s'additionnent (:numref:`sec_prob`) ; nous le démontrerons dans la :numref:`subsec_mdl-covariance`, tout en explicitant le terme de covariance qui se substitue à l'indépendance lorsque les variables interagissent.

<!--en:c8a2d823-->
Comme la variance élève les écarts au carré, elle s'exprime dans le carré de l'unité d'origine, par exemple en dollars au carré pour un profit mesuré en dollars. En prendre la racine carrée restitue l'unité initiale et définit l'*écart-type*,

<!--en:b7e50e42-->
qui se comporte positivement et linéairement par transformation affine selon $\sigma_{cX+d}=|c|\,\sigma_X$. Pour notre fléchette, $\sigma_R=\sqrt{1/18}\approx 0.236$, exprimé en unités du rayon de la cible.

<!--en:c4214046-->
## Queues de distribution

<!--en:a6c8665f-->
L'écart-type fixe une échelle naturelle pour les fluctuations courantes autour de la moyenne. Une question légitime consiste alors à se demander quelle masse de probabilité peut résider loin dans les queues lorsque nous ne connaissons que la moyenne, ou seulement la moyenne et la variance. Deux inégalités classiques répondent simultanément à cette question pour toutes les lois. Ces deux bornes sont assez grossières, mais s'avèrent étonnamment les meilleures possibles en l'absence d'hypothèses supplémentaires, comme le montrera une simple loi portée par trois points. Nous examinerons ensuite une densité en cloche dépourvue aussi bien de moyenne que de variance, révélant ainsi ce contre quoi ces deux hypothèses nous prémunissaient.

<!--en:659653f3-->
### Inégalités de Markov et de Tchebychev

<!--en:c8117ae8-->
La première borne ne mobilise que l'espérance et s'applique à toute variable aléatoire positive ou nulle. Sa démonstration tient en une ligne, et pourtant presque toutes les bornes de queue de ce chapitre résultent de son application à une fonction judicieusement choisie de la variable étudiée.

<!--en:e0cf3c31-->
**Proposition (inégalité de Markov).** *Si $X\ge 0$ admet une espérance et si $t>0$, alors*

<!--en:c8e723be-->
**Démonstration.** Soit $\mathbf{1}_{X\ge t}$ la variable indicatrice valant $1$ lorsque $X\ge t$ et $0$ sinon. On a alors $X \ge t\,\mathbf{1}_{X\ge t}$ pour toute réalisation : lorsque $X\ge t$, le membre de droite vaut $t\le X$, et dans le cas contraire il vaut $0\le X$. En prenant l'espérance des deux membres et en utilisant $\mathbb{E}[\mathbf{1}_{X\ge t}]=P(X\ge t)$, on obtient $\mathbb{E}[X]\ge t\,P(X\ge t)$. $\blacksquare$

<!--en:593c4649-->
Géométriquement, sur $[0,\infty)$, la fonction en escalier valant $0$ en deçà de $t$ et constante égale à $t$ à partir de $t$ demeure sous la droite $y=x$ (:numref:`fig_mdl-prob-markov-step`), de sorte que sa valeur moyenne $t\,P(X\ge t)$ reste nécessairement inférieure ou égale à la valeur moyenne de $X$. Choisir $t$ égal à dix fois l'espérance livre immédiatement une règle pratique : au plus un dixième d'une population à valeurs positives ou nulles peut excéder dix fois sa moyenne, qu'il s'agisse de revenus, de tailles de fichiers ou de normes de gradients.

<!--en:5aebaa75-->
![Géométrie de l'inégalité de Markov. Pour $x\ge0$, la fonction en escalier $t\,\mathbf{1}\{x\geq t\}$ (en orange) reste au-dessous de la droite $y=x$ (en bleu), si bien que sa moyenne $t\,P(X\geq t)$ ne peut dépasser $\mathbb{E}[X]$. L'écart coloré correspond à la marge concédée par la borne.](../img/mdl-prob-markov-step.svg)

<!--en:a2875b30-->
Comme l'inégalité de Markov n'exploite que la moyenne, elle est nécessairement rudimentaire. L'appliquer à l'écart quadratique $(X-\mu_X)^2$, dont l'espérance est la variance, permet de borner simultanément les deux queues. Ce résultat est dû à Bienaymé et Tchebychev :cite:`Chebyshev.1867`.

<!--en:b340c2ab-->
**Proposition (inégalité de Tchebychev).** *Pour toute variable $X$ de variance finie non nulle et tout $\alpha>0$,*

<!--en:522deabc-->
**Démonstration.** La variable $Z=(X-\mu_X)^2$ est positive ou nulle, d'espérance $\textrm{Var}(X)=\sigma_X^2$, et l'événement $|X-\mu_X|\ge\alpha\sigma_X$ coïncide avec l'événement $Z\ge\alpha^2\sigma_X^2$. Comme $\sigma_X>0$, le seuil $t=\alpha^2\sigma_X^2$ est strictement positif ; l'inégalité de Markov de l':eqref:`eq_mdl-markov` donne alors $P(|X-\mu_X|\ge\alpha\sigma_X) \le \sigma_X^2/(\alpha^2\sigma_X^2) = 1/\alpha^2$. $\blacksquare$

<!--en:a52c13e5-->
En particulier, au plus $1\%$ de n'importe quelle distribution peut se situer à dix écarts-types ou plus de sa moyenne. Reprendre la même démonstration avec un seuil absolu $\epsilon>0$ au lieu de $\alpha\sigma_X$ fournit une formulation équivalente qui n'exige qu'une variance finie et englobe aussi le cas dégénéré $\sigma_X=0$ :

<!--en:d1130cdf-->
Pour notre fléchette, $\mu_R=0.667$ et $\sigma_R=0.236$. Deux écarts-types en dessous de la moyenne donnent $0.195$, tandis que deux écarts-types au-dessus sortent carrément de la cible ; ainsi, $P(|R-\mu_R|\ge 2\sigma_R)=P(R\le 0.195)=0.195^2\approx 0.038$, valeur bien inférieure à la borne de Tchebychev égale à $\tfrac14$.

<!--en:cf583159-->
Au vu du caractère très lâche de $\tfrac14$ pour la fléchette, peut-on affiner une borne censée valoir pour toutes les distributions ? Pas sans hypothèses additionnelles, et une loi portée par trois points seulement suffit à le prouver. Supposons que $X$ prenne les valeurs $a-2$ et $a+2$ avec probabilité $q$ chacune, et la valeur $a$ avec la probabilité complémentaire $1-2q$, où $0<q\le\tfrac12$. Appelons cette construction l'*exemple à trois atomes*. Par symétrie, son espérance vaut $a$ et sa variance est $\textrm{Var}(X)=\mathbb{E}[(X-a)^2]=4q+4q=8q$, d'où $\sigma_X=2\sqrt{2q}$. Fixons $\alpha=2$. À mesure que $q$ diminue, le seuil $2\sigma_X=4\sqrt{2q}$ diminue également, tandis que les deux atomes extérieurs demeurent fixes à la distance $2$ de $a$. La :numref:`fig_mdl-prob-chebyshev` illustre les trois régimes qui en résultent. Lorsque $q>\tfrac18$, le seuil dépasse $2$, de sorte qu'aucun des deux atomes extérieurs ne tombe dans la queue et que la probabilité cherchée vaut $0$. Pour $q=\tfrac18$, le seuil tombe exactement en $2$, ce qui donne $\sigma_X=1$ et place $a\pm 2$ à deux écarts-types de la moyenne ; les deux atomes extérieurs sont alors comptés, leur probabilité totale vaut $2q=\tfrac14$, et l'inégalité de Tchebychev est atteinte avec égalité. Lorsque $q<\tfrac18$, les deux atomes extérieurs restent au-delà du seuil et leur masse cumulée $2q$ passe sous $\tfrac14$.

<!--en:91842d93-->
![Borne de Tchebychev sur l'exemple à trois atomes : masses $q$, $1-2q$, $q$ représentées par des barres verticales en $a-2$, $a$, $a+2$, la distance seuil $\alpha\sigma_X=4\sqrt{2q}$ pour $\alpha=2$ étant indiquée par une accolade horizontale de $a-\alpha\sigma_X$ à $a+\alpha\sigma_X$. Les trois panneaux illustrent les régimes $q>1/8$, $q=1/8$ (où la borne est atteinte avec égalité) et $q<1/8$. Les atomes orange se situent au seuil ou au-delà et contribuent à l'événement $|X-a|\ge\alpha\sigma_X$.](../img/mdl-prob-chebyshev.svg)

<!--en:0d2d9b5d-->
La même construction règle le cas de tout $\alpha\ge 1$. Choisir $q=1/(2\alpha^2)$, qui ne dépasse pas $\tfrac12$, conduit à $\sigma_X=2\sqrt{2q}=2/\alpha$, de sorte que le seuil $\alpha\sigma_X=2$ tombe pile sur les atomes extérieurs et que $P(|X-a|\ge\alpha\sigma_X)=2q=1/\alpha^2$. L'égalité est atteinte, prouvant qu'aucune constante strictement inférieure à $1/\alpha^2$ ne peut convenir simultanément à toutes les distributions. (Pour $\alpha<1$, la borne excède $1$ et n'apporte aucune information.)

<!--en:f94bedc0-->
L'inégalité de Tchebychev reflète ainsi le pire cas parmi toutes les lois ayant une variance donnée. Pour les distributions que nous rencontrons habituellement, elle reste très large. Une loi gaussienne de moyenne $\mu$ et d'écart-type $\sigma$, courbe en cloche de densité $e^{-(x-\mu)^2/(2\sigma^2)}/(\sigma\sqrt{2\pi})$ étudiée en détail dans la :numref:`subsec_mdl-gaussian-clt`, place beaucoup moins de masse de probabilité au-delà de deux et trois écarts-types que ne l'autorise Tchebychev :

<!--en:6e1398d3-->
| distance à la moyenne | borne de Tchebychev | loi gaussienne |

<!--en:a6897de4-->
| $2\sigma$ ou plus | $25\%$ | $4.6\%$ |

<!--en:7ab0f230-->
| $3\sigma$ ou plus | $11\%$ | $0.27\%$ |

<!--en:b267edee-->
La distribution du pire cas concentre l'intégralité de sa masse de queue à une distance unique, exactement comme dans notre exemple à trois atomes. Les distributions courantes étalent leurs queues et s'amenuisent rapidement.

<!--en:4f273728-->
### Queues lourdes

<!--en:697471b1-->
L'inégalité de Tchebychev requiert une variance finie, et l'existence même de la moyenne impose $\int|x|\,p(x)\,dx<\infty$. Aussi surprenant que cela paraisse, ces deux conditions peuvent être mises en défaut par une courbe en cloche lisse et d'apparence tout à fait anodine. La *loi de Cauchy* admet pour densité

<!--en:77b55ecc-->
Il s'agit bien d'une densité valide, puisque $\int_{-\infty}^\infty\frac{dx}{1+x^2}=[\arctan
x]_{-\infty}^{\infty}=\pi$. À la différence d'une gaussienne, dont les queues s'effondrent en $e^{-x^2/2}$, les queues de la loi de Cauchy ne décroissent qu'algébriquement, en $1/(\pi x^2)$. Le moment d'ordre deux est le premier à diverger. L'intégration sur $[-L,L]$ donne

<!--en:593d6236-->
expression qui vaut $5.43$, $62.7$ et $636$ pour $L=10$, $100$ et $1000$, croissant sans borne parce que l'intégrande $x^2/(\pi(1+x^2))$ tend vers la constante non nulle $1/\pi$. Par conséquent, $\mathbb{E}[X^2]=\infty$, et la loi de Cauchy ne possède pas de variance finie.

<!--en:8e29a61c-->
La moyenne fait défaut de manière plus subtile. Comme l'intégrande $x\,p(x)$ est impair, il serait tentant de déclarer la moyenne égale à $0$ par symétrie, et l'on a effectivement $\int_{-L}^{L}x\,p(x)\,dx=0$ pour tout $L$. Toutefois, la définition de l'espérance exige la convergence absolue ; or

<!--en:87e97c99-->
croît sans borne lorsque $L\to\infty$. En conséquence, l'espérance de la loi de Cauchy n'existe pas. Faute de convergence absolue, la valeur limite de l'intégrale dépend de la façon dont on fait tendre les bornes vers l'infini : sur l'intervalle asymétrique $[-L,2L]$, par exemple,

<!--en:b3a9ebff-->
Sans moyenne vers laquelle se stabiliser, que se passe-t-il lorsque nous faisons la moyenne de tirages de Cauchy indépendants ? On pourrait malgré tout espérer que la moyenne de $1000$ tirages se rapproche davantage de $0$ qu'un tirage unique, lequel sort de $[-1,1]$ avec probabilité $P(|X|>1)=1-\tfrac2\pi\arctan 1=\tfrac12$. La cellule ci-dessous trace la moyenne cumulée de $10^5$ tirages de Cauchy en regard de celle de $10^5$ tirages gaussiens centrés réduits, puis dénombre combien, parmi $1000$ moyennes indépendantes (calculées chacune sur $1000$ tirages de Cauchy), s'écartent encore de $0$ de plus de $1$.

<!--en:b8b55e4d-->
La moyenne cumulée gaussienne se stabilise régulièrement vers $0$. Celle de Cauchy ne se stabilise jamais : elle subit de brusques embardées, provoquées chacune par un unique tirage extrême, et un saut d'ordre unité peut survenir à n'importe quelle taille d'échantillon $n$. Moyenner n'apporte strictement aucune amélioration. Environ la moitié des moyennes de $1000$ tirages se situent encore à une distance de $0$ supérieure à $1$, exactement la même proportion que pour une observation isolée. De fait, comme nous l'admettrons sans démonstration, la moyenne de $n$ variables de Cauchy standard indépendantes suit exactement la même loi qu'une seule variable de Cauchy standard.

<!--en:a8fb5974-->
Une distribution est dite *à queue lourde* lorsque ses queues décroissent plus lentement que toute exponentielle $e^{-\lambda t}$ avec $\lambda>0$. Les queues en loi de puissance, pour lesquelles $P(|X|>t)$ décroît en $t^{-\alpha}$, en constituent l'exemple canonique : elles rendent infini tout moment $\mathbb{E}[|X|^k]$ d'ordre $k\ge\alpha$, la loi de Cauchy correspondant au cas $\alpha=1$. Des queues lourdes n'entraînent cependant pas automatiquement l'infinitude des moments : la loi log-normale, que nous établirons dans la :numref:`subsec_mdl-change-of-variables`, est à queue lourde bien que tous ses moments soient finis. Les queues lourdes jouent un rôle concret en apprentissage profond car les moyennes empiriques convergent alors lentement, voire ne convergent pas du tout. Plusieurs travaux ont ainsi avancé que le bruit des gradients sur mini-lots présente des queues lourdes :cite:`Simsekli.Sagun.Gurbuzbalaban.2019`, hypothèse que l'exercice :exref:`ex_mdl-random-variables-heavy-tail-averages` vous permettra de mettre à l'épreuve.

<!--en:ff82de90-->
Tout au long de cette section, nous n'avons manipulé qu'un seul nombre à la fois, alors que notre fléchette atterrit dans un plan et possède deux coordonnées. Il s'avère que ces deux coordonnées sont non corrélées tout en étant loin d'être indépendantes ; comprendre ce phénomène exige d'introduire des densités sur le plan, objet de la :numref:`sec_mdl-joint-distributions`.

<!--en:30ac03ff-->
## Résumé

<!--en:91e569fc-->
Une variable aléatoire continue attribue une probabilité nulle à chaque valeur individuelle ; nous décrivons donc sa loi au moyen d'une densité, c'est-à-dire d'une probabilité par unité de longueur. Intégrer la densité sur un intervalle fournit la probabilité de cet intervalle, la fonction de répartition cumule cette aire de gauche à droite avec $F'=p$, et inverser la fonction de répartition transforme un bruit uniforme en échantillons issus de la loi voulue. Les inégalités de Markov et de Tchebychev majorent les queues de toute distribution à partir de sa seule espérance ou de sa seule variance ; la borne de Tchebychev est optimale dans le pire cas mais lâche pour les distributions usuelles. Les lois à queue lourde telles que la loi de Cauchy ne possèdent ni espérance ni variance, et moyenner leurs tirages ne réduit aucunement leur dispersion. Retenez avant tout l'inégalité de Markov : toutes les bornes de queue de la :numref:`sec_mdl-concentration-generalization` en découlent.

<!--en:2294243a-->
## Exercices

<!--en:798da330-->
1. **Queue en loi de puissance.** Soit $X$ une variable aléatoire de densité $p(x) = 1/x^2$ pour $x \ge 1$ et $p(x) = 0$ sinon.
    1. Vérifiez que $p$ est bien une densité, puis calculez $P(X > 2)$ ainsi que la fonction de répartition $F(x)$ pour tout réel $x$.
    1. Déterminez la fonction quantile $F^{-1}(u)$ pour $u \in (0, 1)$, la médiane et les deux autres quartiles. Écrivez l'échantillonneur par inversion $X = F^{-1}(U)$ de la :numref:`fig_mdl-prob-inverse-transform` pour cette distribution.
    1. Montrez que $\mathbb{E}[X] = \infty$. Écrêter $X$ à un seuil $c > 1$, comme le fait l'écrêtage du gradient sur la norme d'un gradient, produit $\min(X, c)$. Calculez $\mathbb{E}[\min(X, c)]$ et décrivez sa croissance en fonction de $c$.
    1. Pour la densité de Cauchy $p_C(x) = 1/\bigl(\pi(1+x^2)\bigr)$, établissez la valeur des intégrales $\int_{-L}^{L} x\,p_C(x)\,dx$ et $\int_{-L}^{2L} x\,p_C(x)\,dx$ citées dans le texte, ainsi que leurs limites lorsque $L \to \infty$. Que révèlent ces deux limites quant à l'espérance de la loi de Cauchy ? Pourquoi aucune ambiguïté de ce genre ne peut-elle survenir pour l'espérance de la variable positive ou nulle $X$ de la question (a) ?
   :exlabel:`ex_mdl-random-variables-power-law-tail`

<!--en:fed4817c-->
1. **Gaussienne rectifiée.** Soit $X \sim \mathcal{N}(0, 1)$ une variable gaussienne centrée réduite de densité $p_X(x) = \tfrac{1}{\sqrt{2\pi}}e^{-x^2/2}$ et de fonction de répartition $\Phi(x) = \int_{-\infty}^x p_X(t)\,dt$, et posons $Y = \max(0, X)$. Il s'agit de la sortie d'une unité ReLU recevant une pré-activation suivant une loi normale centrée réduite, modèle courant d'un neurone à l'initialisation.
    1. Exprimez la fonction de répartition $F_Y$ à l'aide de $\Phi$ et esquissez son graphe. En quel point $Y$ possède-t-elle un atome, et quelle en est la masse ? La variable $Y$ est-elle discrète, à densité ou mixte ?
    1. Expliquez pourquoi $Y$ n'admet pas de densité. Pour une transformation strictement monotone et continûment dérivable $Y = g(X)$, la formule de changement de variable de la :numref:`subsec_mdl-change-of-variables` donne la densité $p_Y(y) = p_X(g^{-1}(y))\,|(g^{-1})'(y)|$. Laquelle de ses hypothèses est mise en défaut par la fonction ReLU ?
    1. L'écrêtage sur $[-c, c]$ pour un seuil $c > 0$, tel que l'effectue l'activation hard-tanh pour $c = 1$, définit $C = \min(\max(X, -c), c)$. Écrivez la fonction de répartition de $C$ et déterminez le seuil $c$ pour lequel les atomes de $C$ concentrent ensemble $10\%$ de la probabilité. L'équation n'admet pas de solution analytique fermée ; servez-vous de tables de $\Phi$ ou de `math.erf` via $\Phi(z) = \tfrac12\bigl(1 + \operatorname{erf}(z/\sqrt{2})\bigr)$.
    1. Montrez que $\mathbb{E}[Y^2] = \tfrac12$ et $\mathbb{E}[Y] = 1/\sqrt{2\pi}$. Indication : écrivez $X^2 = Y^2 + \min(0, X)^2$ et exploitez la symétrie de $X$. L'initialisation de He étudiée dans la :numref:`subsec_he_init` multiplie la variance des poids par $2$ ; lequel de ces deux moments ce facteur vient-il compenser ?
   :exlabel:`ex_mdl-random-variables-rectified-gaussian`

<!--en:b9f4c76a-->
1. [code] **Loi logistique et calibration.** La loi logistique a pour fonction de répartition $F(x) = \operatorname{sigmoid}(x) = 1/(1 + e^{-x})$.
    1. Déterminez sa densité à l'aide de l':eqref:`eq_mdl-cdf_deriv` ainsi que sa fonction quantile. Quels sont ses quartiles ?
    1. Soit $X$ une variable aléatoire dont la fonction de répartition $F$ est continue et strictement croissante. Montrez que $F(X)$ suit la loi uniforme sur $[0, 1]$. C'est la réciproque de l'échantillonnage par inversion.
    1. Un modèle de régression probabiliste prédit pour chaque entrée $i$ une loi logistique pour la cible $y_i$, centrée sur la bonne position $\mu_i$ mais dotée d'une échelle $s$, autrement dit de fonction de répartition $\operatorname{sigmoid}\bigl((y - \mu_i)/s\bigr)$. Les erreurs réelles $y_i - \mu_i$ suivent la loi logistique standard. Tirez $10^4$ erreurs à l'aide de la fonction quantile de la question (a), calculez $u_i = \operatorname{sigmoid}\bigl((y_i - \mu_i)/s\bigr)$ pour $s \in \{0.5, 1, 2\}$, puis tracez les trois histogrammes des $u_i$. Quelle allure trahit des distributions prédites trop étroites, et laquelle trahit des distributions prédites trop larges ? De tels histogrammes constituent un test classique de calibration des prévisions probabilistes :cite:`Gneiting.Balabdaoui.Raftery.2007`.
   :exlabel:`ex_mdl-random-variables-logistic-calibration`

<!--en:a640d4b3-->
1. **Inégalité de Tchebychev unilatérale.** ● L'inégalité de Tchebychev de l':eqref:`eq_mdl-chebyshev` majore simultanément les deux queues. L'inégalité de Cantelli borne une seule queue : pour toute variable $X$ de moyenne $\mu$ et de variance $\sigma^2$, et pour tout $t > 0$,

   $$P(X - \mu \ge t) \le \frac{\sigma^2}{\sigma^2 + t^2}.$$

    1. Pour tout $u \ge 0$, appliquez l'inégalité de Markov de l':eqref:`eq_mdl-markov` à $(X - \mu + u)^2$ afin de montrer que $P(X - \mu \ge t) \le (\sigma^2 + u^2)/(t + u)^2$. Choisissez ensuite $u$ de manière à démontrer l'inégalité de Cantelli.
    1. Écrivez cette borne pour $t = \alpha\sigma$ et comparez-la à l':eqref:`eq_mdl-chebyshev` en $\alpha = 1$ et en $\alpha = 2$.
    1. Pour $\mu$, $\sigma$ et $t$ fixés, exhibez une loi portée par deux points, de moyenne $\mu$ et de variance $\sigma^2$, qui atteint exactement cette borne.
   :exlabel:`ex_mdl-random-variables-one-sided-chebyshev`

<!--en:31eae73b-->
1. [extended] **Moyennes en présence de queues lourdes.** ●● :citet:`Simsekli.Sagun.Gurbuzbalaban.2019` ont avancé que le bruit des gradients de la SGD dans les réseaux profonds est à queue lourde et mieux décrit par une loi $\alpha$-stable, dont la variance est infinie dès que $\alpha < 2$, que par une loi gaussienne. Ce projet évalue le comportement d'une moyenne de Monte-Carlo dans un tel régime avant de tester cette hypothèse sur un petit modèle. La densité de Pareto $p(x) = \alpha x^{-\alpha-1}$ sur $x \ge 1$, avec $\alpha > 0$, contient la densité de l'exercice :exref:`ex_mdl-random-variables-power-law-tail` comme cas particulier $\alpha = 1$.
    1. Généralisez les questions (b) et (c) de l'exercice :exref:`ex_mdl-random-variables-power-law-tail` à cette famille : montrez que $\mathbb{E}[X^k] < \infty$ si et seulement si $k < \alpha$, calculez l'espérance $\mu$ pour $\alpha > 1$ et écrivez un échantillonneur par inversion.
    1. Supposons $1 < \alpha < 2$, de sorte que l'espérance est finie mais la variance infinie. Montrez que le maximum de $n$ tirages indépendants dépasse $t$ avec une probabilité proche de $n t^{-\alpha}$ lorsque $n t^{-\alpha}$ est petit, et déterminez l'échelle $t_n$ typiquement atteinte par le plus grand tirage. Expliquez heuristiquement pourquoi l'erreur $|\bar X_n - \mu|$ de la moyenne empirique est d'ordre $n^{1/\alpha - 1}$ plutôt que $n^{-1/2}$. Le théorème central limite généralisé invoqué par Simsekli et ses coauteurs rend cet argument rigoureux.
    1. Pour $\alpha \in \{1.5, 2.5, 3\}$ et $n \in \{10, 10^2, \ldots, 10^5\}$, estimez la médiane de $|\bar X_n - \mu|$ sur $400$ répétitions, puis ajustez la pente du logarithme de l'erreur médiane en fonction de $\log n$. Comparez la pente obtenue en $\alpha = 1.5$ au taux $n^{1/\alpha - 1}$ établi en (b), puis les pentes en $\alpha = 2.5$ et $\alpha = 3$ au taux $n^{-1/2}$ valable lorsque la variance est finie.
    1. À chaque répétition, formez l'intervalle $\bar X_n \pm 1.96\,\hat\sigma_n/\sqrt{n}$, où $\hat\sigma_n$ désigne l'écart-type empirique ; pour des moyennes gaussiennes, cet intervalle couvre $\mu$ avec une probabilité d'environ $95\%$. Relevez la fréquence effective avec laquelle il couvre $\mu$. Expliquez le taux de couverture observé pour $\alpha = 1.5$ et $n = 10^5$, sachant que $\hat\sigma_n$ reste fini lors de chaque réalisation. Qu'est-ce que cela implique pour des barres d'erreur calculées à partir d'échantillons à queue lourde tels que des gradients sur mini-lots ?
    1. L'estimateur de Hill :cite:`Hill.1975` estime l'indice de queue à partir des $k$ plus grandes valeurs parmi $m$ tirages strictement positifs $X_{(1)} \ge X_{(2)} \ge \cdots \ge X_{(m)}$ selon

       $$\hat\alpha_k = \Bigl(\frac1k \sum_{i=1}^k \log\frac{X_{(i)}}{X_{(k+1)}}\Bigr)^{-1}.$$

       Vérifiez son comportement sur $10^5$ tirages de Pareto pour $\alpha \in \{1.5, 3\}$ et $k \in \{10^2, 10^3, 10^4\}$. Entraînez ensuite la régression softmax de la :numref:`sec_softmax_concise`. Aux paramètres entraînés, recueillez les coordonnées de la différence entre le gradient sur mini-lot et le gradient sur lot complet au fil de $1000$ mini-lots, pour des tailles de lot égales à $32$ et $256$. Tracez $\hat\alpha_k$ évalué sur leurs valeurs absolues en fonction de $k$ pour les deux tailles de lot. L'estimation obtenue se situe-t-elle sous $2$ ? Dans quelle mesure cette conclusion dépend-elle du choix de $k$ ?
   :exlabel:`ex_mdl-random-variables-heavy-tail-averages`

<!--en:6f6c53fb-->
[Discussions](https://d2l.discourse.group/t/415)

<!--en:de036e57-->
[Discussions](https://d2l.discourse.group/t/1094)

<!--en:ca58de08-->
[Discussions](https://d2l.discourse.group/t/1095)

<!--en:ca58de08-2-->
[Discussions](https://d2l.discourse.group/t/1095)

<!--en:386e2003-->
Variables aléatoires : densités, fonctions de répartition, moments et bornes de queue<br>**densité de probabilité $p(x)$ · fonction de répartition $F'(x) = p(x)$ · échantillonnage par inversion · espérance et variance · Markov et Tchebychev · queues lourdes**

<!--en:29590a0b-->
::: {.slide title="Une fléchette atterrit à la distance 0,5 : quelle en était la probabilité ?"}

<!--en:d07bc3d4-->
[Le paradoxe du continu]{.kicker}

<!--en:20710cfc-->
- **Issues continues :** une fléchette atterrissant uniformément sur le disque unité a une distance radiale $R \in [0, 1]$ dont la part d'aire vaut $P(R \le r) = r^2$.

<!--en:6f4a8802-->
- **Intervalles rétrécissant autour de $r = 0.5$ :** lorsque la largeur $\epsilon$ diminue selon $0.1 \to 0.01 \to 0.001$, la probabilité $P(R \in \text{bin})$ décroît dans la même proportion tandis que le rapport $P/\epsilon = 1$ reste constant.

<!--en:1a03e21c-->
- **Probabilité nulle $\ne$ impossibilité :** chaque point isolé vérifie $P(R = r) = 0$ faute d'épaisseur, mais la probabilité s'accumule à un taux local fini.

<!--en:618c581d-->
::: {.slide title="La densité de probabilité est une probabilité par unité de longueur"}

<!--en:ca85bb87-->
[Taux local d'accumulation]{.kicker}

<!--en:72115f0b-->
- **Calcul de la densité de la fléchette :** diviser $P(r \le R < r+\epsilon) = (r+\epsilon)^2 - r^2 = 2r\epsilon + \epsilon^2$ par $\epsilon$ conduit à $p(r) = 2r$ sur $[0, 1]$.

<!--en:a76ecdd4-->
- **Sens géométrique :** la densité croît linéairement avec $r$ car la circonférence de l'anneau $2\pi r$ s'allonge près du bord extérieur.

<!--en:e0b74497-->
- **Un taux, pas une probabilité :** une densité peut dépasser $1$ (p. ex. $p(0.9) = 1.8$, ou $p(x) = 10$ sur $[0, 0.1]$).

<!--en:aa1f2679-->
::: {.slide title="La probabilité comme aire sous la courbe de densité"}

<!--en:43a05416-->
[Définition intégrale formelle]{.kicker}

<!--en:5c37f10c-->
- Découper $(a, b]$ en sous-intervalles de largeur $\epsilon$ et sommer leurs probabilités $\sum_i \epsilon\,p(\epsilon i)$ forme une somme de Riemann qui converge vers l'intégrale définie :
  $$P(X \in (a, b]) = \int_a^b p(x)\,dx$$

<!--en:e4382b80-->
- **Deux conditions caractérisent toute densité valide :**
  1. **Positivité :** $p(x) \ge 0$ pour tout $x \in \mathbb{R}$.
  2. **Aire totale unité :** $\int_{-\infty}^{\infty} p(x)\,dx = 1$.

<!--en:ed85b3f9-->
- **Couronne extérieure de la cible :** $\int_{0.5}^1 2r\,dr = [r^2]_{0.5}^1 = 0.75$, soit exactement les trois quarts de la cible au-delà du demi-rayon.

<!--en:41f4b958-->
::: {.slide title="Simulation de la cible : des classes d'histogramme aux rapports"}

<!--en:7213e337-->
[Vérification par Monte-Carlo]{.kicker}

<!--en:f6835ce7-->
Pour lancer uniformément des fléchettes sur le disque unité sans formule analytique, on tire uniformément dans le carré englobant $[-1, 1]^2$, on conserve les points vérifiant $x^2 + y^2 \le 1$ et l'on divise les fréquences observées autour de $r = 0.5$ par la largeur $\epsilon$ :

<!--en:edb95232-->
**Bruit d'échantillonnage à taille finie :** diviser $\epsilon$ par dix divise aussi par dix le nombre d'impacts (seules $\sim 3{,}100$ fléchettes sur $3.14 \times 10^6$ tombent dans l'intervalle $\epsilon = 0.001$), faisant fluctuer le rapport empirique de quelques pour cent autour de $p(0.5) = 1$.

<!--en:fface902-->
::: {.slide title="Atomes, densités et variables mixtes en apprentissage profond"}

<!--en:b62ed923-->
[Discret, continu et mixte]{.kicker}

<!--en:fc154e13-->
- **Atomes face aux densités :** un point $x$ tel que $P(X = x) > 0$ est un **atome** (étiquettes de classes discrètes $Y \in \{1,\dots,K\}$), tandis que des poids purement continus $W_{ij} \sim \mathcal{N}(0, \sigma^2)$ n'ont aucun atome.

<!--en:0bf19e72-->
- **Lois mixtes (gaussienne rectifiée / ReLU) :** faire passer $X \sim \mathcal{N}(0, 1)$ à travers $Y = \max(0, X)$ replie toutes les entrées négatives sur un **atome $P(Y = 0) = 1/2$**.

<!--en:e6d57d82-->
- **Demi-droite positive :** les $50\%$ restants de la probabilité s'étalent continûment sur $(0, \infty)$ selon la densité gaussienne $\frac{1}{\sqrt{2\pi}}e^{-y^2/2}$.

<!--en:e002d1e8-->
::: {.slide title="La fonction de répartition"}

<!--en:11cf4499-->
[Unifier variables discrètes, continues et mixtes]{.kicker}

<!--en:4f4fca8b-->
- **Propriétés universelles :** toute fonction de répartition est monotone croissante, continue à droite ($\lim_{y \downarrow x} F(y) = F(x)$) et varie de $F(-\infty) = 0$ à $F(+\infty) = 1$.

<!--en:c502767a-->
- **Signature visuelle :** courbe lisse pour une densité continue ($F(r) = r^2$), fonction en escalier pour des atomes discrets, et saut suivi d'une montée régulière pour une sortie mixte de type ReLU.

<!--en:9f22c2ab-->
::: {.slide title="La densité est la dérivée de la fonction de répartition"}

<!--en:6233b93e-->
[Théorème fondamental de l'analyse]{.kicker}

<!--en:2f199925-->
- **Proposition :** si $X$ admet une densité $p$ continue en $x$, alors $F$ est dérivable en $x$ et
  $$F'(x) = p(x)$$

<!--en:8061002b-->
- **Idée de la démonstration :** comme $F(x) = \int_{-\infty}^x p(t)\,dt$ mesure l'aire cumulée à gauche, le théorème fondamental de l'analyse donne $F'(x) = p(x)$. Les points isolés étant de masse nulle,
  $$\frac{P(x \le X < x + \epsilon)}{\epsilon} = \frac{F(x + \epsilon) - F(x)}{\epsilon} \xrightarrow{\epsilon \downarrow 0} F'(x)$$

<!--en:32b91030-->
- **Dualité aire-pente :** l'aire colorée $\int_a^b p(x)\,dx$ à gauche équivaut à l'accroissement vertical $F(b) - F(a)$ à droite.

<!--en:7aea7e7f-->
::: {.slide title="Quantiles, quartiles et échantillonnage par inversion"}

<!--en:c835ea75-->
[Transformer un bruit uniforme en échantillons cibles]{.kicker}

<!--en:f4964554-->
- **Fonction quantile $F^{-1}(u)$ :** tandis que $F$ envoie une valeur $x$ sur un niveau de probabilité $u \in (0, 1)$, sa réciproque $F^{-1}(u)$ renvoie le seuil en dessous duquel réside la proportion $u$ de la distribution.
  - Fléchette ($F(r) = r^2 \implies F^{-1}(u) = \sqrt{u}$) : les quartiles valent $0.50$, **médiane $\sqrt{0.5} \approx 0.707$**, et $0.866$.

<!--en:086537d9-->
- **Proposition (échantillonnage par inversion) :** si $U \sim \mathrm{Unif}(0, 1)$, alors $X = F^{-1}(U)$ admet $F$ pour fonction de répartition :
  $$P\bigl(F^{-1}(U) \le x\bigr) = P\bigl(U \le F(x)\bigr) = F(x)$$

<!--en:d886314f-->
- Là où $p = F'$ est élevée, $F$ croît fortement et comprime des niveaux verticaux uniformes en échantillons horizontaux denses.

<!--en:91607942-->
::: {.slide title="Pourquoi le raccourci naïf R = U échoue sur le disque"}

<!--en:da5fba20-->
[Piège d'échantillonnage et vérification]{.kicker}

<!--en:70c6bb89-->
Comparaison de $10^6$ tirages par inversion $R = \sqrt{U}$ avec des fléchettes 2D tirées par rejet et avec le raccourci naïf $R = U$ :

<!--en:d8ec70e6-->
**Distorsion géométrique de $R = U$ :** poser $R = U$ répartit uniformément les distances radiales sur $[0, 1]$, plaçant $50\%$ des fléchettes dans $r < 0.5$ au lieu de $25\%$ et sous-estimant le rayon moyen ($0.500$ contre $0.667$).

<!--en:a62f8cb1-->
::: {.slide title="L'espérance : centre de masse d'une distribution"}

<!--en:b9dd6c54-->
[Moment d'ordre un et théorème de transfert]{.kicker}

<!--en:015272e4-->
- **Moyenne face à la médiane de la fléchette :** $\mathbb{E}[R] = \int_0^1 r(2r)\,dr = \frac{2}{3} \approx 0.667$, légèrement en deçà de la médiane $\sqrt{0.5} \approx 0.707$ car l'étalement de la queue gauche attire le centre de masse vers l'intérieur.

<!--en:93729bed-->
- **Théorème de transfert et existence :** toute fonction $g(X)$ se moyenne directement contre $p(x)$ sans calculer la loi $p_{g(X)}$, pourvu que $\int |g(x)|\,p(x)\,dx < \infty$.

<!--en:ce7fc577-->
::: {.slide title="La linéarité de l'espérance ne requiert aucune indépendance"}

<!--en:f337c0f6-->
[Algèbre de l'espérance]{.kicker}

<!--en:617a9e42-->
**Proposition (linéarité de l'espérance) :** pour toutes variables aléatoires $X, Y$ d'espérance finie et toutes constantes $c, d \in \mathbb{R}$,

<!--en:f89e5627-->
- **Démonstration de l'additivité :** pondérer $x_i + y_j$ par la loi conjointe $p_{ij} = P(X=x_i, Y=y_j)$ et marginaliser séparément chaque somme donne
  $$\sum_{i,j} (x_i + y_j)p_{ij} = \sum_i x_i \underbrace{\sum_j p_{ij}}_{p_X(x_i)} + \sum_j y_j \underbrace{\sum_i p_{ij}}_{p_Y(y_j)}$$

<!--en:c1415628-->
- **Importance en apprentissage profond :**
  - $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$ reste vraie **même lorsque $X$ et $Y$ sont fortement dépendantes**.
  - L'espérance de la perte moyenne sur un mini-lot corrélé ou une séquence de jetons coïncide toujours avec la moyenne des pertes attendues individuelles.

<!--en:46148c86-->
::: {.slide title="Variance et écart-type"}

<!--en:8269df49-->
[Moment centré d'ordre deux]{.kicker}

<!--en:700c48d8-->
- **Transformation affine :** une translation de $d$ laisse la dispersion inchangée, tandis qu'un facteur d'échelle $c$ multiplie la variance par son carré ($\mathrm{Var}(cX + d) = c^2\,\mathrm{Var}(X)$ et $\sigma_{cX + d} = |c|\,\sigma_X$).

<!--en:c086bfda-->
- **Valeurs de référence :** le rayon $R$ de la fléchette vérifie $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/2 - 4/9 = 1/18$ ($\sigma_R \approx 0.236$) ; la loi uniforme $U(0, 1)$ vérifie $\mathrm{Var}(U) = 1/3 - 1/4 = 1/12$.

<!--en:644c7896-->
::: {.slide title="Inégalité de Markov : borner les queues à l'aide de la seule moyenne"}

<!--en:4fdee0af-->
[L'ancêtre de toutes les bornes de concentration]{.kicker}

<!--en:51a57a8b-->
- **Démonstration en une ligne :** comme $X \ge t\,\mathbf{1}_{X \ge t}$ est vérifiée point par point pour toute issue $X \ge 0$, le passage à l'espérance donne $\mathbb{E}[X] \ge t\,P(X \ge t)$.

<!--en:51b99297-->
- **Règle pratique et filiation :** au plus $10\%$ d'une population positive ou nulle peut excéder $10\times$ sa moyenne ; appliquer Markov à $(X-\mu)^2$ donne Tchebychev, et à $e^{\lambda X}$ donne Chernoff et Hoeffding.

<!--en:3455cb52-->
::: {.slide title="Inégalité de Tchebychev et optimalité de l'exemple à trois atomes"}

<!--en:8a5d2a6b-->
[Borne bilatérale par la variance]{.kicker}

<!--en:996deb64-->
- **Proposition (inégalité de Tchebychev) :** pour toute variable $X$ de variance finie $\sigma_X^2 > 0$ et tout $\alpha > 0$,
  $$P\bigl(|X - \mu_X| \ge \alpha\sigma_X\bigr) \le \frac{1}{\alpha^2}$$

<!--en:425ccea2-->
- **Démonstration :** on applique l'inégalité de Markov à la variable positive ou nulle $Z = (X - \mu_X)^2$ (d'espérance $\sigma_X^2$) au seuil $t = \alpha^2\sigma_X^2$.

<!--en:9b9cf5a2-->
- **Pourquoi $1/\alpha^2$ est indépassable :** une loi à trois atomes situés en $a - 2, a, a + 2$ de probabilités $q, 1-2q, q$ vérifie $\sigma_X = 2\sqrt{2q}$. Choisir $q = \frac{1}{2\alpha^2}$ place exactement les atomes extérieurs en $\alpha\sigma_X = 2$, atteignant l'égalité $P(|X - a| \ge \alpha\sigma_X) = 2q = 1/\alpha^2$.

<!--en:e5bdbc43-->
::: {.slide title="Queues du pire cas face aux queues usuelles"}

<!--en:9428249a-->
[Tchebychev face aux distributions régulières]{.kicker}

<!--en:14c0f8d1-->
L'inégalité de Tchebychev doit couvrir la distribution du pire cas qui concentre toute sa masse de queue pile au seuil $\pm \alpha\sigma$. Les lois régulières décroissent bien plus rapidement :

<!--en:bb5bbe6d-->
| Distance à la moyenne $|X - \mu|$ | Borne de Tchebychev ($1/\alpha^2$) | Rayon de la fléchette $R$ ($p(r)=2r$) | Loi gaussienne $\mathcal{N}(\mu, \sigma^2)$ |

<!--en:cf42b50a-->
| $\ge 3\sigma$ ($\alpha = 3$) | $11.1\%$ | $0.0\%$ (hors de $[0,1]$) | $0.27\%$ |

<!--en:91d272de-->
**Intérêt des bornes universelles :** même si $1/\alpha^2$ est lâche pour une gaussienne isolée, l'appliquer à une moyenne empirique $\bar{X}_n$ (de variance $\sigma^2/n$) suffit à démontrer la loi faible des grands nombres pour *toute* distribution de variance finie.

<!--en:de1f58d9-->
::: {.slide title="Queues lourdes et loi de Cauchy"}

<!--en:c273b1d7-->
[Quand les moments cessent d'exister]{.kicker}

<!--en:221a93f8-->
- **Moment d'ordre deux infini ($\mathbb{E}[X^2] = \infty$) :** comme la queue décroît algébriquement en $1/(\pi x^2)$, l'intégrale $\int_{-L}^L x^2 p(x)\,dx = \frac{2}{\pi}(L - \arctan L) \to \infty$.

<!--en:91dcc427-->
- **Espérance non définie ($\mathbb{E}[|X|] = \infty$) :** puisque $\int_{-L}^L |x|\,p(x)\,dx = \frac{1}{\pi}\log(1+L^2) \to \infty$, des bornes asymétriques $[-L, 2L]$ déplacent $\int x\,p(x)\,dx \to \frac{\log 2}{\pi} \approx 0.221$.

<!--en:d1d0b38f-->
::: {.slide title="Quand la prise de moyenne échoue : tirages gaussiens face aux tirages de Cauchy"}

<!--en:f53a25b4-->
[Échec de la loi des grands nombres]{.kicker}

<!--en:e545dc7a-->
- **Sauts catastrophiques :** lorsque $n$ croît jusqu'à $10^5$, la moyenne cumulée gaussienne converge régulièrement vers $0$ à la vitesse $1/\sqrt{n}$, tandis que la moyenne cumulée de Cauchy subit de brusques sauts en $O(1)$ dès qu'advient un tirage extrême dans la queue.

<!--en:f8cf5308-->
- **Invariance d'échelle des moyennes de Cauchy :** la moyenne de $n$ tirages de Cauchy standard indépendants suit *exactement la même loi* qu'un tirage unique ($P(|\bar{X}_{1000}| > 1) = 0.50$, identique à $P(|X_1| > 1) = 0.50$).

<!--en:f6f22062-->
- **Conséquence en apprentissage profond :** lorsque le bruit des gradients de la SGD par mini-lots présente des queues lourdes en loi de puissance ($P(|X| > t) \sim t^{-\alpha}$ avec $\alpha < 2$), le moyennage naïf échoue et l'écrêtage du gradient devient indispensable.

<!--en:d3b10bd0-->
::: {.slide title="Vérification des acquis : densités, quantiles et bornes de queue"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:294413a6-->
Trois calculs fondamentaux pour mettre son intuition à l'épreuve sur cette section :

<!--en:f8ca750e-->
1. **Échantillonneur en loi de puissance et écrêtage :** soit $p(x) = 1/x^2$ pour $x \ge 1$ ($0$ sinon). Quelles sont sa fonction de répartition $F(x)$, son échantillonneur par inversion $X = F^{-1}(U)$ et son espérance $\mathbb{E}[X]$ ?

<!--en:95f93e65-->
2. **Variance affine et Tchebychev :** si $\mathrm{Var}(X) = 2$, que vaut $\mathrm{Var}(3X - 7)$ ? Pour toute variable aléatoire vérifiant $\sigma_X > 0$, quelle est la probabilité maximale possible que $|X - \mu_X| \ge 4\sigma_X$ ?

<!--en:1e52ac85-->
3. **Initialisation de He et gaussienne rectifiée :** pour une sortie ReLU $Y = \max(0, X)$ avec $X \sim \mathcal{N}(0, 1)$, exploiter la symétrie ($X^2 = Y^2 + \min(0, X)^2$) pour déterminer $\mathbb{E}[Y^2]$. Pourquoi l'initialisation de He multiplie-t-elle la variance des poids par $2$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:caf5621d-->
1. $F(x) = \int_1^x t^{-2}\,dt = 1 - 1/x$ pour $x \ge 1$. Résoudre $1 - 1/x = U$ fournit l'échantillonneur **$X = 1/(1 - U)$** (médiane $= 2$). Son espérance vaut $\int_1^\infty x(1/x^2)\,dx = [\log x]_1^\infty = \boldsymbol{\infty}$ (l'écrêtage au seuil $c$ donne une espérance finie $1 + \log c$).

<!--en:656b584f-->
2. $\mathrm{Var}(3X - 7) = 3^2 \mathrm{Var}(X) = \mathbf{18}$ (la translation s'élimine, l'échelle s'élève au carré). Par Tchebychev, $P(|X - \mu_X| \ge 4\sigma_X) \le 1/4^2 = \mathbf{1/16 = 6.25\%}$.

<!--en:2f250402-->
3. Comme $\mathbb{E}[X^2] = 1$ et que $Y^2$ suit la même loi que $\min(0, X)^2$ avec $Y \cdot \min(0, X) = 0$, on obtient $2\mathbb{E}[Y^2] = 1 \implies \boldsymbol{\mathbb{E}[Y^2] = 1/2}$. L'initialisation de He multiplie la variance des poids par $2$ afin de rétablir un moment d'ordre deux unitaire des activations d'une couche à la suivante.

<!--en:a0938641-->
::: {.slide title="Résumé : variables aléatoires, moments et queues"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:b4bb6742-->
| Concept | Définition ou règle mathématique | Référence de la fléchette ($R$ sur le disque unité) | Rôle en apprentissage profond |

<!--en:4714054b-->
| **Densité de probabilité $p(x)$** | $P(a < X \le b) = \int_a^b p(x)\,dx$, $p \ge 0$, $\int p = 1$ | $p(r) = 2r$ sur $[0, 1]$ ($P(R = r) = 0$) | Représentations continues, poids et bruit |

<!--en:591d6529-->
| **Fonction de répartition et dérivée** | $F(x) = P(X \le x) = \int_{-\infty}^x p(t)\,dt$, $F'(x) = p(x)$ | $F(r) = r^2$, $P(R > 0.5) = 1 - 0.5^2 = 0.75$ | Unifie cas continu, discret et mixte (ReLU) |

<!--en:a8bfa667-->
| **Échantillonneur par inversion** | $X = F^{-1}(U)$ pour $U \sim \mathrm{Unif}(0, 1)$ suit $F$ | $R = \sqrt{U}$ (médiane $F^{-1}(0.5) \approx 0.707$) | Tirage selon toute loi 1D et calibration |

<!--en:511f91d9-->
| **Espérance et linéarité** | $\mathbb{E}[g(X)] = \int g(x)p(x)\,dx$ ; $\mathbb{E}[X+Y] = \mathbb{E}[X]+\mathbb{E}[Y]$ | $\mathbb{E}[R] = \int_0^1 2r^2\,dr = 2/3 \approx 0.667$ | Risque empirique sans biais et gradients SGD |

<!--en:579e8d8c-->
| **Variance et changement d'échelle** | $\mathrm{Var}(X) = \mathbb{E}[X^2] - \mu^2$ ; $\mathrm{Var}(cX+d) = c^2\mathrm{Var}(X)$ | $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/18$ | Contrôle d'échelle des activations et normalisation |

<!--en:2a4eacc5-->
| **Bornes de Markov et Tchebychev** | $P(X \ge t) \le \mathbb{E}[X]/t$ ; $P(\|X-\mu\| \ge \alpha\sigma) \le 1/\alpha^2$ | Queue exacte à $2\sigma$ : $3.8\% \le 25\%$ | Garanties de queue et convergence sans hypothèse de loi |

<!--en:82b9d9ab-->
| **Queues lourdes (Cauchy)** | Décroissance algébrique $p(x) \sim x^{-(\alpha+1)}$ ($\mathbb{E}[\|X\|^k] = \infty, k \ge \alpha$) | Cauchy ($\alpha=1$) : ni moyenne ni variance, $\bar{X}_n \stackrel{d}{=} X_1$ | Écrêtage du gradient sous bruit SGD à queue lourde |
