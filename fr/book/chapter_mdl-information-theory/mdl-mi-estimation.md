<!--en:b9c1626a-->
# Estimation de l'information mutuelle

<!--en:0ace983f-->
Toutes les valeurs d'information mutuelle que nous avons calculées jusqu'ici provenaient d'une densité conjointe analytique. En pratique, les données ne sont jamais livrées avec leur densité. Nous disposons seulement d'une collection de paires, telles que des phrases prononcées accompagnées de leur transcription ou des requêtes de recherche associées aux documents qui y ont répondu, et à partir de ces seuls échantillons nous souhaitons quantifier ce qu'un élément d'une paire révèle sur l'autre. L'apprentissage de représentations pousse cette démarche un cran plus loin : il entraîne des modèles à maximiser cette information partagée, faisant de l'estimation elle-même un objectif d'entraînement.

<!--en:a1a90e6b-->
Une perte contrastive familière rend la difficulté concrète. Des systèmes tels que SimCLR et CLIP s'entraînent sur des *vues* appariées d'un même exemple, comme deux recadrages aléatoires d'une photographie ou une image associée à sa légende. Étant donné une vue, le modèle apprend à identifier son véritable partenaire parmi un lot de candidats, disons $128$, en minimisant une perte d'entropie croisée connue sous le nom de perte InfoNCE. De nombreux articles retranchent cette perte de $\ln 128 = 4.85$ et présentent la différence comme l'information mutuelle entre les deux vues. Or cette différence ne peut jamais dépasser $4.85$ nats, quelle que soit la quantité réelle d'information partagée par les vues : un modèle qui désigne à coup sûr le bon partenaire a seulement prouvé qu'il sait départager $128$ candidats. Puisque nous entraînons des modèles sur de telles grandeurs tout en les interprétant comme des mesures, il nous faut distinguer une véritable mesure d'un minorant, et séparer l'écart intrinsèque d'une borne de l'erreur d'approximation d'un modèle appris.

<!--en:6779c040-->
Il existe deux grandes façons d'estimer l'information mutuelle à partir d'échantillons. L'approche directe compte les échantillons, soit dans les classes d'un histogramme, soit dans des voisinages des plus proches voisins ; elle fonctionne bien pour de faibles quantités d'information entre variables de basse dimension, mais s'effondre pour des vecteurs. La seconde approche remplace les densités inconnues par un modèle appris agencé de sorte que l'espérance obtenue soit un minorant de $I(X; Y)$, puis maximise cette borne. Deux résultats structurent l'ensemble de cette section : la limite fondamentale de ce qu'un estimateur peut garantir sans hypothèse sur la loi (:numref:`subsec_mdl-mi-distribution-free`), et la borne variationnelle sous-jacente à la perte InfoNCE assortie de son plafond logarithmique (:numref:`sec_mdl-infonce`).

<!--en:c6e8ed9c-->
## Un couple à information connue

<!--en:4c163f0c-->
Pour juger équitablement un estimateur, il nous faut un cas de référence dont nous connaissons déjà l'information mutuelle exacte. Tout au long de cette section, nous utilisons le couple gaussien bivarié standard de la :numref:`subsec_mdl-mi-gaussian` de corrélation $\rho$, qui partage

<!--en:e6dcafb0-->
nats : $0.83$ nat pour $\rho = 0.9$ et $1.96$ nat pour $\rho = 0.99$. Tous les logarithmes de cette section sont népériens.

<!--en:77ddf4be-->
Les bornes variationnelles que nous allons établir reposent sur l'*information mutuelle ponctuelle* (:numref:`subsec_mdl-pmi`), $\textrm{pmi}(x, y) = \log \frac{p(x, y)}{p(x)\,p(y)}$, qui mesure à quel point une paire particulière $(x, y)$ est plus probable sous la loi conjointe que sous l'hypothèse d'indépendance. Pour notre couple gaussien standard, l'information mutuelle ponctuelle est une simple fonction quadratique :

<!--en:8d2cdde1-->
Deux identités découlent immédiatement de cette définition. Premièrement, la moyenne de $\textrm{pmi}(x, y)$ sur des paires tirées selon la loi conjointe vaut $I(X; Y)$. Deuxièmement, la moyenne de son exponentielle $e^{\textrm{pmi}(x, y)}$ sur des tirages *indépendants* de $x$ et de $y$ vaut $1$, puisque l'intégrale de $p(x)\,p(y)\,e^{\textrm{pmi}(x, y)} = p(x, y)$ vaut $1$. Vérifions ces deux identités sur des échantillons. Pour la seconde, nous brisons la dépendance en associant chaque $x$ au $y$ de l'échantillon suivant dans le tableau. Nous appelons ces couples des *paires dépareillées* ; chacune constitue un tirage indépendant selon $P_X \otimes P_Y$, et nous réutiliserons cette astuce élémentaire chaque fois qu'une borne exigera des paires indépendantes.

<!--en:c80783c2-->
Les deux moyennes empiriques coïncident avec leurs valeurs théoriques à environ $0.01$ près. Toutes les bornes variationnelles de cette section s'appuient sur ces deux identités, et c'est la seconde qui causera la quasi-totalité de nos difficultés statistiques. En $\rho = 0.9$, $e^{\textrm{pmi}}$ se comporte bien : sa variance sur des paires indépendantes vaut $e^{2I} - 1$ (exercice :exref:`ex_mdl-mi-estimation-heavy-tails`), soit seulement $4.3$ ici. En $I = 6$, en revanche, cette variance explose à $160{,}000$, laissant la même moyenne sur $200{,}000$ échantillons entachée d'une incertitude d'environ $0.9$.

<!--en:aa1c96a6-->
## Estimation non paramétrique

<!--en:111673c8-->
La manière la plus directe d'estimer une distribution de probabilité à partir de données consiste à compter combien d'échantillons tombent dans chaque région de l'espace. Le choix de conception essentiel porte sur la définition de ces régions. Nous commençons par le choix le plus simple : une grille fixe.

<!--en:0ffd3d7a-->
### Histogrammes

<!--en:77f76b15-->
L'estimateur par histogramme partitionne l'étendue de chaque variable en $b$ intervalles de largeur égale, compte combien d'échantillons tombent dans chacune des $b \times b$ cellules, puis injecte les fréquences empiriques obtenues dans la formule discrète de l'information mutuelle. Malgré sa simplicité, cet estimateur souffre de deux biais concurrents qui agissent en sens opposés.

<!--en:ef3cbfa1-->
Le premier biais tire l'estimation *vers le bas*. Remplacer une valeur continue par l'indice de sa classe revient à appliquer une fonction déterministe à $X$ ; or, d'après l'inégalité de traitement des données (:numref:`subsec_mdl-dpi`), toute fonction de $X$ partage au plus autant d'information avec $Y$ que $X$ lui-même. La mise en classes ne peut donc que détruire de l'information, et la perte est sévère dès que la dépendance est plus étroite qu'une classe. En $\rho = 0.99$, par exemple, l'écart-type conditionnel de $y$ sachant $x$ vaut $\sqrt{1 - \rho^2} = 0.14$. Découper un échantillon qui s'étend environ sur $[-4.5, 4.5]$ en $10$ classes produit des cellules de largeur $0.9$, plus de six fois supérieure à la dispersion conditionnelle.

<!--en:f061c66c-->
Le second biais tire l'estimation *vers le haut*. L'estimation par substitution est la divergence KL entre la table conjointe empirique et le produit de ses marginales en ligne et en colonne. Elle est donc toujours positive, et ne s'annule que si la table se factorise exactement. Même lorsque $X$ et $Y$ sont totalement indépendantes, les fluctuations aléatoires d'échantillonnage empêchent une factorisation exacte, de sorte que le bruit se fait passer pour une dépendance. Moins chaque cellule contient d'échantillons, plus ce biais par excès s'aggrave.

<!--en:4f6eff78-->
À ces deux erreurs s'ajoute un plafond strict. L'estimation d'un histogramme ne peut dépasser l'entropie de la version discrétisée de $X$, et $b$ classes portent au plus $\log b$ nats : tout juste $2.30$ nats pour dix classes, quelle que soit l'intensité du lien entre $X$ et $Y$. Nous retrouverons une variante de ce plafond dans chacun des estimateurs de cette section : aucune méthode ne peut annoncer plus d'information que le logarithme du nombre d'états qu'elle est capable de distinguer.

<!--en:d168df66-->
Implémentons cet estimateur sous le nom `binned_mi` et testons-le sur $200{,}000$ échantillons issus de quatre lois pour $b = 10$, $40$ et $160$ : un couple indépendant, le couple gaussien en $\rho = 0.9$ et en $\rho = 0.99$, et le couple parabolique $Y = X^2 + 0.3\,\epsilon$ de la :numref:`sec_mdl-mi-nonlinear-correlation`, dont la corrélation linéaire est nulle mais qui partage $1.141$ nat.

<!--en:f1c6851c-->
Les deux biais apparaissent nettement dans le tableau. Pour $b = 10$, tous les couples dépendants sont sous-estimés : environ $0.6$ au lieu de $0.83$ nat en $\rho = 0.9$, et seulement la moitié environ de la vraie valeur en $\rho = 0.99$ ainsi que pour la parabole. Pour $b = 160$, le couple indépendant se voit créditer de quelques centièmes de nat, et le couple en $\rho = 0.9$ dépasse effectivement sa vraie valeur, ce qu'un découpage trop grossier ne pourrait jamais provoquer à lui seul. En $\rho = 0.99$ avec $b = 160$, l'estimation tombe à environ $0.01$ de la vérité, mais uniquement grâce à une compensation fortuite d'erreurs de signes opposés ; la ligne située juste au-dessus montre la même grille en train de surestimer. Lorsque la vraie valeur est inconnue, rien dans ce tableau ne nous indique à quelle colonne nous fier.

<!--en:5b2eec4f-->
Une troisième faiblesse tient à la sensibilité aux coordonnées. Appliquer une transformation inversible à l'une ou l'autre des variables laisse l'information mutuelle inchangée (:numref:`sec_mdl-mi-nonlinear-correlation`), mais déforme une grille à pas fixe. Supposons que nous remplacions $x$ par $x^3$ dans le couple gaussien en $\rho = 0.9$. Le maximum de $200{,}000$ tirages d'une loi normale centrée réduite se situe vers $\pm 4.5$, de sorte que $x^3$ s'étend environ sur $\pm 90$. Chacune des $40$ classes de largeur égale mesure alors environ $4.5$, ce qui entasse près de neuf échantillons sur dix dans les deux ou trois classes proches de zéro. Un remède élégant consiste à discrétiser les *rangs*, c'est-à-dire la position de chaque valeur dans l'échantillon trié. Toute application strictement croissante conserve les rangs, et chaque classe de rangs contient automatiquement le même nombre d'échantillons.

<!--en:e15191d0-->
Bien que la vraie information mutuelle demeure égale à $0.830$ nat, élever $x$ au cube fait chuter la corrélation linéaire de $0.90$ à environ $0.7$ et ampute l'estimation brute par histogramme pour la ramener entre $0.3$ et $0.5$ nat (la valeur exacte dépendant des quelques tirages extrêmes qui fixent l'étendue des classes). La mise en classes par rangs, au contraire, fournit exactement la même estimation pour $x$ et pour $x^3$, chiffre pour chiffre, et reste à moins de $0.02$ nat de la vérité.

<!--en:34cd3a71-->
Les rangs règlent le problème des coordonnées, mais rien ne peut sauver les histogrammes en grande dimension. Un couple de vecteurs de dimension cinq exige une grille de dimension dix ; placer ne serait-ce que dix classes le long de chaque axe crée $10^{10}$ cellules, dont la quasi-totalité restera vide pour toute taille d'échantillon réaliste. Pour traiter des vecteurs, un estimateur doit laisser les données fixer elles-mêmes la résolution, en employant de petites régions là où les échantillons sont denses et de plus vastes là où ils sont clairsemés.

<!--en:c4a1534a-->
### L'estimateur KSG

<!--en:8408982f-->
L'estimateur proposé par :citet:`Kraskov.Stogbauer.Grassberger.2004`, connu sous le nom de KSG, remplace les cellules fixes d'un histogramme par des voisinages adaptatifs des plus proches voisins autour de chaque point de données. C'est l'outil non paramétrique de référence pour les couples de variables de faible dimension. (Cette sous-section et la suivante peuvent être omises en première lecture.)

<!--en:1c50fbb2-->
KSG mesure les distances à l'aide du plus grand écart sur les coordonnées (la distance de Tchebychev, ou distance $\ell_\infty$), de sorte qu'une boule de rayon $r$ est un carré en dimension deux et un hypercube en dimension supérieure. Autour de chaque point d'échantillon $i$, nous traçons la plus petite boîte de l'espace conjoint $(x, y)$ qui atteint son $m$-ième plus proche voisin, et notons $r_i$ la demi-largeur de cette boîte. Par construction, cette boîte renferme une fraction $m/n$ des $n$ échantillons, fournissant une estimation locale de la masse de probabilité conjointe au voisinage de $(x_i, y_i)$.

<!--en:2b1e5db2-->
Ensuite, nous mesurons les deux probabilités marginales exactement à la même échelle $r_i$. Soit $n_x^{(i)}$ le nombre d'autres échantillons tombant strictement à l'intérieur de la bande verticale $|x - x_i| < r_i$, et soit $n_y^{(i)}$ le nombre de ceux qui tombent strictement à l'intérieur de la bande horizontale $|y - y_i| < r_i$. Le partage de la même demi-largeur $r_i$ est ce qui permet à des comptages bruts de tenir lieu de densités de probabilité : si les densités sont à peu près constantes sur la boîte, celle-ci contient une masse de probabilité d'environ $p(x_i, y_i)\,(2r_i)^2$, tandis que les deux bandes contiennent environ $p(x_i)\,2r_i$ et $p(y_i)\,2r_i$. Lorsque nous divisons la fraction de la boîte par le produit des fractions des deux bandes, les facteurs géométriques $2r_i$ se simplifient. Le passage au logarithme fournit alors une estimation locale de l'information mutuelle ponctuelle calculée uniquement par comptage. La :numref:`fig_mdl-ksg-box` illustre ces trois comptages en un point donné.

<!--en:f3bf2455-->
![Le comptage KSG en un point d'échantillon $i$ (l'étoile), pour $m = 3$. La boîte de demi-largeur $r_i$ atteint le troisième plus proche voisin dans le plan conjoint (l'anneau situé sur son bord gauche, qui appartient à la bande horizontale et ne compte que dans $n_y^{(i)}$), tandis que deux voisins se trouvent strictement à l'intérieur. La bande verticale de même demi-largeur contient $n_x^{(i)}$ autres échantillons et la bande horizontale en contient $n_y^{(i)}$ (les points bleus et verts n'appartiennent qu'à une seule bande). Chaque terme de l'estimateur vaut approximativement $\log\frac{m/n}{(n_x/n)(n_y/n)}$, soit une information mutuelle ponctuelle évaluée par comptage.](../img/mdl-it-ksg-box.svg)

<!--en:2c7c3f99-->
Faire la moyenne de ces log-rapports locaux sur l'ensemble des $n$ points permet d'estimer $I(X; Y)$, moyennant une correction à taille d'échantillon finie. Prendre le logarithme d'un petit effectif donne en effet un estimateur biaisé d'une log-probabilité : pour la boîte atteignant le $m$-ième parmi $n - 1$ voisins, l'espérance du logarithme de la masse de probabilité vaut $\mathbb{E}[\log p] = \psi(m) - \psi(n)$ plutôt que $\log(m/n)$, où $\psi = (\log \Gamma)'$ désigne la fonction digamma (nous omettons la démonstration). Remplacer les logarithmes par $\psi$ conduit à l'estimateur KSG :

<!--en:9cf5b418-->
Comme $\psi(j) \approx \log j$ pour $j$ grand, chaque terme de la somme vaut approximativement $\log\frac{m\,n}{n_x^{(i)}\, n_y^{(i)}}$, retrouvant ainsi le log-rapport local entre la fraction de la boîte et le produit des fractions des bandes. Le décalage $+1$ dans les termes de bandes les aligne sur la boîte : $\psi(m)$ correspond à une boîte dont la frontière passe par son $m$-ième voisin, de sorte qu'une bande contenant $n_x^{(i)}$ points strictement à l'intérieur est traitée comme si sa frontière passait par le $(n_x^{(i)} + 1)$-ième point. Les deux comptages en bande utilisent des inégalités strictes et excluent le point $i$ lui-même, si bien qu'un voisin situé pile sur le bord d'une bande n'est pas comptabilisé. Comme chaque rayon $r_i$ s'adapte automatiquement à la densité locale de l'échantillon, il n'y a ni largeur de classe ni largeur de fenêtre de noyau à régler.

<!--en:01189a36-->
Nous pouvons calculer simultanément tous les effectifs de voisins à partir des matrices $n \times n$ des distances de Tchebychev en $x$ et en $y$ au moyen de `cdist`, en prenant leur maximum élément par élément pour obtenir la distance conjointe.

<!--en:8cec3862-->
Comme chaque terme de l':eqref:`eq_mdl-ksg` ne dépend que de comptages de voisins, le simple fait de compter impose un plafond strict à la valeur que KSG peut renvoyer.

<!--en:33689d70-->
**Proposition (plafond de taille d'échantillon de KSG).** *Pour tout échantillon de $n$ points dans lequel deux distances conjointes issues d'un même point ne sont jamais égales,*

<!--en:fbaff4ae-->
*avec égalité lorsque $Y = X$.*

<!--en:3d497165-->
**Démonstration.** En l'absence d'ex æquo sur les distances, exactement $m - 1$ échantillons sont strictement plus proches du point $i$ que son $m$-ième voisin. Comme la distance de Tchebychev conjointe est le maximum des deux distances sur les coordonnées, chacun de ces $m - 1$ points vérifie à la fois $|x_j - x_i| < r_i$ et $|y_j - y_i| < r_i$, et appartient donc aux deux bandes : $n_x^{(i)} \geq m - 1$ et $n_y^{(i)} \geq m - 1$. La fonction $\psi$ étant strictement croissante, chaque terme de la somme vaut au plus $\psi(m) + \psi(n) - 2\psi(m) = \psi(n) - \psi(m)$. Lorsque $Y = X$, les distances conjointe et marginales coïncident, de sorte que les deux bandes ne contiennent que les $m - 1$ points strictement intérieurs à la boîte et que chaque terme atteint la borne. $\blacksquare$

<!--en:89f60418-->
Pour $n = 2{,}000$ et $m = 5$, ce plafond vaut $\psi(2000) - \psi(5) = 6.09$ nats, valeur proche de $\log(n/m) = 5.99$. Même pour $Y = X$ avec $X$ continue, cas où la vraie information mutuelle est infinie, KSG renvoie $6.1$ nats, et doubler la taille de l'échantillon ne relève ce plafond que d'environ $\log 2$. Nous retrouvons le plafond $\log b$ de l'histogramme, où des voisinages adaptatifs remplacent les classes : un estimateur fondé sur le comptage de voisins ne peut annoncer au plus que le logarithme du nombre de voisinages distincts qu'autorise l'échantillon, soit environ $n/m$.

<!--en:d60936b0-->
### KSG en grande dimension

<!--en:93054143-->
Malheureusement, en dimension plus élevée, KSG s'effondre bien avant d'atteindre son plafond de taille d'échantillon, et ce pour une raison géométrique. Considérons $d$ copies indépendantes de notre couple gaussien, chacune de corrélation $\rho = 0.9$, de sorte que $X$ et $Y$ sont des vecteurs de dimension $d$. Comme le log-rapport de densités se scinde en une somme de $d$ termes indépendants, l'information mutuelle s'additionne sur les coordonnées indépendantes, portant la vraie valeur à $d \times 0.83$ nats.

<!--en:cbeebe65-->
KSG suppose que les densités conjointe et marginales restent presque constantes sur chaque boîte de voisinage, hypothèse qui s'écroule lorsque la dimension croît. Avec $n = 2{,}000$ et $m = 5$, chaque boîte capture une fraction $m/n = 0.0025$ de l'échantillon. Si les points étaient répartis uniformément en dimension $2d$, une telle boîte couvrirait une fraction $(m/n)^{1/(2d)}$ de l'étendue des données le long de chaque axe : $0.05$ en $d = 1$, bondissant à $0.47$ en $d = 4$ et à $0.83$ en $d = 16$. Or la dépendance réside dans une mince bande autour de $y = \rho x$ : sachant $x$, chaque coordonnée de $y$ a pour écart-type $\sqrt{1 - \rho^2} = 0.44$, soit environ $0.07$ de l'étendue totale (d'environ $-3.3$ à $3.3$) de l'échantillon. Une boîte plusieurs fois plus large que cette bande dilue la dépendance exactement comme une classe d'histogramme trop grossière. Exécutons KSG sur $2{,}000$ échantillons pour $d = 1, 2, 4, 8, 16$, en relevant l'estimation et l'effectif moyen des bandes, ainsi que le cas $Y = X$ qui sature le plafond.

<!--en:ab61d4da-->
En dimensions un et deux, KSG reste à environ $0.1$ nat de la vérité. Dès $d = 4$, il retombe à environ $2.5$ nats pour une vraie valeur de $3.3$, soit près d'un nat en dessous. Au-delà, il plafonne : tant en $d = 8$ qu'en $d = 16$, KSG affiche un peu moins de $3$ nats alors même que la vraie information mutuelle double de $6.6$ à $13.3$. Notons que ce n'est pas le plafond de taille d'échantillon qui le bloque ici, puisque $3$ nats représente moins de la moitié du plafond de $6.1$ nats affiché pour $Y = X$.

<!--en:f70f0c6d-->
L'effectif moyen dans les bandes explique pourquoi l'estimation stagne. Chaque terme valant approximativement $\log\frac{m\,n}{n_x n_y}$, l'estimation ne peut progresser que si les bandes marginales se vident. Or leur effectif passe d'environ $70$ points en $d = 1$ à environ $31$ en $d = 4$, avant de se stabiliser vers $26$. Pour conserver en $d = 16$ des boîtes aussi locales qu'en $d = 1$, il faudrait $m/n = 0.05^{32}$, ce qui exigerait un échantillon d'environ $10^{42}$ points. La taille d'échantillon requise pour préserver des voisinages locaux croît exponentiellement avec la dimension.

<!--en:6409dd96-->
### Limites de l'estimation sans hypothèse sur la loi

<!--en:847d5a74-->
Peut-être un estimateur plus ingénieux permettrait-il de contourner ce goulot d'étranglement. Pour mettre cet espoir à l'épreuve, exigeons moins qu'une mesure exacte : un *minorant*. Plus précisément, nous cherchons une fonction $B$ de $n$ échantillons telle que $B \leq I(X; Y)$ avec probabilité au moins $0.95$ *pour toute loi* du couple $(X, Y)$. (N'importe quel niveau de confiance strictement supérieur à $1/2$ conviendrait tout aussi bien.) Des minorants sont également ce que recherche l'apprentissage de représentations, puisque nous voulons avoir l'assurance que deux vues partagent une grande quantité d'information.

<!--en:abefb29f-->
Le cas le plus simple possible dévoile déjà l'obstacle fondamental. Posons $Y = X$ pour une variable discrète $X$, de sorte que $I(X; Y) = H(X)$. Si un estimateur traite les symboles discrets comme de simples étiquettes arbitraires dépourvues de métrique ou d'ordre intrinsèques, il ne peut tirer parti de l'identité des symboles observés. Tout ce qu'il peut examiner, c'est le profil des répétitions : combien de valeurs distinctes sont apparues une fois, combien sont apparues deux fois, et ainsi de suite. Ce résumé s'appelle le *type* de l'échantillon, et nous supposons que $B$ n'en dépend qu'à travers lui. Quatre courtes étapes établissent la limite, la troisième accomplissant l'essentiel du travail :

<!--en:c712b58c-->
1. Soit $X$ uniforme sur $M$ symboles et tirons $n$ échantillons. Deux tirages donnés entrent en collision avec probabilité $1/M$, de sorte que, par la borne de l'union, la probabilité qu'*au moins* deux des $n(n-1)/2$ paires coïncident vaut au plus $n(n-1)/(2M)$.

<!--en:874ebf9a-->
1. Appliquons la garantie à $0.95$ à la loi uniforme sur $M = n^2$ symboles, dont l'entropie vaut $2 \log n$ : sur un échantillon tiré selon *cette* loi, $B \leq 2 \log n$ avec probabilité au moins $0.95$.

<!--en:f6b84371-->
1. D'après la première étape, un échantillon de taille $n$ tiré parmi $M = n^2$ symboles est composé de $n$ valeurs toutes distinctes avec une probabilité strictement supérieure à $\tfrac{1}{2}$. Comme deux événements dont la somme des probabilités dépasse $1$ ont nécessairement une intersection non vide, il existe au moins un échantillon sans répétition sur lequel $B \leq 2 \log n$.

<!--en:8dce8dad-->
1. Tous les échantillons formés de $n$ valeurs distinctes possèdent exactement le même type ; $B$ doit donc renvoyer la même valeur (au plus $2 \log n$) sur *tout* échantillon sans répétition, quelle que soit la loi qui l'a réellement engendré.

<!--en:a4b70352-->
Mettons maintenant cette borne à l'épreuve sur une loi uniforme portant sur $M = 2^{256}$ symboles, dont l'entropie vaut $256 \ln 2 = 177$ nats. Avec $n = 10^6$ échantillons, tous les tirages sont distincts avec probabilité au moins $1 - 4.3 \times 10^{-66}$, et sur un tel échantillon $B$ ne peut certifier au plus que $2 \log 10^6 = 27.6$ nats. Un million d'échantillons ne saurait garantir $177$ nats ; en réalité, il ne peut même pas en garantir $30$. L'exercice :exref:`ex_mdl-mutual-information-entropy-bounds-samples` affine la constante et demande combien d'échantillons seraient nécessaires.

<!--en:a2269804-->
:citet:`McAllester.Stratos.2020` ont démontré le théorème général sans restreindre l'estimateur à ne dépendre que du type de l'échantillon :

<!--en:ef794072-->
> **Théorème (McAllester-Stratos, énoncé informel).** Tout minorant sans hypothèse sur la loi de $I(X; Y)$ valable à niveau de confiance fixé à partir de $n$ échantillons est en $O(\log n)$.

<!--en:cf8b4c36-->
L'invariance de l'information mutuelle est à l'origine de cette barrière. Comme tout réétiquetage inversible de $X$ ou de $Y$ laisse $I(X; Y)$ inchangée (:numref:`sec_mdl-mi-nonlinear-correlation`), un estimateur qui ne pose aucune hypothèse sur les coordonnées doit se comporter de manière cohérente sous tout réétiquetage possible, ce qui ne lui laisse que le profil des répétitions à exploiter. Pour franchir la barrière en $O(\log n)$, un estimateur doit nécessairement supposer quelque chose sur les données. KSG suppose que les distances entre coordonnées ont un sens et que les densités sont régulières, fournissant une estimation dépourvue de garantie à échantillon fini. Les bornes variationnelles de la :numref:`sec_mdl-mi-variational-bounds` peuvent afficher des valeurs supérieures à $\log n$, et nous verrons à la :numref:`subsec_mdl-exact-critics` dans quelle mesure nous pouvons réellement nous y fier lorsque cela se produit.

<!--en:94492634-->
### Le débat sur la phase de compression

<!--en:b5fd2fab-->
Les deux limitations que nous venons de mettre en évidence, la dépendance aux coordonnées des histogrammes et le plafond logarithmique en la taille d'échantillon, éclairent un célèbre débat de l'apprentissage profond. :citet:`Shwartz-Ziv.Tishby.2017` ont entraîné un petit classifieur sur les $4{,}096$ motifs binaires de $12$ bits, discrétisé en classes les activations de chaque couche cachée $Z$ tout au long de l'entraînement, et tracé des estimations de $I(X; Z)$ et de $I(Y; Z)$ pour l'entrée $X$ et l'étiquette $Y$. Ils ont observé une brève phase d'*ajustement* durant laquelle les deux grandeurs croissaient, suivie d'une longue phase de *compression* où $I(X; Z)$ chutait tandis que $I(Y; Z)$ demeurait élevée, et ont avancé l'idée que cette compression explique pourquoi les réseaux profonds généralisent. Par la suite, :citet:`Saxe.Bansal.Dapello.ea.2018` ont montré que cette phase de compression apparaît avec des fonctions d'activation saturantes telles que $\tanh$, mais disparaît avec des activations ReLU, alors même que les réseaux ReLU généralisent tout aussi bien.

<!--en:4c37c980-->
Que mesurait donc réellement l'histogramme ? Dans un réseau déterministe, l'activation discrétisée $Z_{\textrm{bin}}$ est une fonction déterministe de l'entrée $X$. Par conséquent, $H(Z_{\textrm{bin}} \mid X) = 0$, et l'estimation par classes se simplifie en $I(X; Z_{\textrm{bin}}) = H(Z_{\textrm{bin}})$, c'est-à-dire tout simplement l'entropie des activations discrétisées. Cette quantité ne peut jamais dépasser le logarithme du nombre d'entrées, $\ln 4096 = 8.3$ nats, et elle diminue chaque fois que des entrées distinctes s'écrasent dans la même cellule d'histogramme, ce qui est exactement ce qui se produit lorsque l'entraînement pousse des unités saturantes $\tanh$ dans les deux classes extrêmes proches de $\pm 1$. La vraie information mutuelle $I(X; Z)$, quant à elle, ne bouge jamais : tant que des entrées distinctes produisent des activations distinctes, $I(X; Z) = H(X)$ sur un ensemble fini d'entrées, et pour des entrées continues $I(X; Z)$ est infinie (:numref:`subsec_mdl-mi-gaussian`). Les courbes tracées suivent la manière dont les activations se regroupent dans des classes fixes, propriété de l'estimateur plutôt que de la véritable information mutuelle du réseau (exercice :exref:`ex_mdl-mutual-information-compression-phase`).

<!--en:428685aa-->
## Minorants variationnels

<!--en:a3930210-->
Comme le comptage ne permet pas de mesurer une grande information mutuelle en dimension élevée, les méthodes variationnelles déplacent l'objectif. Plutôt que d'estimer directement les densités inconnues intervenant dans $\log\frac{p(x, y)}{p(x)\,p(y)}$, nous introduisons un modèle auxiliaire agencé de telle sorte que son score espéré soit garanti d'être un *minorant* de $I(X; Y)$, aussi imparfait que soit le modèle. Entraîner ce modèle à maximiser cette espérance resserre la borne sans jamais dépasser $I(X; Y)$. L'estimation devient ainsi un problème d'optimisation. Son résultat comporte deux sources d'erreur distinctes : l'erreur d'approximation du modèle auxiliaire, qui peut ne pas atteindre le modèle optimal, et l'erreur d'échantillonnage, puisque nous devons remplacer les espérances en population par des moyennes sur lots finis.

<!--en:7f574edb-->
Nous étudions successivement quatre bornes variationnelles, unifiées dans un même cadre par :citet:`Poole.Oord.Alemi.ea.2019`. La première fait appel à un décodeur normalisé (Barber-Agakov). Les deux suivantes utilisent une fonction de score non normalisée, conduisant à la borne de Donsker-Varadhan (DV) et à celle de Nguyen, Wainwright et Jordan (NWJ). La quatrième, InfoNCE, est suffisamment importante pour mériter sa propre section. Chacune des démonstrations repose sur un seul outil, l'inégalité de Gibbs (:numref:`sec_mdl-information_theory`) : une divergence KL est toujours positive.

<!--en:add03a2d-->
### La borne de Barber-Agakov

<!--en:1f196e36-->
La borne variationnelle la plus simple remplace la loi a posteriori inconnue $p(x \mid y)$ par un modèle calculable $q(x \mid y)$.

<!--en:b175d34a-->
**Proposition (borne de Barber-Agakov).** *Pour toute densité conditionnelle $q(x \mid y)$,*

<!--en:5e9dca84-->
*avec égalité si et seulement si $q(x \mid y) = p(x \mid y)$. Lorsque $X$ est continue, l'entropie différentielle $h(X)$ remplace $H(X)$.*

<!--en:70e5b252-->
**Démonstration.** En partant de $I(X; Y) = H(X) - H(X \mid Y)$, retranchons le membre de droite de l':eqref:`eq_mdl-ba_bound` :

<!--en:4442bf1c-->
L'inégalité découle de l'inégalité de Gibbs appliquée pour chaque $y$ puis moyennée sous $P_Y$. Il y a égalité si et seulement si la divergence KL s'annule pour tout $y$, c'est-à-dire $q(x \mid y) = p(x \mid y)$. $\blacksquare$

<!--en:19a47021-->
La borne de Barber-Agakov :cite:`Barber.Agakov.2003` offre une lecture issue de la théorie de l'information d'un couple encodeur-décodeur : si un décodeur $q(x \mid y)$ reconstruit $X$ à partir de $Y$ avec une faible entropie croisée, alors $X$ et $Y$ partagent nécessairement une grande quantité d'information. Sa limite pratique réside dans le terme $H(X)$, le plus souvent inconnu. Heureusement, $H(X)$ ne dépend pas de $q$, si bien que *maximiser* la borne par rapport à $q$ n'exige jamais de la connaître. Écrire $H(X) = -\mathbb{E}[\log p(x)]$ fournit l'écriture équivalente sous forme de rapport $I(X; Y) \geq \mathbb{E}\left[\log \left(q(x \mid y)/p(x)\right)\right]$, qui constituera l'étape clé de la démonstration de la borne InfoNCE.

<!--en:97f2d977-->
Tout au long de cette section, nous dirons qu'un modèle *certifie* la valeur de sa borne. Gardons à l'esprit que cette certification vaut à l'échelle des espérances en population ; une moyenne sur un lot fini ne fait qu'estimer la valeur certifiée et peut fluctuer au-dessus comme au-dessous d'elle.

<!--en:e4dd48ee-->
Un classifieur standard en fournit un cas particulier familier. Par symétrie de l'information mutuelle, nous pouvons échanger les rôles de $X$ et de $Y$ et considérer un classifieur $q(y \mid x)$ comme un décodeur de l'étiquette. Nous retrouvons ainsi le certificat de perte de la :numref:`subsec_mdl-loss-certificate` : pour $k$ classes équilibrées et une entropie croisée $L$ sur données mises de côté, $I(X; Y) \geq \log k - L$. Comme $L \geq 0$, un classifieur à $10$ classes ne peut jamais certifier plus de $\ln 10 = 2.30$ nats. InfoNCE revêtira exactement la même forme.

<!--en:d131eb52-->
Notre couple gaussien illustre tout ce qu'un décodeur mal spécifié peut perdre. Entraîner un prédicteur à l'aide de la seule erreur quadratique correspond à un décodeur gaussien de variance unité $q(x \mid y) = \mathcal{N}(x; a y, 1)$. Comme $h(X) = \tfrac{1}{2}\log(2\pi e)$, la borne de Barber-Agakov vaut $\tfrac{1}{2} - \tfrac{1}{2}\mathbb{E}[(X - aY)^2] = \tfrac{1}{2} - \tfrac{1}{2}(1 - 2a\rho + a^2)$, qui culmine en $a = \rho$ à la valeur $\rho^2/2$. En $\rho = 0.9$, ce décodeur ne certifie que $0.41$ nat sur la vraie valeur de $0.83$ et, aussi proche que $\rho$ soit de $1$, il ne peut jamais certifier plus de $\tfrac{1}{2}$ nat. L'information manquante est le prix payé pour avoir fixé la variance du décodeur à $1$ au lieu de l'adapter à la vraie variance conditionnelle $1 - \rho^2$ (exercice :exref:`ex_mdl-mutual-information-ba-gaussian-decoder`).

<!--en:fb24f022-->
### La borne de Donsker-Varadhan

<!--en:7abcc768-->
Notre deuxième borne lève simultanément les deux exigences de Barber-Agakov : elle ne requiert ni $H(X)$ ni densité normalisée $q$. Comme l'information mutuelle est la divergence KL de la loi conjointe vers le produit de ses marginales (:numref:`sec_mdl-mutual-information`), tout minorant de la divergence KL minore aussitôt $I(X; Y)$. La borne de Donsker-Varadhan y parvient au moyen d'une fonction de score arbitraire $T$, appelée *critique* (comme dans la :numref:`sec_mdl-f-gan-dual`), affranchie de toute contrainte de normalisation.

<!--en:84d548f5-->
**Proposition (borne de Donsker-Varadhan).** *Pour toutes lois $P$ et $Q$ et toute fonction $T$ telle que $\mathbb{E}_P[T]$ soit définie et $\mathbb{E}_Q[e^T] < \infty$,*

<!--en:b82e0765-->
*avec égalité si et seulement si $T = \log \frac{dP}{dQ} + c$ pour une certaine constante $c$. Lorsque $P \ll Q$ et que la divergence est finie, le supremum sur $T$ atteint $D_{\textrm{KL}}(P \| Q)$, fournissant la représentation de Donsker-Varadhan de la divergence KL* :cite:`Donsker.Varadhan.1983`.

<!--en:d0bcebbb-->
**Démonstration.** Si $P$ n'est pas absolument continue par rapport à $Q$, le membre de gauche est infini et l'inégalité est triviale. Sinon, repondérons $Q$ à l'aide du critique : définissons la *loi inclinée* $\tilde{Q}$ de densité $\tilde{q}(x) = q(x)\, e^{T(x)} / Z$, où $Z = \mathbb{E}_Q[e^T]$ est la constante de normalisation. Alors

<!--en:47a0418a-->
d'après l'inégalité de Gibbs. Il y a égalité si et seulement si $P = \tilde{Q}$, ce qui équivaut à $p/q = e^{T}/Z$, soit encore $T = \log(p/q) + \log Z$. $\blacksquare$

<!--en:3b8f10b6-->
L'écart de la borne vaut simplement $D_{\textrm{KL}}(P \| \tilde{Q})$, de sorte qu'un critique est précis exactement lorsque l'inclinaison exponentielle de $Q$ par $e^T$ restitue $P$. Remarquons également qu'ajouter une constante quelconque $c$ à $T$ se compense entre les deux termes. Poser $P = P_{X,Y}$ et $Q = P_X \otimes P_Y$ fournit un minorant de l'information mutuelle pour tout critique $T(x, y)$ :

<!--en:b36b5b54-->
dont le critique optimal est $\textrm{pmi}(x, y)$ à une constante additive arbitraire près. En pratique, nous estimons la première espérance en moyennant $T$ sur les paires observées et la seconde en moyennant $e^T$ sur les paires dépareillées du même mini-lot. Paramétrer $T$ par un réseau de neurones conduit à *MINE* (mutual information neural estimation) :cite:`Belghazi.Baratin.Rajeshwar.ea.2018`.

<!--en:76a55418-->
### La borne NWJ

<!--en:3434f65c-->
Bien que la borne de Donsker-Varadhan soit exacte en espérance, le logarithme placé devant $\mathbb{E}_Q[e^T]$ engendre un biais subtil sur des mini-lots. Comme la fonction $\log$ est concave, l'inégalité de Jensen implique que le logarithme d'une moyenne de lot est en moyenne inférieur au logarithme de la vraie espérance. Retrancher un nombre plus petit pousse donc en moyenne l'estimation sur lot $\overline{T} - \log \overline{e^T}$ *vers le haut*, propriété indésirable lorsqu'on cherche à estimer un minorant.

<!--en:0bf96af9-->
Nous pouvons éliminer ce logarithme grâce à l'inégalité élémentaire de tangente $\log z \leq z/e$, valable pour tout $z > 0$ avec égalité en $z = e$. En l'appliquant à $Z = \mathbb{E}_Q[e^T]$ dans l':eqref:`eq_mdl-dv_bound`, nous obtenons, pour tout critique $T$,

<!--en:29a65e98-->
C'est la *borne NWJ* :cite:`Nguyen.Wainwright.Jordan.2010`. Pour tout critique fixé $T$, la borne NWJ n'est jamais supérieure à celle de DV, et ne la rejoint que lorsque $Z = e$. Elle est exacte en $T^* = 1 + \textrm{pmi}$ : alors que DV est invariante par ajout d'une constante au critique, NWJ fige cette constante à $1$. Écrire $e^{-1}\, \mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ montre que NWJ n'est autre que la borne duale générale des f-divergences de la :numref:`sec_mdl-f-gan-dual` spécialisée à la divergence KL, $D_{\textrm{KL}}(P \| Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T-1}]$, établie alors à partir de la conjuguée convexe de $u \log u$. Pour la divergence KL, Donsker-Varadhan améliore strictement cette borne générale.

<!--en:4199ee47-->
Comme aucun logarithme n'englobe la seconde espérance, évaluer l':eqref:`eq_mdl-nwj_bound` sur un mini-lot fournit un estimateur *sans biais* du minorant. Sans biais ne veut toutefois pas dire fiable. Pour le critique optimal, $e^{T^*-1} = e^{\textrm{pmi}}$ est le rapport de densités $p(x,y)/(p(x)p(y))$. Son espérance sur des paires indépendantes vaut $1$, mais lorsque $X$ et $Y$ sont fortement dépendantes, cette espérance est dominée par une infime fraction de valeurs gigantesques mêlées à une multitude de valeurs proches de zéro. Tout lot qui passe à côté de ces pics rares sous-estime gravement le second terme et surestime par conséquent la borne. Nous quantifierons et mesurerons ce phénomène à la :numref:`subsec_mdl-exact-critics`.

<!--en:e42a6222-->
## InfoNCE

<!--en:3cf9d5d7-->
### La perte contrastive

<!--en:99929156-->
Comme le terme exponentiel $e^T$ des bornes DV et NWJ n'est pas normalisé, une seule paire extrême peut dominer tout un lot. InfoNCE évite cette instabilité en normalisant *à l'intérieur* du lot, forçant les candidats à rivaliser les uns avec les autres. Plus précisément, nous tirons une paire *positive* $(x, y^+) \sim P_{X,Y}$, en appelant $x$ l'*ancre*, accompagnée de $N - 1$ *négatifs* $y_2, \ldots, y_N$ tirés indépendamment selon la marginale $P_Y$. Nous évaluons l'ensemble des $N$ candidats à l'aide d'un critique $T(x, y)$ et faisons passer les scores dans un softmax afin de prédire quel candidat est le véritable partenaire. La *perte InfoNCE* :cite:`Oord.Li.Vinyals.2018` est l'entropie croisée correspondante :

<!--en:fedf1620-->
où l'espérance porte à la fois sur la paire positive et sur les $N - 1$ négatifs. L'estimation d'information mutuelle associée retranche cette perte de $\log N$ :

<!--en:7be06814-->
Certains articles écrivent le dénominateur sous forme d'une moyenne $\frac{1}{N}\sum_{j=1}^N e^{T(x, y_j)}$, auquel cas l'espérance du log-rapport est directement égale à $\hat{I}_{\textrm{NCE}}$. Conceptuellement, $\mathcal{L}_{\textrm{NCE}}$ n'est qu'une entropie croisée à $N$ classes dont les classes sont les autres exemples du lot plutôt que des étiquettes fixes. C'est l'objectif d'entraînement au cœur de CPC, SimCLR et CLIP :cite:`Oord.Li.Vinyals.2018,Chen.Kornblith.Norouzi.ea.2020,radford2021learning`, où $x$ et $y$ sont deux vues ou deux modalités d'un même exemple et où les autres exemples du lot jouent le rôle de négatifs.

<!--en:983c9e5c-->
![La tâche InfoNCE. À gauche : une ancre $x$ est évaluée par le critique face à son partenaire positif $y^+$, tiré conjointement avec elle, et à $N-1$ négatifs tirés indépendamment selon la marginale ; les rayons portent les scores $T(x, y_j)$. À droite : un softmax sur les $N$ scores doit identifier le positif. L'entropie croisée obtenue certifie $I(X;Y) \geq \log N - \mathcal{L}_{\textrm{NCE}}$, une borne qui ne peut jamais dépasser $\log N$.](../img/mdl-it-infonce-pos-neg.svg)

<!--en:24110e1d-->
La :numref:`fig_mdl-infonce-pos-neg` illustre ce dispositif. Dans le plus petit cas non trivial, $N = 2$, le modèle fait face à un unique négatif et la perte se ramène à l'entropie croisée binaire : distinguer le vrai partenaire d'un unique distracteur. Même un modèle parfait ne peut alors prouver qu'une seule chose, avoir choisi la bonne option sur deux, si bien que l'estimation est plafonnée à $\ln 2 = 0.69$ nat.

<!--en:897a201e-->
### La borne InfoNCE

<!--en:42b91ade-->
La proposition suivante confirme que minimiser la perte InfoNCE certifie un minorant de l'information mutuelle, et montre d'où provient le plafond en $\log N$ :cite:`Poole.Oord.Alemi.ea.2019`.

<!--en:14fcad0d-->
**Proposition (borne InfoNCE).** *Pour tout critique mesurable $T$ et tout entier $N \geq 1$,*

<!--en:9a253bce-->
*De plus, le membre de droite vaut au plus $\log N$.*

<!--en:39f46a17-->
**Démonstration.** Numérotons les candidats $y_1 = y^+, y_2, \ldots, y_N$ et regroupons-les en un unique sac aléatoire $V = (Y_1, \ldots, Y_N)$, où les négatifs $Y_{2:N}$ sont indépendants de $(X, Y_1)$. La stratégie consiste à remplacer $Y$ par le sac $V$, à construire une loi conditionnelle normalisée sur les sacs sachant $X$, puis à invoquer la borne de Barber-Agakov.

<!--en:c8aa1ae5-->
*Étape 1 : des négatifs indépendants n'ajoutent aucune information.* D'après la règle de chaînage pour l'information mutuelle (:numref:`sec_mdl-mutual-information`), $I(X; Y_1, Y_{2:N}) = I(X; Y_1) + I(X; Y_{2:N} \mid Y_1)$. Comme $Y_{2:N}$ est indépendant de $(X, Y_1)$, il demeure indépendant de $X$ sachant $Y_1$. Le second terme est donc égal à $0$, ce qui donne $I(X; V) = I(X; Y)$.

<!--en:74a797fb-->
*Étape 2 : le rapport softmax définit un modèle normalisé.* Voici le calcul clé. Définissons le score softmax rééchelonné

<!--en:13f02a28-->
qui prend ses valeurs dans $(0, N]$. Notons $p(v)$ la loi d'un sac formé de $N$ tirages indépendants selon $P_Y$, y compris le premier emplacement. Comme les $N$ entrées sont i.i.d., toute permutation laisse $p(v)$ invariante. Par conséquent, les $N$ rapports $e^{T(x, Y_i)} / \left(\frac{1}{N}\sum_j e^{T(x, Y_j)}\right)$ ont tous la même espérance sous $p(v)$, et pour tout $x$ fixé nous avons

<!--en:39e308f0-->
Ainsi, $q(v \mid x) = p(v)\, \gamma(x, v)$ définit bien une distribution de probabilité conditionnelle valide sur les sacs.

<!--en:0463ecd4-->
*Étape 3 : appliquer Barber-Agakov au sac.* Comme $Y_1$ a pour loi marginale $P_Y$ et est indépendant de $Y_{2:N}$, la loi marginale de $V$ est également $p(v)$. Appliquer l'écriture sous forme de rapport de l':eqref:`eq_mdl-ba_bound` au couple $(X, V)$ en échangeant les rôles des deux variables (par symétrie de $I$) donne

<!--en:e469f5b6-->
La dernière égalité tient au fait que $\log \gamma$ est égal à $\log N$ augmenté de la log-probabilité softmax attribuée au positif. Combiner ce résultat avec l'étape 1 établit la borne. Enfin, comme la probabilité softmax attribuée au positif ne peut excéder $1$, nous avons $\mathcal{L}_{\textrm{NCE}} \geq 0$, d'où il résulte que le membre de droite vaut au plus $\log N$. $\blacksquare$

<!--en:51344a5a-->
Intuitivement, identifier le véritable partenaire parmi $N$ candidats, même sans la moindre erreur, atteste au plus $\log N$ nats : l'information contenue dans un choix unique parmi $N$ possibilités. Aucun critique ne saurait extraire davantage d'information de cette tâche, tout comme un classifieur à $10$ classes ne pouvait jamais certifier plus de $\ln 10$ nats. Augmenter $N$ relève ce plafond, ce qui constitue l'une des motivations avancées en faveur des grands lots utilisés par les méthodes contrastives telles que CPC, SimCLR et CLIP. Ce n'est toutefois pas toute l'histoire : comme nous le verrons à la fin de la section, une borne plus serrée ne suffit pas à garantir une bonne représentation. La perte est minimisée par tout critique de la forme $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$, où $c(x)$ est une fonction arbitraire de la seule ancre (exercice :exref:`ex_mdl-mutual-information-optimal-critic`).

<!--en:094579b7-->
### Le plafond avec un critique exact

<!--en:8185c195-->
On pourrait naturellement s'attendre à ce qu'avec le critique exact $T = \textrm{pmi}$, $\hat{I}_{\textrm{NCE}}$ suive fidèlement la vraie valeur $I(X; Y)$ jusqu'à $\log N$ avant de plafonner net avec un angle vif. Substituer $T = \textrm{pmi}$ dans l':eqref:`eq_mdl-infonce_est` révèle un comportement plus progressif et plus instructif :

<!--en:c0c6758f-->
L'estimation est égale à la vraie information mutuelle diminuée d'un terme d'écart, lequel est positif d'après la proposition. Nous pouvons évaluer l'ordre de grandeur de cet écart par un calcul rapide. Sous le logarithme figure une moyenne de $N$ termes : les $N - 1$ négatifs étant indépendants de $x$, chacun est d'espérance $1$ (la seconde identité vérifiée au début de la section) et contribue pour environ $1$ à la moyenne ; pendant ce temps, le positif apporte $e^{\textrm{pmi}(x, y^+)}/N$, soit environ $e^I / N$ pour une paire typique. Remplacer la moyenne aléatoire par cette valeur typique conduit à

<!--en:f30197db-->
Le membre de droite est un minimum lisse entre $I$ et $\log N$. Il suit étroitement $I$ lorsque $e^I \ll N$, tend vers $\log N$ lorsque $e^I \gg N$, et s'incurve nettement sous les deux dans la zone de transition : pile en $I = \log N$, il affiche $\log N - \log 2$, soit $0.69$ nat en deçà. Notre intuition initiale oubliait que le positif figure dans son propre dénominateur aux côtés de négatifs de moyenne $1$ ; le positif ne domine le dénominateur qu'une fois que $e^I$ dépasse largement $N$.

<!--en:f3caa92d-->
Remplacer une moyenne à queues lourdes par son espérance n'étant qu'une heuristique grossière, il convient de vérifier empiriquement l':eqref:`eq_mdl-infonce-smooth-min`. Pour $N = 128$ et $I = 4$, elle prédit $3.6$ nats alors même que le plafond $\ln 128 = 4.85$ paraît encore confortablement éloigné. Ci-dessous, nous évaluons simultanément les $N \times N$ paires d'un lot : la ligne $i$ associe l'ancre $x_i$ à chaque $y_j$, de sorte que son élément diagonal est le positif et que les $N - 1$ éléments hors diagonale constituent ses négatifs. Bien que les lignes partagent les mêmes candidats, la borne demeure valide (exercice :exref:`ex_mdl-mi-estimation-in-batch-negatives`). Balayons différentes valeurs de $I(X; Y)$ pour $N = 16$, $128$ et $1024$ (plafonds respectifs de $2.77$, $4.85$ et $6.93$ nats) et comparons les estimations empiriques à la vérité.

<!--en:9c31c223-->
Aucune des courbes ne présente d'angle vif. Chacune se détache précocement de la diagonale et s'infléchit en douceur vers son plafond, les neuf valeurs affichées tombant toutes à moins de $0.1$ nat de l':eqref:`eq_mdl-infonce-smooth-min`. En $I = 1$, toutes les tailles du lot se situent à environ $0.1$ nat de la vérité. Dès $I = 4$, un lot de $128$ n'annonce plus que $3.7$ nats, et même $N = 1024$ commence à prendre un léger retard. En $I = 7$, tout juste au-delà de son plafond de $6.93$, $N = 1024$ n'affiche que $6.3$.

<!--en:98750ce8-->
Deux faits exacts expliquent ce phénomène. Premièrement, la moyenne sous le logarithme est au moins égale à la contribution propre du positif $e^{\textrm{pmi}(x, y^+)}/N$, de sorte que l'écart vaut au moins $\mathbb{E}[\textrm{pmi}(x, y^+)] - \log N = I - \log N$, ce qui redonne le plafond en $\log N$. Deuxièmement, cet écart ne s'annule qu'à la limite $N \to \infty$ (exercice :exref:`ex_mdl-mutual-information-optimal-critic`). Le plafond rigide $\log N$ n'est que le symptôme le plus visible de cet écart à taille du lot finie.

<!--en:0457c836-->
Cette compression progressive rend également l'estimation difficile à inverser. Pour $N = 128$, une lecture de $3.7$ correspond à $4$ nats et une lecture proche de $4.75$ correspond à $7$ nats, comprimant toutes les vraies valeurs allant de $4$ nats à l'infini dans le dernier intervalle de $1.2$ nat de l'échelle.

<!--en:057c7acd-->
La classification d'images met ces chiffres en perspective. Supposons que deux vues d'une image déterminent chacune sa classe parmi $1{,}000$ catégories équilibrées. Comme l'étiquette est une fonction de chacune des vues, l'inégalité de traitement des données (:numref:`subsec_mdl-dpi`) implique que les deux vues partagent au moins l'entropie de l'étiquette, soit $\ln 1000 = 6.91$ nats. Une perte InfoNCE à $N = 128$ candidats ne pourra jamais certifier une valeur approchant ce niveau, et même avec $N = 1024$ l'estimation n'affiche que $6.3$ lorsque la vraie information partagée vaut $7$. Savoir si deux vues conservent assez d'information pour une classification à grain fin ne peut tout simplement pas se lire sur un tel chiffre.

<!--en:e2d82e61-->
### Comparaison des critiques exacts

<!--en:537cb5ba-->
Nous pouvons à présent comparer DV, NWJ et InfoNCE sur un pied d'égalité : une taille du lot $N = 128$, chacune recevant le critique optimal exact $T^* = 1 + \textrm{pmi}$ (l'ajout d'une constante laisse InfoNCE inchangée). DV et NWJ puisent leurs paires indépendantes parmi les $N$ paires dépareillées du lot, et le comportement à queues lourdes relevé plus haut nous permet de prédire ce qui va se produire avant même d'exécuter une seule ligne de code.

<!--en:dfa2561c-->
Une paire conjointe typique présente une information mutuelle ponctuelle proche de $I$. Sous la loi produit $P_X \otimes P_Y$, une telle paire survient avec une probabilité d'environ $e^{-I}$, puisque $p(x)\,p(y) = p(x, y)\,e^{-\textrm{pmi}}$. Autrement dit, environ une paire dépareillée sur $e^I$ paraît suffisamment plausible pour passer pour une paire authentique. Chacune de ces *paires rares* porte un poids considérable $e^{\textrm{pmi}} \approx e^I$, et à elles seules elles assurent la quasi-totalité de l'espérance $\mathbb{E}[e^{\textrm{pmi}}] = 1$. Un lot de taille $N$ contient en moyenne environ $N e^{-I}$ telles paires : environ six pour $I = 3$, deux pour $I = 4$, et seulement $0.3$ pour $I = 6$.

<!--en:19a0e6c5-->
Tant qu'un lot renferme plusieurs paires rares, sa moyenne empirique de $e^{\textrm{pmi}}$ reste proche de $1$ et les trois bornes doivent concorder. Dès que l'effectif espéré $N e^{-I}$ passe sous $1$, la plupart des lots ne contiennent plus la moindre paire rare. Qualifions un tel lot d'*affamé* (starved). Sur un lot affamé, la moyenne de $e^{\textrm{pmi}}$ est proche de zéro : NWJ renvoie alors la moyenne sur le lot de $T^*$ diminuée de presque rien (soit environ $I + 1$, un nat trop haut), tandis que DV retranche le logarithme d'un nombre minuscule et surestime la cible de plusieurs nats.

<!--en:94d14f76-->
Comme NWJ est sans biais, quelque chose doit contrebalancer ces lots affamés. Ce contrepoids est le lot *touché* (hit), celui qui contient par hasard une paire dépareillée vérifiant $e^{\textrm{pmi}} \geq N$. Une seule paire de ce type ajoute au moins $1$ à la moyenne sur le lot de $e^{\textrm{pmi}}$ et tire NWJ vers le bas d'au moins un nat, la ramenant au voisinage de $I$, voire bien en dessous. En $I = 6$, une paire rare vérifie $e^{\textrm{pmi}} \approx e^6 = 403 > N$, de sorte que tout lot qui en contient une est un lot touché. Avec une moyenne de $0.3$ paire rare par lot, environ un lot sur quatre devrait être touché, la plupart des autres étant affamés.

<!--en:2b5330df-->
InfoNCE se comporte de manière radicalement différente. Comme elle normalise à l'intérieur du lot, un négatif convaincant n'affecte au plus qu'une seule ligne du softmax. Elle doit donc rester stable exactement là où la prédit l':eqref:`eq_mdl-infonce-smooth-min`, autour de $4.6$ nats en $I = 6$. Remarquons que le seuil de basculement $N e^{-I} \approx 1$ a lieu en $I \approx \ln N$. Le logarithme de la taille du lot limite DV et NWJ tout autant qu'il limite InfoNCE ; DV et NWJ ne font que masquer cette limite derrière une variance explosive plutôt que derrière un plafond visible.

<!--en:774b2ff0-->
Vérifions ces prédictions en tirant $200$ lots pour chaque niveau de $I$. Comme les lois à queues lourdes faussent les moyennes et écarts-types empiriques, nous indiquons la médiane et l'écart interquartile de chaque borne, ainsi que la moyenne empirique pour NWJ. Les deux dernières colonnes suivent la proportion de lots affamés (moyenne de $e^{\textrm{pmi}} < 0.1$) et la proportion de lots touchés ($\max e^{\textrm{pmi}} \geq N$), et le graphique compare les trois médianes.

<!--en:02bcc338-->
Jusqu'à $I = 3$, les trois médianes demeurent à moins d'environ $0.2$ nat de la vérité, presque aucun lot n'est affamé ni touché, et InfoNCE présente la dispersion la plus resserrée. Au-delà, les lots affamés surgissent exactement comme prévu : au plus un sur dix environ en $I = 4$, près d'un tiers en $I = 5$, et plus de la moitié en $I = 6$.

<!--en:a3da71dd-->
À la ligne $I = 6$, la médiane de NWJ grimpe jusqu'à environ $7 = I + 1$, son quartile supérieur étant collé juste au-dessus, ce qui signifie que la moitié des lots surestiment la cible d'environ un nat entier. Le quart environ de lots touchés ramène la moyenne empirique à moins d'un demi-nat de $6$. DV s'en tire encore plus mal : sa médiane se situe plusieurs nats au-dessus de la vérité et son quartile supérieur atteint plusieurs dizaines, envoyant sa courbe hors du cadre supérieur du graphique. InfoNCE, à l'opposé, affiche une valeur imperturbable de $4.6$ nats avec un écart interquartile inférieur à $0.1$.

<!--en:bac98070-->
Nous pouvons également calculer analytiquement la dispersion de NWJ. Son terme de paires dépareillées est une moyenne sur lot de $e^{\textrm{pmi}}$, de variance $(e^{2I} - 1)/N$. Pour $I = 6$ et $N = 128$, cela correspond à un écart-type de $36$ nats, gouverné par des lots touchés extrêmes si rares que $200$ tirages en contiennent rarement un seul (exercice :exref:`ex_mdl-mi-estimation-heavy-tails`).

<!--en:a1f9bc96-->
Rien de tout cela ne contredit les inégalités variationnelles, qui portent sur les espérances en population. Cela montre plutôt comment les bornes variationnelles se concilient avec la limite sans hypothèse sur la loi de la :numref:`subsec_mdl-mi-distribution-free`. InfoNCE ne peut dépasser $\log N$ ($N$ valant au plus la taille de l'échantillon), et respecte donc la limite logarithmique par construction. DV et NWJ sont libres d'afficher des nombres plus élevés, mais dès qu'elles le font, leurs estimations sur lots cessent d'être des minorants fiables.

<!--en:4105d2a8-->
### Entraînement d'un critique

<!--en:30099ef7-->
Dans les applications réelles, la vraie information mutuelle ponctuelle nous est inconnue, et le critique doit être appris à partir des données. Lorsqu'une perte contrastive renvoie une valeur inférieure à la vraie information mutuelle, comment savoir si ce déficit provient d'un critique imparfait ou de l'écart intrinsèque de la borne ? Pour y répondre, entraînons un critique à double encodeur ayant exactement la forme utilisée par CLIP et SimCLR : deux petits réseaux $g, h : \mathbb{R} \to \mathbb{R}^{16}$ calculent les plongements de $x$ et de $y$, et le critique est leur produit scalaire $T(x, y) = g(x)^\top h(y)$. Évaluer l'ensemble des $N \times N$ scores d'un lot ne demande alors qu'une unique multiplication matricielle des deux matrices de plongements, ramenant $N^2$ évaluations du réseau à $2N$. Nous engendrons deux réserves disjointes de $4{,}096$ paires en $\rho = 0.99$ (vraie information mutuelle de $1.96$ nat), l'une pour l'entraînement et l'autre pour l'évaluation.

<!--en:b4a0664f-->
Chaque encodeur est un perceptron multicouche comportant deux couches cachées de $64$ unités ReLU initialisées selon la loi uniforme de Glorot. Sur la matrice de scores $N \times N$ ainsi obtenue, la perte InfoNCE se réduit à l'entropie croisée multiclasse standard où la classe cible associée à la ligne $i$ est $i$, l'indice de sa paire positive diagonale.

<!--en:816d31e6-->
Nous entraînons le modèle pendant $1{,}000$ itérations d'Adam au taux d'apprentissage $10^{-3}$ sur des mini-lots de $N = 128$ paires tirées dans la réserve d'entraînement, puis encapsulons le modèle entraîné sous le nom `critic_np` afin qu'il accepte des tableaux NumPy tout comme `exact_scores`.

<!--en:ed28a5ed-->
Afin de dissocier proprement l'erreur du critique de l'écart de la borne, nous évaluons le critique appris et le critique exact sur les *mêmes* lots mis de côté. Ci-dessous, nous partitionnons la réserve d'évaluation en lots disjoints de taille $N \in \{2, 8, 32, 128\}$ et prenons la moyenne de la borne InfoNCE sur ces lots. Remarquons qu'un critique entraîné à $N = 128$ peut être évalué à n'importe quelle autre taille du lot, car le critique optimal $\textrm{pmi}(x, y) + c(x)$ ne dépend pas de $N$.

<!--en:d2097037-->
Pour toutes les tailles du lot, le critique appris rejoint le critique exact à quelques centièmes de nat près. L'écart résiduel par rapport à la vraie valeur de $1.96$ nat est donc entièrement imputable à la borne elle-même, et se referme progressivement à mesure que $N$ augmente jusqu'à ce que les deux critiques atteignent environ $1.9$ nat en $N = 128$. Examinons de près le cas $N = 8$ : le plafond $\ln 8 = 2.08$ se situe déjà au-dessus de la vraie valeur $1.96$, de sorte que le déficit d'environ $0.55$ nat n'est pas dû à une saturation du plafond. Il provient de l'écart de minimum lisse de la borne, que l':eqref:`eq_mdl-infonce-smooth-min` prédit à environ $0.6$ nat. Bien entendu, un couple gaussien scalaire offre une tâche facile au critique ; en grande dimension, l'erreur d'approximation du critique n'est plus négligeable et, en l'absence de vérité terrain connue, les deux sources d'erreur ne peuvent plus être démêlées.

<!--en:83445408-->
Les systèmes contrastifs tels que SimCLR modifient légèrement le critique : ils normalisent les plongements $z_x$ et $z_y$ à une norme unité et divisent leur similarité cosinus par une *température* $\tau$, en posant $T(x, y) = \textrm{sim}(z_x, z_y)/\tau$ :cite:`Chen.Kornblith.Norouzi.ea.2020`. La température règle la netteté avec laquelle le softmax sépare les candidats, et introduit par là même un second plafond qui lui est propre. Comme la similarité cosinus appartient à $[-1, 1]$, deux scores ne peuvent différer de plus de $2/\tau$, si bien qu'un critique cosinus ne peut jamais certifier $2/\tau$ nats ou davantage, aussi grand que soit $N$ (exercice :exref:`ex_mdl-mutual-information-temperature`) : cela plafonne la borne sous $4$ nats pour $\tau = 0.5$ et sous $20$ nats pour $\tau = 0.1$. Une température élevée peut ainsi brider la borne bien avant la taille du lot.

<!--en:25dc3d95-->
En pratique, quel estimateur choisir ? Pour un couple de variables de dimension un ou deux partageant tout au plus quelques nats, le comptage par plus proches voisins est l'outil approprié : KSG est tombé à moins de $0.1$ nat environ de la vérité dans ce régime. Pour des vecteurs de grande dimension, aucun des estimateurs de cette section ne peut mesurer avec précision une grande information mutuelle, si bien que la question passe de *combien* d'information deux vues partagent à *au moins combien*. InfoNCE répond de manière fiable à cette question : entraînez-la avec autant de négatifs que la mémoire le permet et interprétez strictement $\log N - \mathcal{L}_{\textrm{NCE}}$ comme un minorant. Une valeur située à moins d'un nat environ de $\log N$ nous apprend seulement que les vues partagent au moins cette quantité, tandis qu'une valeur basse peut simplement refléter un critique trop faible. Quant à DV et NWJ, elles ne disposent d'aucun créneau avantageux propre : plusieurs nats sous $\log N$, là où leurs estimations sur lots restent dignes de confiance, InfoNCE est presque aussi précise et nettement plus stable ; plus haut, leur mini-lot typique surestime la cible.

<!--en:f5dd1714-->
Enfin, un minorant plus serré ne produit pas automatiquement une meilleure représentation. :citet:`Tschannen.Djolonga.Rubenstein.ea.2020` ont montré que les performances sur les tâches aval sont faiblement corrélées à la finesse de la borne d'information mutuelle maximisée : des bornes plus lâches conduisent souvent à de meilleures représentations, et les choix architecturaux de l'encodeur et du critique comptent au moins autant que la quantité d'information estimée. Deux questions fondamentales demeurent ainsi ouvertes : comment estimer de façon fiable une grande information mutuelle en dimension élevée, et pourquoi la maximisation de bornes variationnelles lâches produit malgré tout des représentations aussi efficaces.

<!--en:30ac03ff-->
## Résumé

<!--en:b126196d-->
À partir d'échantillons finis seuls, l'information mutuelle ne peut se mesurer directement que lorsque les variables sont de faible dimension et que l'information partagée reste modeste. Hors de ce régime, tout estimateur est contraint par le logarithme du nombre d'issues qu'il est capable de distinguer : $\log b$ pour un histogramme à $b$ classes, environ $\log(n/m)$ pour les comptages par plus proches voisins de KSG (qui saturent bien en deçà même de ce plafond en grande dimension), et $O(\log n)$ pour tout minorant sans hypothèse sur la loi. Les méthodes variationnelles contournent l'estimation de densités en maximisant un minorant paramétré par un décodeur ou un critique. InfoNCE, l'objectif d'entropie croisée de l'apprentissage contrastif, présente une faible variance et un comportement régulier, donnant environ $-\log(e^{-I} + 1/N)$ avec un critique exact sans jamais dépasser $\log N$ pour $N$ candidats. Donsker-Varadhan et NWJ n'ont pas de plafond rigide, mais leurs estimations sur mini-lots ne demeurent fiables que quelques nats au-dessous de $\log N$. Sur notre cas de référence gaussien, un critique appris à double encodeur a rejoint le critique pmi exact à quelques centièmes de nat près, confirmant que l'écart observé appartenait en propre à la borne. Malgré cela, la finesse d'une borne d'information ne prédit pas à elle seule la qualité d'une représentation apprise.

<!--en:2294243a-->
## Exercices

<!--en:11b8af35-->
1. **Queues lourdes de l'exponentielle de la pmi.** ● Soit $(X, Y)$ le couple gaussien de corrélation $\rho$, d'information mutuelle $I = -\tfrac{1}{2}\log(1 - \rho^2)$, et soit $Q = P_X \otimes P_Y$. Sous $Q$, l'espérance de $e^{\textrm{pmi}}$ vaut $1$ pour tout $\rho$, bien qu'une paire indépendante typique ait une valeur de $e^{\textrm{pmi}}$ proche de $0$ lorsque $\rho$ est voisin de $1$.
    1. Montrez que $\mathbb{E}_Q[e^{2\,\textrm{pmi}}] = \int p^2/q = 1/(1 - \rho^2) = e^{2I}$, de sorte que $e^{\textrm{pmi}}$ a pour variance $e^{2I} - 1$ sous $Q$. *Indication :* l'intégrande est proportionnel à une densité gaussienne de matrice de précision $2\boldsymbol{\Sigma}^{-1} - \mathbf{I}$, où $\boldsymbol{\Sigma}$ est la matrice de covariance du couple, et $\det(2\boldsymbol{\Sigma}^{-1} - \mathbf{I}) = 1$.
    1. Une permutation aléatoire d'un lot laisse en moyenne un élément $y$ apparié à son propre $x$. Montrez qu'un tel point fixe ajoute $e^{\textrm{pmi}}/N$ à la moyenne sur le lot de $e^{\textrm{pmi}}$ calculée sur les paires permutées, avec une espérance égale à $e^{2I}/N$ : soit $0.43$, $23$ et $1270$ pour $I = 2, 4, 6$ avec $N = 128$. Pourquoi `np.roll` évite-t-elle cet écueil ?
    1. Pour le critique NWJ $T^* = 1 + \textrm{pmi}$, montrez que l'estimation sur lot est d'espérance $I$ lorsque les paires dépareillées sont des tirages indépendants, et que son terme de paires dépareillées a alors pour variance $(e^{2I} - 1)/N$ : soit des écarts-types de $0.65$, $4.8$ et $36$ nats pour $I = 2, 4, 6$ avec $N = 128$. Montrez que les paires décalées circulairement $(x_j, y_{j+1})$ de la cellule donnent la même variance pour $N \geq 3$, bien que les termes voisins partagent une variable. *Indication :* conditionnez par rapport à la paire partagée.
   :exlabel:`ex_mdl-mi-estimation-heavy-tails`

<!--en:2fb71156-->
1. **Barber-Agakov avec un décodeur gaussien.** Considérez le couple gaussien bivarié standard de corrélation $\rho$, dont l'information mutuelle vaut $-\tfrac{1}{2}\log(1 - \rho^2)$, et la famille de décodeurs $q(x \mid y) = \mathcal{N}(x; a y, s^2)$ de paramètres $a \in \mathbb{R}$ et $s^2 > 0$. Dans la borne de l':eqref:`eq_mdl-ba_bound`, utilisez l'entropie différentielle $h(X) = \tfrac{1}{2}\log(2\pi e)$.
    1. Évaluez le membre de droite de l':eqref:`eq_mdl-ba_bound` en fonction de $a$ et de $s^2$. Maximisez-le par rapport aux deux paramètres et montrez que le maximum coïncide avec la vraie information mutuelle.
    1. Le texte fixe $s^2 = 1$, ce à quoi revient un entraînement par la seule erreur quadratique, et obtient la meilleure borne $\rho^2/2$. Montrez que son écart à la vraie information mutuelle vaut $D_{\textrm{KL}}\big(\mathcal{N}(0, 1 - \rho^2) \,\|\, \mathcal{N}(0, 1)\big)$, conformément à la démonstration de la proposition. Comment cet écart se comporte-t-il lorsque $\rho \to 1$ ?
    1. Soit $\hat{x}(y)$ un prédicteur quelconque de $X$ d'erreur quadratique moyenne $D$. Utilisez le décodeur $\mathcal{N}(x; \hat{x}(y), D)$ pour montrer que $I(X; Y) \geq -\tfrac{1}{2}\log D$. Quelle est la borne correspondante lorsque $X \sim \mathcal{N}(0, v)$ ? Comparez-la à la fonction débit-distorsion gaussienne $R(D) = \tfrac{1}{2}\log(v/D)$ pour $D < v$ établie à la :numref:`subsec_mdl-rate-distortion`, qui donne la quantité minimale d'information nécessaire à toute description de $X$ pour atteindre une erreur quadratique $D$.
   :exlabel:`ex_mdl-mutual-information-ba-gaussian-decoder`

<!--en:5e54e335-->
1. **Température d'un critique cosinus.** Les systèmes de type SimCLR évaluent les candidats au moyen de $T(x, y) = s(x, y)/\tau$, où $s(x, y) = \textrm{sim}(z_x, z_y) \in [-1, 1]$ est une similarité cosinus et $\tau > 0$ la température. Pour une ancre $x$ donnée, posez $s_j = s(x, y_j)$, où $y_1 = y^+$ est le positif, et notez $\ell$ la perte figurant sous l'espérance de l':eqref:`eq_mdl-infonce_def`.
    1. Montrez que $\mathcal{L}_{\textrm{NCE}} \geq \log\big(1 + (N-1)e^{-2/\tau}\big)$, et par suite que $\hat{I}_{\textrm{NCE}} < 2/\tau$ pour tout $N$. Évaluez le plafond $\log N - \log\big(1 + (N-1)e^{-2/\tau}\big)$ pour $N = 4096$ et $\tau \in \{1, 0.5, 0.1\}$ (vous devriez trouver environ $2.0$, $4.0$ et $8.3$ nats). Dans quel régime est-ce la température plutôt que la taille du lot qui limite la borne ?
    1. Montrez que $\partial \ell / \partial s_j = p_j/\tau$ pour tout négatif $j \geq 2$, où $p_j$ désigne la probabilité softmax du candidat $j$. Exprimez $\partial \ell / \partial s_1$ à l'aide des $p_j$.
    1. Montrez que $\tau \ell \to \max\{0, \max_{j \geq 2} s_j - s_1\}$ lorsque $\tau \to 0$, et que

       $$\ell = \log N - \frac{1}{\tau}\Big(s_1 - \frac{1}{N}\sum_{j=1}^N s_j\Big) + O(\tau^{-2}) \quad \textrm{as } \tau \to \infty.$$

       Quels négatifs gouvernent le gradient dans chacune de ces deux limites :cite:`Wang.Liu.2021` ?
   :exlabel:`ex_mdl-mutual-information-temperature`

<!--en:87a2d7d2-->
1. **Bornes d'entropie à partir d'échantillons.** ● La :numref:`subsec_mdl-mi-distribution-free` énonce de manière informelle le théorème établi par :citet:`McAllester.Stratos.2020` et en démontre une version pour l'entropie ; cet exercice affine et applique cette démonstration. Tirons un échantillon $S$ de $n$ valeurs i.i.d. selon une loi discrète $p$. Le *type* de $S$ enregistre, pour chaque entier $i \geq 1$, combien de valeurs distinctes apparaissent exactement $i$ fois dans $S$, en oubliant l'identité de ces valeurs. Soit $B$ une fonction du type constituant une borne inférieure de confiance valable pour toute loi discrète : $P_{S \sim p^n}\big(B \leq H(p)\big) \geq 0.95$ pour tout $p$. Notons $\mathcal{T}_0$ le type d'un échantillon formé de $n$ valeurs toutes distinctes.
    1. Le texte applique la garantie à la loi uniforme sur $n^2$ valeurs. Montrez que tout entier $M \geq n^2/1.9$ convient également, de sorte que $B(\mathcal{T}_0) \leq \log M$. De combien cela améliore-t-il la borne $2 \log n$ ?
    1. Soit $p$ la loi uniforme sur $M = 2^{256}$ valeurs. Quelle taille $n$ doit atteindre avant que $2 \log n$ ne rejoigne $H(p)$ ? Qu'est-ce que cela implique quant à la possibilité de mesurer l'entropie d'une clé cryptographique à partir d'échantillons ?
   :exlabel:`ex_mdl-mutual-information-entropy-bounds-samples`

<!--en:f351d130-->
1. **Critique optimal d'InfoNCE.** ● Pour une ancre $x$ et un sac $v = (y_1, \ldots, y_N)$ avec $y_1 = y^+$, écrivez $\ell(x, v) = -\log\big(e^{T(x, y_1)} / \sum_{j=1}^N e^{T(x, y_j)}\big)$, de sorte que $\mathcal{L}_{\textrm{NCE}}$ dans l':eqref:`eq_mdl-infonce_def` en soit l'espérance.
    1. Montrez que remplacer $T(x, y)$ par $T(x, y) + c(x)$, pour une fonction quelconque $c$, laisse $\mathcal{L}_{\textrm{NCE}}$ inchangée.
    1. Mélangez aléatoirement le sac de sorte que le positif occupe une position $J$ choisie uniformément au hasard et que les $N - 1$ autres positions contiennent les négatifs. Montrez que

       $$P(J = i \mid x, y_1, \ldots, y_N) = \frac{e^{\textrm{pmi}(x, y_i)}}{\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}}.$$

       Déduisez de l'inégalité de Gibbs que tout critique de la forme $T(x, y) = \textrm{pmi}(x, y) + c(x)$ minimise $\mathcal{L}_{\textrm{NCE}}$.
    1. Pour ce critique, montrez que

       $$\hat{I}_{\textrm{NCE}} = I(X;Y) - \mathbb{E}\left[\log \frac{1}{N}\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}\right].$$

       À l'aide de la loi des grands nombres, justifiez que le terme correctif tend vers zéro lorsque $N \to \infty$ dès que $I(X;Y)$ est finie. Évaluez cette correction par Monte-Carlo en $\rho = 0.99$ et $N = 8$, et comparez-la à l'écart entre la valeur du critique exact (environ $1.4$) et la vérité ($1.96$) observé à la :numref:`subsec_mdl-infonce-learned-critic`.
    1. L'approximation de l':eqref:`eq_mdl-infonce-smooth-min` remplace la part des négatifs dans la moyenne par $1$ et $\textrm{pmi}(x, y^+)$ par $I$. Utilisez l'inégalité de Jensen pour montrer que le premier remplacement abaisse l'estimation tandis que le second la relève. Lequel des deux l'emporte dans le tableau de la :numref:`subsec_mdl-infonce-ceiling` ?
   :exlabel:`ex_mdl-mutual-information-optimal-critic`

<!--en:3a1672b5-->
1. **Négatifs intra-lot et perte symétrique.** Les cellules de code de la :numref:`subsec_mdl-infonce-learned-critic` évaluent toutes les $N \times N$ paires d'un lot de $N$ couples indépendants $(x_i, y_i)$ et utilisent les coefficients hors diagonale de la ligne $i$ comme négatifs associés à l'ancre $x_i$.
    1. Montrez que chaque ligne vérifie les hypothèses de la proposition InfoNCE : ses candidats $y_j$, pour $j \neq i$, sont des tirages selon $P_Y$ indépendants de $(x_i, y_i)$. Déduisez-en que la perte moyenne par ligne $\mathcal{L}$ certifie $I(X; Y) \geq \log N - \mathcal{L}$ en espérance.
    1. Les lignes partagent les mêmes candidats, de sorte que leurs pertes sont dépendantes. Cela affecte-t-il la validité de la borne, l'espérance de la perte moyenne par ligne, ou sa variance ?
    1. CLIP utilise la perte symétrique, moyenne des entropies croisées par ligne et par colonne. Montrez qu'elle minore $I(X; Y)$ de la même manière, avec le même plafond $\log N$.
    1. Un critique conjoint $T(x, y)$, c'est-à-dire un réseau appliqué au couple concaténé, requiert $N^2$ évaluations du réseau pour calculer les scores d'un lot, là où le critique séparable $g(x)^\top h(y)$ n'en demande que $2N$. Évaluez ces deux nombres d'opérations pour les lots de CLIP de taille $N = 32{,}768$. Un critique séparable ne peut pas représenter n'importe quelle fonction du couple. Montrez que la pmi du couple gaussien est séparable à l'aide de plongements de dimension trois, et qu'une dimension deux suffit pour InfoNCE.
   :exlabel:`ex_mdl-mi-estimation-in-batch-negatives`

<!--en:708fe972-->
1. **L'échantillonnage négatif comme pmi décalée.** ● Le modèle skip-gram avec échantillonnage négatif, méthode d'entraînement de word2vec, évalue un mot central $w$ et un mot de contexte $o$ par le produit scalaire $s(w, o) = \mathbf{u}_o^\top \mathbf{v}_w$ de leurs vecteurs. Il apprend à distinguer les paires qui apparaissent dans un corpus de celles dont le mot de contexte est l'un de $K$ mots de bruit tirés selon une loi $P$. Soit $p(w, o)$ la fréquence de la paire parmi l'ensemble des couples (mot central, contexte) du corpus, de marginales $p(w)$ et $p(o)$. Moyennée sur le corpus, la perte s'écrit

   $$\ell = -\sum_{w, o} p(w, o) \log \sigma\big(s(w, o)\big) - K \sum_{w} p(w) \sum_{o} P(o) \log \sigma\big(-s(w, o)\big),$$

   où $\sigma(s) = 1/(1 + e^{-s})$ désigne la sigmoïde. Supposons que les plongements disposent d'une dimension suffisante pour que chaque score $s(w, o)$ puisse être choisi indépendamment.
    1. Montrez que $\ell$ atteint son minimum en $s^*(w, o) = \log \frac{p(w, o)}{p(w)\, P(o)} - \log K$, qui vaut $\textrm{pmi}(w, o) - \log K$ lorsque $P$ est la loi unigramme $p(o)$ :cite:`Levy.Goldberg.2014`.
    1. word2vec tire les mots de bruit avec une probabilité proportionnelle à leur fréquence élevée à la puissance $0.75$. Montrez qu'alors $s^*$ diffère de $\textrm{pmi}(w, o) - \log K$ d'un terme ne dépendant que de $o$. Pour quels mots de contexte ce terme est-il négatif ? Quel effet exerce-t-il sur des paires de mots rares, telles que le « sri lanka » de l'exercice :exref:`ex_mdl-mutual-information-rare-pairs` de la :numref:`sec_mdl-mutual-information` ?
    1. Comparez $s^*$ au critique optimal d'InfoNCE obtenu à l'exercice :exref:`ex_mdl-mutual-information-optimal-critic`b. Pourquoi la classification binaire de l'échantillonnage négatif fige-t-elle le terme additif qu'InfoNCE laisse libre ?
   :exlabel:`ex_mdl-mutual-information-negative-sampling-pmi`

<!--en:472046d9-->
1. [extended] **Phase de compression à petite échelle.** ●● :citet:`Shwartz-Ziv.Tishby.2017` ont étudié des réseaux entièrement connectés à activation tanh de largeurs 12-10-7-5-4-3-2 sur les $4096$ motifs d'entrée binaires de $12$ bits. Pour chaque couche cachée $Z$, ils ont discrétisé l'activation de chaque unité en $30$ intervalles égaux de $[-1, 1]$ et calculé $I(X;Z)$ ainsi que $I(Y;Z)$ à partir des valeurs discrétisées. La :numref:`subsec_mdl-compression-debate` relate le débat suscité par la phase de compression qu'ils ont rapportée.
    1. Soit $X$ uniforme sur les $4096$ motifs et soit $Z_{\textrm{bin}}$ la couche discrétisée d'un réseau déterministe. Montrez que l'estimation discrétisée de $I(X;Z)$ est égale à $H(Z_{\textrm{bin}})$ et ne dépasse jamais $\ln 4096 \approx 8.32$ nats. Dans quelles circonstances diminue-t-elle au cours de l'entraînement ?
    1. Fixez un vecteur aléatoire $\mathbf{w} \in \mathbb{R}^{12}$ et posez $Y = 1$ lorsque $\mathbf{w}^\top \mathbf{x}$ dépasse sa médiane sur les $4096$ motifs. Entraînez le réseau tanh, muni d'un softmax sur ses deux unités de sortie, par SGD avec la perte d'entropie croisée sur un sous-ensemble aléatoire de $85\%$ des motifs. Tracez la trajectoire de chaque couche cachée dans le plan d'information $\big(I(X;Z), I(Y;Z)\big)$ au fil de l'entraînement.
    1. Répétez la question (b) avec des unités cachées ReLU, en discrétisant chaque unité en $30$ intervalles égaux compris entre $0$ et sa plus grande activation observée sur l'ensemble de l'exécution.
    1. Enregistrez la proportion d'unités tanh vérifiant $|z| > 0.99$ au cours de l'entraînement. La baisse de l'estimation discrétisée de $I(X;Z)$ observée en (b) suit-elle cette proportion ? Quelles conclusions relatives à la compression résistent au changement de fonction d'activation de la question (c) :cite:`Saxe.Bansal.Dapello.ea.2018` ?
   :exlabel:`ex_mdl-mutual-information-compression-phase`

<!--en:3b56af0e-->
[Discussions](https://d2l.discourse.group/t/36866)

<!--en:b7ba163b-->
Estimation de l'information mutuelle à partir d'échantillons<br>**histogrammes et rangs · plus proches voisins KSG · plafond de McAllester-Stratos · bornes DV et NWJ · InfoNCE**

<!--en:1e4be2f8-->
::: {.slide title="Pourquoi InfoNCE plafonne à ln N nats"}

<!--en:d7d72c48-->
[Motivation : apprentissage contrastif et mesure]{.kicker}

<!--en:9b42ab25-->
En apprentissage contrastif auto-supervisé (SimCLR, CLIP, CPC), un réseau évalue une vue ancre $x$ face à son partenaire positif $y^+$ et à $N - 1$ distracteurs négatifs au moyen de la perte d'entropie croisée à $N$ voies $\mathcal{L}_{\textrm{NCE}} \ge 0$ :

<!--en:60a85fc3-->
- **Le plafond $\log N$ lié à la taille du lot :** avec $N = 128$ candidats, $\hat{I}_{\textrm{NCE}}$ ne peut jamais dépasser $\ln 128 = 4.85\text{ nats}$, même si les deux vues partagent $50\text{ nats}$ d'information : identifier $1$ partenaire parmi $128$ candidats atteste au plus $\ln 128\text{ nats}$.

<!--en:585bff34-->
- **Deux paradigmes distincts d'estimation sur échantillons :**
  1. **Comptage non paramétrique direct (histogrammes et KSG) :** compte les points dans des classes fixes ou des boîtes de voisinage adaptatives ; précis en dimension $1\text{--}2$ pour $I$ modérée, mais échoue en grande dimension.
  2. **Minorants variationnels (Barber-Agakov, DV, NWJ, InfoNCE) :** entraîne un décodeur ou critique auxiliaire $T(x, y)$ à maximiser un minorant garanti en population de $I(X; Y)$.

<!--en:978dc099-->
::: {.slide title="Cas de référence : le couple gaussien et les queues de exp(pmi)"}

<!--en:b5925f69-->
[Vérité terrain et rapports à queues lourdes]{.kicker}

<!--en:4f724dbc-->
Pour évaluer les estimateurs face à une vérité terrain exacte, on utilise le couple gaussien bivarié standard $(X, Y)$ de corrélation $\rho$, où $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ et où l'information mutuelle ponctuelle est quadratique :

<!--en:2b0aa803-->
- **Deux identités fondamentales :** sous des tirages conjoints $(x, y) \sim P_{X,Y}$, $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}(x, y)] = I(X; Y)$. Sous des tirages indépendants $(x, y) \sim P_X \otimes P_Y$ (obtenus en décalant $y$ d'un indice), $\mathbb{E}_{P_X \otimes P_Y}[e^{\textrm{pmi}(x, y)}] = 1$, mais sa variance $\textrm{Var}_{P_X \otimes P_Y}(e^{\textrm{pmi}}) = e^{2I} - 1$ explose avec $I$.

<!--en:47280868-->
::: {.slide title="Histogrammes par substitution : deux biais concurrents"}

<!--en:0671d19d-->
[Découpage grossier face au bruit d'échantillonnage]{.kicker}

<!--en:437422dc-->
Partitionner chaque axe en $b$ classes de largeur égale et appliquer l'information mutuelle discrète à la table de fréquences empiriques $b \times b$ déclenche deux erreurs opposées ainsi qu'un plafond strict en $\log b$ :

<!--en:f5e72409-->
- **Biais par défaut dû au traitement des données (classes larges) :** par traitement des données, $I(X_{\textrm{bin}}; Y_{\textrm{bin}}) \le I(X; Y)$. Lorsque la largeur d'une classe ($\approx 9/b$) dépasse la dispersion conditionnelle $\sqrt{1 - \rho^2}$ ($0.14$ en $\rho = 0.99$), le découpage détruit la dépendance fine.

<!--en:615253a7-->
- **Biais par excès à échantillon fini (classes fines) :** les fréquences empiriques des cellules fluctuent aléatoirement autour de l'indépendance et, comme $D_{\textrm{KL}} \ge 0$, le bruit d'échantillonnage prend toujours l'apparence d'une information mutuelle strictement positive.

<!--en:5f65dd5e-->
::: {.slide title="Sensibilité aux coordonnées et mise en classes par rangs"}

<!--en:4c1d16b8-->
[Corriger la distorsion de grille en dimension 1]{.kicker}

<!--en:7b325718-->
Bien que la vraie valeur $I(X; Y)$ soit invariante sous toute bijection $X \mapsto \phi(X)$, l'élévation au cube $X \mapsto X^3$ étire l'étendue de l'échantillon jusqu'à $\pm 90$ et entasse $90\%$ des points dans 2 à 3 classes de largeur égale. Discrétiser les **rangs** triés restaure l'invariance exacte sous toute transformation monotone :

<!--en:99514537-->
**Pourquoi les histogrammes s'arrêtent à $d = 2$ :** pour deux vecteurs de dimension $d$ avec $b = 10$ classes par axe, la grille conjointe comporte $b^{2d} = 10^{2d}$ cellules ($10^{10}$ cellules en $d = 5$), laissant presque toutes les cellules vides.

<!--en:c9b0ec59-->
::: {.slide title="L'estimateur adaptatif par plus proches voisins KSG"}

<!--en:aed88951-->
[Boîtes et bandes locales de Tchebychev]{.kicker}

<!--en:3bb72e94-->
L'estimateur de **Kraskov-Stögbauer-Grassberger (KSG)** remplace les grilles fixes par des boîtes locales adaptées à la densité de l'échantillon :

<!--en:290afaf8-->
- **Boîte conjointe de Tchebychev ($\ell_\infty$) :** autour du point $i$, déterminer la distance $r_i$ à son $m$-ième plus proche voisin au sens de $\max(\|x - x_i\|_\infty, \|y - y_i\|_\infty)$, englobant une fraction $\approx m/n$ de la masse conjointe.

<!--en:3f2ed7be-->
- **Bandes marginales exactement au même rayon $r_i$ :** compter les points $n_x^{(i)}$ vérifiant $\|x_j - x_i\|_\infty < r_i$ et $n_y^{(i)}$ vérifiant $\|y_j - y_i\|_\infty < r_i$. Les longueurs d'arête $(2r_i)$ se simplifient dans le rapport $\frac{m/n}{(n_x/n)(n_y/n)}$.

<!--en:e1539f2e-->
- **Correction de biais par digamma ($\psi = \Gamma'/\Gamma$) :**
  $$\hat{I}_{\textrm{KSG}} = \psi(m) + \psi(n) - \overline{\psi(n_x + 1) + \psi(n_y + 1)}$$

<!--en:ee13d3f0-->
::: {.slide title="Implémenter KSG et démontrer son plafond d'échantillonnage"}

<!--en:300be232-->
[Majorant exact par la fonction digamma]{.kicker}

<!--en:55b636e2-->
Comme tout point strictement intérieur à la boîte conjointe $\ell_\infty$ de demi-largeur $r_i$ vérifie à la fois $\|x_j - x_i\|_\infty < r_i$ et $\|y_j - y_i\|_\infty < r_i$, les deux bandes marginales contiennent au moins $m - 1$ points ($n_x^{(i)}, n_y^{(i)} \ge m - 1$). La fonction $\psi$ étant strictement croissante :

<!--en:fbdc1711-->
::: {.slide title="Pourquoi KSG s'effondre en dimension supérieure"}

<!--en:faecdb0d-->
[Le fléau de la dimension]{.kicker}

<!--en:c118d7e9-->
Sur $d$ copies indépendantes du couple gaussien $\rho = 0.9$ (vraie valeur $I = 0.830\,d\text{ nats}$), KSG ($n = 2{,}000, m = 5$) est précis pour $d \le 2$ mais plafonne sous $3\text{ nats}$ dès $d \ge 8$, bien en deçà de son plafond d'échantillon de $6.09$ nats :

<!--en:12cab317-->
- **Échec géométrique de la constance locale :** capturer une fraction $m/n = 0.0025$ des échantillons en dimension $2d$ exige une boîte couvrant $(m/n)^{1/(2d)}$ de chaque axe ($5\%$ en $d = 1$, bondissant à $83\%$ en $d = 16$), ce qui dilue la bande conditionnelle large de $7\%$.

<!--en:356ffa82-->
::: {.slide title="La limite sans hypothèse sur la loi de McAllester-Stratos"}

<!--en:14a43fd0-->
[Démonstration en quatre étapes par collisions]{.kicker}

<!--en:689079ad-->
- **Théorème (McAllester et Stratos, 2020) :** tout estimateur sans hypothèse sur la loi $B(S_n)$ vérifiant $\Pr(B(S_n) \le I(X; Y)) \ge 0.95$ pour toutes les lois est plafonné en $\mathcal{O}(\log n)$ ($\approx 2\log n$).

<!--en:79f1042f-->
- **Démonstration par paradoxe des anniversaires :** sur $M = n^2$ symboles uniformes ($H = 2\log n$), les $n$ tirages sont tous distincts avec probabilité $> 1/2$, forçant toute borne invariante par réétiquetage à renvoyer $\le 2\log n$ sur *tout* échantillon sans collision.

<!--en:5d05a658-->
::: {.slide title="Résoudre le débat sur la phase de compression des réseaux profonds"}

<!--en:020fa673-->
[Ce que mesurent réellement les activations discrétisées]{.kicker}

<!--en:937cfdc7-->
Dans un réseau déterministe, les activations discrétisées $Z_{\textrm{bin}} = f_{\textrm{bin}}(X)$ vérifient $H(Z_{\textrm{bin}} \mid X) = 0$, d'où :

<!--en:15f5eaac-->
- **Saturation face à la vraie information mutuelle :** à mesure que les poids croissent, $\tanh(z)$ sature près de $\pm 1$, écrasant les entrées dans les deux classes extrêmes de l'histogramme et abaissant $H(Z_{\textrm{bin}})$, tandis que ReLU ne sature pas et que la vraie valeur non discrétisée $I(X; Z)$ ne diminue jamais.

<!--en:01a363c9-->
::: {.slide title="Minorants variationnels : l'estimation vue comme optimisation"}

<!--en:6c9fd280-->
[Cadre unifié de Poole et al.]{.kicker}

<!--en:71c5bb24-->
- **Barber-Agakov (BA) :** utilise un décodeur normalisé $q(x \mid y)$ pour certifier $I(X; Y) \ge H(X) + \mathbb{E}[\log q(x \mid y)]$.

<!--en:50c3fec2-->
- **Donsker-Varadhan (DV / MINE) et NWJ :** utilisent un critique scalaire sans contrainte $T(x, y)$ ($T^* = \textrm{pmi} + c$), mais subissent $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$.

<!--en:954b9516-->
- **InfoNCE (contrastif) :** normalise $e^{T(x,y)}$ sur $N$ candidats du lot, échangeant un plafond lisse en $\log N$ contre une faible variance.

<!--en:bd6925d3-->
::: {.slide title="La borne variationnelle par décodeur de Barber-Agakov"}

<!--en:b5b5ead6-->
[La reconstruction certifie l'information]{.kicker}

<!--en:1285afb2-->
Remplacer la vraie loi a posteriori inconnue $p(x \mid y)$ dans $I(X; Y) = H(X) - H(X \mid Y) = H(X) + \mathbb{E}[\log p(x \mid y)]$ par un décodeur calculable quelconque $q(x \mid y)$ fournit la **borne de Barber-Agakov** (2003) :

<!--en:87f96f56-->
- **Écart exact :** retrancher la borne de $I(X; Y)$ laisse $\mathbb{E}_{y \sim P_Y}\big[D_{\textrm{KL}}(p(\cdot \mid y) \,\|\, q(\cdot \mid y))\big] \ge 0$, qui s'annule si et seulement si $q(x \mid y) = p(x \mid y)$.

<!--en:8f9bf1c3-->
- **Pénalité d'un décodeur quadratique à variance fixée :** sur le couple gaussien de variance unité ($h(X) = \tfrac12\log(2\pi e)$), un décodeur gaussien à variance fixée $q(x \mid y) = \mathcal{N}(x; ay, 1)$ certifie $\tfrac12 - \tfrac12\mathbb{E}[(X - aY)^2] = \rho^2/2$ en $a^* = \rho$, ne capturant que $0.405$ sur $0.830\text{ nats}$ en $\rho = 0.9$ et ne dépassant jamais $0.5\text{ nats}$ lorsque $\rho \to 1$.

<!--en:79749cb0-->
::: {.slide title="La borne par critique de Donsker-Varadhan (DV) et MINE"}

<!--en:d9005362-->
[Inclinaison exponentielle sans connaître H(X)]{.kicker}

<!--en:081c4f12-->
Avec la densité inclinée $\tilde{q}(x) = q(x)e^{T(x)} / Z$ ($Z = \mathbb{E}_Q[e^T]$), l'écart de DV vaut $D_{\textrm{KL}}(P \| \tilde{Q}) \ge 0$ :

<!--en:6d44a99d-->
- **Spécialisation MINE :** poser $P = P_{X,Y}$ et $Q = P_X \otimes P_Y$ atteint $I(X; Y)$ en $T^*(x, y) = \textrm{pmi}(x, y) + c$.

<!--en:a920a910-->
- **Linéarisation NWJ :** appliquer $\log Z \le Z/e$ donne $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ (sans biais sur mini-lots, exacte en $T^* = 1 + \textrm{pmi}$).

<!--en:8019bfb7-->
::: {.slide title="La borne NWJ : estimations sans biais sur mini-lots"}

<!--en:c65e3e4e-->
[Linéariser le logarithme]{.kicker}

<!--en:32e320ee-->
Dans Donsker-Varadhan, le logarithme extérieur de $-\log \mathbb{E}_Q[e^T]$ rend les estimations sur mini-lots $\overline{T} - \log \overline{e^T}$ **biaisées par excès** (par l'inégalité de Jensen, $\mathbb{E}[\log \overline{e^T}] < \log \mathbb{E}[e^T]$). L'inégalité de tangente $\log Z \le Z/e$ (exacte en $Z = e$) linéarise le second terme pour donner la **borne NWJ** (Nguyen, Wainwright et Jordan, 2010) :

<!--en:6cec4214-->
- **Lien avec la dualité $f$-GAN de la §{sec_mdl-divergences-distances} :** écrire $e^{-1}\mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ montre que NWJ coïncide exactement avec la borne par critique de Fenchel-Young $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ pour $f(u) = u\log u$ ($f^*(t) = e^{t-1}$).

<!--en:94f2410a-->
- **Constante additive fixée :** contrairement à DV, décaler $T$ modifie $\log Z - Z/e$ ; NWJ atteint l'égalité $I(X; Y)$ de manière unique en $T^*(x, y) = 1 + \textrm{pmi}(x, y)$ (où $Z = \mathbb{E}_Q[e^{1+\textrm{pmi}}] = e$).

<!--en:9098c598-->
- **Sans biais mais à queues lourdes :** comme aucun $\log$ n'englobe l'espérance, les moyennes sur mini-lots de NWJ sont strictement sans biais, mais subissent la variance explosive $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$.

<!--en:b9391a22-->
::: {.slide title="InfoNCE : la recherche contrastive comme borne d'information mutuelle"}

<!--en:1f2858b1-->
[Classification softmax intra-lot]{.kicker}

<!--en:d678f137-->
Au lieu de moyenner une exponentielle non normalisée $e^{T(x, y)}$, **InfoNCE** (van den Oord et al., 2018) normalise $e^{T}$ *au sein* d'un sac de $N$ candidats : un partenaire positif $y_1 = y^+$ tiré selon $p(y \mid x)$ et $N - 1$ négatifs $y_{2:N}$ tirés i.i.d. selon $P_Y$ :

<!--en:1a3b8aba-->
- **Perte contrastive d'entropie croisée :**
  $$\mathcal{L}_{\textrm{NCE}} = -\mathbb{E}\!\left[\log\frac{e^{T(x, y^+)}}{e^{T(x, y^+)} + \sum_{j=2}^N e^{T(x, y_j)}}\right]$$

<!--en:794ad171-->
- **Minorant de l'information mutuelle :**
  $$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}} \le I(X; Y)$$

<!--en:af61d567-->
- Le softmax auto-normalisé maintient chaque terme de lot au plus égal à $\log N$ (le rapport $\gamma$ appartient à $(0, N]$).

<!--en:db2612d9-->
::: {.slide title="Démonstration en trois étapes du minorant InfoNCE"}

<!--en:a7e0578e-->
[Barber-Agakov sur un sac de N candidats]{.kicker}

<!--en:9fc3e11d-->
Pour un sac $V = (Y_1, \ldots, Y_N)$ avec $Y_1 = Y^+$ et $Y_{2:N} \sim P_Y^{\otimes(N-1)}$ :

<!--en:c209660c-->
- **Pourquoi cela fonctionne :** les négatifs indépendants n'ajoutent aucune information mutuelle ($I(X; V) = I(X; Y_1)$) et, par symétrie de permutation de $p(v) = \prod_j p_Y(y_j)$, la loi $q(v \mid x) = p(v)\frac{N e^{T(x,y_1)}}{\sum_j e^{T(x,y_j)}}$ est bien d'intégrale $1$.

<!--en:f0e73911-->
::: {.slide title="Pourquoi InfoNCE s'incurve progressivement sous son plafond ln N"}

<!--en:d921038d-->
[Analyse de l'écart pour le critique exact]{.kicker}

<!--en:143db7f7-->
La perte InfoNCE est minimisée par tout critique $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$. Substituer $T = \textrm{pmi}$ dans $\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}}$ révèle son écart exact en population :

<!--en:2d9cb14c-->
- **Approximation du minimum lisse :** dans la moyenne au dénominateur, les $N - 1$ négatifs indépendants ont chacun pour espérance $\mathbb{E}[e^{\textrm{pmi}(x, y_j)}] = 1$, tandis qu'une paire positive typique apporte $\frac{1}{N}e^{\textrm{pmi}(x, y^+)} \approx \frac{e^I}{N}$ :
  $$\hat{I}_{\textrm{NCE}} \approx I - \log\!\left(1 + \frac{e^I}{N}\right) = -\log\!\left(e^{-I} + \frac{1}{N}\right)$$

<!--en:fdc89362-->
- **Pourquoi InfoNCE s'infléchit tôt :** pile en $I = \log N$ (où $e^I/N = 1$), le positif et les $N-1$ négatifs contribuent à parts égales au dénominateur, laissant $\hat{I}_{\textrm{NCE}} \approx \log N - \ln 2$ (soit $0.69\text{ nats}$ sous le plafond).

<!--en:aa01da40-->
::: {.slide title="Simuler le plafond lisse d'InfoNCE en fonction de N"}

<!--en:4e179240-->
[Tailles du lot N = 16, 128, 1024]{.kicker}

<!--en:e3975872-->
Balayer la vraie valeur $I(X; Y) \in [0.25, 7]$ avec le critique exact $T^* = \textrm{pmi}$ pour $N \in \{16, 128, 1024\}$ confirme que chaque courbe suit le minimum lisse $-\log(e^{-I} + 1/N)$ à $0.1\text{ nat}$ près :

<!--en:a2e2ab40-->
::: {.slide title="Lots affamés et lots touchés dans les bornes DV et NWJ"}

<!--en:2e4ca39f-->
[Pourquoi les critiques non normalisés explosent au-dessus de ln N]{.kicker}

<!--en:183fb29f-->
- **Loterie des paires rares sous $P_X \otimes P_Y$ :** une paire plausible ($\textrm{pmi} \approx I$, poids $e^I$) survient par hasard avec probabilité $\sim e^{-I}$, de sorte qu'un lot de $N$ négatifs rencontre en moyenne $N e^{-I}$ telles paires.

<!--en:44682e3d-->
- **Lots affamés face aux lots touchés ($I > \log N \implies N e^{-I} < 1$) :** la plupart des lots sont *affamés* ($\overline{e^{\textrm{pmi}}} \ll 1$), poussant DV et NWJ à surestimer fortement $I$, tandis que les rares lots *touchés* explosent avec un écart-type $\sqrt{(e^{2I}-1)/N}$.

<!--en:ac57db4d-->
::: {.slide title="Comparer DV, NWJ et InfoNCE avec les critiques exacts"}

<!--en:acdaadf7-->
[Expérience des quartiles sur 200 lots]{.kicker}

<!--en:fb8067ed-->
L'évaluation de $200$ lots de taille $N = 128$ avec les critiques exacts montre que DV et NWJ se déstabilisent dès $I > 3$, tandis qu'InfoNCE conserve un écart interquartile inférieur à $0.1\text{ nat}$ :

<!--en:eef09ce0-->
::: {.slide title="Comparer DV, NWJ et InfoNCE avec les critiques exacts (suite)"}

<!--en:acdaadf7-2-->
[Expérience des quartiles sur 200 lots]{.kicker}

<!--en:d4e3693a-->
Les médianes et écarts interquartiles sous-jacents à la figure ; les deux dernières colonnes indiquent la part de lots dont les paires dépareillées ont une moyenne $e^{\textrm{pmi}} < 0.1$, et la part contenant une paire dépareillée avec $e^{\textrm{pmi}} \ge N$ :

<!--en:1b9f5953-->
::: {.slide title="Entraîner un critique contrastif à double encodeur"}

<!--en:1fab1f24-->
[Architecture séparable par produit scalaire]{.kicker}

<!--en:cdae6b2b-->
En pratique, $\textrm{pmi}(x, y)$ est inconnue. Des systèmes comme SimCLR et CLIP entraînent un **critique séparable à double encodeur** $T(x, y) = g(x)^\top h(y)$ muni de plongements $g, h : \mathcal{X} \to \mathbb{R}^d$, évaluant l'ensemble des $N \times N$ scores intra-lot en un seul produit matriciel ($2N$ passages dans l'encodeur au lieu de $N^2$) :

<!--en:2dee848c-->
::: {.slide title="Entraîner un critique contrastif à double encodeur (suite)"}

<!--en:1fab1f24-2-->
[Architecture séparable par produit scalaire]{.kicker}

<!--en:aa1701de-->
::: {.slide title="Entraîner le critique à double encodeur avec InfoNCE"}

<!--en:1fab1f24-3-->
[Architecture séparable par produit scalaire]{.kicker}

<!--en:7093700e-->
::: {.slide title="Dissocier l'erreur du critique de l'écart de la borne"}

<!--en:2fd8f035-->
[Critique appris face au critique exact selon la taille du lot]{.kicker}

<!--en:25e9cd56-->
L'évaluation conjointe du critique à double encodeur entraîné et du critique exact $\textrm{pmi}$ sur des lots mis de côté en $\rho = 0.99$ ($I = 1.96\text{ nats}$) sépare l'erreur d'approximation du réseau de l'écart intrinsèque de la borne :

<!--en:3be28ea1-->
- **Écart de la borne face au plafond de température :** le critique appris rejoint le critique exact à $0.02\text{ nats}$ près pour tout $N$, démontrant que la valeur $\approx 1.4\text{ nat}$ en $N = 8$ ($\ln 8 = 2.08 > 1.96$) résulte uniquement de l'écart de minimum lisse. De plus, pour une similarité cosinus $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau \in [-1/\tau, 1/\tau]$, l'écart maximal entre scores vaut $2/\tau$, imposant un second plafond $\hat{I}_{\textrm{NCE}} < 2/\tau$.

<!--en:70827540-->
::: {.slide title="Recommandations pratiques pour l'estimation et l'apprentissage d'IM"}

<!--en:d0ed0cf6-->
[Quand compter et quand borner]{.kicker}

<!--en:71d4d3a1-->
Comment choisir et interpréter un estimateur d'information mutuelle en recherche et en ingénierie ?

<!--en:f3a9c78a-->
- **Faible dimension ($d \le 2$) et dépendance modérée ($I \lesssim 4\text{ nats}$) :** utiliser les **plus proches voisins KSG** (ou les histogrammes de rangs en 1D) pour une mesure non paramétrique directe sans réglage, précise à $\sim 0.1\text{ nat}$ près.

<!--en:cd60349d-->
- **Représentations de grande dimension ($d \gg 2$) :** l'estimation directe est impossible en raison de la barrière $\mathcal{O}(\log n)$ de McAllester-Stratos et de la croissance exponentielle des boîtes. Utiliser **InfoNCE** avec de grands ensembles de négatifs $N$ et interpréter strictement $\log N - \mathcal{L}_{\textrm{NCE}}$ comme un minorant certifié.

<!--en:254624b7-->
- **Éviter les critiques exponentiels non normalisés (DV / NWJ) dès que $I \gtrsim \log N - 2$ :** leur capacité apparente à renvoyer des valeurs supérieures à $\log N$ sur des mini-lots est un artefact du biais par excès des lots affamés et d'un écart-type en $\mathcal{O}(e^I/\sqrt{N})$.

<!--en:e33d50bc-->
- **Plus d'information mutuelle ne signifie pas toujours meilleure représentation (Tschannen et al., 2020) :** l'exactitude en sonde linéaire aval dépend fortement des biais inductifs de l'encodeur et de la température $\tau$ du critique, culminant souvent sous des bornes plus lâches.

<!--en:1b461429-->
::: {.slide title="Vérification des acquis : KSG, température et écart de borne"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:75b69e39-->
Vérifier la maîtrise de l'estimation d'information mutuelle et des bornes contrastives :

<!--en:27ccffbc-->
1. **KSG sur des copies déterministes :** on exécute KSG avec $m = 5$ voisins sur $n = 2{,}000$ échantillons d'un couple continu vérifiant $Y = X \sim \mathcal{N}(0, 1)$ (vraie valeur $I(X; Y) = \infty$). Quelle valeur numérique KSG renvoie-t-il et pourquoi ?

<!--en:cbcd1e13-->
2. **Plafond de température cosinus :** dans SimCLR avec une taille du lot $N = 256$ et un critique cosinus $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau$ où $\mathrm{sim} \in [-1, 1]$, quelle est la valeur maximale possible de $\hat{I}_{\textrm{NCE}}$ avec un critique sans contrainte par rapport à la température $\tau = 0.5$ ?

<!--en:929db1fa-->
3. **Diagnostiquer un déficit contrastif :** sur un jeu de données où la vraie valeur est $I(X; Y) = 1.96\text{ nats}$, un critique InfoNCE entraîné à $N = 8$ ($\ln 8 = 2.08\text{ nats}$) affiche $\hat{I}_{\textrm{NCE}} = 1.40\text{ nats}$. Pourquoi reste-t-il $0.56\text{ nats}$ en dessous alors que $\ln 8 > 1.96$ ?

<!--en:bcce5d29-->
::: {.slide title="Vérification des acquis : KSG, température et écart de borne (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:87a3618e-->
1. **Plafond de KSG :** lorsque $Y = X$, la distance de Tchebychev conjointe coïncide avec la distance marginale, si bien que chaque bande marginale ne contient que les $m - 1 = 4$ points intérieurs à la boîte, renvoyant $\psi(2000) - \psi(5) = 6.09\text{ nats} \approx \ln(400)$.

<!--en:b6c0abeb-->
2. **Plafond de température face au plafond de lot :** un critique sans contrainte est plafonné à $\ln 256 = 5.55\text{ nats}$. Avec $\mathrm{sim} \in [-1, 1]$ et $\tau = 0.5$, les scores diffèrent d'au plus $2/\tau = 4$, d'où $\mathcal{L}_{\textrm{NCE}} \ge \ln(1 + 255 e^{-4}) = 1.74$ et $\hat{I}_{\textrm{NCE}} \le 5.55 - 1.74 = 3.81 < 2/\tau = 4\text{ nats}$ (la température bride avant la taille du lot).

<!--en:0c20f6ff-->
3. **Écart du minimum lisse :** même avec le critique exact $T^* = \textrm{pmi}$, le positif figure dans son propre dénominateur aux côtés de $N-1$ négatifs de moyenne $1$, ce qui donne $-\ln(e^{-1.96} + 1/8) = 1.33\text{ nats}$ : le déficit provient de l'écart intrinsèque de la borne, et non d'une défaillance du critique.

<!--en:a6666aae-->
::: {.slide title="Résumé : estimateurs et bornes de l'information mutuelle"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:309ab664-->
| Estimateur / borne | Formule mathématique | Plafond / échelle de variance | Régime optimal et écueil principal |

<!--en:5b7ce624-->
| **Histogramme / rangs** | $\sum_{i,j} \hat{p}_{ij}\log\frac{\hat{p}_{ij}}{\hat{p}_i\hat{p}_j}$ sur grille $b \times b$ | $\le \log b$ ; $b^{2d}$ cellules dans $\mathbb{R}^{2d}$ | Les rangs 1D sont invariants aux coordonnées ; échoue pour $d > 2$ |

<!--en:cb0a793c-->
| **Voisins KSG** | $\psi(m) + \psi(n) - \overline{\psi(n_x+1) + \psi(n_y+1)}$ | $\le \psi(n) - \psi(m) \approx \log(n/m)$ | Référence pour $d \le 2$ ; les boîtes couvrent $(m/n)^{1/(2d)}$ et échouent en grand $d$ |

<!--en:57adffc5-->
| **McAllester-Stratos** | Tout minorant à 95 % sans hypothèse $B(S_n)$ | $B(S_n) \le \mathcal{O}(\log n)$ ($\approx 2\log n$) | Prouve l'impossibilité de certifier un grand $I$ sans hypothèse de modèle |

<!--en:b34f0b35-->
| **Barber-Agakov** | $H(X) + \mathbb{E}_{P_{X,Y}}[\log q(x \mid y)]$ | Écart $\mathbb{E}_y[D_{\textrm{KL}}(p(\cdot\mid y) \| q(\cdot\mid y))]$ | Certifie $I \ge \log k - L$ pour les classifieurs ; exige $H(X)$ connue |

<!--en:7ca6d38b-->
| **DV (MINE) et NWJ** | $\mathbb{E}_P[T] - \log \mathbb{E}_Q[e^T]$ ; $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ | Sans plafond, mais $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I}-1$ | Les mini-lots affamés surestiment fortement dès que $I \gtrsim \log N$ |

<!--en:13837ea8-->
| **InfoNCE** | $\log N + \mathbb{E}\big[\log\frac{e^{T(x,y^+)}}{\sum_{j=1}^N e^{T(x,y_j)}}\big]$ | $\le \min(\log N, 2/\tau)$ ; $\approx -\log(e^{-I}+1/N)$ | Pilier à faible variance de SimCLR/CLIP ; sature en douceur à $\log N$ |
