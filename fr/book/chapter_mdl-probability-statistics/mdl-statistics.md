<!--en:7b3eabfb-->
# Statistique

<!--en:3e4889cc-->
Chaque modèle de ce livre finit par être jugé à l'aune d'un nombre calculé sur des données mises de côté : une exactitude de test, une perte de validation ou un score sur un banc d'essai. Nous avons tendance à traiter ce nombre comme une propriété intrinsèque du modèle, alors qu'il reflète aussi les exemples particuliers qui ont atterri par hasard dans le jeu de test. Supposons qu'un classifieur réponde correctement à 912 questions de test sur 1000, soit une exactitude de 91,2 %. Sur un autre ensemble de 1000 questions issues de la même source, il obtiendrait un score légèrement supérieur ou inférieur, de sorte que 91,2 % n'est en réalité qu'une réalisation d'une variable aléatoire. Supposons maintenant qu'un second modèle réponde correctement à 921 de ces mêmes questions. Est-il réellement meilleur, ou ce lot particulier de questions l'a-t-il simplement favorisé ?

<!--en:b700e944-->
La statistique répond à ce genre de questions en examinant comment une estimation fluctuerait sur l'ensemble des autres échantillons que nous n'avons jamais tirés. Ces fluctuations suivent une loi, la *distribution d'échantillonnage* de l'estimation, et tous les outils de cette section sont conçus pour la décrire ou raisonner à partir d'elle. Son centre et sa dispersion nous indiquent si une estimation vise systématiquement à côté de la cible et quelle est l'ampleur de son étalement. Un test d'hypothèse vérifie si une différence observée s'inscrit confortablement dans la dispersion que le seul hasard produirait. Un intervalle de confiance rassemble toutes les valeurs du paramètre que les données ne permettent pas d'exclure. Et lorsqu'aucune formule analytique ne décrit la distribution d'échantillonnage, le rééchantillonnage bootstrap la simule directement à partir des données disponibles.

<!--en:44be3e11-->
En apprentissage profond, ces outils sont essentiels parce que presque chaque décision d'ingénierie repose sur la comparaison de nombres bruités : quel modèle déployer, quel hyperparamètre l'emporte ou si une nouvelle idée a apporté un gain. Agir sur la foi d'un écart plus petit que son propre bruit ne vaut pas mieux qu'un tirage à pile ou face. Tandis que les sections précédentes de ce chapitre décrivaient le comportement des données lorsque la loi sous-jacente est connue, cette section procède en sens inverse, en transformant des données observées en estimations assorties de barres d'erreur honnêtes. Les données n'ont même pas besoin de provenir du monde extérieur. Lorsque nous approchons une espérance en moyennant des échantillons engendrés sur ordinateur (une estimation de Monte-Carlo), le résultat n'est qu'une moyenne empirique de plus, et la même théorie fournit sa barre d'erreur (:numref:`subsec_mdl-monte-carlo`). De même, l'exactitude de test se comporte comme une pièce lancée une fois par question ; la pièce des sections précédentes (9 faces en 13 lancers) réapparaîtra donc en chemin en guise de vérification élémentaire.

<!--en:9d7c5d8a-->
Si vous ne deviez retenir que trois idées de cette section, retenez celles-ci : l'erreur quadratique moyenne se décompose exactement en la somme du biais au carré et de la variance ; une valeur $p$ suit une loi uniforme lorsque l'hypothèse nulle est vraie ; et un intervalle de confiance n'est autre que l'ensemble des valeurs du paramètre qu'un test d'hypothèse ne rejette pas. En première lecture, vous pouvez parcourir rapidement les passages consacrés à la convergence des estimateurs et à la méthode delta. Gardez toutefois une mise en garde à l'esprit tout au long de la section : chaque garantie ci-dessous suppose que l'estimateur ou le test a été choisi *avant* d'examiner les données. À la fin de la section, nous verrons avec quelle facilité ces garanties s'effondrent lorsque tel n'est pas le cas.

<!--en:9627cba8-->
## Les estimateurs et leur distribution d'échantillonnage

<!--en:43ee10e4-->
Avant de pouvoir décider quel crédit accorder à cette exactitude de 91,2 %, il nous faut nommer avec précision la règle qui l'a produite et adopter un modèle probabiliste simple décrivant l'arrivée des questions de test.

<!--en:14eb52b4-->
### Les estimateurs et la proportion empirique

<!--en:c27cf192-->
Un *estimateur* est toute règle qui transforme un échantillon $x_1,\ldots,x_n$ en un nombre $\hat\theta_n$ destiné à approcher un paramètre inconnu $\theta$. La moyenne empirique, la médiane empirique et la fraction de bonnes réponses sur un jeu de test sont autant d'estimateurs. Comme les données sont aléatoires, $\hat\theta_n$ l'est aussi, et sa loi sur des échantillons répétés de taille $n$ est sa *distribution d'échantillonnage*.

<!--en:fe018916-->
Pour modéliser l'exactitude de test de notre classifieur, posons $x_i=1$ si le modèle répond correctement à la question $i$ et $x_i=0$ sinon. En supposant que les questions de test sont tirées indépendamment dans un grand vivier sur lequel l'exactitude réelle du classifieur vaut $\theta$, les variables indicatrices $x_i$ sont des variables aléatoires de Bernoulli i.i.d. de moyenne $\theta$. Notre estimation est la proportion empirique $\hat\theta$ de bonnes réponses parmi les $n$ questions. Par linéarité de l'espérance, $\mathbb{E}[\hat\theta]=\theta$ et, comme à la :numref:`sec_prob`, sa variance vaut $\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$. Autrement dit, la proportion empirique est centrée exactement sur l'exactitude réelle et son erreur typique décroît à la vitesse $1/\sqrt n$. En remplaçant $\theta=0.912$ et $n=1{,}000$, nous obtenons un écart-type de $\sqrt{0.912\cdot0.088/1000}\approx0.0090$, soit environ 0,9 point de pourcentage. D'après le théorème central limite, la distribution d'échantillonnage est étroitement approchée par une loi gaussienne, de sorte qu'environ 95 % des jeux de test donnent une exactitude située à $\pm1.8$ point de pourcentage de $\theta$.

<!--en:2374dd4c-->
Plutôt que de nous fier aux seules formules, nous pouvons observer directement cette distribution d'échantillonnage. Simulons 10 000 jeux de test indépendants de 1000 questions pour un classifieur dont l'exactitude réelle vaut $0.912$, puis vérifions la moyenne et la dispersion des exactitudes obtenues.

<!--en:3cf80c7f-->
Exactement comme la formule le prédisait, les exactitudes simulées se regroupent autour de $0.912$ avec un écart-type de $0.0090$. Ce nuage de 10 000 nombres, qui représente les exactitudes sur des jeux de test hypothétiques que nous n'avons jamais tirés, est l'objet sur lequel raisonnent tous les outils de cette section.

<!--en:4793216c-->
Revenons maintenant à notre second modèle, qui a répondu correctement à 921 questions. Si son score avait été mesuré sur un jeu de test distinct et indépendant de 1000 questions, l'écart observé de $0.009$ entre les deux exactitudes aurait un écart-type de $\sqrt{0.0090^2+0.0085^2}\approx0.012$, où $0.0085$ provient de l'évaluation de la même formule en $0.921$. Un écart de $0.009$ ne représente qu'environ 0,7 fois sa propre erreur type, ce qui est loin de suffire pour départager les deux modèles. Ici, toutefois, les deux modèles ont été évalués sur les *mêmes* 1000 questions. Nous verrons à la :numref:`subsec_mdl-paired-comparisons` à quel point la comparaison gagne en finesse dès que nous tirons parti de ce jeu de test partagé.

<!--en:78261cde-->
### Biais et variance

<!--en:1ce619a2-->
Un estimateur peut manquer la vérité de deux manières distinctes : il peut viser à côté de la cible en moyenne, ou se disperser largement autour de sa propre moyenne. Le *biais* de $\hat\theta_n$ mesure le premier type d'erreur, à savoir le décalage systématique entre la valeur moyenne de l'estimateur et le vrai paramètre :

<!--en:f0deca55-->
où l'espérance est prise sur le tirage aléatoire de l'échantillon. Lorsque le biais est nul pour toute valeur possible de $\theta$, nous disons que l'estimateur est *sans biais*. La *variance* mesure le second type d'erreur, c'est-à-dire l'ampleur des fluctuations de $\hat\theta_n$ autour de son propre centre, et sa racine carrée est l'*erreur type* :

<!--en:ee3ce9a8-->
En termes simples, le biais nous indique où les estimations atterrissent en moyenne, tandis que l'erreur type nous dit à quelle distance de cette moyenne se situe un tirage typique. Dans notre exemple d'exactitude, la proportion empirique a un biais égal à $0$ et une erreur type de $0.009$. Remarquez que la variance est mesurée autour de la propre moyenne de l'estimateur, et non autour de $\theta$ : une règle obstinée qui ignore complètement les données et renvoie toujours $0.5$ a une variance nulle, de sorte que toute son erreur provient du biais.

<!--en:3a027d2c-->
### La variance empirique

<!--en:93d6d93e-->
La proportion empirique est sans biais, ce qui pourrait laisser croire que l'absence de biais va de soi. Pourtant, un estimateur biaisé apparaît dès que nous tentons de calculer une erreur type à partir des données. L'erreur type d'une moyenne empirique dépend de la variance théorique $\sigma^2$, qui n'est presque jamais connue et doit être estimée sur le même échantillon. Le choix le plus naturel est la *variance par substitution*, moyenne des écarts quadratiques à la moyenne empirique $\bar x$ :

<!--en:0b64bdaa-->
Étonnamment, $s_0^2$ est systématiquement trop petite. Pourquoi ? Parce que $\bar x$ est l'unique point qui minimise la somme des carrés des écarts pour *cet* échantillon particulier. Mesurer les écarts par rapport à la vraie moyenne $\mu$, qui est un autre point, donne toujours une somme plus grande ; remplacer $\mu$ par $\bar x$ réduit donc le numérateur.

<!--en:082a5c5c-->
Le plus petit échantillon non trivial, $n=2$, rend l'ampleur de cette réduction évidente. Ici, la moyenne empirique est simplement le milieu de $x_1$ et $x_2$, si bien que les deux écarts valent $\pm(x_1-x_2)/2$, ce qui donne

<!--en:f07e6b6e-->
Comme $x_1$ et $x_2$ sont indépendantes de moyenne $\mu$ et de variance $\sigma^2$, leur différence $x_1-x_2$ est de moyenne $0$ et de variance $2\sigma^2$. Le membre de droite a donc pour espérance $\sigma^2$. Si nous divisons par $n=2$, nous obtenons $\sigma^2/2$ en moyenne, soit seulement la moitié de la vraie variance. En divisant au contraire par $n-1=1$, nous retrouvons $\sigma^2$ en moyenne. Fait remarquable, cette même correction par $n-1$ élimine le biais pour toute taille d'échantillon $n$.

<!--en:64e20ec2-->
**Proposition (variance empirique sans biais).** *Soient $x_1,\ldots,x_n$ des variables i.i.d. de moyenne $\mu$ et de variance finie $\sigma^2$, avec $n\ge2$. Alors*

<!--en:44a6ea0b-->
**Démonstration.** Pour comparer les écarts autour de $\bar x$ à ceux autour de $\mu$, écrivons $x_i-\bar x=(x_i-\mu)-(\bar x-\mu)$ et développons le carré. En utilisant $\sum_i(x_i-\mu)=n(\bar x-\mu)$ pour simplifier le double produit, nous obtenons

<!--en:7ad3f523-->
Le double produit vaut le double du dernier terme avec le signe opposé, de sorte que centrer en $\bar x$ plutôt qu'en $\mu$ retranche $n(\bar x-\mu)^2$ à la somme des carrés. Prenons maintenant l'espérance des deux membres. Chaque terme $\mathbb{E}[(x_i-\mu)^2]$ vaut $\sigma^2$, si bien que la première somme a pour espérance $n\sigma^2$. Par ailleurs, la moyenne empirique a pour variance $\sigma^2/n$, d'où $\mathbb{E}[n(\bar x-\mu)^2]=\sigma^2$. La somme des carrés des écarts a donc pour espérance $(n-1)\sigma^2$, et la division par $n-1$ donne $\mathbb{E}[s^2]=\sigma^2$. $\blacksquare$

<!--en:d4f11f51-->
Une façon commode de retenir ce facteur passe par les *degrés de liberté*. Les $n$ écarts $x_i-\bar x$ sont contraints d'avoir une somme nulle, de sorte que seuls $n-1$ d'entre eux peuvent varier librement : estimer $\bar x$ à partir des données consomme un degré de liberté. La variance par substitution $s_0^2$ présente un biais égal à $\frac{n-1}{n}\sigma^2-\sigma^2=-\sigma^2/n$, qui compte pour les petits $n$ et s'évanouit lorsque l'échantillon grandit.

<!--en:8eb90549-->
Une mise en garde mérite d'être soulignée : l'absence de biais ne survit pas aux transformations non linéaires. D'après l'inégalité de Jensen appliquée à la fonction racine carrée concave, $\mathbb{E}[s]\le\sqrt{\mathbb{E}[s^2]}=\sigma$, avec inégalité stricte dès que $s$ n'est pas constante. Pour des données gaussiennes en $n=2$, l'écart-type empirique vaut $s=|x_1-x_2|/\sqrt2$, dont l'espérance est $\mathbb{E}[s]=\sigma\sqrt{2/\pi}\approx0.80\,\sigma$. Ainsi, prendre la racine carrée d'une estimation sans biais de la variance sous-estime encore l'écart-type de 20 % en moyenne.

<!--en:b9cc5622-->
Dans les bibliothèques numériques, vous choisissez entre ces deux dénominateurs grâce à un argument de perte de degrés de liberté : `np.var(x, ddof=0)` divise par $n$, tandis que `np.var(x, ddof=1)` divise par $n-1$.

<!--en:76077a21-->
### La décomposition biais-variance

<!--en:3b8be72c-->
Pour voir le biais et la variance interagir, construisons un estimateur qui sacrifie délibérément l'un au profit de l'autre. Supposons que nous observions $n=30$ mesures bruitées $x_i\sim\mathcal N(\theta,\sigma^2)$ avec $\theta=1$ et $\sigma=4$. La moyenne empirique ordinaire $\bar x$ est sans biais, de variance $\sigma^2/n=16/30\approx0.533$ (erreur type $0.73$). Considérons maintenant la *moyenne rétrécie* $c\,\bar x$ pour un facteur $0<c<1$, qui attire la moyenne empirique vers $0$. Ce rappel vers zéro introduit un biais de $c\theta-\theta=(c-1)\theta$, mais il comprime aussi la variance à $c^2\sigma^2/n$. En $c=0.65$, le biais vaut $-0.35$, tandis que l'erreur type chute nettement de $0.73$ à $0.47$. La :numref:`fig_mdl-sampling-distribution` montre les deux distributions d'échantillonnage côte à côte.

<!--en:a261a77d-->
![Distributions d'échantillonnage de deux estimateurs de $\theta=1$ à partir de 30 tirages de $\mathcal N(1,16)$. À gauche : la moyenne empirique $\bar x$, de biais 0 et d'erreur type 0,73. À droite : la moyenne rétrécie $0.65\,\bar x$, de biais $-0.35$ et d'erreur type 0,47. Le biais est le décalage du centre par rapport à $\theta$ ; l'erreur type est la largeur.](../img/mdl-prob-sampling-distribution.svg)

<!--en:e5f6cee1-->
Quel estimateur est réellement le meilleur ? La moyenne rétrécie est systématiquement décalée par rapport à la cible, mais comme elle se disperse beaucoup moins, un tirage unique de cet estimateur tombe souvent plus près de $\theta$ que ne le fait $\bar x$. Pour trancher la comparaison, il nous faut un critère unique qui tienne compte simultanément des deux erreurs. L'*erreur quadratique moyenne* (MSE) est la moyenne du carré de la distance entre l'estimateur et le vrai paramètre :

<!--en:583bd0ff-->
Fort opportunément, l'erreur quadratique moyenne se décompose exactement selon les deux grandeurs que nous venons de définir.

<!--en:d7c15436-->
**Proposition (décomposition biais-variance).** *Si $\hat\theta_n$ est de variance finie, alors*

<!--en:17beb657-->
**Démonstration.** Notons $m=\mathbb{E}[\hat\theta_n]$ le centre de l'estimateur, puis ajoutons et retranchons $m$ à l'intérieur du carré :

<!--en:53116c37-->
Prenons maintenant l'espérance terme à terme. Le premier terme donne $\textrm{Var}(\hat\theta_n)$ et le troisième est la constante $\textrm{Bias}(\hat\theta_n)^2$. Le double produit s'annule parce que $m-\theta$ est une constante et que $\mathbb{E}[\hat\theta_n-m]=0$ par définition de $m$. $\blacksquare$

<!--en:52a64ccb-->
Il existe une belle interprétation géométrique de cette identité : c'est le théorème de Pythagore déguisé. Si nous traitons les variables aléatoires comme des vecteurs munis du produit scalaire $\langle U,V\rangle=\mathbb{E}[UV]$, alors la fluctuation centrée $\hat\theta_n-m$ est orthogonale à toute constante $a$, puisque $\langle\hat\theta_n-m,\,a\rangle=a\,\mathbb{E}[\hat\theta_n-m]=0$. Écrire l'erreur totale $\hat\theta_n-\theta$ comme la somme de cette fluctuation et du biais constant $m-\theta$ la décompose donc en deux côtés perpendiculaires de longueurs $\textrm{se}$ et $|\textrm{Bias}|$, dont la somme des carrés des longueurs égale le carré de l'hypoténuse $\textrm{MSE}$. De ce point de vue, $\mathbb{E}[X]$ est la projection orthogonale de $X$ sur le sous-espace des constantes, exactement la projection rencontrée à la :numref:`sec_mdl-geometry-linear-algebraic-ops` où l'espérance joue le rôle du produit scalaire. La :numref:`fig_mdl-stat-mse-triangle` illustre ce triangle rectangle.

<!--en:9fec67e3-->
![La décomposition biais-variance vue comme le théorème de Pythagore pour des estimateurs de $\theta=1$ à partir de 30 tirages de $\mathcal N(1,16)$. Chaque estimateur a pour abscisse $|\textrm{bias}|$ et pour ordonnée $\textrm{se}$, de sorte que sa distance à l'origine vaut $\sqrt{\textrm{MSE}}$. Rétrécir $\bar x$ en $0.65\,\bar x$ ajoute un côté horizontal de 0,35 mais ramène le côté vertical de 0,73 à 0,47 et réduisant l'hypoténuse à 0,59 et plaçant l'estimateur à l'intérieur du cercle en tirets des estimateurs aussi précis que $\bar x$. La médiane empirique est sans biais mais se situe hors du cercle.](../img/mdl-prob-stat-mse-triangle.svg)

<!--en:4cc01fb7-->
Munis de cette décomposition, nous pouvons classer quantitativement les estimateurs. Pour notre problème à 30 observations, la formule prédit une erreur quadratique moyenne de $0.533$ pour la moyenne empirique (entièrement due à la variance) et de $0.123+0.225=0.348$ pour la moyenne rétrécie $0.65\,\bar x$. Qu'en est-il de la médiane empirique ? Par symétrie de la loi gaussienne, elle est sans biais, même si nous ne disposons pas encore d'une formule pour sa variance. Simulons 10 000 jeux de données de taille 30 et comparons empiriquement les trois estimateurs.

<!--en:c57421f9-->
Pour chaque estimateur de `estimates`, nous calculons maintenant son biais au carré empirique, sa variance et sa MSE totale sur les 10 000 jeux de données simulés, puis nous comparons la somme $\textrm{Bias}^2 + \textrm{Var}$ à nos prédictions analytiques :

<!--en:e1edcad2-->
La simulation confirme les formules : la moyenne empirique présente une MSE proche de $0.53$, tandis que la moyenne rétrécie s'établit à $0.12+0.23=0.35$. La médiane empirique ferme la marche autour de $0.80$ ; bien qu'elle soit sans biais, sa variance est environ une fois et demie celle de $\bar x$. Retenez la leçon : un estimateur biaisé peut nettement surpasser un estimateur sans biais, et l'absence de biais ne garantit nullement la précision.

<!--en:8bbb1b7c-->
### La moyenne rétrécie et le compromis

<!--en:8071f20b-->
Cette comparaison soulève immédiatement une question pratique : quelle quantité de biais devons-nous accepter en échange d'une variance réduite ? Pour la moyenne rétrécie $c\,\bar x$, nous pouvons résoudre ce compromis sous forme analytique. En reportant son biais et sa variance dans l':eqref:`eq_mdl-bias-variance`, nous obtenons

<!--en:7a17c401-->
À mesure que nous rapprochons $c$ de zéro, le carré du biais augmente tandis que la variance diminue. En dérivant par rapport à $c$ et en posant $-2(1-c)\theta^2+2c\,\sigma^2/n=0$, nous obtenons le facteur de rétrécissement optimal ainsi que son erreur minimale :

<!--en:5918f931-->
Remarquez que le rétrécissement optimal bat toujours la moyenne empirique non rétrécie, et qu'il est d'autant plus utile que le bruit $\sigma^2/n$ est grand devant le signal $\theta^2$. Avec les valeurs de notre fil conducteur ($\theta=1$, $\sigma=4$, $n=30$), la formule donne $c^\star=1/1.533\approx0.65$, le facteur que nous avions choisi plus haut, et abaisse la MSE de $0.533$ à $0.348$. La :numref:`fig_mdl-bias-variance-u-curve` trace les deux composantes de l'erreur et leur somme en fonction de $c$. Ici, la courbe en U classique est exacte, puisqu'elle n'est autre que la somme d'une parabole décroissante et d'une parabole croissante.

<!--en:7d91e984-->
![Biais au carré et variance de la moyenne rétrécie $c\,\bar x$ en fonction de $c$, pour $\theta=1$, $\sigma=4$ et $n=30$. Leur somme, la MSE, atteint son minimum en $c^\star\approx0.65$, descendant à 0,35 contre 0,53 pour la moyenne empirique non rétrécie en $c=1$.](../img/mdl-prob-bias-variance-u-curve.svg)

<!--en:d95323c6-->
Il y a bien sûr un écueil : $c^\star$ dépend du paramètre inconnu $\theta$, de sorte que nous ne pouvons pas le calculer directement à partir des données. Pire encore, fixer un facteur de rétrécissement sans connaître $\theta$ peut se retourner lourdement contre nous. Si la vraie moyenne valait $\theta=10$, conserver $c=0.65$ engendrerait un biais de $-3.5$ et une MSE de $12.25+0.23\approx12.5$, soit plus de vingt fois pire que la valeur $0.533$ de $\bar x$. Rétrécir vers $0$ n'aide que lorsque la vérité se trouve réellement au voisinage de $0$. L'exercice :exref:`ex_mdl-statistics-shrinking-mean` explore ce qui se passe lorsque nous injectons une estimation de $\theta$ dans $c^\star$, et l'exercice :exref:`ex_mdl-statistics-stein` révèle une surprise célèbre : en dimension trois ou plus, un rétrécissement analogue guidé par les données bat la moyenne empirique pour *toute* valeur de $\theta$.

<!--en:f6ac78f2-->
Ce même compromis biais-variance régit la prédiction supervisée. En toute entrée fixée $x$, la prédiction $\hat f(x)$ d'un modèle entraîné sur un jeu de données aléatoire est un estimateur de la vraie fonction de régression $f^*(x)$. Son erreur quadratique espérée sur une nouvelle étiquette est égale à la MSE de cet estimateur augmentée de la variance irréductible du bruit d'étiquetage (:numref:`sec_generalization_basics`). Dans de nombreuses familles de modèles, accroître la souplesse réduit le biais tout en augmentant la variance, et la régularisation agit sensiblement comme le facteur de rétrécissement $c$ :cite:`Geman.Bienenstock.Doursat.1992`. Gardez néanmoins à l'esprit que l'erreur de test des modèles surparamétrés modernes ne décrit pas toujours une simple courbe en U : au-delà du seuil d'interpolation où un modèle ajuste exactement ses données d'entraînement, l'erreur de test peut redescendre une seconde fois (:numref:`subsec_mdl-double-descent-example`).

<!--en:5f5d149f-->
### Convergence et efficacité

<!--en:8807af35-->
Le biais et la variance évaluent un estimateur à une taille d'échantillon fixée $n$. Une tout autre question consiste à savoir ce qu'il advient à mesure que nous accumulons de plus en plus de données : l'estimation finit-elle par se verrouiller sur la vérité ? Nous disons qu'un estimateur $\hat\theta_n$ est *convergent* s'il *converge en probabilité* vers $\theta$, c'est-à-dire si

<!--en:26b82330-->
ce que l'on note $\hat\theta_n\xrightarrow{P}\theta$. Intuitivement, pour toute tolérance $\varepsilon>0$, la probabilité de s'écarter de $\theta$ de plus de $\varepsilon$ tend vers zéro lorsque la taille de l'échantillon grandit.

<!--en:53908f02-->
La décomposition biais-variance nous offre un moyen rapide de vérifier la convergence d'un estimateur. En appliquant l'inégalité de Markov (:numref:`sec_mdl-random_variables`) à la variable aléatoire positive $(\hat\theta_n-\theta)^2$ avec le seuil $\varepsilon^2$, nous majorons directement la probabilité d'une grande erreur par la MSE :

<!--en:13ec8c50-->
Par conséquent, si le biais et la variance tendent tous deux vers zéro lorsque $n\to\infty$, l'estimateur est assuré d'être convergent. Aucune des deux conditions ne suffit à elle seule. Ne conserver que la première observation, $\hat\theta_n=x_1$, fournit un estimateur sans biais pour tout $n$, mais sa variance reste figée à $\sigma^2$, de sorte qu'il ne converge jamais. Inversement, $\bar x+1$ a une variance $\sigma^2/n\to0$, mais converge vers une valeur erronée. La variance par substitution $s_0^2$ illustre le juste milieu : bien qu'elle soit biaisée pour tout $n$ fini, son biais $-\sigma^2/n$ et sa variance (en supposant un moment d'ordre quatre fini) s'annulent tous deux lorsque $n$ croît, si bien qu'elle est convergente.

<!--en:4c98a95a-->
L'application de cette borne à la moyenne empirique livre le résultat fondamental sur lequel repose toute prise de moyenne.

<!--en:2822b65a-->
**Proposition (loi faible des grands nombres).** *Si $x_1,\ldots,x_n$ sont i.i.d. de moyenne $\mu$ et de variance finie $\sigma^2$, alors la moyenne empirique $\bar x_n=\frac1n\sum_{i=1}^n x_i$ vérifie*

<!--en:f36d634f-->
**Démonstration.** Par linéarité de l'espérance, $\mathbb{E}[\bar x_n]=\mu$, donc le biais est nul. Comme les variables sont indépendantes, la variance de leur somme est la somme de leurs variances, ce qui donne $\textrm{Var}(\bar x_n)=n\sigma^2/n^2=\sigma^2/n$. En remplaçant $\textrm{MSE}=\sigma^2/n$ dans la borne de Markov ci-dessus, nous obtenons l'inégalité voulue, dont le membre de droite tend vers zéro lorsque $n\to\infty$. $\blacksquare$

<!--en:708e6d6f-->
En réalité, la loi reste valable sous l'hypothèse plus faible d'une espérance finie $\mathbb{E}|x_1|<\infty$, même si la démonstration est plus longue :cite:`Wasserman.2013`. Ce théorème élémentaire soutient une grande partie de l'apprentissage automatique : il explique pourquoi l'estimation de Monte-Carlo d'une intégrale converge, pourquoi l'exactitude sur un grand jeu de test reflète l'exactitude réelle et pourquoi la perte moyenne d'entraînement suit la perte espérée. Cela dit, la borne elle-même est assez lâche. Pour notre classifieur exact à 91,2 % sur 1000 questions, elle garantit seulement que l'exactitude de test s'écarte de $\theta$ de plus de 3 points de pourcentage avec une probabilité d'au plus $0.0803/(1000\cdot0.03^2)\approx0.09$, alors que l'approximation gaussienne situe cette probabilité près de $0.001$. Sa véritable force réside dans sa généralité : elle ne suppose rien au-delà d'une variance finie. Dans la :numref:`sec_mdl-concentration-generalization`, nous établirons des bornes beaucoup plus serrées lorsque des hypothèses de queue plus fortes sont vérifiées.

<!--en:b667d19f-->
La convergence n'est qu'un prérequis minimal ; elle ne départage pas deux estimateurs convergents. Parmi les estimateurs sans biais, celui dont la variance est la plus petite est le plus *efficace*, au sens où il atteint la même précision avec moins d'échantillons. Pour des données gaussiennes, la moyenne empirique et la médiane empirique sont toutes deux sans biais pour $\mu$, mais pour $n$ grand la variance de la médiane vaut environ $\frac{\pi}{2}\,\sigma^2/n$ (exercice :exref:`ex_mdl-statistics-median-se`). La médiane requiert donc environ $\pi/2\approx1.57$ fois plus de données pour égaler l'erreur type de la moyenne, ce qui lui confère une efficacité de $2/\pi\approx64\%$. Notre simulation en $n=30$ laissait déjà entrevoir ce rapport : $0.80$ contre $0.53$. À l'inverse, la proportion empirique atteint la plus petite variance possible parmi tous les estimateurs sans biais d'un paramètre de Bernoulli, une limite inférieure fondamentale appelée borne de Cramér-Rao (:numref:`subsec_mdl-cramer-rao`).

<!--en:855dbc7b-->
### Estimation de Monte-Carlo

<!--en:3fc181ac-->
Jusqu'ici, nos échantillons provenaient de données extérieures : questions de test, mesures bruitées ou exécutions d'entraînement. Or la loi des grands nombres est indifférente à l'origine des échantillons, ce qui transforme la moyenne empirique en un puissant outil de calcul. La plupart des espérances rencontrées en apprentissage profond (une perte espérée, une constante de normalisation ou le gradient de l'une ou de l'autre) sont des intégrales sans expression analytique, s'étendant souvent sur des milliers de dimensions où les grilles numériques sont d'un coût prohibitif. Même lorsqu'il est impossible de construire une grille, nous pouvons généralement tirer des échantillons. L'idée remonte aux tout premiers ordinateurs électroniques :cite:`Metropolis.Ulam.1949` : pour approcher $\mathbb{E}[g(X)]$ pour une variable aléatoire $X$ de densité $p$, on tire des échantillons indépendants $x_1,\dots,x_n$ selon $p$ et l'on fait la moyenne des valeurs de la fonction :

<!--en:791ea291-->
Vous pouvez voir une estimation de **Monte-Carlo** comme une somme de Riemann dont les points d'évaluation sont choisis au hasard avec un poids uniforme $1/n$, ce qui place automatiquement davantage de points là où la densité $p$ est élevée. D'après la loi des grands nombres de l':eqref:`eq_mdl-lln`, cette moyenne est sans biais et converge vers $\mathbb{E}[g(X)]$ lorsque $n\to\infty$. Sa vitesse de convergence est gouvernée par sa variance : si $X_1,\dots,X_n$ sont i.i.d. de densité $p$ et si $\sigma^2=\textrm{Var}(g(X))$ est finie, alors

<!--en:9a72057b-->
Il n'y a rien de mathématiquement nouveau ici : ce n'est que la variance $\sigma^2/n$ d'une moyenne empirique issue de la loi des grands nombres, où $g(X_i)$ joue le rôle de $x_i$ (:numref:`sec_mdl-joint-distributions`). Ce qui est remarquable, c'est la conséquence. La racine de l'erreur quadratique moyenne décroît en $\sigma/\sqrt n$. À première vue, c'est lent : gagner une décimale supplémentaire de précision exige 100 fois plus d'échantillons. Mais la dimension de $x$ n'apparaît jamais dans l'exposant, et cette indépendance vis-à-vis de la dimension est toute la raison pour laquelle l'échantillonnage fonctionne en grande dimension. La seule exigence essentielle est une variance finie ; comme nous l'avons vu à la :numref:`sec_mdl-random_variables`, des queues lourdes peuvent faire dérailler une moyenne (voir l'exercice :exref:`ex_mdl-random-variables-heavy-tail-averages`).

<!--en:bd13e2ba-->
Comparons cela à une grille déterministe. Atteindre un pas de grille $\epsilon$ en dimension $d$ nécessite $N=\epsilon^{-d}$ points d'évaluation. La méthode des rectangles à gauche de la :numref:`sec_mdl-integral_calculus` commet une erreur proportionnelle à $\epsilon=N^{-1/d}$, et une règle d'ordre deux telle que la *méthode du point milieu* (qui évalue chaque cellule en son centre) améliore cette vitesse en $\epsilon^2=N^{-2/d}$. La méthode de Monte-Carlo, quant à elle, conserve sa vitesse en $N^{-1/2}$ quelle que soit la dimension. En dimension un, la grille du point milieu l'emporte aisément ; en $d=4$, les exposants sont à égalité ; dès $d=10$, la grille ralentit à $N^{-1/5}$ tandis que Monte-Carlo converge toujours en $N^{-1/2}$. Bien que le numérateur $\sigma$ puisse encore croître avec $d$, l'exposant ne se dégrade jamais (exercice :exref:`ex_mdl-integral-calculus-grids-monte-carlo`).

<!--en:fc6c3a9c-->
Observons cette vitesse en $1/\sqrt n$ à l'œuvre sur une intégrale concrète : $\int_0^1e^{-x^2}dx=\mathbb{E}[e^{-U^2}]$ pour $U$ uniforme sur $[0,1]$. Sa valeur exacte est $\tfrac{\sqrt\pi}2\operatorname{erf}(1)=0.746824$. Ci-dessous, nous suivons la moyenne cumulée au fil des puissances de dix, en comparant l'erreur réelle à l'échelle prédite $\sigma/\sqrt n$, où $\sigma=\mathrm{sd}(e^{-U^2})\approx0.2$ est estimé à partir des échantillons.

<!--en:1e476f83-->
Les erreurs observées suivent de près l'échelle prédite $\sigma/\sqrt n$, bien que chaque ligne ne reste qu'une réalisation aléatoire unique : une erreur isolée dépasse rarement $\sigma/\sqrt n$ d'un facteur supérieur à deux ou trois, et descend parfois nettement en dessous. Pour visualiser le comportement continu de l'erreur en fonction de la taille de l'échantillon, traçons une moyenne cumulée pour 200 valeurs de $n$ espacées logarithmiquement à côté de la racine de l'erreur quadratique moyenne calculée sur 200 exécutions indépendantes, qui correspond exactement à la grandeur prédite par l':eqref:`eq_mdl-mc-variance`.

<!--en:1bb9ef08-->
Notez la différence entre les deux courbes. Une moyenne cumulée unique oscille au-dessus et au-dessous de la droite théorique parce que ses valeurs pour des $n$ voisins partagent presque tous les mêmes échantillons, et elle plonge brusquement chaque fois que l'erreur franchit zéro. À l'inverse, la racine de l'erreur quadratique moyenne moyennée sur 200 exécutions indépendantes reste à moins de 20 % environ de $\sigma/\sqrt n$ pour tout $n$, décroissant régulièrement avec une pente de $-\tfrac12$ sur les quatre ordres de grandeur.

<!--en:3eb1c7e2-->
## Les tests d'hypothèses

<!--en:ae38a93e-->
Une barre d'erreur nous indique le degré d'incertitude d'une estimation isolée, mais la plupart des décisions en apprentissage automatique en comparent deux : une nouvelle architecture, un nouvel optimiseur ou une astuce de régularisation ont-ils réellement battu la référence ? Dans cette sous-section, nous construisons d'abord de toutes pièces un test de comparaison par simulation, puis nous établissons son pendant analytique avant de demander quelle quantité de données une expérience requiert pour détecter de manière fiable un gain réel.

<!--en:5b2aff34-->
### Comparaison de deux modèles

<!--en:65471322-->
L'entraînement d'un réseau de neurones est intrinsèquement aléatoire : l'initialisation des poids, le brassage des données et les masques de dropout varient tous avec la graine aléatoire, de sorte qu'exécuter deux fois exactement le même script d'entraînement produit des exactitudes de test légèrement différentes. Supposons que nous entraînions le modèle A et le modèle B sur 20 graines chacun et que nous relevions leurs exactitudes de test. Imaginons que le bruit d'une graine à l'autre décale une exécution isolée d'environ un point de pourcentage, tandis que le modèle B est réellement meilleur de 0,8 point de pourcentage. Au seul vu de ces 40 nombres, pouvons-nous affirmer que B est meilleur ? Le résumé naturel est la différence entre les deux exactitudes moyennes, qui nous servira de *statistique de test*.

<!--en:920bacf2-->
Tout test d'hypothèse commence par énoncer l'affirmation sceptique qu'il cherche à réfuter. Ici, l'*hypothèse nulle* $H_0$ affirme que les deux listes d'exactitudes proviennent de la même loi, de sorte que les deux modèles obtiennent en moyenne les mêmes performances. L'*hypothèse alternative* $H_A$ affirme que leurs lois diffèrent. Nous posons alors la question suivante : si $H_0$ était vraie, à quel point serait-il surprenant d'observer un écart au moins aussi grand que le nôtre ? Si un tel écart était très improbable sous l'effet du seul hasard, nous *rejetons* $H_0$ ; sinon, nous *ne la rejetons pas*. Cette formulation asymétrique est voulue : ne pas rejeter $H_0$ ne prouve pas que les modèles sont égaux, tout comme un verdict de « non-culpabilité » au tribunal ne prouve pas l'innocence.

<!--en:1f4c3ada-->
### Le test de permutation

<!--en:21d68828-->
Pour juger si un écart observé est surprenant sous $H_0$, il nous faut connaître sa loi lorsque $H_0$ est vérifiée, appelée *loi sous l'hypothèse nulle*. Fait remarquable, nous pouvons construire cette loi directement à partir des données sans supposer la normalité ni aucune autre forme paramétrique, à l'aide d'un *test de permutation* :cite:`Fisher.1935`. La logique est simple : si les deux listes provenaient réellement de la même loi, les étiquettes « A » et « B » ne porteraient aucune information. Toute réaffectation des 40 nombres en deux groupes de 20 aurait été tout aussi probable que la répartition observée. En mélangeant les étiquettes, en recalculant l'écart des moyennes et en répétant l'opération $R$ fois, nous dressons la carte des écarts que produit le pur hasard. La fonction auxiliaire ci-dessous vectorise d'un seul coup les $R$ mélanges et compte combien de fois un écart mélangé est au moins aussi grand en valeur absolue que l'écart observé.

<!--en:8dc0739c-->
Inclure l'étiquetage observé parmi les $R+1$ mélanges fournit la *valeur $p$* :

<!--en:36c7221a-->
qui estime la probabilité, sous $H_0$, d'observer un écart au moins aussi extrême que celui que nous avons effectivement constaté. Une valeur $p$ minuscule signifie qu'un écart aussi important se produirait rarement si les étiquettes étaient dépourvues de sens. Remarquez que cette valeur $p$ est *bilatérale* : les grands écarts dans un sens comme dans l'autre plaident contre $H_0$. (Si nous demandions uniquement si B bat A, un test unilatéral ne compterait que les écarts mélangés au moins aussi grands que l'écart positif observé.)

<!--en:882d0c79-->
Avant d'examiner les données, nous nous fixons un *seuil de significativité* $\alpha$, par convention $\alpha=0.05$, et convenons de rejeter $H_0$ dès que $p\le\alpha$. Exécutons une expérience simulée avec les valeurs ci-dessus pour voir le test à l'œuvre.

<!--en:ee82cc90-->
Comme chaque expérience tire de nouvelles graines, l'écart observé fluctue autour de la vraie valeur $0.008$ d'une exécution à l'autre. Dans la plupart des exécutions, $p$ passe sous $0.05$ et le test rejette $H_0$, mais dans une minorité notable de cas il ne rejette pas, comme cela peut se produire ici. Avec un point de pourcentage entier de bruit lié aux graines, 20 graines par modèle ne suffisent pas toujours à déceler un gain de 0,8 point. Nous mesurerons bientôt précisément la fréquence de ce phénomène et verrons qu'il reflète la taille d'échantillon de l'expérience plutôt qu'un défaut du test.

<!--en:e0791c8d-->
Tracer un histogramme des écarts mélangés à côté de l'écart observé (et de son symétrique négatif) nous permet de visualiser la loi sous l'hypothèse nulle.

<!--en:4cc8a21b-->
Bien que le test de permutation n'ait rien supposé quant à la forme des données, les écarts mélangés dessinent une courbe en cloche régulière centrée en zéro, l'écart observé tombant typiquement dans l'une des queues. Mieux encore, exactement la même recette s'applique à *n'importe quelle* statistique résumant deux groupes : différence de médianes, de taux d'erreur ou de pertes de validation. (Lorsqu'on compare des moyennes sous forme analytique, son pendant classique est le test $t$ de Welch.) Tout test d'hypothèse obéit à la même discipline : énoncer $H_0$ et $H_A$, fixer $\alpha$ et choisir une taille d'échantillon suffisante pour détecter un effet pertinent, puis seulement recueillir les données, calculer la valeur $p$ et rejeter $H_0$ si $p\le\alpha$.

<!--en:2ade0f15-->
### Le test $z$

<!--en:951e309a-->
Tandis que le mélange construit empiriquement la loi sous l'hypothèse nulle, supposer des données gaussiennes de variance connue nous livre des formules analytiques tant pour la valeur $p$ que pour le taux de détection. Supposons que $x_1,\ldots,x_n$ soient i.i.d. selon $\mathcal N(\mu,\sigma^2)$ avec $\sigma$ connu, et que nous souhaitions tester $H_0\!:\mu=0$. Nous réduisons la moyenne empirique par son erreur type afin de former la statistique de test

<!--en:cca82d0e-->
Sous $H_0$, $\bar x\sim\mathcal N(0,\sigma^2/n)$, de sorte que $T$ suit une loi normale centrée réduite. Notons $\Phi$ la fonction de répartition de la loi normale centrée réduite et $z_q$ son quantile d'ordre $q$, défini par $\Phi(z_q)=q$ (par exemple, $z_{0.975}\approx1.96$). La valeur $p$ bilatérale vaut $2(1-\Phi(|T|))$, si bien que la condition $p\le\alpha$ équivaut à $|T|\ge z_{1-\alpha/2}$. Au seuil $\alpha=0.05$, nous rejetons $H_0$ dès que la moyenne empirique tombe à plus de $1.96$ erreur type de $0$. La :numref:`fig_mdl-statistical_significance` met en évidence ces deux queues de rejet.

<!--en:922bf473-->
![Région de rejet du test $z$ bilatéral au seuil $\alpha=0.05$. Sous $H_0$, la statistique centrée réduite suit une loi normale centrée réduite : la région centrale concentre la probabilité $1-\alpha=0.95$, tandis que les deux queues au-delà de $\pm1.96$ totalisent $\alpha$. Observer une statistique dans l'une ou l'autre queue serait rare sous $H_0$, si bien que l'on rejette $H_0$.](../img/mdl-prob-significance.svg)

<!--en:4d7732eb-->
Notre comparaison de deux modèles admet une version directe de ce test à deux échantillons. Avec $k$ graines indépendantes par modèle et un écart-type $\sigma$ par graine, l'écart des moyennes $\bar x_B-\bar x_A$ a pour variance $2\sigma^2/k$, de sorte que $T=(\bar x_B-\bar x_A)/(\sigma\sqrt{2/k})$ suit une loi normale centrée réduite sous $H_0$. En remplaçant $\sigma=0.01$ et $k=20$, nous obtenons une erreur type de $0.0032$ pour l'écart. Une amélioration réelle de $0.008$ se situe donc à $2.5$ erreurs types au-dessus de zéro, au-delà du seuil de $1.96$, mais sans marge confortable.

<!--en:827424d9-->
### Deux espèces d'erreur et la puissance

<!--en:becf5cb2-->
Tout test d'hypothèse peut se tromper de deux manières, et un bon protocole expérimental maîtrise les deux. Une *erreur de première espèce* (ou faux positif) survient lorsque nous rejetons une hypothèse $H_0$ vraie, en revendiquant une amélioration inexistante. Une *erreur de seconde espèce* (ou faux négatif) survient lorsque nous ne rejetons pas une hypothèse $H_0$ fausse, passant à côté d'une amélioration réelle. Leurs probabilités sont

<!--en:27e11e54-->
où $\beta$ est évaluée pour une hypothèse alternative précise, telle qu'un écart réel de 0,8 point de pourcentage. Le complémentaire $1-\beta$ est appelé la *puissance* du test : c'est la probabilité que l'expérience détecte effectivement cet effet réel. La :numref:`fig_mdl-type-i-ii-matrix` résume les quatre issues possibles.

<!--en:abc13f8b-->
![La matrice de décision $2\times 2$ d'un test d'hypothèse, montrant les décisions correctes sur la diagonale, l'erreur de première espèce (taux $\alpha$) et l'erreur de seconde espèce (taux $\beta$) hors diagonale, ainsi que la puissance statistique ($1-\beta$) dans la case du rejet correct.](../img/mdl-prob-type-i-ii-matrix.svg)

<!--en:ad311da2-->
Pourquoi la règle élémentaire « rejeter lorsque $p\le\alpha$ » garantit-elle un taux d'erreur de première espèce exactement égal à $\alpha$ ? Parce que, sous $H_0$, la valeur $p$ suit une loi uniforme sur $[0,1]$. Ce fait mérite d'être démontré : non seulement il explique le sens d'un seuil de significativité, mais il constitue aussi la clé pour comprendre les tests multiples un peu plus loin.

<!--en:1c5acfb3-->
**Proposition (les valeurs $p$ sont uniformes sous l'hypothèse nulle).** *Supposons que la statistique de test $T$ admette une fonction de répartition continue $F$ sous $H_0$, et posons $p=1-F(T)$ (cas unilatéral) ou $p=2\min\{F(T),1-F(T)\}$ (cas bilatéral). Alors $P_{H_0}(p\le\alpha)=\alpha$ pour tout $\alpha\in[0,1]$.*

<!--en:1e71fea8-->
**Démonstration.** Montrons d'abord que $U=F(T)$ suit une loi uniforme sur $[0,1]$. Pour tout $u\in(0,1)$, soit $t_u$ la plus grande valeur de $t$ vérifiant $F(t)=u$ ; une telle valeur existe car $F$ est continue et va de $0$ à $1$. Comme $F$ est croissante, $F(T)\le u$ a lieu si et seulement si $T\le t_u$, ce qui donne $P(U\le u)=F(t_u)=u$. Pour la valeur $p$ unilatérale, il s'ensuit aussitôt que $P(1-U\le\alpha)=P(U\ge1-\alpha)=\alpha$. Pour la valeur $p$ bilatérale, l'événement $2\min\{U,1-U\}\le\alpha$ signifie soit $U\le\alpha/2$, soit $U\ge1-\alpha/2$ ; ces deux événements disjoints ont chacun une probabilité $\alpha/2$, de sorte que leur réunion a pour probabilité $\alpha$. $\blacksquare$

<!--en:adbccce2-->
Pour la valeur $p$ par permutation, un argument de dénombrement encore plus simple offre la même garantie. Sous $H_0$, l'étiquetage observé et les $R$ mélanges aléatoires sont parfaitement échangeables, si bien que l'écart observé a la même probabilité d'occuper n'importe lequel des $R+1$ rangs. Par conséquent, $p\le\alpha$ ne se produit que lorsque l'écart observé figure parmi les $\lfloor\alpha(R+1)\rfloor$ plus grands en valeur absolue, d'où $P_{H_0}(p\le\alpha)\le\alpha$ (les ex æquo ne peuvent qu'augmenter $p$). C'est pourquoi le $+1$ au numérateur et au dénominateur est important : il garantit qu'un test de niveau $\alpha$ rejette une hypothèse nulle vraie au plus une fraction $\alpha$ du temps.

<!--en:7ac76fb0-->
Qu'advient-il de la distribution des valeurs $p$ lorsque $H_0$ est fausse ? Pour visualiser le contraste, simulons 2000 tests $z$ à deux échantillons avec 20 graines par modèle, d'abord sans écart réel puis avec notre écart réel de $0.008$, et regroupons les valeurs $p$ obtenues dans un histogramme à dix classes égales.

<!--en:aa79aa03-->
Lorsque $H_0$ est vraie (écart $0.000$), l'histogramme est plat : environ un dixième des valeurs $p$ tombe dans chaque classe, et environ 5 % sont inférieures ou égales à $0.05$. Lorsqu'il existe un écart réel de $0.008$, les valeurs $p$ s'accumulent fortement près de zéro : environ 80 % tombent sous $0.1$, et entre 70 % et 74 % sont inférieures ou égales à $0.05$. Cette proportion de rejets est la puissance du test, que notre formule analytique ci-dessous prédit à $0.72$.

<!--en:38e047ed-->
Avant d'établir cette formule, il vaut la peine de se prémunir contre deux contresens classiques sur la valeur $p$ :cite:`Wasserstein.Lazar.2016`. Premièrement, une valeur $p$ est la probabilité d'observer des données au moins aussi extrêmes *en supposant $H_0$ vraie* ; ce n'est *pas* la probabilité que $H_0$ soit vraie (ce qui exigerait une loi a priori et la formule de Bayes). Deuxièmement, une grande valeur $p$ ne prouve pas que $H_0$ est vérifiée ; elle indique seulement que l'expérience n'a pas réussi à détecter d'effet, peut-être faute d'une puissance suffisante.

<!--en:5380804c-->
Calculons explicitement cette puissance pour le test $z$ à un échantillon. Lorsque la vraie moyenne vaut $\mu\ne0$, la statistique $T$ suit une loi normale de moyenne $\sqrt n\,\mu/\sigma$ et de variance 1. En définissant l'*effet standardisé* $\delta=|\mu|/\sigma$ (la taille d'effet mesurée en unités de bruit), le test rejette dès que $|T|\ge z_{1-\alpha/2}$, ce qui se produit avec la probabilité

<!--en:35d69eea-->
après abandon de la queue opposée négligeable $\Phi(-\delta\sqrt n-z_{1-\alpha/2})$. La puissance croît ainsi avec la taille d'effet $\delta$ et avec $\sqrt n$. Pour un effet important $\delta=1$, même $n=8$ observations procurent une puissance $\Phi(2.83-1.96)\approx0.81$.

<!--en:9cdad69b-->
Dans notre comparaison de modèles à deux échantillons, la statistique a pour moyenne $\delta\sqrt{k/2}$ avec $\delta=0.008/0.010=0.8$, de sorte que la puissance du test $z$ avec $k$ graines par modèle vaut $\Phi(0.8\sqrt{k/2}-1.96)$ : environ $0.72$ avec 20 graines, et seulement $0.24$ avec 5 graines. Comme cette formule suppose $\sigma$ connu d'avance, vérifions le comportement du test de permutation, qui n'estime rien au préalable, sur 400 nouvelles expériences simulées pour chaque budget de graines.

<!--en:93e44433-->
Sur 400 exécutions, le test de permutation rejette dans environ 70 % des expériences à 20 graines et seulement environ 20 % à 5 graines (chaque taux fluctue d'environ deux points de pourcentage d'une série à l'autre). Les deux chiffres se situent légèrement en deçà de la formule du test $z$ parce que le test de permutation estime de fait le bruit à partir des données, ce qui coûte un peu de puissance. Même avec 20 graines, notre expérience manque donc un gain réel de 0,8 point environ trois fois sur dix ; avec seulement 5 graines, elle le manque quatre fois sur cinq. Ne pas rejeter avec une puissance de $0.2$ ne nous apprend presque rien. En pratique, les expérimentateurs visent généralement une puissance d'au moins $0.8$.

<!--en:f53d258d-->
### Taille d'échantillon

<!--en:68ce6eb1-->
Plutôt que de découvrir après coup qu'une expérience manquait de puissance, nous pouvons planifier la taille d'échantillon dès le départ. En égalant la formule de puissance à $1-\beta$, nous obtenons $\delta\sqrt n-z_{1-\alpha/2}=z_{1-\beta}$, et la résolution en $n$ fournit la taille d'échantillon nécessaire pour détecter un effet standardisé $\delta$ au seuil de significativité $\alpha$ avec la puissance $1-\beta$ :

<!--en:1df798ad-->
Remarquez la loi d'échelle abrupte en $1/\delta^2$ : diviser par deux la taille d'effet visée exige quatre fois plus de données. Pour le repère usuel $\alpha=0.05$ et une puissance de $0.8$, nous avons $z_{0.975}\approx1.960$ et $z_{0.8}\approx0.842$, ce qui se simplifie en la règle pratique $n\approx7.85/\delta^2$. La :numref:`fig_mdl-power` trace les courbes de puissance correspondantes pour différentes tailles d'effet.

<!--en:3554721a-->
![Puissance du test $z$ bilatéral au seuil $\alpha=0.05$ en fonction de la taille d'échantillon $n$, à raison d'une courbe par effet standardisé $\delta$. Chaque courbe part près de $\alpha$ (ligne pointillée), où le test ne rejette que par hasard, puis grimpe vers $1$. La ligne en tirets marque la cible de puissance $0.8$, atteinte pour $n\propto 1/\delta^2$ : environ 8 observations pour $\delta=1$, jusqu'à environ 78 500 pour $\delta=0.01$.](../img/mdl-prob-power.svg)

<!--en:cf257f58-->
Lorsqu'on compare deux groupes indépendants de $k$ observations chacun ayant un même écart-type $\sigma$, la variance de la différence double pour atteindre $\textrm{Var}(\bar x_B-\bar x_A)=2\sigma^2/k$. En conséquence, la taille d'échantillon requise par groupe double elle aussi :

<!--en:07f3e8f8-->
Pour notre comparaison de modèles avec $\delta=0.8$, atteindre une puissance de 80 % demande $k=2\cdot7.85/0.64\approx25$ graines par modèle, ce qui explique pourquoi 20 graines restaient tout juste en deçà de l'objectif.

<!--en:1f74badb-->
### Comparaisons appariées

<!--en:e6d5e44d-->
Revenons maintenant à notre énigme initiale : deux classifieurs ayant obtenu 912 et 921 sur 1000. Nous avions noté plus haut qu'en traitant leurs scores comme indépendants, l'écart restait noyé dans le bruit. Point décisif, toutefois : les deux modèles ont répondu aux *mêmes* 1000 questions. Certaines questions sont faciles pour les deux modèles et d'autres difficiles pour les deux, et une analyse non appariée verse toute cette difficulté commune des questions dans le bruit.

<!--en:863ae1d5-->
Une comparaison *appariée* élimine cette variation partagée en travaillant directement sur les différences par question $d_i\in\{-1,0,1\}$, définies comme l'indicatrice de réussite du modèle B moins celle du modèle A sur la question $i$. Chaque fois que les deux modèles sont d'accord, $d_i=0$. Supposons qu'ils soient en désaccord sur 41 questions : le modèle B a seul raison sur 25 d'entre elles et le modèle A seul sur 16, d'où l'avance nette de $+9$ (0,9 point de pourcentage). Sous l'hypothèse nulle selon laquelle les deux modèles sont interchangeables, chaque désaccord s'apparente à un lancer de pièce équilibrée, favorisant A ou B avec la même probabilité. La simulation appropriée sous l'hypothèse nulle consiste donc à inverser aléatoirement le signe de chaque $d_i$ non nul, une procédure appelée *test de permutation par changement de signe*. Appliquons-la à ces 41 désaccords.

<!--en:744450f8-->
Le test par changement de signe renvoie $p\approx0.21$ (remplacer les changements de signe aléatoires par la probabilité binomiale exacte donne le test de McNemar). Comparez ce résultat à une analyse non appariée portant exactement sur les mêmes effectifs, qui ne donne qu'un écart de $0.7$ erreur type et $p\approx0.47$. L'appariement divise par deux l'erreur type de l'écart, la ramenant de $0.012$ à $\sqrt{41}/1000\approx0.006$, parce que les 959 questions sur lesquelles les modèles s'accordent n'injectent plus de bruit. Malgré cela, un partage à 25 contre 16 sur 41 désaccords demeure trop faible pour convaincre : une marge de neuf questions sur un test de 1000 questions n'établit pas la supériorité du modèle B.

<!--en:022490bf-->
C'est lorsqu'on conçoit une évaluation de bout en bout que l'appariement compte le plus. Supposons que deux modèles aient des exactitudes réelles de 90 % et 91 % et soient en désaccord sur 4 % des questions (B ayant seul raison sur 2,5 % et A seul sur 1,5 %). Alors $d_i$ a pour moyenne $0.01$ et pour variance $\mathbb{E}[d_i^2]-0.01^2=0.04-0.0001=0.0399$, soit un effet standardisé $\delta=0.01/\sqrt{0.0399}\approx0.050$. D'après l':eqref:`eq_mdl-power-sample-size`, un test apparié atteint une puissance de 80 % avec environ $7.85\cdot0.0399/0.01^2\approx3{,}100$ questions. En revanche, évaluer les deux modèles sur des jeux de test distincts et indépendants laisse une variance non appariée de $0.9\cdot0.1+0.91\cdot0.09=0.1719$ par paire de questions, ce qui exige environ $7.85\cdot0.1719/0.01^2\approx13{,}500$ questions *par modèle*.

<!--en:95a533fa-->
Dans cet exemple, l'appariement réduit chaque jeu de test d'un facteur supérieur à quatre et divise l'effort total d'étiquetage par près de neuf, et l'économie s'accroît encore lorsque les deux modèles tombent plus souvent d'accord. La règle pratique est claire : évaluez toujours des modèles concurrents sur le même jeu de test et analysez les différences question par question. Le même principe vaut pour les graines aléatoires : lorsque deux modèles partagent les mêmes graines d'entraînement, inversez aléatoirement les signes des différences graine par graine (exercice :exref:`ex_mdl-statistics-paired-comparisons`).

<!--en:450378e3-->
### Tests multiples

<!--en:e3c7ede7-->
Toutes les garanties de significativité vues jusqu'ici, $P(\textrm{reject}\mid H_0)=\alpha$, supposent que nous exécutons un *seul* test choisi à l'avance. En apprentissage automatique, cependant, les balayages d'hyperparamètres effectuent couramment des dizaines de comparaisons simultanées. Supposons que vous compariez 20 nouvelles configurations à une référence alors qu'aucune d'elles n'est réellement meilleure, en testant chacune au seuil $\alpha=0.05$. Si les tests sont indépendants, la probabilité qu'au moins une configuration paraisse faussement significative vaut $1-0.95^{20}\approx0.64$. Ne retenir que les gagnants, ou retoucher à répétition une analyse jusqu'à obtenir $p\le\alpha$ , pratique dite de chasse aux valeurs $p$ (p-hacking),, transforme à coup sûr du pur bruit en gains d'apparence publiable.

<!--en:4a4db39f-->
Le garde-fou le plus simple est la *correction de Bonferroni* :cite:`Bonferroni.1936` : lorsqu'on exécute $m$ tests, on abaisse chaque seuil individuel à $\alpha/m$. En notant $A_j$ l'événement où le test $j$ rejette à tort une hypothèse nulle vraie, la borne de l'union donne

<!--en:01e5ef4b-->
Remarquez l'extrême généralité de cette borne : elle plafonne à $\alpha$ la probabilité de commettre la *moindre* fausse découverte sans rien supposer sur la corrélation entre les $m$ tests. Pour 20 tests indépendants menés au seuil $0.05/20$, le risque d'observer au moins un faux positif chute de $0.64$ à $1-(1-0.0025)^{20}\approx0.049$.

<!--en:397c9b86-->
Malheureusement, lorsque $m$ atteint plusieurs centaines ou milliers, la division par $m$ rend le seuil de Bonferroni si sévère que les découvertes authentiques s'en trouvent étouffées. Dans le criblage à grande échelle, les statisticiens contrôlent plutôt le *taux de fausses découvertes*, c'est-à-dire la proportion espérée de faux positifs parmi les hypothèses rejetées. La procédure de Benjamini-Hochberg :cite:`Benjamini.Hochberg.1995` maintient ce taux au plus à $\alpha$ dès que les valeurs $p$ sont indépendantes ou positivement dépendantes ; l'exercice :exref:`ex_mdl-statistics-multiple-comparisons` présente cette règle et la met à l'épreuve par simulation.

<!--en:b5917577-->
## Les intervalles de confiance

<!--en:8d83ce42-->
Une valeur $p$ répond à une question binaire portant sur une unique valeur candidate du paramètre. En pratique, nous voulons généralement davantage : toute la plage des valeurs du paramètre compatibles avec les données, présentée directement sous la forme d'une barre d'erreur autour de notre estimation.

<!--en:6bbade3f-->
### Définition et interprétation

<!--en:6fdf365e-->
Un *intervalle de confiance* est produit par une règle garantissant de capturer le paramètre fixe et inconnu dans une proportion déterminée d'expériences répétées :cite:`Neyman.1937`. Formellement, un intervalle de confiance de niveau $1-\alpha$ est un intervalle aléatoire $C_n$, calculé à partir des données, qui vérifie

<!--en:4365ef00-->
Nous écrivons à dessein $C_n\ni\theta$ plutôt que $\theta\in C_n$ pour souligner où se loge l'aléa : $\theta$ est un nombre fixe, tandis que l'intervalle $C_n$ se déplace d'un jeu de données au suivant. La probabilité $1-\alpha$ est une propriété de la *procédure*. Sur un grand nombre d'expériences indépendantes, au moins 95 % des intervalles de confiance à 95 % ainsi construits couvriront $\theta$. Tout intervalle particulier que vous calculez contient $\theta$ ou le manque, et l'intervalle lui-même ne fournit aucun indice sur le cas qui s'est produit. La :numref:`fig_mdl-prob-coverage` l'illustre à l'aide de 100 intervalles tirés de 100 échantillons indépendants. De nombreux intervalles utilisés en pratique ne remplissent cette garantie qu'à la limite des grands échantillons : un intervalle *asymptotique* de niveau $1-\alpha$ vérifie $\liminf_{n\to\infty}P_\theta(C_n\ni\theta)\ge1-\alpha$ pour tout $\theta$.

<!--en:80e741db-->
![Cent intervalles de confiance à 95 %, construits chacun à partir de son propre échantillon indépendant, tracés par rapport à la vraie moyenne fixe (ligne en tirets). La plupart des intervalles couvrent la vraie valeur tandis que les intervalles orange la manquent. La garantie de 95 % décrit le taux de succès à long terme de la procédure ; un intervalle pris isolément ne donne aucun signe indiquant s'il a réussi.](../img/mdl-prob-coverage.svg)

<!--en:b06b64ac-->
### L'intervalle gaussien

<!--en:a089bb5c-->
Commençons par le cas le plus limpide, où chaque étape est exacte. Supposons que $x_1,\ldots,x_n$ soient i.i.d. selon $\mathcal N(\mu,\sigma^2)$ avec $\sigma$ connu. Comme $\bar x\sim\mathcal N(\mu,\sigma^2/n)$, fixer la demi-largeur à $h=z_{1-\alpha/2}\,\sigma/\sqrt n$ garantit que $\bar x$ tombe à une distance au plus $h$ de $\mu$ avec la probabilité $1-\alpha$. Retournons maintenant cette inégalité pour la lire comme un énoncé portant sur $\mu$ :

<!--en:b3e94417-->
Par suite, $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-\alpha$ pour tout $\mu$. Ce simple renversement algébrique résume toute l'idée d'un intervalle de confiance. Au seuil $\alpha=0.05$, l'intervalle s'écrit $\bar x\pm1.96\,\sigma/\sqrt n$.

<!--en:fe74aa78-->
Dans les problèmes réels, $\sigma$ est rarement connu ; nous lui substituons donc l'écart-type empirique $s$ issu de l':eqref:`eq_mdl-unbiased-var`. Une fois $s$ estimé à partir des données, la statistique studentisée $T=(\bar x-\mu)/(s/\sqrt n)$ n'est plus normale. Pour des données gaussiennes, elle suit une loi $t$ de Student à $n-1$ degrés de liberté :cite:`Student.1908`, dont les queues sont plus lourdes que celles de la loi normale afin de tenir compte de l'aléa supplémentaire introduit par $s$. (Nous admettons ici cette loi ; l'exercice :exref:`ex_mdl-distributions-student-t` l'établit comme une gaussienne de précision aléatoire.) Remplacer $z_{1-\alpha/2}$ par le quantile $t$ noté $t_{n-1,1-\alpha/2}$ donne

<!--en:3c86f07e-->
qui atteint exactement la couverture $1-\alpha$ pour des données gaussiennes dès que $n\ge2$. Pour les petits échantillons, cette distinction est capitale : $t_{n-1,0.975}$ vaut $12.71$ pour $n=2$, $2.776$ pour $n=5$ et $1.984$ pour $n=100$, en convergeant vers $1.96$ lorsque $n$ grandit. L'intervalle de référence employé dans les travaux appliqués se contente d'injecter la limite des grands échantillons,

<!--en:d304f64c-->
soit un intervalle asymptotique à 95 % légèrement trop étroit pour tout $n$ fini. Pour des données gaussiennes, sa couverture effective vaut $P(|t_{n-1}|\le1.96)$, proche du niveau nominal en $n=100$ ($0.947$) mais tombant à $0.878$ en $n=5$.

<!--en:d35d7447-->
Que se passe-t-il si les données ne sont pas gaussiennes ? D'après le théorème central limite (:numref:`subsec_mdl-gaussian-clt`), $\sqrt n(\bar x-\mu)/\sigma$ converge vers une loi normale centrée réduite dès que la variance est finie, et $s$ converge vers $\sigma$ d'après la loi des grands nombres. Par conséquent, l':eqref:`eq_mdl-gauss_confidence` demeure un intervalle asymptotique à 95 % pour la moyenne de *toute* loi de variance finie. La taille de $n$ requise dépend de la forme des données : les lois asymétriques demandent davantage d'échantillons (exercice :exref:`ex_mdl-statistics-coverage-small-n`), et les exactitudes proches de 100 % en demandent bien plus encore, car de nombreux jeux de test produisent un score parfait assorti d'une variance empirique nulle (exercice :exref:`ex_mdl-statistics-delta-boundary`). Dans tous les cas, la demi-largeur décroît en $1/\sqrt n$, de sorte que réduire de moitié une barre d'erreur exige quatre fois plus de données.

<!--en:70b1e2c5-->
Puisqu'une exactitude de test est la moyenne de variables indicatrices 0/1 avec $s^2\approx\hat\theta(1-\hat\theta)$, la même formule fournit $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/n}$, appelé *intervalle de Wald*. Évaluons-le pour notre classifieur à 1000 questions ainsi que pour notre exemple fil conducteur de la pièce (9 faces en 13 lancers).

<!--en:54ee8e6e-->
Pour le classifieur, nous obtenons $91.2\%\pm1.8$ point de pourcentage. Pour la pièce, l'intervalle $(0.44,0.94)$ contient largement $\tfrac12$, confirmant que 13 lancers sont bien trop peu nombreux pour conclure que la pièce est biaisée. Cerner son biais à $\pm0.05$ près demanderait environ $1.96^2\cdot0.69\cdot0.31/0.05^2\approx330$ lancers.

<!--en:9626b63a-->
Il est éclairant de comparer ce résultat à un *intervalle de crédibilité* bayésien pour la même pièce. Une analyse bayésienne traite $\theta$ lui-même comme aléatoire, le munit d'une loi a priori et rapporte un intervalle concentrant une probabilité a posteriori $1-\alpha$ compte tenu des lancers observés. Avec une loi a priori uniforme, la loi a posteriori est $\mathrm{Beta}(10,5)$ (:numref:`sec_mdl-exponential-family`), dont l'intervalle de crédibilité central à 95 % (entre les quantiles a posteriori à 2,5 % et à 97,5 %) est $(0.42,0.87)$. Bien que les chiffres paraissent proches ici, les deux intervalles formulent des affirmations fondamentalement différentes. L'intervalle de crédibilité dit que, sous la loi a priori choisie, $\theta$ appartient à $(0.42,0.87)$ avec la probabilité $0.95$. L'intervalle de confiance dit que sa procédure de construction enferme la vraie valeur fixe $\theta$ dans au moins 95 % d'expériences répétées, quelle que soit la valeur de $\theta$. Gardez aussi à l'esprit que l'intervalle de Wald ne remplit sa garantie qu'asymptotiquement : avec 13 lancers, sa couverture effective avoisine 91 % en $\theta=\frac12$ et tombe sous 50 % en $\theta=0.05$.

<!--en:7439411d-->
Comme la couverture est une fréquence sur des expériences répétées, nous pouvons la tester directement par simulation. Tirons 1000 jeux de données indépendants de $n=100$ observations normales centrées réduites, calculons l'intervalle asymptotique de l':eqref:`eq_mdl-gauss_confidence` sur chacun d'eux et comptons combien couvrent la vraie moyenne $0$.

<!--en:67357641-->
Le premier intervalle couvre $0$ dans environ 95 % des exécutions, et le nombre total de succès se centre autour de 947 (typiquement à $\pm14$ près) plutôt que de 950. Ce déficit de trois succès n'a rien d'un bruit aléatoire. En $n=100$, le quantile $t$ exact vaut $t_{99,0.975}=1.984$ au lieu de $1.96$, si bien que la couverture exacte de l'intervalle fondé sur 1,96 vaut $P(|t_{99}|\le1.96)=0.947$. La dispersion de $\pm14$ autour de 947 correspond simplement à deux écarts-types binomiaux, $2\sqrt{1000\cdot0.947\cdot0.053}\approx14$. Cette même recette fournit la barre d'erreur sur une exactitude moyenne calculée sur $k$ graines d'entraînement : divisez l'écart-type entre graines par $\sqrt k$, puis multipliez par le quantile approprié.

<!--en:fb282910-->
### Tests et intervalles

<!--en:8b92aac1-->
Vous avez peut-être remarqué que le nombre $1.96$ vient d'apparaître deux fois : une première fois comme seuil de rejet du test $z$, puis une seconde fois comme multiplicateur dans l'intervalle de confiance gaussien. Ce n'est pas une coïncidence ; tests et intervalles de confiance sont les deux faces d'une seule et même pièce.

<!--en:398dd4a9-->
Considérons des données gaussiennes avec $\sigma$ connu. Un test $z$ bilatéral de $H_0\!:\mu=\mu_0$ ne rejette pas $H_0$ précisément lorsque $|T|\le z_{1-\alpha/2}$, où $T=\sqrt n(\bar x-\mu_0)/\sigma$. En réarrangeant cette inégalité, nous obtenons $|\bar x-\mu_0|\le h$ avec $h=z_{1-\alpha/2}\,\sigma/\sqrt n$, ce qui exprime simplement que $\mu_0\in[\bar x-h,\,\bar x+h]$. En bref, *un intervalle de confiance à 95 % est l'ensemble des valeurs nulles qu'un test d'hypothèse à 5 % conserve*. Sa garantie de couverture découle immédiatement du taux d'erreur de première espèce du test : pour tout $\mu$, $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-P_\mu(\textrm{the test of }H_0\!:\mu\textrm{ rejects})=1-\alpha$.

<!--en:5b739877-->
Ce qui rend cette dualité si précieuse, c'est qu'elle vaut pour *n'importe quelle* famille de tests d'hypothèses. Si, pour chaque candidat $\theta_0$, nous disposons d'un test de niveau $\alpha$ de $H_0\!:\theta=\theta_0$, alors rassembler toutes les valeurs $\theta_0$ que le test ne rejette pas forme automatiquement un ensemble de confiance de niveau $1-\alpha$ par le même argument en une ligne. Chaque fois qu'une formule explicite échoue ou se comporte mal, nous pouvons inverser un test à la place. Par exemple, si un modèle répond correctement à 29 questions sur 30, l'intervalle de Wald déborde absurdement au-delà d'une exactitude de $1$, tandis que l'inversion d'un test binomial exact produit un intervalle valide contenu dans $[0,1]$ (exercice :exref:`ex_mdl-statistics-delta-boundary`).

<!--en:5f7258e1-->
Cette dualité suggère également une meilleure habitude lors de la comparaison de deux modèles : rapportez un intervalle de confiance pour la différence, tel que $\bar x_B-\bar x_A\pm1.96\,\sigma\sqrt{2/k}$ sur $k$ graines. Il exclut $0$ si et seulement si le test d'hypothèse rejette, tout en vous montrant l'ampleur plausible de l'amélioration.

<!--en:f0ab668e-->
### La méthode delta

<!--en:ad317554-->
Bien souvent, ce n'est pas $\hat\theta$ lui-même qui nous intéresse, mais une fonction régulière $g(\hat\theta)$ de celui-ci : la log-cote d'une exactitude, le rapport de deux pertes ou une réduction relative d'erreur. Comment propager notre barre d'erreur à travers $g$ ? Lorsque $g$ est dérivable en $\theta$, un développement de Taylor au premier ordre donne

<!--en:8daad20d-->
Localement autour de $\theta$, la fonction $g$ se contente de dilater les petits écarts par sa pente $|g'(\theta)|$. En prenant l'écart-type et en remplaçant le paramètre inconnu $\theta$ par $\hat\theta$ dans $g'$, nous obtenons la *méthode delta* :cite:`Wasserman.2013` :

<!--en:1e68caed-->
Essayons-la sur un exemple chiffré. Une exactitude $\hat\theta=0.90$ sur $n=1{,}000$ questions présente une erreur type $\textrm{se}(\hat\theta)=\sqrt{0.9\cdot0.1/1000}\approx0.0095$. Sa log-cote $g(\hat\theta)=\log\frac{\hat\theta}{1-\hat\theta}\approx2.20$ a pour dérivée $g'(\hat\theta)=1/(\hat\theta(1-\hat\theta))\approx11.1$, de sorte que l'erreur type de la log-cote vaut environ $11.1\cdot0.0095\approx0.105$.

<!--en:ecf0dc88-->
La même linéarisation s'étend directement à un vecteur d'estimations $\hat{\boldsymbol\theta}$ de matrice de covariance $\boldsymbol\Sigma$, ce qui donne $\textrm{Var}(g(\hat{\boldsymbol\theta}))\approx\nabla g^\top\boldsymbol\Sigma\,\nabla g$. Remarquez que les covariances hors diagonale de $\boldsymbol\Sigma$ comptent : si vous prenez le rapport de deux pertes mesurées sur le même jeu de test, le numérateur et le dénominateur fluctuent de concert.

<!--en:ef525813-->
Comme toute approximation linéaire, la méthode delta a des limites bien nettes. Premièrement, elle requiert $g'(\theta)\ne0$ : en un point stationnaire tel que $g(\theta)=(\theta-\frac12)^2$ évalué en $\theta=\frac12$, le terme linéaire s'annule et $g(\hat\theta)$ fluctue à la vitesse plus rapide $1/n$ au lieu de $1/\sqrt n$. Deuxièmement, $\hat\theta$ doit rester dans une zone où $g$ est presque linéaire, ce qui tombe en défaut pour une exactitude très proche de 100 % (exercice :exref:`ex_mdl-statistics-delta-boundary`). Et lorsqu'une statistique ne possède aucune dérivée commode, il nous faut une approche radicalement différente : le rééchantillonnage.

<!--en:43400867-->
## Le rééchantillonnage bootstrap

<!--en:9fdf1c09-->
Toutes les erreurs types que nous avons calculées jusqu'ici découlaient d'une formule analytique. Pourtant, nombre de grandeurs qui nous importent en pratique, telles qu'une médiane empirique, une AUC ou un score BLEU, fluctuent d'un jeu de test à l'autre tout comme l'exactitude, sans offrir de formule simple pour leur variance. Le rééchantillonnage bootstrap résout ce problème en simulant directement la distribution d'échantillonnage à partir des données. Ci-dessous, nous vérifions d'abord la méthode sur un cas dont nous connaissons la réponse, puis nous l'appliquons là où aucune formule simple n'est disponible, avant d'examiner deux situations instructives dans lesquelles elle échoue.

<!--en:573bedc0-->
### Le principe de substitution

<!--en:3956cf74-->
Si nous connaissions la vraie loi génératrice des données $F$, déterminer la distribution d'échantillonnage de *n'importe quelle* statistique serait un jeu d'enfant : il suffirait de tirer des milliers de nouveaux jeux de données selon $F$ et de recalculer la statistique sur chacun d'eux. Bien entendu, nous ne connaissons pas $F$. Le *rééchantillonnage bootstrap* :cite:`Efron.1979` opère une substitution audacieuse : il remplace la loi inconnue $F$ par la *loi empirique* $\hat F_n$, qui attribue la probabilité $1/n$ à chacun des $n$ points observés. Tirer un nouvel échantillon de taille $n$ selon $\hat F_n$ revient tout simplement à tirer $n$ points parmi nos données *avec remise*. L'algorithme complet tient en trois étapes :

<!--en:1baebcb1-->
1. Tirer $n$ points dans l'échantillon observé avec remise afin de créer un *rééchantillon bootstrap* (certains points d'origine apparaissent plusieurs fois, d'autres pas du tout).

<!--en:36ea29fa-->
2. Recalculer la statistique $\hat\theta^*$ sur ce rééchantillon.

<!--en:62fb47b1-->
3. Répéter l'opération $R$ fois pour recueillir les répliques $\hat\theta^*_1,\ldots,\hat\theta^*_R$.

<!--en:3f250d62-->
L'écart-type de ces $R$ répliques estime $\textrm{se}(\hat\theta)$, et leurs quantiles d'ordres $\alpha/2$ et $1-\alpha/2$ forment l'*intervalle de confiance par percentiles*. La :numref:`fig_mdl-bootstrap` illustre ce déroulement. Derrière sa simplicité se cachent deux hypothèses clés : les observations sont i.i.d. et la statistique varie régulièrement sous de petites perturbations des données.

<!--en:5f64c7ae-->
![Le rééchantillonnage bootstrap ordinaire. À partir d'un échantillon observé (en haut à gauche), on tire avec remise de nombreux rééchantillons de même taille (en bas à gauche, où la hauteur des bâtons compte le nombre de sélections de chaque observation) et l'on recalcule la statistique, ici la médiane. L'histogramme des répliques (à droite) approche la distribution d'échantillonnage autour de $\hat\theta$ (ligne en tirets) : son écart-type estime l'erreur type et ses quantiles centraux forment un intervalle par percentiles. L'histogramme paraît irrégulier parce que la médiane d'un rééchantillon coïncide nécessairement avec l'une des quelques valeurs observées ; cette légère granularité vire à l'échec franc dans le cas du maximum.](../img/mdl-prob-bootstrap.svg)

<!--en:22c5f655-->
### Erreurs types par bootstrap

<!--en:872c5b08-->
Avant de faire confiance au bootstrap sur une statistique délicate, confrontons-le à une formule que nous connaissons déjà. Notre jeu de test initial comptait 912 réponses correctes et 88 incorrectes, avec une erreur type théorique de $0.0090$. Rééchantillonnons 5000 fois ces 1000 variables indicatrices binaires et voyons si le bootstrap retrouve la même valeur.

<!--en:77f544fe-->
Les deux estimations concordent à quelques pour cent près. Passons maintenant à une statistique dépourvue d'erreur type analytique exploitable en pratique : la médiane de 200 tirages issus de la loi exponentielle de moyenne 1, une loi asymétrique à droite dont la vraie médiane $\log2\approx0.69$ se situe sous sa moyenne. Il existe certes une formule asymptotique pour l'erreur type de la médiane, à savoir $1/(2f(m)\sqrt n)$, où $f(m)$ désigne la densité évaluée en la médiane $m$ (exercice :exref:`ex_mdl-statistics-median-se`), mais en situation réelle nous ignorons $f(m)$. Dans notre expérience synthétique, en revanche, nous la connaissons : $f(m)=e^{-\log2}=\frac12$, ce qui fournit un repère théorique de $1/\sqrt{200}\approx0.071$ auquel confronter le bootstrap.

<!--en:9d070250-->
Sans jamais connaître la densité, le bootstrap tombe typiquement près de $0.07$. D'un jeu de données à l'autre, la médiane empirique fluctue autour de $\log2$ (le plus souvent à moins de $0.15$), et l'erreur type bootstrap varie elle-même entre environ $0.05$ et $0.11$. D'où vient une telle variabilité ? Du fait que la médiane de n'importe quel rééchantillon est nécessairement égale à l'un des quelques points d'origine situés près du milieu de l'échantillon, ce qui rend la loi bootstrap grumeleuse et sensible aux écarts aléatoires entre ces points. En conséquence, l'intervalle par percentiles est quelque peu grossier et ne couvre parfois $\log2$ que de justesse. Malgré tout, la médiane demeure assez régulière pour que le bootstrap reste valide, puisque la densité sous-jacente en la médiane est strictement positive.

<!--en:76da25c7-->
### Échecs du bootstrap

<!--en:f592ff93-->
Il est tout aussi important de savoir quand le bootstrap tombe en défaut. Ses deux hypothèses fondamentales, la régularité et l'indépendance, peuvent être mises en échec en pratique.

<!--en:7cd7f950-->
Premièrement, le bootstrap échoue lorsqu'une statistique dépend trop brutalement des points extrêmes. Le contre-exemple classique est le maximum empirique. Soient $x_1,\ldots,x_n$ des variables i.i.d. uniformes sur $[0,\theta]$, associées à l'estimateur $\hat\theta=\max_i x_i$. Tout rééchantillon bootstrap atteint exactement le même maximum $\hat\theta$, à moins que les $n$ tirages ne manquent tous l'unique plus grande observation, ce qui donne

<!--en:8a81c505-->
Ainsi, la distribution bootstrap concentre 63 % de sa masse de probabilité en un seul point, alors même que la vraie distribution d'échantillonnage de $\hat\theta$ est continue. Pire encore, aucun rééchantillon ne peut dépasser $\hat\theta$, qui est strictement inférieur à $\theta$, de sorte que l'intervalle par percentiles a une probabilité nulle de contenir $\theta$.

<!--en:c0815b8f-->
Deuxièmement, le bootstrap échoue lorsque vous rééchantillonnez des unités qui ne sont pas indépendantes, un piège fréquent dans les bancs d'essai modernes en traitement automatique des langues et en vision. Considérons un banc d'essai de compréhension de lecture comportant $G$ textes accompagnés de $m$ questions par texte. Si un modèle comprend mal un texte, il a tendance à rater simultanément plusieurs des questions associées. Supposons que les indicatrices de réussite de deux questions portant sur le même texte aient une corrélation $\rho$, tandis que des textes différents sont indépendants. L'exactitude globale a alors pour variance

<!--en:f54447ef-->
qui se trouve gonflée d'un facteur $1+(m-1)\rho$ par rapport à $Gm$ questions indépendantes. Un bootstrap naïf qui rééchantillonne les questions individuellement ignore cette corrélation intra-texte et sous-estime l'erreur type d'un facteur $\sqrt{1+(m-1)\rho}$. Même pour $m=20$ et une corrélation modeste $\rho=0.1$, la barre d'erreur est sous-évaluée d'un facteur $\sqrt{2.9}\approx1.7$ :cite:`Miller.2024`. Le remède est immédiat : rééchantillonnez des textes entiers plutôt que des questions isolées (exercice :exref:`ex_mdl-statistics-clustered`).

<!--en:dbb196a0-->
Nous concluons cette section en laissant deux questions importantes en suspens. Premièrement, nous avons étudié comment évaluer un estimateur donné et lui associer des barres d'erreur, mais nous n'avons pas encore demandé comment *construire* un bon estimateur au départ, ni avec quelle finesse maximale un estimateur quelconque peut cerner un paramètre ; la :numref:`sec_mdl-maximum_likelihood` répond à ces deux questions grâce à la fonction de vraisemblance et à sa courbure. Deuxièmement, toutes les garanties de cette section supposaient un unique estimateur ou test d'hypothèse fixé *avant* l'observation des données. Un modèle retenu parce qu'il a obtenu le meilleur score sur un jeu de validation ne satisfait pas cette hypothèse : élire le gagnant parmi de nombreux candidats n'est autre qu'un test multiple déguisé. Dans la :numref:`sec_mdl-generalization-bounds`, nous demanderons quelle taille d'échantillon est nécessaire pour que nos garanties s'appliquent simultanément à toute une famille de modèles.

<!--en:30ac03ff-->
## Résumé

<!--en:e854554b-->
Tout nombre calculé à partir de données aléatoires est lui-même une variable aléatoire, et sa distribution d'échantillonnage sur d'autres jeux de données hypothétiques détermine le crédit que nous pouvons lui accorder. Comme l'erreur quadratique moyenne se décompose en la somme du biais au carré et de la variance, un estimateur biaisé tel que la moyenne rétrécie peut surpasser la moyenne empirique sans biais. Interpréter une intégrale comme une espérance fait de la moyenne empirique une estimation de Monte-Carlo, dont la vitesse d'erreur en $\sigma/\sqrt n$ ne se dégrade jamais avec la dimension, contrairement aux grilles déterministes. Un test d'hypothèse rejette l'hypothèse nulle lorsqu'une différence observée serait rare sous l'effet du seul hasard ; puisque la valeur $p$ est uniforme sous l'hypothèse nulle, rejeter dès que $p\le\alpha$ maintient le taux de faux positifs à $\alpha$, tandis que la puissance statistique croît avec le produit de l'effet standardisé par $\sqrt n$ et augmente considérablement lorsque des modèles concurrents sont appariés sur les mêmes questions. Un intervalle de confiance n'est autre que l'ensemble des valeurs du paramètre qu'un test d'hypothèse ne rejette pas. Enfin, lorsqu'il n'existe aucune erreur type analytique, le rééchantillonnage bootstrap simule la distribution d'échantillonnage en rééchantillonnant les données : il fonctionne bien pour les statistiques régulières d'observations indépendantes, mais tombe en défaut pour les extrêmes tels que le maximum ainsi que pour les jeux de test groupés.

<!--en:2294243a-->
## Exercices

<!--en:bdbee143-->
1. [code] **Rétrécissement de la moyenne empirique.** Le texte a établi que la moyenne rétrécie $c\,\bar x$ de variables $x_1,\ldots,x_n$ i.i.d. selon $\mathcal N(\theta,\sigma^2)$ atteint sa plus petite MSE en $c^\star=\theta^2/(\theta^2+\sigma^2/n)$.
    1. Étendez la simulation du texte portant sur la moyenne empirique, la moyenne rétrécie et la médiane à une grille de facteurs $c\in[0,1]$ pour $\theta=1$, $\sigma=4$ et $n=30$. Tracez le carré du biais, la variance et la MSE en fonction de $c$ avec `d2l.plot`, puis comparez le minimiseur empirique à $c^\star$.
    1. Rétrécissez vers un point $a$ au lieu de $0$, à l'aide de l'estimateur $a+c(\bar x-a)$. Calculez sa MSE et son facteur optimal. Quel $a$ choisiriez-vous, et que dit cette réponse sur le choix de $0$ dans le texte ?
    1. $c^\star$ n'est pas un estimateur, car il dépend de $\theta$. Remplacez $\theta$ par $\bar x$ et $\sigma^2$ par $s^2$, ce qui donne $\hat c=\bar x^2/(\bar x^2+s^2/n)$, et mesurez par simulation la MSE de $\hat c\,\bar x$ pour $\theta\in\{0,1,3,10\}$. Où cet estimateur bat-il $\bar x$, et où perd-il ? L'exercice :exref:`ex_mdl-statistics-stein` montre qu'en dimension trois ou plus, une substitution analogue l'emporte pour tout $\theta$.

   *Indication pour (c) :* en $\theta=0$, le facteur obtenu par substitution est lui-même bruité ; examinez sa loi.
   :exlabel:`ex_mdl-statistics-shrinking-mean`

<!--en:ecfe9faf-->
1. [code] **Comparaisons multiples.** Un balayage d'hyperparamètres compare de nombreuses configurations à une référence commune et exécute donc de nombreux tests simultanément.
    1. Vingt modèles, dont aucun n'est meilleur que la référence, lui sont chacun comparés par un test indépendant au seuil $\alpha=0.05$. Calculez la probabilité qu'au moins une comparaison soit significative, ainsi que cette même probabilité au seuil de Bonferroni $\alpha/20$. Montrez que la correction de Bonferroni maintient la probabilité d'au moins un faux positif inférieure ou égale à $\alpha$, même lorsque les tests sont dépendants.
    1. La procédure de Benjamini-Hochberg :cite:`Benjamini.Hochberg.1995` trie les $m$ valeurs $p$, $p_{(1)}\le\cdots\le p_{(m)}$, détermine le plus grand indice $k$ tel que $p_{(k)}\le k\alpha/m$, et rejette les $k$ hypothèses associées aux plus petites valeurs $p$. Simulez un balayage de $m=200$ configurations, dont $m_0=180$ sont sans effet. Tirez les statistiques $z$ selon $\mathcal N(0,1)$ pour celles-ci et selon $\mathcal N(3,1)$ pour les $20$ autres, puis calculez les valeurs $p$ bilatérales `2 * norm.sf(np.abs(z))`. Sur $1{,}000$ répétitions, rapportez les nombres moyens de vraies et de fausses découvertes ainsi que la proportion moyenne de fausses découvertes (la fraction de rejets qui sont faux, ou $0$ en l'absence de rejet) pour le seuil non corrigé $0.05$, pour Bonferroni et pour Benjamini-Hochberg. Pour des tests indépendants, Benjamini-Hochberg garantit une proportion espérée de fausses découvertes d'au plus $\alpha m_0/m$. La simulation est-elle en accord avec ce résultat ?
   :exlabel:`ex_mdl-statistics-multiple-comparisons`

<!--en:152aca4a-->
1. [code] **Couverture à petit $n$.** L'intervalle de l':eqref:`eq_mdl-gauss_confidence` emploie le quantile gaussien $1.96$ à la place du quantile $t$ et suppose que les moyennes empiriques sont approximativement gaussiennes.
    1. Exécutez la simulation de couverture du texte (1000 intervalles construits à partir de jeux de données issus de la loi normale centrée réduite) avec $n\in\{2,5,10,30,100\}$ et $100{,}000$ essais, puis relevez la couverture de l'intervalle. Remplacez ensuite $1.96$ par le quantile à $97.5\%$ de la loi $t$ à $n-1$ degrés de liberté, qui vaut $12.71$, $2.776$, $2.262$, $2.045$ et $1.984$ pour ces valeurs de $n$, et relevez de nouveau la couverture.
    1. Posez $n=2$ et remplacez $1.96$ par $1.0$, le quantile à $75\%$ de la loi $t$ à un degré de liberté, afin que l'intervalle ait une couverture de $50\%$. Calculez séparément la couverture des intervalles plus courts et plus longs que la largeur médiane. Cette différence contredit-elle l':eqref:`eq_mdl-confidence` ? Interpréteriez-vous un intervalle court comme le signe d'une estimation précise ?
    1. Tirez les données selon la loi exponentielle de moyenne $1$ pour $n=10$, en conservant le quantile $t$ égal à $2.262$. Mesurez la couverture et comptez séparément les intervalles situés entièrement au-dessous et entièrement au-dessus de la vraie moyenne. Expliquez cette asymétrie à partir de la forme de la loi.
   :exlabel:`ex_mdl-statistics-coverage-small-n`

<!--en:9c3b232b-->
1. [code] **La méthode delta près d'une frontière.** D'après l':eqref:`eq_mdl-delta-method`, une exactitude $\hat\theta=0.90$ mesurée sur $n=1{,}000$ exemples de test a une log-cote $\log\frac{\hat\theta}{1-\hat\theta}$ dont l'erreur type vaut environ $0.105$.
    1. Simulez $100{,}000$ jeux de test en tirant le nombre de prédictions correctes selon la loi binomiale de paramètres $n=1{,}000$ et $\theta=0.9$. Comparez l'écart-type de la log-cote à la valeur fournie par la méthode delta.
    1. Recommencez avec $\theta=0.999$. Estimez la proportion de jeux de test donnant $\hat\theta=1$, comparez-la à sa valeur exacte et indiquez la log-cote d'un tel jeu de test.
    1. Quelle hypothèse sous-jacente au développement au premier ordre tombe en défaut en $\theta=0.999$ ? Calculez le nombre espéré de réponses incorrectes, $n(1-\theta)$, pour les deux valeurs de $\theta$, et expliquez pourquoi c'est ce nombre, plutôt que $n$ seul, qui détermine si l'on peut se fier à la méthode delta et à l'intervalle de Wald.
    1. Un banc d'essai comporte 30 questions et un modèle répond correctement à 29 d'entre elles. Calculez l'intervalle de Wald $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/30}$ et notez sa borne supérieure. Inversez ensuite un test : pour chaque $\theta_0$ sur une grille fine de $[0.5,1]$, calculez la valeur $p$ bilatérale exacte de $H_0\!:\theta=\theta_0$, à savoir $\min\{1,\,2\min\{P_{\theta_0}(K\le29),\,P_{\theta_0}(K\ge29)\}\}$ avec $K\sim\mathrm{Binomial}(30,\theta_0)$, et recueillez les valeurs de $\theta_0$ conservées au seuil $\alpha=0.05$. Comparez les deux intervalles ainsi que leur couverture en $\theta=0.95$ sur $100{,}000$ bancs d'essai simulés.
   :exlabel:`ex_mdl-statistics-delta-boundary`

<!--en:9447cb74-->
1. [code] **Comparaisons appariées.** ● Deux modèles évalués sur les mêmes exemples de test ou sur les mêmes graines partagent une partie de leur bruit, qu'un test apparié élimine.
    1. Dans le texte, les deux modèles sont en désaccord sur 41 questions, à 25 contre 16. Sous $H_0$, le nombre de questions réussies par B seul suit la loi $\mathrm{Binomial}(41,\tfrac12)$. Calculez la valeur $p$ bilatérale exacte et comparez-la à la valeur de Monte-Carlo de la cellule par changement de signe de la :numref:`subsec_mdl-paired-comparisons`. Fixez ensuite l'écart net à 9 et faites varier le nombre de désaccords : calculez $p$ pour 9 contre 0, 17 contre 8, 25 contre 16 et 55 contre 46. Qu'est-ce qui détermine le verdict : l'écart ou le nombre de désaccords ?
    1. Modélisez les exactitudes par graine à l'aide d'un effet de graine partagé par les deux modèles : pour la graine $s$, les exactitudes valent $0.850+u_s+e_{A,s}$ et $0.858+u_s+e_{B,s}$, où $u_s\sim\mathcal N(0,0.01^2)$ et $e_{A,s},e_{B,s}\sim\mathcal N(0,0.003^2)$ sont indépendantes. Implémentez le test par changement de signe sur les différences par graine sous forme exacte : avec $k$ graines, énumérez les $2^k$ configurations de signes au lieu d'en tirer aléatoirement. Sur $1{,}000$ expériences à $10$ graines, comparez sa puissance à celle du test de permutation non apparié `perm_p`.
    1. Recommencez avec $5$ graines. Quelle est la plus petite valeur $p$ bilatérale que le test exact par changement de signe puisse renvoyer, et qu'implique-t-elle au seuil $\alpha=0.05$ ? Une version de Monte-Carlo qui tire $999$ configurations aléatoires de signes, comme `perm_p` tire des mélanges aléatoires, rejette pourtant dans quelques pour cent de ces expériences. Pourquoi ?
   :exlabel:`ex_mdl-statistics-paired-comparisons`

<!--en:96b6c1d2-->
1. **Erreur type de la médiane.** ● Soient $x_1,\ldots,x_n$ des variables i.i.d. de fonction de répartition $F$, de médiane $m$ et de densité $f(m)>0$ en la médiane. La médiane empirique $\hat m$ est inférieure ou égale à $m+t$ exactement lorsqu'au moins la moitié des observations sont inférieures ou égales à $m+t$.
    1. La fonction de répartition empirique $\hat F_n(m+t)$ a pour moyenne $F(m+t)$ et pour variance $F(m+t)\bigl(1-F(m+t)\bigr)/n$. Utilisez le théorème central limite pour montrer que $P(\hat m\le m+t)\approx\Phi\bigl(2\sqrt n\,f(m)\,t\bigr)$ pour $t$ petit, et déduisez-en que $\textrm{se}(\hat m)\approx 1/\bigl(2f(m)\sqrt n\bigr)$. Reliez le facteur $1/f(m)$ à la pente $g'$ de l':eqref:`eq_mdl-delta-method`.
    1. Évaluez cette approximation pour la loi exponentielle de moyenne $1$ en $n=200$, et comparez-la à l'erreur type bootstrap affichée par votre exécution du bootstrap de la médiane du texte. Relancez la cellule plusieurs fois : la valeur affichée évolue entre environ $0.05$ et $0.11$. Pourquoi l'estimation bootstrap de l'erreur type d'une médiane varie-t-elle autant d'un jeu de données à l'autre, alors que celle de l'erreur type d'une moyenne ne le fait pas ?
    1. Calculez le rapport $\textrm{Var}(\hat m)/\textrm{Var}(\bar x)$ pour $n$ grand dans le cas de données gaussiennes et dans celui de données de Laplace. Quel estimateur de position choisiriez-vous pour des données à queues lourdes ?

   *Indication pour (b) :* la médiane d'un rééchantillon coïncide avec l'une des quelques valeurs observées proches de $\hat m$, et l'espacement de ces valeurs est aléatoire.
   :exlabel:`ex_mdl-statistics-median-se`

<!--en:519fcf6b-->
1. [code] **Grilles face à Monte-Carlo.** ● La :numref:`subsec_mdl-monte-carlo` compare les exposants : avec $N$ évaluations en dimension $d$, une grille d'ordre deux commet une erreur d'ordre $N^{-2/d}$ et Monte-Carlo une erreur d'ordre $N^{-1/2}$. Testez cette comparaison sur $f(\mathbf x)=\exp(-\|\mathbf x\|^2)$ sur $[0,1]^d$, dont l'intégrale vaut $\bigl(\tfrac{\sqrt\pi}{2}\operatorname{erf}(1)\bigr)^d$ d'après la règle du produit de Fubini (:numref:`sec_mdl-integral_calculus`).
    1. Implémentez la méthode du point milieu sur la grille complète de $m^d$ cubes ainsi que la moyenne de Monte-Carlo de l':eqref:`eq_mdl-monte-carlo` sur $N=m^d$ échantillons uniformes. Pour $d\in\{1,2,4,5,6\}$ et $N$ allant jusqu'à environ $10^6$, tracez l'erreur relative en fonction de $N$ en échelle log-log, en prenant pour Monte-Carlo la racine de l'erreur quadratique moyenne sur $20$ répétitions. Les pentes correspondent-elles aux exposants prédits ?
    1. En $d=4$, les exposants sont égaux. Quelle méthode est la plus précise à cette dimension ? Qu'est-ce qui fixe la constante devant chaque vitesse, et comment chaque constante évolue-t-elle avec $d$ ?
    1. Les deux erreurs peuvent être prédites. La somme du point milieu de $f$ est un produit de sommes unidimensionnelles du point milieu. La racine de l'erreur quadratique moyenne de Monte-Carlo vaut $\mathrm{sd}\bigl(f(\mathbf U)\bigr)/\sqrt N$ d'après l':eqref:`eq_mdl-mc-variance`, pour $\mathbf U$ uniforme sur $[0,1]^d$, et la règle du produit factorise $\mathbb{E}\bigl[f(\mathbf U)^2\bigr]$ en intégrales unidimensionnelles. Calculez les deux erreurs relatives prédites pour $d\in\{4,5,6\}$ en $N\approx 10^5$ et comparez-les à vos mesures. À quelle dimension $d$ les deux méthodes s'équilibrent-elles ? Avec quelle fiabilité $20$ répétitions tranchent-elles la comparaison à cette dimension $d$ ?
   :exlabel:`ex_mdl-integral-calculus-grids-monte-carlo`

<!--en:ab324b88-->
1. [code] **Jeux de test groupés.** ● Les jeux d'évaluation se composent souvent de grappes d'éléments liés, comme plusieurs questions portant sur un même texte, auquel cas le bootstrap i.i.d. sous-estime l'erreur type :cite:`Miller.2024`. Un jeu de test comporte $G$ grappes de $m$ éléments chacune, son exactitude espérée vaut $\theta$, les indicatrices de réussite de deux éléments d'une même grappe ont une corrélation $\rho$ et les éléments de grappes différentes sont indépendants.
    1. Montrez que la moyenne de $m$ variables de même variance $v$ et de corrélation deux à deux $\rho$ a pour variance $v\bigl(1+(m-1)\rho\bigr)/m$, et déduisez-en que l'exactitude $\hat\theta$ sur le jeu de test a pour variance
       $$\textrm{Var}(\hat\theta)=\frac{\theta(1-\theta)}{Gm}\bigl(1+(m-1)\rho\bigr).$$
    1. Simulez $G=100$ et $m=20$, en tirant une exactitude de grappe $\theta_g\sim\mathrm{Beta}(6.3,2.7)$ pour chaque grappe puis des éléments conditionnellement indépendants sachant $\theta_g$. Ces choix donnent $\theta=0.7$ et $\rho=1/(6.3+2.7+1)=0.1$. Sur $300$ jeux de test, comparez l'écart-type de $\hat\theta$ à l'erreur type moyenne du bootstrap i.i.d., qui rééchantillonne les éléments individuellement comme dans le bootstrap de l'exactitude du texte, et à l'erreur type moyenne du bootstrap par grappes, qui rééchantillonne des grappes entières, avec $R=1{,}000$ rééchantillons dans chaque cas. De quel facteur le bootstrap i.i.d. sous-estime-t-il l'erreur type ? Comparez ce facteur à la prédiction de (a).
   :exlabel:`ex_mdl-statistics-clustered`

<!--en:abd24a90-->
1. [code] **Le paradoxe de Stein.** ●● On observe $\mathbf x\sim\mathcal
   N(\boldsymbol\theta,\mathbf I_d)$ et l'on évalue un estimateur par son risque $\mathbb{E}\|\hat{\boldsymbol\theta}-\boldsymbol\theta\|^2$, c'est-à-dire la MSE où les carrés sont remplacés par des normes euclidiennes au carré. L'estimateur $\mathbf x$ a un risque égal à $d$ pour tout $\boldsymbol\theta$. :citet:`James.Stein.1961` ont montré que, pour $d\ge3$, l'estimateur
   $$\hat{\boldsymbol\theta}_{\textrm{JS}}=\left(1-\frac{d-2}{\|\mathbf x\|^2}\right)\mathbf x$$
   présente un risque strictement inférieur pour tout $\boldsymbol\theta$.
    1. Démontrez le lemme de Stein :cite:`Stein.1981` : si $z\sim\mathcal N(\theta,1)$ et si $h$ est dérivable avec $\mathbb{E}|h'(z)|<\infty$, alors $\mathbb{E}[(z-\theta)h(z)]=\mathbb{E}[h'(z)]$. Intégrez par parties.
    1. Pour un estimateur $\mathbf x+\mathbf g(\mathbf x)$ avec $\mathbf g$ faiblement dérivable (ici : dérivable hors de l'origine, avec $\mathbb{E}\|\mathbf g(\mathbf x)\|^2<\infty$), montrez que son risque vaut
       $$d+\mathbb{E}\|\mathbf g(\mathbf x)\|^2+2\sum_{i=1}^d\mathbb{E}\left[\frac{\partial g_i}{\partial x_i}(\mathbf x)\right].$$
       Utilisez cette identité pour montrer que $\hat{\boldsymbol\theta}_{\textrm{JS}}$ a pour risque $d-(d-2)^2\,\mathbb{E}\bigl[1/\|\mathbf x\|^2\bigr]$. Où l'argument nécessite-t-il $d\ge3$ ?
    1. Simulez les risques de $\mathbf x$, de $\hat{\boldsymbol\theta}_{\textrm{JS}}$ et de l'estimateur à partie positive $\max\bigl(0,1-(d-2)/\|\mathbf x\|^2\bigr)\mathbf x$ pour $d=10$ et $\|\boldsymbol\theta\|\in\{0,1,2,5,10,20\}$, puis tracez-les en fonction de $\|\boldsymbol\theta\|$.
    1. Écrivez le facteur optimal $c^\star$ pour $c\,\mathbf x$ en dimension $d$, analogue du facteur $c^\star$ du texte. Quelle fonction des données remplace la quantité inconnue dans $\hat{\boldsymbol\theta}_{\textrm{JS}}$, et pourquoi ce substitut devient-il précis lorsque $d$ grandit ? Comparez avec l'exercice :exref:`ex_mdl-statistics-shrinking-mean`c.
   :exlabel:`ex_mdl-statistics-stein`

<!--en:6818aac5-->
1. [extended] **Surveiller un test en cours d'exécution.** ●● Un test A/B, ou une évaluation en cours d'entraînement, est souvent observé au fil de l'arrivée des données et arrêté dès que le résultat paraît significatif :cite:`Johari.Koomen.Pekelis.ea.2017`. Soient $x_1,x_2,\ldots$ des variables i.i.d. selon $\mathcal N(\mu,1)$, soit $H_0\!:\mu=0$ et posons $S_n=\sum_{i\le n}x_i$. Le test $z$ à l'instant $n$ rejette lorsque $|S_n|/\sqrt n\ge1.96$.
    1. Simulez $4{,}000$ trajectoires de longueur $N=10{,}000$ sous $H_0$. Estimez la probabilité qu'au moins l'une des $K$ inspections régulièrement espacées rejette, pour $K\in\{1,2,5,10,100,1000,10000\}$. La loi du logarithme itéré implique que cette probabilité tend vers un lorsque la surveillance se poursuit indéfiniment. À quelle vitesse croît-elle dans votre tableau ?
    1. Munissez $\mu$ de la loi a priori $\mathcal N(0,\tau^2)$ et définissez le rapport de vraisemblance mélangé
       $$\Lambda_n=\int\prod_{i=1}^n\frac{p(x_i\mid\mu)}{p(x_i\mid0)}\,\mathcal N(\mu;0,\tau^2)\,d\mu.$$
       Montrez que $\Lambda_n=(1+n\tau^2)^{-1/2}\exp\bigl(\tau^2S_n^2/(2(1+n\tau^2))\bigr)$ et que, sous $H_0$, il s'agit d'une martingale : $\mathbb{E}[\Lambda_{n+1}\mid x_1,\ldots,x_n]=\Lambda_n$.
    1. L'inégalité de Ville, que nous admettons ici, affirme qu'une martingale positive vérifiant $\Lambda_0=1$ satisfait $P(\sup_n\Lambda_n\ge1/\alpha)\le\alpha$. Déduisez-en que rejeter au premier instant $n$ tel que $\Lambda_n\ge1/\alpha$ entraîne une erreur de première espèce d'au plus $\alpha$, quelle que soit la fréquence d'inspection des données. Établissez la frontière de rejet pour $|S_n|$ et comparez sa croissance en $n$ à celle de la frontière fixe $1.96\sqrt n$.
    1. Vérifiez par simulation l'erreur de première espèce du test séquentiel pour $\tau^2\in\{0.01,0.1,1\}$. Posez ensuite $\mu=0.2$ et prenez comme référence le test $z$ à taille fixe dont l'effectif $n$ découle de l':eqref:`eq_mdl-power-sample-size` pour une puissance de $0.8$. Pour chacune des trois valeurs de $\tau^2$, rapportez la puissance du test séquentiel à cet instant $n$, son temps d'arrêt médian et sa puissance à l'horizon $N$. Comment le choix de $\tau^2$ influe-t-il sur ces chiffres ? À quoi renonce un test valide à chaque inspection, et qu'y gagne-t-il ?
   :exlabel:`ex_mdl-statistics-peeking`

<!--en:512137e9-->
[Discussions](https://d2l.discourse.group/t/419)

<!--en:b6902b17-->
[Discussions](https://d2l.discourse.group/t/1102)

<!--en:faa63821-->
[Discussions](https://d2l.discourse.group/t/1103)

<!--en:faa63821-2-->
[Discussions](https://d2l.discourse.group/t/1103)

<!--en:3c3e83e3-->
Estimation ponctuelle, tests d'hypothèses, intervalles de confiance et rééchantillonnage bootstrap<br>**distributions d'échantillonnage · triangle biais-variance · Monte-Carlo · tests de permutation et tests $z$ · puissance statistique · intervalles de confiance · bootstrap**

<!--en:4e407765-->
::: {.slide title="921/1000 est-il vraiment meilleur que 912/1000 ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:03707427-->
- **Le jeu de test de 1000 questions :** le classifieur A obtient $912/1000$ ($91.2\%$) et le classifieur B obtient $921/1000$ ($92.1\%$), avec une erreur type par modèle $\mathrm{se} \approx 0.90\%$.

<!--en:bf7bada8-->
- **Comparaison non appariée contre appariée :** traités comme deux jeux de test indépendants, l'écart de $+0.9\%$ est noyé dans $\mathrm{se} = 1.24\%$ ; l'appariement sur les *mêmes* questions annule la difficulté partagée des questions et, pour une paire à $90\%$ contre $91\%$ en désaccord sur $4\%$ des questions, réduit le nombre d'étiquettes requis d'un facteur d'environ $9\times$.

<!--en:0c5840a3-->
::: {.slide title="Les estimateurs et leur distribution d'échantillonnage"}

<!--en:a14ea64e-->
[Fluctuations sur des jeux de données hypothétiques]{.kicker}

<!--en:2d463b78-->
Un **estimateur** $\hat{\theta}_n = T(x_1, \dots, x_n)$ est toute règle qui associe à un échantillon aléatoire de taille $n$ une estimation du paramètre. Sa loi lors de tirages répétés de l'ensemble du jeu de données est sa **distribution d'échantillonnage** :

<!--en:8ae3f390-->
- **Exactitude de test comme proportion empirique :** soit $x_i \in \{0, 1\}$ l'indicatrice d'une réponse correcte à la question $i$ ($x_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bernoulli}(\theta)$). L'exactitude empirique $\hat{\theta}_n = \frac{1}{n}\sum_{i=1}^n x_i$ a pour moments exacts :
  $$\mathbb{E}[\hat{\theta}_n] = \theta, \qquad \mathrm{Var}(\hat{\theta}_n) = \frac{\theta(1 - \theta)}{n}, \qquad \mathrm{se}(\hat{\theta}_n) = \sqrt{\frac{\theta(1 - \theta)}{n}}$$

<!--en:97971079-->
- Simulation de $10{,}000$ jeux de test indépendants de taille $n = 1{,}000$ pour une exactitude réelle $\theta = 0.912$ :

<!--en:ade687ea-->
**Le modèle mental fondamental de la statistique fréquentiste :** on n'observe en réalité qu'*un seul* jeu de test, mais on évalue la fiabilité de la règle choisie en analysant sa dispersion sur les $10{,}000$ jeux de test hypothétiques non tirés.

<!--en:53c9e663-->
::: {.slide title="Biais et erreur type : décalage contre dispersion"}

<!--en:2e47a789-->
[Deux modes distincts d'erreur d'estimation]{.kicker}

<!--en:85e72173-->
- **Biais (décalage systématique du centre par rapport à $\theta$) :**
  $$\mathrm{Bias}(\hat{\theta}_n) = \mathbb{E}[\hat{\theta}_n] - \theta \quad (\text{unbiased if } \mathrm{Bias} = 0\ \forall\theta)$$

<!--en:62407025-->
- **Variance et erreur type (largeur autour de $\mathbb{E}[\hat{\theta}_n]$) :**
  $$\mathrm{Var}(\hat{\theta}_n) = \mathbb{E}\Bigl[\bigl(\hat{\theta}_n - \mathbb{E}[\hat{\theta}_n]\bigr)^2\Bigr], \quad \mathrm{se}(\hat{\theta}_n) = \sqrt{\mathrm{Var}(\hat{\theta}_n)}$$

<!--en:871aa989-->
- **Référence ($n = 30$ tirages selon $\mathcal{N}(1, 16)$) :**
  - Moyenne empirique $\bar{x}$ : $\mathrm{Bias} = 0$, $\mathrm{se} = 4/\sqrt{30} \approx 0.73$.
  - Moyenne rétrécie $0.65\,\bar{x}$ : $\mathrm{Bias} = -0.35$, $\mathrm{se} = 0.65(0.73) \approx 0.47$.

<!--en:a8cde197-->
::: {.slide title="Pourquoi diviser par n sous-estime la variance"}

<!--en:18a0dfca-->
[Correction de Bessel en n − 1 et degrés de liberté]{.kicker}

<!--en:991fcaac-->
- **Pourquoi $\bar{x}$ réduit les résidus :** la moyenne empirique $\bar{x}$ minimise $\sum_i (x_i - c)^2$ pour l'échantillon observé, rendant $\sum_i (x_i - \bar{x})^2$ inférieure à $\sum_i (x_i - \mu)^2$ d'exactement $n(\bar{x} - \mu)^2$.

<!--en:60bef330-->
- **Correction de Bessel (`ddof=1`) :** diviser par $n - 1$ degrés de liberté rend $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ sans biais ($\mathbb{E}[s^2] = \sigma^2$).

<!--en:3c20f7f4-->
::: {.slide title="La décomposition biais-variance comme théorème de Pythagore"}

<!--en:216f68fa-->
[Décomposition orthogonale de l'erreur]{.kicker}

<!--en:886b3925-->
- **L'erreur quadratique moyenne (MSE)** mesure la distance quadratique totale à la vraie valeur $\theta$ :
  $$\mathrm{MSE}(\hat{\theta}_n) = \mathbb{E}\bigl[(\hat{\theta}_n - \theta)^2\bigr] = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$$

<!--en:41825d2d-->
- **Démonstration et géométrie :** en posant $m = \mathbb{E}[\hat{\theta}_n]$ et en écrivant $\hat{\theta}_n - \theta = (\hat{\theta}_n - m) + (m - \theta)$, la fluctuation centrée $\hat{\theta}_n - m$ est orthogonale au biais constant $m - \theta$ pour le produit scalaire $\langle U, V \rangle = \mathbb{E}[UV]$ :
  $$\mathbb{E}\bigl[(\hat{\theta}_n - m)(m - \theta)\bigr] = (m - \theta)\,\underbrace{\mathbb{E}[\hat{\theta}_n - m]}_{0} = 0$$

<!--en:3ee89434-->
- **Hypoténuse pythagoricienne :** $\sqrt{\mathrm{MSE}} = \sqrt{\mathrm{Bias}^2 + \mathrm{se}^2}$ ($0.65\bar{x}$ a une hypoténuse de $0.59 < 0.73$).

<!--en:bc59e313-->
::: {.slide title="Classement empirique : le rétrécissement biaisé bat le sans biais"}

<!--en:ae909843-->
[Sans biais ne veut pas dire précis]{.kicker}

<!--en:d8a3761e-->
Comparaison de la moyenne empirique $\bar{x}$, de la moyenne rétrécie $0.65\,\bar{x}$ et de la médiane empirique sur $10{,}000$ jeux de données de $n = 30$ tirages selon $\mathcal{N}(1, 16)$ :

<!--en:49ec8272-->
**Efficacité relative de la médiane par rapport à la moyenne :** pour des données gaussiennes, la médiane empirique est sans biais par symétrie, mais sa variance asymptotique vaut $\frac{\pi}{2}\frac{\sigma^2}{n} \approx 1.57\frac{\sigma^2}{n}$ ($0.80$ contre $0.53$ en $n=30$), soit une efficacité de $2/\pi \approx 64\%$.

<!--en:9faca0a6-->
::: {.slide title="Rétrécissement optimal et compromis biais-variance"}

<!--en:73bce54c-->
[La régularisation en miniature]{.kicker}

<!--en:267298d2-->
- Pour l'estimateur rétréci $c\,\bar{x}$ ($0 < c < 1$), la MSE est la somme de deux paraboles en $c$ :
  $$\mathrm{MSE}(c) = (1 - c)^2\theta^2 + c^2\frac{\sigma^2}{n}$$

<!--en:8504d7fd-->
- Poser $\frac{d}{dc}\mathrm{MSE}(c) = 0$ donne le rétrécissement optimal :
  $$c^\star = \frac{\theta^2}{\theta^2 + \sigma^2/n} < 1, \quad \mathrm{MSE}(c^\star) = \frac{\theta^2\,\sigma^2/n}{\theta^2 + \sigma^2/n} < \frac{\sigma^2}{n}$$

<!--en:0c23623d-->
- **L'écueil :** $c^\star$ dépend du paramètre inconnu $\theta$ (en $\theta=1$, $c^\star \approx 0.65$ donne $\mathrm{MSE} = 0.35$ ; si $\theta=10$, $c=0.65$ donne $\mathrm{MSE} = 12.5 \gg 0.53$). En dimension $d \ge 3$, le **rétrécissement de James-Stein** guidé par les données $\left(1 - \frac{d-2}{\|\mathbf{x}\|^2}\right)\mathbf{x}$ bat $\mathbf{x}$ pour *tout* $\boldsymbol{\theta}$.

<!--en:c315a078-->
::: {.slide title="Convergence et loi faible des grands nombres"}

<!--en:67c2f1b9-->
[Convergence asymptotique quand n → ∞]{.kicker}

<!--en:b4cfcd7b-->
Un estimateur $\hat{\theta}_n$ est **convergent** ($\hat{\theta}_n \xrightarrow{P} \theta$) si $P(|\hat{\theta}_n - \theta| > \varepsilon) \to 0$ quand $n \to \infty$ pour toute tolérance $\varepsilon > 0$. Appliquer l'inégalité de Markov à $(\hat{\theta}_n - \theta)^2 > \varepsilon^2$ relie directement la convergence à la MSE :

<!--en:0f2f0896-->
- **Condition suffisante de convergence :** si $\mathrm{Bias}(\hat{\theta}_n) \to 0$ et $\mathrm{Var}(\hat{\theta}_n) \to 0$ quand $n \to \infty$, alors $\hat{\theta}_n \xrightarrow{P} \theta$.
  - *Convergent malgré un biais à $n$ fini :* la variance par substitution $s_0^2 = \frac{n-1}{n}s^2$ a un biais $-\sigma^2/n \to 0$ et une variance $O(1/n) \to 0$.
  - *Non convergent malgré un biais nul :* la première observation $\hat{\theta}_n = x_1$ vérifie $\mathrm{Bias} = 0$ mais $\mathrm{Var} = \sigma^2 \not\to 0$.

<!--en:1b51fa4d-->
- **Proposition (loi faible des grands nombres) :** pour $x_1, \dots, x_n$ i.i.d. de moyenne $\mu$ et de variance $\sigma^2 < \infty$, $\bar{x}_n$ vérifie $\mathrm{Bias} = 0$ et $\mathrm{Var}(\bar{x}_n) = \sigma^2/n$, d'où
  $$P\bigl(|\bar{x}_n - \mu| > \varepsilon\bigr) \le \frac{\sigma^2}{n\,\varepsilon^2} \xrightarrow{n \to \infty} 0 \implies \bar{x}_n \xrightarrow{P} \mu$$

<!--en:172de98a-->
::: {.slide title="Estimation de Monte-Carlo face aux grilles déterministes"}

<!--en:af920fdf-->
[Vaincre le fléau de la dimension]{.kicker}

<!--en:66ac4047-->
- **Fléau de la dimension sur les grilles :** une grille du point milieu d'ordre deux à $N = \epsilon^{-d}$ points commet une erreur en $O(\epsilon^2) = O(N^{-2/d})$, qui s'effondre en grande dimension.

<!--en:098e702a-->
- **Monte-Carlo indépendant de la dimension :** la moyenne de $N$ tirages i.i.d. converge en $\sigma N^{-1/2}$ dans *toute* dimension $d$, faisant jeu égal avec les grilles du point milieu en $d = 4$ et l'emportant pour tout $d > 4$.

<!--en:1372cfdd-->
::: {.slide title="Convergence de Monte-Carlo : trajectoire unique contre erreur quadratique moyenne"}

<!--en:45fe54f7-->
[Vérification empirique de σ / √n]{.kicker}

<!--en:4fdeeb8a-->
- Estimation de $\int_0^1 e^{-x^2}\,dx = \mathbb{E}[e^{-U^2}] = \frac{\sqrt{\pi}}{2}\mathrm{erf}(1) \approx 0.746824$ avec $U \sim \mathrm{Unif}(0, 1)$ ($\sigma = \mathrm{sd}(e^{-U^2}) \approx 0.201$) :
  - $n = 10^2$ : $\sigma/\sqrt{n} \approx 2.0 \times 10^{-2}$ ;
  - $n = 10^4$ : $\sigma/\sqrt{n} \approx 2.0 \times 10^{-3}$.

<!--en:b61b3946-->
- **Trajectoire unique contre erreur quadratique sur un ensemble :** une moyenne cumulée unique oscille et plonge brusquement chaque fois que son erreur franchit zéro, tandis que la racine de l'erreur quadratique moyenne sur $200$ exécutions indépendantes épouse la droite théorique $\sigma/\sqrt{n}$ de pente $-1/2$ sur quatre ordres de grandeur.

<!--en:9955a31a-->
::: {.slide title="Tests d'hypothèses : loi sous l'hypothèse nulle et valeurs p"}

<!--en:333a1bde-->
[Comparer des modèles sur différentes graines aléatoires]{.kicker}

<!--en:94acf86c-->
Supposons que l'on entraîne le modèle A et le modèle B sur $k = 20$ graines aléatoires chacun (écart-type entre graines $\sigma = 1.0\%$, amélioration réelle $\mu_B - \mu_A = +0.8\%$). Peut-on déterminer à partir de ces $40$ nombres que le modèle B est meilleur ?

<!--en:d44556dc-->
- **Hypothèse nulle ($H_0$) :** les deux ensembles d'exactitudes proviennent de la même loi ($\mu_A = \mu_B$).

<!--en:e35bf283-->
- **Hypothèse alternative ($H_A$) :** les lois diffèrent ($\mu_A \ne \mu_B$).

<!--en:fc1bc442-->
- **Test de permutation (Fisher, 1935) :** sous $H_0$, les étiquettes de groupe `"A"` et `"B"` n'ont aucune signification. Réunir les $40$ scores, les répartir aléatoirement en deux groupes de $20$ sur $R$ permutations et calculer la **valeur $p$** bilatérale :
  $$p = \frac{1 + \#\bigl\{r : |\text{gap}_r| \ge |\text{gap}_{\text{obs}}|\bigr\}}{R + 1}$$

<!--en:99939037-->
::: {.slide title="Implémenter un test de permutation vectorisé en code"}

<!--en:cc438e6c-->
[Comparaison de modèles sans hypothèse de loi]{.kicker}

<!--en:076ccef5-->
Vectorisation de $R$ réétiquetages aléatoires des exactitudes regroupées et test sur $k = 20$ graines par modèle :

<!--en:e0cb3965-->
**Pourquoi le $+1$ au numérateur et au dénominateur est essentiel :** traiter l'étiquetage observé comme l'un des $R + 1$ ordres échangeables sous $H_0$ assure que le rang de l'écart observé est uniforme sur $\{1, \dots, R+1\}$, garantissant $P_{H_0}(p \le \alpha) \le \alpha$.

<!--en:b55a8d4c-->
::: {.slide title="Le test z paramétrique et les régions de rejet"}

<!--en:8abd4abf-->
[Test d'hypothèse analytique]{.kicker}

<!--en:94085212-->
- Pour $x_1, \dots, x_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$ avec $\sigma$ connu, le test de $H_0 : \mu = 0$ utilise la statistique centrée réduite :
  $$T = \frac{\bar{x}}{\sigma / \sqrt{n}} = \frac{\sqrt{n}\,\bar{x}}{\sigma} \;\underset{H_0}{\sim}\; \mathcal{N}(0, 1)$$

<!--en:fa9d8187-->
- **Valeur $p$ bilatérale et seuil critique :**
  $$p = 2\bigl(1 - \Phi(|T|)\bigr) \le \alpha \iff |T| \ge z_{1 - \alpha/2}$$
  En $\alpha = 0.05$, $z_{0.975} \approx 1.96$ : on rejette $H_0$ dès que $\bar{x}$ s'écarte de $0$ de plus de $1.96$ erreur type.

<!--en:4d3824c5-->
- **Comparaison de graines à deux échantillons :** $T = \frac{\bar{x}_B - \bar{x}_A}{\sigma\sqrt{2/k}}$ a pour erreur type $\mathrm{se} = 0.01\sqrt{2/20} \approx 0.00316$ ($+0.008$ représente $2.53\,\mathrm{se}$).

<!--en:11339572-->
::: {.slide title="Erreur de première espèce, erreur de seconde espèce et puissance statistique"}

<!--en:9f2cee16-->
[La matrice de décision 2×2 d'une expérience]{.kicker}

<!--en:31fea5d0-->
- **Erreur de première espèce (faux positif, taux $\alpha$) :** rejeter $H_0$ alors que $H_0$ est vraie (revendiquer une amélioration illusoire).

<!--en:4d11b122-->
- **Erreur de seconde espèce (faux négatif, taux $\beta$) :** ne pas rejeter $H_0$ alors que $H_A$ est vraie (manquer un gain réel).

<!--en:f45785af-->
- **Puissance statistique ($1 - \beta$) :** probabilité de détecter un effet réel de taille $\delta$ :
  $$1 - \beta = P(\text{reject } H_0 \mid H_A \text{ true})$$

<!--en:8b685596-->
- **Deux erreurs d'interprétation classiques de la valeur $p$ à éviter :**
  1. $p$ vaut $P(\text{data this extreme} \mid H_0)$, et **non** $P(H_0 \mid \text{data})$.
  2. $p > 0.05$ ne prouve **pas** que $H_0$ est vraie : un test manquant de puissance ($k = 5$ graines) passe régulièrement à côté de gains réels.

<!--en:72953427-->
::: {.slide title="Pourquoi les valeurs p sont uniformes sous l'hypothèse nulle"}

<!--en:6c412572-->
[Calibration exacte du taux de faux positifs]{.kicker}

<!--en:077187ae-->
**Proposition :** si $T$ admet une fonction de répartition continue $F$ sous $H_0$, alors la valeur $p$ unilatérale $p = 1 - F(T)$ et la valeur $p$ bilatérale $p = 2\min\{F(T), 1 - F(T)\}$ suivent toutes deux la loi $\mathrm{Unif}(0, 1)$ sous $H_0$, d'où $P_{H_0}(p \le \alpha) = \alpha$.

<!--en:aa54b46a-->
- **Démonstration :** par la réciproque de l'échantillonnage par inversion, $U = F(T)$ vérifie $P(U \le u) = P(T \le F^{-1}(u)) = F(F^{-1}(u)) = u$, donc $U \sim \mathrm{Unif}(0, 1)$. Ainsi $P(2\min\{U, 1-U\} \le \alpha) = P(U \le \alpha/2) + P(U \ge 1 - \alpha/2) = \alpha/2 + \alpha/2 = \alpha$. $\blacksquare$

<!--en:7d49a341-->
::: {.slide title="Analyse de puissance et dimensionnement de l'échantillon"}

<!--en:36bf7723-->
[Pourquoi 5 graines manquent les vrais gains et loi d'échelle en 1/δ²]{.kicker}

<!--en:c32c6ba3-->
- Sous $H_A$ avec un effet standardisé $\delta = |\mu|/\sigma$, $T \sim \mathcal{N}(\delta\sqrt{n}, 1)$ rejette lorsque $T \ge z_{1-\alpha/2}$, ce qui donne la puissance :
  $$1 - \beta \approx \Phi\bigl(\delta\sqrt{n} - z_{1-\alpha/2}\bigr)$$

<!--en:78eda780-->
- **Taille d'échantillon pour une puissance cible $1 - \beta$ ($\alpha = 0.05$, puissance $0.80$ $\implies$ $z_{0.975} + z_{0.80} = 1.96 + 0.842 = 2.802$) :**
  $$n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2}{\delta^2} \approx \frac{7.85}{\delta^2}$$
  (Doublée à $k \approx \frac{15.7}{\delta^2}$ par groupe pour un test à deux échantillons).

<!--en:69baef28-->
- Pour $\delta = 0.8$, une puissance de $80\%$ requiert $k = 25$ graines par modèle ($k = 20$ donne une puissance de $72\%$ ; $k = 5$ seulement $24\%$).

<!--en:89656cdb-->
::: {.slide title="Comparaisons appariées : éliminer le bruit partagé"}

<!--en:a3709aea-->
[Pourquoi des modèles concurrents doivent partager le même jeu de test]{.kicker}

<!--en:2a41f6e1-->
Évaluer le classifieur A ($912/1000$) et le classifieur B ($921/1000$) sur les *mêmes* $1{,}000$ questions permet d'analyser la différence par question $d_i = x_{B,i} - x_{A,i} \in \{-1, 0, +1\}$. Lorsque $959$ accords donnent $d_i = 0$ et que seules $41$ questions diffèrent ($25$ pour B, $16$ pour A), le **test de permutation par changement de signe** inverse aléatoirement les signes sur les $41$ désaccords :

<!--en:40544343-->
- **Économie massive d'échantillons ($9\times$ moins d'étiquettes) :** puisque $\mathrm{Var}(X_B - X_A) = \mathrm{Var}(X_B) + \mathrm{Var}(X_A) - 2\,\mathrm{Cov}(X_B, X_A)$, la corrélation positive sur les questions partagées réduit drastiquement le bruit. Détecter une exactitude de $91\%$ contre $90\%$ lorsque les modèles diffèrent sur $4\%$ des questions ($\mathrm{Var}(d_i) \approx 0.0399$) demande **$n \approx 3{,}100$ questions appariées** contre **$13{,}500$ questions non appariées par modèle** ($27{,}000$ au total).

<!--en:1b840b79-->
::: {.slide title="Tests multiples, p-hacking et correction de Bonferroni"}

<!--en:a78a65f4-->
[Contrôler les fausses découvertes dans les balayages d'hyperparamètres]{.kicker}

<!--en:1897ab91-->
- **Inflation des faux positifs :** tester $m = 20$ modèles nuls au seuil $\alpha = 0.05$ produit au moins une fausse découverte avec la probabilité $1 - 0.95^{20} \approx \mathbf{64.2\%}$.

<!--en:ad5d1cd0-->
- **Correction de Bonferroni ($\alpha/m$) :** ne rejeter que lorsque $p_j \le \alpha/m$ garantit $\mathrm{FWER} \le m(\alpha/m) = \alpha$ via la borne de l'union, même pour des tests corrélés.

<!--en:d9df1a6f-->
- **Benjamini-Hochberg (FDR $\le \alpha$) :** trier $p_{(1)} \le \dots \le p_{(m)}$ et trouver le plus grand $k$ vérifiant $p_{(k)} \le \frac{k}{m}\alpha$ préserve la puissance sur les grands balayages ($m \gg 100$).

<!--en:33745637-->
::: {.slide title="Intervalles de confiance : taux de succès de la procédure face à la vérité"}

<!--en:77603ac8-->
[Garantie de couverture fréquentiste]{.kicker}

<!--en:3e646292-->
- Un **intervalle de confiance de niveau $1 - \alpha$** est un intervalle aléatoire $C_n = [L(x_{1:n}), U(x_{1:n})]$ dont la procédure de construction enferme le paramètre fixe $\theta$ avec une probabilité d'au moins $1 - \alpha$ :
  $$P_\theta(C_n \ni \theta) \ge 1 - \alpha \quad \text{for every } \theta$$

<!--en:19560925-->
- **Où réside l'aléa :** $\theta$ est fixe ; c'est l'intervalle $C_n$ qui se déplace d'un échantillon à l'autre. Sur $100$ expériences indépendantes, $\sim 95$ intervalles couvrent $\theta$ et $\sim 5$ le manquent.

<!--en:4fd4e704-->
- **Confiance contre crédibilité (pièce à $9/13$) :**
  - *IC fréquentiste de Wald à $95\%$ $(0.44, 0.94)$ :* la procédure vise une couverture à $95\%$ du paramètre fixe $\theta$ sur des expériences répétées, mais seulement asymptotiquement : avec $13$ lancers, elle couvre environ $91\%$ du temps en $\theta = 1/2$.
  - *Intervalle de crédibilité bayésien à $95\%$ $(0.42, 0.87)$ :* sous la loi a priori $\mathrm{Beta}(1,1)$, $P(\theta \in (0.42, 0.87) \mid x=9) = 0.95$.

<!--en:77b75a6a-->
::: {.slide title="Intervalles de confiance gaussiens, de Student et de Wald"}

<!--en:8cf243c6-->
[Inverser la distribution d'échantillonnage]{.kicker}

<!--en:d4036fae-->
Renverser l'énoncé probabiliste $|\bar{x} - \mu| \le h \iff \mu \in [\bar{x} - h, \bar{x} + h]$ fournit l'intervalle de confiance :

<!--en:23a83e45-->
- **$\sigma$ connu contre $s$ estimé :** lorsque $\sigma$ est connu, $h = z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}$ ($1.96\frac{\sigma}{\sqrt{n}}$ à $95\%$). Remplacer $\sigma$ par l'écart-type empirique $s$ introduit un bruit supplémentaire au dénominateur, de sorte que $(\bar{x} - \mu)/(s/\sqrt{n}) \sim t_{n-1}$ exige le **quantile de la loi $t$ de Student** à queues plus lourdes $t_{n-1, 0.975}$ ($12.71$ en $n=2$ ; $2.776$ en $n=5$ ; $1.984$ en $n=100 \to 1.96$).

<!--en:851910d2-->
- **Intervalle de Wald pour l'exactitude ($\hat{\theta} \pm 1.96\sqrt{\hat{\theta}(1-\hat{\theta})/n}$)** et couverture empirique sur $1{,}000$ essais en $n = 100$ :

<!--en:86b8f981-->
::: {.slide title="Dualité test-intervalle et méthode delta"}

<!--en:a42d5c2f-->
[Inverser des tests et propager des barres d'erreur à travers des fonctions]{.kicker}

<!--en:ae8faeec-->
**1. Dualité entre tests et ensembles de confiance**

<!--en:61bf988c-->
- Un test bilatéral de niveau $\alpha$ de $H_0 : \mu = \mu_0$ ne rejette pas $H_0$ si et seulement si $|\bar{x} - \mu_0| \le 1.96\frac{\sigma}{\sqrt{n}} \iff \mu_0 \in [\bar{x} - h, \bar{x} + h]$.

<!--en:be52aa5a-->
- **Théorème universel d'inversion :** pour *tout* test de niveau $\alpha$ de $H_0 : \theta = \theta_0$, le recueil de toutes les valeurs non rejetées du paramètre
  $$C_n = \bigl\{\theta_0 : \text{test of } H_0:\theta=\theta_0 \text{ does not reject}\bigr\}$$
  forme automatiquement un ensemble de confiance exact de niveau $1 - \alpha$.

<!--en:8390ec66-->
- **Corriger le débordement au bord ($29/30$ réponses correctes) :** l'intervalle de Wald $(0.90, 1.03)$ dépasse $1.0$, tandis que l'inversion du test binomial exact maintient $(0.83, 0.999) \subset [0, 1]$.

<!--en:a5cd39ba-->
**2. La méthode delta pour les fonctions régulières $g(\hat{\theta})$**

<!--en:5a846553-->
- Comment l'incertitude sur $\hat{\theta}$ se propage-t-elle à $g(\hat{\theta})$ (p. ex. la log-cote) ? La linéarisation $g(\hat{\theta}) \approx g(\theta) + g'(\theta)(\hat{\theta} - \theta)$ rééchelonne l'erreur type par la pente locale :
  $$\mathrm{se}\bigl(g(\hat{\theta})\bigr) \approx \bigl|g'(\hat{\theta})\bigr|\,\mathrm{se}(\hat{\theta})$$
  (ou $\mathrm{Var}(g(\hat{\boldsymbol{\theta}})) \approx \nabla g^\top \boldsymbol{\Sigma}\nabla g$ dans le cas vectoriel).

<!--en:893def4d-->
- **Log-cote de $\hat{\theta} = 0.90$ ($n = 1{,}000$, $\mathrm{se} = 0.0095$) :**
  puisque $g(\theta) = \log\frac{\theta}{1-\theta}$ a pour dérivée $g'(0.9) = \frac{1}{0.9 \times 0.1} \approx 11.11$, on obtient $\mathrm{se}(\text{log-odds}) \approx 11.11 \times 0.0095 \approx \mathbf{0.105}$.

<!--en:d87e18b0-->
::: {.slide title="Le bootstrap non paramétrique : rééchantillonnage par substitution"}

<!--en:5f86a0c6-->
[Des barres d'erreur là où aucune formule analytique n'existe]{.kicker}

<!--en:86640d5a-->
- **Principe de substitution d'Efron (1979) :** remplacer la vraie loi inconnue $F$ par la loi empirique $\hat{F}_n$ (masse $1/n$ en chaque point observé $x_i$).

<!--en:df620a7e-->
- **Algorithme en trois étapes :**
  1. Tirer $n$ points dans $\{x_1, \dots, x_n\}$ **avec remise**.
  2. Recalculer la statistique $\hat{\theta}^*_r$ sur le rééchantillon $r$.
  3. Répéter $R$ fois ; utiliser $\mathrm{sd}(\hat{\theta}^*_{1:R})$ comme $\mathrm{se}(\hat{\theta})$ et les quantiles à $2.5\%$ et $97.5\%$ comme IC par percentiles à $95\%$.

<!--en:d584aebf-->
- Fonctionne automatiquement pour des métriques complexes (médiane, AUC, F1, BLEU) lorsque les observations sont i.i.d. et que la fonctionnelle est régulière.

<!--en:80abbed3-->
::: {.slide title="Vérification du bootstrap et deux échecs classiques"}

<!--en:917df73b-->
[Quand le rééchantillonnage réussit et quand il échoue]{.kicker}

<!--en:fe6fe719-->
- **Succès sur les statistiques régulières :** retrouve l'erreur type exacte de $0.0090$ sur l'exactitude et estime l'erreur type de la médiane d'une loi $\mathrm{Exp}(1)$ ($\approx 0.071$) sans connaître la densité $f(m)$ :

<!--en:34938505-->
- **Échec 1 : extrêmes non réguliers ($\hat{\theta} = \max_i x_i$ sur $U(0, \theta)$) :** tout rééchantillon vérifie $\hat{\theta}^* \le \hat{\theta} < \theta$ (couverture d'IC de $0\%$) et empile de la masse au maximum empirique :
  $$P(\hat{\theta}^* = \hat{\theta}) = 1 - \left(1 - \frac{1}{n}\right)^n \xrightarrow{n \to \infty} 1 - \frac{1}{e} \approx 0.632$$

<!--en:e923e480-->
- **Échec 2 : bancs d'essai groupés ($G$ textes $\times$ $m$ questions, corrélation intra-texte $\rho$) :**
  $$\mathrm{Var}(\hat{\theta}) = \frac{\theta(1 - \theta)}{Gm}\bigl(1 + (m - 1)\rho\bigr)$$
  En $m = 20, \rho = 0.1$, rééchantillonner les questions individuellement sous-estime $\mathrm{se}$ d'un facteur $\sqrt{2.9} \approx \mathbf{1.7\times}$. **Remède :** appliquer un bootstrap par grappes sur les textes entiers.

<!--en:48d8fa51-->
::: {.slide title="Vérification des acquis : correction de Bessel, puissance et bootstrap"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:36bf4d3d-->
Vérifier la maîtrise des notions sur trois problèmes pratiques de planification statistique :

<!--en:bc9846f7-->
1. **Taille d'échantillon pour un effet cible :** à l'aide de $n \approx 7.85/\delta^2$ ($\alpha = 0.05$, puissance de $80\%$), combien d'observations indépendantes faut-il pour détecter un effet standardisé $\delta = 0.5$ ? Et combien si $\delta$ est divisé par cinq pour passer à $\delta = 0.1$ ?

<!--en:35d602e6-->
2. **Barres d'erreur d'un banc d'essai groupé :** un banc d'essai en vision comporte $G = 200$ vidéos à raison de $m = 16$ trames par vidéo. Les prédictions sur les trames d'une même vidéo ont une corrélation $\rho = 0.2$. De quel facteur un bootstrap naïf au niveau des trames sous-estime-t-il la véritable erreur type ?

<!--en:502d61aa-->
3. **Pourquoi le maximum empirique se répète dans $63.2\%$ des rééchantillons :** dans un échantillon de $n$ points distincts, quelle est la probabilité qu'une observation donnée $x_i$ ne soit *jamais* sélectionnée dans un rééchantillon bootstrap de taille $n$ lorsque $n \to \infty$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:c0df709d-->
1. Pour $\delta = 0.5$, $n \approx 7.85 / 0.25 \approx \mathbf{32}$ observations. Diviser $\delta$ d'un facteur $5\times$ pour passer à $0.1$ exige $5^2 = 25\times$ plus de données : $n \approx 7.85 / 0.01 = \mathbf{785}$ observations.

<!--en:8771e334-->
2. Le facteur d'inflation de la variance vaut $1 + (m - 1)\rho = 1 + 15(0.2) = 4.0$, de sorte que le bootstrap naïf au niveau des trames sous-estime la vraie erreur type d'un facteur **$\sqrt{4.0} = 2.0\times$**.

<!--en:7aa09c20-->
3. Chacun des $n$ tirages manque $x_i$ avec la probabilité $1 - 1/n$, si bien que les $n$ tirages manquent tous $x_i$ avec la probabilité **$(1 - 1/n)^n \to e^{-1} \approx 36.8\%$** (ce qui signifie que chaque rééchantillon inclut $\approx 63.2\%$ des points originaux distincts).

<!--en:b2b06a82-->
::: {.slide title="Résumé : estimation et tests statistiques"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:f1bb0327-->
| Outil statistique | Formule ou règle mathématique | Valeur repère dans §{sec_mdl-statistics} | Rôle en ingénierie de l'apprentissage profond |

<!--en:76fe15f8-->
| **Proportion empirique $\hat{\theta}_n$** | $\mathbb{E}[\hat{\theta}_n] = \theta$, $\mathrm{se}(\hat{\theta}_n) = \sqrt{\theta(1-\theta)/n}$ | $912/1000 \implies 91.2\% \pm 0.90\%$ ($\mathrm{se}$) | Barres d'erreur sur l'exactitude de test en classification |

<!--en:2abfd26e-->
| **Variance sans biais $s^2$** | $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ (`ddof=1`) | Diviser par $n$ induit un biais $-\sigma^2/n$ | Estimation de la variance entre graines à petit $k$ |

<!--en:249b9232-->
| **Triangle biais-variance** | $\mathrm{MSE}(\hat{\theta}_n) = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$ | La moyenne rétrécie $0.65\bar{x}$ ($0.35$) bat $\bar{x}$ ($0.53$) | Régularisation, rétrécissement et complexité du modèle |

<!--en:ade237bc-->
| **Intégration de Monte-Carlo** | $\mathrm{RMSE}(\frac{1}{N}\sum_{i=1}^N g(\mathbf{x}_i)) = \sigma / \sqrt{N}$ | Bat les grilles d'ordre $2$ ($N^{-2/d}$) pour $d > 4$ | Estimation en grande dimension $d$ de la perte, de l'ELBO et du gradient |

<!--en:1d8dcdce-->
| **Tests de permutation et appariés** | $p = \frac{1 + \#\{\|\text{gap}_r\| \ge \|\text{gap}_{\text{obs}}\|\}}{R+1}$ ; $P_{H_0}(p \le \alpha) \le \alpha$ | L'appariement réduit le budget $90\%\text{ vs. }91\%$ d'un facteur $9\times$ | Comparaison de modèles sur jeux de test ou graines partagés |

<!--en:f5df41be-->
| **Puissance et taille d'échantillon** | $1 - \beta \approx \Phi(\delta\sqrt{n} - z_{1-\alpha/2})$ ; $n \approx 7.85/\delta^2$ | $\delta = 0.8$ : $k=25$ graines ($80\%$), $k=5$ ($24\%$) | Dimensionnement des études d'ablation et Bonferroni ($\alpha/m$) |

<!--en:7d364e7e-->
| **Intervalles de confiance et bootstrap** | $P_\theta(C_n \ni \theta) \ge 1-\alpha$ ; rééchantillonner $n$ avec remise | $\bar{x} \pm t_{n-1, 0.975}s/\sqrt{n}$ ; rééchantillonnage par grappes | Incertitude valide pour l'exactitude, la log-cote et F1/BLEU |
