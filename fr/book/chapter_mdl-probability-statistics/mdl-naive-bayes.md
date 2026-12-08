<!--en:abc623fb-->
# Classifieur bayésien naïf

<!--en:2528f4d3-->
Dans la :numref:`sec_softmax_concise`, nous avons entraîné une régression softmax sur Fashion-MNIST par descente de gradient directement sur la probabilité de l'étiquette sachant l'image. Cet ajustement produisait 7850 paramètres (un poids par pixel et par classe, plus dix biais), atteignait environ 83 % d'exactitude et réussissait le contrôle de calibration de la :numref:`sec_classification`. La descente de gradient n'est toutefois pas la seule façon de construire un classifieur. Nous pouvons tout aussi bien décrire comment chaque classe engendre ses images, en modélisant l'aspect typique d'un manteau ou d'une sandale, puis laisser la formule de Bayes inverser cette description pour en faire une prédiction. Quelle est l'efficacité de cette approche alternative, et à quoi renonçons-nous en la choisissant ?

<!--en:1430b057-->
L'obstacle immédiat est le passage à l'échelle. Décrire à quoi ressemblent des manteaux revient à attribuer une probabilité à chaque image envisageable. Même en réduisant chaque pixel à un seul bit (encré ou blanc), il existe bien plus d'images $28\times28$ possibles que d'atomes dans l'univers observable, alors que nous ne disposons que de 60 000 images d'entraînement. Le classifieur *bayésien naïf* (naive Bayes) contourne cet obstacle grâce à une unique hypothèse audacieuse : une fois la classe connue, les caractéristiques ne nous apprennent plus rien les unes sur les autres.

<!--en:50359633-->
Cette idée remonte aux travaux pionniers de Maron sur le tri de documents d'après les mots qu'ils contiennent :cite:`Maron.1961`, et elle a propulsé les filtres anti-pourriel des années 1990 :cite:`Sahami.Dumais.Heckerman.ea.1998`. Sous l'hypothèse d'indépendance, un filtre anti-pourriel n'a besoin de connaître que la fréquence d'apparition de chaque mot dans les courriels indésirables par rapport aux courriels ordinaires, et un classifieur de vêtements n'a besoin de connaître que la fréquence à laquelle chaque pixel est encré au sein de chaque classe. L'entraînement se ramène à compter, et la prédiction à multiplier.

<!--en:5dfbbf4b-->
Le classifieur bayésien naïf est le plus simple des classifieurs *génératifs*, construits à partir d'un modèle décrivant comment chaque classe engendre ses entrées. Il s'ajuste en une seule passe sur les données sans aucun optimiseur, et traite élégamment les caractéristiques manquantes en omettant simplement leurs facteurs. Son hypothèse d'indépendance est manifestement fausse pour des images, comme pour la plupart des données réelles, et aucun autre modèle n'illustre aussi nettement l'effet d'une hypothèse d'indépendance erronée sur les décisions et les probabilités d'un classifieur.

<!--en:052c1db3-->
Cette section fait office d'étude de cas pour l'ensemble du chapitre. Après les bornes de généralisation de la :numref:`sec_mdl-generalization-bounds`, l'appareil mathématique y est léger ; tout son intérêt consiste à réunir les outils du chapitre autour d'un même modèle concret. Le maximum de vraisemblance ajuste ses paramètres, une distribution a posteriori bêta les lisse, le bootstrap encadre son exactitude par une barre d'erreur et un contrôle de fiabilité met ses probabilités à l'épreuve.

<!--en:f2b9cc2a-->
L'implémentation ci-dessous n'utilise que NumPy ; le framework d'apprentissage profond se contente de fournir le chargeur de données.

<!--en:f509a7a0-->
## La formule de Bayes appliquée à la classification

<!--en:baf7914a-->
Deux voies mènent à la probabilité d'une étiquette sachant une entrée. Plus tôt dans ce livre, nous avons appris directement cette probabilité. Nous empruntons ici la voie indirecte passant par un modèle des entrées, constatons pourquoi elle est inextricable en toute généralité, puis la rendons praticable grâce à l'hypothèse qui donne son nom au classifieur.

<!--en:23886dc9-->
### La voie générative

<!--en:55333ae3-->
Un classifieur associe une étiquette $y\in\{1,\ldots,K\}$ à une entrée $\mathbf x$. Si nous connaissions la vraie distribution a posteriori $p(y\mid\mathbf x)$ (la probabilité de chaque étiquette sachant l'entrée), la règle de décision qui se trompe le moins souvent consisterait tout simplement à choisir l'étiquette la plus probable,

<!--en:2adc04ad-->
Pour Fashion-MNIST, $K=10$. Si chacun des 784 pixels est codé comme encré ou blanc, $\mathbf x$ est l'un des $2^{784}$ motifs binaires possibles. Comme $784\log_{10}2=236.0$, cela représente environ $10^{236}$ images distinctes. Une table de correspondance pour $p(y\mid\mathbf x)$ exigerait une ligne par motif, et 60 000 images d'entraînement les laisseraient presque toutes vides.

<!--en:78c00ee4-->
La formule de Bayes (:numref:`sec_mdl-joint-distributions`) réécrit la probabilité a posteriori sous la forme $p(y\mid\mathbf x)=p(\mathbf x\mid y)\,p(y)/p(\mathbf x)$. Comme le dénominateur $p(\mathbf x)$ ne dépend pas de $y$, il ne modifie pas la classe qui réalise le maximum :

<!--en:804afcdf-->
Pour chaque classe, le classifieur multiplie la probabilité de l'image sous cette classe par la fréquence globale de la classe. Nous appelons ce produit $p(\mathbf x\mid y)\,p(y)$ le *numérateur de Bayes*. Diviser les $K$ numérateurs par leur somme restitue $p(\mathbf x)$ et redonne l'intégralité de la distribution a posteriori.

<!--en:5e9fcc3d-->
La classification se scinde ainsi en deux grandes familles. Un *classifieur génératif* modélise la façon dont naissent les entrées de chaque classe, en combinant la distribution conditionnelle à la classe $p(\mathbf x\mid y)$ et la distribution a priori $p(y)$, avant d'appliquer la formule de Bayes. Un *classifieur discriminatif* modélise directement $p(y\mid\mathbf x)$ sans jamais décrire la génération des entrées elles-mêmes ; la régression softmax (:numref:`sec_softmax`) en est l'archétype.

<!--en:d1524dfe-->
Vous objecterez à juste titre que la formule de Bayes n'a nullement résolu le problème d'échelle : $p(\mathbf x\mid y)$ demeure une loi sur $2^{784}$ motifs. Cette objection est fondée, et la formule des probabilités composées localise exactement où se loge l'explosion combinatoire. En développant une caractéristique après l'autre,

<!--en:cd96d3d4-->
Chaque facteur conditionne par rapport à tout l'historique des caractéristiques précédentes, de sorte que le dernier facteur exige à lui seul une table couvrant $2^{d-1}$ historiques. La sous-section suivante supprime purement et simplement ces historiques.

<!--en:01f7eb83-->
### L'hypothèse naïve

<!--en:2922b056-->
Pour estimer $p(\mathbf x\mid y)$ à partir d'un jeu de données réaliste, il nous faut beaucoup moins de paramètres. L'hypothèse naïve affirme, en termes simples, qu'une fois connue la catégorie de vêtement, apprendre qu'un pixel est encré ne nous renseigne plus en rien sur les autres pixels. Mathématiquement, les caractéristiques sont *conditionnellement indépendantes sachant l'étiquette*, si bien que chaque facteur de la formule des probabilités composées oublie son historique :

<!--en:346e9efb-->
Pour des pixels binaires, chaque facteur est déterminé par un seul nombre : la probabilité que le pixel $i$ soit encré dans la classe $y$. Une loi $p(\mathbf x\mid y)$ sans restriction requiert $2^{784}-1$ probabilités libres par classe, alors que le modèle factorisé n'en demande que $784$. Chacun de ces 784 nombres est une simple fréquence, que 6000 images d'entraînement par classe estiment avec une erreur type d'au plus $0.5/\sqrt{6000}\approx0.0065$ (:numref:`sec_mdl-statistics`). Les deux modèles nécessitent en outre $K-1=9$ paramètres pour la probabilité a priori des classes.

<!--en:56282045-->
Soulignons que cette hypothèse porte conjointement sur les $d$ caractéristiques à la fois ; vérifier les paires de caractéristiques ne suffit pas à la garantir. Au sein d'une même classe, supposons que $x_1$ et $x_2$ soient deux bits équilibrés indépendants et que $x_3=x_1\oplus x_2$ vaille $1$ lorsqu'exactement l'un des deux vaut $1$. Chaque paire de caractéristiques est indépendante, et pourtant la troisième est entièrement déterminée par les deux premières. En conséquence, le motif $(1,1,1)$ a une vraie probabilité égale à $0$, alors que le produit des trois lois marginales lui attribue $\tfrac18$ (exercice :exref:`ex_mdl-naive-bayes-xor`).

<!--en:32dd066f-->
Représentée sous forme de graphe orienté comportant une flèche de chaque variable vers celles qu'elle influence directement, cette factorisation dessine une étoile : l'étiquette $y$ est le parent de chaque caractéristique, et aucune arête ne relie les caractéristiques entre elles (:numref:`fig_mdl-naive-independence`, à gauche). Un modèle plus riche préservant des dépendances conditionnelles entre caractéristiques ajoute des arêtes entre celles-ci (à droite).

<!--en:a7cfdb0c-->
![Structures d'indépendance conditionnelle. À gauche : dans le modèle bayésien naïf, l'étiquette $y$ est parente de chaque caractéristique et aucune arête ne relie les caractéristiques entre elles, ce qui traduit $p(\mathbf x\mid y)=\prod_i p(x_i\mid y)$. À droite : un modèle conservant des dépendances conditionnelles entre caractéristiques ajoute des arêtes entre elles.](../img/mdl-prob-naive-independence.svg)

<!--en:20a644af-->
Reporter la factorisation de l':eqref:`eq_mdl-naive_assumption` dans la formule de Bayes fournit la *règle bayésienne naïve* :cite:`Maron.1961` :

<!--en:9a362235-->
Pour des images, cette hypothèse est manifestement fausse. Deux pixels voisins d'un vêtement sont encrés ensemble ou laissés blancs ensemble parce qu'ils appartiennent à la même manche ou au même ourlet. Nous mesurerons plus loin avec quelle ampleur cette hypothèse échoue sur Fashion-MNIST, et quelles conséquences cet échec entraîne pour le classifieur.

<!--en:635cadee-->
### Un filtre anti-pourriel à deux mots

<!--en:808a1cf3-->
Avant de passer à 784 pixels, traitons à la main le plus petit exemple possible. Considérons un filtre de messagerie qui n'examine que deux caractéristiques binaires : la présence du mot « free » et celle du mot « meeting ». Supposons que notre jeu d'entraînement compte dix messages (4 pourriels et 6 courriels ordinaires) présentant les effectifs suivants :

<!--en:d758ca69-->
| | pourriel (4 courriels) | ordinaire (6 courriels) |

<!--en:98230d4c-->
| contient « free » | 3 | 1 |

<!--en:6dc72ec6-->
| contient « meeting » | 0 | 4 |

<!--en:d34c566d-->
Un simple comptage fournit tous les nombres dont le modèle a besoin. La probabilité a priori vaut $\hat p(\text{spam})=4/10=0.4$. Le mot « free » figure dans $3/4$ des pourriels et $1/6$ des courriels ordinaires, tandis que « meeting » apparaît dans $0/4$ des pourriels et $4/6$ des courriels ordinaires. Supposons maintenant qu'un nouveau message contienne « free » et ne contienne pas « meeting ». Ses deux numérateurs de Bayes valent

<!--en:df1d6b32-->
ce qui donne une probabilité a posteriori de pourriel égale à $0.30/(0.30+0.033)=0.90$. Ce même calcul devient plus transparent encore en termes de cotes. Chaque caractéristique observée multiplie la cote a priori par son rapport de vraisemblance, c'est-à-dire la probabilité de l'observation sous l'hypothèse de pourriel divisée par sa probabilité sous l'hypothèse d'un courriel ordinaire :

<!--en:92aa849d-->
Une cote de $9$ contre $1$ correspond à une probabilité de $9/10$. Le classifieur à 784 pixels que nous construisons ci-dessous effectue très exactement ce même calcul, mais avec 784 rapports de vraisemblance au lieu de deux. Nous reviendrons à trois reprises sur ce minuscule filtre : lorsqu'un effectif tombe à zéro, lorsque nous passons aux logarithmes, et lorsqu'une caractéristique est comptée deux fois.

<!--en:dcc5b874-->
## Apprendre en comptant

<!--en:b7a14c19-->
La règle bayésienne naïve requiert la distribution a priori des classes ainsi qu'une probabilité par couple de classe et de caractéristique. D'où viennent ces estimations, et comment un ordinateur peut-il évaluer le produit de 785 probabilités sans le perdre par soupassement numérique ?

<!--en:4b6feeb1-->
### Maximum de vraisemblance et lissage

<!--en:c50f2d7c-->
Dans notre filtre anti-pourriel, nous avons simplement injecté les fréquences observées. Le maximum de vraisemblance justifie ce choix tout en révélant où il achoppe. Notons $\theta_{iy}=p(x_i=1\mid y)$ la probabilité que la caractéristique $i$ soit active dans la classe $y$. Supposons que la classe $y$ apparaisse $n_y$ fois parmi $n$ exemples d'entraînement, et que la caractéristique $i$ soit active dans $n_{iy}$ de ces exemples. Sous la factorisation bayésienne naïve, la log-vraisemblance de l'ensemble du jeu d'entraînement se décompose en un terme pour la distribution a priori des classes et un terme indépendant par classe et par caractéristique :

<!--en:ab49bbbb-->
Chaque terme entre crochets n'est autre que la log-vraisemblance d'observer $n_{iy}$ faces en $n_y$ lancers d'une pièce de biais $\theta_{iy}$ ; chaque paramètre peut donc être ajusté indépendamment des autres. Comme l'estimation du maximum de vraisemblance du biais d'une pièce est sa fréquence empirique (:numref:`sec_mdl-maximum_likelihood`), nous obtenons $\hat\theta_{iy}=n_{iy}/n_y$ et $\hat p(y)=n_y/n$.

<!--en:e88fffc2-->
Les fréquences brutes comportent toutefois un danger sérieux. Si la caractéristique $i$ n'apparaît jamais parmi les exemples d'entraînement de la classe $y$, alors $\hat\theta_{iy}=0$, et tout nouvel exemple où la caractéristique $i$ est active reçoit un numérateur de Bayes égal à $0$ pour la classe $y$, quoi qu'indiquent toutes les autres caractéristiques. Une seule caractéristique oppose son veto à la classe. Notre filtre anti-pourriel à deux mots présente déjà un tel zéro : « meeting » n'étant jamais apparu dans les quatre pourriels d'entraînement, un message contenant à la fois « free » et « meeting » reçoit un numérateur de pourriel égal à $0.4\cdot\frac34\cdot0=0$ et se voit déclaré ordinaire avec une certitude absolue. Nous vérifierons plus loin à quelle fréquence un pixel de Fashion-MNIST n'est jamais encré au sein d'une classe donnée.

<!--en:8a6cb7da-->
Le remède classique est le *lissage de Laplace* :cite:`Laplace.1814` : ajouter un exemple fictif où la caractéristique est active et un autre où elle est inactive, ce qui donne

<!--en:042dae21-->
Cette correction rapproche légèrement chaque estimation de $\tfrac12$ et garantit qu'aucune probabilité estimée ne vaut jamais $0$ ni $1$.

<!--en:eb1e1212-->
Le lissage de Laplace admet également une interprétation bayésienne limpide. Sous une distribution a priori uniforme sur $\theta$, observer $n_{iy}$ succès en $n_y$ essais conduit à la distribution a posteriori $\mathrm{Beta}(n_{iy}+1,\,n_y-n_{iy}+1)$, dont la moyenne vaut précisément $(n_{iy}+1)/(n_y+2)$ (:numref:`sec_mdl-exponential-family`) ; Laplace appelait cette formule la règle de succession.

<!--en:178e0bd3-->
De retour à notre filtre anti-pourriel à deux mots, le lissage fait passer les probabilités estimées de « free » et « meeting » à $4/6$ et $1/6$ dans les pourriels, et à $2/8$ et $5/8$ dans les courriels ordinaires, tout en laissant la probabilité a priori à $0.4$. Le message contenant les deux mots obtient désormais les numérateurs de Bayes $0.4\cdot\frac46\cdot\frac16=0.044$ et $0.6\cdot\frac28\cdot\frac58=0.094$, soit une probabilité de pourriel de $0.32$ au lieu de $0$. Parallèlement, celle du premier message (« free » sans « meeting ») redescend de $0.90$ à $0.80$, traduisant le fait que quatre pourriels ne constituent qu'un indice modeste qu'un pourriel ne mentionne jamais de réunion.

<!--en:f8975eb4-->
### Scores dans l'espace logarithmique

<!--en:6b883235-->
Même avec lissage, évaluer directement la règle bayésienne naïve multiplie $d+1$ nombres compris entre $0$ et $1$, et pour une image ce produit est infime. Si chaque facteur valait $\tfrac12$, le produit de 784 tels facteurs vaudrait $2^{-784}\approx10^{-236}$. Or le plus petit flottant strictement positif représentable en simple précision vaut environ $1.4\cdot10^{-45}$ et en double précision environ $4.9\cdot10^{-324}$ : le produit subit donc aussitôt un soupassement vers $0$ en simple précision. La double précision survit à $2^{-784}$, mais pas aux scores d'images réelles que nous calculerons ci-dessous, dont certains descendent aux environs de $10^{-1000}$.

<!--en:58741644-->
Passer au logarithme transforme ce produit en somme. Comme la fonction $\log$ est strictement croissante, elle ne modifie pas la classe gagnante (la :numref:`sec_mdl-numerical-stability-conditioning` traite cette technique dans un cadre général). En définissant le *score de classe* $s_y(\mathbf x)$ comme le logarithme du numérateur de Bayes, la règle de décision s'écrit

<!--en:71226b70-->
Une somme de 785 logarithmes remplace ainsi un produit de 785 probabilités, et chaque terme demeure fini tant qu'aucune probabilité n'est égale à $0$, ce que garantit le lissage. Sur le filtre anti-pourriel non lissé, les log-scores du premier message valent $\log0.30=-1.20$ et $\log\frac1{30}=-3.40$ ; leur différence, $2.20=\log 9$, n'est autre que le logarithme de la cote a posteriori calculée à la main.

<!--en:2f2c76ae-->
### Frontières de décision linéaires

<!--en:73adb544-->
Pour des caractéristiques binaires, le score de classe se simplifie en une expression remarquablement familière, qui dévoile quels classifieurs le modèle bayésien naïf est capable de représenter. Une caractéristique binaire apporte $\log\theta_{iy}$ lorsqu'elle est active et $\log(1-\theta_{iy})$ lorsqu'elle est inactive, de sorte que $\log p(x_i\mid y)=x_i\log\theta_{iy}+(1-x_i)\log(1-\theta_{iy})$. En regroupant les termes facteurs de $x_i$ et ceux qui n'en dépendent pas, nous obtenons

<!--en:2a520fa6-->
Chaque pixel encré ajoute $w_{iy}$, la log-cote pour que le pixel $i$ soit encré dans la classe $y$, tandis que le biais $b_y$ correspond au score d'une image entièrement blanche. Comme chaque score de classe est une fonction affine de $\mathbf x$, la frontière de décision séparant deux classes quelconques, lieu d'égalité de leurs scores, est un hyperplan :cite:`Bishop.2006`. C'est le premier des deux grands résultats à retenir de cette section : le classifieur bayésien naïf de Bernoulli est un classifieur linéaire appartenant très exactement à la même famille que la régression softmax, doté de tableaux de paramètres de mêmes dimensions ($784\times10$ poids et $10$ biais). Les deux méthodes ne diffèrent que par la manière dont elles fixent ces nombres, en comptant des fréquences ou en exécutant une descente de gradient sur $p(y\mid\mathbf x)$. Dans le cas à deux classes, la probabilité a posteriori se réduit à une sigmoïde appliquée à la différence des scores, $p(y=1\mid\mathbf x)=\operatorname{sigmoid}\bigl((\mathbf w_1-\mathbf w_0)^\top\mathbf x+b_1-b_0\bigr)$, de forme identique à la régression logistique (exercice :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`).

<!--en:0ead35cf-->
Que la frontière demeure linéaire ou non dépend de la loi choisie pour les caractéristiques. Le classifieur bayésien naïf gaussien modélise chaque caractéristique continue $x_i$ dans la classe $y$ par une gaussienne de moyenne $\mu_{iy}$ et de variance $\sigma_{iy}^2$, qui contribue pour $-(x_i-\mu_{iy})^2/(2\sigma_{iy}^2)$ au score de classe. Si chaque caractéristique partage la même variance à travers toutes les classes, les termes en $x_i^2$ sont identiques dans chaque score, s'éliminent lors de toute comparaison deux à deux et laissent une frontière linéaire. Avec des variances propres à chaque classe, les termes en $x_i^2$ subsistent et la frontière devient quadratique en chaque $x_i$, mais toujours dépourvue de termes croisés $x_ix_j$ (exercice :exref:`ex_mdl-naive-bayes-gaussian-boundaries`).

<!--en:1a697642-->
Le cas gaussien permet de visualiser à quel point la méthode d'ajustement compte. Sur la :numref:`fig_mdl-naive-genvdisc`, les deux caractéristiques sont fortement corrélées au sein de chaque classe, inclinant les deux nuages de points selon la diagonale. Le modèle bayésien naïf ajuste chaque classe par une gaussienne alignée sur les axes (à variances égales dans les deux classes, de sorte que sa frontière est une droite). Comme des ellipses alignées sur les axes ignorent cette inclinaison, la frontière obtenue coupe en travers des deux nuages et classe mal 19 % des points. Le panneau droit montre la frontière linéaire obtenue en ajustant directement $p(y\mid\mathbf x)$ avec suffisamment de données : elle s'aligne sur l'inclinaison des nuages et atteint un taux d'erreur de 7 %, optimal pour ce problème puisqu'aucun classifieur, quel qu'il soit, ne peut faire mieux.

<!--en:fb6999d3-->
![Deux voies menant à un classifieur linéaire sur les mêmes données, où les deux caractéristiques sont corrélées au sein de chaque classe. À gauche : l'ajustement génératif naïf modélise chaque classe par une gaussienne à caractéristiques indépendantes (ellipses à un et deux écarts-types) et en déduit la frontière via la formule de Bayes. À droite : la frontière linéaire ajustée directement sur $p(y\mid\mathbf x)$. Les taux d'erreur indiqués sont les valeurs dans la population pour des probabilités a priori égales.](../img/mdl-prob-naive-genvdisc.svg)

<!--en:06059a11-->
Historiquement, l'application phare du classifieur bayésien naïf a été le texte plutôt que les pixels : un véritable filtre anti-pourriel n'est autre que notre exemple à deux mots porté à l'échelle de dizaines de milliers de mots :cite:`Manning.Raghavan.Schutze.2008`. Un document peut être représenté soit par l'ensemble des mots qui y figurent, soit par le nombre d'occurrences de chaque mot, et le score de classe reste linéaire dans les deux cas. Nous conservons ici les pixels ; l'exercice :exref:`ex_mdl-naive-bayes-two-event-models` développe ces deux modèles d'événements textuels et montre comment ils peuvent diverger sur un même document.

<!--en:6108c417-->
## Fashion-MNIST par simple comptage

<!--en:8af2e41b-->
Un filtre anti-pourriel à deux mots se vérifie aisément à la main. Pour savoir si ce même comptage élémentaire fonctionne encore sur 784 pixels manifestement corrélés, le seul moyen est d'essayer, et Fashion-MNIST nous permet d'en comparer directement le résultat à la régression softmax sur exactement les mêmes images.

<!--en:392ba6f4-->
### Pixels binaires

<!--en:7a702270-->
Fashion-MNIST :cite:`Xiao.Rasul.Vollgraf.2017` comprend 60 000 images d'entraînement et 10 000 images de test réparties en dix classes de vêtements, chacune formant une grille de $28\times28$ niveaux de gris (:numref:`sec_fashion_mnist`). Comme les pixels d'arrière-plan valent strictement $0$, nous pouvons transformer chaque image en un vecteur binaire en posant $x_i=1$ partout où le pixel $i$ est strictement positif (sur le vêtement) et $x_i=0$ sur l'arrière-plan. Le chargeur fournit les images brutes des deux sous-ensembles, que nous aplatissons en vecteurs de 784 caractéristiques binaires.

<!--en:c352e32b-->
Environ la moitié des pixels sont encrés. Chaque classe compte 6000 images d'entraînement et 1000 images de test, si bien que la distribution a priori estimée est uniforme, égale à $0.1$, et ajoute la même constante à chaque score de classe ; nous conservons néanmoins ce terme a priori dans le code afin que l'implémentation reste générale.

<!--en:83adc49d-->
### Gabarits de classes et échantillons

<!--en:6947299e-->
L'entraînement ne demande que deux comptages : le nombre d'images de chaque classe, $n_y$, et le nombre de ces images dans lesquelles chaque pixel est encré, $n_{iy}$. La cellule ci-dessous stocke dans `P_xy` les estimations $\hat\theta_{iy}$ lissées selon Laplace, à raison d'une ligne par classe. Elle répond du même coup à la question pratique soulevée à propos du lissage : combien de pixels ne sont jamais encrés dans les images d'entraînement d'une classe, et combien d'images de test encrent l'un de ces pixels ?

<!--en:5a5dd9f8-->
Les effectifs nuls sont relativement rares ici : quatre des dix classes n'en présentent aucun, les pantalons en comptent 13 et les baskets 57 (car les baskets sont basses et laissent le haut du cadre vide). Sur l'ensemble du jeu de test, seules 5 images encrent un pixel que leur vraie classe n'avait jamais encré à l'entraînement. Sans lissage, chacune de ces cinq images recevrait un score égal à $-\infty$ pour sa vraie classe et serait mal classée, aussi fort que soit le soutien apporté par les 783 autres pixels.

<!--en:2ca4132a-->
Comme chaque ligne de `P_xy` enregistre la fraction des images d'entraînement où chaque pixel est encré, nous pouvons redimensionner les dix lignes en images $28\times28$ afin de visualiser ce que le modèle a retenu de chaque catégorie de vêtement.

<!--en:03c0b14b-->
Les gabarits obtenus ressemblent à des silhouettes douces et floues des dix vêtements. Puisque chaque gabarit n'est autre que la moyenne pixel par pixel de sa classe, ce flou reflète la variabilité réelle de la coupe et de la position des vêtements. Tout modèle reproduisant les fréquences marginales par pixel des données, qu'il suppose ou non l'indépendance, produit exactement ces mêmes gabarits : le flou appartient aux données, non à l'hypothèse. Ce qu'ajoute l'hypothèse naïve, c'est l'affirmation que ces moyennes, jointes à la distribution a priori, résument tout ce qu'il y a à savoir. Pour voir ce qu'implique cette affirmation, tirons des images synthétiques du modèle en lançant pour chaque pixel une pièce indépendante de probabilité $\hat\theta_{iy}$.

<!--en:af45edc5-->
Chaque échantillon restitue bien la silhouette globale, mais ses contours sont déchiquetés et mouchetés parce que chaque pixel du bord est décidé par son propre tirage indépendant. Nous pouvons quantifier directement cette différence visuelle. Lorsqu'on parcourt une ligne horizontale d'une vraie image, l'encre et le fond n'alternent qu'un petit nombre de fois ; dans un échantillon du modèle, ces basculements doivent être nettement plus fréquents. Ci-dessous, nous comparons à la fois la proportion globale de pixels encrés et le nombre moyen de transitions entre encre et fond par ligne sur le jeu d'entraînement ainsi que sur 1000 échantillons engendrés par classe.

<!--en:cfb189a6-->
Les échantillons comportent globalement la même quantité d'encre que les données réelles, comme il se doit puisque chaque pixel possède la bonne probabilité marginale. Ils basculent en revanche bien plus souvent entre encre et fond : environ 5 transitions par ligne au lieu de 3 pour les pulls, et près de 8 au lieu de 3 pour les sandales et les sacs. Les vrais vêtements présentent des contours lisses parce que des pixels voisins tendent à s'accorder, or cette cohérence locale est précisément ce que l'hypothèse d'indépendance élimine.

<!--en:0ab99c4f-->
### Mise à l'épreuve de l'hypothèse

<!--en:6bcb9b92-->
Les échantillons engendrés rendent visible l'échec de l'hypothèse d'indépendance à l'échelle de l'image entière ; une simple paire de pixels permet de le chiffrer avec précision. Considérons deux pixels adjacents situés le long de l'ourlet inférieur des pulls, à la ligne 26 et aux colonnes 14 et 15. Si ces deux pixels étaient conditionnellement indépendants sachant la classe, la proportion de pulls où tous deux sont encrés serait égale au produit de leurs proportions individuelles. Comparons ce produit à la fréquence conjointe réellement observée dans les pulls d'entraînement et dans les 1000 pulls échantillonnés.

<!--en:f62c59a8-->
Chacun des deux pixels est encré dans environ 55 % des pulls. Sous l'hypothèse d'indépendance, ils devraient être encrés simultanément dans $0.55\times0.55\approx30\%$ d'entre eux. Dans les données réelles, ils sont encrés ensemble dans 54 % des pulls, soit presque aussi souvent que chacun pris isolément. L'ourlet d'un pull atteint la ligne 26 ou s'arrête plus haut, de sorte que ces deux pixels voisins agissent presque comme une seule et même caractéristique enregistrée deux fois. Par construction, les échantillons du modèle reproduisent quant à eux le produit.

<!--en:58e1c0c4-->
### Exactitude sur le jeu de test

<!--en:7f16ad43-->
Pour classer le jeu de test, nous utilisons la forme affine de l':eqref:`eq_mdl-naive_bayes_affine`. Nous calculons les poids $w_{iy}$ et les biais $b_y$ à partir de `P_xy` et `P_y`, évaluons les scores de chaque image de test sur les dix classes en un seul produit matriciel, et conservons les prédictions en vue de l'analyse qui suit. La régression softmax atteignait environ 83 % d'exactitude avec des scores ayant exactement cette même forme ; combien perdons-nous en nous contentant de compter ?

<!--en:e53b6e8d-->
Le classifieur bayésien naïf classe correctement environ 71 % des images de test, bien au-dessus du niveau de référence de 10 % d'un tirage au hasard. Comme le comptage ne fait intervenir aucun aléa, ce chiffre est entièrement déterministe d'une exécution à l'autre ; nous allons sous peu encadrer son incertitude d'échantillonnage par une barre d'erreur.

<!--en:17c62bb0-->
L'exactitude d'entraînement est tout aussi éclairante. Sur les 60 000 images ayant servi à l'ajuster, le modèle voit juste 72 % du temps, soit à peine un point de pourcentage de plus que sur des images de test inédites. Un modèle qui aurait surappris son jeu d'entraînement afficherait un écart important entre les deux ; ici, il n'y en a pratiquement aucun. Les erreurs ne proviennent donc pas d'un manque de données d'entraînement. Le modèle commet les mêmes erreurs sur son propre jeu d'entraînement que sur de nouvelles images parce que ses hypothèses sont trop restrictives : dans les termes de la :numref:`sec_mdl-statistics`, l'erreur est dominée par le biais plutôt que par la variance. Recueillir davantage d'images ne changerait presque rien. Ce qu'il nous faut, c'est un meilleur jeu de paramètres, et notre comparaison avec la régression softmax ci-dessous confirmera qu'un classifieur linéaire nettement supérieur existe au sein de cette même famille de modèles.

<!--en:245ffa89-->
Ces log-scores permettent également de vérifier ce qui se serait produit si nous avions évalué directement le produit brut de l':eqref:`eq_mdl-naive_bayes`. Comme chaque score est le logarithme népérien d'un numérateur de Bayes, le diviser par $\log 10$ fournit son exposant en base 10. Comparons ces numérateurs au plus petit flottant strictement positif en simple précision ainsi qu'au plus petit flottant *normal* en double précision, seuil en deçà duquel la double précision commence à perdre des chiffres significatifs.

<!--en:e62c2add-->
Les numérateurs de Bayes s'étendent d'environ $10^{-32}$ jusqu'à $10^{-1000}$, la classe gagnante d'une image typique se situant vers $10^{-81}$. Pour 96 % des images de test, même le plus grand des dix numérateurs tombe sous le plus petit flottant strictement positif en simple précision : des produits bruts en simple précision ne verraient que dix zéros et seraient incapables de les classer. En double précision, 44 % de l'ensemble des numérateurs passent sous le plus petit flottant normal float64, bien qu'il s'agisse presque toujours de classes perdantes. Le plus grand numérateur demeure représentable pour toutes les images sauf trois sur dix mille, de sorte que le produit brut en float64 rejoint l'exactitude de l'espace logarithmique à une image sur dix mille près. La double précision ne survit néanmoins à 784 pixels qu'avec une marge modeste : à $10^{-81}$ pour un score gagnant typique, une entrée quatre fois plus longue provoquerait un soupassement même en float64. Travailler dans l'espace logarithmique maintient confortablement tous les scores dans la plage courante des nombres à virgule flottante.

<!--en:98467770-->
## Évaluation du classifieur

<!--en:38e2726e-->
Une exactitude globale de 71 % soulève aussitôt trois questions. Quelle est la précision de cette estimation ? Quelles confusions expliquent les 29 % restants ? Et pouvons-nous nous fier aux probabilités annoncées par le classifieur ?

<!--en:205f914b-->
### Barres d'erreur

<!--en:f2fc7cf4-->
Notre exactitude en test est une moyenne calculée sur 10 000 images de test aléatoires ; un autre échantillon de test donnerait donc un chiffre légèrement différent. Chaque image de test produit un résultat de Bernoulli élémentaire, correct ou erroné. C'est le même lancer de pièce qui ouvrait ce chapitre, répété une fois par image de test, de sorte que l'exactitude observée $\hat p$ est la moyenne empirique de $n$ lancers et présente une erreur type $\sqrt{\hat p(1-\hat p)/n}$ (:numref:`sec_mdl-statistics`). Pour $\hat p=0.706$ et $n=10{,}000$,

<!--en:7824612d-->
ce qui fournit un intervalle de confiance à 95 % s'étendant d'environ $0.9$ point de pourcentage de part et d'autre. Le bootstrap (:numref:`sec_mdl-statistics`) offre une seconde vérification, sans formule : nous rééchantillonnons les images de test avec remise, recalculons l'exactitude sur chaque rééchantillon et retenons les 95 % centraux de la distribution obtenue.

<!--en:d0c9c079-->
L'intervalle bootstrap s'étend d'environ 0,70 à 0,715 (en accord avec la demi-largeur binomiale de $0.009$). Il convient donc de rapporter l'exactitude sous la forme $71\%\pm0.9$ point ; les décimales affichées dans « 70,59 % » ne sont que du bruit d'échantillonnage. Notons que lorsqu'on compare deux classifieurs sur exactement le même jeu de test, leurs erreurs sont corrélées, si bien qu'une analyse appariée des écarts image par image est nettement plus fine que la comparaison de deux intervalles de confiance séparés (exercice :exref:`ex_mdl-naive-bayes-paired-comparison`).

<!--en:1bf52104-->
### Confusions et poids

<!--en:b93f8ffb-->
L'exactitude globale indique à quelle fréquence le classifieur se trompe ; la matrice de confusion de la :numref:`sec_classification` montre *comment* il se trompe. Suivant la convention de la :numref:`sec_softmax_scratch`, les lignes correspondent aux classes prédites et les colonnes aux vraies classes, de sorte que chaque colonne retrace la destination des 1000 images de test d'un vêtement donné.

<!--en:92025f49-->
Un tableau d'effectifs $10\times10$ se lit bien plus aisément lorsqu'on en extrait les erreurs les plus fréquentes. Ci-dessous, nous affichons les six plus grands termes hors diagonale, présentés de la vraie classe vers la classe prédite, ainsi que l'exactitude propre à chaque classe (son terme diagonal divisé par la somme de sa colonne).

<!--en:dc9bf60b-->
Les erreurs sont fortement concentrées. Les manteaux sont pris pour des pulls 372 fois et les pulls pour des manteaux 242 fois ; les chemises sont confondues avec des pulls, des manteaux et des t-shirts à plus de 200 reprises dans chaque cas ; et les sandales sont prises pour des baskets 232 fois. Les pantalons (91 %) et les baskets (89 %) sont faciles à reconnaître, tandis que les manteaux (48 %) et les chemises (17 %) sont bien plus difficiles. Ce sont très exactement les deux mêmes groupes de confusion sur lesquels butait la régression softmax à la :numref:`sec_softmax_scratch`, à savoir les quatre vêtements du haut du corps et les trois types de chaussures, mais le modèle par comptage s'en sort nettement moins bien sur le haut du corps : la régression softmax reconnaissait les chemises de 40 % à 60 % du temps, alors que le classifieur bayésien naïf n'y parvient qu'environ une fois sur six.

<!--en:1c9cad54-->
Le seuil de 71 % constitue-t-il tout simplement le plafond d'un classifieur linéaire sur des pixels binaires ? La régression softmax définit des hyperplans ayant exactement la même forme, mais choisit ses poids en minimisant l'entropie croisée de $p(y\mid\mathbf x)$. Entraînons une régression softmax sur ces mêmes pixels binaires par descente de gradient stochastique par mini-lots, afin que seule la méthode d'ajustement diffère. La mise à jour exploite le résultat établi à la :numref:`sec_softmax` selon lequel le gradient de l'entropie croisée par rapport aux logits est simplement le vecteur des probabilités prédites diminué de l'étiquette encodée en one-hot.

<!--en:e36a88c8-->
La régression softmax atteint environ 83 % d'exactitude, douze points de pourcentage devant le classifieur bayésien naïf, et réduit de moitié environ les confusions entre pulls et manteaux. La famille des modèles linéaires n'est donc nullement le goulet d'étranglement : l'écart tient entièrement à la façon dont le comptage fixe les poids. Nous cernerons pourquoi le comptage fausse ces poids en examinant maintenant la calibration.

<!--en:3165f0cf-->
Observons d'abord directement les poids du modèle bayésien naïf afin de voir sur quelles caractéristiques le classifieur s'appuie pour départager deux classes. La différence de score entre pull et manteau est une fonction affine de vecteur de poids $\mathbf w_{\text{pullover}}-\mathbf w_{\text{coat}}$ : chaque fois que le pixel $i$ est encré plutôt que blanc, il déplace le score en faveur du pull de la composante $i$ de ce vecteur. Représentons ce vecteur différence sous la forme d'une image $28\times28$, le rouge favorisant le pull et le bleu le manteau, et affichons sa plus grande composante accompagnée des effectifs sous-jacents.

<!--en:5adc5400-->
Des pixels rouges bordent les deux flancs de l'image ainsi que les lignes supérieures, là où les pulls sont plus souvent encrés que les manteaux. Des pixels bleus remplissent le buste avec des poids voisins de $-1$, mais ce serait une erreur d'y lire un indice fort en faveur d'un manteau lorsqu'ils sont encrés. Rappelons en effet que chaque poids mesure le score d'un pixel encré *relativement* à un pixel blanc. Or un pixel du buste est encré dans environ 99 % des pulls et dans plus de 99,5 % des manteaux : le voir encré ne déplace donc pratiquement pas le score, d'environ $-0.01$ nat seulement. Le poids de $-1$ correspond en réalité au bonus que le modèle ajoute en faveur du pull dans les rares cas où un pixel du buste est laissé blanc. En pratique, la décision se joue sur les côtés. Quant au poids le plus élevé en valeur absolue, d'environ 3 nats, il se loge dans un coin encré sur une vingtaine de pulls et sur zéro manteau, ce qui signifie que son amplitude est dictée avant tout par le pseudo-comptage de Laplace plutôt que par des données abondantes.

<!--en:df319108-->
Avant de critiquer plus avant l'ajustement génératif, relevons un avantage bien réel qu'il détient sur un modèle discriminatif. Si certains pixels manquent au moment du test, par exemple masqués par une occultation, le classifieur bayésien naïf supprime tout simplement leurs facteurs du produit. Sous le modèle génératif, cette opération est mathématiquement exacte, car marginaliser $p(x_i\mid y)$ sur les deux valeurs possibles d'un pixel non observé $x_i$ donne une somme égale à $1$. La régression softmax ne dispose d'aucune règle de marginalisation analogue et doit imputer des valeurs aux pixels manquants (exercice :exref:`ex_mdl-naive-bayes-missing-pixels`).

<!--en:0f5e0631-->
### Calibration

<!--en:30c7f4fc-->
Les scores de classe font davantage qu'ordonner les dix classes. Prendre leur exponentielle restitue les numérateurs de Bayes, et normaliser restitue le dénominateur $p(\mathbf x)$ écarté plus haut, de sorte que les probabilités a posteriori du modèle ne sont autres que le softmax de ses scores :

<!--en:0f451339-->
Chaque prédiction s'accompagne ainsi d'un niveau de confiance affiché, égal à la plus grande de ces probabilités a posteriori. Comme à la :numref:`sec_classification`, un classifieur est dit *calibré* lorsque les niveaux de confiance qu'il annonce coïncident avec les fréquences empiriques de succès : parmi toutes les prédictions émises avec une confiance $c$, une proportion $c$ doit être effectivement exacte. Pour tester la calibration, nous regroupons les images de test par tranches de confiance et comparons, dans chaque tranche, la confiance moyenne revendiquée à l'exactitude réellement obtenue.

<!--en:e374e2c6-->
L'*erreur de calibration espérée* (expected calibration error), notée ECE, résume ce tableau en un seul chiffre : la moyenne pondérée de l'écart entre confiance affichée et exactitude observée sur l'ensemble des tranches, chaque tranche étant pondérée par la fraction d'images de test qu'elle contient. Ci-dessous, nous calculons le softmax sous sa forme numériquement stable en retranchant au préalable le plus grand score (:numref:`subsec_mdl-stable-softmax`), et nous affichons également l'écart médian entre les deux meilleurs scores de classe.

<!--en:30976603-->
Le constat est saisissant : en moyenne, le modèle revendique 99 % de confiance alors qu'il n'a raison que sur 71 % de ses prédictions. Près de 92 % des images de test tombent dans la tranche supérieure, où le modèle affiche une certitude absolue à trois décimales tout en ne voyant juste qu'environ 73 % du temps. Dans les trois tranches inférieures, il annonce entre 73 % et 99,6 % de confiance pour une exactitude réelle plafonnant entre 35 % et 42 %. Comme toutes les tranches souffrent d'excès de confiance, l'erreur de calibration espérée est égale à l'écart entre confiance moyenne et exactitude, soit environ 0,29 contre moins de 0,03 pour la régression softmax à la :numref:`sec_classification`. L'ordre relatif des niveaux de confiance conserve certes une valeur informative, puisque l'exactitude progresse d'une tranche à la suivante, mais les probabilités annoncées ne peuvent aucunement être prises au pied de la lettre.

<!--en:ce03c085-->
Le coupable est le phénomène même que nous avons observé sur l'ourlet des pulls : des pixels corrélés sont comptabilisés comme autant d'indices indépendants. La forme la plus pure de ce biais s'observe lorsqu'une même caractéristique est dupliquée plusieurs fois, et le calcul tient en trois lignes. Considérons deux classes de probabilités a priori $\pi_0$ et $\pi_1$ ainsi qu'une caractéristique $x$ de rapport de vraisemblance $r(x)=p(x\mid y=1)/p(x\mid y=0)$. Supposons que notre jeu de données contienne $k$ copies identiques de $x$. Comme ces $k$ copies sont toujours d'accord entre elles, elles n'apportent pas plus d'information qu'une seule copie, de sorte que la vraie log-cote a posteriori vaut $\log(\pi_1/\pi_0)+\log r(x)$. Le classifieur bayésien naïf traite en revanche ces copies comme conditionnellement indépendantes, multiplie $k$ facteurs identiques $p(x\mid y)$ et annonce

<!--en:0b78aafa-->
La duplication d'indices multiplie la log-cote liée aux données par $k$. Lorsque les probabilités a priori sont égales, multiplier la log-cote par une constante strictement positive n'en change jamais le signe : le modèle bayésien naïf prédit donc exactement la même classe quel que soit $k$, mais revendique une cote a posteriori égale à $\bar r^k$ là où la vraie cote vaut $\bar r$, en posant $\bar r=\max(r,1/r)$. C'est le second résultat essentiel à retenir de cette section : le classement survit, tandis que la confiance s'effondre.

<!--en:31f35936-->
Un exemple chiffré rend cette inflation parlante. Prenons un indice qui voit juste 80 % du temps, avec $p(x=1\mid y=1)=0.8$ et $p(x=1\mid y=0)=0.2$, de sorte que $r=4$ lorsque l'indice est actif. Une seule copie donne le bon niveau de confiance, $0.80$. Enregistrer deux, trois, quatre puis cinq copies propulse la confiance affichée par le modèle bayésien naïf à $0.94$, $0.985$, $0.996$ et $0.999$, alors même que ses prédictions n'ont toujours raison que 80 % du temps. Dupliquer le mot « free » dans notre filtre anti-pourriel à deux mots produit exactement le même effet : la cote du premier message bondit de $9$ à $\frac23\cdot4.5^2\cdot3=40.5$, portant sa probabilité affichée de pourriel à $0.976$.

<!--en:2a135536-->
Gardons-nous toutefois de surestimer la robustesse du classement : l'argument qui précède repose sur des probabilités a priori égales, et cette réserve compte. Avec une cote a priori $\pi_1/\pi_0=1/5$ et $r=4$, une seule copie donne une cote a posteriori de $4/5$ et prédit à juste titre la classe $0$ ; deux copies donnent $16/5$ et font basculer la prédiction vers la classe $1$. La répétition d'un même indice peut ainsi submerger une distribution a priori qu'une observation unique ne devrait pas renverser. Le classement ne demeure intact que lorsque l'indice abonde déjà dans le sens de la distribution a priori ou lorsqu'une seule copie suffit à l'emporter.

<!--en:efcbca16-->
Sur Fashion-MNIST, les 784 pixels ne sont pas littéralement des copies les uns des autres, mais de vastes patchs de pixels sont étroitement corrélés. Nos deux pixels d'ourlet se comportaient presque comme une caractéristique unique comptée deux fois, et des dizaines de régions corrélées analogues s'accumulent jusqu'à creuser un écart médian d'environ 60 nats entre les deux meilleurs scores de classe. Puisque $e^{-60}\approx10^{-26}$, le softmax convertit un écart de 60 nats en une confiance affichée de $1.000$. Que le classifieur bayésien naïf parvienne malgré cet excès de confiance extrême à ordonner utilement les classes est une propriété classique du modèle :cite:`Domingos.Pazzani.1997`. Le classement n'en sort pas indemne pour autant : les patchs corrélés étant de tailles inégales, une large plage de pixels redondants peut aisément mettre en minorité une région plus petite porteuse d'une information indépendante. Ce déséquilibre offre une explication plausible aux douze points de pourcentage concédés à la régression softmax, capable quant à elle de réduire le poids des pixels qui ne font que répéter leurs voisins, même si notre expérience ne suffit pas à isoler ce seul mécanisme.

<!--en:50b9c716-->
L'excès de confiance admet une correction a posteriori d'une simplicité remarquable, que nous nous contentons de mentionner ici. La mise à l'échelle par température (:numref:`sec_classification`) divise chaque score de classe par un unique scalaire $T$ ajusté sur un jeu de validation mis de côté, laissant le classement des catégories totalement inchangé ; pour $k$ copies identiques et des probabilités a priori égales, poser $T=k$ restitue exactement la vraie probabilité a posteriori. L'exercice :exref:`ex_mdl-naive-bayes-temperature-scaling` ajuste $T$ sur notre modèle par comptage. Cet excès de confiance n'est d'ailleurs pas propre au classifieur bayésien naïf : les réseaux de neurones profonds peuvent souffrir du même biais, quoique généralement dans une moindre mesure et selon leur architecture et leur recette d'entraînement :cite:`Guo.Pleiss.Sun.Weinberger.2017`, de sorte qu'un contrôle de fiabilité demeure une bonne pratique pour tout classifieur dont les probabilités guident des décisions.

<!--en:9d34a5aa-->
Une question naturelle reste ouverte. Avec 6000 images par classe, l'ajustement discriminatif l'a emporté haut la main. Avec très peu d'exemples d'entraînement, en revanche, la hiérarchie s'inverse fréquemment : :citet:`Ng.Jordan.2002` ont démontré que les paramètres du modèle bayésien naïf convergent au bout d'un nombre d'exemples logarithmique en la dimension $d$, tandis que la régression logistique peut en exiger un nombre linéaire en $d$. L'exercice :exref:`ex_mdl-naive-bayes-generative-vs-discriminative` explore ce croisement des courbes d'apprentissage sur les pulls et les manteaux.

<!--en:30ac03ff-->
## Résumé

<!--en:3dcb4f74-->
Le théorème de Bayes transforme un modèle génératif décrivant la manière dont chaque classe produit ses entrées en un classifieur, mais estimer une table sans contrainte de $p(\mathbf x\mid y)$ sur $10^{236}$ images binaires est impossible. Supposer l'indépendance conditionnelle des caractéristiques sachant la classe ramène le modèle à une unique fréquence par classe et par caractéristique, régularisée par un pseudo-comptage de Laplace, de sorte que l'entraînement se réduit à un simple comptage. Comme le logarithme du numérateur bayésien naïf est affine en les caractéristiques binaires, le classifieur bayésien naïf de Bernoulli est un classifieur linéaire appartenant exactement à la même famille de modèles que la régression softmax.

<!--en:697b29bb-->
Sur Fashion-MNIST, ce classifieur obtenu par comptage atteint une exactitude d'environ $71\%\pm0.9$ point de pourcentage, soit douze points de moins que la régression softmax ajustée directement sur les mêmes pixels binaires. Il affiche une confiance moyenne de 99 % parce que les pixels corrélés sont traités comme autant d'indices indépendants et que la duplication des indices multiplie la log-cote. Cet excès de confiance extrême montre pourquoi il faut impérativement vérifier la calibration dès que les probabilités d'un classifieur sont exploitées en pratique.

<!--en:2294243a-->
## Exercices

<!--en:7da238f9-->
1. **OU exclusif et hypothèse naïve.** Les quatre points $(0,0)$, $(0,1)$, $(1,0)$ et $(1,1)$ portent les étiquettes $y=x_1\oplus x_2$, c'est-à-dire $0$, $1$, $1$ et $0$. Chaque point apparaît une fois dans le jeu d'entraînement.
    1. Calculez les estimations du maximum de vraisemblance de $p(y)$ et de $\theta_{iy}=p(x_i=1\mid y)$, ainsi que les scores de classe des quatre points. Quelles prédictions la règle bayésienne naïve de l':eqref:`eq_mdl-naive_bayes` produit-elle ?
    1. Montrez qu'aucun choix de paramètres du modèle bayésien naïf de Bernoulli ne classe correctement les quatre points, en utilisant la forme affine de l':eqref:`eq_mdl-naive_bayes_affine` des scores. Pourquoi des paramètres dégénérés $\theta_{iy}\in\{0,1\}$ ne sont-ils d'aucun secours ? (Chaque classe doit attribuer une probabilité strictement positive à ses deux propres points.)
    1. Remplacez les deux facteurs $p(x_1\mid y)\,p(x_2\mid y)$ par une table conjointe $p(x_1,x_2\mid y)$. Dans le langage des réseaux bayésiens :cite:`Koller.Friedman.2009`, cela revient à ajouter l'arête entre $x_1$ et $x_2$ représentée sur le panneau de droite de la :numref:`fig_mdl-naive-independence`. Estimez ce modèle à partir des quatre points et montrez qu'il les classe correctement. Pourquoi son score de classe n'est-il plus affine en $\mathbf x$ ?
    1. Au sein d'une même classe, supposons que $x_1$ et $x_2$ soient deux bits équilibrés indépendants et posons $x_3=x_1\oplus x_2$. Montrez que chaque paire parmi ces trois caractéristiques est indépendante. Comparez la probabilité de chacun des huit motifs au produit des trois lois marginales. Pourquoi la vérification de toutes les corrélations deux à deux au sein d'une classe ne suffit-elle pas à confirmer l'hypothèse de l':eqref:`eq_mdl-naive_assumption` ?
   :exlabel:`ex_mdl-naive-bayes-xor`

<!--en:e80a7c37-->
1. **Classifieur bayésien naïf vu comme régression logistique.** Considérez deux classes $y\in\{0,1\}$ de probabilité a priori $\pi_1=p(y=1)$ et de paramètres de Bernoulli $\theta_{iy}=p(x_i=1\mid y)$.
    1. Montrez que la probabilité a posteriori bayésienne naïve vaut $p(y=1\mid\mathbf x)=\operatorname{sigmoid}(\mathbf w^\top\mathbf x+b)$ avec $\operatorname{sigmoid}(z)=1/(1+e^{-z})$ et $w_i=\log\frac{\theta_{i1}(1-\theta_{i0})}{\theta_{i0}(1-\theta_{i1})}$. Exprimez $b$ en fonction des $\theta_{iy}$ et de $\pi_1$. Quel est le signe de $w_i$ pour un pixel encré plus souvent dans la classe $1$ que dans la classe $0$ ?
    1. Montrez que, réciproquement, tout couple $(\mathbf w,b)$ provient d'un certain choix de $\theta_{iy}\in(0,1)$ et $\pi_1\in(0,1)$. Le classifieur bayésien naïf et la régression logistique définissent donc la même famille de distributions a posteriori et ne diffèrent que par la façon de l'ajuster.
    1. Supposez que les deux classes du jeu d'entraînement soient linéairement séparables. Comment évolue la vraisemblance conditionnelle de la régression logistique lorsqu'un couple séparateur $(\mathbf w,b)$ est multiplié par un facteur $t\to\infty$ ? Qu'est-ce que cela implique pour l'estimation du maximum de vraisemblance de $(\mathbf w,b)$ ? Quel couple $(\mathbf w,b)$ le classifieur bayésien naïf avec lissage de Laplace renvoie-t-il sur ces mêmes données ?
   :exlabel:`ex_mdl-naive-bayes-discussion-after-eqref-eq`

<!--en:3f340057-->
1. **Lois conditionnelles par classe gaussiennes.** Une caractéristique unique vérifie $x\mid y=0\sim\mathcal N(0,1)$ et $x\mid y=1\sim\mathcal N(0,4)$, les deux classes ayant pour probabilité a priori $1/2$.
    1. Déterminez l'ensemble des $x$ que le classifieur de Bayes affecte à la classe $1$. Pourquoi aucun seuil portant directement sur $x$ ne peut-il engendrer cet ensemble ? Quelle transformation de la caractéristique ramène la frontière de décision à un simple seuil ?
    1. En dimension $d$, le classifieur bayésien naïf gaussien à variances propres à chaque classe a pour score de classe
       $$\log p(y)-\sum_{i=1}^d\left[\frac{(x_i-\mu_{iy})^2}{2\sigma_{iy}^2}+\frac12\log\left(2\pi\sigma_{iy}^2\right)\right].$$
       Montrez que la frontière séparant deux classes est une surface quadratique dépourvue de termes croisés $x_ix_j$.
    1. Deux classes en dimension deux ont des probabilités a priori égales et pour lois conditionnelles $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$ et $\mathcal N(\mathbf 0,\boldsymbol\Sigma_-)$, où $\boldsymbol\Sigma_\pm=\left(\begin{smallmatrix}1&\pm\rho\\\pm\rho&1\end{smallmatrix}\right)$ pour un certain $0<\rho<1$. Montrez que la différence entre les deux scores de classe vaut $2\rho x_1x_2/(1-\rho^2)$, de sorte que le classifieur de Bayes affecte la classe $+$ exactement lorsque $x_1x_2>0$, et que chaque score pris isolément dépend également de $x_1^2+x_2^2$. Les deux classes ayant les mêmes lois marginales, le classifieur bayésien naïf gaussien ne fait pas mieux que le hasard même avec une quantité illimitée de données. Sous $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$, on a $P(x_1x_2>0)=\frac12+\frac1\pi\arcsin\rho$ (formule de Sheppard). Exprimez l'erreur de Bayes en fonction de $\rho$, puis évaluez-la pour $\rho=0.1$ et $\rho=0.9$.
   :exlabel:`ex_mdl-naive-bayes-gaussian-boundaries`

<!--en:ae5df3bc-->
1. **Deux modèles d'événements pour le texte.** Un vocabulaire $V$ contient les quatre mots *goal*, *match*, *vote* et *poll*. Le jeu d'entraînement comporte trois documents de sport, « goal goal match », « goal match match » et « match vote », ainsi que trois documents de politique, « vote poll poll », « vote vote match » et « poll vote ». Le modèle multinomial traite un document comme une suite de tirages indépendants de mots selon une loi sur $V$ propre à la classe. Le modèle de Bernoulli note uniquement, pour chaque mot de $V$, s'il apparaît ou non dans le document.
    1. Estimez les deux modèles avec le lissage de Laplace. Pour le modèle multinomial, ajoutez $1$ au nombre d'occurrences de chaque mot dans une classe et $|V|$ au nombre total de mots de cette classe. Pour le modèle de Bernoulli, estimez la probabilité d'apparition d'un mot par $(n_{iy}+1)/(n_y+2)$, où $n_{iy}$ dénombre les documents de la classe $y$ contenant le mot $i$.
    1. Classez le document « goal match poll poll » à l'aide des deux modèles. Quels mots dictent chacune des deux décisions ?
    1. Concaténez un document avec lui-même $k$ fois. Comment évolue la log-cote a posteriori des deux modèles ? Dans des textes réels, un mot déjà apparu une fois dans un document a tendance à réapparaître :cite:`Church.Gale.1995`, phénomène que reproduit l'exercice :exref:`ex_mdl-distributions-word-burstiness` de la :numref:`sec_mdl-distributions`. Quelle hypothèse du modèle multinomial ce phénomène met-il en défaut ?
   :exlabel:`ex_mdl-naive-bayes-two-event-models`

<!--en:9dfa4f0e-->
1. [code] **Comparaison appariée.** Dans le corps du texte, nous avons comparé le classifieur bayésien naïf à la régression softmax par leurs exactitudes, `pred` face à `pred_sr`.
    1. Appliquez le bootstrap à l'écart de réussite image par image, en réutilisant les mêmes indices rééchantillonnés pour les deux modèles, et donnez un intervalle de confiance à 95 % pour la différence des exactitudes.
    1. Comparez la largeur de cet intervalle à celle des deux intervalles marginaux ainsi qu'à l'erreur type non appariée $\sqrt{p_1(1-p_1)/n+p_2(1-p_2)/n}$. Calculez la corrélation entre les deux vecteurs d'indicateurs de réussite et servez-vous-en pour expliquer pourquoi l'appariement est avantageux.
    1. Comptez les images de test sur lesquelles les deux modèles se trompent, celles où seul le classifieur bayésien naïf voit juste et celles où seule la régression softmax voit juste. Lesquels de ces effectifs déterminent la différence d'exactitude ? À quoi ressemblerait ce tableau pour un modèle qui ne différerait du classifieur bayésien naïf qu'en corrigeant une partie de ses erreurs ?
   :exlabel:`ex_mdl-naive-bayes-paired-comparison`

<!--en:a0d57b26-->
1. **Indices dupliqués et corrélés.** Deux classes ont des probabilités a priori égales, et une caractéristique binaire vérifie $p(x=1\mid y=1)=0.8$ et $p(x=1\mid y=0)=0.2$.
    1. Un pipeline enregistre cette caractéristique $k$ fois. Trouvez le plus petit entier $k$ pour lequel le classifieur bayésien naïf revendique une confiance d'au moins 99,9 % sur des prédictions qui ne sont exactes que 80 % du temps.
    1. Enregistrez maintenant deux copies qui ne concordent que partiellement : sachant $y$, la seconde copie est égale à la première avec probabilité $q$ et résulte sinon d'un nouveau tirage indépendant selon la même loi conditionnelle à la classe. Montrez que les deux copies ont la même loi marginale que $x$, de sorte que le classifieur bayésien naïf continue d'afficher $16/17\approx0.94$ lorsque les deux copies valent $1$. Montrez que la véritable probabilité a posteriori vaut $r/(1+r)$ avec $r=4(0.8+0.2q)/(0.2+0.8q)$, puis évaluez-la pour $q\in\{1,0.75,0.5,0.25,0\}$. Comment le surcomptage dépend-il de la corrélation entre les copies ?
    1. Montrez qu'en divisant chaque score de classe par $T=k$ avant d'appliquer le softmax, on rétablit la probabilité a posteriori exacte de la question (a). Pourquoi l'égalité des probabilités a priori est-elle indispensable à cet effet ? (Le terme a priori est lui aussi divisé par $k$.)
   :exlabel:`ex_mdl-naive-bayes-duplicated-features`

<!--en:40c7328a-->
1. [code] **Décalage des étiquettes.** En présence d'un décalage des étiquettes (:numref:`sec_environment-and-distribution-shift`), la distribution a priori cible $p_T(y)$ diffère de la distribution a priori source $p_S(y)$, tandis que $p(\mathbf x\mid y)$ demeure inchangée.
    1. Montrez que la distribution a posteriori sous la loi a priori cible vérifie $p_T(y\mid\mathbf x)\propto p_S(y\mid\mathbf x)\,p_T(y)/p_S(y)$. Pourquoi le classifieur bayésien naïf n'a-t-il besoin d'aucun réentraînement pour l'exploiter ?
    1. Construisez un jeu de test composé à 90 % de pulls : prenez l'ensemble des 1000 pulls de test et ajoutez-y 111 images tirées au hasard parmi les autres classes. Comparez sur ce jeu l'exactitude de `pred` à celle de la règle corrigée de la question (a), en posant $p_T(\text{pullover})=0.9$ et $p_T(y)=1/90$ pour chacune des autres classes.
    1. La correction ajoute $\log 9\approx2.2$ nats au score de la classe pull et retranche $2.2$ à celui des autres classes. Comparez cette valeur aux écarts de score observés dans la cellule `#mdl-naive-bayes-calibration-3` et expliquez l'ampleur du gain mesuré à la question (b).
   :exlabel:`ex_mdl-naive-bayes-label-shift`

<!--en:7b102511-->
1. [code] **Mise à l'échelle par température.** ● L'exercice :exref:`ex_mdl-naive-bayes-duplicated-features` montre que diviser les scores de classe par $T=k$ compense une duplication d'ordre $k$ des caractéristiques. Sur Fashion-MNIST, le facteur effectif de duplication est inconnu ; la mise à l'échelle par température :cite:`Guo.Pleiss.Sun.Weinberger.2017` ajuste donc $T$ sur des données mises de côté : la distribution a posteriori devient le softmax de $s_y(\mathbf x)/T$.
    1. Réajustez le modèle sur les $50{,}000$ premières images d'entraînement, puis choisissez $T$ en minimisant la log-vraisemblance négative moyenne de la distribution a posteriori sur les $10{,}000$ images restantes. Pourquoi $T$ ne modifie-t-il pas l'exactitude en test ?
    1. Appliquez la température $T$ ainsi ajustée aux scores de ce même modèle (entraîné sur $50{,}000$ images) évalués sur le jeu de test, et reconstruisez le tableau de fiabilité de la cellule `#mdl-naive-bayes-calibration-3` avec les bornes de tranches $0$, $0.5$, $0.7$, $0.9$, $0.99$ et $1$. Comparez la confiance moyenne annoncée à l'exactitude.
    1. Dans le cadre de l'exercice :exref:`ex_mdl-naive-bayes-duplicated-features`, montrez que l'écart-type de la différence de score sur les données réelles vaut $\sqrt k$ fois l'écart-type prédit par le modèle. Calculez le carré de ce rapport pour les paires pull/manteau, t-shirt/chemise et pull/chemise, puis comparez-le à la valeur ajustée de $T$.
    1. Appliquez la correction de distribution a priori de l'exercice :exref:`ex_mdl-naive-bayes-label-shift` à la distribution a posteriori mise à l'échelle par température, sur le jeu de test qui y a été construit. Pourquoi la correction de la loi a priori modifie-t-elle beaucoup plus de prédictions après mise à l'échelle par température ?
   :exlabel:`ex_mdl-naive-bayes-temperature-scaling`

<!--en:4cb400c9-->
1. [code] **Pixels manquants.** Masquez aléatoirement la moitié des pixels de chaque image de test à l'aide d'un masque booléen `M` de même forme que `X_test`, valant `True` sur les pixels visibles.
    1. Montrez que, sous le modèle, marginaliser un pixel caché hors de $p(\mathbf x\mid y)$ revient simplement à supprimer son facteur, de sorte que le score des pixels visibles s'écrit $\log p(y)+\sum_{i\text{ visible}}\log p(x_i\mid y)$. Implémentez ce calcul à l'aide de deux produits matriciels, `(X_test * M) @ np.log(P_xy).T + ((1 - X_test) * M) @ np.log(1 - P_xy).T` additionnés du logarithme de la loi a priori, puis comparez l'exactitude obtenue aux 71 % atteints sur les images complètes.
    1. Remplacez plutôt les pixels cachés par $0$, par $1$, ou par la moyenne des images d'entraînement, et évaluez les scores au moyen de la forme affine. Expliquez chacune des exactitudes obtenues à partir de l':eqref:`eq_mdl-naive_bayes_affine` ; qu'ajoute au score de chaque classe le remplacement par $0$ ?
    1. Évaluez la régression softmax du texte sur les images dont les pixels cachés ont été mis à $0$. Quelle opération exploitée en (a) par le modèle génératif fait défaut à un modèle discriminatif ?
   :exlabel:`ex_mdl-naive-bayes-missing-pixels`

<!--en:905d616c-->
1. [extended] **Apprentissage génératif face à l'apprentissage discriminatif.** ●● :citet:`Ng.Jordan.2002` comparent le classifieur bayésien naïf à la régression logistique, laquelle, d'après l'exercice :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`, ajuste la même famille de distributions a posteriori en maximisant la vraisemblance conditionnelle. Ils démontrent que les paramètres du modèle bayésien naïf s'approchent de leurs valeurs en population au bout d'un nombre d'exemples logarithmique en $d$. Pour la régression logistique, le nombre d'exemples requis pour s'approcher de son erreur asymptotique est au plus linéaire en $d$, et, dans le pire des cas, également au moins linéaire en $d$. Sur bon nombre de leurs $15$ jeux de données, le classifieur bayésien naïf obtient une erreur de test inférieure sur les petits jeux d'entraînement, tandis que la régression logistique l'emporte sur les grands.
    1. Supposons que chaque classe dispose d'au moins $m$ exemples d'entraînement. À l'aide de l'inégalité de Hoeffding (:numref:`sec_mdl-concentration-generalization`) et d'une borne de l'union, montrez que les $2d$ estimations non lissées $\hat\theta_{iy}$ d'un modèle à deux classes se situent toutes à moins de $\varepsilon$ de leurs valeurs en population avec probabilité d'au moins $1-\delta$ dès que
       $$m\ge\frac{\log(4d/\delta)}{2\varepsilon^2}.$$
       Évaluez cette borne pour $d=784$, $\varepsilon=0.05$ et $\delta=0.05$.
    1. Une borne uniforme sur $|\hat\theta_{iy}-\theta_{iy}|$ ne suffit pas, à elle seule, à borner la variation des scores de classe. Expliquez pourquoi en considérant les pixels dont $\theta_{iy}$ est proche de $0$ ou de $1$, comme le pixel de coin qui porte le poids pull-manteau le plus élevé dans le texte. Quelle hypothèse faut-il poser sur les $\theta_{iy}$ pour que les scores convergent à la même vitesse que les paramètres ?
    1. Restreignez les données aux pulls et aux manteaux. Pour des tailles totales du jeu d'entraînement $n\in\{10,20,50,100,200,500,1000,2000,5000\}$ ainsi que sur la totalité des $12{,}000$ images, tirez aléatoirement des sous-ensembles d'entraînement contenant les deux classes : $20$ tirages pour chaque taille jusqu'à $n=200$ et $5$ pour chaque taille supérieure. Ajustez un classifieur bayésien naïf avec lissage de Laplace et une régression logistique sans décroissance des poids. Pour $n$ petit, les données d'entraînement sont linéairement séparables et, d'après l'exercice :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`c, la perte logistique n'admet pas de minimiseur ; exécutez donc un nombre fixe de pas de gradient en lot complet à partir d'une initialisation nulle. Tracez les erreurs de test moyennes des deux classifieurs en fonction de $n$ sur un axe logarithmique avec `d2l.plot`. Sur quelle plage de valeurs de $n$, le cas échéant, le classifieur bayésien naïf présente-t-il l'erreur la plus faible ?
    1. Répétez la question (c) sur des données synthétiques vérifiant l'hypothèse naïve : tirez des étiquettes équilibrées et échantillonnez chaque pixel indépendamment selon $\mathrm{Bernoulli}(\theta_{iy})$, les $\theta_{iy}$ étant estimés sur l'ensemble des images d'entraînement des deux classes. Comment évoluent les deux courbes d'apprentissage et leurs erreurs asymptotiques ?
    1. Le théorème 4 établi par :citet:`Ng.Jordan.2002` majore l'excès d'erreur du classifieur bayésien naïf par la probabilité que l'écart de score du modèle en population tombe au voisinage de zéro. Comparez cette probabilité sur les pixels réels et sur les données synthétiques de la question (d), puis expliquez comment cette comparaison, combinée aux erreurs asymptotiques de (c) et (d), rend compte des deux paires de courbes d'apprentissage.
   :exlabel:`ex_mdl-naive-bayes-generative-vs-discriminative`

<!--en:2fcf4a1f-->
[Discussions](https://d2l.discourse.group/t/418)

<!--en:f8d644e1-->
[Discussions](https://d2l.discourse.group/t/1100)

<!--en:847c7565-->
[Discussions](https://d2l.discourse.group/t/1101)

<!--en:847c7565-2-->
[Discussions](https://d2l.discourse.group/t/1101)

<!--en:ad1a4b34-->
Classifieur bayésien naïf et modèles génératifs face aux modèles discriminatifs<br>**génératif contre discriminatif · indépendance conditionnelle · lissage de Laplace · linéarité en log-cote · calibration et excès de confiance**

<!--en:cdbb7a1f-->
::: {.slide title="10^236 images binaires pour seulement 60 000 exemples d'entraînement"}

<!--en:ccb1ec6c-->
[Motivation et explosion combinatoire]{.kicker}

<!--en:06bfbcc7-->
Dans les chapitres précédents, la régression softmax a été entraînée sur Fashion-MNIST par descente de gradient directement sur la probabilité conditionnelle des étiquettes $p(y \mid \mathbf{x})$ ($7{,}850$ paramètres, exactitude $\approx 83\%$). Et si l'on modélisait plutôt la façon dont chaque catégorie de vêtement engendre ses images $p(\mathbf{x} \mid y)$ avant d'inverser ce modèle par la formule de Bayes ?

<!--en:8bcfc1e2-->
- **Le mur combinatoire :** même si chacun des $d = 28 \times 28 = 784$ pixels est réduit à un seul bit $x_i \in \{0, 1\}$ (encré ou blanc), il existe $2^{784} \approx 10^{236}$ images binaires distinctes.

<!--en:a36d653c-->
- **Impossibilité d'une table exhaustive :** spécifier une loi quelconque $p(\mathbf{x} \mid y)$ exige $2^{784} - 1$ probabilités libres par classe, alors que l'ensemble du jeu d'entraînement ne compte que $60{,}000$ images ($6{,}000$ par classe).

<!--en:a80fe847-->
- **Le raccourci bayésien naïf :** supposer qu'une fois la classe $y$ connue, les $d$ caractéristiques sont conditionnellement indépendantes, ramenant l'entraînement au comptage de fréquences par pixel et la prédiction à une somme de log-cotes.

<!--en:c2e62719-->
::: {.slide title="Formule de Bayes : voie générative face à la voie discriminative"}

<!--en:140639c5-->
[Deux familles de classifieurs]{.kicker}

<!--en:3c842c97-->
- **Voie générative (bayésien naïf) :** ajuster séparément $p(\mathbf{x} \mid y)$ et $p(y)$ pour chaque classe, puis inverser via le numérateur de Bayes $p(y)\prod_i p(x_i \mid y)$.

<!--en:1e793eea-->
- **Voie discriminative (régression softmax) :** renoncer à modéliser $p(\mathbf{x} \mid y)$ et optimiser directement la frontière de décision $p(y \mid \mathbf{x})$ via la NLL conditionnelle.

<!--en:28e6bee8-->
::: {.slide title="L'hypothèse naïve d'indépendance conditionnelle"}

<!--en:d1d2a0bb-->
[Factoriser la loi conditionnelle à la classe]{.kicker}

<!--en:fe882cdf-->
- **Oubli de l'historique des caractéristiques :** le classifieur bayésien naïf suppose qu'à classe $y$ connue, observer une caractéristique $x_i$ n'apprend plus rien sur une autre caractéristique $x_j$ :
  $$p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$$

<!--en:313fa164-->
- **Réduction exponentielle du nombre de paramètres :** pour $d = 784$ caractéristiques binaires et $K = 10$ classes, $2^{784} - 1$ paramètres par classe se réduisent à $784$ fréquences de Bernoulli $\theta_{iy} = p(x_i = 1 \mid y)$ (chacune estimée avec une erreur type $\le \frac{0.5}{\sqrt{6000}} \approx 0.0065$).

<!--en:5f5bdd82-->
- **Indépendance conjointe face à l'indépendance deux à deux :** des caractéristiques non corrélées deux à deux n'impliquent pas l'indépendance conditionnelle conjointe (p. ex., si $x_1, x_2$ sont des bits équilibrés et $x_3 = x_1 \oplus x_2$, toute paire est indépendante bien que $p(1,1,1) = 0 \neq \frac{1}{8}$).

<!--en:1c9ce51b-->
::: {.slide title="Exemple résolu : un filtre anti-pourriel à deux mots à la main"}

<!--en:b08ecb18-->
[Rapports de vraisemblance multiplicatifs]{.kicker}

<!--en:e41684d8-->
- **Multiplication des indices :** la cote a priori ($2/3$), la présence de `"free"` ($\times 4.5$) et l'absence de `"meeting"` ($\times 3.0$) se multiplient pour donner une cote a posteriori de $9:1$ ($P = 0.90$).

<!--en:70533c54-->
- **Log-cotes additives :** dans l'espace logarithmique, multiplier des rapports de vraisemblance revient à additionner des log-cotes ($-0.41 + 1.50 + 1.10 = +2.20$ nats).

<!--en:773dd669-->
::: {.slide title="Comptage du maximum de vraisemblance et veto des effectifs nuls"}

<!--en:39c3e00f-->
[Lissage additif de Laplace]{.kicker}

<!--en:353bfa84-->
Sous l'indépendance conditionnelle, la log-vraisemblance du jeu d'entraînement se découple en une log-vraisemblance de lancers de pièce indépendante pour chaque classe $y$ et chaque caractéristique $i$ (où $n_y$ est l'effectif de la classe et $n_{iy}$ le nombre d'activations de la caractéristique dans la classe $y$) :

<!--en:89ffa8ef-->
- **Pathologie des effectifs nuls du MLE brut ($\hat{\theta}_{iy} = n_{iy}/n_y$) :** dès que $n_{iy} = 0$ (comme pour `"meeting"` dans les $4$ pourriels d'entraînement), $\hat{\theta}_{iy} = 0$ et tout futur exemple de test ayant $x_i = 1$ reçoit un numérateur de Bayes égal à $0$ pour la classe $y$ : une seule caractéristique oppose un veto à toute la classe.

<!--en:1e8ed807-->
- **Lissage de Laplace (moyenne a posteriori bêta) :** ajouter un exemple positif fictif et un exemple négatif fictif fournit la moyenne a posteriori associée à une distribution a priori uniforme $\mathrm{Beta}(1,1)$ :
  $$\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2} \in (0, 1)$$
  Avec lissage, un courriel contenant à la fois `"free"` et `"meeting"` reçoit une probabilité de pourriel de $0.32$ au lieu de $0$.

<!--en:134262d9-->
::: {.slide title="Éviter le soupassement en virgule flottante grâce à l'espace logarithmique"}

<!--en:1d7f3c62-->
[Scores de classe additifs]{.kicker}

<!--en:1d1ce785-->
Multiplier directement en virgule flottante les $d = 784$ probabilités de pixels $\prod_{i=1}^{784} p(x_i \mid y)$ échoue de façon catastrophique : si chaque facteur vaut $1/2$, leur produit vaut $2^{-784} \approx 10^{-236}$, bien en deçà du plus petit sous-normal strictement positif en `float32` ($1.4 \times 10^{-45}$). Le passage au logarithme transforme ce produit en un **score de classe** additif :

<!--en:077c822d-->
L'inspection des exposants décimaux $\log_{10} = s_y(\mathbf{x}) / \log 10$ sur les $10{,}000$ images de test de Fashion-MNIST confirme pourquoi le passage en espace logarithmique est indispensable :

<!--en:ddd90c3c-->
::: {.slide title="Théorème : le bayésien naïf de Bernoulli est un classifieur linéaire"}

<!--en:2568fb5b-->
[Matrice de poids en log-cote et biais]{.kicker}

<!--en:9b4be85c-->
Pour des caractéristiques binaires $x_i \in \{0, 1\}$, on peut écrire $\log p(x_i \mid y) = x_i \log\theta_{iy} + (1 - x_i)\log(1 - \theta_{iy})$. Regrouper les termes facteurs de $x_i$ et les termes indépendants de $x_i$ montre que chaque score de classe est une **fonction affine de $\mathbf{x}$** :

<!--en:ad8ebdc8-->
- **Architecture identique à la régression softmax :** le bayésien naïf de Bernoulli stocke une matrice de poids $\mathbf{W}$ de taille $10 \times 784$ (où $w_{iy}$ est la log-cote d'encrage du pixel $i$ dans la classe $y$) et un vecteur de biais $\mathbf{b}$ à $10$ éléments (où $b_y$ est le log-score d'une image entièrement blanche).

<!--en:00d4aa93-->
- **Équivalence binaire avec la régression logistique :** pour $K = 2$ classes, $p(y = 1 \mid \mathbf{x}) = \operatorname{sigmoid}\bigl((\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + b_1 - b_0\bigr)$.

<!--en:23497d37-->
- **Frontières du bayésien naïf gaussien :** pour des caractéristiques continues $x_i \mid y \sim \mathcal{N}(\mu_{iy}, \sigma_{iy}^2)$, des variances partagées ($\sigma_{iy}^2 = \sigma_i^2$) éliminent les termes quadratiques en $x_i^2$ pour donner une frontière **linéaire**, tandis que des variances propres à chaque classe produisent une frontière **quadratique diagonale** sans termes croisés $x_i x_j$.

<!--en:9784bba2-->
::: {.slide title="Géométrie des hyperplans génératifs face aux hyperplans discriminatifs"}

<!--en:d8f3bd2f-->
[Pourquoi des caractéristiques corrélées inclinent la frontière]{.kicker}

<!--en:947782ef-->
- **Même classe d'hypothèses linéaires, ajustements différents :** pourquoi deux classifieurs linéaires issus d'une même famille de modèles atteignent-ils des taux d'erreur différents ?

<!--en:2a4bc89b-->
- **Ajustement génératif naïf (à gauche, $19\%$ d'erreur) :** lorsque les caractéristiques $x_1, x_2$ sont corrélées au sein de chaque classe, les vrais nuages s'inclinent en diagonale. Le bayésien naïf gaussien ajuste des ellipses alignées sur les axes ($\operatorname{Cov} = \operatorname{diag}$), et l'inversion de ces ellipses mal spécifiées par la formule de Bayes oriente l'hyperplan selon un mauvais angle.

<!--en:5acd1b58-->
- **Ajustement discriminatif direct (à droite, $7\%$ d'erreur) :** ajuster directement $p(y \mid \mathbf{x})$ aligne l'hyperplan sur l'inclinaison induite par la corrélation et atteint le taux d'erreur optimal de Bayes.

<!--en:47516cf7-->
::: {.slide title="Entraîner le bayésien naïf sur Fashion-MNIST en quatre lignes"}

<!--en:5b479bd3-->
[Comptage en une seule passe en code]{.kicker}

<!--en:fab6ee17-->
Après binarisation de Fashion-MNIST ($x_i = 1$ partout où l'intensité en niveaux de gris est $> 0$, soit une proportion globale d'encre de $0.50$), l'ajustement des $7{,}850$ paramètres ne demande qu'une passe de comptage et aucun pas de gradient :

<!--en:e79b6bb7-->
- **Pourquoi le lissage de Laplace est incontournable :** les baskets n'encrent jamais $57$ pixels proches du bord supérieur à l'entraînement, et $5$ images de test encrent un pixel que leur vraie classe n'a jamais encré sur $6{,}000$ exemples d'entraînement ; sans les pseudo-comptages $+1 / +2$, toutes les $5$ recevraient le score $-\infty$ pour leur vraie classe.

<!--en:b093df2d-->
::: {.slide title="Gabarits de classes appris face aux échantillons de pixels engendrés"}

<!--en:47027d6d-->
[Ce que le modèle génératif retient et ce qu'il oublie]{.kicker}

<!--en:4f04e8b6-->
**Gabarits de classes pixel par pixel ($\hat{\theta}_{iy}$)**

<!--en:a931097e-->
**Échantillons par tirages indépendants de pixels**

<!--en:18b14184-->
- **Les gabarits reflètent les lois marginales des données :** chaque gabarit à gauche est la moyenne exacte pixel par pixel de $6{,}000$ images d'entraînement ; tout modèle respectant les marginales des données possède exactement ces mêmes gabarits.

<!--en:d4b16fde-->
- **Les échantillons révèlent l'illusion d'indépendance :** tirer $784$ pièces indépendantes de probabilités $\hat{\theta}_{iy}$ (à droite) produit des bords mouchetés et déchiquetés faute de coordination entre pixels voisins du contour.

<!--en:bee84fa3-->
::: {.slide title="Quantifier l'échec de l'indépendance sur de vrais vêtements"}

<!--en:2d6f9bcd-->
[Transitions par ligne et corrélations locales le long de l'ourlet]{.kicker}

<!--en:a471f981-->
On peut mesurer la mise en défaut de l'indépendance conditionnelle à la fois globalement (en comptant les basculements entre encre et fond le long de chaque ligne horizontale) et localement (sur deux pixels adjacents de la ligne $26$, colonnes $14$ et $15$, le long de l'ourlet inférieur des pulls) :

<!--en:19620fc2-->
- **Presque une même caractéristique relevée deux fois :** chaque pixel de l'ourlet est encré dans $55\%$ des pulls. L'indépendance prédit un encrage simultané dans $0.55^2 = 30\%$ des pulls, alors que dans les vraies données tous deux sont encrés simultanément dans **$54\%$** des pulls.

<!--en:0672c48b-->
::: {.slide title="Inférence vectorisée et barres d'erreur par bootstrap"}

<!--en:456a1645-->
[Exactitude en test de 70,6 % +/- 0,9 %]{.kicker}

<!--en:199ab188-->
Grâce à la forme affine $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, un seul produit matriciel `X_test @ W.T + b` classe les $10{,}000$ images de test, et $1{,}000$ rééchantillonnages bootstrap confirment l'erreur type binomiale :

<!--en:86d95e34-->
- **Biais élevé, écart de surapprentissage quasi nul :** l'exactitude d'entraînement ($71.7\%$) ne dépasse que d'environ $1$ point de pourcentage l'exactitude de test ($70.6\% \pm 0.9\%$). Recueillir davantage de données d'entraînement ne corrigerait pas les $29\%$ d'erreur restants : le verrou est le **biais** de l'hypothèse d'indépendance.

<!--en:84f5e5a4-->
::: {.slide title="Face-à-face : bayésien naïf contre régression softmax"}

<!--en:1474b258-->
[Même famille linéaire, objectif différent]{.kicker}

<!--en:a12090b4-->
Un score de $71\%$ est-il le mieux que puisse faire un classifieur linéaire par hyperplans sur des grilles $28 \times 28$ binarisées ? Entraîner une régression softmax sur exactement les mêmes vecteurs binaires $\mathbf{X}$ en minimisant l'entropie croisée $-\sum_i \log p(y_i \mid \mathbf{x}_i)$ tranche la question :

<!--en:3984e686-->
- **Un bond de $12$ points de pourcentage au sein de la même famille de modèles :** la régression softmax atteint **environ $83\%$** d'exactitude et réduit de moitié environ les confusions pull$\leftrightarrow$manteau (environ $300$ contre $614$), car la descente de gradient discriminative ajuste conjointement les poids afin d'éviter de compter plusieurs fois les patchs de pixels corrélés.

<!--en:9ec9e2c6-->
::: {.slide title="Analyser la matrice de confusion par groupes de vêtements"}

<!--en:d09f07b7-->
[Là où le comptage peine le plus]{.kicker}

<!--en:e0eb0c4b-->
Extraire les six plus grands coefficients hors diagonale de la matrice de confusion $10 \times 10$ $N_{ij}$ (où la colonne $j$ est la vraie classe et la ligne $i$ la classe prédite) montre précisément où le bayésien naïf perd ces $12$ points :

<!--en:b8f9c7af-->
- **Deux grands foyers de confusion :** les quatre vêtements du haut du corps (manteau, pull, chemise, t-shirt) et les trois catégories de chaussures (sandale, basket, bottine) concentrent l'immense majorité des erreurs, les chemises n'étant reconnues que **$17\%$** du temps.

<!--en:b922892b-->
- **Les silhouettes bien distinctes restent faciles :** les classes à l'empreinte spatiale singulière, telles que les pantalons ($91\%$) et les baskets ($89\%$), sont séparées proprement même par des comptages indépendants par pixel.

<!--en:6b88886d-->
::: {.slide title="Visualiser les poids discriminants en log-cote"}

<!--en:47f35a52-->
[Interpréter w_pullover - w_coat]{.kicker}

<!--en:fa42270c-->
- **Différence linéaire de log-cotes ($\mathbf{w}_{\text{pullover}} - \mathbf{w}_{\text{coat}}$) :** lorsque le pixel $i$ est encré ($x_i = 1$) plutôt que blanc ($x_i = 0$), il décale la log-cote entre pull et manteau de $w_{i,\text{pullover}} - w_{i,\text{coat}}$ nats.

<!--en:6ea25d8b-->
- **Pourquoi le buste bleu ($-1$ nat) ne vote pas pour le manteau lorsqu'il est encré :** les pixels du buste sont encrés dans $\approx 99.0\%$ des pulls et $\approx 99.6\%$ des manteaux ; voir un pixel du buste encré ne décale donc le log-rapport que de $\log\frac{0.990}{0.996} \approx -0.006$ nat. Le poids de $-1$ nat provient de $-\log\frac{1-0.990}{1-0.996}$ : c'est la pénalité appliquée lorsqu'un pixel du buste est laissé *blanc*.

<!--en:e71d0431-->
- **La décision se joue sur les flancs rouges :** ce sont les pixels externes des manches et des épaules qui assurent la séparation effective sur les vêtements encrés.

<!--en:11ee39e9-->
::: {.slide title="Audit de calibration : confiance de 99,2 % contre exactitude de 70,6 %"}

<!--en:149cbf91-->
[Erreur de calibration espérée (ECE)]{.kicker}

<!--en:95c46a29-->
Prendre l'exponentielle des scores de classe puis les normaliser restitue les probabilités a posteriori du modèle $p(y \mid \mathbf{x}) = \frac{\exp s_y(\mathbf{x})}{\sum_{y'} \exp s_{y'}(\mathbf{x})}$. Regrouper les $10{,}000$ prédictions de test par tranches de confiance met au jour un **excès de confiance** massif :

<!--en:83580eca-->
**92 % des images de test revendiquent une confiance $\ge 99.9\%$ (`1.000`) :** sur l'ensemble du jeu de test, l'écart médian entre les deux meilleurs scores de classe atteint **$60$ nats** ($e^{-60} \approx 10^{-26}$), produisant une erreur de calibration espérée $\mathrm{ECE} = 0.29$ (contre $< 0.03$ pour la régression softmax).

<!--en:052d1692-->
::: {.slide title="Pourquoi les caractéristiques corrélées causent un excès de confiance extrême"}

<!--en:b4b10ceb-->
[Le théorème des indices dupliqués]{.kicker}

<!--en:b25afe35-->
- **La duplication multiplie la log-cote par $k$ :** lorsqu'un indice de rapport de vraisemblance $r = 4$ ($80\%$ d'exactitude réelle) est copié $k = 5$ fois, le bayésien naïf annonce une cote $4^5 = 1024$ ($99.9\%$ de confiance).

<!--en:d7df09cb-->
- **Correction :** la mise à l'échelle par température $s_y(\mathbf{x})/T$ avec $T = k$ rétablit des log-cotes calibrées sans modifier le classement des catégories à probabilités a priori égales.

<!--en:95e73be7-->
::: {.slide title="Correction a posteriori : température et décalage des étiquettes"}

<!--en:bed13cdf-->
[Corriger les probabilités sans réentraîner]{.kicker}

<!--en:12482acf-->
Deux ajustements opérationnels corrigent les probabilités du bayésien naïf au moment du test sans toucher aux $7{,}840$ fréquences de pixels apprises $\hat{\theta}_{iy}$ :

<!--en:5ccd06b8-->
- **1. Mise à l'échelle par température ($p_T(y \mid \mathbf{x}) = \operatorname{softmax}\bigl(s_y(\mathbf{x})/T\bigr)$) :** diviser chaque score de classe par une unique température scalaire $T > 1$ (ajustée en minimisant la NLL sur un sous-ensemble de validation mis de côté) ramène les écarts de $60$ nats à des log-cotes calibrées sans modifier $\operatorname{argmax}_y s_y(\mathbf{x})$. Pour $k$ caractéristiques dupliquées sous des probabilités a priori égales, poser $T = k$ restitue exactement la vraie loi a posteriori.

<!--en:78adc8b5-->
- **2. Adaptation sans réentraînement au décalage des étiquettes :** si la loi a priori de déploiement $p_T(y)$ diffère de celle d'entraînement $p_S(y)$ tandis que $p(\mathbf{x} \mid y)$ reste fixe (régime de décalage des étiquettes), un classifieur génératif met à jour son biais en une ligne :
  $$s_y^{\mathrm{target}}(\mathbf{x}) = s_y^{\mathrm{source}}(\mathbf{x}) + \log\frac{p_T(y)}{p_S(y)}$$
  (Noter que la mise à l'échelle par température doit être appliquée *avant* d'ajouter le décalage a priori afin qu'une somme de caractéristiques de $60$ nats ne noie pas un décalage a priori de $2.2$ nats.)

<!--en:aa24b3d7-->
::: {.slide title="Là où les classifieurs génératifs l'emportent : les caractéristiques manquantes"}

<!--en:327674dd-->
[Marginalisation analytique exacte]{.kicker}

<!--en:f32707ad-->
- **Marginalisation exacte :** sommer sur les valeurs possibles des pixels occultés $j \in \mathcal{U}$ revient simplement à omettre leurs facteurs du score $s_y(\mathbf{x}_{\mathcal{V}}) = \log p(y) + \sum_{i \in \mathcal{V}} \log p(x_i \mid y)$.

<!--en:38fb3677-->
- **Piège de l'imputation par zéro :** poser $x_j = 0$ dans $\mathbf{w}_y^\top\mathbf{x} + b_y$ traite les pixels occultés comme un fond blanc effectivement observé via $b_y = \log p(y) + \sum_j \log(1-\theta_{jy})$.

<!--en:9ffe30cf-->
::: {.slide title="Le croisement de complexité d'échantillonnage de Ng et Jordan (2002)"}

<!--en:6ac9ebaf-->
[Courbes d'apprentissage en O(log d) face à O(d)]{.kicker}

<!--en:331b6f07-->
- **Petit $n$ (le bayésien naïf peut l'emporter) :** comme les fréquences $1\text{D}$ des pixels sont découplées, une borne de l'union sur $2d$ paramètres ne requiert que $n = O(\log d)$ exemples pour atteindre son plancher asymptotique (faible variance, biais plus élevé).

<!--en:df3f03f7-->
- **Grand $n$ (le discriminatif l'emporte) :** la régression logistique ou softmax ajuste $d$ poids couplés et peut exiger $n = O(d)$ exemples, mais atteint une erreur asymptotique inférieure. Sur le jeu d'entraînement complet de Fashion-MNIST : environ $83\%$ contre $71\%$ d'exactitude.

<!--en:bb42bee3-->
- **Ces courbes illustrent schématiquement le théorème.** Vérifier si et où elles se croisent sur Fashion-MNIST est proposé en exercice.

<!--en:8df44132-->
::: {.slide title="Comparaison des classifieurs génératifs et discriminatifs"}

<!--en:9f41cf81-->
[Synthèse comparative]{.kicker}

<!--en:1e4a6c96-->
| Critère | Bayésien naïf de Bernoulli (génératif) | Régression logistique / softmax (discriminatif) |

<!--en:adcf4423-->
| **Objectif probabiliste** | Vraisemblance conjointe $\prod_i p(\mathbf{x}_i \mid y_i)\,p(y_i)$ | Vraisemblance conditionnelle $\prod_i p(y_i \mid \mathbf{x}_i)$ |

<!--en:b5cd81d3-->
| **Score de décision $s_y(\mathbf{x})$** | Affine $\mathbf{w}_y^\top \mathbf{x} + b_y$ ($w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$) | Affine $\mathbf{w}_y^\top \mathbf{x} + b_y$ (ajusté directement par SGD) |

<!--en:54ab405b-->
| **Algorithme d'entraînement** | Comptage explicite en une passe ($O(nd)$) | Optimisation itérative par gradient sur plusieurs époques |

<!--en:dc2bcbbd-->
| **Complexité d'échantillonnage** | **$O(\log d)$** exemples pour atteindre le plancher asymptotique | **$O(d)$** exemples pour atteindre le plancher asymptotique |

<!--en:c657efae-->
| **Exactitude asymptotique ($n \gg d$)** | Plus basse ($70.6\%$ sur Fashion-MNIST ; biais élevé) | Plus élevée ($\approx 83\%$ sur Fashion-MNIST ; biais faible) |

<!--en:0e5a3a14-->
| **Calibration des probabilités** | Fort excès de confiance ($\mathrm{ECE} = 0.29$ ; double comptage) | Bien calibrée ($\mathrm{ECE} < 0.03$) |

<!--en:ae32d906-->
| **Caractéristiques manquantes en test** | Marginalisation explicite exacte (omission des facteurs) | Aucune règle de marginalisation ; nécessite une imputation |

<!--en:db472332-->
::: {.slide title="Vérification des acquis : bayésien naïf et calibration"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:24a5f3cd-->
1. **Le bayésien naïf de Bernoulli peut-il apprendre XOR ?** Supposons $y = x_1 \oplus x_2$ sur les quatre points binaires $(0,0), (0,1), (1,0), (1,1)$. Pourquoi aucun choix de paramètres $\theta_{iy} \in (0, 1)$ d'un bayésien naïf de Bernoulli ne permet-il de classer correctement les quatre points ?

<!--en:c3fcefad-->
2. **Indice dupliqué face à une forte croyance a priori :** deux classes ont pour cote a priori $\frac{\pi_1}{\pi_0} = \frac{1}{5}$. Une caractéristique binaire $x=1$ présente un rapport de vraisemblance $r = \frac{p(x=1\mid y=1)}{p(x=1\mid y=0)} = 4$, et le pipeline duplique $x$ trois fois ($k = 3$). Quelle classe prédit la vraie distribution a posteriori, et quelle classe prédit le bayésien naïf ?

<!--en:527ecfca-->
3. **Pourquoi remplacer par zéro n'est pas marginaliser :** dans le score affine $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, pourquoi poser $x_i = 0$ pour un pixel occulté ne revient-il pas à marginaliser $x_i$ hors de $p(\mathbf{x} \mid y)$ ?

<!--en:55575ea1-->
::: {.slide title="Vérification des acquis : bayésien naïf et calibration (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:549fd1ab-->
1. Le bayésien naïf de Bernoulli produit un score affine en log-cote $(\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + (b_1 - b_0)$, dont la frontière de décision est un unique hyperplan droit, alors que XOR n'est pas linéairement séparable (de fait, chaque fréquence marginale vaut $\hat{\theta}_{iy} = 1/2$, annulant chaque poids $w_{iy} = \log 1 = 0$).

<!--en:df2c568e-->
2. La vraie cote a posteriori vaut $\frac{1}{5} \times 4 = \frac{4}{5} < 1$, prédisant la **classe $0$** ($p(y=1\mid x=1) = 4/9 \approx 44\%$). Le bayésien naïf calcule la cote $\frac{1}{5} \times 4^3 = \frac{64}{5} = 12.8 > 1$, faisant basculer la prédiction vers la **classe $1$** avec une confiance affichée de $92.8\%$.

<!--en:75647432-->
3. Parce que $b_y = \log p(y) + \sum_{j=1}^d \log(1 - \theta_{jy})$ inclut déjà le terme $\log(1 - \theta_{iy})$ pour chaque pixel : poser $x_i = 0$ évalue le pixel $i$ comme un **fond blanc effectivement observé** ($p(x_i=0\mid y) = 1-\theta_{iy}$) au lieu de supprimer le facteur du pixel $i$ (facteur $1$).

<!--en:c8912351-->
::: {.slide title="Résumé : classifieur bayésien naïf et classification générative"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:f932efc8-->
| Concept | Forme mathématique | Rôle statistique et en apprentissage profond |

<!--en:29f45595-->
| **Théorème de Bayes génératif** | $\hat{y} = \operatorname{argmax}_y p(\mathbf{x} \mid y)\,p(y)$ | Inverse un modèle de données conditionnel aux classes en classifieur |

<!--en:cbfaa886-->
| **Factorisation naïve** | $p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$ | Réduit une table de $2^d - 1$ entrées par classe à $d$ lois marginales indépendantes |

<!--en:039f7267-->
| **Lissage de Laplace** | $\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2}$ (moyenne de $\mathrm{Beta}(1,1)$) | Empêche une combinaison inédite ($n_{iy} = 0$) d'opposer un veto à la classe $y$ |

<!--en:6b9c92a7-->
| **Score affine en log-cote** | $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, $w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$ | Montre que le bayésien naïf de Bernoulli est un classifieur linéaire de la famille softmax |

<!--en:7bba0e4b-->
| **Biais d'indices dupliqués** | $\log\text{odds}_{\mathrm{NB}} = \log\frac{\pi_1}{\pi_0} + k\log r(x)$ | Les caractéristiques corrélées multiplient les log-cotes et gonflent la confiance ($\mathrm{ECE} = 0.29$) |

<!--en:39894a9b-->
| **Compromis de Ng–Jordan** | Bayésien naïf : $O(\log d)$ exemples ; logistique : $O(d)$ | Le comptage génératif converge plus vite à petit $n$ ; la SGD discriminative l'emporte à grand $n$ |
