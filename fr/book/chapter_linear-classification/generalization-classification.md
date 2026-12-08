<!--en:fed8961a-->
# Généralisation en classification

<!--en:903e50a8-->
Notre classifieur Fashion-MNIST a atteint une exactitude d'environ $83\%$ sur $10{,}000$ images de validation. Dans quelle mesure pouvons-nous nous fier à ce chiffre comme garantie de performance sur de futurs vêtements ? Deux obstacles fondamentaux s'y opposent :

<!--en:1f7578d1-->
1. **Incertitude à échantillon fini et réutilisation du jeu de test :** même un jeu de test inédit de $n = 10{,}000$ images ne reste qu'un échantillon aléatoire fini et, pire encore, lors du développement réel d'un système nous consultons à maintes reprises cette même partition d'évaluation pour comparer des modèles et régler des hyperparamètres.

<!--en:7875c791-->
2. **Mémorisation face à l'apprentissage :** en grande dimension, où chaque image d'entraînement est distincte, un mémoriseur par table de correspondance atteint $100\%$ d'exactitude en entraînement tout en répondant au hasard sur chaque nouvelle image. Pourquoi une faible erreur d'entraînement certifie-t-elle une faible erreur en population pour un classifieur *linéaire*, alors qu'une erreur d'entraînement nulle ne garantit absolument rien pour un mémoriseur ?

<!--en:81b11a8a-->
Là où la :numref:`sec_generalization_basics` introduisait qualitativement le surapprentissage et les partitions de validation dans le cadre de la régression, cette section rend l'analyse de la généralisation quantitative pour la classification : nous établissons des intervalles de confiance exacts et asymptotiques pour un jeu de test de taille $n$, quantifions l'inflation des scores causée par le biais de sélection et le surapprentissage adaptatif lors de la réutilisation du jeu de test, et introduisons la *dimension de Vapnik–Chervonenkis (VC)* ainsi que la *convergence uniforme* issues de la théorie de l'apprentissage statistique.

<!--en:a222c2a2-->
## Le jeu de test

<!--en:d30250f2-->
### Erreur empirique et erreur en population

<!--en:9610918a-->
Fixons un unique classifieur $f$ *avant* de tirer un jeu de test indépendant $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ i.i.d. selon la loi de la population $P(X, Y)$. Son *erreur empirique* sur $\mathcal{D}$ et sa véritable *erreur en population* s'écrivent

<!--en:b4bbb134-->
Comme $f$ a été fixé à l'avance, chaque indicatrice d'erreur $\mathbf{1}(f(\mathbf{x}^{(i)}) \neq y^{(i)})$ est une épreuve de $\mathrm{Bernoulli}(\epsilon(f))$ indépendante, d'espérance $\epsilon(f)$ et de variance $\epsilon(f)(1 - \epsilon(f)) \leq 1/4$. Par conséquent, l'erreur de test $\epsilon_{\mathcal{D}}(f)$ est un estimateur sans biais ($\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$) dont l'erreur type vaut

<!--en:7c00662d-->
Pour notre classifieur Fashion-MNIST ($\epsilon(f) \approx 0.17$) évalué sur $n = 10{,}000$ images de test, l'erreur type s'élève à $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.0038$ ($0.38$ point de pourcentage). Remarquez la loi d'échelle en $1/\sqrt{n}$ : diviser par deux notre incertitude de mesure exige *quatre fois* plus d'exemples de test.

<!--en:160e6ce3-->
### Intervalles de confiance et inégalité de Hoeffding

<!--en:1e53d7f2-->
Pour convertir l'erreur type en un intervalle de confiance à $95\%$ de la forme $\epsilon_{\mathcal{D}}(f) \pm r$, nous disposons de deux outils :

<!--en:a91d8c3b-->
1. **Intervalle normal asymptotique (théorème central limite) :** pour un grand $n$, $\epsilon_{\mathcal{D}}(f)$ suit approximativement une loi normale et se situe à moins de $1.96$ erreur type de $\epsilon(f)$ avec probabilité $\approx 0.95$ :
   $$P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \leq 1.96\sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}}\right) \approx 0.95.$$
   En $\epsilon \approx 0.17$ et $n = 10{,}000$, le rayon normal à $95\%$ vaut $1.96 \times 0.0038 \approx 0.007$ ($\pm 0.7$ point de pourcentage) ; dans le pire des cas ($\epsilon = 1/2$), garantir un rayon à $95\%$ $\leq 0.01$ demande $n \geq (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ exemples. C'est une grille de lecture précieuse pour les jeux de test de $10{,}000$ exemples de MNIST, Fashion-MNIST et CIFAR-10 : ils fixent l'exactitude à environ un point près.

<!--en:2a25c91b-->
2. **Intervalle de Hoeffding à échantillon fini :** comme l'approximation normale peut présenter un grave défaut de couverture lorsque $\epsilon(f)$ est très proche de $0$ (auquel cas un petit jeu de test peut n'observer aucune erreur et réduire à $0$ le rayon normal par substitution), l'*inégalité de Hoeffding* :cite:`Hoeffding.1963` n'utilise que l'appartenance de chaque erreur à $[0, 1]$ pour fournir une borne exacte valable pour tout $n$ et toute distribution (:numref:`sec_mdl-concentration-generalization`) :
   $$
   P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \geq t\right) \leq 2\exp\left(-2nt^2\right).
   $$
   :eqlabel:`eq_generalization-classification-hoeffding`
   Égaler le membre de droite à $\delta = 0.05$ fournit le rayon de Hoeffding à $95\%$, $r = \sqrt{\log(2/\delta)/(2n)}$ (exigeant $n \geq \log(40)/(2 \times 0.01^2) \approx 18{,}445$ exemples pour assurer $r \leq 0.01$, soit environ le double de la prescription normale : toutes deux supposent la variance du pire cas $1/4$, mais la borne exponentielle de queue de Hoeffding vaut pour tout $n$ et reste plus prudente que le quantile normal exact).

<!--en:24b3b403-->
Simulons $10{,}000$ jeux de test indépendants pour des tailles $n \in [100, 10{,}000]$ et deux classifieurs (l'un avec $\epsilon = 0.17$ et l'autre avec $\epsilon = 0.01$), puis traçons le taux de couverture empirique des deux intervalles à $95\%$ :

<!--en:67475f41-->
Pour $\epsilon = 0.17$, l'intervalle normal par substitution maintient une couverture proche de $95\%$ à tout $n$ ; pour $\epsilon = 0.01$ et un petit $n$, sa couverture chute vers $\sim 63\%$ en raison des jeux de test sans erreur, tandis que l'intervalle prudent de Hoeffding dépasse partout $95\%$ de couverture.

<!--en:1494224d-->
## Réutilisation du jeu de test

<!--en:dfe8084b-->
### Sélection parmi de nombreux classifieurs

<!--en:ac3fb4b5-->
Que se passe-t-il lorsque nous évaluons $k$ classifieurs candidats fixes $f_1, \ldots, f_k$ sur le *même* jeu de test $\mathcal{D}$ et publions le vainqueur ? Même si les $k$ candidats ont tous été figés avant le tirage de $\mathcal{D}$, retenir le meilleur score sélectionne opportunément celui qui a eu le plus de chance sur $\mathcal{D}$. En appliquant la *borne de l'union* (la probabilité qu'au moins un parmi $k$ événements défavorables survienne est majorée par la somme de leurs probabilités individuelles) à l':eqref:`eq_generalization-classification-hoeffding`, il vient

<!--en:16125953-->
Égaler le membre de droite à $\delta$ montre qu'une garantie simultanée de niveau $1 - \delta$ sur l'ensemble des $k$ modèles élargit le rayon de confiance à $\sqrt{\log(2k/\delta)/(2n)}$. Remarquez la croissance modérée en $\sqrt{\log k}$ : comparer $k = 1{,}000$ modèles fixes n'accroît le rayon que d'un facteur logarithmique ; pourtant, sur $n = 1{,}000$ étiquettes de test tirées à pile ou face et évaluées par $k = 10{,}000$ prédicteurs tirant eux aussi purement à pile ou face (chacun ayant une exactitude réelle de $0.50$), l'exactitude en test du prédicteur le plus chanceux grimpe régulièrement le long de $0.5 + \sqrt{\log(k)/(2n)}$ jusqu'à atteindre $\sim 0.56$ :

<!--en:80071a3e-->
### Surapprentissage adaptatif

<!--en:cd305990-->
Le biais de sélection devient autrement plus redoutable lorsque les nouveaux candidats sont choisis de façon *adaptative* au vu des scores de test précédents :cite:`Dwork.Feldman.Hardt.ea.2015`. Dès que le retour du jeu de test oriente la conception du modèle, les classifieurs ne sont plus indépendants de $\mathcal{D}$ et la borne de l'union de l':eqref:`eq_generalization-classification-union` s'effondre complètement. Conformément à l'expérience proposée par :citet:`Blum.Hardt.2015`, observons ce qui se produit si nous prenons simplement les $1{,}000$ premiers prédicteurs aléatoires à pile ou face ci-dessus, ne conservons que ceux ayant obtenu par chance un score strictement supérieur à $0.50$ sur le jeu de test, et prenons leur vote majoritaire sur chaque exemple de test :

<!--en:b29a84a8-->
Sans jamais consulter la moindre étiquette individuelle de test, à l'aide de seulement $1{,}000$ requêtes scalaires d'exactitude, le vote majoritaire de purs tireurs à pile ou face bondit à $\sim 70\%$ d'exactitude sur le jeu de test tout en plafonnant à $50\%$ en population sur n'importe quelles nouvelles données. (De fait, $O(n)$ requêtes suffisent à reconstruire l'intégralité des étiquettes de test ; voir l'exercice :exref:`ex_generalization-classification-leaking-test-set`.) C'est la raison pour laquelle le réglage des hyperparamètres et l'exploration architecturale doivent impérativement s'effectuer sur une partition de validation (exercice :exref:`ex_generalization-classification-validation-split`), le jeu de test étant réservé à une unique évaluation finale.

<!--en:a894358c-->
Quels dégâts une décennie de réutilisation a-t-elle infligés aux bancs d'essai standards ? Quand :citet:`Recht.Roelofs.Schmidt.ea.2019` ont constitué de nouveaux jeux de test pour CIFAR-10 et ImageNet, les exactitudes ont reculé de $3$ à $15$ points, mais le classement relatif des modèles n'a pratiquement pas bougé. Le scénario du pire illustré plus haut est mathématiquement possible, mais la pratique courante de développement avait bien moins surappris ces jeux de test que ne l'autorise la théorie. La baisse elle-même s'explique plutôt par une légère évolution de la distribution des données, objet de la :numref:`sec_environment-and-distribution-shift`.

<!--en:ac5d0d9e-->
## Théorie de l'apprentissage statistique

<!--en:f8c39c74-->
### Convergence uniforme

<!--en:10f0f195-->
Comment garantir *a priori* qu'un classifieur $f_{\mathcal{S}}$ sélectionné au sein d'une classe d'hypothèses $\mathcal{F}$ en minimisant l'erreur d'entraînement $\epsilon_{\mathcal{S}}(f)$ sur un jeu d'entraînement $\mathcal{S}$ de taille $n$ généralisera bien à la population ? Comme l'algorithme choisit $f_{\mathcal{S}} \in \mathcal{F}$ après avoir inspecté $\mathcal{S}$, nous avons besoin que l'erreur d'entraînement demeure proche de l'erreur en population *simultanément pour tout $f \in \mathcal{F}$* (propriété de *convergence uniforme*). Si $\mathcal{F}$ est finie ($|\mathcal{F}| < \infty$), appliquer la borne de l'union de l':eqref:`eq_generalization-classification-union` aux $k = |\mathcal{F}|$ hypothèses sur $\mathcal{S}$ donne, avec probabilité au moins $1 - \delta$,

<!--en:6fc7ac3c-->
### La dimension VC et la borne VC

<!--en:c98e15eb-->
Pour des familles à paramètres continus telles que les demi-espaces linéaires $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ sur $\mathbb{R}^d$, on a $|\mathcal{F}| = \infty$, ce qui rend triviale l':eqref:`eq_generalization-classification-finite`. :citet:`Vapnik.Chervonenkis.1971` ont toutefois observé que, sur tout ensemble fini de $n$ points, deux classifieurs produisant exactement le même étiquetage binaire $\pm 1$ sont indiscernables sur $\mathcal{S}$. On dit que $\mathcal{F}$ *pulvérise* (shatters) un ensemble de $m$ points si les fonctions de $\mathcal{F}$ peuvent réaliser l'ensemble des $2^m$ étiquetages binaires possibles de ces $m$ points. La *dimension de Vapnik–Chervonenkis (VC)* $v = \mathrm{VC}(\mathcal{F})$ est le cardinal du plus grand ensemble de points que $\mathcal{F}$ puisse pulvériser :

<!--en:05281bbc-->
- **Les droites du plan ($\mathbb{R}^2$) ont une dimension VC égale à $3$ (:numref:`fig_mdl-clf-shattering`) :** trois points non alignés quelconques peuvent être pulvérisés des $2^3 = 8$ façons possibles par une droite, tandis qu'aucun ensemble de quatre points de $\mathbb{R}^2$ ne peut jamais être pulvérisé (séparer les sommets opposés d'un quadrilatère convexe impliquerait de croiser ses diagonales, et un demi-plan contenant les trois sommets d'un triangle contient automatiquement tout point situé à l'intérieur).

<!--en:1e20371c-->
- **Les demi-espaces linéaires de $\mathbb{R}^d$ ont pour dimension VC $d + 1$ (exercice :exref:`ex_generalization-classification-linear-vc`) :** ils pulvérisent l'origine et les $d$ vecteurs de la base canonique, et d'après le théorème de Radon aucun ensemble de $d + 2$ points de $\mathbb{R}^d$ ne peut être pulvérisé.

<!--en:92f4365d-->
- **Les mémoriseurs par table de correspondance non contraints vérifient $v = \infty$ :** ils pulvérisent tout ensemble fini de points distincts.

<!--en:0afc182b-->
![Les droites de $\mathbb{R}^2$ pulvérisent trois points non alignés (à gauche, les $2^3 = 8$ étiquetages) mais ne peuvent pulvériser aucun quadruplet de points (au centre et à droite).](../img/mdl-clf-shattering.svg)

<!--en:28f11a0e-->
D'après le *lemme de Sauer*, dès que $n \geq v$, le nombre d'étiquetages distincts qu'une classe de dimension VC égale à $v$ peut induire sur $n$ points ne croît que polynomialement, étant majoré par $(en/v)^v$ au lieu de $2^n$. En appliquant par symétrisation une borne de l'union sur ces étiquetages (:numref:`sec_mdl-generalization-bounds`), on obtient la *borne VC* : pour une constante absolue $c$, avec probabilité au moins $1 - \delta$ sur le tirage du jeu d'entraînement $\mathcal{S}$,

<!--en:f34cb051-->
Ce théorème résout notre énigme conceptuelle : comme les classifieurs linéaires de $\mathbb{R}^d$ possèdent une dimension VC finie $v = d + 1$, abaisser l'erreur d'entraînement lorsque $n \gg d$ garantit une faible erreur en population sous *n'importe quelle* loi $P$, tandis qu'un mémoriseur de dimension VC infinie ne bénéficie d'aucune borne. Dans le même temps, comme les bornes de convergence uniforme du pire cas doivent valoir même face à des distributions antagonistes, l':eqref:`eq_generalization-classification-vc` demeure numériquement lâche sur les images naturelles (pour un seul demi-espace un-contre-tous, $\sqrt{785 / 60{,}000} \approx 0.11$ avant même la constante $c$, et la capacité conjointe des dix classes est plus élevée encore, face à un écart empirique entraînement-test de $0.01$ sur Fashion-MNIST) et devient triviale ($v \geq n$) pour les réseaux de neurones profonds surparamétrés capables de mémoriser des étiquettes aléatoires :cite:`zhang2021understanding`. Nous reviendrons sur ce paradoxe dans la :numref:`sec_generalization_deep`, tout en nous appuyant sur des jeux de test mis de côté pour obtenir des mesures empiriques précises.

<!--en:30ac03ff-->
## Résumé

<!--en:21da077a-->
Sur un jeu de test intact de $n$ exemples, l'erreur empirique $\epsilon_{\mathcal{D}}(f)$ d'un classifieur fixé présente une erreur type $\sqrt{\epsilon(1-\epsilon)/n} \leq 0.5/\sqrt{n}$, de sorte que déterminer l'exactitude à un point de pourcentage près au niveau de confiance $95\%$ requiert environ $10{,}000$ exemples de test sous l'approximation normale ou $18{,}500$ selon la borne à échantillon fini de Hoeffding. Réutiliser le même jeu de test pour départager $k$ modèles fixes élargit lentement cette incertitude en $\sqrt{\log(2k/\delta)/(2n)}$, tandis qu'une conception adaptative guidée par les scores de test antérieurs peut surapprendre un jeu de test en bien moins de requêtes. Pour borner la généralisation à partir de la seule erreur d'entraînement, la théorie de l'apprentissage statistique mesure la capacité d'une classe d'hypothèses par sa dimension VC $v$, cardinal maximal d'un ensemble de points qu'elle peut pulvériser ($v = d + 1$ pour les demi-espaces linéaires de $\mathbb{R}^d$), fournissant une borne uniforme en $O(\sqrt{v/n})$ qui explique pourquoi les modèles linéaires ne peuvent mémoriser de grands jeux de données tout en restant triviale pour les réseaux profonds surparamétrés.

<!--en:2294243a-->
## Exercices

<!--en:81b67333-->
1. **Deux modèles sur un même jeu de test.** Un article rapporte que le modèle A atteint 91,2 % et le modèle B 91,6 % sur un jeu de test de 10 000 images.
    1. Calculez l'erreur type de chaque exactitude ainsi que le rayon à 95 % de l'approximation normale. Cet écart de 0,4 point est-il significatif si les deux modèles ont été évalués sur deux jeux de test indépendants de cette taille ?
    1. En réalité, les deux modèles ont été évalués sur les mêmes 10 000 images. Expliquez pourquoi la question porte désormais uniquement sur les images où les deux modèles sont en désaccord, et décrivez comment vous trancheriez si l'article indiquait, pour chaque image de test, quels modèles l'ont bien classée.
    1. Quelle taille devrait avoir un jeu de test pour qu'un écart de 0,4 point entre deux modèles évalués indépendamment sorte du rayon de confiance ?

<!--en:92a83d64-->
1. **Aucune erreur sur le jeu de test.** Un classifieur ne commet aucune erreur sur un jeu de test de $n$ exemples.
    1. Indiquez l'intervalle fourni par l'approximation normale en remplaçant $\epsilon(f)$ par $\epsilon_\mathcal{D}(f)$, ainsi que l'intervalle de Hoeffding.
    1. Montrez qu'un classifieur d'erreur en population $\epsilon$ ne commet aucune erreur sur $n$ exemples de test indépendants avec probabilité $(1 - \epsilon)^n \leq e^{-n\epsilon}$. Déduisez-en que si $\epsilon \geq 3/n$, un jeu de test sans erreur survient avec une probabilité inférieure à 0,05 (la « règle de trois »).
    1. Comparez $3/n$ au rayon de Hoeffding pour $n = 100$ et $n = 10{,}000$, et expliquez la différence observée.

<!--en:004bc261-->
1. **Fuite d'un jeu de test.** Un tiers détient un jeu de test $\mathcal{D}$ de $n$ exemples à étiquettes binaires et n'en publie que les entrées. Vous pouvez soumettre n'importe quel modèle $f$, sans restriction sur la classe de modèles, et ne recevez en retour que son erreur de test $\epsilon_\mathcal{D}(f)$.
    1. Proposez une stratégie permettant de reconstituer chaque étiquette de test, et par suite un modèle d'erreur de test égale à $0$ quelle que soit son erreur en population, puis comptez le nombre de soumissions qu'elle utilise.
    1. Chaque réponse $\epsilon_\mathcal{D}(f)$ prend l'une des $n+1$ valeurs possibles. Déduisez-en une borne inférieure sur le nombre de soumissions nécessaire à toute stratégie pour distinguer l'ensemble des $2^n$ étiquetages.
   :exlabel:`ex_generalization-classification-leaking-test-set`

<!--en:a64688b0-->
1. [code] **Une partition de validation pour Fashion-MNIST.** Dans le cours, la sélection des modèles s'appuyait sur les 10 000 images de test. Mettez plutôt de côté 10 000 des 60 000 images d'entraînement en guise de partition de validation, et entraînez la régression softmax sur les 50 000 images restantes.
    1. Choisissez le taux d'apprentissage parmi $\{0.01, 0.03, 0.1, 0.3, 1\}$ selon son exactitude sur la partition de validation.
    1. Évaluez une unique fois le modèle retenu sur les images de test, et comparez son exactitude en test à son exactitude en validation. L'écart observé se situe-t-il dans le rayon de l'intervalle à 95 % pour 10 000 exemples ?
    1. Expliquez pourquoi l'exactitude en test, mesurée une seule fois après la sélection, constitue un estimateur sans biais pour le modèle retenu, contrairement à la meilleure exactitude de validation.
   :exlabel:`ex_generalization-classification-validation-split`

<!--en:e5b9e697-->
1. **Dimension VC des classifieurs linéaires.** ● Considérez les classifieurs linéaires $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top \mathbf{x} + b)$ sur $\mathbb{R}^d$.
    1. Montrez qu'ils pulvérisent les $d+1$ points $\mathbf{0}, \mathbf{e}_1, \ldots, \mathbf{e}_d$. Étant donné des étiquettes arbitraires $y_0, y_1, \ldots, y_d \in \{\pm 1\}$, construisez $b$ et $\mathbf{w}$ qui les réalisent. Indication : $f(\mathbf{0})$ ne dépend que de $b$ ; choisissez donc $b$ en premier.
    1. Soient $\mathbf{x}_1, \ldots, \mathbf{x}_{d+2} \in \mathbb{R}^d$. Montrez que les $d + 2$ vecteurs $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$, obtenus en adjoignant un 1 à chaque $\mathbf{x}_i$, sont linéairement dépendants, de sorte que $\sum_i a_i [\mathbf{x}_i, 1] = \mathbf{0}$ pour des scalaires $a_i$ non tous nuls. Notons $I$ l'ensemble des indices tels que $a_i > 0$ et $J$ ceux tels que $a_i < 0$. Montrez qu'aucun des deux ensembles n'est vide et qu'aucun classifieur linéaire n'attribue $+1$ aux points de $I$ et $-1$ à ceux de $J$. Indication : évaluez $\sum_i a_i (\mathbf{w}^\top \mathbf{x}_i + b)$ de deux façons.
    1. Concluez que la dimension VC vaut $d + 1$, et montrez que les enveloppes convexes de $\{\mathbf{x}_i : i \in I\}$ et de $\{\mathbf{x}_j : j \in J\}$ s'intersectent.
   :exlabel:`ex_generalization-classification-linear-vc`

<!--en:c95a590c-->
1. **Dimension VC des polynômes.** Quelle est la dimension VC de la classe des classifieurs $f(x) = \operatorname{sign}(p(x))$ où $p$ décrit les polynômes de degré au plus cinq en $x \in \mathbb{R}$ ? Qu'en est-il pour $\mathbf{x} \in \mathbb{R}^d$ ? Indication : un tel classifieur est un classifieur linéaire sur les monômes en $\mathbf{x}$. Précisez ensuite ce que prédit la borne VC quant à l'erreur d'entraînement d'un classifieur polynomial de degré cinq sur Fashion-MNIST, et pourquoi personne n'en entraîne en pratique.

<!--en:a5698e8c-->
[Discussions](https://d2l.discourse.group/t/6829)

<!--en:f9b96ebe-->
Généralisation en classification : barres d'erreur, réutilisation du test et théorie VC<br>**erreur empirique et en population · intervalles TCL et de Hoeffding · borne de l'union · surapprentissage adaptatif · pulvérisation et dimension VC**

<!--en:f58e5766-->
::: {.slide title="Deux obstacles entre l'exactitude mesurée et la vraie exactitude"}

<!--en:cf19954c-->
[Pourquoi la généralisation exige une théorie quantitative]{.kicker}

<!--en:855e2278-->
Le classifieur Fashion-MNIST a obtenu $\sim 83\%$ sur $10{,}000$ images de validation et $\sim 84\%$ sur $60{,}000$ images d'entraînement. Jusqu'où peut-on se fier à ces chiffres sur de futurs vêtements ?

<!--en:526f9544-->
- **Incertitude à échantillon fini et réutilisation du test :** même un jeu de test intact de $n = 10{,}000$ images comporte des barres d'erreur statistiques, et interroger cette partition à répétition pour sélectionner des modèles érode ces garanties.

<!--en:c9bc5577-->
- **Mémorisation face à l'apprentissage :** un mémoriseur par table de correspondance atteint $100\%$ d'exactitude en entraînement ($0\%$ d'erreur) tout en devinant au hasard sur de nouvelles images. Pourquoi une faible erreur d'entraînement certifie-t-elle un modèle *linéaire* alors que l'erreur nulle d'un mémoriseur ne certifie rien ?

<!--en:139e5e2a-->
::: {.slide title="Erreur empirique et erreur en population d'un classifieur fixé"}

<!--en:41523816-->
[L'erreur de test comme moyenne binomiale]{.kicker}

<!--en:4b317773-->
Fixer un unique classifieur $f$ **avant** de tirer un jeu de test i.i.d. $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim P(X, Y)$ :

<!--en:b8b8637e-->
- **Moyenne de Bernoulli sans biais :** chaque indicatrice est une épreuve indépendante de $\mathrm{Bernoulli}(\epsilon(f))$ vérifiant $\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$ et d'erreur type :
  $$\mathrm{SE}\big(\epsilon_{\mathcal{D}}(f)\big) = \sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}} \le \frac{0.5}{\sqrt{n}}$$

<!--en:f2557567-->
- **Repère pratique ($\epsilon \approx 0.17, n = 10\text{k}$) :** $\mathrm{SE} \approx 0.38\%$ ; la diviser par deux exige $4\times$ plus de données de test.

<!--en:86d1d0d4-->
::: {.slide title="Intervalles asymptotiques à 95 % par le théorème central limite"}

<!--en:63957883-->
[Ce que mesurent n = 10 000 exemples de test]{.kicker}

<!--en:d2ce999e-->
D'après le théorème central limite, $\epsilon_{\mathcal{D}}(f)$ se situe à moins de $1.96$ erreur type de $\epsilon(f)$ avec probabilité $\approx 0.95$ :

<!--en:a729746a-->
- **Rayon sur Fashion-MNIST ($\epsilon = 0.17, n = 10\text{k}$) :** $r_{\text{normal}} = 1.96 \times 0.0038 \approx \pm 0.7\%$.

<!--en:952fbd7f-->
- **Interprétation de $n = 10{,}000$ :** un rayon dans le pire cas ($\epsilon = 1/2$) $\le \pm 1\%$ requiert $n \ge (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ images de test ; les jeux de test de $10{,}000$ images de MNIST, Fashion-MNIST et CIFAR-10 fixent donc l'exactitude à environ un point près.

<!--en:6a035b84-->
::: {.slide title="Garanties à échantillon fini par l'inégalité de Hoeffding"}

<!--en:65acd850-->
[Concentration indépendante de la loi]{.kicker}

<!--en:b0400748-->
Lorsque $\epsilon_{\mathcal{D}}(f) = 0$ sur un petit jeu de test, le rayon normal par substitution s'effondre à $0$. L'**inégalité de Hoeffding** fournit une borne exacte à échantillon fini pour tous $n$ et $\epsilon(f) \in [0, 1]$ :

<!--en:18299ba2-->
- **Rayon de confiance exact de niveau $(1 - \delta)$ :**
  $$r_{\text{Hoeffding}} = \sqrt{\frac{\log(2/\delta)}{2n}}$$

<!--en:fe60825b-->
- **Prix d'une garantie à échantillon fini :** à $95\%$ de confiance ($\delta = 0.05$) et $r \le 0.01$, Hoeffding exige $n \ge 18{,}445$ ($\approx 2\times$ la taille normale $9{,}604$ ; toutes deux supposent la variance $1/4$, mais la borne exponentielle de queue est plus prudente que le quantile normal).

<!--en:0ba3bbef-->
::: {.slide title="Couverture empirique : intervalles normaux face à Hoeffding"}

<!--en:85cf3902-->
[Simulation de Monte-Carlo selon la taille du jeu de test]{.kicker}

<!--en:9aa86c3a-->
Simuler $10{,}000$ jeux de test indépendants pour chaque taille $n \in [100, 10{,}000]$ en $\epsilon = 0.17$ et $\epsilon = 0.01$ permet de comparer la couverture effective des intervalles à $95\%$ :

<!--en:40aea809-->
- **Erreur modérée ($\epsilon = 0.17$, bleu) :** l'intervalle normal par substitution (trait plein) reste proche de $95\%$ de couverture à tout $n$, tandis que Hoeffding (tirets) est conservateur (couverture supérieure à $99.9\%$).

<!--en:9af34a50-->
- **Erreur proche de zéro ($\epsilon = 0.01$, orange) :** pour $n \le 200$, $\sim 13\%\text{--}37\%$ des jeux de test n'observent aucune erreur ($\epsilon_{\mathcal{D}} = 0$), faisant chuter la couverture de l'intervalle normal par substitution jusqu'à $\sim 63\%$.

<!--en:52ec2579-->
- **Hoeffding reste valide partout :** demeure systématiquement au-dessus de la droite pointillée $0.95$.

<!--en:8c575b0b-->
::: {.slide title="Comparer k classifieurs fixes : la borne de l'union"}

<!--en:0f8b499a-->
[Biais de sélection sur un jeu de test partagé]{.kicker}

<!--en:1db6ed10-->
Évaluer $k$ modèles fixes $f_1, \ldots, f_k$ sur le *même* jeu de test $\mathcal{D}$ multiplie au plus par $k$ la probabilité d'échec (**borne de l'union** de Boole) :

<!--en:f3ceab64-->
Égaler le membre de droite à $\delta$ fournit le rayon de confiance simultané :

<!--en:5c827fce-->
- **Croissance modérée en $\sqrt{\log k}$ :** pour $n = 10{,}000, \delta = 0.05$, le rayon croît doucement de $1.36\%$ ($k = 1$) à $2.30\%$ ($k = 10^3$) et $2.96\%$ ($k = 10^6$).

<!--en:22651b46-->
::: {.slide title="Comment le biais de sélection gonfle le meilleur de k tireurs aléatoires"}

<!--en:ad84eaa1-->
[Sélection opportuniste du modèle le plus chanceux]{.kicker}

<!--en:14cadb7c-->
Même lorsque les $k$ modèles sont tous fixés avant d'inspecter $\mathcal{D}$, rapporter $\max_{1 \le j \le k} \text{acc}_{\mathcal{D}}(f_j)$ retient le tirage le plus chanceux :

<!--en:00596e8b-->
- **Expérience ($n = 1{,}000$ étiquettes, $k = 10{,}000$ prédicteurs aléatoires) :** chaque classifieur tire à pile ou face avec une pièce équilibrée indépendante (vraie exactitude en population $= 0.50$).

<!--en:097e731a-->
- **Inflation logarithmique :** le meilleur score de test parmi les $k$ premiers prédicteurs aléatoires grimpe régulièrement le long de $0.5 + \sqrt{\frac{\log k}{2n}}$, atteignant **$\approx 0.56$** en $k = 10{,}000$ sans aucun signal appris.

<!--en:2cfadfe8-->
::: {.slide title="Le surapprentissage adaptatif brise la borne de l'union"}

<!--en:d3c98ad0-->
[Quand les scores de test passés guident les nouveaux modèles]{.kicker}

<!--en:288dfc5c-->
Lorsque les ingénieurs exploitent les retours du jeu de test pour concevoir le modèle suivant (par *réutilisation adaptative*), le surapprentissage brise la borne en $\sqrt{\log k}$ :

<!--en:5c87aca6-->
- **De $50\%$ à $\sim 70\%$ en $1{,}000$ requêtes :** le vote majoritaire des tireurs à pile ou face ayant obtenu $> 0.50$ sur le jeu de test atteint **$\sim 70\%$ d'exactitude en test** tout en restant à $50\%$ sur de nouvelles données.

<!--en:e683c45c-->
- **Discipline de découpage en trois jeux :** entraîner sur `train`, sélectionner sur `val`, et ne consulter `test` **qu'une seule fois**.

<!--en:31371f15-->
::: {.slide title="Convergence uniforme sur une classe d'hypothèses"}

<!--en:4f546895-->
[Théorie de l'apprentissage statistique]{.kicker}

<!--en:d1b8d511-->
Comme le modèle entraîné $f_{\mathcal{S}} \in \mathcal{F}$ dépend du jeu d'entraînement $\mathcal{S}$, certifier $\epsilon(f_{\mathcal{S}})$ impose de borner simultanément l'écart du pire cas sur *toutes* les fonctions $f \in \mathcal{F}$ (**convergence uniforme**) :

<!--en:2534a8c8-->
- **Classes d'hypothèses finies ($|\mathcal{F}| < \infty$) :** par la borne de l'union sur $k = |\mathcal{F}|$, avec probabilité $\ge 1 - \delta$ pour tout $f \in \mathcal{F}$ :
  $$\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + \sqrt{\frac{\log(2|\mathcal{F}|/\delta)}{2n}}$$

<!--en:411af2f0-->
::: {.slide title="Des classes infinies de fonctions aux étiquetages finis"}

<!--en:c0868215-->
[Pourquoi les mémoriseurs échouent et les modèles linéaires généralisent]{.kicker}

<!--en:f0fc2a88-->
Que faire lorsque $|\mathcal{F}| = \infty$, comme pour les demi-espaces linéaires continus $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ sur $\mathbb{R}^d$ ?

<!--en:e164f8eb-->
- **Nombre fini de dichotomies sur $n$ points :** sur $n$ points quelconques $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}$, il existe au plus $2^n$ étiquetages binaires $\pm 1$ (Vapnik et Chervonenkis, 1971).

<!--en:769d64d2-->
- **Pulvérisation et dimension VC :** $\mathcal{F}$ **pulvérise** $m$ points si elle réalise l'ensemble des $2^m$ étiquetages binaires sur ces points ; la **dimension VC** $v = \mathrm{VC}(\mathcal{F})$ est le plus grand entier $m$ que $\mathcal{F}$ puisse pulvériser ($v = \infty$ pour des mémoriseurs non contraints).

<!--en:9d0a6625-->
::: {.slide title="Pulvérisation dans le plan : les droites ont une dimension VC égale à 3"}

<!--en:0899425e-->
[Intuition géométrique de la dimension VC]{.kicker}

<!--en:efcd8496-->
Soient les demi-plans linéaires orientés $f(\mathbf{x}) = \operatorname{sign}(w_1 x_1 + w_2 x_2 + b)$ dans $\mathbb{R}^2$ :

<!--en:96638d54-->
- **$\mathrm{VC} \ge 3$ (à gauche) :** tout triplet de $3$ points non alignés de $\mathbb{R}^2$ peut être séparé des $2^3 = 8$ façons possibles par une droite.

<!--en:96f2fe70-->
- **$\mathrm{VC} < 4$ (au centre et à droite) :** *aucun* ensemble de $4$ points de $\mathbb{R}^2$ ne peut être pulvérisé. Si les $4$ points forment un quadrilatère convexe (au centre), une droite ne peut séparer les sommets diagonalement opposés (`+` face à `-`) ; si un point se trouve à l'intérieur du triangle formé par les trois autres (à droite), tout demi-plan contenant les trois sommets contient aussi le point intérieur. D'où $\mathrm{VC} = 3$.

<!--en:3e944268-->
::: {.slide title="Dimension VC des classifieurs linéaires en dimension d"}

<!--en:0e00b297-->
[Mesurer la capacité sans compter aveuglément les paramètres]{.kicker}

<!--en:8dab4b63-->
Dans $\mathbb{R}^d$, les demi-espaces linéaires $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ ont pour dimension VC exacte :

<!--en:27298152-->
- **Borne inférieure ($v \ge d + 1$) :** l'origine $\mathbf{0}$ et les $d$ vecteurs de la base canonique $\mathbf{e}_1, \ldots, \mathbf{e}_d$ sont pulvérisés indépendamment.

<!--en:f6458173-->
- **Borne supérieure ($v \le d + 1$, théorème de Radon) :** $d + 2$ points relevés quelconques $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$ sont linéairement dépendants et se partagent en deux sous-ensembles dont les enveloppes convexes s'intersectent, rendant toute séparation par hyperplan impossible.

<!--en:60dfb2eb-->
- **Dimension VC $\neq$ nombre de paramètres :** $f_\omega(x) = \operatorname{sign}(\sin(\omega x))$ ne compte que $1$ seul paramètre mais vérifie $v = \infty$.

<!--en:40cd4c21-->
::: {.slide title="Lemme de Sauer et borne de généralisation VC"}

<!--en:5b4a6d22-->
[Croissance polynomiale des dichotomies]{.kicker}

<!--en:88c0594a-->
Pourquoi une dimension VC finie $v < \infty$ garantit-elle la convergence uniforme ?

<!--en:a0bc6be6-->
- **Lemme de Sauer–Shelah :** dès que $n \ge v$, le nombre d'étiquetages binaires distincts que $\mathcal{F}$ peut induire sur $n$ points *quelconques* est majoré par $\sum_{i=0}^v \binom{n}{i} \le (en/v)^v = O(n^v)$ au lieu de $2^n$.

<!--en:e05cb2f2-->
- **Borne de généralisation VC :** avec probabilité $\ge 1 - \delta$, simultanément pour **tout** $f \in \mathcal{F}$ :
  $$\epsilon(f) \;\le\; \epsilon_{\mathcal{S}}(f) + c\sqrt{\frac{v + \log(1/\delta)}{n}}$$

<!--en:0123cd33-->
::: {.slide title="Forces et limites de la théorie VC en apprentissage profond"}

<!--en:0d5e7de8-->
[Bornes universelles lâches face à l'évaluation sur jeu de test]{.kicker}

<!--en:4466992c-->
Que révèle la borne VC sur Fashion-MNIST, ainsi que sur les réseaux profonds ?

<!--en:0b9cc0d1-->
- **Pourquoi les modèles linéaires ne peuvent pas mémoriser ($n \gg d$) :** pour un demi-espace avec $d = 784, v = 785, n = 60{,}000$, $\sqrt{v/n} \approx 0.114$ borne l'écart sous *toute* distribution, à la constante $c$ près (l'écart observé est encore plus resserré, $\sim 0.01$).

<!--en:f1d76ac9-->
- **Vacuité pour les réseaux profonds :** les réseaux surparamétrés peuvent ajuster des étiquettes aléatoires sur $n$ points ($v \ge n, \sqrt{v/n} \ge 1$) ; en apprentissage profond, les garanties fines s'obtiennent donc **après l'entraînement** sur un jeu de test mis de côté et intact ($\pm 0.7\%$ en $n = 10{,}000$).

<!--en:9b37182e-->
::: {.slide title="Vérification des acquis : taille d'échantillon, zéro erreur et théorie VC"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:b86a3cbe-->
Vérifier la maîtrise des statistiques sur jeu de test et de la théorie VC à travers trois exercices :

<!--en:f5a9eb3d-->
1. **Diviser par deux le rayon de confiance :** combien d'exemples de test $n$ faut-il réunir pour garantir un rayon de confiance à $95\%$ d'au plus $\pm 0.5$ point de pourcentage ($t = 0.005$) dans le pire cas ($\epsilon = 1/2$), selon l'approximation normale et selon l'inégalité de Hoeffding ?

<!--en:2c94a961-->
2. **La « règle de trois » en cas de zéro erreur de test (exercice 2) :** si un classifieur commet **$0$ erreur** sur un jeu de test de $n = 100$ exemples, pourquoi l'intervalle normal par substitution $0 \pm 0$ est-il trompeur, et pour quelle erreur en population $\epsilon$ a-t-on $(1 - \epsilon)^n \le e^{-n\epsilon} \le 0.05$ ?

<!--en:26cba7c6-->
3. **Frontières de décision quadratiques :** quelle est la dimension VC des classifieurs quadratiques $f(\mathbf{x}) = \operatorname{sign}(w_0 + w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_1 x_2 + w_5 x_2^2)$ dans le plan $\mathbb{R}^2$ ?

<!--en:dedf2694-->
**Réponses :** **(1)** Diviser le rayon par deux de $0.01$ à $0.005$ multiplie $n$ par $4$ : l'approximation normale exige $(1.96 \times 0.5 / 0.005)^2 = 38{,}416$ exemples ; Hoeffding exige $\log(40)/(2 \times 0.005^2) \approx 73{,}778$. **(2)** Avec $0$ erreur observée, la variance empirique s'annule ; résoudre $e^{-n\epsilon} \le 0.05$ $\iff$ $\epsilon \ge \frac{\log 20}{n} \approx \frac{3}{n}$ fournit la **règle de trois $[0,\; 3/n]$** ($[0, 3\%]$ pour $n = 100$, bien plus fine que la borne de Hoeffding en $O(1/\sqrt{n})$ égale à $\approx 13.6\%$). **(3)** Il s'agit d'un demi-espace linéaire associé à l'application de caractéristiques relevée de dimension $5$, $\phi(x_1, x_2) = (x_1, x_2, x_1^2, x_1 x_2, x_2^2)$, munie du biais $w_0$, d'où $\mathrm{VC} = 5 + 1 = 6$.

<!--en:f546fe7a-->
::: {.slide title="Résumé : garanties de généralisation en classification"}

<!--en:27de615d-->
[Résumé de la section]{.kicker}

<!--en:5db3ac71-->
| Régime / Cadre | Borne d'erreur / Rayon (confiance $95\%$, $\delta = 0.05$) | Loi d'échelle et leçon pratique |

<!--en:6139ddee-->
| **Modèle unique fixé (TCL normal)** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le 1.96\sqrt{\epsilon(1-\epsilon)/n} \le 0.98/\sqrt{n}$ | $\pm 0.7\%$ sur Fashion-MNIST ($n = 10\text{k}$) ; $n \ge 9{,}604$ pour $\pm 1\%$ dans le pire cas |

<!--en:fdcdeefb-->
| **Modèle unique fixé (Hoeffding)** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le \sqrt{\log(2/\delta)/(2n)}$ | Exact pour tous $n, \epsilon \in [0, 1]$ ; $n \ge 18{,}445$ pour $\pm 1\%$ ($\approx 2\times$ le $n$ normal) |

<!--en:0df281e3-->
| **Meilleur de $k$ modèles fixes (Union)** | $\max_{1\le j\le k}\big|\epsilon_{\mathcal{D}}(f_j) - \epsilon(f_j)\big| \le \sqrt{\log(2k/\delta)/(2n)}$ | Croît lentement en $\sqrt{\log k}$ ; le meilleur de $10\text{k}$ tireurs équilibrés atteint $\approx 0.56$ |

<!--en:a82b325a-->
| **Réutilisation adaptative du test** | Brise la borne de l'union (surapprend en $O(n)$ requêtes) | Le vote majoritaire de $1\text{k}$ tireurs filtrés atteint $\sim 0.70$ ; régler uniquement sur validation |

<!--en:45886bd1-->
| **Classe d'hypothèses finie $\mathcal{F}$** | $\sup_{f\in\mathcal{F}}\big|\epsilon_{\mathcal{S}}(f) - \epsilon(f)\big| \le \sqrt{\log(2|\mathcal{F}|/\delta)/(2n)}$ | Convergence uniforme sur tout $f \in \mathcal{F}$, y compris le modèle entraîné $f_{\mathcal{S}}$ |

<!--en:9308bae3-->
| **Dimension VC $v = \mathrm{VC}(\mathcal{F})$** | $\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + c\sqrt{(v + \log(1/\delta))/n}$ | $v = d + 1$ pour les classifieurs linéaires dans $\mathbb{R}^d$ ; $v = \infty$ pour les mémoriseurs ; triviale sur réseaux profonds |
