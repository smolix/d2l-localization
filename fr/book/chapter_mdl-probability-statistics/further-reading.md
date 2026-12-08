<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:0f8c5028-->
La liste figurant à la fin de cette section rassemble des ouvrages et des cours qui accompagnent les notions enseignées dans ce chapitre. Tournons-nous d'abord vers ce que le chapitre laisse de côté. En suivant l'ordre du chapitre, chaque brève notice part d'une limite d'une méthode que nous avons étudiée et explique comment la littérature la dépasse. Deux de ces idées, la prédiction conforme et les suites de confiance, sont immédiatement utiles en pratique, car elles réparent les intervalles et les tests de la :numref:`sec_mdl-statistics` dans les conditions imparfaites des expériences réelles. D'autres, comme la dimension VC, présentent surtout un intérêt théorique, et certaines, telle la question de savoir si le bruit du gradient est véritablement à queue lourde, restent vivement débattues. Rien dans la suite du livre ne dépend de cette section : considérez-la donc comme une carte pour explorer plus loin.

<!--en:4e312377-->
## Modèles probabilistes

<!--en:f70877d7-->
Nous commençons par trois prolongements de notre étude des lois de probabilité : une classe subtile de lois qui se glisse entre le discret et le continu, les lois limites des moyennes de variance infinie et une singularité classique du softmax lorsque des options se ressemblent.

<!--en:3f2eee7e-->
### Lois sans atomes ni densité

<!--en:e9632933-->
Dans la :numref:`sec_mdl-random_variables`, nous avons noté qu'une variable aléatoire admettant une densité ne possède aucune masse ponctuelle (atome), et nous avons traité chaque loi comme discrète, continue à densité ou mélange des deux. De façon surprenante, la réciproque est fausse : l'absence d'atomes ne suffit pas à garantir l'existence d'une densité. Pour le voir, construisons un nombre aléatoire dans $[0, 1]$ en base $3$ en n'utilisant que les chiffres $0$ et $2$, chacun étant choisi indépendamment à pile ou face avec une pièce équilibrée. Sa fonction de répartition est continue partout, si bien qu'aucun point isolé ne porte une probabilité strictement positive, et pourtant toute sa masse repose sur l'ensemble de Cantor, dont la longueur totale est nulle. Aucune fonction de densité ne peut avoir une intégrale égale à $1$ sur un ensemble de longueur nulle.

<!--en:b67974c8-->
La *décomposition de Lebesgue* complète cette classification : toute distribution de probabilité sur la droite réelle est un mélange d'une partie discrète, d'une partie à densité et d'une partie *singulière continue* semblable à la loi de Cantor. Admettre une densité équivaut précisément à être *absolument continu* par rapport à la longueur, auquel cas le théorème de Radon-Nikodym fournit la densité. :citet:`Billingsley.1995` développe les probabilités sur ce socle de théorie de la mesure, où l'espérance devient une unique intégrale par rapport à la loi et où les sommes et intégrales de notre chapitre apparaissent simplement comme deux cas particuliers.

<!--en:b9156b2b-->
### Queues lourdes et lois stables

<!--en:995d4630-->
Comme le relève la :numref:`sec_mdl-random_variables`, la moyenne de tirages indépendants suivant une loi de Cauchy suit exactement la même loi de Cauchy, et l'exercice :exref:`ex_mdl-random-variables-heavy-tail-averages` montre que les moyennes de variables à queues en loi de puissance se stabilisent bien plus lentement qu'à la vitesse familière en $1/\sqrt{n}$. Si elles ne s'approchent pas d'une loi gaussienne, vers quoi convergent-elles ? Lorsque la queue $P(|X| > x)$ décroît comme $x^{-\alpha}$ avec $0 < \alpha < 2$, la variance est infinie, et les sommes convenablement centrées et normalisées par $n^{1/\alpha}$ plutôt que par $\sqrt{n}$ convergent vers une loi *$\alpha$-stable*. La loi de Cauchy est la loi stable symétrique associée à $\alpha = 1$, tandis que la loi gaussienne se situe à la frontière $\alpha = 2$. :citet:`Gnedenko.Kolmogorov.1954` développent la théorie classique de ces lois limites.

<!--en:4875a291-->
En apprentissage profond, les queues lourdes ont retenu l'attention tant pour le bruit des gradients de mini-lots, modélisé comme $\alpha$-stable par :citet:`Simsekli.Sagun.Gurbuzbalaban.2019`, que pour le spectre des valeurs propres des matrices de poids entraînées :cite:`Martin.Mahoney.2021`. Gardez toutefois un certain recul critique : toute affirmation empirique de ce type repose sur l'estimation de l'indice de queue $\alpha$, et ces estimations peuvent varier considérablement selon la distance à laquelle on observe la queue.

<!--en:e9f6ae4a-->
### Modèles de choix et alternatives non pertinentes

<!--en:2709f438-->
Dans la :numref:`subsec_mdl-softmax-origins`, nous avons établi le softmax en ajoutant un bruit de Gumbel indépendant au score de chaque option. Une conséquence de cette indépendance est que le rapport des cotes entre deux choix quelconques, $p_i / p_j = e^{z_i - z_j}$, ignore toutes les autres options proposées. Cette propriété tombe en défaut dès que deux options sont quasi identiques. Imaginons un navetteur qui partage équitablement ses trajets entre sa voiture et un bus rouge. Si la ville ajoute un bus bleu identique, ce navetteur devrait continuer à prendre sa voiture la moitié du temps et répartir l'autre moitié entre les deux bus. Sous un modèle softmax, en revanche, chacune des trois options reçoit une probabilité égale à $\tfrac{1}{3}$.

<!--en:c3d6b8c6-->
Autoriser une corrélation entre les bruits d'options similaires (comme dans un modèle logit emboîté, ou un modèle probit à bruit gaussien corrélé) maintient la probabilité de la voiture près de $\tfrac{1}{2}$, au prix de la perte de formules explicites pour les probabilités de choix. :citet:`McFadden.1974` a établi le modèle logit à partir du bruit de Gumbel et a mis en évidence cette restriction, connue sous le nom d'*indépendance des alternatives non pertinentes* de Luce, comme sa principale limite de modélisation.

<!--en:89afc9a1-->
## Estimation et tests

<!--en:e1cc6019-->
Les intervalles de confiance et les tests d'hypothèses de la :numref:`sec_mdl-statistics` s'appuyaient sur trois commodités : une approximation gaussienne, un modèle connu pour les erreurs ou une taille d'échantillon fixée avant d'observer les données. Les trois sujets ci-dessous montrent chacun ce qu'il advient lorsque nous renonçons à l'une de ces béquilles.

<!--en:5d8f1379-->
### De meilleurs intervalles bootstrap

<!--en:0649f53c-->
Le rééchantillonnage bootstrap par quantiles simple de la :numref:`sec_mdl-statistics` hérite de tout biais ou de toute asymétrie des estimations rééchantillonnées, de sorte que, sur de petits échantillons ou des statistiques asymétriques, son taux de couverture effectif peut rester nettement en deçà de son niveau nominal. Deux raffinements corrigent l'essentiel de cet écart. Le bootstrap *studentisé* rééchantillonne le pivot auto-normalisé $(\hat\theta^* - \hat\theta)/\widehat{\textrm{se}}^*$ plutôt que $\hat\theta^*$ lui-même, tandis que l'intervalle *BCa* (bias-corrected and accelerated), corrigé du biais et accéléré, décale les seuils de quantiles pour tenir compte à la fois du biais et de la manière dont l'erreur type varie avec $\theta$. Pour les intervalles unilatéraux, ces deux raffinements ramènent l'erreur de couverture d'un ordre en $1/\sqrt{n}$ à un ordre en $1/n$ :cite:`Hall.1992`. Vous en avez rarement besoin pour rapporter une exactitude sur des milliers d'exemples de test, mais ils portent immédiatement leurs fruits sur de petits jeux d'évaluation ou des rapports de taux d'erreur. :citet:`DiCiccio.Efron.1996` proposent une synthèse claire de ces méthodes.

<!--en:21c854e6-->
### Prédiction conforme

<!--en:3d46456b-->
Un réseau de neurones entraîné nous livre une prédiction ponctuelle, mais ne fournit aucun intervalle de prédiction à couverture garantie à moins que nous n'acceptions de supposer un modèle d'erreur paramétrique. La *prédiction conforme par découpage* (split conformal prediction) contourne entièrement les hypothèses de modélisation. À l'aide de $n$ points de calibration mis de côté, nous mesurons à quel point le modèle se trompe sur chacun d'eux, par exemple au moyen du résidu $|y - f(\mathbf{x})|$. Pour une nouvelle entrée, nous renvoyons ensuite toutes les étiquettes dont le score est au plus égal au $\lceil(n+1)(1-\alpha)\rceil$-ième plus petit score de calibration.

<!--en:ad73e69b-->
Tant que les points de calibration et de test sont échangeables, l'ensemble de prédiction obtenu contient la véritable étiquette avec une probabilité d'au moins $1 - \alpha$, pour *tout* modèle et *toute* distribution de données. La démonstration repose sur la même symétrie que le test de permutation : sous l'hypothèse d'échangeabilité, le rang du score de test parmi l'ensemble des $n + 1$ scores est uniforme. Une réserve importe en pratique : la garantie vaut en moyenne sur les entrées, et non conditionnellement à chaque entrée prise individuellement. :citet:`Vovk.Gammerman.Shafer.2022` développent la théorie complète, et :citet:`Angelopoulos.Bates.2023` offrent un tutoriel accessible accompagné de code aussi bien pour la classification que pour la régression.

<!--en:69bbbe7a-->
### Suites de confiance

<!--en:4a8e3d01-->
Le test $z$ de la :numref:`sec_mdl-statistics` suppose que vous avez choisi la taille d'échantillon $n$ avant d'examiner le moindre résultat. Si, au contraire, vous jetez un coup d'œil à une expérience en cours après chaque lot et vous arrêtez dès que $p < 0.05$, une fausse alerte devient quasi certaine si vous observez assez longtemps. L'exercice :exref:`ex_mdl-statistics-peeking` construit un test par martingale de mélange gaussien qui demeure valide quelle que soit la fréquence de vos vérifications. Les *suites de confiance* poussent cette idée jusqu'à des intervalles complets qui restent valables simultanément pour toute taille d'échantillon $n$, pour n'importe quelles données bornées ou sous-gaussiennes plutôt que pour un unique modèle paramétrique. Cette liberté se paie par des intervalles plus larges, même si pour les frontières les plus fines le surcroît de largeur croît remarquablement lentement, seulement comme $\sqrt{\log\log n}$. :citet:`Howard.Ramdas.McAuliffe.ea.2021` construisent ces suites à partir de surmartingales positives, et :citet:`Johari.Koomen.Pekelis.ea.2017` décrivent le déploiement de valeurs $p$ toujours valides au sein d'une plateforme commerciale de tests A/B.

<!--en:1ba803d4-->
## Calculer avec des lois a posteriori

<!--en:c000dade-->
Dans la :numref:`sec_mdl-bayesian-computation`, nous avons travaillé avec une seule chaîne de Markov, l'algorithme de Metropolis à marche aléatoire, sur une distribution a posteriori à deux paramètres. Les modèles bayésiens réels comptent des milliers ou des millions de paramètres, ce qui exige des échantillonneurs plus performants et des approximations capables de passer à l'échelle.

<!--en:33fc1c76-->
### Échantillonnage de Gibbs et Monte-Carlo hamiltonien

<!--en:4fe7ca5e-->
L'algorithme de Metropolis à marche aléatoire (:numref:`sec_mdl-bayes-mcmc`) impose de régler une échelle de proposition dans chaque direction et progresse à petits pas diffusifs. Lorsqu'une distribution a posteriori est de grande dimension ou fortement corrélée, la chaîne perd l'essentiel de son temps à faire des allers-retours. L'*échantillonnage de Gibbs* évite le réglage d'une distribution de proposition en mettant à jour une coordonnée à la fois selon sa distribution conditionnelle exacte, de sorte que chaque déplacement est accepté ; la contrepartie est que ces lois conditionnelles doivent être faciles à échantillonner et que de fortes corrélations entre coordonnées continuent de le ralentir :cite:`Geman.Geman.1984`.

<!--en:ee0fee8d-->
Le *Monte-Carlo hamiltonien* adopte une approche plus physique : il traite $-\log\tilde{p}$ comme une énergie potentielle, injecte un momentum aléatoire et utilise les gradients pour simuler la trajectoire résultante sur de nombreux pas. Comme la dynamique conserve presque l'énergie, une seule proposition peut glisser loin à travers la distribution a posteriori tout en étant acceptée avec une forte probabilité. :citet:`Neal.2011` propose une introduction limpide à la méthode et à ses réglages, et :citet:`Hoffman.Gelman.2014` automatisent la longueur des trajectoires grâce au *No-U-Turn Sampler*, devenu le moteur par défaut de Stan.

<!--en:87c7a178-->
### Distributions a posteriori des réseaux de neurones

<!--en:9d5b75e9-->
Chaque algorithme de la :numref:`sec_mdl-bayesian-computation` évalue à chaque pas la log-densité conjointe complète sur l'ensemble du jeu de données, et l'approximation de Laplace requiert de stocker et d'inverser une hessienne de taille $d \times d$. Ni l'un ni l'autre n'est envisageable pour un réseau de neurones comptant des millions de paramètres et des millions d'exemples d'entraînement. La *dynamique de Langevin à gradient stochastique* adapte la mise à jour de Langevin non corrigée de l'exercice :exref:`ex_mdl-bayesian-computation-mala` en y injectant des gradients de mini-lots et une taille de pas décroissante, troquant le test d'acceptation de Metropolis contre un coût par pas identique à celui de la SGD ordinaire :cite:`Welling.Teh.2011`. Les approximations de Laplace passent à l'échelle autrement, en ne conservant que la tranche la plus informative de la courbure : un bloc factorisé de Kronecker par couche, ou la seule hessienne de la dernière couche. :citet:`Daxberger.Kristiadi.Immer.ea.2021` montrent que ces approximations légères rivalisent souvent avec des méthodes bayésiennes beaucoup plus coûteuses pour une infime fraction du budget de calcul.

<!--en:2323a87b-->
## Concentration et théorie de l'apprentissage

<!--en:ea66818a-->
Les deux premiers sujets ci-dessous généralisent les outils de la :numref:`sec_mdl-concentration-generalization` et de la :numref:`sec_mdl-generalization-bounds` au-delà des simples moyennes et de la complexité de Rademacher. Les deux derniers reprennent l'énigme sur laquelle nos sections théoriques se sont refermées : comment démontrer des garanties pour la solution particulière qu'un algorithme trouve effectivement, plutôt que pour la pire fonction tapie dans sa classe d'hypothèses.

<!--en:e0b68a2d-->
### Différences bornées et fonctions lipschitziennes

<!--en:f1d9fa26-->
La méthode de Chernoff de la :numref:`sec_mdl-concentration-generalization` repose sur l'existence d'une somme de termes indépendants. Or beaucoup de quantités qui nous intéressent, comme le plus grand écart entre risque réel et risque empirique sur toute une classe de modèles, dépendent d'entrées indépendantes sans être de simples sommes. L'*inégalité de McDiarmid* généralise la borne de Hoeffding à de telles fonctions : remplacez « chaque terme appartient à un intervalle de longueur $c_i$ » par « modifier uniquement l'entrée $i$ déplace la fonction d'au plus $c_i$ », et exactement la même borne de queue $e^{-2t^2/\sum_i c_i^2}$ reste valable, démontrée en remplaçant le produit des fonctions génératrices des moments par une martingale.

<!--en:616e9323-->
Les vecteurs gaussiens jouissent d'une propriété plus nette encore : pour un vecteur gaussien centré réduit en dimension quelconque $d$, toute fonction $L$-lipschitzienne $f$ vérifie $P(|f - \mathbb{E}f| \ge t) \le 2e^{-t^2/(2L^2)}$. Comme la norme euclidienne est $1$-lipschitzienne, ses fluctuations autour de la coquille mince demeurent d'ordre $1$ quelle que soit la croissance de $d$. :citet:`Boucheron.Lugosi.Massart.2013` offrent un exposé complet de ces deux résultats et des outils qui les sous-tendent.

<!--en:9780de59-->
### Dimension VC et nombres de recouvrement

<!--en:30ae3ef8-->
Dans la :numref:`sec_mdl-generalization-bounds`, nous avons contrôlé des classes d'hypothèses infinies au moyen de leur complexité de Rademacher. L'approche classique alternative compte le nombre d'étiquetages distincts qu'une classe peut produire sur un ensemble fini de points. Supposons qu'une famille de classifieurs binaires ne puisse réaliser l'ensemble des $2^{d+1}$ étiquetages d'aucun jeu de $d+1$ points (par exemple, les demi-espaces linéaires de $\mathbb{R}^m$ vérifient $d = m + 1$). Le lemme de Sauer garantit alors que la classe produit au plus $(en/d)^d$ étiquetages sur tout ensemble de $n \ge d$ points, et une borne de l'union sur ces étiquetages fournit un écart de généralisation d'ordre $\sqrt{d \log n / n}$, selon le célèbre argument développé par :citet:`Vapnik.Chervonenkis.1971`. Pour des classes de fonctions à valeurs réelles, on recouvre plutôt la classe à chaque résolution $\epsilon$ par un nombre fini de représentants ; une technique appelée *chaînage* (chaining) somme à travers les échelles et élimine le facteur $\log n$ supplémentaire :cite:`Vershynin.2018`.

<!--en:5a925ffc-->
### Bornes PAC-Bayes

<!--en:f21e276c-->
Chaque borne de la :numref:`sec_mdl-generalization-bounds` prémunit contre la pire fonction d'une classe d'hypothèses fixée avant l'observation des données. Une borne *PAC-Bayes* change de perspective : elle évalue une distribution a posteriori $Q$ sur les fonctions, choisie *après* avoir observé les données, mesurée par rapport à une distribution a priori $P$ fixée à l'avance. Le terme de complexité de la classe est alors remplacé par $D_{\textrm{KL}}(Q\|P)/n$ sous une racine carrée :cite:`McAllester.1999`. Même si la classe d'hypothèses complète est immense, une distribution a posteriori qui reste proche de la distribution a priori ne paie qu'une faible pénalité de complexité. En s'appuyant sur cette idée, :citet:`Dziugaite.Roy.2017` ont optimisé une distribution a posteriori gaussienne autour des poids trouvés par la SGD et ont obtenu des bornes de généralisation non triviales sur une tâche MNIST binaire pour des réseaux stochastiques comptant bien plus de paramètres que d'exemples d'entraînement.

<!--en:ac75992d-->
### Stabilité algorithmique

<!--en:418d2157-->
L'expérience des étiquettes aléatoires (:numref:`subsec_random_labels`) montre clairement que la classe de fonctions qu'un réseau de neurones *peut* représenter est considérablement plus vaste que le sous-ensemble que la SGD visite effectivement sur des données réelles. La *stabilité algorithmique* borne l'algorithme d'apprentissage plutôt que la classe d'hypothèses. Si le remplacement d'un seul exemple d'entraînement modifie la perte du modèle appris sur n'importe quel point de test d'au plus $\beta$, alors l'écart de généralisation espéré est lui aussi d'ordre $\beta$, et l'inégalité de McDiarmid élève cette espérance en une borne à haute probabilité :cite:`Bousquet.Elisseeff.2002`. Pour des pertes convexes lisses et lipschitziennes, la SGD est stable avec un paramètre $\beta$ proportionnel à la somme de ses tailles de pas divisée par $n$, ce qui procure des garanties plus serrées lorsque l'entraînement effectue moins de pas ou des pas plus petits :cite:`Hardt.Recht.Singer.2016`.

<!--en:c6669a52-->
## Classifieurs fondés sur des comptages

<!--en:73a72916-->
Nous terminons par deux prolongements de la :numref:`sec_mdl-naive_bayes` : corriger des probabilités mal calibrées lorsqu'une unique température ne suffit pas, et utiliser un classifieur génératif pour apprendre à partir de données non étiquetées, ce qu'un ajustement purement discriminant ne peut pas faire directement.

<!--en:2a6d198f-->
### Calibration au-delà d'une seule température

<!--en:32a74feb-->
La mise à l'échelle par température (exercice :exref:`ex_mdl-naive-bayes-temperature-scaling`) fonctionne lorsque les scores d'un classifieur sont justes à un unique facteur multiplicatif près. Lorsque la distorsion est plus complexe, des transformations plus riches sont utiles. La *calibration de Platt* ajuste à la fois une pente et un décalage au sein d'une courbe logistique envoyant des scores binaires vers des probabilités :cite:`Platt.1999`, tandis que la régression isotonique ajuste n'importe quelle fonction croissante ; :citet:`Zadrozny.Elkan.2002` ont appliqué la régression isotonique pour calibrer le classifieur bayésien naïf et d'autres classifieurs. Le compromis est familier : un dispositif de calibration plus souple exige davantage de données mises de côté afin d'éviter le surapprentissage, et pour les réseaux profonds modernes une simple température fonctionne souvent tout aussi bien :cite:`Guo.Pleiss.Sun.Weinberger.2017`.

<!--en:894a7b15-->
### Classifieur bayésien naïf semi-supervisé

<!--en:a0547d40-->
Dans de nombreux problèmes réels, les exemples étiquetés sont coûteux tandis que les entrées non étiquetées abondent. Comme le classifieur bayésien naïf modélise la façon dont chaque classe génère ses caractéristiques, un exemple non étiqueté s'intègre naturellement dans la vraisemblance si l'on traite sa classe manquante comme une variable latente. L'algorithme EM de la :numref:`sec_mdl-latent-em-elbo` alterne alors entre le calcul des probabilités a posteriori des classes pour les exemples non étiquetés et la mise à jour des comptages de mots ou de pixels en utilisant ces probabilités a posteriori comme des étiquettes fractionnaires. :citet:`Nigam.McCallum.Thrun.ea.2000` ont mis en évidence des gains d'exactitude substantiels en classification de textes lorsque seule une poignée de documents étaient étiquetés, tout en avertissant que les données non étiquetées peuvent nuire lorsque le modèle génératif épouse mal les données.

<!--en:35e6f3e0-->
## Ressources générales en probabilités et statistique

<!--en:f3e47eb0-->
**Ouvrages**

<!--en:ea6b0504-->
- [Introduction to Probability — Blitzstein & Hwang](https://probabilitybook.net/) : une introduction engageante aux variables aléatoires, à l'espérance, au conditionnement et aux lois usuelles de la :numref:`sec_mdl-random_variables` et de la :numref:`sec_mdl-distributions` ; un PDF gratuit accompagne le cours Stat 110 de Harvard.

<!--en:9d567148-->
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/) : le chapitre 6 offre une révision autonome des probabilités et des lois usuelles, y compris la famille exponentielle de la :numref:`sec_mdl-exponential-family`.

<!--en:17001375-->
- [All of Statistics — Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/) : un exposé concis et accessible aux informaticiens portant sur l'estimation, les tests, les intervalles de confiance et le rééchantillonnage bootstrap, couvrant la :numref:`sec_mdl-statistics` et la :numref:`sec_mdl-maximum_likelihood` ; la page compagnon comprend des errata, du code et des jeux de données.

<!--en:44e50319-->
- [Computer Age Statistical Inference — Efron & Hastie](https://hastie.su.domains/CASI/) : explore le rééchantillonnage bootstrap, les tests à grande échelle et les liens entre inférence fréquentiste et inférence bayésienne, en complément de la :numref:`sec_mdl-statistics`.

<!--en:88cd4628-->
- [Pattern Recognition and Machine Learning — Bishop](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/) : couvre la famille exponentielle, les modèles de mélange et l'algorithme EM (:numref:`sec_mdl-latent-em-elbo`), ainsi que les approximations de Laplace et variationnelles de la :numref:`sec_mdl-bayesian-computation` ; Microsoft Research met à disposition un PDF gratuit.

<!--en:6e73de1a-->
- [Probabilistic Machine Learning: An Introduction — Murphy](https://probml.github.io/pml-book/book1.html) : développe l'apprentissage automatique sous l'angle des probabilités et de la théorie de la décision, notamment l'estimation MAP (:numref:`sec_mdl-maximum_likelihood`) et les classifieurs génératifs (:numref:`sec_mdl-naive_bayes`), avec une version préliminaire gratuite et des notebooks exécutables.

<!--en:e2cdd7ce-->
- [Information Theory, Inference, and Learning Algorithms — MacKay](https://www.inference.org.uk/itila/book.html) : tisse ensemble l'inférence et la théorie de l'information ; ses chapitres consacrés à la méthode de Laplace, aux méthodes de Monte-Carlo et à l'inférence variationnelle accompagnent la :numref:`sec_mdl-bayesian-computation`.

<!--en:f053e7e6-->
- [Bayesian Data Analysis — Gelman et al.](https://sites.stat.columbia.edu/gelman/book/) : traite des lois a priori et a posteriori, des méthodes de Monte-Carlo par chaînes de Markov avec leurs diagnostics, ainsi que de la méthodologie bayésienne pratique associée à la :numref:`sec_mdl-bayesian-computation` ; la troisième édition est disponible gratuitement en PDF.

<!--en:69719ecd-->
- [High-Dimensional Probability — Vershynin](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html) : développe les inégalités de concentration, les variables sous-gaussiennes et la géométrie en grande dimension, prolongeant la :numref:`sec_mdl-concentration-generalization`.

<!--en:62bd0c45-->
- [Understanding Machine Learning: From Theory to Algorithms — Shalev-Shwartz & Ben-David](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/) : établit la convergence uniforme, la complexité de Rademacher et les bornes de marge comme dans la :numref:`sec_mdl-generalization-bounds` ; les auteurs mettent à disposition un PDF gratuit.

<!--en:51311a3d-->
**Cours et conférences vidéo**

<!--en:92bc4104-->
- [Statistics 110: Probability — Harvard (Blitzstein)](https://stat110.hsites.harvard.edu/) : propose des vidéos de cours, des feuilles d'exercices et plus de 250 exercices corrigés accompagnant la :numref:`sec_mdl-random_variables` et la :numref:`sec_mdl-distributions`.

<!--en:7a737a10-->
- [Stat 110 lecture videos — YouTube](https://stat110.hsites.harvard.edu/youtube) : réunit l'intégralité du cycle de cours sur les probabilités, les lois usuelles et le conditionnement.

<!--en:613e8301-->
**Tutoriels et notes de cours**

<!--en:ea2da4c6-->
- [Probability Theory Review — Stanford CS229 (Maleki & Do)](https://cs229.stanford.edu/section/cs229-prob.pdf) : passe en revue les variables aléatoires, l'espérance, la variance, les lois gaussiennes et les probabilités multivariées pour l'apprentissage automatique, offrant un complément concis à la :numref:`sec_mdl-random_variables`.

<!--en:30918443-->
[Discussions](https://d2l.discourse.group/t/36864)
