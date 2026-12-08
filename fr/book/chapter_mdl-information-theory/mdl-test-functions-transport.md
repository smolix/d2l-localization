<!--en:cf1ba284-->
# Fonctions test et transport

<!--en:ba6476bb-->
Un modèle dont les échantillons manquent les données n'apprend rien d'une f-divergence : sur des supports disjoints, chaque membre de cette famille se réduit à une constante (:numref:`sec_mdl-f-divergences`), or une constante a un gradient nul. Ce diagnostic provenait d'un exemple extrême, celui de deux masses ponctuelles. Les lois réelles présentent en général un étalement : deux gaussiennes se chevauchent partout puisque leurs queues ne s'annulent jamais. Un léger chevauchement suffit-il à restaurer le gradient ? Les f-divergences nous ont également laissé un fardeau pratique : comme elles dépendent du rapport des densités $p/q$, que des échantillons bruts ne fournissent pas, nous avons dû entraîner un réseau critique uniquement pour estimer la divergence (:numref:`sec_mdl-f-gan-dual`). Pouvons-nous comparer deux lois à partir des seuls échantillons, sans le moindre critique ?

<!--en:72dc0f38-->
Pour répondre chiffres à l'appui à la première question, prenons pour loi des données $P = \mathcal{N}(0, 1)$ et pour modèle $Q = \mathcal{N}(d, 1)$, soit la même courbe en cloche décalée de $d$ écarts-types, où $d$ est l'unique paramètre du modèle. Ci-dessous, après avoir importé les bibliothèques nécessaires, nous évaluons sur cette paire les cinq comparaisons du :numref:`tab_mdl-point-mass-table` ainsi que leurs pentes en $d$, qui correspondent aux gradients que recevrait le modèle au cours de l'entraînement. Les formules employées dans le code sont établies dans la section précédente et dans celle-ci ; pour l'instant, concentrez-vous uniquement sur les valeurs affichées, auxquelles nous ferons référence sous le nom de tableau d'ouverture.

<!--en:5c8f20c6-->
Lorsque les deux gaussiennes sont séparées d'un demi-écart-type, les cinq pentes sont toutes comprises entre $0.1$ et $1$, de sorte que chacun de ces objectifs entraînerait efficacement le modèle. En $d = 8$, toutefois, la divergence de Jensen-Shannon a saturé à $0.693$ et la variation totale à $1.000$ (les mêmes constantes $\log 2$ et $1$ que nous avions obtenues pour des masses ponctuelles disjointes), et leurs deux pentes sont tombées aux alentours de $10^{-4}$. Le chevauchement des queues ne les sauve pas. La divergence KL conserve une pente vigoureuse égale à $d$ lui-même, mais uniquement parce qu'un modèle gaussien attribue une densité strictement positive à chaque point de données ; un générateur implicite dont les échantillons reposent sur une surface de faible dimension ne dispose pas d'une telle densité. Il ne reste donc que les deux distances qui demeuraient informatives pour des masses ponctuelles. $\textrm{MMD}^2$ croît dans un premier temps mais plafonne dès $d = 8$, atteignant $1.155$ avec une pente inférieure à $10^{-4}$. Seule $W_1$ demeure linéaire, égale à $d$ avec une pente égale à $1$ quel que soit l'éloignement.

<!--en:2ac64249-->
Ni la MMD ni $W_1$ ne s'appuient sur le rapport des densités $p/q$. La MMD compare plutôt la façon dont $P$ et $Q$ *moyennent* une classe de fonctions : des moyennes s'estiment directement à partir d'échantillons, et le choix de la classe de fonctions détermine jusqu'à quel éloignement deux lois peuvent encore produire un signal utile. $W_1$ part quant à elle d'une question géométrique : sur quelle distance la masse de probabilité doit-elle voyager pour remodeler une loi en l'autre ? De façon surprenante, il s'avère qu'il s'agit là aussi d'une comparaison de moyennes. Deux résultats structurent le reste de cette section. Sur un ensemble fixe de caractéristiques, la comparaison des moyennes admet une forme explicite sans aucun réseau auxiliaire à entraîner. Parallèlement, le coût minimal de déplacement de la masse est égal au plus grand écart de moyennes sur les fonctions de pente au plus égale à un, ce qui constitue la dualité sur laquelle repose le GAN de Wasserstein (:numref:`sec_gan_objectives`). Tout au long de la section, $P$ désigne les données et $Q$ le modèle, et nous travaillons sur des exemples concrets sur la droite réelle.

<!--en:acd77795-->
## Métriques de probabilité intégrales et MMD

<!--en:c14a36c7-->
### Classes de fonctions test

<!--en:58935604-->
La variation totale est une véritable distance, et pourtant elle s'est aplatie dans le tableau d'ouverture. Sa formulation variationnelle explique à la fois pourquoi cela s'est produit et comment y remédier : la variation totale est le plus grand désaccord entre $P$ et $Q$ quant à la probabilité d'un événement quelconque $A$ (:numref:`sec_mdl-tv-pinsker`), à savoir $\textrm{TV}(P, Q) = \sup_A |P(A) - Q(A)|$. Comme la probabilité d'un événement n'est autre que l'espérance de sa fonction indicatrice, la variation totale est le supremum, pris sur une classe de fonctions, de la différence entre deux moyennes. Rien ne nous oblige à nous restreindre aux fonctions indicatrices. Étant donné une classe quelconque $\mathcal{G}$ de *fonctions test* $g$, la **métrique de probabilité intégrale** (integral probability metric, IPM) :cite:`Muller.1997` est définie par

<!--en:9e6ee49b-->
Voyez $\mathcal{G}$ comme un comité d'auditeurs dont chaque membre attribue une note aux points de l'espace ; l'IPM rapporte le plus grand écart de note moyenne qu'un auditeur du comité parvient à mettre en évidence. Toutes les classes que nous considérons sont symétriques, au sens où $-g$ appartient à $\mathcal{G}$ dès que $g$ y appartient, de sorte que l'écart est toujours positif ou nul et symétrique en $P$ et $Q$. Que l'IPM ne s'annule que lorsque $P = Q$, comme le promet le mot « métrique », dépend de la richesse de $\mathcal{G}$, qui doit suffire à séparer deux lois distinctes quelconques. Le critique de la :numref:`sec_mdl-f-gan-dual` jouait un rôle d'audit analogue, mais avec une différence décisive : dans la borne variationnelle $D_f(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$, la conjuguée convexe $f^*$ bride automatiquement un critique $T$ non contraint. Dans une IPM, la moyenne de $g$ est prise directement sous $P$ et sous $Q$, si bien que rien ne contraint $g$ hormis son appartenance à $\mathcal{G}$. Tout repose donc sur le choix de la bonne classe.

<!--en:7f5ae241-->
Trois classes de fonctions occupent ici le devant de la scène :

<!--en:71e2bcd7-->
- Les fonctions bornées vérifiant $|g| \leq \tfrac{1}{2}$ redonnent la variation totale. Une fonction indicatrice diminuée de $\tfrac{1}{2}$ vérifie cette borne, la constante s'élimine dans la différence des moyennes et $g = \tfrac{1}{2}\,\textrm{sign}(p - q)$ atteint le supremum.

<!--en:47ad212c-->
- Les fonctions linéaires par rapport à un ensemble fixe de caractéristiques conduisent à l'**écart maximal des moyennes** (MMD) :cite:`Gretton.Borgwardt.Rasch.ea.2012`, que nous construisons ci-après.

<!--en:7458ca3c-->
- Les fonctions de pente au plus égale à un donnent la distance de Wasserstein, étudiée en détail à la :numref:`sec_mdl-optimal-transport`.

<!--en:0a9528e8-->
Pourquoi ne pas simplement choisir à chaque fois la plus grande classe $\mathcal{G}$ possible ? Une classe utile doit satisfaire deux exigences antagonistes, et prendre $\mathcal{G}$ trop vaste met en échec la première. Premièrement, les moyennes empiriques doivent refléter fidèlement les vraies espérances. S'il est vrai que les échantillons permettent d'estimer directement des espérances sans rapport de densités, un comité d'auditeurs excessivement riche dénichera toujours des écarts factices entre des échantillons finis. Par exemple, deux échantillons indépendants de $1{,}000$ points tirés d'une *même* loi continue n'ont aucun point en commun. La fonction indicatrice du premier échantillon a pour moyenne $1$ sur le premier échantillon et $0$ sur le second, de sorte que la variation totale empirique vaut $1$, que $P$ et $Q$ soient identiques ou non. Pour éviter cet écueil, $\mathcal{G}$ doit être suffisamment restreinte ou constituée de fonctions suffisamment lisses pour exclure de telles fonctions en pics.

<!--en:3042f47c-->
Deuxièmement, l'écart doit continuer à croître à mesure que $P$ et $Q$ s'éloignent, ce qui exige que $\mathcal{G}$ contienne des fonctions croissant avec la distance. La variation totale n'en possède aucune : comme ses fonctions test sont bornées par $\tfrac{1}{2}$, son écart ne peut jamais dépasser $1$. Le plus grand désaccord se produit sur l'événement $\{p > q\}$, qui pour les deux gaussiennes du tableau d'ouverture est la demi-droite $x < d/2$. Le calcul de la probabilité de cette demi-droite sous les deux gaussiennes donne $\textrm{TV} = \Phi(d/2) - \Phi(-d/2) = 2\Phi(d/2) - 1$, où $\Phi$ désigne la fonction de répartition de la loi normale centrée réduite. Cette valeur atteint $0.954$ en $d = 4$ et se situe à moins de $10^{-4}$ de $1$ en $d = 8$. Une fois qu'une fonction en escalier sépare presque complètement les deux courbes en cloche, les éloigner davantage ne modifie pratiquement plus le score. La variation totale échoue sur les deux tableaux, et c'est à l'aune de ces deux exigences que nous jugerons nos deux prochaines classes.

<!--en:ea07253b-->
### Caractéristiques moyennes et noyaux

<!--en:de983e31-->
Construisons pas à pas une meilleure classe, en partant du plus petit comité d'auditeurs possible et en mettant chaque étape à l'épreuve sur une même paire : $P = \mathcal{N}(0, 1)$ face à $Q = \mathcal{N}(0, 4)$, qui ont la même moyenne mais diffèrent par leur variance.

<!--en:a723c7ac-->
Commençons par le choix le plus simple, celui des fonctions test linéaires $g(x) = w\, x$ avec $|w| \leq 1$. Ici, $\mathbb{E}_P g - \mathbb{E}_Q g = w\,(\mathbb{E}_P X - \mathbb{E}_Q X)$, si bien que le passage au supremum sur $|w| \leq 1$ donne $|\mathbb{E}_P X - \mathbb{E}_Q X|$, la distance entre les deux moyennes. Ce comité est aveugle à la variance et renvoie $0$ sur notre paire test.

<!--en:611c687f-->
Pour percevoir la dispersion aussi bien que la position, ajoutons une seconde caractéristique. Définissons l'application de caractéristiques $\boldsymbol{\varphi}(x) = (x, x^2)$ et prenons les combinaisons linéaires $g(x) = \mathbf{w}^\top \boldsymbol{\varphi}(x)$ telles que $\|\mathbf{w}\| \leq 1$. En notant $\mathbf{m}_P = \mathbb{E}_P[\boldsymbol{\varphi}(x)]$ la *caractéristique moyenne* de $P$ (et de même $\mathbf{m}_Q$ pour $Q$), l'écart des moyennes s'écrit $\mathbb{E}_P g - \mathbb{E}_Q g = \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)$. D'après l'inégalité de Cauchy-Schwarz, le maximum d'une forme linéaire sur la boule unité est tout simplement la norme euclidienne de son vecteur de coefficients :

<!--en:d370aecb-->
La MMD est ainsi la distance entre les vecteurs de caractéristiques moyennes de $P$ et de $Q$, et le supremum a purement et simplement disparu. Sur notre paire test, les caractéristiques moyennes valent $\mathbf{m}_P = (0, 1)$ et $\mathbf{m}_Q = (0, 4)$, d'où $\textrm{MMD}^2 = 0^2 + 3^2 = 9$ : la comparaison détecte désormais les écarts tant sur les moyennes que sur les moments d'ordre deux.

<!--en:f7bcd665-->
Développons à présent le carré de la norme. Comme le produit de deux espérances est égal à l'espérance du produit sur des tirages indépendants, nous pouvons écrire $\|\mathbf{m}_P\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$ pour $x, x' \sim P$ indépendants. En procédant de même pour $y, y' \sim Q$ indépendants ainsi que pour le terme croisé, nous obtenons $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 =
\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle +
\mathbb{E}\langle\boldsymbol{\varphi}(y), \boldsymbol{\varphi}(y')\rangle -
2\,\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(y)\rangle$. Remarquons que les caractéristiques $\boldsymbol{\varphi}(x)$ n'apparaissent jamais isolément : seuls leurs produits scalaires interviennent. En définissant le **noyau** $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$, nous aboutissons à

<!--en:e9f8e003-->
Cette expression se prête à une lecture géométrique immédiate : les deux premiers termes mesurent la similarité moyenne *au sein* de $P$ et *au sein* de $Q$, tandis que le troisième mesure la similarité *entre* elles. Lorsque les tirages de $P$ et de $Q$ s'entremêlent, les similarités intra-échantillon et inter-échantillons coïncident et les trois termes se compensent ; lorsqu'ils se séparent en nuages distincts, les termes internes l'emportent. Notre première étape correspond au *noyau linéaire* $k(x, x') = x x'$, et la seconde au *noyau quadratique* $k(x, x') = x x' + x^2 x'^2$.

<!--en:abaae335-->
Même le noyau quadratique conserve un angle mort : deux lois ayant même moyenne et même variance sont à distance nulle. Ajouter $x^3$, puis $x^4$, et ainsi de suite n'en finirait jamais. Le pas décisif consiste donc à choisir directement le noyau comme mesure de similarité, sans jamais dresser une liste finie de caractéristiques. Le *noyau RBF* $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ considère deux points comme similaires lorsqu'ils se trouvent à une distance de l'ordre d'une *échelle de longueur* $\ell$ l'un de l'autre. Bien que nous l'ayons choisi directement, il n'en demeure pas moins un produit scalaire de caractéristiques : l'écrire sous la forme $e^{-x^2/(2\ell^2)}\, e^{-x'^2/(2\ell^2)}\, e^{x x'/\ell^2}$ et développer le dernier facteur en série entière fait apparaître un produit scalaire portant sur une infinité de caractéristiques $\varphi_j(x) = x^j e^{-x^2/(2\ell^2)} / (\ell^j \sqrt{j!})$ pour $j = 0, 1, 2, \ldots$, qui sont des monômes amortis de tous ordres affectés de poids décroissant rapidement. Notre comité compte désormais une infinité d'auditeurs, et pourtant l'évaluation de son verdict ne requiert toujours que les trois moyennes de l':eqref:`eq_mdl-mmd2`. Dans $\mathbb{R}^n$, il suffit de remplacer $(x - x')^2$ par $\|x - x'\|^2$ sans rien changer d'autre.

<!--en:fdf78b6e-->
Avec ce noyau, il ne subsiste plus aucun angle mort : $\textrm{MMD}(P, Q) = 0$ si et seulement si $P = Q$ :cite:`Gretton.Borgwardt.Rasch.ea.2012`, ce qui fait de la MMD à noyau RBF une véritable distance. Les noyaux dotés de cette propriété sont dits *caractéristiques* ; les noyaux linéaire et quadratique ne le sont pas.

<!--en:97a5dc91-->
Pour des lois gaussiennes, nous pouvons évaluer les espérances du noyau RBF sous forme explicite. Si $Z \sim \mathcal{N}(\mu, s^2)$, une intégrale gaussienne classique donne

<!--en:c42c8d9d-->
Comme la différence de deux gaussiennes indépendantes est encore une gaussienne dont la variance est la somme de leurs variances, les trois termes de l':eqref:`eq_mdl-mmd2` se lisent immédiatement. Sur notre paire test $\mathcal{N}(0, 1)$ face à $\mathcal{N}(0, 4)$ pour $\ell = 1$, les différences $x - x'$, $y - y'$ et $x - y$ sont toutes de moyenne nulle et de variances respectives $2$, $8$ et $5$, ce qui donne $\textrm{MMD}^2 = 3^{-1/2} + 9^{-1/2} - 2 \cdot 6^{-1/2} \approx 0.094$. Pour les deux gaussiennes décalées du tableau d'ouverture, la même intégrale donne $\tfrac{2}{\sqrt{3}}\big(1 - e^{-d^2/6}\big)$ (exercice :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`a). Pour les masses ponctuelles du :numref:`tab_mdl-point-mass-table`, il n'y a aucune moyenne à prendre et l':eqref:`eq_mdl-mmd2` donne aussitôt $1 + 1 - 2k(0, d) = 2 - 2e^{-d^2/2}$, ce qui retrouve la quatrième ligne de ce tableau. Dans les deux cas, seul le terme croisé dépend de $d$, et il décroît rapidement dès que $d$ dépasse quelques échelles de longueur. L'écart finit donc par plafonner, manquant ainsi notre seconde exigence : un auditeur RBF est lisse, mais myope.

<!--en:0ee0f0d4-->
### Estimation à partir d'échantillons

<!--en:4a747d74-->
Là où un noyau excelle, c'est sur notre première exigence : une estimation fiable à partir d'échantillons. Étant donné des échantillons finis tirés de $P$ et de $Q$, chaque espérance de l':eqref:`eq_mdl-mmd2` devient une moyenne sur des paires de points. Afin d'obtenir un estimateur sans biais :cite:`Gretton.Borgwardt.Rasch.ea.2012`, nous omettons les termes diagonaux appariant un point avec lui-même, qui biaiseraient sinon les moyennes intra-échantillon vers le haut. Ci-dessous, nous évaluons cet estimateur sur $N = 1{,}000$ tirages de $\mathcal{N}(0, 1)$ et $1{,}000$ tirages de $\mathcal{N}(0, 4)$ pour les noyaux linéaire, quadratique et RBF, dont nous venons d'établir que les valeurs dans la population sont $0$, $9$ et $0.094$. Pour le noyau RBF, nous testons également deux paires supplémentaires : un second échantillon indépendant issu de $\mathcal{N}(0, 1)$ (valeur dans la population $0$) et un échantillon décalé issu de $\mathcal{N}(0.5, 1)$ (valeur dans la population $0.047$ dans le tableau d'ouverture). L'objectif est d'observer avec quelle précision les estimations empiriques suivent ces valeurs théoriques.

<!--en:bcfb3752-->
Le noyau linéaire renvoie un nombre proche de zéro car les deux moyennes coïncident. Plus précisément, son estimation sans biais est égale au carré de la différence des deux moyennes empiriques diminué d'une estimation de la variance de cette différence, soit environ $(1 + 4)/1{,}000 = 0.005$ ; par conséquent, elle descend rarement bien en dessous de $-0.005$, tandis qu'environ une exécution sur vingt dépasse $+0.015$. Le noyau quadratique atterrit autour de $9$, à plus ou moins $3$ près, car les puissances quatrièmes amplifient le bruit d'échantillonnage. Avec le noyau RBF, l'estimation vaut environ $0.094 \pm 0.03$ pour la paire différant en variance et $0.047 \pm 0.02$ pour la paire différant en moyenne, de sorte que l'erreur d'échantillonnage peut représenter une fraction notable du signal. Entre deux échantillons indépendants issus de la *même* loi $\mathcal{N}(0, 1)$, en revanche, l'estimation RBF est remarquablement resserrée, restant à quelques millièmes de zéro (et passant occasionnellement légèrement en dessous) parce que les erreurs d'échantillonnage du premier ordre sur les trois moyennes se compensent. Là où la variation totale signalait un écart factice égal à $1$ entre deux échantillons d'une même loi, le noyau RBF n'en voit aucun.

<!--en:ba61cbad-->
En résumé, l'estimateur RBF présente une erreur relativement importante lorsqu'il mesure un écart non nul, mais une précision extraordinaire lorsque $P = Q$. Cela en fait un puissant *test à deux échantillons* : avec $1{,}000$ points par échantillon, une valeur de $\textrm{MMD}^2$ à noyau RBF ne serait-ce que de quelques centièmes constitue une preuve solide que les deux lois diffèrent, obtenue sans entraîner le moindre critique ni évaluer une seule densité.

<!--en:f9a67e01-->
### La fonction témoin

<!--en:df6f7e84-->
Puisqu'une IPM est définie comme un supremum, il est naturel de demander quelle fonction test atteint effectivement l'écart maximal. Pour la MMD, le supremum dans l':eqref:`eq_mdl-mmd-features` est atteint en $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$. La fonction test correspondante, appelée **témoin** (ou *fonction témoin*), s'écrit $g^\star(x) \propto \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}(x)\rangle = \mathbb{E}_P[k(x, X)] - \mathbb{E}_Q[k(x, Y)]$, ce qui ne requiert là encore que des évaluations du noyau. Pour nos gaussiennes décalées $\mathcal{N}(0, 1)$ et $\mathcal{N}(0.5, 1)$, les deux densités sont symétriques l'une de l'autre par rapport à $x = 0.25$, de sorte que le témoin dans la population change de signe exactement en $0.25$. Ci-dessous, nous estimons le témoin à partir de nos échantillons sur une grille et le traçons en regard des deux densités. Nous affichons également $\mathbb{E}_P g - \mathbb{E}_Q g$ pour le témoin non normalisé $g = \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}\rangle$, qui vaut $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 = \textrm{MMD}^2$, estimé ici en incluant les paires diagonales.

<!--en:fe350ea2-->
Comme attendu, le témoin est strictement positif là où $P$ a une densité plus élevée et strictement négatif là où $Q$ l'emporte, franchissant zéro près de $x = 0.25$ (avec $1{,}000$ points par échantillon, le point d'annulation fluctue d'un ou deux dixièmes d'une exécution à l'autre). L'écart affiché concorde avec l'estimation sans biais de la cellule précédente à environ $0.001$ près, le léger écart provenant des paires diagonales.

<!--en:02706763-->
Les queues de la courbe du témoin révèlent un phénomène encore plus important que ce changement de signe. Pour réduire l'écart $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$, un modèle génératif doit pousser chacun de ses échantillons vers le haut le long de $g$ : la pente du témoin évaluée en un échantillon du modèle constitue donc le signal de gradient que reçoit cet échantillon. Entre les deux courbes en cloche, le témoin est raide et exerce une forte attraction vers les données. À quelques échelles de longueur dans les queues, en revanche, le témoin s'aplatit vers zéro, privant presque totalement de gradient tout échantillon éloigné du modèle. Nous observons ici la colonne $\textrm{MMD}^2$ du tableau d'ouverture du point de vue d'un échantillon individuel.

<!--en:62baba5f-->
La MMD à noyau fixe joue par conséquent deux rôles distincts en pratique : celui d'un test non paramétrique à deux échantillons, et celui d'un objectif d'entraînement pour modèles génératifs qui évite l'optimisation antagoniste :cite:`Li.Swersky.Zemel.2015`. À titre d'exemple, la distance d'Inception à noyau (kernel inception distance) employée pour évaluer les générateurs d'images (:numref:`sec_dcgan`) n'est autre que l'estimateur sans biais de la MMD appliqué aux caractéristiques profondes d'images avec un noyau cubique. Choisir soigneusement l'échelle de longueur $\ell$ est essentiel : pour $\ell = 1$, la pente en $d = 8$ s'effondrait à $7 \times 10^{-5}$ (l'exercice :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`b explore des échelles plus grandes). En pratique, on fixe souvent $\ell$ à la médiane des distances par paires entre échantillons, ou l'on additionne plusieurs noyaux RBF à différentes échelles de longueur, stratégie adoptée lors de l'entraînement d'un *générateur* de GAN par MMD à la :numref:`sec_gan_objectives`.

<!--en:6da0e5db-->
## Transport optimal et distance de Wasserstein

<!--en:df8d0bff-->
Une colonne du tableau d'ouverture ne s'est jamais aplatie. $W_1$ a conservé une pente constante égale à $1$ parce qu'elle intègre la géométrie de l'espace sous-jacent, que les f-divergences ignorent et qu'un noyau fixe ne perçoit que localement. Au sens de $W_1$, la masse ponctuelle $\delta_{0.01}$ est proche de $\delta_0$ tout simplement parce que sa masse n'a besoin de parcourir qu'une distance de $0.01$. L'idée remonte à 1781, lorsque Gaspard Monge demanda comment déplacer un tas de terre vers un remblai de même volume en fournissant le moindre travail total. Ce travail minimal constitue une mesure naturelle de l'éloignement entre deux lois.

<!--en:62e979c0-->
### Plans de transport

<!--en:e63a891a-->
Considérons deux lois discrètes portées par les six points $0, 1, \ldots, 5$ de la droite réelle, $P$ étant concentrée à gauche et $Q$ à droite, comme l'illustre le panneau supérieur gauche de la :numref:`fig_mdl-ot-transport-plan`. Pour remodeler $P$ en $Q$, nous devons préciser quelle quantité de masse se déplace de chaque source $x$ vers chaque destination $y$. Un tel *plan de transport* est une loi conjointe $\gamma$ sur les couples $(x, y)$ dont les lois marginales sont $P$ et $Q$ : la masse totale quittant chaque point $x$ est égale à $P(x)$ et la masse totale arrivant en chaque point $y$ est égale à $Q(y)$. En théorie des probabilités, un plan de transport est également appelé un *couplage* de $P$ et de $Q$. La **distance de Wasserstein-1**, aussi appelée *distance du terrassier* (earth mover's distance), est la distance moyenne minimale parcourue parmi tous les plans valides. En notant $\Pi(P, Q)$ l'ensemble des couplages de $P$ et de $Q$ sur $\mathbb{R}^n$ admettant des moments d'ordre un finis,

<!--en:7ac359f7-->
L'indice $1$ renvoie à la puissance première de la distance ; nous rencontrerons sous peu la variante à distance quadratique $W_2$. Entre deux masses ponctuelles $\delta_0$ et $\delta_d$, un seul plan est possible, celui qui déplace toute la masse de $0$ vers $d$, d'où $W_1(\delta_0, \delta_d) = |d|$, avec un gradient égal à $\pm 1$ pour $d \neq 0$. Pour les deux gaussiennes décalées du tableau d'ouverture, translater chaque point de $d$ constitue un plan valide de coût $d$, et aucun plan ne peut faire mieux puisque $\mathbb{E}_\gamma|x - y| \geq |\mathbb{E}_\gamma[x - y]| = d$ pour tout couplage $\gamma$. Dans les deux cas, $W_1$ restitue exactement la séparation $d$ elle-même, fournissant le signal de gradient net qui fait défaut aux f-divergences.

<!--en:ea3eaca1-->
![Transport sur la droite. En haut à gauche : un plan de transport entre deux lois sur six points ; chaque ruban achemine de la masse d'un point de $P$ (en haut) vers un point de $Q$ (en bas), avec une largeur proportionnelle à la masse déplacée. En bas à gauche : les fonctions de répartition de $P$ et de $Q$ ; l'aire grisée qui les sépare vaut $1.7$. À droite : pour deux masses ponctuelles distantes de $d$, la divergence de Jensen-Shannon (en nats) reste plate à $\log 2$, tandis que $W_1$ (dans les unités de $x$) croît linéairement avec $d$.](../img/mdl-it-ot-transport-plan.svg)

<!--en:56cebc27-->
### Dualité de Kantorovich-Rubinstein

<!--en:b28f6b41-->
En tant que recette de calcul, l':eqref:`eq_mdl-w1-primal` paraît intimidante : elle minimise sur des lois conjointes $\gamma$, qu'il est déjà malaisé de paramétrer à partir d'échantillons. Sur des ensembles finis de points, il s'agit pourtant d'un problème d'optimisation familier : un programme linéaire. Les inconnues sont les coefficients du plan, et tant le coût de transport que les contraintes marginales sont linéaires en ces coefficients. Or tout programme linéaire admet un problème *dual* qui maximise sur des multiplicateurs associés à ses contraintes (:numref:`subsec_mdl-dual-problem`). Dans le cas du transport optimal, le dual remplace la recherche sur des lois conjointes par une maximisation portant sur une unique fonction, et c'est cette reformulation qui rend $W_1$ exploitable en apprentissage profond.

<!--en:48bd65fc-->
**Proposition (dualité de Kantorovich-Rubinstein).** *Pour deux lois $P$ et $Q$ sur $\mathbb{R}^n$ admettant des moments d'ordre un finis,*

<!--en:fdaf3b32-->
*où le supremum porte sur toutes les fonctions $g$ 1-lipschitziennes, c'est-à-dire vérifiant $|g(x) - g(y)| \leq \|x - y\|$ pour tous $x, y$.*

<!--en:55b965d2-->
Un infimum sur des couplages s'est mué en un supremum sur une seule fonction test : $W_1$ est exactement l'IPM de l':eqref:`eq_mdl-ipm-def` prise sur les fonctions de pente au plus égale à $1$, soit la troisième classe annoncée plus haut. Un auditeur 1-lipschitzien ne peut pas effectuer de sauts brusques ; il ne peut donc pas mémoriser individuellement les points d'un échantillon comme le fait une fonction indicatrice. Mais, contrairement aux fonctions bornées ou aux noyaux RBF, il peut croître sans borne, satisfaisant ainsi notre seconde exigence. Sur les deux gaussiennes décalées du tableau d'ouverture, par exemple, $g(x) = -x$ est 1-lipschitzienne et a pour espérances $0$ sous $P$ et $-d$ sous $Q$, atteignant un écart égal à $d = W_1(P, Q)$. Mieux encore, son gradient pointe partout vers les données avec une norme égale à $1$, quelle que soit la distance séparant un échantillon du modèle des données.

<!--en:b4d4c1bf-->
Puisqu'un réseau de neurones peut approcher une telle fonction test, le **WGAN** :cite:`Arjovsky.Chintala.Bottou.2017` optimise directement l'objectif dual de l':eqref:`eq_mdl-kr-dual`, en confiant le rôle de $g$ à un critique neuronal contraint à être approximativement 1-lipschitzien. La :numref:`sec_gan_objectives` compare cet objectif à d'autres pertes antagonistes et entraîne un tel critique, dont une pénalité de gradient attire la pente vers un. La :numref:`sec_gan_convergence` montre pourquoi des variantes ultérieures centrent plutôt leur pénalité en zéro : une pénalité qui privilégie une pente unité continue de pousser un générateur qui épouse déjà les données, tandis qu'une pénalité centrée en zéro se contente de maintenir petit le gradient du critique aux points échantillonnés, sans imposer de contrainte de Lipschitz. Gardez à l'esprit que lorsqu'un critique n'est qu'approximativement lipschitzien et restreint à une architecture neuronale, la valeur qu'il renvoie n'est plus exactement égale à $W_1$.

<!--en:676af8d2-->
### Transport sur la droite

<!--en:8e8faf6f-->
Nous démontrons la dualité de Kantorovich-Rubinstein en dimension un, où le raisonnement livre en prime une formule explicite ne nécessitant aucune optimisation ; :citet:`Peyre.Cuturi.2019` en donnent la démonstration en dimension supérieure. L'intuition consiste simplement à compter quelle quantité de masse franchit chaque point $t \in \mathbb{R}$. À gauche de $t$ ($t$ compris), $P$ concentre une masse $F_P(t)$ et $Q$ une masse $F_Q(t)$ ; tout plan de transport valide doit donc faire traverser $t$ à une masse d'au moins $|F_P(t) - F_Q(t)|$. De plus, une parcelle déplacée de $x$ vers $y$ franchit tous les points $t$ situés entre $x$ et $y$, si bien que la distance $|x - y|$ qu'elle parcourt est égale à la longueur de l'intervalle des points franchis. En sommant sur toutes les parcelles, le coût total de transport est l'intégrale par rapport à $t$ de la masse totale qui traverse $t$.

<!--en:02e24dd9-->
**Proposition ($W_1$ sur la droite).** *Pour deux lois $P$ et $Q$ sur $\mathbb{R}$ de fonctions de répartition $F_P$, $F_Q$ et de moments d'ordre un finis,*

<!--en:fbeadf87-->
*de sorte que la dualité de Kantorovich-Rubinstein est vérifiée sur la droite réelle.*

<!--en:e6036242-->
**Démonstration.** *Étape 1 : tout plan coûte au moins l'aire comprise entre les fonctions de répartition.* Pour $(X, Y) \sim \gamma$, écrivons $|X - Y| = \int \mathbf{1}(t \textrm{ lies between } X \textrm{ and } Y)\, dt$. Comme l'intégrande est positif ou nul, nous pouvons intervertir espérance et intégration :

<!--en:7addd8a0-->
L'étape clé consiste à simplifier la différence figurant sous la dernière intégrale. En ajoutant et en retranchant $\gamma(X \leq t, Y \leq t)$, nous obtenons $\gamma(X \leq t < Y) - \gamma(Y \leq t < X) = \gamma(X \leq t) - \gamma(Y \leq t) = F_P(t) - F_Q(t)$, puisque $\gamma$ a pour lois marginales $P$ et $Q$. Ainsi, tout plan de transport coûte au moins $\int |F_P - F_Q|$.

<!--en:7ed0c138-->
*Étape 2 : un plan particulier atteint ce minorant.* Apparions directement les quantiles : envoyons le premier décile de $P$ sur le premier décile de $Q$, et ainsi de suite le long de la droite. Formellement, soit $U$ une variable uniforme sur $(0, 1)$ et posons $X = F_P^{-1}(U)$ et $Y = F_Q^{-1}(U)$, où la fonction quantile $F^{-1}(\lambda) = \inf\{x : F(x) \geq \lambda\}$ pour $\lambda \in (0, 1)$ vérifie $F^{-1}(\lambda) \leq t$ si et seulement si $\lambda \leq F(t)$. Cela définit bien un couplage valide car $\Pr(X \leq t) = \Pr(U \leq F_P(t)) = F_P(t)$, et de même pour $Y$. Nous l'appelons le *plan monotone*, puisque $X$ et $Y$ croissent ensemble. Sous ce couplage, $\gamma(X \leq t < Y) = \Pr\big(F_Q(t) < U \leq F_P(t)\big)$ et $\gamma(Y \leq t < X) = \Pr\big(F_P(t) < U \leq F_Q(t)\big)$. En tout point $t$, l'une au moins de ces deux probabilités est nulle, ce qui signifie que le plan monotone n'envoie jamais de masse dans les deux sens à travers un même point. L'inégalité de l'étape 1 devient dès lors une égalité : le coût minimal de transport est égal à l'aire comprise entre les fonctions de répartition.

<!--en:3f1db409-->
*Étape 3 : aucune fonction test 1-lipschitzienne ne dépasse le coût d'un plan.* Cet argument de *dualité faible* vaut en toute dimension. Pour toute fonction 1-lipschitzienne $g$ et tout couplage $\gamma$, on a point par point $g(x) - g(y) \leq \|x - y\|$ ; le passage à l'espérance sous $\gamma$ donne immédiatement $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \leq \mathbb{E}_\gamma\|x - y\|$ (à rapprocher de la dualité faible de la :numref:`subsec_mdl-dual-problem`).

<!--en:6d8fa4e2-->
*Étape 4 : une fonction test 1-lipschitzienne atteint l'aire.* Il suffit de considérer les fonctions de la forme $g(x) = g(0) + \int_0^x g'(t)\, dt$ avec $|g'| \leq 1$ : une telle fonction $g$ est 1-lipschitzienne, et l'étape 3 majore déjà toutes les autres. La constante $g(0)$ s'élimine dans $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$. En réécrivant $\int_0^X g'(t)\,dt = \int_0^{\infty} g'(t)\, \mathbf{1}(X > t)\, dt - \int_{-\infty}^0 g'(t)\, \mathbf{1}(X \leq t)\, dt$ puis en intervertissant espérance et intégration (ce que justifie le théorème de Fubini de la :numref:`sec_mdl-integral_calculus`, compte tenu de la finitude des moments d'ordre un), il vient

<!--en:f843a4f9-->
Choisir $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ transforme le membre de droite en $\int |F_P(t) - F_Q(t)|\, dt$. En réunissant les quatre étapes, le supremum sur les fonctions 1-lipschitziennes est au moins égal à l'aire (étape 4) et au plus égal au coût minimal d'un plan (étape 3), lequel est lui-même égal à l'aire (étapes 1 et 2). $\blacksquare$

<!--en:482e27b2-->
Sur la droite réelle, $W_1$ n'est donc rien d'autre que l'aire comprise entre les deux fonctions de répartition, et pour deux échantillons de même taille elle se réduit à la différence absolue moyenne des valeurs triées (exercice :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`a). Il est remarquable qu'un programme linéaire complet se simplifie aussi nettement. Vérifions cette réduction sur l'exemple à six points de la :numref:`fig_mdl-ot-transport-plan`. Sur les cinq intervalles séparant des atomes adjacents, les écarts entre fonctions de répartition valent $0.25$, $0.35$, $0.5$, $0.35$ et $0.25$, dont la somme vaut $1.7$, soit l'aire grisée sur la figure. Le code ci-dessous calcule $W_1$ de trois manières : en sommant les cinq écarts des fonctions de répartition, en résolvant le programme linéaire à $36$ variables sur les matrices de transport $6 \times 6$ de sommes par ligne $p$ et par colonne $q$, et en construisant le plan monotone de l'étape 2 (où chaque trajet achemine le chevauchement des intervalles quantiles correspondants) puis en évaluant son coût. Enfin, il vérifie si le programme linéaire a renvoyé le plan monotone.

<!--en:3c91e9d7-->
Les trois méthodes s'accordent sur $W_1 = 1.7$ : sommer cinq écarts entre fonctions de répartition donne exactement le même résultat que résoudre un programme linéaire à $36$ variables. La dernière ligne réserve toutefois une petite surprise : le programme linéaire n'a pas renvoyé le plan monotone. Il a trouvé un autre plan ayant exactement le même coût, qui lui non plus ne déplace aucune masse vers la gauche.

<!--en:cd005b0d-->
Le plan optimal pour $W_1$ n'est donc pas unique ici, et la raison se repère aisément. Comme $F_P \geq F_Q$ partout, aucune masse n'a jamais besoin de se déplacer vers la gauche. Pour *tout* plan déplaçant la masse uniquement vers la droite ($y \geq x$), on a $|x - y| = y - x$, de sorte que son coût total est égal à la différence des deux moyennes, $3.35 - 1.65 = 1.7$, indépendamment de la manière dont les trajets se croisent. Le plan monotone représenté sur la figure n'est que l'un des nombreux plans tout aussi optimaux.

<!--en:8efc7206-->
Deux outils rencontrés ailleurs dans ce livre remplacent la distance absolue par son carré : la distance de Fréchet Inception servant à évaluer les générateurs d'images (:numref:`sec_dcgan`), et le transport optimal par mini-lots en *flow matching*, qui apparie bruit et données en minimisant la distance quadratique (:numref:`sec_mdl-flow-matching-transport`). La **distance de Wasserstein-2** prend la moyenne de la distance au carré avant d'en extraire la racine carrée : $W_2(P, Q) = \big(\inf_{\gamma} \mathbb{E}_\gamma \|x - y\|^2\big)^{1/2}$. Sous un coût quadratique, croiser deux rubans de transport coûte toujours strictement plus cher que les décroiser, si bien que sur la droite le plan monotone devient l'*unique* optimum (exercice :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d). Entre deux gaussiennes unidimensionnelles de moyennes $\mu_1, \mu_2$ et d'écarts-types $\sigma_1, \sigma_2$, elle s'évalue explicitement en $W_2^2 = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$ (exercice :exref:`ex_mdl-test-functions-transport-w2-gaussians`a). La distance de Fréchet Inception est la généralisation multivariée de cette formule appliquée à des gaussiennes ajustées sur des caractéristiques d'images, les matrices de covariance remplaçant les variances.

<!--en:9b825899-->
### Régularisation entropique et itérations de Sinkhorn

<!--en:d4fd933b-->
Cette sous-section peut être omise en première lecture. Au-delà de la dimension un, il n'existe en général aucune formule explicite par fonctions de répartition, et le programme linéaire portant sur $N$ points de chaque côté compte $N^2$ variables. La méthode classique pour rendre le transport optimal rapide et dérivable est la **régularisation entropique** :cite:`Cuturi.2013` : étant donné une matrice de coûts $\mathbf{C}$ et un coefficient de régularisation $\varepsilon > 0$, nous ajoutons $\varepsilon \sum_{ij} \gamma_{ij} (\log \gamma_{ij} - 1)$ au coût de transport $\sum_{ij} \gamma_{ij} C_{ij}$. Comme tout plan valide vérifie $\sum_{ij}\gamma_{ij} = 1$, ce terme supplémentaire vaut $-\varepsilon$ fois l'entropie de $\gamma$ à une constante additive près ; il pénalise les plans qui concentrent toute leur masse sur quelques trajets étroits. C'est la régularisation entropique qui a fait du transport optimal une fonction de perte utilisable en apprentissage profond, permettant d'entraîner des modèles génératifs directement sur des coûts de transport régularisés :cite:`Genevay.Peyre.Cuturi.2018`.

<!--en:f28246a0-->
Fait remarquable, le problème régularisé se résout presque sous forme explicite. En formant le lagrangien (:numref:`subsec_mdl-dual-problem`) avec un multiplicateur $\xi_i$ pour chaque contrainte de somme par ligne $\sum_j \gamma_{ij} = p_i$ et un multiplicateur $\zeta_j$ pour chaque contrainte de somme par colonne $\sum_i \gamma_{ij} = q_j$, puis en annulant la dérivée par rapport à $\gamma_{ij}$, nous obtenons $C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$, soit $\gamma_{ij} = e^{-(C_{ij} - \xi_i - \zeta_j)/\varepsilon}$. Chaque trajet transporte une masse qui décroît exponentiellement avec l'excès de son coût $C_{ij}$ par rapport à $\xi_i + \zeta_j$, mesuré en unités de $\varepsilon$. Sous forme matricielle,

<!--en:4fe4f3a8-->
où $\mathbf{a} = e^{\boldsymbol{\xi}/\varepsilon}$ et $\mathbf{b} = e^{\boldsymbol{\zeta}/\varepsilon}$ sont des vecteurs d'échelle à coefficients strictement positifs. Le plan régularisé n'est autre que le *noyau de Gibbs* $\mathbf{K}$ (une matrice de poids strictement positifs, sans rapport avec les noyaux de la MMD), remis à l'échelle ligne par ligne et colonne par colonne. Il ne reste plus qu'à déterminer $\mathbf{a}$ et $\mathbf{b}$, or chaque famille de contraintes marginales fixe l'un des deux : à $\mathbf{b}$ fixé, poser $\mathbf{a} = \mathbf{p} / (\mathbf{K}\mathbf{b})$ (élément par élément) impose les sommes par ligne $\mathbf{p}$ ; à $\mathbf{a}$ fixé, poser $\mathbf{b} = \mathbf{q} / (\mathbf{K}^\top \mathbf{a})$ impose les sommes par colonne $\mathbf{q}$.

<!--en:9149ad5e-->
Les **itérations de Sinkhorn** alternent ces deux mises à jour, actualisant $\mathbf{b}$ puis $\mathbf{a}$ jusqu'à ce que les deux marges soient respectées. Après la mise à jour de $\mathbf{a}$, les sommes par ligne sont exactes ; nous arrêtons donc dès que les sommes par colonne coïncident avec $\mathbf{q}$ à $10^{-9}$ près. Chaque étape ne requiert que deux produits matrice-vecteur, ce qui rend l'algorithme rapide sur GPU et élémentaire à dériver par rétropropagation. Ci-dessous, nous rapportons le *coût entropique*, c'est-à-dire le coût de transport $\sum_{ij} (\gamma_\varepsilon)_{ij} C_{ij}$ du plan régularisé (sans la pénalité d'entropie). Lorsque $\varepsilon \to 0$, ce coût tend vers l'optimum exact non régularisé, mais la convergence ralentit considérablement :cite:`Peyre.Cuturi.2019` et les éléments de $\mathbf{K}$ peuvent subir un soupassement numérique ; les implémentations de production travaillent par conséquent dans l'espace logarithmique sur $\log \mathbf{a}$ et $\log \mathbf{b}$ (exercice :exref:`ex_mdl-divergences-distances-sinkhorn-divergences`b).

<!--en:cbf52298-->
Pour apprécier jusqu'où il faut réduire $\varepsilon$, et combien un petit $\varepsilon$ devient coûteux, appliquons Sinkhorn à l'exemple à six points muni du coût quadratique $C_{ij} = (x_i - x_j)^2$, pour lequel le plan monotone de la :numref:`fig_mdl-ot-transport-plan` est l'unique optimum et ses dix trajets actifs ont pour coût $W_2^2 = 3.5$. La cellule ci-dessous vérifie cet optimum par programmation linéaire et exécute Sinkhorn pour trois valeurs de $\varepsilon$, en affichant le nombre d'itérations, le coût entropique et le nombre de trajets transportant une masse supérieure à $10^{-3}$.

<!--en:94d64b0f-->
Le programme linéaire confirme $W_2^2 = 3.5$. Pour $\varepsilon = 2$, le plan régularisé étale la masse de chaque source sur de nombreuses destinations ($25$ des $36$ trajets transportent plus de $10^{-3}$), ce qui porte le coût à $4.06$. Pour $\varepsilon = 0.5$, le plan se resserre sur $14$ trajets actifs avec un coût de $3.57$. Dès $\varepsilon = 0.1$, seuls subsistent les dix trajets du plan monotone, et le coût atteint $3.50002$, à moins de $2 \times 10^{-5}$ de l'optimum exact. Sur les cartes de chaleur, un ruban flou s'affine jusqu'à former un escalier net. L'échelle naturelle de $\varepsilon$ est l'écart de coût entre trajets concurrents, qui est d'ordre $1$ sur cette grille ; fixer $\varepsilon$ au dixième de cette échelle restitue fidèlement l'optimum.

<!--en:5fddf6d5-->
Le nombre d'itérations révèle toutefois le revers de la médaille. Sinkhorn n'a eu besoin que d'environ $50$ itérations pour $\varepsilon = 2$ et d'environ $190$ pour $\varepsilon = 0.5$, mais de près de $150{,}000$ pour $\varepsilon = 0.1$. Diviser $\varepsilon$ par cinq a multiplié le volume de calcul par plus de $800$. Les itérations de Sinkhorn ne sont rapides que lorsqu'on peut se contenter d'un plan de transport légèrement flou (l'exercice :exref:`ex_mdl-test-functions-transport-sinkhorn-iterations`b suit quantitativement cette croissance).

<!--en:29740e0e-->
## Noyaux fixes et critiques entraînés

<!--en:e1d1b7f4-->
La MMD et $W_1$ se partagent équitablement nos deux exigences. Un noyau fixe définit une classe de fonctions restreinte et lisse : la MMD se ramène à trois moyennes empiriques, et son erreur d'estimation sur $N$ points décroît en $O(N^{-1/2})$ en *toute* dimension :cite:`Gretton.Borgwardt.Rasch.ea.2012`. Les noyaux n'échappent malheureusement pas pour autant au fléau de la dimension. La vitesse de décroissance de l'erreur est indépendante de la dimension, mais l'amplitude du signal ne l'est pas : avec un noyau fixe, la MMD théorique entre deux lois données a tendance à diminuer lorsque la dimension augmente :cite:`Ramdas.Reddi.Poczos.ea.2015`, raison pour laquelle la distance d'Inception à noyau et les pertes MMD sont calculées sur des caractéristiques apprises plutôt que sur des pixels bruts. Un noyau fixe perd également de vue les données au-delà de quelques échelles de longueur. À l'inverse, les fonctions 1-lipschitziennes fournissent un gradient régulier quel que soit l'éloignement, ce qui est précisément ce dont a besoin un modèle encore loin de ses données. Toutefois, bien qu'elles ne puissent pas sauter comme des indicatrices, la classe de toutes les fonctions 1-lipschitziennes demeure immense en grande dimension : pour deux échantillons en dimension $n > 2$, l'erreur empirique sur $W_1$ ne décroît qu'en $O(N^{-1/n})$ :cite:`Weed.Bach.2019`. En dimension $100$, diviser par deux cette erreur d'estimation exigerait $2^{100}$ fois plus de données. Personne n'estime $W_1$ directement à partir d'échantillons de grande dimension de cette façon : un critique de WGAN effectue plutôt sa recherche sur une classe beaucoup plus restreinte de réseaux de neurones, tandis que les itérations de Sinkhorn traitent des problèmes d'appariement discrets de taille modérée.

<!--en:1ef58726-->
Les noyaux comme les critiques antagonistes commencent par tirer des échantillons du modèle. Or, pour certains modèles génératifs, l'échantillonnage constitue lui-même le goulet d'étranglement, et la :numref:`sec_mdl-scores` examine comment comparer deux lois sans tirer le moindre échantillon du modèle.

<!--en:30ac03ff-->
## Résumé

<!--en:60807c25-->
Le chevauchement des queues ne sauve pas les f-divergences : lorsque deux gaussiennes réduites sont séparées de huit écarts-types, tant la divergence de Jensen-Shannon que la variation totale présentent des pentes de l'ordre de $10^{-4}$. Les métriques de probabilité intégrales contournent les rapports de densités en comparant la manière dont $P$ et $Q$ moyennent une classe de fonctions test, le choix de cette classe gouvernant à la fois l'efficacité d'échantillonnage et la portée géométrique de la métrique. Les fonctions test linéaires en des caractéristiques fixes donnent la MMD, distance entre les vecteurs de caractéristiques moyennes : elle s'évalue explicitement sous la forme de trois moyennes de noyau sans critique à entraîner, et s'estime à la vitesse $O(N^{-1/2})$ quelle que soit la dimension, bien que la MMD elle-même tende à diminuer lorsque la dimension croît et qu'un noyau RBF devienne aveugle au-delà de quelques échelles de longueur. Les fonctions de pente au plus égale à un donnent $W_1$, le coût minimal masse fois distance nécessaire pour transporter $P$ vers $Q$, qui conserve une pente égale à un à tout éloignement et fonde le critique du GAN de Wasserstein. En dimension un, $W_1$ se réduit à l'aire comprise entre les deux fonctions de répartition ; en dimension supérieure, elle requiert soit un critique entraîné, soit, sur de petits problèmes discrets, des itérations de Sinkhorn avec régularisation entropique.

<!--en:2294243a-->
## Exercices

<!--en:f1169e0a-->
1. [code] **MMD sous forme explicite.** Utilisez l'intégrale gaussienne de l':eqref:`eq_mdl-rbf-gaussian-integral` pour le noyau RBF d'échelle de longueur $\ell$, avec $P = \mathcal{N}(0, 1)$ et $Q = \mathcal{N}(d, 1)$.
    1. Montrez que $\textrm{MMD}^2 = \frac{2\ell}{\sqrt{\ell^2 + 2}}
       \big(1 - e^{-d^2/(2(\ell^2 + 2))}\big)$, et vérifiez que $\ell = 1$ redonne la colonne $\textrm{MMD}^2$ du tableau d'ouverture. Quelle échelle de longueur maximise $\textrm{MMD}^2$ pour de petits décalages $d$ ? Que se passe-t-il lorsque $\ell \to 0$ et lorsque $\ell \to \infty$ ?
    1. Évaluez la pente par rapport à $d$ en $d = 8$ pour $\ell = 1$, $4$ et $16$. Que disent ces trois valeurs quant au choix de l'échelle de longueur pour un modèle qui démarre loin de ses données ?
   :exlabel:`ex_mdl-divergences-distances-q-mathcaln-delta`

<!--en:4ee24eea-->
1. [code] **Transport unidimensionnel.** ● Sur la droite réelle, $W_1$ est l'aire comprise entre les fonctions de répartition selon l':eqref:`eq_mdl-w1-cdf`.
    1. Pour deux lois empiriques portées par des échantillons $x_1, \ldots, x_N$ et $y_1, \ldots, y_N$ de même taille, utilisez le plan monotone de la démonstration pour montrer que $W_1 = \tfrac{1}{N} \sum_i |x_{(i)} - y_{(i)}|$, la différence absolue moyenne des valeurs triées. Vérifiez cette formule face au programme linéaire de l'exemple à six points sur deux échantillons aléatoires de taille $7$.
    1. Calculez la distance $W_1$ par tri d'échantillons entre `x_p` et `y_shift` ainsi qu'entre `x_p` et `y_same` de l'expérience sur la MMD. Faites-en ensuite la moyenne sur $20$ paires d'échantillons indépendants de taille $N$ tirés selon $\mathcal{N}(0, 1)$, pour $N \in \{10^2, 10^3, 10^4\}$, et déterminez sa vitesse de décroissance. L'estimation n'est jamais strictement négative. Pourquoi cela exclut-il l'absence de biais lorsque $P = Q$ ?
    1. Remplacez `q_w` par $(0.40, 0.05, 0.05, 0.10, 0.10, 0.30)$, de sorte que les deux fonctions de répartition se croisent, et réexécutez la cellule qui calcule $W_1$. Construisez la fonction test $g$ vérifiant $g(0) = 0$ et de pente $\textrm{sign}\big(F_Q(t) - F_P(t)\big)$ entre atomes voisins, comme à l'étape 4 de la démonstration, puis vérifiez que $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ est égal à la valeur du programme linéaire. Pour chaque trajet $(i, j)$ transportant une masse non nulle dans la solution `plan_lp` du programme linéaire, comparez $g(x_i) - g(x_j)$ à $|x_i - x_j|$. Pourquoi ces deux quantités doivent-elles coïncider sur chacun de ces trajets pour tout plan optimal et toute fonction test optimale ?
    1. *Unicité sous le coût quadratique.* Supposons qu'un plan déplace de la masse de $x$ vers $y'$ et de $x'$ vers $y$, avec $x < x'$ et $y < y'$, de sorte que les deux rubans se croisent. Montrez que sous le coût quadratique, envoyer la même masse de $x$ vers $y$ et de $x'$ vers $y'$ économise $2(x' - x)(y' - y)$ par unité de masse, et déduisez-en que le plan monotone est l'unique plan optimal. Qu'économise ce même échange sous le coût $|x - y|$ lorsque les quatre déplacements vont vers la droite ? Trouvez deux rubans qui se croisent dans `plan_lp`, le plan renvoyé par le programme linéaire sur l'exemple à six points, et vérifiez-y votre réponse.
   :exlabel:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`

<!--en:fbd0a3ed-->
1. **Critiques optimaux sur la droite.** L'étape 4 de la démonstration de l':eqref:`eq_mdl-w1-cdf` montre qu'une fonction test de pente $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ atteint $W_1$.
    1. Pour $P = \mathcal{N}(0, 1)$ et $Q = \mathcal{N}(d, 1)$ avec $d > 0$, montrez que $F_P > F_Q$ partout, de sorte que l'étape 4 renvoie $g(x) = -x$, le critique trouvé par inspection dans le texte.
    1. Pour $P = \mathcal{N}(0, 1)$ et $Q = \mathcal{N}(0, 4)$, montrez que les deux fonctions de répartition ne se croisent qu'en $0$, que $g(x) = -|x|$ est optimal et que $W_1 = \sqrt{2/\pi} \approx 0.80$. (Pour $X \sim \mathcal{N}(0, \sigma^2)$, $\mathbb{E}|X| = \sigma\sqrt{2/\pi}$.) Le noyau linéaire renvoyait $0$ sur cette paire. Dans quel sens le critique déplace-t-il les échantillons de $Q$ ?
    1. Soient $P = \tfrac12 \delta_0 + \tfrac12 \delta_3$ et $Q = \tfrac12 \delta_1 + \tfrac12 \delta_3$. Déterminez $W_1(P, Q)$ et décrivez tous les critiques optimaux de la forme employée à l'étape 4. Montrez ensuite qu'en général, un tel critique est optimal si et seulement si $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ pour presque tout $t$ tel que $F_P(t) \neq F_Q(t)$, c'est-à-dire aux points que la masse doit traverser, tandis que sa pente ailleurs est libre.
    1. Un critique de WGAN est souvent entraîné avec une pénalité portant sur $(|g'(x)| - 1)^2$ en des points $x$ situés entre les données et les échantillons engendrés :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017`. Expliquez ce choix à l'aide de la question (c). Quels critiques sont optimaux lorsque $P = Q$, et lesquels d'entre eux la pénalité privilégie-t-elle ? La :numref:`sec_gan_convergence` montre les conséquences qui en découlent pour l'entraînement.
   :exlabel:`ex_mdl-test-functions-transport-optimal-critics`

<!--en:c17f05cf-->
1. [code] **Distance $W_2$ entre gaussiennes et distance de Fréchet.** Sur la droite, le plan monotone $X = F_P^{-1}(U)$, $Y = F_Q^{-1}(U)$ est optimal pour le coût quadratique.
    1. Montrez que pour $P = \mathcal{N}(\mu_1, \sigma_1^2)$ et $Q = \mathcal{N}(\mu_2, \sigma_2^2)$, le plan monotone s'écrit $Y = \mu_2 + (\sigma_2/\sigma_1)(X - \mu_1)$, et déduisez-en que $W_2^2(P, Q) = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$. Avec ce même plan, retrouvez $W_1 = |\mu_1 - \mu_2|$ à variances égales, soit la colonne $W_1$ du tableau d'ouverture.
    1. Prenons les deux écarts-types égaux à $\sigma$ et les moyennes distantes de $d$. On a alors $W_2^2 = d^2$ pour tout $\sigma$, tandis que la divergence KL entre les deux gaussiennes vaut $d^2/(2\sigma^2)$. Que renvoient ces deux quantités lorsque $\sigma \to 0$, c'est-à-dire lorsque les gaussiennes deviennent les masses ponctuelles du :numref:`tab_mdl-point-mass-table` ?
    1. Dans $\mathbb{R}^n$, le carré de la distance $W_2$ entre $\mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ et $\mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ est le carré de la *distance de Fréchet* $\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|^2 + \textrm{tr}\big(\boldsymbol{\Sigma}_1 + \boldsymbol{\Sigma}_2 - 2\,(\boldsymbol{\Sigma}_1^{1/2} \boldsymbol{\Sigma}_2 \boldsymbol{\Sigma}_1^{1/2})^{1/2}\big)$ :cite:`Dowson.Landau.1982`. Vérifiez que cette formule se réduit à celle de la question (a) lorsque $n = 1$ et, pour des matrices de covariance diagonales, à la somme sur les coordonnées de l'expression de (a). Démontrez directement le cas diagonal : comme le coût quadratique se décompose en une somme sur les coordonnées, aucun plan ne coûte moins que la somme des optima coordonnée par coordonnée, et la réunion des plans monotones de chaque coordonnée atteint cette borne.
    1. La distance de Fréchet Inception ajuste une gaussienne à chacune de deux lois de caractéristiques et renvoie le carré de la distance de Fréchet entre ces deux ajustements. Soit $P$ le mélange $0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$ et soit $Q = \mathcal{N}(-0.8, 3.72)$, qui possède la même moyenne et la même variance. Quelle est la distance de Fréchet entre les deux ajustements ? Estimez $W_2^2(P, Q)$ à partir de $10^5$ tirages triés de chacune des deux lois (vous devriez trouver environ $0.63$). Que certifie une distance de Fréchet nulle, et que ne certifie-t-elle pas ?
   :exlabel:`ex_mdl-test-functions-transport-w2-gaussians`

<!--en:f58c2eb6-->
1. [code] **Transport entropique et divergences de Sinkhorn.** ●● Régularisez le programme linéaire de transport de l'exemple à six points par la divergence par rapport au plan indépendant :

   $$
   \textrm{OT}_\varepsilon(P, Q) = \min_{\gamma}\, \sum_{i, j} \gamma_{ij} C_{ij}
   + \varepsilon\, D_{\textrm{KL}}\big(\gamma \,\|\, p\, q^\top\big),
   $$

   où $\gamma$ parcourt l'ensemble des plans de sommes par ligne $p$ et de sommes par colonne $q$.
    1. Montrez que $D_{\textrm{KL}}(\gamma \,\|\, p\, q^\top) = -H(\gamma) + H(P) + H(Q)$ pour tout plan de ce type, où $H$ désigne l'entropie, de sorte que `sinkhorn` renvoie le minimiseur. Montrez que $\textrm{OT}_\varepsilon(P, Q) \to \sum_{i, j} p_i q_j C_{ij}$ lorsque $\varepsilon \to \infty$, et que $\textrm{OT}_\varepsilon(P, P) > 0$ pour tout $\varepsilon > 0$ sauf si $P$ est une masse ponctuelle. Avec $C_{ij} = |x_i - x_j|$, montrez que les lois $P$ portées par les atomes qui minimisent la limite $\sum_{i, j} p_i q_j C_{ij}$ concentrent toute leur masse sur les médianes de $Q$, à savoir les atomes $3$ et $4$ dans le cas de `q_w`. Qu'apprendrait un modèle entraîné avec $\textrm{OT}_\varepsilon$ pour un grand $\varepsilon$ ?
    1. La divergence de Sinkhorn $S_\varepsilon(P, Q) = \textrm{OT}_\varepsilon(P, Q)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(P, P)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(Q, Q)$ corrige ce biais :cite:`Genevay.Peyre.Cuturi.2018,Feydy.Sejourne.Vialard.ea.2019`. Calculez $S_\varepsilon(P, Q)$ pour `p_w` et `q_w` avec le coût absolu `C` pour $\varepsilon \in \{10^{-3}, 10^{-2}, \ldots, 10^3\}$. En $\varepsilon = 10^{-3}$, les éléments de $\mathbf{K}$ subissent un soupassement numérique : effectuez donc les mises à jour de Sinkhorn sur $\log \mathbf{a}$ et $\log \mathbf{b}$ à l'aide de `scipy.special.logsumexp`. Vérifiez que $S_\varepsilon$ tend vers $W_1$ lorsque $\varepsilon \to 0$ et vers $\tfrac{1}{2} \mathcal{E}(P, Q)$ lorsque $\varepsilon \to \infty$, où $\mathcal{E}(P, Q) = 2\mathbb{E}|X - Y| - \mathbb{E}|X - X'| - \mathbb{E}|Y - Y'|$ est la distance d'énergie :cite:`Szekely.Rizzo.2013`, c'est-à-dire l'expression de l':eqref:`eq_mdl-mmd2` avec $-|x - y|$ en guise de noyau. Établissez la seconde limite à partir de la question (a).
   :exlabel:`ex_mdl-divergences-distances-sinkhorn-divergences`

<!--en:5c27582e-->
1. [code] **Itérations de Sinkhorn à petit $\varepsilon$.** ● Utilisez `sinkhorn`, `p_w` et `q_w` de l'exemple à six points.
    1. *Arrêt précoce.* Appelez `sinkhorn` avec le coût quadratique `C2` pour $\varepsilon = 0.1$ et `max_iters=5000`, afin que la boucle s'arrête avant que les sommes par colonne ne soient stabilisées. Le coût renvoyé est inférieur à l'optimum $3.5$. Affichez les sommes par colonne de la matrice renvoyée diminuées de `q_w`. Quelles destinations reçoivent trop peu de masse, et pourquoi cela abaisse-t-il le coût ? Pourquoi aucune matrice ayant pour sommes par ligne `p_w` et pour sommes par colonne `q_w` ne peut-elle coûter moins de $3.5$ ?
    1. *Nombre d'itérations.* Comptez le nombre d'itérations nécessaires à `sinkhorn` avec `C2` pour $\varepsilon \in \{2, 1, 0.5, 0.3, 0.2, 0.15, 0.1\}$, puis tracez le logarithme de ce nombre en fonction de $1/\varepsilon$. Quel type de croissance les points montrent-ils à petit $\varepsilon$, et quel nombre d'itérations cela prédit-il pour $\varepsilon = 0.05$ ?
    1. *Ex æquo.* Sous le coût absolu `C`, tout plan qui ne déplace la masse que vers la droite est optimal pour `p_w` et `q_w`. Exécutez `sinkhorn` avec `C` pour $\varepsilon = 0.1$ et $0.02$. Combien de trajets transportent une masse non nulle ? Montrez que le plan limite est de la forme $\gamma_{ij} = a_i b_j$ pour $j \geq i$ et $0$ sinon. Sur l'ensemble des plans, le terme de régularisation vaut $-\varepsilon$ fois l'entropie à une constante additive près. Déduisez-en pourquoi la limite sélectionne le plan d'entropie maximale parmi tous les plans optimaux.
   :exlabel:`ex_mdl-test-functions-transport-sinkhorn-iterations`

<!--en:2270e891-->
[Discussions](https://d2l.discourse.group/t/36895)

<!--en:be67b4bd-->
Fonctions test et transport optimal<br>**métriques de probabilité intégrales · MMD à noyau · fonctions témoins · Wasserstein-1 · Kantorovich-Rubinstein · Sinkhorn**

<!--en:fca0bbb8-->
::: {.slide title="Le chevauchement des queues sauve-t-il les pertes fondées sur le rapport des densités ?"}

<!--en:ca82c91d-->
[Motivation : le diagnostic des gaussiennes décalées]{.kicker}

<!--en:1e24d024-->
Comparer deux gaussiennes décalées qui se chevauchent, $P = \mathcal{N}(0, 1)$ et $Q = \mathcal{N}(d, 1)$, séparées de $d = 8$ écarts-types :

<!--en:15d54190-->
- **Des queues lisses ne sauvent ni JS, ni TV, ni une MMD locale :** dès $d = 8$, $\textrm{JS} \approx \log 2$ et $\textrm{TV} \approx 1$ ont saturé, faisant s'effondrer $\partial\textrm{JS}/\partial d$, $\partial\textrm{TV}/\partial d$ et $\partial\textrm{MMD}^2/\partial d$ ($\ell = 1$) vers $\sim 10^{-4}$.

<!--en:f37a2010-->
- **Wasserstein-1 ($W_1$) garde un signal constant :** maintient une pente unité $\partial W_1/\partial d = 1.00$ à toute distance $d$, sans nécessiter de densité explicite $q(x)$ pour le modèle.

<!--en:7cc6d33f-->
::: {.slide title="Évaluer les valeurs et les gradients à une séparation d"}

<!--en:decb28dc-->
[Cinq comparaisons sur des gaussiennes décalées]{.kicker}

<!--en:d095fa0e-->
L'évaluation des cinq comparaisons et de leurs dérivées par différences centrées en $d$ révèle à quelle vitesse les rapports bornés et les noyaux locaux perdent de vue des données éloignées :

<!--en:3fd810ca-->
::: {.slide title="Métriques de probabilité intégrales : un comité d'auditeurs"}

<!--en:f49c1bcf-->
[Unifier les comparaisons par fonctions test]{.kicker}

<!--en:54c2f5b1-->
Une **métrique de probabilité intégrale (IPM)** compare $P$ et $Q$ à travers une classe symétrique $\mathcal{G}$ de fonctions test (« auditeurs ») $g$ :

<!--en:8aa71ed8-->
- **Trois choix de $\mathcal{G}$ :** les fonctions bornées $|g| \le \tfrac12$ donnent **TV** ; la boule unité d'un RKHS $\|\mathbf{w}\|_2 \le 1$ donne la **MMD** (sous forme explicite) ; les fonctions 1-lipschitziennes $\textrm{Lip}_1$ donnent **Wasserstein $W_1$** (WGAN).

<!--en:fea7bb8d-->
::: {.slide title="Deux exigences antagonistes sur la classe de fonctions test G"}

<!--en:2fb74b4b-->
[Efficacité d'échantillonnage contre gradients à longue portée]{.kicker}

<!--en:4800670c-->
- **Échec 1 ($\mathcal{G}$ trop riche / en pics) :** pour $|g(x)| \le \tfrac12$, deux $N$-échantillons indépendants issus de $\mathcal{N}(0, 1)$ n'ont presque sûrement aucun point commun, si bien que $g(x) = \mathbf{1}_{x \in \{X_i\}} - \tfrac12$ donne une distance empirique $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.00$ même lorsque $P = Q$.

<!--en:fc941298-->
- **Échec 2 ($\mathcal{G}$ bornée en amplitude) :** toute classe vérifiant $|g(x)| \le M$ plafonne l'écart à $2M$ et sature avec un gradient nul sur des modes éloignés.

<!--en:e2ae02c7-->
- **Solution 1-lipschitzienne :** borner la pente $|\nabla g| \le 1$ empêche la mémorisation de l'échantillon *et* croît linéairement avec la distance $d$.

<!--en:201f6d01-->
::: {.slide title="Des caractéristiques linéaires et quadratiques aux plongements moyens"}

<!--en:311653e3-->
[Construire l'écart maximal des moyennes]{.kicker}

<!--en:688c35cf-->
Avec une application de caractéristiques $\boldsymbol{\varphi}(x)$ et le plongement moyen $\mathbf{m}_P = \mathbb{E}_{x \sim P}[\boldsymbol{\varphi}(x)]$, l'inégalité de Cauchy-Schwarz résout analytiquement le supremum sur $\|\mathbf{w}\|_2 \le 1$ :

<!--en:ad70793a-->
- **Richesse des caractéristiques :** le choix linéaire $\varphi(x) = x$ est aveugle à la variance entre $\mathcal{N}(0,1)$ et $\mathcal{N}(0,4)$, tandis que $\boldsymbol{\varphi}(x) = (x, x^2)$ les sépare ($\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = 3$), et le noyau RBF caractéristique plonge tous les moments $j = 0, \ldots, \infty$.

<!--en:8764f183-->
::: {.slide title="L'astuce du noyau élimine le supremum"}

<!--en:45044519-->
[Espérances explicites par paires]{.kicker}

<!--en:06acf4a4-->
Développer $\|\mathbf{m}_P - \mathbf{m}_Q\|_2^2$ via $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ conduit à trois espérances de noyau par paires :

<!--en:51730f41-->
- **Aucun critique à entraîner :** la somme des similarités intra-groupe diminuée du double de la similarité inter-groupe se compense pour donner $0$ si et seulement si $P = Q$ (pour un noyau caractéristique).

<!--en:f9e0cfdc-->
::: {.slide title="Noyaux caractéristiques et MMD RBF sous forme explicite"}

<!--en:f95f4d1b-->
[Espaces de caractéristiques de dimension infinie]{.kicker}

<!--en:7fe823e5-->
Tout noyau polynomial de degré fini (tel que $k(x, x') = xx' + x^2 x'^2$) est aveugle aux moments d'ordre supérieur. Choisir le **noyau RBF (gaussien)** $k(x, x') = \exp\!\big(-\frac{\|x - x'\|^2}{2\ell^2}\big)$ d'échelle de longueur $\ell > 0$ compare simultanément tous les moments :

<!--en:4e145042-->
- **Développement en une infinité de caractéristiques :** la factorisation $e^{-(x-x')^2/(2\ell^2)} = e^{-x^2/(2\ell^2)}e^{-x'^2/(2\ell^2)}\sum_{j=0}^\infty \frac{(xx'/\ell^2)^j}{j!}$ révèle un produit scalaire sur une infinité de monômes amortis $\varphi_j(x) = \frac{x^j}{\ell^j\sqrt{j!}}e^{-x^2/(2\ell^2)}$.

<!--en:8a11cc3e-->
- **Propriété caractéristique :** comme ces caractéristiques séparent toutes les lois, $\textrm{MMD}(P, Q) = 0 \iff P = Q$, ce qui fait de la MMD à noyau RBF une vraie distance sur les lois de probabilité (Gretton et al., 2012).

<!--en:a6da5bbc-->
- **Forme explicite sur les gaussiennes ($\ell = 1$) :** en utilisant $\mathbb{E}[e^{-Z^2/(2\ell^2)}] = (1 + s^2/\ell^2)^{-1/2}e^{-\mu^2/(2(\ell^2+s^2))}$ pour $Z \sim \mathcal{N}(\mu, s^2)$ :
  - Entre $\mathcal{N}(0, 1)$ et $\mathcal{N}(0, 4)$, $x - x' \sim \mathcal{N}(0, 2)$, $y - y' \sim \mathcal{N}(0, 8)$ et $x - y \sim \mathcal{N}(0, 5)$, ce qui donne $\textrm{MMD}^2 = \frac{1}{\sqrt{3}} + \frac{1}{\sqrt{9}} - \frac{2}{\sqrt{6}} \approx 0.0942$.
  - Entre gaussiennes décalées $\mathcal{N}(0, 1)$ et $\mathcal{N}(d, 1)$, $\textrm{MMD}^2 = \frac{2}{\sqrt{3}}(1 - e^{-d^2/6})$, qui sature lorsque $d \gg \ell$.

<!--en:82330c4f-->
::: {.slide title="Estimation sans biais par U-statistique sur échantillons"}

<!--en:4b32e6e7-->
[Tests à deux échantillons sans critique]{.kicker}

<!--en:55ce74ed-->
Étant donné des échantillons finis $\{x_i\}_{i=1}^n \sim P$ et $\{y_j\}_{j=1}^m \sim Q$, omettre les paires diagonales ($i = j$, qui biaiseraient les similarités intra-échantillon vers le haut de $k(x_i, x_i)/n = 1/n$) fournit un estimateur par U-statistique sans biais :

<!--en:4bf38f5e-->
::: {.slide title="Fonction témoin et évanouissement du gradient dans les queues"}

<!--en:d7eb4770-->
[Pourquoi la MMD à largeur de bande fixe est myope]{.kicker}

<!--en:6ce68d3e-->
Quelle fonction test $g^\star \in \mathcal{G}$ atteint l'écart maximal dans $\textrm{MMD}(P, Q)$ ?

<!--en:575e5de5-->
- **Fonction témoin explicite :** par Cauchy-Schwarz, $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$, de sorte que l'auditeur optimal (le **témoin**) s'écrit :
  $$g^\star(x) \propto \mathbb{E}_{X \sim P}[k(x, X)] - \mathbb{E}_{Y \sim Q}[k(x, Y)]$$

<!--en:2d769f81-->
- **Changement de signe :** strictement positif là où $P$ domine et strictement négatif là où $Q$ domine (franchissant $0$ en $x = 0.25$ entre $\mathcal{N}(0, 1)$ et $\mathcal{N}(0.5, 1)$).

<!--en:8f0d9442-->
- **Évanouissement des gradients dans les queues :** un générateur pousse ses échantillons en montant le long de $\nabla g^\star(y)$, mais au-delà de quelques échelles de longueur $\ell$ dans les queues, $g^\star(x)$ s'aplatit vers $0$.

<!--en:7edcacb1-->
::: {.slide title="Transport optimal et distance de Wasserstein-1"}

<!--en:c4c11ecd-->
[Déplacer la masse de probabilité]{.kicker}

<!--en:95ddc565-->
Pour conserver un gradient régulier à *toute* distance $d$, il faut intégrer la distance sous-jacente $\|x - y\|$ de l'espace. Un **plan de transport** (ou *couplage*) $\gamma \in \Pi(P, Q)$ est une loi conjointe sur $(x, y)$ dont les lois marginales sont $P$ et $Q$ :

<!--en:87de636d-->
- **Sens physique (Monge, 1781) :** $\gamma(x, y)$ précise quelle quantité de terre est déplacée de la source $x$ vers la fosse $y$ ; $W_1(P, Q)$ est le travail total minimal **masse $\times$ distance** requis pour remodeler $P$ en $Q$.

<!--en:ada6153d-->
- **Restitution exacte de la distance à toute séparation $d$ :**
  - **Masses ponctuelles disjointes ($\delta_0$ face à $\delta_d$) :** l'unique couplage place toute la masse en $(0, d)$, donnant $W_1(\delta_0, \delta_d) = |d|$ avec un gradient égal à $\pm 1$.
  - **Gaussiennes décalées ($\mathcal{N}(0, 1)$ face à $\mathcal{N}(d, 1)$) :** la translation $y = x + d$ coûte $d$, et par l'inégalité de Jensen $\mathbb{E}_\gamma|x - y| \ge |\mathbb{E}_P[X] - \mathbb{E}_Q[Y]| = |d|$, d'où $W_1 = |d|$ avec une pente constante égale à $1$ pour tout $d > 0$.

<!--en:f7f276e8-->
::: {.slide title="Visualiser les plans de transport et l'aire entre fonctions de répartition 1D"}

<!--en:70c5b66c-->
[Géométrie de Monge-Kantorovich]{.kicker}

<!--en:80e7dc69-->
Sur la droite réelle, remodeler une loi $P$ chargée à gauche en une loi $Q$ chargée à droite sur les atomes $\{0, 1, 2, 3, 4, 5\}$ déplace de la masse à travers des intervalles dont les écarts verticaux $|F_P(t) - F_Q(t)|$ ont pour somme $W_1 = 1.7$ :

<!--en:b1d55e7c-->
::: {.slide title="Dualité de Kantorovich-Rubinstein : critiques 1-lipschitziens"}

<!--en:80bb47a7-->
[Du programme linéaire primal à l'IPM duale]{.kicker}

<!--en:dec3ead4-->
La dualité forte de la programmation linéaire convertit l'infimum primal du transport optimal sur les couplages $\gamma \in \Pi(P, Q)$ en un supremum dual d'IPM sur les **critiques 1-lipschitziens** :

<!--en:eaabee37-->
- **Dualité faible en une ligne :** puisque $g(x) - g(y) \le \|x - y\|$ point par point dès que $\|g\|_{\textrm{Lip}} \le 1$, passer à l'espérance $\mathbb{E}_\gamma$ donne $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \le \mathbb{E}_\gamma[\|x - y\|]$.

<!--en:1b677f5b-->
::: {.slide title="Transport optimal 1D exact : aire entre les fonctions de répartition"}

<!--en:cf399190-->
[Démonstration en quatre étapes sur la droite réelle]{.kicker}

<!--en:905d3628-->
En dimension un, la dualité de Kantorovich-Rubinstein et le transport optimal primal se ramènent tous deux à l'aire comprise entre les fonctions de répartition $F_P(t) = \Pr(X \le t)$ et $F_Q(t) = \Pr(Y \le t)$ :

<!--en:097ceeb6-->
- **Étape 1 (minorant pour tout plan) :** écrire $|X - Y| = \int \mathbf{1}(t \text{ between } X \text{ and } Y)\,dt$ et prendre l'espérance $\mathbb{E}_\gamma$ montre que le flux net de masse franchissant $t$ vaut au moins $|\gamma(X \le t < Y) - \gamma(Y \le t < X)| = |F_P(t) - F_Q(t)|$.

<!--en:82c6ada4-->
- **Étape 2 (le couplage monotone par quantiles atteint l'aire) :** pour $U \sim \mathrm{Unif}(0, 1)$, on apparie les quantiles $X = F_P^{-1}(U)$, $Y = F_Q^{-1}(U)$. Comme $X$ et $Y$ n'envoient jamais de masse en sens opposés à travers un seuil $t$, son coût vaut $\int |F_P(t) - F_Q(t)|\,dt$.

<!--en:472e7d9a-->
- **Étapes 3 et 4 (critique dual 1-lipschitzien optimal) :** par le théorème de Fubini, $\mathbb{E}_P[g] - \mathbb{E}_Q[g] = \int_{-\infty}^\infty g'(t)(F_Q(t) - F_P(t))\,dt$, qui atteint $\int |F_P(t) - F_Q(t)|\,dt$ pour la pente $g'(t) = \textrm{sign}(F_Q(t) - F_P(t)) \in \{\pm 1\}$. $\blacksquare$

<!--en:fd129a4b-->
::: {.slide title="Vérifier le transport 1D : aire des fonctions de répartition face au PL à 36 variables"}

<!--en:e0b5c40b-->
[Exemple résolu à six points]{.kicker}

<!--en:63f816d6-->
Sur le banc d'essai à 6 points, sommer les cinq écarts entre fonctions de répartition ($0.25 + 0.35 + 0.50 + 0.35 + 0.25 = 1.7$), résoudre le programme linéaire à 36 variables et évaluer le couplage monotone par quantiles renvoient tous $W_1 = 1.7000$ :

<!--en:3d182dad-->
::: {.slide title="Coût quadratique W₂ et distance de Fréchet Inception"}

<!--en:75397cce-->
[Convexité stricte et forme explicite gaussienne]{.kicker}

<!--en:3d3fb126-->
Remplacer $|x - y|$ par le carré de la distance $\|x - y\|^2$ définit la distance **Wasserstein-2 ($W_2$)** :

<!--en:f60054eb-->
- **Décroisement strict en 1D :** pour $x < x'$ et $y < y'$, décroiser les trajets économise $2(x' - x)(y' - y) > 0$, ce qui rend le couplage monotone par quantiles strictement unique.

<!--en:61f99f2c-->
- **Distance de Fréchet Inception (FID) :** la distance $W_2^2$ entre gaussiennes multivariées évalue les générateurs d'images dans un espace de caractéristiques.

<!--en:d85e368b-->
::: {.slide title="Régularisation entropique et noyau de Gibbs"}

<!--en:6a6e33c0-->
[Transport rapide et dérivable]{.kicker}

<!--en:e49297bd-->
En dimension $n \ge 2$, il n'existe pas de formule 1D par fonctions de répartition et résoudre un programme linéaire à $N^2$ variables coûte $\mathcal{O}(N^3 \log N)$. Le **transport optimal entropique** (Cuturi, 2013) ajoute une pénalité d'entropie d'intensité $\varepsilon > 0$ pour favoriser des plans lisses :

<!--en:e2711366-->
- **Solution lagrangienne par mise à l'échelle diagonale :** introduire les multiplicateurs $\xi_i$ pour les sommes par ligne $\sum_j \gamma_{ij} = p_i$ et $\zeta_j$ pour les sommes par colonne $\sum_i \gamma_{ij} = q_j$, puis poser $\frac{\partial \mathcal{L}}{\partial \gamma_{ij}} = C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$ conduit à :
  $$\gamma_{ij} = e^{\xi_i/\varepsilon} e^{-C_{ij}/\varepsilon} e^{\zeta_j/\varepsilon} \iff \boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\,\mathbf{K}\,\textrm{diag}(\mathbf{b}), \qquad K_{ij} = e^{-C_{ij}/\varepsilon}$$

<!--en:f571ab7c-->
- Le couplage régularisé optimal est simplement le **noyau de Gibbs** élément par élément $\mathbf{K} = e^{-\mathbf{C}/\varepsilon}$, remis à l'échelle par des vecteurs de lignes et de colonnes strictement positifs $\mathbf{a}, \mathbf{b} > \mathbf{0}$.

<!--en:6c6b1d37-->
::: {.slide title="Mise à l'échelle matricielle de Sinkhorn et compromis sur ε"}

<!--en:598903a0-->
[Projections marginales alternées]{.kicker}

<!--en:4e8d1f1f-->
Pour imposer $\boldsymbol{\gamma}_\varepsilon^\top\mathbf{1} = \mathbf{q}$ et $\boldsymbol{\gamma}_\varepsilon\mathbf{1} = \mathbf{p}$ sur $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\mathbf{K}\textrm{diag}(\mathbf{b})$, l'algorithme de **Sinkhorn-Knopp** alterne deux divisions matrice-vecteur en $\mathcal{O}(N^2)$ :

<!--en:f6de1946-->
- **Dérivable sur GPU :** les gradients se rétropropagent directement à travers les étapes déroulées de Sinkhorn.

<!--en:069fc4fc-->
- **Compromis sur $\varepsilon$ :** un grand $\varepsilon$ converge vite mais floute $\boldsymbol{\gamma}_\varepsilon$ ; un petit $\varepsilon \to 0$ retrouve le programme linéaire exact, mais le nombre d'étapes explose (plus de $800\times$ en passant de $\varepsilon = 0.5$ à $0.1$).

<!--en:a74f6faa-->
::: {.slide title="Convergence de Sinkhorn selon ε sur la grille à 6 points"}

<!--en:45dde93b-->
[Netteté contre budget d'itérations]{.kicker}

<!--en:944cae14-->
Avec le coût quadratique $C_{ij} = (x_i - x_j)^2$ ($W_2^2 = 3.50000$ réparti sur $10$ trajets monotones), abaisser $\varepsilon$ de $2.0$ à $0.1$ affine la carte de chaleur jusqu'à l'escalier exact tout en faisant passer le nombre d'itérations de $50$ à $\sim 150{,}000$ :

<!--en:71d18e80-->
::: {.slide title="Noyaux fixes face aux critiques : fléau de la dimension"}

<!--en:495176f8-->
[Compromis statistiques et calculatoires]{.kicker}

<!--en:aa94fd64-->
- **MMD à noyau fixe :** U-statistique explicite en $\mathcal{O}(N^2)$ offrant une **erreur d'échantillonnage $\mathcal{O}(N^{-1/2})$ indépendante de la dimension** en toute dimension $n$, mais des gradients qui s'évanouissent dans les queues dès que $d \gg \ell$.

<!--en:c345af60-->
- **Wasserstein-1 ($W_1$) :** gradient unité à toute distance $d$, mais l'estimateur empirique de $W_1$ entre échantillons subit le **fléau de la dimension $\mathcal{O}(N^{-1/n})$** pour $n > 2$ (imposant la restriction à un critique neuronal dans WGAN).

<!--en:4d28ff36-->
::: {.slide title="Vérification des acquis : TV empirique, W₁ en 1D et critiques"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:143d94c2-->
Vérifier la maîtrise des IPM et du transport optimal :

<!--en:3c981388-->
1. **Échec de la variation totale empirique :** on tire deux échantillons indépendants de $N = 1{,}000$ points chacun selon $\mathcal{N}(0, 1)$. Quelle est la distance en variation totale exacte entre les deux lois empiriques $\hat{P}_N$ et $\hat{Q}_N$, et que renvoie à la place l'estimateur sans biais de $\textrm{MMD}^2$ à noyau RBF ?

<!--en:e65f8acc-->
2. **Wasserstein 1D face à TV par changement d'échelle :** pour $P = (0.6, 0.3, 0.1)$ et $Q = (0.2, 0.5, 0.3)$ portées par les atomes $\{0, 1, 2\}$, calculer $\textrm{TV}(P, Q)$ et $W_1(P, Q)$. Qu'advient-il de ces deux quantités si les atomes sont dilatés en $\{0, 2, 4\}$ ?

<!--en:e0d01c7c-->
3. **Critique optimal pour un écart de variance :** pour $P = \mathcal{N}(0, 1)$ et $Q = \mathcal{N}(0, 4)$, le couplage monotone 1D envoie $X \mapsto Y = 2X$. Utiliser ce couplage pour calculer $W_1(P, Q)$ et identifier le critique 1-lipschitzien optimal $g^\star(x)$.

<!--en:7d39c680-->
::: {.slide title="Vérification des acquis : TV empirique, W₁ en 1D et critiques (suite)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:a4ccc99b-->
1. **TV empirique :** comme des tirages continus n'ont presque sûrement aucun point en commun, l'indicatrice du premier échantillon donne $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.0$, tandis que l'estimateur sans biais de $\textrm{MMD}^2$ à noyau RBF compense le bruit du premier ordre et renvoie $\approx 0.000 \pm 0.002$.

<!--en:3b021fee-->
2. **$W_1$ en 1D sur 3 atomes :** $\textrm{TV} = 0.4$. Les fonctions de répartition valent $F_P = (0.6, 0.9, 1.0)$ et $F_Q = (0.2, 0.7, 1.0)$, avec des écarts $|F_P - F_Q| = (0.4, 0.2)$ sur des intervalles de longueur unité, d'où $W_1 = 0.4(1) + 0.2(1) = 0.6$. Dilater les atomes en $\{0, 2, 4\}$ double la largeur des intervalles ($\Delta x = 2$), ce qui double $W_1 \to 1.2$ alors que $\textrm{TV} = 0.4$ reste invariante.

<!--en:5f61d7a1-->
3. **Écart de variance gaussien :** sous $Y = 2X$, $|X - Y| = |X|$, d'où $W_1 = \mathbb{E}_{X \sim \mathcal{N}(0,1)}[|X|] = \sqrt{2/\pi} \approx 0.798$. Comme $F_P(t) < F_Q(t)$ pour $t < 0$ et $F_P(t) > F_Q(t)$ pour $t > 0$, le critique optimal a pour pente $g'(t) = -\textrm{sign}(t)$, ce qui donne $g^\star(x) = -|x|$ (ramenant les échantillons trop étalés vers l'intérieur).

<!--en:156441ab-->
::: {.slide title="Résumé : métriques de probabilité intégrales et transport"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:94793579-->
| Méthode / distance | Définition mathématique | Complexité d'échantillonnage / calcul | Portée géométrique et rôle en apprentissage profond |

<!--en:aa94c719-->
| **Schéma IPM** | $\sup_{g \in \mathcal{G}}(\mathbb{E}_P[g] - \mathbb{E}_Q[g])$ | Gouvernée par la richesse de la classe d'auditeurs $\mathcal{G}$ | Unifie TV ($|g|\le 1/2$), MMD (boule d'un RKHS) et $W_1$ ($\textrm{Lip}_1$) |

<!--en:8360916c-->
| **MMD à noyau** | $\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = (\mathbb{E}[k_{PP} + k_{QQ} - 2k_{PQ}])^{1/2}$ | $\mathcal{O}(N^{-1/2})$ en toute dimension $n$ ; U-statistique explicite | Caractéristique pour le noyau RBF ; idéale pour les tests à deux échantillons, plate pour $d \gg \ell$ |

<!--en:2c5aefee-->
| **Wasserstein-1 ($W_1$)** | $\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\| = \sup_{\|g\|_{\textrm{Lip}}\le 1}(\mathbb{E}_P g - \mathbb{E}_Q g)$ | 1D : $\int |F_P - F_Q|\,dt$ ; $n$-D : vitesse empirique $\mathcal{O}(N^{-1/n})$ | Pente unité constante à toute distance $d$ ; fondement de WGAN |

<!--en:1defb0bb-->
| **Wasserstein-2 ($W_2$)** | $(\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\|^2)^{1/2}$ | Unique plan monotone en 1D ; distance de Fréchet gaussienne explicite | Pénalise les croisements ; sous-tend l'évaluation FID et le transport en flow matching |

<!--en:f5f6e816-->
| **Transport entropique de Sinkhorn** | $\min_{\gamma \in \Pi(\mathbf{p},\mathbf{q})} \langle \boldsymbol{\gamma}, \mathbf{C} \rangle + \varepsilon \langle \boldsymbol{\gamma}, \log \boldsymbol{\gamma} - \mathbf{1} \rangle$ | $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})e^{-\mathbf{C}/\varepsilon}\textrm{diag}(\mathbf{b})$ ; $\mathcal{O}(N^2)$ par étape | Transport rapide et dérivable sur GPU ; échange du flou ($\varepsilon$) contre des itérations |
