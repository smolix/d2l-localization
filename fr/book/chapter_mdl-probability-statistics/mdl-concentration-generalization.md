<!--en:55ea9050-->
# Inégalités de concentration

<!--en:007949ca-->
Chaque fois que nous rapportons l'exactitude de test d'un modèle, nous rapportons une mesure effectuée sur un échantillon fini. Dans la :numref:`sec_mdl-statistics`, nous avons associé une barre d'erreur à cette mesure, $\pm1.96\,\hat\sigma/\sqrt n$, en invoquant le théorème central limite. Cette approximation gaussienne est commode et souvent fidèle, mais elle n'est exacte que dans la limite $n\to\infty$ et repose sur la substitution d'un écart-type estimé $\hat\sigma$. Plus tôt, dans la :numref:`sec_mdl-random_variables`, nous avons rencontré une borne valable sans aucune approximation pour tout $n$ fini, l'inégalité de Tchebychev, qui s'est toutefois révélée cruellement lâche. D'où une question naturelle : jusqu'où une erreur sur un jeu de test peut-elle s'écarter de la vérité si nous exigeons une garantie valable à la taille d'échantillon dont nous disposons réellement, et qui demeure utile même lorsque nous lui demandons de ne presque jamais échouer ?

<!--en:f30d535d-->
Pour rendre cet écart concret, considérons un classifieur qui commet 830 erreurs sur 10 000 images de test, soit un taux d'erreur observé de 8,3 %. L'inégalité de Tchebychev majore par $\sigma^2/(nt^2)$ la probabilité que la moyenne de $n$ tirages indépendants s'écarte de son espérance d'au moins $t$. Comme un résultat binaire 0/1 a une variance au plus égale à $\sigma^2\leq\tfrac14$, Tchebychev garantit que la vraie erreur se situe à $\pm2.2\%$ de 8,3 % avec un niveau de confiance de 95 %. C'est déjà plus large que l'intervalle gaussien et, pis encore, la borne s'effondre dès que nous exigeons une haute fiabilité : demandez une garantie qui n'échoue qu'une fois sur un million, et Tchebychev répond $\pm500\%$, ce qui ne nous apprend strictement rien. Pourtant, la véritable probabilité qu'une moyenne de résultats 0/1 s'éloigne fortement de son espérance décroît *exponentiellement* en $n$, et non en $1/n$. Une borne qui capture cette décroissance exponentielle répond $\pm1.4\%$ à 95 % de confiance et $\pm2.7\%$ pour un risque d'un sur un million.

<!--en:5d0fd0fb-->
L'astuce clé derrière ces bornes plus fines est étonnamment simple : appliquer l'inégalité de Markov non pas à la moyenne elle-même, mais à son exponentielle, ce qui transforme une somme de termes indépendants en un produit. Sergueï Bernstein a développé des bornes de ce type dans les années 1920, Herman Chernoff a utilisé cette méthode en 1952 pour mesurer la vitesse à laquelle les tests statistiques deviennent fiables, et Wassily Hoeffding en a donné en 1963 la forme épurée employée dans tout l'apprentissage automatique :cite:`Hoeffding.1963`.

<!--en:032028a3-->
Pourquoi un praticien demanderait-il jamais une garantie qui n'échoue qu'une fois sur un million ? En pratique, nous n'évaluons que rarement un seul modèle : un algorithme d'apprentissage compare de nombreux candidats et conserve le meilleur. Garantir qu'*aucun* d'entre eux ne paraisse bon par pur hasard exige une probabilité d'échec infime pour chacun, et seule une queue à décroissance exponentielle rend cela abordable à une taille d'échantillon réaliste, thème que nous développerons pleinement dans la :numref:`sec_mdl-generalization-bounds`. Dans cette section, nous utilisons d'abord les bornes de queue exponentielles pour dimensionner un jeu de test en vue d'une précision voulue. Nous appliquons ensuite exactement le même appareil aux coordonnées d'un vecteur aléatoire de $\mathbb{R}^d$, mettant au jour deux faits géométriques frappants : un vecteur gaussien centré réduit de $\mathbb{R}^{784}$ a presque toujours une norme située à quelques pour cent de 28, et deux directions aléatoires indépendantes sont quasi orthogonales. Ces deux faits sous-tendent l'initialisation des réseaux de neurones ainsi que les plongements en grande dimension.

<!--en:a6ba4e13-->
Trois résultats de cette section méritent d'être retenus : la méthode de Chernoff de l':eqref:`eq_mdl-chernoff`, l'intervalle de confiance de Hoeffding de l':eqref:`eq_mdl-hoeffding-interval` et la concentration de la norme euclidienne de l':eqref:`eq_mdl-norm-concentration`.

<!--en:b33a5b84-->
## Bornes de queue exponentielles

<!--en:807af3c1-->
L'intervalle de confiance gaussien est étroit parce que les queues gaussiennes décroissent comme $e^{-z^2/2}$, vitesse héritée du théorème central limite et donc garantie uniquement dans la limite des grands $n$. Nous souhaitons allier cette même décroissance rapide à une garantie valable pour toute taille d'échantillon finie. Avant de construire une telle borne, mesurons à quel point l'inégalité de Tchebychev reste en deçà de la vérité.

<!--en:7e9d791b-->
### La vitesse de Tchebychev

<!--en:5218419a-->
La borne de Tchebychev n'est autre que l'inégalité de Markov (:numref:`sec_mdl-random_variables`) appliquée au carré d'un écart. Considérons la moyenne empirique $\bar X$ de $n$ tirages indépendants, chacun de moyenne $\mu$ et de variance finie $\sigma^2$. Comme l'espérance du carré de l'écart vaut $\mathbb{E}[(\bar X-\mu)^2]=\textrm{Var}(\bar
X)=\sigma^2/n$, l'inégalité de Markov fournit

<!--en:cf6871db-->
Ici, la probabilité de dépassement ne décroît qu'en $1/n$. Pour abaisser la probabilité d'échec de $1$ à $10^{-6}$ à écart $t$ fixé, il faut multiplier la taille d'échantillon par un million.

<!--en:fa242b33-->
Quelle est la vraie valeur de cette probabilité de dépassement ? Le cadre le plus simple où nous pouvons la calculer exactement est celui d'une pièce équilibrée. Notons $\hat p$ la proportion de faces sur $n$ lancers indépendants, et cherchons la probabilité que $\hat p$ s'écarte de $\tfrac12$ d'au moins $t=0.1$. Chaque lancer ayant une variance égale à $\tfrac14$, la borne de Tchebychev vaut $0.25/(0.01\,n)=25/n$. La probabilité exacte est une somme de probabilités binomiales, que nous évaluons en échelle logarithmique afin que le cas $n=5{,}000$ ne s'annule pas par soupassement numérique.

<!--en:92f4ff83-->
Pour $n=1{,}000$, Tchebychev autorise un dépassement lors d'une expérience sur quarante. Avant de lire le tableau, devinez à quelle fréquence un tel écart se produit réellement.

<!--en:8384497e-->
Pour $n=10$, la queue exacte vaut $0.75$ tandis que la borne, $2.5$, est triviale. Pour $n=100$, la borne descend à $0.25$, soit environ quatre fois la valeur exacte $0.057$. Au-delà, les deux courbes divergent spectaculairement. Pour $n=1{,}000$, la queue exacte vaut $2.7\times10^{-10}$ alors que Tchebychev autorise encore $0.025$, soit huit ordres de grandeur de plus ; en $n=5{,}000$, l'écart atteint quarante-deux ordres de grandeur. Multiplier $n$ par dix divise simplement la borne de Tchebychev par dix, tandis que la queue exacte perd un nombre fixe de décimales toutes les cent pièces lancées : en échelle logarithmique, elle décroît le long d'une droite.

<!--en:6a2cf2c9-->
Malheureusement, la borne de Tchebychev ne peut pas être resserrée sans hypothèse supplémentaire sur la distribution de probabilité. Comme nous l'avons vu dans la :numref:`sec_mdl-random_variables`, elle est atteinte avec égalité pour une loi portée par trois points, si bien qu'aucune borne ne reposant que sur la moyenne et la variance ne peut l'améliorer en général. Un lancer de pièce possède toutefois bien plus de structure que deux moments finis : ses valeurs sont bornées, ce qui maintient également tous ses moments d'ordre supérieur à de petites valeurs. Pour exploiter tous les moments simultanément, tournons-nous vers la fonction génératrice des moments.

<!--en:964149b6-->
### La méthode de Chernoff

<!--en:759d4665-->
Pour comprendre comment mobiliser les moments d'ordre supérieur, examinons ce que les inégalités de Markov et de Tchebychev ont en commun. Supposons qu'une fonction $g$ se situe partout au-dessus de l'indicatrice $\mathbf 1\{x\geq t\}$, formant un *majorant* de cette indicatrice. Le passage à l'espérance donne immédiatement $P(X\geq t)=\mathbb{E}[\mathbf 1\{X\geq t\}]\leq\mathbb{E}[g(X)]$. L'inégalité de Markov choisit le majorant linéaire $g(x)=x/t$ pour une variable positive $X$, tandis que celle de Tchebychev choisit le majorant quadratique $g(x)=(x/t)^2$ (appliqué à l'écart centré $X-\mu$). Remarquons maintenant que, pour tout $\lambda>0$, l'exponentielle $e^{\lambda(x-t)}$ domine elle aussi l'indicatrice sur toute la droite réelle. Le panneau (a) de la :numref:`fig_mdl-conc-majorants` compare ces trois majorants pour une variable positive $X$. Comme la borne n'est autre que la moyenne de $g(X)$, sa finesse dépend de la petitesse de $g$ là où réside effectivement la masse de probabilité de $X$.

<!--en:187c8f2f-->
![Une borne de queue est l'espérance d'une fonction située au-dessus de l'indicatrice. (a) Pour un seuil $t=2$, l'indicatrice $\mathbf{1}\{x\geq t\}$ (noir) et trois fonctions qui la dominent : $x/t$ pour Markov, $(x/t)^2$ pour Tchebychev et $e^{\lambda(x-t)}$ pour Chernoff avec $\lambda=1.5$. La bosse grisée indique où se concentre la masse de $X$ ; chaque borne est la moyenne de sa fonction sous cette masse, et augmenter $\lambda$ y rend l'exponentielle très petite. (b) L'exposant de Chernoff $-\lambda nt+n\lambda^2/8$ pour la moyenne de $n=100$ pièces équilibrées en $t=0.1$. Tout $\lambda>0$ fournit une borne valide ; la meilleure, atteinte au minimum $\lambda=4t$ de la parabole, vaut $e^{-2}$.](../img/mdl-prob-conc-majorants.svg)

<!--en:f86ac4d1-->
L'espérance de cette exponentielle porte un nom classique. La *fonction génératrice des moments* (MGF) de $X$ est $\mathbb{E}[e^{\lambda X}]$, vue comme fonction de $\lambda$ partout où cette espérance est finie. Pour une pièce équilibrée centrée en zéro, $Z\in\{-\tfrac12,\tfrac12\}$, elle vaut simplement $\tfrac12(e^{\lambda/2}+e^{-\lambda/2})=\cosh(\lambda/2)$. La fonction génératrice des moments est finie pour tout $\lambda$ dès que $X$ est bornée, mais elle est infinie pour tout $\lambda>0$ lorsque la queue droite ne décroît que polynomialement, comme pour une variable de Student-$t$ ; pour de telles variables à queue lourde, la méthode exponentielle ci-dessous ne s'applique pas.

<!--en:d407409d-->
Appliquer l'inégalité de Markov à la variable aléatoire positive $e^{\lambda X}$ fournit la borne en une ligne. Comme $x\mapsto e^{\lambda x}$ est strictement croissante pour $\lambda>0$, l'événement $\{X\geq t\}$ coïncide avec $\{e^{\lambda X}\geq e^{\lambda t}\}$, d'où

<!--en:ac5d0580-->
Tout choix de $\lambda>0$ fournit un majorant valide ; prendre la borne inférieure revient simplement à retenir le plus serré. Cette recette en deux étapes est la *méthode de Chernoff*.

<!--en:e8e3cfd0-->
Une seconde raison, tout aussi décisive, explique pourquoi l'exponentielle est le bon majorant. Lorsque $S=X_1+\cdots+X_n$ est une somme de variables aléatoires indépendantes, $e^{\lambda S}=\prod_{i=1}^n e^{\lambda X_i}$ devient un produit de facteurs indépendants, et l'espérance d'un produit de variables indépendantes est le produit de leurs espérances :

<!--en:fe91d47f-->
Ainsi, la fonction génératrice des moments d'une somme se factorise en le produit de celles de ses termes, de sorte que le logarithme de la borne de Chernoff se décompose en une somme de $n$ contributions et croît linéairement avec $n$. Aucun majorant polynomial ne jouit de cette propriété : $\mathbb{E}[S^4]$ ne se factorise pas en un produit de moments d'ordre quatre. Il ne reste plus qu'à majorer la fonction génératrice des moments d'un seul terme.

<!--en:f7e3524a-->
### La pièce équilibrée

<!--en:a275b2d1-->
Traitons entièrement le cas de la pièce équilibrée, car ce cas le plus simple renferme déjà toutes les étapes de la démonstration générale. Un lancer centré $Z=X-\tfrac12$ prend les valeurs $\pm\tfrac12$ avec égale probabilité ; sa fonction génératrice des moments vaut donc $\mathbb{E}[e^{\lambda Z}]=\cosh(\lambda/2)$. Comparer terme à terme les séries entières de $\cosh u$ et de $e^{u^2/2}$ donne

<!--en:0f0b4527-->
car $(2k)!\geq2\cdot4\cdots(2k)=2^kk!$ : à eux seuls, les facteurs pairs de $(2k)!$ produisent déjà $2^kk!$, et chaque facteur impair vaut au moins $1$. En posant $u=\lambda/2$, nous voyons qu'un unique lancer centré vérifie $\mathbb{E}[e^{\lambda Z}]\leq e^{\lambda^2/8}$ pour tout $\lambda$. À titre de comparaison, une gaussienne $\mathcal N(0,\sigma^2)$ vérifie $\mathbb{E}[e^{\lambda X}]=e^{\lambda^2\sigma^2/2}$ (ce qu'on établit par mise sous forme canonique dans l'intégrale), si bien que la fonction génératrice des moments d'une pièce centrée ne dépasse jamais celle d'une gaussienne d'écart-type $\tfrac12$.

<!--en:45ee01a3-->
Considérons à présent $n$ lancers indépendants. L'événement $\hat p-\tfrac12\geq t$ équivaut à $\sum_{i=1}^n Z_i\geq nt$ ; la méthode de Chernoff et la règle du produit donnent alors

<!--en:11afdb44-->
L'exposant est une simple parabole en $\lambda$. Le panneau (b) de la :numref:`fig_mdl-conc-majorants` la trace pour $n=100$ et $t=0.1$, où elle vaut $-10\lambda+12.5\lambda^2$. Tout $\lambda>0$ fournit une borne valide, par exemple $e^{-0.875}\approx0.42$ en $\lambda=0.1$. La borne la plus serrée se trouve au sommet de la parabole, $\lambda=4t$, où l'exposant se simplifie en $-4nt^2+2nt^2=-2nt^2$. Par symétrie, la queue inférieure obéit à la même majoration, et l'addition des deux queues fournit

<!--en:c3a2cba4-->
La probabilité d'un écart d'au moins $t$ décroît désormais exponentiellement en $nt^2$. Pour $n=100$ et $t=0.1$, cela donne $2e^{-2}\approx0.27$, et pour $n=1{,}000$ la borne tombe à $2e^{-20}\approx4.1\times10^{-9}$, progrès spectaculaire par rapport à la valeur $0.025$ de Tchebychev.

<!--en:85d63a19-->
Pourquoi le majorant exponentiel fonctionne-t-il si bien ? Au seuil $S=nt$, la fonction $e^{\lambda(S-nt)}$ vaut $1$, tandis qu'en la moyenne $S=0$, où réside presque toute la masse de probabilité, elle tombe à $e^{-\lambda nt}$, quantité exponentiellement petite en $n$. Ce qui nous empêche de pousser $\lambda$ jusqu'à l'infini est que la fonction croît très vite pour $S>0$, conférant un poids disproportionné aux fluctuations vers le haut. Le produit des fonctions génératrices des moments, majoré par $e^{n\lambda^2/8}$, mesure cette pénalité, et le choix optimal $\lambda=4t$ réalise l'équilibre exact entre les deux.

<!--en:e45ea395-->
Remarquons que tout ce calcul n'a reposé que sur une seule propriété de la pièce : la fonction génératrice des moments d'un lancer centré est majorée par $e^{\lambda^2/8}$, celle d'une gaussienne d'écart-type $\tfrac12$, égal à la demi-amplitude de la pièce. Le lemme de Hoeffding généralise cette unique étape en montrant que *toute* variable aléatoire confinée à un intervalle $[a,b]$ vérifie la même borne en remplaçant $\tfrac12$ par $(b-a)/2$.

<!--en:a77781d1-->
### Lemme de Hoeffding et inégalité de Hoeffding

<!--en:3e396575-->
La perte mesurée sur un jeu de test est rarement assimilable à une pièce équilibrée. Un taux d'erreur de 8,3 % se comporte comme une pièce fortement biaisée, et une perte écrêtée prend un continuum de valeurs plutôt que les seules valeurs $0$ et $1$. Nous aimerions que la borne exponentielle de la pièce équilibrée s'étende à *toute* variable aléatoire bornée. Le lemme qui le permet constitue le principal ingrédient technique de cette section, et sa démonstration repose sur un fait élémentaire concernant la variance.

<!--en:fe825fae-->
**Proposition (variance d'une variable bornée).** *Si $Y$ prend ses valeurs dans $[a,b]$, alors $\textrm{Var}(Y)\leq(b-a)^2/4$, avec égalité lorsque $Y$ prend les valeurs $a$ et $b$ avec probabilité $\tfrac12$ chacune.*

<!--en:63211349-->
**Démonstration.** L'espérance minimise l'écart quadratique moyen, puisque $\mathbb{E}[(Y-c)^2]=\textrm{Var}(Y)+(\mathbb{E}[Y]-c)^2$ pour tout centre $c$. En choisissant $c=(a+b)/2$, chaque point de $[a,b]$ se situe à une distance au plus $(b-a)/2$ du milieu, d'où

<!--en:5a17d374-->
Les deux inégalités deviennent des égalités lorsque $Y$ place une masse égale aux deux extrémités $a$ et $b$. $\blacksquare$

<!--en:a7424577-->
La pièce équilibrée sur $[0,1]$ réalise précisément ce cas extrême, de variance $\tfrac14$. Munis de cette borne de variance, nous pouvons démontrer le lemme de Hoeffding.

<!--en:ccf753de-->
**Proposition (lemme de Hoeffding).** *Soit $X$ une variable aléatoire telle que $\mathbb{E}[X]=0$ et prenant ses valeurs dans $[a,b]$. Alors, pour tout $\lambda\in\mathbb{R}$,*

<!--en:7fcdc6ac-->
**Démonstration.** Nous voulons montrer que la log-fonction génératrice des moments $\psi(\lambda)=\log\mathbb{E}[e^{\lambda X}]$ ne croît pas plus vite que la parabole $\lambda^2(b-a)^2/8$. Comme $X$ est bornée, $\psi$ est finie et infiniment dérivable partout, ce qui autorise à dériver sous le signe d'espérance. En $\lambda=0$, on a $\psi(0)=\log 1=0$ et

<!--en:acfe3fa8-->
Exactement comme pour la fonction de log-partition d'une famille exponentielle (:numref:`sec_mdl-exponential-family`), la dérivée seconde de $\psi$ est une variance. Définissons la loi *penchée* $q_\lambda$ en repondérant la loi de $X$ par $e^{\lambda x}$ puis en normalisant. Sous $q_\lambda$, $\psi'(\lambda)$ est la moyenne de $X$, et une dérivation supplémentaire donne

<!--en:9158a2ab-->
Point crucial, cette inclinaison exponentielle ne fait que repondérer les points ; elle ne déplace jamais de masse hors de $[a,b]$. Notre borne de variance s'applique donc à $q_\lambda$ pour tout $\lambda$, donnant $\psi''(\lambda)\leq(b-a)^2/4$. La formule de Taylor avec reste de Lagrange achève alors la démonstration : pour un certain $\xi$ compris entre $0$ et $\lambda$,

<!--en:469c63e6-->
et le passage à l'exponentielle des deux membres fournit l':eqref:`eq_mdl-hoeffding-lemma`. $\blacksquare$

<!--en:f9b74ef7-->
En d'autres termes, toute variable aléatoire bornée et centrée possède une fonction génératrice des moments au plus égale à celle d'une gaussienne d'écart-type $(b-a)/2$. Pour une pièce centrée, $b-a=1$, si bien que le lemme redonne immédiatement la borne $\cosh(\lambda/2)\leq e^{\lambda^2/8}$ établie par développement en série entière. Une fois cet unique ingrédient acquis, notre démonstration pour la pièce se transpose mot pour mot à toute moyenne de variables bornées indépendantes.

<!--en:7be4ebfc-->
**Proposition (inégalité de Hoeffding).** *Soient $X_1,\ldots,X_n$ des variables aléatoires indépendantes telles que $X_i\in[a,b]$, et soit $\bar X = \frac1n\sum_i X_i$. Alors, pour tout $t>0$,*

<!--en:1b9f371f-->
**Démonstration.** Posons $Z_i = X_i - \mathbb{E}[X_i]$. Chaque $Z_i$ est centrée et appartient à un intervalle de longueur $b-a$, de sorte que le lemme de Hoeffding s'applique à chaque terme. Pour tout $\lambda>0$, la méthode de Chernoff de l':eqref:`eq_mdl-chernoff` et la règle du produit donnent

<!--en:e2d7d4bc-->
C'est la même parabole que celle minimisée pour la pièce, avec $(b-a)^2$ à la place de $1$. Son minimum est atteint en $\lambda = 4t/(b-a)^2$, où l'exposant vaut $-2nt^2/(b-a)^2$. Appliquer le même raisonnement à $-Z_i$ majore la queue inférieure par la même quantité, et l'addition des deux queues produit le facteur $2$. $\blacksquare$

<!--en:50cf3031-->
Ainsi, la moyenne empirique de $n$ variables indépendantes bornées s'écarte de son espérance d'au moins $t$ avec une probabilité qui décroît exponentiellement en $nt^2$, où $t$ est mesuré en unités de l'amplitude $b-a$. Relevons ce que la borne n'exige *pas* : ni caractère gaussien, ni estimation de la variance, ni passage à la limite asymptotique. Elle ne demande que le caractère borné et l'indépendance, et vaut pour tout $n$ fini. L'indépendance est en revanche bel et bien indispensable : la borne ne s'applique pas aux échantillons corrélés d'une chaîne de Markov.

<!--en:75e82ffc-->
En relisant la démonstration, vous constaterez que nous n'avons jamais eu besoin que tous les intervalles aient la même longueur. Si les variables indépendantes centrées vérifient $Y_i\in[a_i,b_i]$, le produit des majorations du lemme de Hoeffding remplace $n(b-a)^2$ par $\sum_i(b_i-a_i)^2$, et la même minimisation quadratique donne

<!--en:c2053c1e-->
Nous mettrons bientôt à profit cette version à amplitudes inégales pour analyser les directions aléatoires en grande dimension.

<!--en:4443fb29-->
Traduisons l'inégalité de Hoeffding en une taille pratique de jeu de test. Pour des pertes à valeurs dans $[0,1]$, nous avons $b-a=1$, de sorte que la probabilité d'échec est au plus $\delta$ dès que $n\geq\log(2/\delta)/(2t^2)$. Pour estimer un taux d'erreur à $t=0.01$ près avec une probabilité d'échec $\delta=0.05$, il nous faut $n\geq\log 40/(2\cdot10^{-4})=18{,}444.4$, soit $18{,}445$ exemples de test. C'est le chiffre annoncé au :numref:`chap_classification_generalization`, environ le double des 9604 exemples suggérés par l'approximation gaussienne asymptotique.

<!--en:0ef32e6d-->
De manière équivalente, égaler à $\delta$ le membre de droite de l':eqref:`eq_mdl-hoeffding` et résoudre en $t$ fournit la formulation par intervalle de confiance utilisée en pratique : avec une probabilité d'au moins $1-\delta$,

<!--en:4feee026-->
Tout comme pour l'intervalle gaussien $\hat\mu\pm1.96\,\hat\sigma/\sqrt n$, la demi-largeur se contracte à la vitesse $1/\sqrt n$, mais elle s'accompagne d'une garantie stricte à échantillon fini.

<!--en:2398c3e5-->
Revenons à notre classifieur commettant 830 erreurs sur 10 000 images au seuil $\delta=0.05$ : Hoeffding donne $\pm1.36\%$, contre l'intervalle gaussien $\pm1.96\sqrt{0.083\cdot0.917/10^4}=\pm0.54\%$. Les deux ne diffèrent que par leurs constantes : Hoeffding remplace l'écart-type empirique $\hat\sigma=0.28$ par sa valeur dans le pire des cas $(b-a)/2=0.5$, et le quantile gaussien $1.96$ par $\sqrt{2\log(2/\delta)}=2.72$, rendant l'intervalle $2.5$ fois plus large. Dès que la dispersion réelle des données est bien inférieure à leur amplitude, Hoeffding se montre inévitablement prudent, écart que l'inégalité de Bernstein va combler ci-dessous.

<!--en:7e5e4b8f-->
On pourrait se demander si la constante $\tfrac18$ du lemme de Hoeffding peut être améliorée. Il n'en est rien : une variable plaçant une probabilité $\tfrac12$ en chaque extrémité de $[a,b]$ atteint $\tfrac18$ à l'ordre deux en $\lambda$ (exercice :exref:`ex_mdl-concentration-generalization-random-signs`).

<!--en:58aa8009-->
### La pièce équilibrée en chiffres

<!--en:489840b6-->
Voyons à quel point la borne de Hoeffding $2e^{-2nt^2}$ s'approche de la queue exacte de la pièce équilibrée en $t=0.1$. Nous affichons les deux valeurs ainsi que leur rapport, et les traçons aux côtés de la borne de Tchebychev en fonction de $n$ sur une échelle logarithmique.

<!--en:0cd3e47c-->
Pour $n=10$, les deux bornes dépassent $1$ et n'apportent aucune information. Pour $n=100$, la valeur $0.25$ de Tchebychev est même légèrement plus serrée que la valeur $0.27$ de Hoeffding : à petite taille d'échantillon, ce sont les constantes dominantes qui trânchent, et Tchebychev tire parti de la connaissance de la variance exacte $\tfrac14$. Dès que $n$ grandit, en revanche, la décroissance exponentielle l'emporte complètement. Hoeffding reste à moins d'un facteur 15 de la queue exacte en $n=1{,}000$ et à moins d'un facteur 57 en $n=5{,}000$.

<!--en:43ff527d-->
Sur le graphique logarithmique, la queue exacte et la borne de Hoeffding dessinent deux droites presque parallèles. Le logarithme de la borne de Hoeffding diminue de $2t^2=0.02$ par lancer, tandis que la queue exacte diminue d'environ $0.0201$ par lancer. Cette pente légèrement plus forte n'est autre que la divergence de Kullback-Leibler $D_{\textrm{KL}}(0.6\|0.5)=0.6\log1.2+0.4\log0.8$ entre une pièce biaisée de probabilité $0.6$ et une pièce équilibrée (:numref:`sec_mdl-divergences-distances`). Appliquer la méthode de Chernoff avec la fonction génératrice des moments exacte d'une variable de Bernoulli permet de retrouver ce taux exact (exercice :exref:`ex_mdl-concentration-generalization-chernoff-coins`).

<!--en:c23553ef-->
Bien entendu, lorsque $n$ est minuscule, aucune inégalité ne peut fabriquer une preuve qui n'existe pas. Reprenons la pièce de l'introduction du chapitre, tombée 9 fois sur face en 13 lancers, soit un écart $t=2.5/13$ par rapport à $\tfrac12$. La borne de Hoeffding associée à un tel écart vaut $2e^{-2\cdot13\cdot(2.5/13)^2}=2e^{-0.96}\approx0.77$, ce qui n'exclut rien. Même la probabilité binomiale bilatérale exacte vaut $0.27$ : treize lancers ne permettent tout simplement pas d'écarter l'hypothèse d'une pièce équilibrée.

<!--en:d65dbf46-->
### Variables sous-gaussiennes et sous-exponentielles

<!--en:d20055f8-->
L'intervalle de Hoeffding obtenu pour notre classifieur à 8,3 % d'erreur était 2,5 fois plus large que l'intervalle gaussien, car il ne connaît que l'amplitude d'une perte 0/1 et ignore sa faible variance. L'*inégalité de Bernstein* intègre ces deux informations.

<!--en:475564f9-->
**Proposition (inégalité de Bernstein).** *Soient $X_1,\ldots,X_n$ des variables indépendantes telles que $\textrm{Var}(X_i)\leq\sigma^2$ et $|X_i-\mathbb{E}[X_i]|\leq M$. Alors, pour tout $t>0$,*

<!--en:0946fa8b-->
Une fois encore, la démonstration repose sur la méthode de Chernoff :cite:`Boucheron.Lugosi.Massart.2013`, associée à une majoration de la fonction génératrice des moments qui suit à la fois la variance et l'amplitude (détaillée à l'exercice :exref:`ex_mdl-concentration-generalization-bernstein`). Observons les deux régimes au dénominateur. Lorsque $t$ est petit, $\sigma^2$ domine $Mt/3$ et la borne se comporte comme une queue gaussienne dotée de la *vraie* variance $\sigma^2$. Lorsque $t$ est grand, le terme linéaire $Mt/3$ prend le dessus et la queue ne décroît plus qu'exponentiellement en $t$ au lieu de décroître comme une gaussienne en $t^2$.

<!--en:c8dd9145-->
Dans quelle mesure la prise en compte de la variance aide-t-elle en pratique ? Considérons un classifieur présentant un taux d'erreur de 2 % sur $n=10{,}000$ exemples de test : chaque perte 0/1 a pour variance $\sigma^2=0.02\cdot0.98$, tandis que son écart centré vérifie $M=1$. Égaler à $\delta$ le membre de droite de l':eqref:`eq_mdl-bernstein` conduit à une équation du second degré en $t$, à savoir $nt^2/(2(\sigma^2+t/3))=\log(2/\delta)$. Ci-dessous, nous résolvons cette équation quadratique pour $\delta=0.05$ aux taux d'erreur de 8,3 % et de 2 %, en regard de Hoeffding et de l'intervalle gaussien, en calculant à la fois l'estimation par substitution (qui utilise le taux observé dans la variance) et une version entièrement garantie expliquée juste après la sortie.

<!--en:7e040978-->
L'évaluation de `half_widths(p, 10000)` aux taux d'erreur de $8.3\%$ et de $2.0\%$ compare les demi-largeurs de confiance à 95 % obtenues par les quatre méthodes :

<!--en:743b7a97-->
À un taux d'erreur de 2 %, la demi-largeur de Bernstein par substitution descend à $\pm0.39\%$, contre $\pm1.36\%$ pour Hoeffding : elle est environ trois fois et demie plus serrée, et reste à un facteur $1.4$ de la valeur gaussienne asymptotique $\pm0.27\%$. À 8,3 % d'erreur, le gain est moindre mais demeure substantiel, ramenant $\pm1.36\%$ à $\pm0.76\%$.

<!--en:8f5269f3-->
À strictement parler, ces deux valeurs par substitution ($\pm0.39\%$ et $\pm0.76\%$) ne constituent pas encore de véritables garanties à échantillon fini. Le code a remplacé la variance $p(1-p)$ par son estimation issue du taux observé $\hat p$, alors que l'inégalité de Bernstein requiert un majorant de la *vraie* variance, exactement la même objection que celle formulée contre l'intervalle gaussien. Heureusement, la correction est peu coûteuse. Dès que la borne est satisfaite, le vrai taux d'erreur vaut au plus $\hat p+t$ : il suffit donc de résoudre la même équation avec la variance du pire cas $(\hat p+t)(1-\hat p-t)$. Itérer cette équation de point fixe (comme le fait la cellule) décale à peine les demi-largeurs, donnant les valeurs pleinement garanties $\pm0.43\%$ et $\pm0.79\%$. Cela apporte une réponse nette à notre question initiale : pour le classifieur commettant 830 erreurs sur 10 000 images, son véritable taux d'erreur se situe à environ $0.8\%$ près autour de 8,3 % avec un niveau de confiance de 95 %. Comme les modèles utilisés en pratique fonctionnent typiquement à des taux d'erreur de quelques pour cent, les bornes sensibles à la variance font une réelle différence.

<!--en:56216725-->
Avec un peu de recul, la démonstration de Hoeffding ne reposait que sur une seule propriété des termes sommés : leur fonction génératrice des moments était majorée par celle d'une gaussienne. Nommer cette propriété nous permet d'étendre la même démonstration à des variables aléatoires non bornées et clarifie précisément l'endroit où elle cesse de s'appliquer. Une variable aléatoire $X$ est dite **sous-gaussienne** de *paramètre de variance* (variance proxy) $\sigma^2$ si sa fonction génératrice des moments centrée ne dépasse jamais celle de $\mathcal N(0,\sigma^2)$ :

<!--en:6a7264a1-->
Toute variable sous-gaussienne possède des queues au moins aussi légères que celles d'une gaussienne : appliquer la méthode de Chernoff en $\lambda=t/\sigma^2$ fournit $P(|X-\mathbb{E}[X]|\geq t)\leq2e^{-t^2/(2\sigma^2)}$. Gardons à l'esprit qu'ici $\sigma^2$ est un *paramètre majorant*, et non nécessairement la vraie variance. Comparer à l'ordre deux en $\lambda$ les deux membres de l':eqref:`eq_mdl-subgaussian` montre que ce paramètre n'est jamais inférieur à $\textrm{Var}(X)$, et qu'il peut être beaucoup plus grand : une perte 0/1 à 2 % d'erreur a une variance de $0.0196$, alors que le lemme de Hoeffding fournit le paramètre $\tfrac14$, ce qui explique précisément la largeur de l'intervalle de Hoeffding.

<!--en:7780d7b9-->
Trois familles usuelles sont sous-gaussiennes. Une gaussienne $\mathcal N(\mu,\sigma^2)$ admet le paramètre $\sigma^2$ avec égalité ; toute variable à valeurs dans $[a,b]$ admet le paramètre $(b-a)^2/4$ d'après le lemme de Hoeffding ; et un signe aléatoire uniforme $\xi\in\{-1,+1\}$ admet le paramètre $1$, puisque $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$ d'après notre comparaison de séries antérieure. Mieux encore, le caractère sous-gaussien est préservé par passage à la moyenne : si $X_1,\ldots,X_n$ sont indépendantes de paramètre $\sigma^2$, la règle du produit confère à $\bar X$ le paramètre $\sigma^2/n$, et par suite $P(|\bar X-\mathbb{E}\bar X|\geq t)\leq2e^{-nt^2/(2\sigma^2)}$.

<!--en:32024fd7-->
Toutes les variables aléatoires régulières ne sont cependant pas sous-gaussiennes, et la toute prochaine quantité dont nous avons besoin ne l'est pas. Le carré de la norme d'un vecteur gaussien est une somme de carrés de gaussiennes centrées réduites ; or, pour une unique gaussienne centrée réduite $x$, la mise sous forme canonique donne

<!--en:ca5e4aed-->
tandis que l'espérance diverge vers l'infini pour tout $\lambda\geq\tfrac12$. Comme la fonction génératrice des moments explose en $\lambda=\tfrac12$, l':eqref:`eq_mdl-subgaussian` ne peut être vérifiée par $x^2$ pour aucun paramètre de variance : sa queue droite décroît en $e^{-t/2}$, trop lentement pour une borne gaussienne.

<!--en:b49dc61b-->
Pour autant, une majoration d'allure gaussienne de la fonction génératrice des moments reste *bel et bien* valable sur une fenêtre restreinte autour de $\lambda=0$. Nous dirons qu'une variable aléatoire $X$ est **sous-exponentielle** de paramètres $(\nu,\alpha)$ si

<!--en:549b8bcd-->
Ici, $\nu^2$ joue le rôle d'un paramètre de variance local au voisinage de $\lambda=0$, tandis que $1/\alpha$ fixe la demi-largeur de la fenêtre admissible en plafonnant la valeur de $\lambda$ que la méthode de Chernoff peut choisir. Dans la :numref:`subsec_mdl-thin-shell`, nous verrons que $x^2$ est sous-exponentielle avec $\nu=2$ et $\alpha=4$. Lorsque nous appliquons la méthode de Chernoff à une moyenne de variables sous-exponentielles, l'optimisation se scinde naturellement au bord de cette fenêtre. Vous pouvez omettre la démonstration en première lecture ; la sous-section suivante n'utilise que l'énoncé.

<!--en:95c2ab41-->
**Proposition (borne de queue sous-exponentielle).** *Soient $X_1,\ldots,X_n$ des variables indépendantes et $(\nu,\alpha)$-sous-exponentielles. Alors, pour tout $t>0$,*

<!--en:a1ee5b0e-->
**Démonstration.** Pour tout $0<\lambda\leq1/\alpha$, la méthode de Chernoff et la règle du produit majorent $P(\bar X-\mathbb{E}[\bar X]\geq t)$ par $\exp(-\lambda nt+n\lambda^2\nu^2/2)$. Lorsque $t\leq\nu^2/\alpha$, le minimiseur sans contrainte $\lambda=t/\nu^2$ appartient à la fenêtre et fournit $e^{-nt^2/(2\nu^2)}$. Lorsque $t>\nu^2/\alpha$, ce minimiseur sort de la fenêtre ; nous saturons donc $\lambda$ à la plus grande valeur admissible, $\lambda=1/\alpha$. L'exposant devient $-nt/\alpha+n\nu^2/(2\alpha^2)$, qui est majoré par $-nt/\alpha+nt/(2\alpha)=-nt/(2\alpha)$ puisque $\nu^2/\alpha<t$. La réunion des deux régimes donne un exposant au plus égal à $-\tfrac n2\min(t^2/\nu^2,t/\alpha)$. La queue inférieure s'obtient de façon identique avec $\lambda\in[-1/\alpha,0)$. $\blacksquare$

<!--en:f699a82d-->
Le contraste avec les moyennes sous-gaussiennes est désormais limpide. Les moyennes de variables bornées ou sous-gaussiennes présentent à toute échelle des queues de type gaussien en $e^{-ct^2}$. Une moyenne sous-exponentielle présente cette même queue gaussienne pour les écarts modérés inférieurs à $\nu^2/\alpha$, puis bascule plus loin vers une queue exponentielle plus lente en $e^{-nt/(2\alpha)}$.

<!--en:45577ad9-->
## Probabilités en grande dimension

<!--en:b22ac90a-->
Jusqu'ici, nos bornes protégeaient une unique moyenne empirique. Considérons à présent un vecteur aléatoire de $\mathbb{R}^d$ à $d$ coordonnées indépendantes : tant le carré de sa norme que ses produits scalaires avec d'autres vecteurs sont des sommes portant sur ces $d$ coordonnées. Les inégalités de concentration gouvernent donc la géométrie des espaces de grande dimension. Si vous abordez directement cette sous-section, seuls deux résultats de la première moitié vous seront nécessaires : la borne de queue sous-exponentielle de l':eqref:`eq_mdl-subexponential-tail` pour les carrés de normes, et l'inégalité de Hoeffding à amplitudes inégales de l':eqref:`eq_mdl-hoeffding-unequal` pour les produits scalaires.

<!--en:f7630263-->
### La coquille mince

<!--en:1b2538e2-->
Tirons un vecteur gaussien centré réduit $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf
I_{784})$, qui possède autant de coordonnées qu'une image $28\times28$. Sa densité de probabilité est maximale à l'origine. Pourtant, de façon surprenante, la probabilité que $\mathbf x$ tombe à une distance inférieure ou égale à 14 de l'origine (la moitié de sa longueur typique) vaut environ $10^{-110}$, soit la probabilité qu'une somme de 784 carrés de gaussiennes centrées réduites ne dépasse pas 196. Aucun échantillon que vous pourriez jamais simuler sur un ordinateur ne contiendra le moindre point proche du mode. Au contraire, un tirage typique a une norme de $28.0\pm0.7$.

<!--en:99ae31b5-->
L'explication tient à ce que $\|\mathbf x\|^2=\sum_{i=1}^d x_i^2$ est une somme de $d$ termes indépendants de moyenne $1$, si bien que $\|\mathbf x\|^2/d$ est simplement une moyenne empirique. Comme $x_i^2$ n'est pas bornée, l'inégalité de Hoeffding ne s'applique pas, mais notre borne sous-exponentielle traite ce cas sans difficulté.

<!--en:256dd178-->
**Proposition (concentration de la norme).** *Soit $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf I_d)$. Pour tout $0<\varepsilon\leq 1$,*

<!--en:18b98dc0-->
**Démonstration.** Le raisonnement se déroule en trois courtes étapes. Premièrement, une comparaison de séries entières (exercice :exref:`ex_mdl-concentration-generalization-chi-square-tail`) montre que la fonction génératrice des moments d'un carré centré, $e^{-\lambda}/\sqrt{1-2\lambda}$, vérifie

<!--en:99c1f53d-->
Selon la terminologie de l':eqref:`eq_mdl-subexponential`, $x_i^2$ est sous-exponentielle de paramètres $\nu=2$ et $\alpha=4$. Deuxièmement, appliquer la borne de queue sous-exponentielle de l':eqref:`eq_mdl-subexponential-tail` avec $n=d$ et $t=\varepsilon$ donne

<!--en:96f5249c-->
Troisièmement, nous passons du carré de la norme à la norme elle-même. Posons $z=\|\mathbf x\|/\sqrt d\geq0$. Dès que $|z-1|\geq\varepsilon$, on a aussi $|z^2-1|=|z-1|\,(z+1)\geq\varepsilon$, puisque $z+1\geq1$. L'événement portant sur la norme est donc inclus dans l'événement portant sur le carré de la norme et hérite de son majorant. $\blacksquare$

<!--en:cd78359b-->
En bref, la probabilité que la longueur d'un vecteur gaussien centré réduit s'écarte de $\sqrt d$ d'une fraction fixée décroît exponentiellement avec la dimension $d$. Notons que la restriction $\varepsilon\leq1$ est un artefact du passage par le *carré* de la norme, dont la queue supérieure au-delà de $\varepsilon=1$ ne décroît qu'exponentiellement en $e^{-d\varepsilon/8}$ (exercice :exref:`ex_mdl-concentration-generalization-chi-square-tail`). La norme elle-même conserve une queue gaussienne à toute échelle : dépasser $(1+\varepsilon)\sqrt d$ force le carré de la norme à dépasser $(1+2\varepsilon+\varepsilon^2)d$, événement de probabilité au plus $e^{-d\min(s,s^2)/8}$ avec $s=2\varepsilon+\varepsilon^2$ ; comme $s\geq\varepsilon^2$ et $s^2\geq4\varepsilon^2$, cette borne vaut au plus $e^{-d\varepsilon^2/8}$.

<!--en:977f9d39-->
Quelle est l'épaisseur de cette coquille de normes typiques ? Puisque $\mathbb{E}[x^4]=3$, le carré de chaque coordonnée vérifie $\textrm{Var}(x^2)=3-1=2$, d'où $\textrm{Var}(\|\mathbf x\|^2)=2d$. Linéariser la racine carrée au voisinage de $d$ donne $\|\mathbf x\|\approx\sqrt d+(\|\mathbf x\|^2-d)/(2\sqrt d)$, de sorte que l'écart-type de $\|\mathbf x\|$ vaut approximativement $\sqrt{2d}/(2\sqrt d)=1/\sqrt2
\approx0.71$, indépendamment de la dimension. Fait remarquable, une loi gaussienne centrée réduite dans $\mathbb{R}^d$ se concentre sur une coquille mince de rayon $\sqrt d$ dont l'épaisseur demeure d'ordre un aussi grande que devienne la dimension $d$.

<!--en:6576a568-->
Pourquoi toute la masse de probabilité se trouve-t-elle si loin du mode ? La densité conjointe $(2\pi)^{-d/2}e^{-\|\mathbf x\|^2/2}$ ne dépend de $\mathbf x$ qu'à travers son rayon $r=\|\mathbf x\|$, tandis que l'aire d'une sphère de rayon $r$ croît comme $r^{d-1}$. En multipliant la densité par cette aire superficielle, la loi du rayon $\|\mathbf x\|$ est proportionnelle à $r^{d-1}e^{-r^2/2}$. Lorsque $r$ augmente, le facteur géométrique $r^{d-1}$ explose alors que la densité $e^{-r^2/2}$ s'effondre ; leur produit culmine là où la dérivée de $(d-1)\log r-r^2/2$ s'annule, c'est-à-dire en $r=\sqrt{d-1}$. Le panneau (a) de la :numref:`fig_mdl-conc-shell` illustre cette compétition entre volume et densité pour $d=20$.

<!--en:9152077f-->
En un point typique de norme $\sqrt d$, la densité ponctuelle vaut $e^{-d/2}$ fois sa valeur à l'origine (un minuscule $10^{-170}$ lorsque $d=784$), mais l'aire disponible au rayon $\sqrt d$ est tellement plus grande que la quasi-totalité de la masse y réside. Le panneau (b) représente la densité exacte de $\|\mathbf x\|$ de $d=2$ à $d=512$ : les pics avancent vers l'extérieur comme $\sqrt d$ tandis que leur largeur reste ancrée près de $1/\sqrt2$.

<!--en:1fa91c78-->
![La coquille mince. (a) Pour $d=20$, la densité gaussienne $e^{-r^2/2}$ décroît avec le rayon $r$, le volume $r^{d-1}$ de la sphère de rayon $r$ croît, et leur produit, la densité de $\|\mathbf{x}\|$, culmine en $\sqrt{d-1}$, loin de l'origine où la densité ponctuelle est maximale ; chaque courbe est normalisée à un maximum de 1. (b) Densité exacte de $\|\mathbf{x}\|$ pour $\mathbf{x}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ et $d=2,8,32,128,512$. Les centres progressent comme $\sqrt{d}$ ; les largeurs restent proches de $1/\sqrt{2}$.](../img/mdl-prob-conc-shell.svg)

<!--en:214c2c2a-->
Remarquons que notre borne capture bien le comportement exponentiel en $d$, sinon la valeur numérique exacte. Une norme inférieure à 14 en $d=784$ correspond à $\varepsilon=\tfrac12$, valeur pour laquelle l':eqref:`eq_mdl-norm-concentration` donne $2e^{-784/32}=2e^{-24.5}\approx5\times10^{-11}$, contre la valeur exacte $10^{-110}$. La constante $8$ au dénominateur est lâche, mais la conclusion qualitative, une décroissance exponentielle en $d$, vise juste.

<!--en:1aa17ceb-->
### Quasi-orthogonalité de directions aléatoires

<!--en:eb86ec4c-->
Dans la :numref:`sec_mdl-geometry-linear-algebraic-ops`, nous avons vu que le cosinus de l'angle entre un vecteur unitaire fixé et une direction aléatoire de $\mathbb{R}^d$ a pour variance $1/d$. Associé à l'inégalité de Tchebychev, cela donnait une queue faible d'ordre $1/(d\varepsilon^2)$. La concentration affine ce résultat en une queue exponentielle, ce qui nous permet ensuite de compter combien de directions aléatoires peuvent être simultanément quasi orthogonales.

<!--en:fb502286-->
Les vecteurs de signes aléatoires offrent le calcul le plus limpide. Fixons un vecteur unitaire quelconque $\mathbf u$ et tirons des signes uniformes indépendants $x_i\in\{-1,+1\}$. Chaque terme $u_ix_i$ du produit scalaire $\langle\mathbf x,\mathbf u\rangle$ est centré et appartient à $[-|u_i|,|u_i|]$, un intervalle de longueur $2|u_i|$. En injectant ces amplitudes dans notre borne de Hoeffding à amplitudes inégales de l':eqref:`eq_mdl-hoeffding-unequal`, le dénominateur devient $4\sum_i u_i^2=4$, ce qui laisse

<!--en:04f2e2e3-->
Le produit scalaire d'un vecteur de signes aléatoires avec tout vecteur unitaire fixé reste d'ordre un avec une queue gaussienne, car les contributions $\pm|u_i|$ se compensent largement. Par ailleurs, la norme de $\mathbf x$ vaut $\sqrt d$. Poser $s=\varepsilon\sqrt d$ donne immédiatement $P(|\cos(\mathbf x,\mathbf u)|\geq\varepsilon)\leq2e^{-d\varepsilon^2/2}$. Pour un vecteur gaussien centré réduit $\mathbf x$, le même comportement prévaut : le produit scalaire $\langle\mathbf x,\mathbf u\rangle$ suit lui-même une loi normale centrée réduite pour tout vecteur unitaire $\mathbf u$, obéissant ainsi exactement à la même queue $2e^{-s^2/2}$, tandis que la coquille mince maintient $\|\mathbf x\|$ à quelques pour cent de $\sqrt d$.

<!--en:db8defef-->
Munis d'une queue exponentielle, nous pouvons contrôler *de nombreuses* paires simultanément à l'aide d'un outil supplémentaire : la *borne de l'union*, selon laquelle la probabilité qu'au moins un événement parmi plusieurs se réalise est au plus égale à la somme de leurs probabilités individuelles, que ces événements soient indépendants ou non. Prenons $m$ vecteurs de signes aléatoires indépendants. Ils forment $m(m-1)/2<m^2/2$ paires distinctes, et chaque paire prise isolément vérifie $|\cos|\geq\varepsilon$ avec une probabilité au plus $2e^{-d\varepsilon^2/2}$. Par la borne de l'union, la probabilité qu'*au moins une* paire dépasse $\varepsilon$ vaut au plus $m^2e^{-d\varepsilon^2/2}$. Par conséquent, avec une probabilité d'au moins $1-\delta$, tous les cosinus par paires demeurent sous $\varepsilon$ dès que $m\leq\sqrt\delta\,e^{d\varepsilon^2/4}$. En grande dimension, vous pouvez loger un nombre *exponentiel* de vecteurs quasi orthogonaux dans $\mathbb{R}^d$.

<!--en:86b3fd8e-->
Prenons $d=784$ et $\delta=0.05$. Même cette borne prudente garantit environ 570 directions vérifiant deux à deux $|\cos|<0.2$, et environ $10^7$ directions vérifiant deux à deux $|\cos|<0.3$. Et il s'agit là de garanties dans le pire des cas sur toutes les paires ; une paire typique présente un $|\cos|$ bien plus petit, autour de $\sqrt{2/(\pi d)}\approx0.028$, soit la valeur absolue moyenne d'une gaussienne d'écart-type $1/\sqrt d$.

<!--en:bd75c022-->
Bien sûr, les plongements appris par un réseau de neurones ne sont pas des vecteurs aléatoires indépendants, et c'est précisément ce qui rend ce calcul précieux. En dimension $d=784$, une similarité cosinus de $0.3$ se situe à plus de huit écarts-types ($1/\sqrt{784}=0.036$) au-dessus de ce que produisent des directions aléatoires indépendantes. Les directions aléatoires servent ainsi d'hypothèse nulle à l'aune de laquelle se mesure la véritable structure géométrique de plongements entraînés.

<!--en:09fdcf78-->
### La coquille mince en chiffres

<!--en:d9c8a1a5-->
Nos bornes théoriques comportant des constantes lâches, mesurons directement les valeurs réelles. Notre argument de linéarisation prédit que l'écart-type de $\|\mathbf x\|$ reste proche de $1/\sqrt2\approx0.71$ en toute dimension $d$, tandis que l'approximation gaussienne prédit une moyenne de $|\cos|$ égale à $\sqrt{2/(\pi d)}$. Ci-dessous, nous tirons 10 000 paires de vecteurs gaussiens centrés réduits pour $d=2,20,200,2000$ afin de tester ces deux prédictions ; remarquez qu'une ligne du tableau fera exception.

<!--en:5b86333e-->
Comme prévu, l'écart-type de la norme vaut environ $0.65$ en $d=2$ puis se stabilise tout près de $0.7$, alors même que la norme grimpe d'environ 1,3 à 45. La seule ligne qui s'écarte de la formule asymptotique est $d=2$, où la moyenne de $|\cos|$ vaut environ $0.64$ : dans le plan, l'angle entre deux vecteurs isotropes est uniforme, ce qui donne $\mathbb{E}|\cos\theta|=2/\pi$, tandis que $\sqrt{2/(\pi d)}$ est une approximation de grande dimension. À partir de $d=20$, les valeurs mesurées (environ $0.18$, $0.057$ et $0.018$) s'accordent avec la formule à quelques pour cent près.

<!--en:688000f7-->
Deux questions complémentaires rendent cette géométrie plus parlante encore. Premièrement, quelle fraction de la masse de probabilité réside à moins de 10 % de la norme typique, à l'intérieur de la coquille $(1\pm0.1)\sqrt d$ ? Deuxièmement, les distances euclidiennes distinguent-elles encore les points proches des points éloignés ? Pour mesurer cette séparation, nous calculons le *contraste* d'un point requête, $(d_{\max}-d_{\min})/d_{\min}$ sur ses distances à 200 points aléatoires, et rapportons le contraste médian sur 100 requêtes.

<!--en:951b702a-->
Pour $d=2$, la coquille à 10 % ne capte qu'environ 15 % de la masse ; dès $d=20$, elle en capte environ 47 %, et en $d=200$ environ 95 %. Ce chiffre de 95 % recoupe notre estimation linéaire : pour $d=200$, le rapport $\|\mathbf x\|/\sqrt d$ a un écart-type de $1/\sqrt{2d}=0.05$, si bien que $\pm0.1$ couvre deux écarts-types de part et d'autre de la moyenne. En $d=2000$, la totalité des 10 000 tirages tombent dans la coquille. Parallèlement, le contraste médian des distances s'effondre d'environ 30 en $d=2$ (fluctuant entre 25 et 40 environ d'une exécution à l'autre) à environ 1,2 puis 0,27 et enfin 0,08. En $d=2000$, pour une requête typique, le plus éloigné de 200 points aléatoires est à moins de 10 % plus loin que le plus proche.

<!--en:01e0df53-->
### Conséquences pour l'apprentissage profond

<!--en:a56aa009-->
Trois pratiques courantes de l'apprentissage profond reposent directement sur cette géométrie en grande dimension.

<!--en:abe06a5f-->
**Initialisation.** L'initialisation de LeCun :cite:`LeCun.Bottou.Orr.ea.1998` tire indépendamment les éléments d'une matrice de poids $d\times d$ avec une variance $1/d$, et l'initialisation de He :cite:`He.Zhang.Ren.ea.2015` utilise une variance $2/d$ pour les réseaux ReLU (:numref:`sec_numerical_stability`). L'établissement classique de ces échelles raisonne en espérance sur tous les tirages aléatoires des poids : à l'échelle de LeCun, chaque pré-activation $\langle\mathbf w,\mathbf x\rangle$ a pour variance $\|\mathbf x\|^2/d$, que la concentration de la norme maintient proche de $1$ pour des entrées dont les coordonnées sont de variance unité. En pratique, toutefois, nous initialisons et entraînons un *unique* réseau, et non une moyenne sur une infinité de réseaux. La concentration nous indique quand cette espérance décrit fidèlement notre unique tirage.

<!--en:02bebd24-->
Pour une couche ReLU unique de largeur $d$ initialisée selon He, le rapport $\rho=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$ des carrés des normes d'activation a pour moyenne $1$ et pour variance $5/d$ (exercice :exref:`ex_mdl-concentration-generalization-depth-norms`), de sorte qu'une couche perturbe le carré de la norme d'environ $\sqrt{5/d}$, soit près de 10 % pour $d=512$. Sur $K$ couches, ces fluctuations multiplicatives s'additionnent en échelle logarithmique, conférant à $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ une variance d'environ $5K/d$. L'heuristique de variance en espérance ne décrit donc un réseau typique que tant que $K\ll d$. Pour $K=50$ et $d=512$, la variance logarithmique atteint environ $0.5$, ce qui signifie que le carré de la norme d'un réseau initialisé typique s'écarte déjà d'un facteur deux dans un sens ou dans l'autre.

<!--en:a0a3b17d-->
**Distances et plus proches voisins.** Pour deux tirages gaussiens centrés réduits indépendants, la différence vérifie $\mathbf x-\mathbf y\sim\mathcal N(\mathbf 0,2\mathbf I)$, de sorte que la concentration de la norme s'applique directement à $(\mathbf x-\mathbf y)/\sqrt2$ : chaque distance mutuelle appartient à $(1\pm\varepsilon)\sqrt{2d}$ sauf avec une probabilité au plus $2e^{-d\varepsilon^2/8}$. Appliquer la même borne de l'union que pour les directions place *toutes* les distances mutuelles entre $n$ points simultanément dans cette bande étroite dès que $d\geq(8/\varepsilon^2)\log(n^2/\delta)$, seuil qui ne croît que logarithmiquement avec $n$. Lorsque toutes les distances sont presque égales, le plus proche et le plus lointain voisin ne diffèrent que d'une faible marge relative, exactement comme l'a montré notre expérience de contraste. Les plongements appris sur des données réelles ne conservent un contraste de distance pertinent que parce que les données réelles résident au voisinage d'une structure de dimension bien plus faible. En contrepartie, ce même calcul fournit un outil puissant : une projection aléatoire vers $k$ dimensions préserve toutes les distances mutuelles entre $n$ points dès que $k$ est d'ordre $\log n$, quelle que soit la dimension ambiante (exercice :exref:`ex_mdl-concentration-generalization-johnson-lindenstrauss`).

<!--en:95b9cd1a-->
**Codes latents.** Un décodeur génératif entraîné sur des codes latents $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ ne voit presque exclusivement que des entrées dont la norme est proche de $\sqrt d$. Aussi bien la moyenne a priori (de norme $0$) que le milieu de la corde rectiligne reliant deux codes indépendants (de norme proche de $\sqrt{d/2}$) tombent profondément dans l'intérieur vide où le décodeur n'a jamais été entraîné. C'est pourquoi les praticiens interpolent généralement entre codes latents le long d'un arc sphérique plutôt que le long d'un segment de droite, comme l'illustre la :numref:`fig_mdl-conc-slerp-vs-lerp` (exercice :exref:`ex_mdl-concentration-generalization-latent-interpolation`).

<!--en:1812a590-->
![Deux façons d'interpoler entre des codes latents $\mathbf{z}_1,\mathbf{z}_2\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$. (a) Les deux codes se trouvent dans la coquille mince de rayon $\sqrt d$ (grisée) et sont quasi orthogonaux. La corde rectiligne, dite lerp, coupe à travers l'intérieur, et son milieu a une norme d'environ $\sqrt{d/2}$ ; l'arc sphérique, dit slerp, demeure dans la coquille. (b) La norme le long de chaque chemin, divisée par $\sqrt d$, pour une paire aléatoire en $d=512$.](../img/mdl-prob-conc-slerp-vs-lerp.svg)

<!--en:e1c7a56c-->
Une limite essentielle subsiste. Chaque borne établie dans cette section protège une unique quantité fixée *avant* le tirage des données. Un algorithme d'apprentissage, au contraire, examine les données et sélectionne *après coup* le meilleur modèle parmi de nombreux candidats ; or la meilleure d'un grand nombre de pièces équilibrées paraîtra toujours biaisée. Dans la :numref:`sec_mdl-generalization-bounds`, nous montrons comment étendre les inégalités de concentration pour tenir compte de cette sélection.

<!--en:30ac03ff-->
## Résumé

<!--en:3b512fe2-->
Jusqu'où la moyenne de $n$ termes indépendants peut-elle s'écarter de son espérance pour une taille d'échantillon finie $n$ ? L'inégalité de Tchebychev fournit une probabilité de queue qui ne décroît qu'en $1/n$, bien trop lentement lorsqu'il nous faut une garantie qui n'échoue presque jamais. La méthode de Chernoff applique l'inégalité de Markov à $e^{\lambda X}$, transformant la fonction génératrice des moments d'une somme indépendante en un produit avant d'optimiser en $\lambda$. Combinée au lemme de Hoeffding, elle livre la queue exponentielle $2e^{-2nt^2}$ pour des pertes à valeurs dans $[0,1]$ ainsi qu'un intervalle de confiance à échantillon fini de demi-largeur $\sqrt{\log(2/\delta)/(2n)}$ ; l'inégalité de Bernstein resserre notablement cet intervalle dès que la variance est petite devant l'amplitude. Appliquées aux $d$ coordonnées d'un vecteur aléatoire, ces mêmes idées montrent qu'une gaussienne centrée réduite se concentre sur une coquille mince de rayon $\sqrt d$ et d'épaisseur proche de $1/\sqrt2$, et qu'un nombre exponentiel de directions aléatoires sont deux à deux quasi orthogonales. Ensemble, ces résultats indiquent comment dimensionner un jeu de test, quand les heuristiques d'initialisation s'appliquent à un unique réseau entraîné et comment interpréter les similarités cosinus et les distances au sein de plongements de grande dimension.

<!--en:2294243a-->
## Exercices

<!--en:227e3d82-->
1. **Signes aléatoires sous-gaussiens.** Un signe aléatoire $\xi$ prend les valeurs $-1$ et $+1$ avec probabilité $\tfrac12$ chacune, de sorte que $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$.
    1. Déduisez-en par la méthode de Chernoff de l':eqref:`eq_mdl-chernoff` que la moyenne $\bar\xi$ de $n$ signes aléatoires indépendants vérifie $P(|\bar\xi|\geq t)\leq 2e^{-nt^2/2}$.
    1. Le lemme de Hoeffding de l':eqref:`eq_mdl-hoeffding-lemma` appliqué à $[a,b]=[-1,1]$ fournit lui aussi un paramètre de variance pour $\xi$. Comparez-le à la borne $\cosh\lambda\leq e^{\lambda^2/2}$. Développez $\log\cosh\lambda=\lambda^2/2-\lambda^4/12+\cdots$ au voisinage de $\lambda=0$, et expliquez pourquoi aucune constante strictement inférieure à $\tfrac18$ ne peut remplacer $\tfrac18$ dans l':eqref:`eq_mdl-hoeffding-lemma` pour l'ensemble des variables bornées.
   :exlabel:`ex_mdl-concentration-generalization-random-signs`

<!--en:125e54b9-->
1. **Interpolation latente.** Un modèle génératif décode des codes latents $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ avec $d=512$. Soient $\mathbf z_1,\mathbf z_2$ deux codes indépendants et $\mathbf z(\gamma)=(1-\gamma)\mathbf z_1+\gamma\mathbf z_2$ leur interpolation linéaire pour $\gamma\in[0,1]$.
    1. Déterminez la loi de $\mathbf z(\gamma)$ ainsi que la valeur approchée de $\|\mathbf z(\gamma)\|$. Pour quelle valeur de $\gamma$ cette norme est-elle minimale ?
    1. Utilisez l':eqref:`eq_mdl-norm-concentration` pour majorer la probabilité que le point milieu $\mathbf z(\tfrac12)$ ait une norme au moins égale à $0.9\sqrt d$, autrement dit qu'il atteigne la coquille $(1\pm 0.1)\sqrt d$ dans laquelle résident les codes typiques. Calculez ensuite la probabilité exacte, égale à $P(\chi^2_{512}\geq 2\cdot0.81\cdot512)$ pour une variable du khi-deux à 512 degrés de liberté (`scipy.stats.chi2.sf`). De combien d'ordres de grandeur la borne est-elle lâche ?
    1. L'interpolation sphérique :cite:`White.2016` remplace la corde par l'arc

       $$\tilde{\mathbf z}(\gamma)=\frac{\sin((1-\gamma)\theta)}{\sin\theta}\,\mathbf z_1+\frac{\sin(\gamma\theta)}{\sin\theta}\,\mathbf z_2,$$

       où $\theta$ désigne l'angle entre $\mathbf z_1$ et $\mathbf z_2$. Montrez que $\|\tilde{\mathbf z}(\gamma)\|=r$ pour tout $\gamma$ lorsque $\|\mathbf z_1\|=\|\mathbf z_2\|=r$. Quelle valeur approche $\theta$ pour $d=512$, et pourquoi ?
   :exlabel:`ex_mdl-concentration-generalization-latent-interpolation`

<!--en:bc8f83f3-->
1. [code] **Borne de Chernoff pour une pièce.** ● Soit $\hat p$ la proportion de faces obtenues lors de $n$ lancers indépendants d'une pièce de biais $p$, et soit $a>p$.
    1. Appliquez la méthode de Chernoff de l':eqref:`eq_mdl-chernoff` à $n\hat p$, dont la fonction génératrice des moments vaut $(1-p+pe^\lambda)^n$. Optimisez en $\lambda$ et montrez que $P(\hat p\geq a)\leq e^{-n\,D_{\textrm{KL}}(a\|p)}$, où $D_{\textrm{KL}}(a\|p)=a\log\frac ap+(1-a)\log\frac{1-a}{1-p}$.
    1. Montrez que $D_{\textrm{KL}}(a\|p)\geq 2(a-p)^2$ en étudiant la dérivée seconde par rapport à $a$, de sorte que la borne de (a) n'est jamais plus faible que la borne unilatérale de Hoeffding. Évaluez les deux exposants pour $p=\tfrac12$ et $a=0.6$.
    1. Ajoutez la borne bilatérale $2e^{-n\,D_{\textrm{KL}}(0.6\|0.5)}$ comme colonne supplémentaire au tableau de la :numref:`subsec_mdl-tail-bounds-numerical`, pour $n\in\{10,100,1000,5000\}$. Le rapport entre la queue exacte et cette borne continue de diminuer avec $n$. Comment évolue-t-il en fonction de $n$, et qu'indique ce comportement sur le facteur perdu par la méthode de Chernoff ?
   :exlabel:`ex_mdl-concentration-generalization-chernoff-coins`

<!--en:4a53418c-->
1. **Queue du khi-deux.** ● La démonstration de l':eqref:`eq_mdl-norm-concentration` s'appuie sur la majoration de l':eqref:`eq_mdl-chi2-mgf` pour $x^2-1$ avec $x\sim\mathcal N(0,1)$, énoncée sans calcul dans la démonstration.
    1. Montrez que $\mathbb{E}[e^{\lambda(x^2-1)}]=e^{-\lambda}/\sqrt{1-2\lambda}$ pour $\lambda<\tfrac12$ par mise sous forme canonique dans l'intégrale gaussienne.
    1. Développez $\log\mathbb{E}[e^{\lambda(x^2-1)}]$ en série entière en $2\lambda$ et démontrez l':eqref:`eq_mdl-chi2-mgf`. La série débute au terme quadratique.
    1. La démonstration de l':eqref:`eq_mdl-norm-concentration` choisit $\lambda=\varepsilon/4$, qui n'est admissible que pour $\varepsilon\leq 1$. Pour $\varepsilon>1$, posez $\lambda=\tfrac14$ et majorez $P(\|\mathbf x\|^2\geq(1+\varepsilon)d)$. Le résultat décroît-il en $e^{-c\varepsilon^2}$ ou en $e^{-c\varepsilon}$ en fonction de $\varepsilon$, et à quel régime de l':eqref:`eq_mdl-subexponential-tail` appartient-il ?
   :exlabel:`ex_mdl-concentration-generalization-chi-square-tail`

<!--en:38ab07cc-->
1. [code] **Normes d'activation à travers la profondeur.** ● Considérez un réseau ReLU de largeur $d$ et de profondeur $K$ sans biais, $\mathbf h_k=\mathrm{ReLU}(\mathbf W_k\mathbf h_{k-1})$, dont les poids sont tirés indépendamment selon $\mathcal N(0,2/d)$ (initialisation de He, :numref:`sec_numerical_stability`). Posons $\rho_k=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$. Les fluctuations de ces normes avec la profondeur et la largeur ont été analysées par :citet:`Hanin.Nica.2020`.
    1. Montrez que, sachant $\mathbf h_{k-1}\ne\mathbf 0$, le rapport $\rho_k$ a même loi que $\frac2d\sum_{j=1}^d\mathrm{ReLU}(g_j)^2$ avec des variables indépendantes $g_j\sim\mathcal N(0,1)$, quelle que soit la direction de $\mathbf h_{k-1}$. Déduisez-en que $\mathbb{E}[\rho_k]=1$ et $\textrm{Var}(\rho_k)=5/d$, en utilisant $\mathbb{E}[g^2]=1$ et $\mathbb{E}[g^4]=3$.
    1. Écrivez $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ comme une somme de $K$ termes indépendants ($\rho_k=0$ a une probabilité $2^{-d}$ par couche ; négligez cet événement). Développez $\log\rho$ à l'ordre deux autour de $1$ et prédisez la moyenne et la variance de cette somme en fonction de $K/d$.
    1. Simulez $1{,}000$ réseaux pour chaque largeur $d\in\{32,128\}$ et chaque profondeur $K\in\{1,10,50\}$, chacun muni d'une nouvelle entrée gaussienne centrée réduite. Comparez la moyenne et la variance de $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ avec (b), et indiquez la moyenne ainsi que la médiane du rapport $\|\mathbf h_K\|^2/\|\mathbf h_0\|^2$ lui-même. Le calcul de variance de la :numref:`sec_numerical_stability` donne $\mathbb{E}[\|\mathbf h_K\|^2/\|\mathbf h_0\|^2]=1$ à toute profondeur. Répétez plusieurs fois l'expérience pour $K=50$ et $d=32$. Pourquoi la moyenne empirique sur $1{,}000$ réseaux se disperse-t-elle autant autour de $1$ ? Pourquoi l'espérance ne décrit-elle pas un réseau typique dans ce régime ?
   :exlabel:`ex_mdl-concentration-generalization-depth-norms`

<!--en:2c6ee064-->
1. [code] **Les projections aléatoires préservent les distances.** ● Soit $\mathbf A\in\mathbb{R}^{k\times d}$ une matrice à coefficients indépendants tirés selon $\mathcal N(0,1/k)$.
    1. Montrez que, pour un vecteur fixé $\mathbf v\neq\mathbf 0$, le rapport $\|\mathbf A\mathbf v\|^2/\|\mathbf v\|^2$ suit la loi de $\|\mathbf g\|^2/k$ avec $\mathbf g\sim\mathcal N(\mathbf 0,\mathbf I_k)$, de sorte que, d'après l':eqref:`eq_mdl-norm-concentration`, $P(|\|\mathbf A\mathbf v\|/\|\mathbf v\|-1|\geq\varepsilon)\leq
       2e^{-k\varepsilon^2/8}$. Indication : effectuez une rotation amenant $\mathbf v$ le long du premier axe.
    1. Pour $n$ points, appliquez (a) aux $n(n-1)/2$ différences ainsi qu'une borne de l'union. Montrez que toutes les distances mutuelles sont préservées à un facteur $1\pm\varepsilon$ près avec une probabilité d'au moins $1-\delta$ dès que $k\geq(8/\varepsilon^2)\log(n^2/\delta)$, borne indépendante de $d$. C'est le lemme de Johnson-Lindenstrauss. Évaluez-la pour $n=1{,}000$, $\varepsilon=0.3$ et $\delta=0.05$.
    1. Vérifiez ce résultat sur $1{,}000$ points gaussiens centrés réduits en dimension $d=2{,}000$. Projetez vers $k\in\{50,200,800\}$ et indiquez la plus grande distorsion $|\|\mathbf A(\mathbf x_i-\mathbf x_j)\|/\|\mathbf x_i-\mathbf x_j\|-1|$ sur l'ensemble des paires, accompagnée de la fluctuation typique $1/\sqrt{2k}$. Calculez les distances mutuelles à partir de la matrice de Gram, $\|\mathbf x_i-\mathbf x_j\|^2=\|\mathbf x_i\|^2+\|\mathbf x_j\|^2-2\,
       \mathbf x_i^\top\mathbf x_j$, et non par diffusion d'un tableau de taille $1{,}000\times1{,}000\times2{,}000$. Expliquez le rapport entre ces deux valeurs à partir du nombre de paires. Dès $k=200$, la distorsion maximale est inférieure à $\varepsilon=0.3$, alors que (b) exigeait un $k$ bien plus élevé. Quelle partie de la borne est lâche : la constante 8 ou le terme en $\log n$ ?
   :exlabel:`ex_mdl-concentration-generalization-johnson-lindenstrauss`

<!--en:75b62b2d-->
1. **Inégalité de Bernstein.** ● Soit $X$ une variable centrée vérifiant $|X|\leq M$ et $\textrm{Var}(X)=\sigma^2$.
    1. Montrez que $\mathbb{E}[X^k]\leq\sigma^2M^{k-2}$ pour $k\geq2$, et déduisez-en que $\mathbb{E}[e^{\lambda X}]\leq1+\sigma^2(e^{\lambda M}-1-\lambda M)/M^2$ pour $\lambda>0$.
    1. Montrez que $e^u-1-u\leq u^2/(2(1-u/3))$ pour $0\leq u<3$ en comparant $u^k/k!$ à $(u^2/2)(u/3)^{k-2}$, c'est-à-dire en utilisant $k!\geq2\cdot3^{k-2}$. Déduisez-en à l'aide de $1+y\leq e^y$ que $\mathbb{E}[e^{\lambda X}]\leq\exp(\lambda^2\sigma^2/(2(1-\lambda M/3)))$ pour $0<\lambda<3/M$.
    1. Appliquez la méthode de Chernoff à la moyenne de $n$ telles variables en posant $\lambda=t/c$, où $c=\sigma^2+Mt/3$. Vérifiez que $\lambda<3/M$ et que $1-\lambda M/3=\sigma^2/c$, puis concluez que l'exposant vaut exactement $-nt^2/(2c)$, ce qui démontre l':eqref:`eq_mdl-bernstein`.
    1. Montrez que (b) rend $X$ sous-exponentielle au sens de l':eqref:`eq_mdl-subexponential` avec $\nu^2=2\sigma^2$ et $\alpha=2M/3$.
    1. Pour $n=10{,}000$ et $\delta=0.05$, montrez que la borne de Bernstein est moins serrée que celle de Hoeffding à la variance du pire cas $\sigma^2=\tfrac14$ d'un résultat 0/1. En dessous de quelle variance l'emporte-t-elle, et à quels taux d'erreur cela correspond-il ?
   :exlabel:`ex_mdl-concentration-generalization-bernstein`

<!--en:f64ec8df-->
[Discussions](https://d2l.discourse.group/t/36834)

<!--en:7d99d695-->
Inégalités de concentration et mesure en grande dimension<br>**méthode de Chernoff · bornes de Hoeffding et de Bernstein · queues sous-gaussiennes et sous-exponentielles · coquille gaussienne mince · quasi-orthogonalité**

<!--en:06612cd9-->
::: {.slide title="830 erreurs sur 10 000 images : peut-on se fier à la moyenne ?"}

<!--en:25d9aa8a-->
[Motivation et problème central]{.kicker}

<!--en:dab830e9-->
- **TCL asymptotique ($\pm 0.54\%$ à $95\%$) :** étroit, mais exact seulement lorsque $n \to \infty$ et tributaire de l'estimation par substitution $\hat{\sigma}$.

<!--en:c93660e1-->
- **Queue polynomiale de Tchebychev ($\sigma^2 / nt^2 \le \delta$) :** donne $\pm 2.24\%$ pour $\delta = 0.05$, et explose en un inutile **$\pm 500\%$** pour $\delta = 10^{-6}$.

<!--en:ee74bb73-->
- **Concentration exponentielle (Hoeffding et Bernstein) :** certifie **$\pm 1.36\%$** pour $\delta = 0.05$ et **$\pm 2.69\%$** pour $\delta = 10^{-6}$ (resserrés par Bernstein tenant compte de la variance à **$\pm 0.79\%$** et **$\pm 1.66\%$**).

<!--en:043e3df1-->
::: {.slide title="Pourquoi la queue polynomiale de Tchebychev ne suffit pas"}

<!--en:ef71b7c8-->
[Décroissance polynomiale face à la décroissance exponentielle]{.kicker}

<!--en:4d7da2fb-->
Appliquer l'inégalité de Markov au carré de l'écart $(\bar{X} - \mu)^2$ donne l'inégalité de Tchebychev $P(\lvert\bar{X} - \mu\rvert \ge t) \le \frac{\sigma^2}{nt^2}$, qui ne décroît qu'en $1/n$. Comparer la borne de Tchebychev $25/n$ à la queue binomiale exacte $P(\lvert\hat{p} - 0.5\rvert \ge 0.1)$ sur $n$ lancers de pièce équilibrée révèle le fossé :

<!--en:c56bfa83-->
- **Huit ordres de grandeur d'écart en $n = 1{,}000$ :** la queue exacte vaut $2.7 \times 10^{-10}$ tandis que Tchebychev autorise $2.5 \times 10^{-2}$ ; en $n = 5{,}000$, l'écart atteint $42$ ordres de grandeur.

<!--en:0c067d13-->
- **Pourquoi deux moments ne suffisent pas :** Tchebychev est optimale pour certaines lois discrètes à trois points ; battre $1/n$ impose d'exploiter *tous* les moments supérieurs simultanément grâce à la fonction génératrice des moments.

<!--en:d4f3ac01-->
::: {.slide title="La méthode de Chernoff : majorants exponentiels"}

<!--en:4493de6f-->
[Exploiter tous les moments à la fois]{.kicker}

<!--en:dc12ae90-->
- **Majoration de l'indicatrice de seuil :** toute fonction positive $g(x) \ge \mathbf{1}\{x \ge t\}$ vérifie $P(X \ge t) \le \mathbb{E}[g(X)]$. Markov utilise $x/t$, Tchebychev $(x/t)^2$ et Chernoff $e^{\lambda(x-t)}$ pour $\lambda > 0$ :
  $$P(X \ge t) = P\bigl(e^{\lambda X} \ge e^{\lambda t}\bigr) \le \inf_{\lambda > 0}\, e^{-\lambda t}\,\mathbb{E}\bigl[e^{\lambda X}\bigr]$$

<!--en:9de8a3fa-->
- **Les sommes indépendantes se factorisent en produits :** pour $X_1, \dots, X_n$ indépendantes de somme $S = \sum_{i=1}^n X_i$, $\mathbb{E}[e^{\lambda S}] = \prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$, transformant l'exposant en une somme de $n$ termes.

<!--en:342228b7-->
::: {.slide title="Calcul détaillé : queue exponentielle de la pièce équilibrée"}

<!--en:b20cf19b-->
[Chernoff sur des lancers centrés]{.kicker}

<!--en:7d72fb04-->
- **1. Borne FGM d'un lancer :** pour $Z_i \in \{-\frac{1}{2}, +\frac{1}{2}\}$, $\mathbb{E}[e^{\lambda Z_i}] = \cosh(\lambda/2) \le e^{\lambda^2/8}$ car $(2k)! \ge 2^k k!$.

<!--en:8ec68eeb-->
- **2. Factorisation et optimisation :** Chernoff appliqué à $\sum_{i=1}^n Z_i \ge nt$ donne $\exp(-\lambda nt + n\lambda^2/8)$, minimisé au sommet $\lambda^* = 4t$ pour fournir $e^{-2nt^2}$.

<!--en:6eb220c6-->
::: {.slide title="Lemme de Hoeffding pour des variables bornées générales"}

<!--en:fa12bedd-->
[Majorer la fonction génératrice des cumulants]{.kicker}

<!--en:5b9d4717-->
- **Variance maximale sur $[a, b]$ :** toute loi portée par $[a, b]$ vérifie $\operatorname{Var}(Y) \le (b-a)^2/4$.

<!--en:0b1ddfec-->
- **Majoration de la courbure penchée :** la log-FGM $\psi(\lambda) = \log \mathbb{E}[e^{\lambda X}]$ vérifie $\psi(0) = \psi'(0) = 0$ et a pour dérivée seconde $\psi''(\lambda) = \operatorname{Var}_{q_\lambda}(X) \le (b-a)^2/4$, d'où $\psi(\lambda) \le \lambda^2(b-a)^2/8$ par la formule de Taylor.

<!--en:e9f994a0-->
::: {.slide title="Inégalité de Hoeffding pour les sommes indépendantes bornées"}

<!--en:d72cf239-->
[Garantie de queue à échantillon fini]{.kicker}

<!--en:1fa03902-->
Appliquer la méthode de Chernoff et le lemme de Hoeffding à des variables aléatoires indépendantes $X_1, \dots, X_n \in [a, b]$ puis minimiser $-\lambda nt + \frac{n\lambda^2(b-a)^2}{8}$ en $\lambda^* = \frac{4t}{(b-a)^2}$ établit l'**inégalité de Hoeffding** :

<!--en:dc57133f-->
- **Aucune hypothèse de loi au-delà du caractère borné et de l'indépendance :** valable pour toute taille d'échantillon finie $n$ sans connaître la vraie variance ni invoquer le théorème central limite.

<!--en:b67b4fff-->
- **Extension aux amplitudes inégales :** lorsque des variables centrées indépendantes vérifient $Y_i \in [a_i, b_i]$, le produit des bornes individuelles remplace $n(b-a)^2$ par $\sum_{i=1}^n (b_i - a_i)^2$ :
  $$P\Biggl(\Biggl\lvert\sum_{i=1}^n Y_i\Biggr\rvert \ge s\Biggr) \le 2\exp\!\left(-\frac{2s^2}{\sum_{i=1}^n (b_i - a_i)^2}\right)$$

<!--en:6a149c06-->
::: {.slide title="Dimensionner un jeu de test par l'intervalle de Hoeffding"}

<!--en:a4984420-->
[Complexité d'échantillonnage de l'évaluation]{.kicker}

<!--en:d3343867-->
Poser la probabilité d'échec $2\exp\bigl(-\frac{2nt^2}{(b-a)^2}\bigr) = \delta$ et résoudre en la demi-largeur $t$ ou en la taille d'échantillon $n$ fournit une garantie stricte à échantillon fini avec probabilité au moins $1 - \delta$ :

<!--en:e3f67938-->
- **Dimensionnement d'un jeu de test ($[a,b] = [0,1]$) :** certifier un taux d'erreur à $t = \pm 0.01$ ($1\%$) près au niveau de confiance $95\%$ ($\delta = 0.05$) requiert $n = \frac{\log 40}{2 \cdot 10^{-4}} = 18{,}445$ exemples de test (environ le double de la valeur gaussienne asymptotique $9{,}604$).

<!--en:8f711513-->
- **Coût logarithmique d'une confiance extrême :** passer de $\delta = 0.05$ à $\delta = 10^{-6}$ augmente $\log(2/\delta)$ d'un facteur inférieur à $4\times$ ($n = 72{,}544$ exemples), là où la loi en $1/\delta$ de Tchebychev exigerait $2.5 \times 10^9$ exemples.

<!--en:75c18040-->
::: {.slide title="Comparaison numérique des queues : loi binomiale exacte face à Hoeffding"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:c461ed69-->
- **Décroissance exponentielle parallèle :** en échelle logarithmique, la borne de Hoeffding $2e^{-2nt^2}$ et la queue binomiale exacte tracent deux droites quasi parallèles.

<!--en:2fc78b09-->
- **Taux de décroissance par lancer :** Hoeffding décroît de $2t^2 = 0.0200$ nat par lancer, épousant à moins de $1\%$ le taux KL exact de Cramér-Chernoff $D_{\mathrm{KL}}(0.6 \,\|\, 0.5) = 0.0201$ nat par lancer.

<!--en:7a92d8e3-->
- **Régime des petits $n$ ($n \le 13$) :** pour $9$ fois face en $13$ lancers ($t = 2.5/13$), Hoeffding donne $0.77$ et la queue exacte vaut $0.27$ ; aucune inégalité ne peut fabriquer de preuve à partir de $13$ lancers.

<!--en:dae5ad76-->
::: {.slide title="Variables aléatoires sous-gaussiennes et paramètres de variance"}

<!--en:0478e0c1-->
[Généraliser au-delà d'un support borné]{.kicker}

<!--en:ca128365-->
La démonstration de Hoeffding demandait seulement que la FGM centrée soit majorée par une FGM gaussienne. Une variable aléatoire $X$ est **sous-gaussienne** de *paramètre de variance* $\sigma^2$ si :

<!--en:c631f2bb-->
- **Familles sous-gaussiennes canoniques :** (1) $\mathcal{N}(\mu, \sigma^2)$ admet le paramètre $\sigma^2$ avec égalité ; (2) toute variable bornée $X \in [a,b]$ admet le paramètre $\sigma^2 = (b-a)^2/4$ par le lemme de Hoeffding ; (3) un signe de Rademacher $\xi \in \{-1, +1\}$ admet le paramètre $\sigma^2 = 1$.

<!--en:26d0b8e1-->
- **Conservation par moyennage :** si $X_1, \dots, X_n$ sont indépendantes et $\sigma^2$-sous-gaussiennes, alors $\bar{X}$ est $(\sigma^2/n)$-sous-gaussienne et vérifie $P(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t) \le 2e^{-nt^2/(2\sigma^2)}$.

<!--en:af786b82-->
- **Pourquoi $\sigma^2$ est un paramètre majorant :** un développement en $O(\lambda^2)$ montre que $\operatorname{Var}(X) \le \sigma^2$ ; pour une perte $0/1$ à $2\%$ d'erreur, $\operatorname{Var}(X) = 0.0196$ est $12.7\times$ plus petite que le paramètre du pire cas $1/4$ de Hoeffding.

<!--en:0aab8484-->
::: {.slide title="Pourquoi le carré d'une gaussienne n'est que sous-exponentiel"}

<!--en:0142611c-->
[Bornes FGM à deux régimes]{.kicker}

<!--en:19a017c3-->
- **Pôle de la FGM en $\lambda = 1/2$ :** pour $x_i \sim \mathcal{N}(0, 1)$, $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = e^{-\lambda}/\sqrt{1 - 2\lambda}$ diverge dès $\lambda \ge 1/2$, et n'est donc majorée par $e^{\lambda^2\nu^2/2}$ que sur $|\lambda| \le 1/\alpha$.

<!--en:37ac7479-->
- **Deux régimes de queue :** queue gaussienne non contrainte $e^{-nt^2/(2\nu^2)}$ aux petits écarts $t \le \nu^2/\alpha$ ; queue exponentielle saturée au bord $e^{-nt/(2\alpha)}$ aux grands écarts $t > \nu^2/\alpha$.

<!--en:297be539-->
::: {.slide title="Inégalité de Bernstein : tirer parti d'une faible variance"}

<!--en:3e831985-->
[Concentration sensible à la variance]{.kicker}

<!--en:b1253bc2-->
Lorsque des variables bornées $\lvert X_i - \mathbb{E}[X_i]\rvert \le M$ possèdent aussi une faible variance $\operatorname{Var}(X_i) \le \sigma^2 \ll M^2$, l'**inégalité de Bernstein** suit ces deux quantités pour relier les régimes sous-gaussien et sous-exponentiel :

<!--en:f1a42811-->
- **Combler l'écart avec le TCL :** à un taux d'erreur de $2\%$ sur $n = 10{,}000$ images, résoudre l'équation de point fixe avec la variance véritable du pire cas $(\hat{p}+t)(1-\hat{p}-t)$ livre une demi-largeur strictement garantie de **$\pm 0.43\%$**, plus de $3\times$ plus fine que la borne $\pm 1.36\%$ de Hoeffding.

<!--en:41b499c0-->
::: {.slide title="Paradoxe en grande dimension : le mode vide d'une gaussienne"}

<!--en:8f65deb7-->
[Concentration de la mesure dans R^d]{.kicker}

<!--en:1ecc0192-->
- **Où vit $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{784})$ ?** Bien que la densité $(2\pi)^{-d/2}e^{-\|\mathbf{x}\|^2/2}$ soit maximale à l'origine $\mathbf{0}$, la probabilité de tomber à une distance inférieure à $14$ de l'origine vaut $\approx 10^{-110}$.

<!--en:28b6c3fe-->
- **Densité face au volume sphérique :** intégrer sur les coquilles sphériques de rayon $r = \|\mathbf{x}\|$ multiplie la densité décroissante $e^{-r^2/2}$ par l'aire superficielle explosive $\propto r^{d-1}$ :
  $$p(r) \propto r^{d-1}e^{-r^2/2}$$

<!--en:6e4a417a-->
- **La coquille mince :** la densité radiale culmine en $r_{\mathrm{mode}} = \sqrt{d - 1} \approx \sqrt{d}$. Pour $d = 784$, la quasi-totalité de la masse de probabilité réside dans une mince coquille autour du rayon $\sqrt{784} = 28.0 \pm 0.7$.

<!--en:a6f048e8-->
::: {.slide title="Théorème : concentration de la norme euclidienne"}

<!--en:6fd8061f-->
[La borne de la coquille mince]{.kicker}

<!--en:36ddef04-->
Interpréter $\frac{1}{d}\|\mathbf{x}\|^2 = \frac{1}{d}\sum_{i=1}^d x_i^2$ comme la moyenne empirique de $d$ carrés de gaussiennes indépendantes ramène la géométrie en grande dimension à une inégalité de concentration :

<!--en:5f353713-->
1. **Coordonnées sous-exponentielles :** un développement en série entière montre que $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = \frac{e^{-\lambda}}{\sqrt{1-2\lambda}} \le e^{2\lambda^2}$ pour $\lvert\lambda\rvert \le \frac{1}{4}$, de sorte que chaque $x_i^2$ est $(\nu = 2, \alpha = 4)$-sous-exponentielle.

<!--en:088875f2-->
2. **Concentration du carré de la norme :** appliquer la borne de queue sous-exponentielle avec $n = d$ et $t = \varepsilon \le 1$ donne $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|^2}{d} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2\exp\bigl(-\frac{d}{2}\min(\frac{\varepsilon^2}{4}, \frac{\varepsilon}{4})\bigr) = 2e^{-d\varepsilon^2/8}$.

<!--en:fce6c448-->
3. **Du carré de la norme à la norme :** en posant $z = \|\mathbf{x}\|/\sqrt{d} \ge 0$, dès que $\lvert z - 1\rvert \ge \varepsilon$ on a $\lvert z^2 - 1\rvert = \lvert z - 1\rvert(z + 1) \ge \varepsilon$ puisque $z + 1 \ge 1$.

<!--en:1a7c2330-->
::: {.slide title="Épaisseur constante de la coquille en toute dimension"}

<!--en:4c33ac31-->
[Largeur en O(1) autour du rayon sqrt(d)]{.kicker}

<!--en:adabf65b-->
Quelle est l'épaisseur de la coquille autour du rayon $\sqrt{d}$ ? Comme $\mathbb{E}[x_i^4] = 3$, chaque coordonnée élevée au carré a pour variance $\operatorname{Var}(x_i^2) = 3 - 1 = 2$, d'où $\operatorname{Var}(\|\mathbf{x}\|^2) = 2d$. Linéariser la racine carrée autour de $d$ montre que l'épaisseur de la coquille ne dépend pas de la dimension :

<!--en:2e9293c4-->
::: {.slide title="Quasi-orthogonalité des vecteurs aléatoires en grande dimension"}

<!--en:9c71e6d5-->
[Angles en grande dimension]{.kicker}

<!--en:d40c5224-->
- **Hoeffding à amplitudes inégales :** pour $\mathbf{u}$ unitaire et des signes aléatoires $\mathbf{x} \in \{\pm 1\}^d$, $Y_i = u_i x_i \in [-|u_i|, |u_i|]$ vérifie $\sum (2|u_i|)^2 = 4$, maintenant $\langle\mathbf{x}, \mathbf{u}\rangle = O(1)$ tandis que $\|\mathbf{x}\| = \sqrt{d}$.

<!--en:14e713ce-->
- **Référence pour les plongements ($d = 784$) :** des vecteurs aléatoires ont un écart-type $\mathrm{sd}(\cos) = 1/\sqrt{784} = 0.036$ ($90^\circ \pm 2.1^\circ$), de sorte que $\cos = 0.30$ représente un signal $>8\sigma$.

<!--en:3a081a62-->
::: {.slide title="Empiler un nombre exponentiel de vecteurs quasi orthogonaux"}

<!--en:080ca3c6-->
[La borne de l'union dans R^d]{.kicker}

<!--en:6122c253-->
- **Capacité stricte face à capacité quasi orthogonale :** l'orthogonalité stricte ($\cos = 0$) n'autorise au plus que $m = d$ vecteurs dans $\mathbb{R}^d$.

<!--en:0be357c1-->
- **Place exponentielle dans $\mathbb{R}^{784}$ :** autoriser $|\cos| < \varepsilon$ permet de loger $m \approx 570$ vecteurs pour $\varepsilon = 0.2$ et **$m \approx 10^7$ vecteurs** pour $\varepsilon = 0.3$ ($\delta = 0.05$).

<!--en:0a1541d6-->
::: {.slide title="Effondrement du contraste des distances euclidiennes mutuelles"}

<!--en:c7cd27e8-->
[Fléau de la dimension pour les plus proches voisins]{.kicker}

<!--en:0e182179-->
Pour deux vecteurs gaussiens indépendants $\mathbf{x}, \mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$, leur différence suit $\mathbf{x} - \mathbf{y} \sim \mathcal{N}(\mathbf{0}, 2\mathbf{I}_d)$, si bien que $\|\mathbf{x} - \mathbf{y}\| / \sqrt{2d}$ se concentre autour de $1$ avec une queue en $2e^{-d\varepsilon^2/8}$ :

<!--en:23e97b6c-->
- **Tous les points aléatoires deviennent équidistants :** par une borne de l'union sur les $\binom{n}{2}$ paires, toutes les distances mutuelles entre $n$ points aléatoires résident dans $(1 \pm \varepsilon)\sqrt{2d}$ dès que $d \ge \frac{8}{\varepsilon^2}\log(n^2/\delta)$. Pour $d = 2000$, le plus éloigné de $200$ voisins aléatoires n'est qu'à $8\%$ plus loin que le plus proche.

<!--en:a21608bc-->
::: {.slide title="Conséquence 1 : initialisation des poids à travers la profondeur"}

<!--en:d2b593aa-->
[Fluctuations des initialisations de LeCun et de He]{.kicker}

<!--en:73ae2fbd-->
- **Fluctuation d'une couche :** sous l'initialisation de He ($W_{ij} \sim \mathcal{N}(0, 2/d)$), une couche ReLU de largeur $d$ fluctue de $\operatorname{sd}(\rho_k) = \sqrt{5/d} \approx 10\%$ pour $d = 512$.

<!--en:94c20c94-->
- **Rapport de forme $K/d$ :** sur une profondeur $K$, $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$, ce qui impose $K \ll d$ (ou LayerNorm et des connexions résiduelles) pour prévenir la dérive des normes.

<!--en:3c004577-->
::: {.slide title="Johnson-Lindenstrauss et arcs latents sphériques"}

<!--en:3a8e1700-->
[Projections aléatoires et interpolation générative]{.kicker}

<!--en:dabb05d0-->
- **Projections de Johnson-Lindenstrauss :** une matrice aléatoire $\mathbf{A} \in \mathbb{R}^{k \times d}$ à éléments $\mathcal{N}(0, 1/k)$ préserve toutes les distances mutuelles entre $n$ points à un facteur $1 \pm \varepsilon$ près dès que $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ (indépendamment de $d$).

<!--en:8d89c60e-->
- **Interpolation sphérique Slerp face à Lerp :** comme $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ ont une norme $\approx \sqrt{d}$ et un angle $\theta \approx 90^\circ$, leur milieu linéaire a une norme $\sqrt{d/2} \approx 0.71\sqrt{d}$ (tombant dans l'intérieur vide), tandis que Slerp demeure sur la coquille d'entraînement de rayon $\sqrt{d}$.

<!--en:7defc6e1-->
::: {.slide title="Piège : les bornes sur une moyenne isolée échouent après sélection"}

<!--en:112320e6-->
[Vers la convergence uniforme]{.kicker}

<!--en:e7b1ad81-->
Toutes les inégalités de concentration de cette section (Hoeffding, Bernstein et bornes sous-exponentielles sur la norme) reposent sur une hypothèse décisive :

<!--en:364316d4-->
**L'hypothèse de variable fixée :** la variable aléatoire moyennée (le classifieur $f$ évalué sur un jeu de test, ou le vecteur $\mathbf{v}$ projeté) doit être choisie et fixée **avant** le tirage de l'échantillon aléatoire $S$.

<!--en:52e80efc-->
- **Que se passe-t-il lors de l'entraînement et de la sélection de modèle ?** Un algorithme d'apprentissage inspecte le jeu de données $S$, évalue des milliers ou une infinité de fonctions candidates $f \in \mathcal{F}$, puis retient le vainqueur empirique $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$.

<!--en:6309428f-->
- **Biais de sélection du minimum :** même si chaque candidat a un risque réel $R(f) = 0.5$, la meilleure de $1{,}000$ moyennes empiriques sur $n = 100$ exemples atterrit systématiquement près de $0.34$. Certifier un choix $\hat{f}$ dépendant des données exige la **convergence uniforme** sur toute la classe $\mathcal{F}$ (§{sec_mdl-generalization-bounds}).

<!--en:6b26f071-->
::: {.slide title="Comparaison des bornes de queue de concentration"}

<!--en:c231a18c-->
[Markov, Tchebychev, Hoeffding, Bernstein, sous-exponentielle]{.kicker}

<!--en:09ad8349-->
- **Polynomiale face à exponentielle :** Markov ($1/\delta$) et Tchebychev ($1/(\delta t^2)$) n'exploitent qu'un ou deux moments et explosent lorsque $\delta$ est petit.

<!--en:2eca162f-->
- **Queues exponentielles via la FGM :** les bornes sous-exponentielle, de Hoeffding et de Bernstein exploitent tous les moments grâce à $e^{\lambda X}$, faisant croître la taille d'échantillon logarithmiquement en $\log(2/\delta)$.

<!--en:ad068ac1-->
- **Prise en compte de la variance :** Bernstein remplace l'amplitude du pire cas $(b-a)^2$ de Hoeffding par la vraie variance $\sigma^2$.

<!--en:650b2a69-->
::: {.slide title="Vérification des acquis : concentration et grande dimension"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:9fe435dd-->
1. **Dimensionnement d'un jeu de test à $99\%$ de confiance :** à l'aide de l'inégalité de Hoeffding pour une perte de classification $0/1$, combien d'exemples de test mis de côté faut-il pour garantir que l'exactitude empirique se situe à $\pm 1\%$ ($t = 0.01$) de la vraie exactitude avec un niveau de confiance de $99\%$ ($\delta = 0.01$) ?

<!--en:2ccf0686-->
2. **Milieu d'une corde latente face à la coquille :** deux vecteurs latents indépendants $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{512})$ sont moyennés linéairement pour former le milieu $\mathbf{z}_{\mathrm{mid}} = \frac{1}{2}(\mathbf{z}_1 + \mathbf{z}_2)$. Quelles sont les normes euclidiennes typiques de $\mathbf{z}_1$, $\mathbf{z}_2$ et $\mathbf{z}_{\mathrm{mid}}$ ?

<!--en:2c616021-->
3. **Pourquoi Bernstein surpasse Hoeffding aux faibles taux d'erreur :** pour un classifieur affichant un taux d'erreur de $1\%$ sur $n = 10{,}000$ images, pourquoi l'intervalle de confiance de Hoeffding est-il plus de $3\times$ plus large que celui de Bernstein ?

<!--en:557b98b6-->
**Réponses :**

<!--en:9f10097e-->
1. $n \ge \frac{\log(2/\delta)}{2t^2} = \frac{\log(200)}{2 \times 10^{-4}} \approx \frac{5.2983}{0.0002} = 26{,}492$ exemples de test.

<!--en:32922eda-->
2. Les tirages typiques vérifient $\|\mathbf{z}_1\| \approx \|\mathbf{z}_2\| \approx \sqrt{512} \approx 22.6 \pm 0.7$, tandis que $\mathbf{z}_{\mathrm{mid}} \sim \mathcal{N}(\mathbf{0}, \frac{1}{2}\mathbf{I}_{512})$ a pour norme typique $\sqrt{256} = 16.0 \pm 0.5$, soit plus de $9$ écarts-types de coquille sous la coquille d'entraînement.

<!--en:6e025eb4-->
3. Hoeffding majore toute variable sur $[0,1]$ avec le paramètre de variance du pire cas $\sigma^2 = 1/4 = 0.25$ (atteint uniquement en $p = 0.5$), tandis que Bernstein utilise la vraie variance de Bernoulli $\sigma^2 = 0.01 \times 0.99 \approx 0.01$, qui est $25\times$ plus petite.

<!--en:9a38c6d0-->
::: {.slide title="Résumé : concentration et géométrie en grande dimension"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:f932efc8-->
| Concept | Forme mathématique | Rôle en statistique et en apprentissage profond |

<!--en:dd3c7004-->
| **Méthode de Chernoff** | $P(S \ge nt) \le \inf_{\lambda > 0} e^{-\lambda nt}\prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$ | Transforme des sommes indépendantes en produits de FGM à décroissance exponentielle |

<!--en:067ca1ef-->
| **Inégalité de Hoeffding** | $\lvert\bar{X} - \mu\rvert \le (b-a)\sqrt{\frac{\log(2/\delta)}{2n}}$ avec prob. $\ge 1-\delta$ | Barre d'erreur libre de loi à échantillon fini ; $\log(1/\delta)$ autorise les bornes de l'union |

<!--en:1858ddd2-->
| **Inégalité de Bernstein** | $P(\lvert\bar{X} - \mu\rvert \ge t) \le 2\exp\!\left(-\frac{nt^2}{2(\sigma^2 + Mt/3)}\right)$ | Resserre les intervalles de confiance lorsque la variance $\sigma^2 \ll (b-a)^2/4$ |

<!--en:c29b407a-->
| **Coquille mince gaussienne** | $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|}{\sqrt{d}} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2e^{-d\varepsilon^2/8}$ ; $\operatorname{sd}(\|\mathbf{x}\|) \approx \frac{1}{\sqrt{2}}$ | $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ réside sur une coquille de rayon $\sqrt{d}$ et d'épaisseur $O(1)$ ; impose Slerp |

<!--en:ec227f4e-->
| **Quasi-orthogonalité** | $P(\lvert\cos(\mathbf{x}, \mathbf{u})\rvert \ge \varepsilon) \le 2e^{-d\varepsilon^2/2}$ | Un nombre exponentiel ($e^{d\varepsilon^2/4}$) de directions quasi orthogonales tient dans $\mathbb{R}^d$ |

<!--en:e2b04a0d-->
| **Profondeur et projections aléatoires** | $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$ ; JL $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ | Explique pourquoi l'initialisation de He exige $K \ll d$ et pourquoi $O(\log n)$ projections préservent les distances |
