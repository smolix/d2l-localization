<!--en:3f1a15d6-->
# Espérances et leurs gradients

<!--en:d285a975-->
Presque toutes les pertes que nous avons minimisées jusqu'ici sont des moyennes : sur un mini-lot d'exemples, sur des masques aléatoires de dropout ou sur du bruit injecté dans une entrée. Tant que la source d'aléa ne dépend pas des paramètres du modèle, dériver une telle moyenne est immédiat. La dérivée d'une moyenne est égale à la moyenne des dérivées, si bien que la descente de gradient par mini-lots la calcule directement sans outillage supplémentaire. La difficulté surgit lorsque les paramètres gouvernent la distribution de probabilité elle-même. Un autoencodeur variationnel tire son code latent suivant une loi dont la moyenne et la variance sont produites par son encodeur ; un agent à gradient de politique (:numref:`sec_policygradient`) échantillonne des actions suivant la politique même qu'il cherche à améliorer. Dans les deux cas, l'objectif est une espérance prise sur des échantillons dont la distribution se déplace avec les paramètres, alors qu'un échantillon, une fois tiré, n'est qu'un nombre : il ne garde aucune mémoire du paramètre qui l'a engendré.

<!--en:0e647f2b-->
Considérons le problème le plus simple de ce type. Soit $X\sim\mathcal N(\theta,1)$ une variable aléatoire gaussienne de moyenne $\theta$ et de variance unité, et prenons la perte quadratique en espérance

<!--en:70bed0aa-->
L'expression explicite s'obtient immédiatement en écrivant $X=\theta+Z$ où $Z$ suit une loi normale centrée réduite : $\mathbb{E}[(\theta+Z)^2]=\theta^2+2\theta\,\mathbb{E}[Z]+\mathbb{E}[Z^2]$, avec $\mathbb{E}[Z]=0$ par symétrie et $\mathbb{E}[Z^2]=1$ (:numref:`subsec_mdl-integration-by-parts`). En $\theta=1.5$, la dérivée exacte vaut $\ell'(1.5)=3$. En pratique, toutefois, un modèle peut tirer des échantillons de $X$ mais ne sait pas évaluer $\ell(\theta)$ sous forme fermée. Comment pouvons-nous dès lors estimer $\ell'(\theta)$ à partir des seuls échantillons ?

<!--en:b1d3ee51-->
L'analyse offre deux réponses fondamentalement différentes. Toutes deux expriment l'espérance sous forme d'intégrale (:numref:`sec_mdl-integral_calculus`) et font passer la dérivée sous le signe intégral. À partir de là, elles bifurquent : l'estimateur par *fonction de score* dérive la densité de probabilité sans toucher aux échantillons, tandis que l'estimateur *trajectoriel* (pathwise) dérive les échantillons sans toucher à la densité du bruit. Aucune des deux méthodes ne domine dans toutes les situations, et les comparer (:numref:`subsec_mdl-stochastic-gradient-estimators`) constitue l'objectif central de cette section. Rappelons d'abord brièvement comment les espérances s'écrivent sous forme d'intégrales et établissons quand il est légitime de faire passer une dérivée sous le signe intégral, car c'est à cette étape que de subtiles erreurs peuvent se glisser.

<!--en:9338789b-->
## Les espérances vues comme intégrales

<!--en:3b603a20-->
Avant de dériver quoi que ce soit, fixons nos notations pour les densités et les espérances. Le chapitre de probabilités développe ces deux notions en détail (:numref:`sec_mdl-random_variables`) ; nous les reformulons ici dans le langage intégral de la section précédente. Une **densité** de probabilité sur un domaine $\mathcal X$ est une fonction positive ou nulle dont l'intégrale totale vaut $1$ :

<!--en:373ce6f4-->
La probabilité qu'une variable aléatoire $X$ de densité $p$ tombe dans un intervalle $[a, b]$ est l'aire située sous la courbe de $p$ sur cet intervalle, $P(a\le X\le b)=\int_a^b p(x)\,dx$ (:numref:`sec_mdl-random_variables`). Comme une densité mesure une probabilité par unité de longueur et non une probabilité elle-même, sa valeur peut dépasser $1$ ; par exemple, la densité uniforme sur $[0,\tfrac12]$ vaut $2$ en tout point de son support. Notre principal fil rouge est la **loi normale centrée réduite** $\mathcal N(0,1)$, dont la densité $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ est normalisée par l'intégrale gaussienne de la :numref:`sec_mdl-integral_calculus`.

<!--en:d0ccdf79-->
Une **espérance** calcule la moyenne pondérée de $X$, ou d'une fonction $g(X)$, en pondérant chaque réalisation par sa densité de probabilité :

<!--en:8826562a-->
L'espérance $\mathbb{E}[g(X)]$ est bien définie dès que l'intégrale converge absolument, $\int_{\mathcal X}|g(x)|\,p(x)\,dx<\infty$. Les lois à queues lourdes peuvent mettre cette condition en défaut ; la densité de Cauchy de l'exercice :exref:`ex_mdl-integral-calculus-heavy-tails`, par exemple, n'admet pas de moyenne finie.

<!--en:8228c5e8-->
En apprentissage profond, les espérances admettent rarement une expression explicite, et elles vivent souvent dans des espaces de plusieurs milliers de dimensions où toute quadrature numérique sur une grille est hors de question. À la place, nous tirons des échantillons indépendants $x_1,\ldots,x_n$ suivant $p$ et formons la moyenne empirique $\frac1n\sum_{i=1}^n g(x_i)$, appelée estimation de *Monte-Carlo*. Si un échantillon individuel $g(X)$ possède un écart-type $\sigma$, la moyenne de Monte-Carlo présente une erreur en moyenne quadratique égale à $\sigma/\sqrt n$, indépendamment de la dimension (:numref:`subsec_mdl-monte-carlo`). Les deux estimateurs de gradient étudiés dans cette section sont des moyennes de Monte-Carlo de cette forme. Comme tous deux sont sans biais pour le même vrai gradient, ils ne diffèrent que par la dispersion d'un échantillon individuel, ce qui fait de l'écart-type à un échantillon $\sigma$ l'étalon naturel pour les comparer.

<!--en:e20f990a-->
## Dérivation sous le signe intégral

<!--en:1477f52a-->
### La permutation

<!--en:b5602bf7-->
Notre perte jouet $\ell(\theta)=\mathbb{E}[X^2]$ est une intégrale qui varie avec un paramètre $\theta$. En général, un paramètre peut agir sur une intégrale en deux endroits : par l'intermédiaire des bornes d'intégration, cas pris en charge par le théorème fondamental de l'analyse (:numref:`sec_mdl-integral_calculus`), ou à travers l'intégrande lui-même.

<!--en:56d252b2-->
Lorsque les bornes d'intégration sont fixes et que seul l'intégrande dépend de $\theta$, nous dérivons en faisant passer l'opérateur de dérivation à l'intérieur de l'intégrale :

<!--en:fdc5a885-->
Géométriquement, le taux de variation de l'aire totale est égal à l'intégrale du taux de variation ponctuel de la hauteur. Nous appellerons cet échange de la dérivée et de l'intégrale la *permutation* (swap) ; nos deux estimateurs de gradient s'appuient dessus. À première vue, l'identité paraît anodine, puisqu'une dérivée est une limite de taux d'accroissement, une intégrale une limite de sommes, et que sommes finies et différences commutent toujours. Pourtant, échanger deux passages à la limite ne va jamais de soi et exige des hypothèses de régularité. Sur un intervalle borné en $x$, la continuité de $\partial_\theta f$ par rapport au couple de variables suffit. Sur un domaine non borné, il nous faut en outre une fonction intégrable de $x$ qui domine $|\partial_\theta f(x,\theta')|$ pour tout $\theta'$ voisin de $\theta$ (conséquence immédiate du théorème de convergence dominée, admis ici d'après :cite:`Folland.1999`). Pour notre exemple fil rouge $f(x,\theta)=x^2p_\theta(x)$ avec une densité gaussienne, une telle fonction dominante existe toujours car la queue gaussienne décroît plus vite que ne croît n'importe quel polynôme.

<!--en:a40c20bc-->
### La règle de Leibniz

<!--en:e93e67ef-->
Lorsque les bornes d'intégration se déplacent elles aussi avec $\theta$, la simple permutation est incomplète et donne un résultat erroné. La règle de Leibniz fournit les termes de bord manquants : la variation intérieure et le balayage des bornes s'additionnent simplement (:numref:`fig_mdl-leibniz-boundary`).

<!--en:fe9a187b-->
**Proposition (règle de Leibniz).** *Soient $f$ et $\partial_\theta f$ continues sur un domaine contenant $\{(x,\theta):x\in[a(\theta),b(\theta)]\}$ pour $\theta$ dans un intervalle ouvert, et soient $a$ et $b$ dérivables. Alors*

<!--en:169bec48-->
**Démonstration.** Posons $H(\alpha,\beta,\theta)=\int_\alpha^\beta f(x,\theta)\,dx$. D'après le théorème fondamental de l'analyse, $\partial_\beta H=f(\beta,\theta)$ et $\partial_\alpha H=-f(\alpha,\theta)$, tandis que la permutation sur l'intervalle borné $[\alpha,\beta]$ donne $\partial_\theta H=\int_\alpha^\beta\partial_\theta f\,dx$. Comme ces trois dérivées partielles sont continues, la règle de la chaîne à plusieurs variables (:numref:`sec_mdl-chain-rule-graphs`) s'applique à la composée $\theta\mapsto H(a(\theta),b(\theta),\theta)$ et combine les trois termes pondérés par $a'(\theta)$, $b'(\theta)$ et $1$. $\blacksquare$

<!--en:c19a50dc-->
![La règle de Leibniz pour $f(x,\theta)=x/\theta$ sur $[0,\theta]$, l'exemple uniforme. Lorsque $\theta$ augmente de $d\theta$, la courbe de l'intégrande se déplace vers $f(\cdot,\theta+d\theta)$ (en tireté ; ici elle s'abaisse, de sorte que la zone hachurée représente l'aire perdue), tandis que la borne droite s'écarte vers l'extérieur et balaie une bande de hauteur $f(b,\theta)$ et de largeur $b'\,d\theta$.](../img/mdl-cal-leibniz-boundary.svg)

<!--en:247352ce-->
Oublier le terme de bord n'est pas une légère imprécision ; cela peut inverser le signe de la dérivée. Supposons $X$ uniforme sur $[0,\theta]$, de densité $1/\theta$ sur cet intervalle. Sa moyenne vaut $\mathbb{E}[X]=\int_0^\theta\frac x\theta\,dx=\frac\theta2$, dont la dérivée est $+\tfrac12$. Dériver uniquement l'intégrande donne $\int_0^\theta-\frac{x}{\theta^2}\,dx=-\tfrac12$, qui est de signe opposé. Ajouter la contribution de la borne supérieure $f(\theta,\theta)\,b'(\theta)=\frac\theta\theta\cdot1=1$ rétablit la vraie dérivée, $-\tfrac12+1=+\tfrac12$. Chaque fois que le support d'une loi dépend du paramètre, la simple permutation seule n'est pas valide (l'exercice :exref:`ex_mdl-integral-calculus-moving-support` traite le cas de $\mathbb{E}[X^2]$).

<!--en:32f61b8d-->
### Log-intégrale-exp

<!--en:0c269f13-->
La permutation produit également l'analogue continu de la fonction log-somme-exp. En appliquant la règle de la chaîne et l':eqref:`eq_mdl-diff-under-integral` à $\log\int e^{\theta x}p(x)\,dx$, nous obtenons

<!--en:e600e67b-->
Le membre de droite est la moyenne de $x$ sous la densité exponentiellement *inclinée* (tilted) proportionnelle à $e^{\theta x}p(x)$. Pour la densité de la loi normale centrée réduite, la mise sous forme canonique $\theta z-\tfrac12z^2=\tfrac12\theta^2-\tfrac12(z-\theta)^2$ montre que la densité inclinée est $\mathcal N(\theta,1)$ et que $\log\mathbb{E}[e^{\theta Z}]=\theta^2/2$, dont la dérivée $\theta$ est bel et bien la moyenne inclinée. Tout comme le gradient de log-somme-exp est le vecteur softmax, le gradient de log-intégrale-exp est une espérance. Nous retrouverons cette identité sous la forme de la dérivée $A'(\eta)$ de la fonction log-partition dans la :numref:`sec_mdl-exponential-family`.

<!--en:1b3e03ee-->
## Gradients par fonction de score et par reparamétrisation

<!--en:94ff0dca-->
L'application de la permutation à une perte en espérance fournit l'intégrale $\int g(x)\,\partial_\theta p_\theta(x)\,dx$. Malheureusement, nous ne pouvons pas estimer cette intégrale directement par échantillonnage de Monte-Carlo : $\partial_\theta p_\theta$ n'est pas une densité de probabilité (elle prend des valeurs positives et négatives et son intégrale est nulle), si bien que nous ne pouvons pas tirer d'échantillons suivant elle. Deux identités simples réécrivent cette intégrale sous la forme d'une espérance estimable à partir d'échantillons.

<!--en:19b0f589-->
### L'estimateur par fonction de score

<!--en:1dc30004-->
Soit $p_{\boldsymbol\theta}$ une densité paramétrée par $\boldsymbol\theta$. En appliquant la règle de la chaîne à $\log p_{\boldsymbol\theta}(x)$, on obtient l'**identité de la dérivée logarithmique** :

<!--en:56acc4b3-->
Autrement dit, le gradient d'une densité est égal à cette densité multipliée par le gradient de son logarithme, vecteur appelé le **score** $\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}$. Dès lors que la permutation est licite et que le support de $p_{\boldsymbol\theta}$ ne se déplace pas avec $\boldsymbol\theta$, le score est d'espérance nulle : $\mathbb{E}[\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\int\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}\int p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}1=\mathbf 0$. La densité uniforme sur $[0,\theta]$ montre pourquoi la fixité du support est indispensable : son score vaut $\partial_\theta\log(1/\theta)=-1/\theta$, dont l'espérance est $-1/\theta\ne0$, car la dérivation de $\int_0^\theta p_\theta(x)\,dx=1$ fait également apparaître le terme de bord $p_\theta(\theta)=1/\theta$. La propriété de moyenne nulle du score constitue aussi le point de départ de l'information de Fisher (:numref:`sec_mdl-maximum_likelihood`).

<!--en:07bc2d7f-->
En multipliant l':eqref:`eq_mdl-log-derivative` par une fonction $g(x)$ indépendante de $\boldsymbol\theta$ puis en intégrant, nous obtenons l'**identité de la fonction de score** :

<!--en:4a3fd967-->
Cette identité retransforme le gradient d'une perte en espérance en une espérance sous $p_{\boldsymbol\theta}$ : la perte $g(x)$ de chaque échantillon est pondérée par l'intensité avec laquelle $\boldsymbol\theta$ accroît la log-probabilité de cet échantillon. Pour l'estimer par Monte-Carlo, nous tirons des échantillons $x_i\sim p_{\boldsymbol\theta}$ et faisons la moyenne des $g(x_i)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x_i)$. En apprentissage par renforcement, il s'agit de l'estimateur REINFORCE des méthodes de gradient de politique (:numref:`sec_policygradient`) :cite:`Williams.1992`. (Si $g$ dépend également directement de $\boldsymbol\theta$, la règle de dérivation d'un produit ajoute simplement le terme $\mathbb{E}[\nabla_{\boldsymbol\theta}g(X,\boldsymbol\theta)]$.)

<!--en:20003492-->
Comme le score est de moyenne nulle, nous pouvons retrancher de $g(X)$ n'importe quelle **ligne de base** (baseline) constante $b$ (indépendante de $x$) sans biaiser l'estimateur (:numref:`sec_baselines`) : $\mathbb{E}[(g(X)-b)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\mathbb{E}[g(X)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]$. Un bon choix de $b$ permet de réduire considérablement la variance de l'estimation.

<!--en:973453ba-->
### L'estimateur trajectoriel

<!--en:bccdef04-->
La seconde identité restitue à l'échantillon la mémoire de $\boldsymbol\theta$. Bien souvent, un échantillon issu de $p_{\boldsymbol\theta}$ peut être engendré en appliquant une transformation déterministe $x=T_{\boldsymbol\theta}(\mathbf z)$ à une variable de bruit auxiliaire $\mathbf z\sim q$ dont la loi ne dépend pas de $\boldsymbol\theta$. Une variable aléatoire gaussienne $\mathcal N(\mu,\sigma^2)$, par exemple, s'écrit simplement $\mu+\sigma z$ avec $z\sim\mathcal N(0,1)$. Réécrire l'espérance comme une intégrale par rapport à $\mathbf z$ retire entièrement $\boldsymbol\theta$ de la densité, de sorte que la permutation fournit l'**identité trajectorielle** :

<!--en:aeefe2e5-->
Au lieu de dériver la densité, cet estimateur dérive directement à travers l'échantillon : la différentiation automatique suit le chemin reliant $\boldsymbol\theta$ à $g$ via $T_{\boldsymbol\theta}$. Connue sous le nom d'*astuce de reparamétrisation* (reparameterization trick), cette technique permet aux autoencodeurs variationnels d'effectuer la rétropropagation à travers des variables latentes gaussiennes :cite:`Kingma.Welling.2014,rezende2014stochastic`. L'estimateur lui-même est plus ancien : la littérature de simulation l'employait de longue date sous les noms de dérivée trajectorielle et d'analyse de perturbation infinitésimale :cite:`Mohamed.Rosca.Figurnov.ea.2020`. Son emploi valide suppose que $T_{\boldsymbol\theta}$ soit différentiable par rapport à $\boldsymbol\theta$, que $g$ soit différentiable le long de la trajectoire (une fonction $g$ lipschitzienne suffit lorsque $X$ admet une densité continue) et qu'il existe une majoration intégrable autorisant la permutation. Remarquons qu'aucun terme de bord n'apparaît jamais, même si le support de $X$ se déplace avec $\boldsymbol\theta$, puisque l'intégrale est prise par rapport à $\mathbf z$ dont la densité $q$ reste fixe.

<!--en:a7c17d2f-->
L'exigence de différentiabilité de $g$ n'est pas un détail technique que nous pourrions négliger. Considérons la fonction en escalier $g(x)=\mathbf{1}(x>0)$, qui vaut $1$ pour $x$ strictement positif et $0$ sinon, avec $X=\theta+z$. La vraie espérance $\mathbb{E}[g(X)]=P(z>-\theta)$ a pour dérivée $\varphi(\theta)=e^{-\theta^2/2}/\sqrt{2\pi}$, soit environ $0.13$ en $\theta=1.5$. Or l'échantillon trajectoriel $\partial_\theta\mathbf{1}(\theta+z>0)$ vaut $0$ pour tout $z$ à l'exception de l'unique point $z=-\theta$ (événement de probabilité nulle), si bien que l'estimateur trajectoriel renvoie $0$ avec probabilité $1$. À l'inverse, l'échantillon de l'estimateur par fonction de score $\mathbf{1}(x>0)\,z$ a pour espérance $\int_{-\theta}^\infty z\,\varphi(z)\,dz=\bigl[-\varphi(z)\bigr]_{-\theta}^\infty=\varphi(\theta)$, retrouvant exactement la dérivée recherchée. Comme l'estimateur par fonction de score ne dérive jamais à travers $g$ ni à travers l'étape d'échantillonnage, il s'applique tout aussi bien aux pertes discontinues et aux lois discrètes telles que les lois de Bernoulli ou catégorielles, pour lesquelles aucun chemin différentiable ne relie $\boldsymbol\theta$ à l'échantillon.

<!--en:083e36f9-->
### Comparaison des deux estimateurs

<!--en:1ad6927b-->
Nous disposons désormais de deux estimateurs sans biais de la même dérivée, et notre exemple fil rouge $\ell(\theta)=\mathbb{E}[X^2]$ avec $X=\theta+z$ est assez simple pour que nous calculions leurs deux variances à la main. Pour l'estimateur trajectoriel, un échantillon individuel apporte $\partial_\theta(\theta+z)^2 = 2X$, dont la variance vaut $\textrm{Var}(2X)=4$. Pour l'estimateur par fonction de score, le score de la famille gaussienne de position est $\partial_\theta\log p_\theta(X)=X-\theta=z$, de sorte qu'un échantillon apporte $X^2z$, ou $(X^2-b)z$ lorsqu'on utilise une ligne de base $b$. Pour trouver la variance de $X^2z$, nous utilisons les moments de la loi normale centrée réduite $\mathbb{E}[z^2]=1$, $\mathbb{E}[z^4]=3$ et $\mathbb{E}[z^6]=15$, qui découlent tous de l'identité de Stein $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$ (:numref:`subsec_mdl-integration-by-parts`). Par symétrie, toutes les puissances impaires de $z$ s'annulent dans le moment d'ordre deux :

<!--en:e07e4c80-->
En retranchant le carré de la moyenne $(2\theta)^2$, il reste une variance égale à $\theta^4+14\theta^2+15$. La ligne de base constante minimisant la variance s'avère être $b^\star=\theta^2+3$, ce qui ramène la variance à $8\theta^2+6$ (exercice :exref:`ex_mdl-integral-calculus-quartic-estimators`). En $\theta=1.5$, les trois écarts-types à un échantillon valent $2$ pour l'estimateur trajectoriel, $7.18$ pour l'estimateur par fonction de score brut et $4.90$ pour l'estimateur par fonction de score muni de la ligne de base optimale. Même si la ligne de base apporte une amélioration sensible, elle ne peut combler l'écart pour cette perte, puisque $8\theta^2+6>4$ pour tout $\theta$.

<!--en:ebeef0a1-->
Testons ces trois prédictions analytiques en une seule simulation de Monte-Carlo. Comme la dérivée trajectorielle vaut simplement $2x_i$, nous n'avons même pas besoin de la différentiation automatique ici. Si nos calculs algébriques sont exacts, les trois écarts-types empiriques doivent tomber près de $2$, $7.18$ et $4.90$, et chaque moyenne empirique doit se situer à quelques erreurs types $\mathrm{sd}/\sqrt n$ de la vraie dérivée $3$.

<!--en:e2d6216f-->
Lors d'exécutions typiques, les trois moyennes se situent à une ou deux erreurs types de $3$, et les écarts-types empiriques concordent avec les prédictions analytiques à quelques pour cent près. À budget d'échantillonnage fixé, l'estimation trajectorielle est environ $3.6$ fois plus précise que l'estimation par fonction de score brute ; de manière équivalente, l'estimateur par fonction de score brut nécessite environ treize fois plus d'échantillons pour atteindre la même précision.

<!--en:725435cb-->
Ce serait toutefois une erreur d'en conclure que l'estimateur trajectoriel présente toujours une variance inférieure. Considérons une perte oscillante $g(x)=\sin(\omega x)$, pour laquelle la vraie dérivée de l'espérance vaut $\omega\cos(\omega\theta)e^{-\omega^2/2}$. L'échantillon trajectoriel $\omega\cos(\omega X)$ croît proportionnellement à la fréquence $\omega$ et possède un écart-type proche de $\omega/\sqrt2$, tandis que l'échantillon par fonction de score $\sin(\omega X)\,z$ a un écart-type au plus égal à $\sqrt{\mathbb{E}[z^2]}=1$ puisque $|\sin|\le1$. Dès qu'un intégrande oscille rapidement, sa dérivée peut devenir gigantesque alors même que ses valeurs demeurent bornées. Comparons les deux estimateurs en $\omega=1$ et en $\omega=3$, en réutilisant les échantillons déjà tirés.

<!--en:c418b70d-->
Dès $\omega=1$, l'estimateur par fonction de score affiche déjà la dispersion la plus faible (environ $0.5$ contre $0.7$), et en $\omega=3$ il l'emporte d'un facteur trois (environ $0.7$ contre $2.1$). Les deux moyennes empiriques s'accordent avec les dérivées exactes à quelques erreurs types près.

<!--en:c9dee437-->
Aucun des deux estimateurs ne domine sur tous les problèmes. L'estimateur trajectoriel dérive $g$, si bien que sa variance croît dès que $g'$ est grande ; l'estimateur par fonction de score multiplie $g$ par le score, de sorte que sa variance croît dès que $g$ elle-même est grande. Dans les deux cas, l'écart-type à un échantillon $\sigma$ gouverne le nombre d'échantillons requis pour une exactitude donnée. Comme $\sigma$ dépend également de la loi suivant laquelle nous tirons les échantillons, choisir une loi de proposition qui rend $\sigma$ petit conduit directement à l'échantillonnage préférentiel, que nous abordons dans la :numref:`sec_mdl-bayesian-computation`.

<!--en:30ac03ff-->
## Résumé

<!--en:d111d520-->
Lorsque les paramètres d'un modèle gouvernent la loi de ses échantillons, le gradient d'une perte en espérance doit être réécrit sous forme d'espérance avant que l'échantillonnage de Monte-Carlo puisse l'estimer. Les deux manières d'y parvenir font passer la dérivée sous le signe intégral, étape qui requiert une majoration dominante intégrable ainsi que, dès que les bornes d'intégration varient avec le paramètre, les termes de bord de la règle de Leibniz. L'identité de la fonction de score dérive la log-densité ; elle fonctionne pour des pertes $g$ quelconques et des variables aléatoires discrètes, bien que ses échantillons croissent avec l'amplitude de $g$ et puissent être bruités sans une bonne ligne de base. L'identité trajectorielle dérive à travers un échantillon reparamétrisé ; elle exige une fonction $g$ différentiable et atteint souvent, quoique pas toujours, une variance nettement plus faible. Comme les deux estimateurs présentent une erreur en moyenne quadratique de $\sigma/\sqrt n$ (:numref:`subsec_mdl-monte-carlo`), l'écart-type à un échantillon $\sigma$ décide lequel est préférable pour un problème donné.

<!--en:2294243a-->
## Exercices

<!--en:dff04ff2-->
1. **Un support mobile.** Soit $X$ une variable uniforme sur $[0,\theta]$ avec $\theta>0$, de sorte que $\ell(\theta)=\mathbb{E}[X^2]=\int_0^\theta \tfrac{x^2}{\theta}\,dx=\tfrac{\theta^2}{3}$ et $\ell'(\theta)=\tfrac{2\theta}{3}$.
    1. Dérivez $\ell$ à l'aide de la règle de Leibniz de l':eqref:`eq_mdl-leibniz`. Quelle partie du résultat la simple permutation de l':eqref:`eq_mdl-diff-under-integral` produit-elle, et quelle partie omet-elle ?
    1. Sur le support, $\log p_\theta(x)=-\log\theta$. Calculez l'espérance de l'estimateur par fonction de score $X^2\,\partial_\theta\log p_\theta(X)$ de l':eqref:`eq_mdl-score-function-gradient`. Soit ensuite $g$ continue sur $[0,\infty)$. Montrez que la moyenne de $g(X)\,\partial_\theta\log p_\theta(X)$ est égale à la simple permutation de l':eqref:`eq_mdl-diff-under-integral` appliquée à $\mathbb{E}[g(X)]=\int_0^\theta g(x)\,p_\theta(x)\,dx$. Quel est son biais en tant qu'estimateur de $\frac{d}{d\theta}\mathbb{E}[g(X)]$, exprimé en fonction de $g(\theta)$ et de $\theta$ ?
    1. Écrivez $X=\theta U$ avec $U$ uniforme sur $[0,1]$ et calculez l'espérance de l'estimateur trajectoriel de l':eqref:`eq_mdl-pathwise-gradient`. Pourquoi n'a-t-il besoin d'aucun terme de bord, bien que le support de $X$ se déplace avec $\theta$ ?
   :exlabel:`ex_mdl-integral-calculus-moving-support`

<!--en:65cfcb7c-->
1. [code] **Variance des estimateurs pour un polynôme de degré quatre.** ● Soit $X\sim\mathcal N(\theta,1)$, écrivez $X=\theta+z$ et notez $s(X)=\partial_\theta\log p_\theta(X)=z$ le score.
    1. Prenez $g(X)=X^4$, de sorte que $\frac{d}{d\theta}\mathbb{E}[X^4]=4\theta^3+12\theta$. Établissez l'estimateur trajectoriel à un échantillon à partir de l':eqref:`eq_mdl-pathwise-gradient` et l'estimateur par fonction de score à un échantillon à partir de l':eqref:`eq_mdl-score-function-gradient`. Utilisez l'identité de l'exercice :exref:`ex_mdl-integral-calculus-gaussian-normalizers` (b) pour montrer que tous deux ont pour moyenne $4\theta^3+12\theta$.
    1. Pour une ligne de base constante $b$, montrez que la variance de $(g(X)-b)\,s(X)$ est minimisée par $b^\star=\mathbb{E}[g(X)s(X)^2]/\mathbb{E}[s(X)^2]$. Pour $g(X)=X^2$, montrez que $b^\star=\theta^2+3$, puis utilisez $\mathbb{E}[z^2]=1$, $\mathbb{E}[z^4]=3$, $\mathbb{E}[z^6]=15$ pour établir les trois variances $4$, $\theta^4+14\theta^2+15$ et $8\theta^2+6$ citées dans le texte.
    1. Évaluez $b^\star$ pour $g(X)=X^4$. À l'aide de $10^6$ échantillons en $\theta\in\{0,1,2\}$, estimez les écarts-types de l'estimateur trajectoriel, de l'estimateur par fonction de score et de l'estimateur par fonction de score muni de la ligne de base. Pour quel $\theta$ le gain apporté par la ligne de base est-il le plus marqué, et parvient-il jamais à combler l'écart avec l'estimateur trajectoriel ? Expliquez ce classement à partir des ordres de grandeur de $g'$ et de $g$.
    1. Prenez $g(x)=\mathbf{1}(x>0)$ en $\theta=1.5$. Le texte montre que l'estimateur trajectoriel vaut $0$ pour presque tout échantillon, tandis que l'estimateur par fonction de score $\mathbf{1}(x>0)\,z$ possède la bonne moyenne $\varphi(\theta)=0.1295$. Vérifiez ces deux points par simulation.
   :exlabel:`ex_mdl-integral-calculus-quartic-estimators`

<!--en:912fec6b-->
1. [extended] **Gradients à travers un tirage à pile ou face.** ●● Lorsque $x$ est un choix discret, il n'existe aucun chemin différentiable reliant $\theta$ à l'échantillon, de sorte que l'estimateur trajectoriel n'existe pas. Les relaxations continues telles que Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` construisent un substitut différentiable, et les estimateurs directs :cite:`Bengio.Leonard.Courville.2013` utilisent l'échantillon discret dur lors de la passe avant et le substitut lors de la passe arrière ; les deux sont biaisés vis-à-vis de l'objectif initial. Cet exercice mesure ce biais. :citet:`Tucker.Mnih.Maddison.ea.2017` l'illustrent sur un problème jouet. Une variable de Bernoulli $b\in\{0,1\}$ vérifie $P(b=1)=\sigma(\theta)$ pour un logit $\theta$, et l'objectif est $\ell(\theta)=\mathbb{E}[(b-t)^2]$ avec pour cible $t=0.45$. Soit $U$ uniforme sur $(0,1)$, posez $\zeta=\log U-\log(1-U)$ et, pour une température $\tau>0$, posez $z=\sigma\bigl((\theta+\zeta)/\tau\bigr)$, cas à deux classes de la relaxation Gumbel-softmax.
    1. Calculez $\ell(\theta)$ et $\ell'(\theta)$ sous forme fermée. Quelle probabilité $\sigma(\theta)$ minimise $\ell$, et une valeur finie de $\theta$ permet-elle de l'atteindre ?
    1. Montrez que $b=\mathbf{1}(z>\tfrac12)$ vérifie $P(b=1)=\sigma(\theta)$ pour tout $\tau$.
    1. Implémentez trois estimateurs à un échantillon de $\ell'(\theta)$ : REINFORCE selon l':eqref:`eq_mdl-score-function-gradient` avec la ligne de base $\ell(\theta)$ ; l'estimateur relaxé $\frac{d}{d\theta}(z-t)^2$ ; et l'estimateur direct $2(b-t)\frac{dz}{d\theta}$, qui utilise l'échantillon dur dans la perte et l'échantillon relaxé dans la dérivée. Dressez un tableau de la moyenne et de l'écart-type de chaque estimateur face à $\ell'(\theta)$ pour $\theta\in\{-2,0,2\}$ et $\tau\in\{1,0.5,0.1\}$. Comment le biais de chaque estimateur dépend-il de $\theta$ et de $\tau$ ?
    1. Exécutez une descente de gradient stochastique sur $\theta$ à partir de $\theta=0$ avec un pas égal à $1$ pendant $5000$ itérations avec REINFORCE ainsi qu'avec les estimateurs relaxé et direct pour chaque valeur de $\tau$, en remplaçant la ligne de base de REINFORCE par une moyenne mobile exponentielle des pertes passées. Tracez $\ell(\theta)$ au fil de chaque exécution. Calculez l'objectif relaxé $R_\tau(\theta)=\mathbb{E}[(z-t)^2]$ par quadrature sur $U$, et comparez son minimiseur aux valeurs de $\theta$ autour desquelles les exécutions relaxées se stabilisent. Comment la diminution de $\tau$ arbitre-t-elle entre le biais de l'estimateur relaxé et sa variance ?
   :exlabel:`ex_mdl-integral-calculus-coin-flip`

<!--en:bc62d015-->
[Discussions](https://d2l.discourse.group/t/36878)

<!--en:bc41bda6-->
Espérances et leurs gradients<br>**dérivation sous le signe intégral · règle de Leibniz · fonction de score (REINFORCE) · reparamétrisation trajectorielle · compromis de variance**

<!--en:7bf6c776-->
::: {.slide title="Quand les paramètres gouvernent la loi d'échantillonnage"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:ddd904f1-->
- **Où intervient l'échantillonnage paramétré :** les VAE échantillonnent des codes latents $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\theta}}, \operatorname{diag}(\boldsymbol{\sigma}_{\boldsymbol{\theta}}^2))$ et les politiques de RL échantillonnent des actions $a \sim \pi_{\boldsymbol{\theta}}(a \mid s)$.

<!--en:d5c84a15-->
- **L'obstacle de rupture du graphe :** un échantillon brut $x_i \sim p_{\boldsymbol{\theta}}$ n'est qu'un nombre dépourvu de graphe de calcul le reliant à $\boldsymbol{\theta}$.

<!--en:c2bd7d0a-->
- **Banc d'essai fil rouge :** pour $X \sim \mathcal{N}(\theta, 1)$ et $\ell(\theta) = \mathbb{E}[X^2] = \theta^2 + 1$, la pente exacte en $\theta = 1.5$ vaut $\ell'(1.5) = 2\theta = 3$.

<!--en:9d932056-->
::: {.slide title="Espérances sous forme d'intégrales et erreur de Monte-Carlo"}

<!--en:c645f0a9-->
[Fondements]{.kicker}

<!--en:57ff7198-->
- **L'espérance comme intégrale :** $\mathbb{E}_{X \sim p}[g(X)] = \int_{\mathcal{X}} g(x)p(x)\,dx$, approchée par $\hat{\mu}_n = \frac{1}{n}\sum_{i=1}^n g(x_i)$.

<!--en:e33e26cd-->
- **RMSE indépendante de la dimension ($\sigma/\sqrt{n}$) :** l'erreur en moyenne quadratique décroît en $\sigma/\sqrt{n}$ quelle que soit la dimension $d$.

<!--en:b0ca989b-->
- **L'étalon de mesure :** l'efficacité d'échantillonnage de tout estimateur de gradient sans biais est régie par son écart-type à un échantillon $\sigma$.

<!--en:7ecd8cca-->
::: {.slide title="Dériver sous le signe intégral : la permutation"}

<!--en:cd018cc7-->
[Échange de limites]{.kicker}

<!--en:cf13888c-->
- **La permutation intérieure :** sur un support fixe $\mathcal{X}$, $\frac{d}{d\theta}\int_{\mathcal{X}} f(x, \theta)\,dx = \int_{\mathcal{X}} \frac{\partial f}{\partial\theta}(x, \theta)\,dx$.

<!--en:2a64fffd-->
- **Conditions de régularité :** continuité conjointe de $\partial_\theta f$ sur un segment borné $[a, b]$, plus une majoration dominante intégrable $|\partial_\theta f(x, \theta')| \le M(x)$ sur $\mathbb{R}$ non borné (vérifiée par les queues gaussiennes).

<!--en:a816b28d-->
::: {.slide title="Log-intégrale-exp et inclinaison exponentielle"}

<!--en:995312ec-->
[Softmax continu]{.kicker}

<!--en:30a12eb6-->
- **Dérivée de la fonction log-partition :** dériver $\log\int e^{\theta x}p(x)\,dx$ par permutation donne l'espérance inclinée $\mathbb{E}_{X \sim \tilde{p}_\theta}[X]$ sous $\tilde{p}_\theta(x) \propto e^{\theta x}p(x)$.

<!--en:e84b7451-->
- **Vérification sur la loi normale centrée réduite :** pour $Z \sim \mathcal{N}(0, 1)$, $\log\mathbb{E}[e^{\theta Z}] = \tfrac{1}{2}\theta^2$ a pour dérivée $\theta$, soit exactement la moyenne de $\tilde{p}_\theta = \mathcal{N}(\theta, 1)$.

<!--en:d1c13cdb-->
::: {.slide title="La règle de Leibniz : bornes d'intégration mobiles"}

<!--en:9f17d24d-->
[Support mobile]{.kicker}

<!--en:8e640428-->
- **Variation intérieure + balayage des bornes :** lorsque $a(\theta)$ et $b(\theta)$ varient avec $\theta$, l'aire totale change à la fois parce que le toit de l'intégrande se déplace verticalement ($\int_a^b \partial_\theta f\,dx$) et parce que les extrémités balaient horizontalement ($f(b,\theta)b' - f(a,\theta)a'$).

<!--en:1ebebf63-->
- **Démonstration via la règle de la chaîne multivariée (§{sec_mdl-chain-rule-graphs}) :** poser $H(\alpha, \beta, \theta) = \int_\alpha^\beta f(x, \theta)\,dx$. Par le théorème fondamental, $\partial_\beta H = f(\beta, \theta)$ et $\partial_\alpha H = -f(\alpha, \theta)$, tandis que la permutation bornée donne $\partial_\theta H = \int_\alpha^\beta \partial_\theta f\,dx$. Évaluer $\frac{d}{d\theta}H(a(\theta), b(\theta), \theta)$ additionne les trois produits de chemins.

<!--en:dc8fa72c-->
::: {.slide title="Pourquoi ignorer les termes de bord inverse le signe"}

<!--en:66bdb56c-->
[Piège du support mobile]{.kicker}

<!--en:d003adf3-->
- **Moyenne de la loi uniforme sur $(0, \theta)$ :** $\mathbb{E}[X] = \int_0^\theta \frac{x}{\theta}\,dx = \frac{\theta}{2}$ a pour vraie dérivée $+\frac{1}{2}$.

<!--en:be336091-->
- **La permutation naïve donne le mauvais signe :** dériver seulement sous l'intégrale donne $\int_0^\theta -\frac{x}{\theta^2}\,dx = -\frac{1}{2}$.

<!--en:31bec4da-->
- **Terme de bord de Leibniz :** ajouter le balayage de la paroi supérieure $f(\theta, \theta)b'(\theta) = 1 \cdot 1 = +1$ rétablit $-\frac{1}{2} + 1 = +\frac{1}{2}$.

<!--en:fd48abe7-->
::: {.slide title="Pourquoi la dérivée brute d'une densité ne s'échantillonne pas"}

<!--en:c0dd27ee-->
[L'obstacle de Monte-Carlo]{.kicker}

<!--en:ba7c2eb4-->
- **$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)$ n'est pas une densité :** dans $\int g(x)\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)\,dx$, $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}$ prend des valeurs négatives et s'intègre à $\mathbf{0}$.

<!--en:053f5925-->
- **Deux issues ramenant à une espérance :**
  1. *Fonction de score :* multiplier et diviser par $p_{\boldsymbol{\theta}}(x)$ ($\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$).
  2. *Trajectorielle :* changer de variable en posant $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ avec $\mathbf{z} \sim q(\mathbf{z})$.

<!--en:7e2b12f1-->
::: {.slide title="L'astuce de la dérivée logarithmique et la fonction de score"}

<!--en:72fb7940-->
[Identité de la fonction de score]{.kicker}

<!--en:7a4b0e9f-->
- **Identité REINFORCE :** utiliser $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}}\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$ donne $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)]$.

<!--en:9189fde2-->
- **Score de moyenne nulle :** sur un support fixe, $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ (pour $\mathcal{N}(\theta, 1)$, $s_\theta(X) = X - \theta = Z$).

<!--en:45f7cbbd-->
- **Généralité :** ne dérive jamais $g(x)$, ce qui permet de traiter des actions discrètes et des récompenses boîte noire.

<!--en:b6c73342-->
::: {.slide title="Réduction de variance par lignes de base (variables de contrôle)"}

<!--en:f3d2f84c-->
[Soustraction d'une ligne de base]{.kicker}

<!--en:18cf286f-->
- **Soustraction sans biais d'une ligne de base :** puisque $\mathbb{E}[s_\theta(X)] = 0$, remplacer $g(X)$ par $g(X) - b$ laisse la moyenne inchangée pour toute constante $b$.

<!--en:25e62144-->
- **Ligne de base constante optimale :** $b^\star = \frac{\mathbb{E}[g(X)s_\theta(X)^2]}{\mathbb{E}[s_\theta(X)^2]}$ ($= \theta^2 + 3$ pour $g(X) = X^2$), réduisant la variance de $O(\theta^4)$ à $8\theta^2 + 6 = O(\theta^2)$.

<!--en:137c921f-->
::: {.slide title="L'estimateur trajectoriel (par reparamétrisation)"}

<!--en:73f03067-->
[Dériver à travers les échantillons]{.kicker}

<!--en:a38b4a2f-->
- **Reparamétrisation ($X = T_{\boldsymbol{\theta}}(\mathbf{z})$, $\mathbf{z} \sim q$) :** passer à un bruit $\mathbf{z}$ indépendant des paramètres donne $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z} \sim q}[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))]$.

<!--en:cb4c414d-->
- **Règle de la chaîne directe à travers $g$ :** pour $\mathbf{x} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z}$, la rétropropagation dérive directement $g(\boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z})$ avec une faible variance.

<!--en:43e28602-->
::: {.slide title="Quand le trajectoriel échoue : pertes en escalier et choix discrets"}

<!--en:ff8d5f64-->
[Frontière de différentiabilité]{.kicker}

<!--en:acea94ab-->
- **Perte en escalier $g(x) = \mathbf{1}(x > 0)$ en $\theta = 1.5$ :** la vraie dérivée de $\Phi(\theta)$ vaut $\varphi(1.5) \approx 0.1295$.

<!--en:be87e9a8-->
- **Le trajectoriel renvoie $0$ presque sûrement :** la fonction en escalier $\theta \mapsto \mathbf{1}(\theta + z > 0)$ est plate partout hormis au saut $z = -\theta$ de probabilité nulle.

<!--en:9012c708-->
- **La fonction de score réussit :** $\mathbb{E}[\mathbf{1}(\theta + Z > 0)Z] = \varphi(\theta) \approx 0.1295$.

<!--en:e220ec5d-->
::: {.slide title="Comparaison analytique de la variance sur E[X²]"}

<!--en:e8a496ed-->
[Calcul exact des moments]{.kicker}

<!--en:4f532f01-->
- **Variances exactes sur $\ell(\theta) = \mathbb{E}[X^2]$ en $\theta = 1.5$ :**
  - *Trajectoriel ($2X$) :* $\operatorname{Var} = 4 \implies \sigma = 2.000$.
  - *Score + ligne de base ($b^\star = \theta^2+3$) :* $\operatorname{Var} = 8\theta^2+6 \implies \sigma = 4.899$.
  - *REINFORCE brut ($X^2 Z$) :* $\operatorname{Var} = \theta^4+14\theta^2+15 \implies \sigma = 7.181$ (variance $12.9\times$ plus élevée).

<!--en:86fef3fb-->
::: {.slide title="Vérification de Monte-Carlo : trajectoriel contre REINFORCE"}

<!--en:a55ebaca-->
[Banc d'essai empirique]{.kicker}

<!--en:026d42ef-->
Tirer $n = 200{,}000$ échantillons en $\theta = 1.5$ confirme que les trois estimateurs sont sans biais pour $\ell'(1.5) = 3.0000$ et reproduit les écarts-types théoriques exacts $2.000$, $7.181$ et $4.899$ :

<!--en:038e4738-->
::: {.slide title="Quand le score bat le trajectoriel : pertes à oscillations rapides"}

<!--en:a0923fa5-->
[Régime de haute fréquence]{.kicker}

<!--en:bdacecc5-->
L'estimateur trajectoriel a-t-il toujours une variance plus faible que l'estimateur par fonction de score ? **Non.** Considérer la perte oscillante $g(x) = \sin(\omega x)$, où $\frac{d}{d\theta}\mathbb{E}[\sin(\omega X)] = \omega\cos(\omega\theta)e^{-\omega^2/2}$ :

<!--en:164bbae1-->
- **La variance trajectorielle croît comme $|g'|^2 = O(\omega^2)$ :** un échantillon trajectoriel vaut $\omega\cos(\omega X)$, dont l'écart-type croît linéairement avec la fréquence en $\approx \omega/\sqrt{2}$.

<!--en:6e3c9384-->
- **La variance par fonction de score est bornée par $|g|^2 \le 1$ :** un échantillon du score vaut $\sin(\omega X)\,Z$ ; comme $|\sin(\omega X)| \le 1$, son moment d'ordre deux est au plus $\mathbb{E}[Z^2] = 1$, aussi grand que devienne $\omega$.

<!--en:2376a307-->
::: {.slide title="Guide de décision : choisir un estimateur de gradient"}

<!--en:5d233c39-->
[Compromis de conception]{.kicker}

<!--en:0498280d-->
| Propriété / exigence | Fonction de score (REINFORCE) | Trajectoriel (reparamétrisation) | Relaxé / direct (p. ex. Gumbel-Softmax) |

<!--en:e17bf90c-->
| **Formule centrale** | $g(X)\,\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)$ | $\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))$ $= \mathbf{J}_{T}^\top \nabla_x g$ | Dérive un substitut lisse $z_\tau = \sigma((\theta+\zeta)/\tau)$ |

<!--en:f363d4a4-->
| **Exige $g$ différentiable ?** | **Non** (accepte escaliers et récompenses boîte noire) | **Oui** ($g$ doit être différentiable ou lipschitzienne) | **Oui** (la perte de substitution doit être différentiable) |

<!--en:7d373e79-->
| **Gère $X$ discret ?** | **Oui** (Bernoulli, actions catégorielles) | **Non** (aucun chemin continu $T_{\boldsymbol{\theta}}(\mathbf{z})$) | **Oui** (approche un choix discret à la température $\tau$) |

<!--en:3c989dd4-->
| **Biais** | **Sans biais** (sur support fixe) | **Sans biais** (pour $g$ régulière) | **Biaisé** (le biais diminue quand $\tau \to 0$, la variance explose) |

<!--en:30aea8c3-->
| **Variance à un échantillon** | Croît avec $\|g(X)\|^2$ (exige une ligne de base $b$) | Croît avec $\|\nabla_x g(X)\|^2$ (faible si $g$ est lisse) | Contrôlée par la température $\tau$ (compromis biais-variance) |

<!--en:62658bfe-->
::: {.slide title="Vérification des acquis : dériver des espérances"}

<!--en:b6d9a92f-->
[Révision et pratique]{.kicker}

<!--en:02d1b095-->
Résoudre ces trois questions sur la règle de Leibniz, la fonction de score et l'estimateur trajectoriel :

<!--en:14ca7ad6-->
1. **Biais lié au support mobile :** pour $X \sim \mathrm{Uniform}(0, \theta)$ de densité $p_\theta(x) = 1/\theta$ sur $[0, \theta]$, le score vaut $\partial_\theta \log(1/\theta) = -1/\theta$. Que donne en espérance l'estimateur par fonction de score $X^2 \partial_\theta \log p_\theta(X)$ pour $\ell(\theta) = \mathbb{E}[X^2] = \theta^2/3$, et pourquoi manque-t-il $\ell'(\theta) = 2\theta/3$ ?

<!--en:fae67e1c-->
2. **Reparamétriser la loi uniforme sur $(0, \theta)$ :** comment reparamétriser $X \sim \mathrm{Uniform}(0, \theta)$ à l'aide de $U \sim \mathrm{Uniform}(0, 1)$ afin que l'estimateur trajectoriel fournisse la dérivée exacte sans biais $\ell'(\theta) = 2\theta/3$ sans terme de bord ?

<!--en:5999e77b-->
3. **Comparaison de variance en grande dimension :** si $g(\mathbf{x}) = \|\mathbf{x}\|_2^2$ pour $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\theta}, \mathbf{I}_d)$, comment les ordres de grandeur de $g(\mathbf{X})$ (qui entre dans REINFORCE) et de $\nabla_{\mathbf{x}} g(\mathbf{X}) = 2\mathbf{X}$ (qui entre dans l'estimateur trajectoriel) évoluent-ils avec la dimension $d$ ?

<!--en:b908ffa6-->
::: {.slide title="Vérification des acquis : dériver des espérances (suite)"}

<!--en:b6d9a92f-2-->
[Révision et pratique]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:9f92ab87-->
1. $\mathbb{E}[X^2(-1/\theta)] = -\frac{1}{\theta}\frac{\theta^2}{3} = -\frac{\theta}{3}$, ce qui correspond à la permutation intérieure naïve $\int_0^\theta x^2 \partial_\theta(1/\theta)\,dx$ et omet le terme de bord supérieur de Leibniz $f(\theta, \theta)b'(\theta) = \theta^2(1/\theta)(1) = +\theta$ ($-\frac{\theta}{3} + \theta = +\frac{2\theta}{3}$).

<!--en:06a74c08-->
2. Écrire $X = T_\theta(U) = \theta U$ sur le support fixe $U \in [0, 1]$ : l'estimateur trajectoriel vaut $\partial_\theta(\theta U)^2 = 2\theta U^2$, dont l'espérance est $2\theta\mathbb{E}[U^2] = 2\theta(\tfrac{1}{3}) = \frac{2\theta}{3}$.

<!--en:0bc27b7f-->
3. La perte scalaire $g(\mathbf{X}) = \sum_{j=1}^d X_j^2 = O(d)$ multiplie les $d$ coordonnées du vecteur de score, faisant croître la variance de REINFORCE en $O(d^2)$ (ou $O(d)$ avec ligne de base), tandis que la dérivée trajectorielle de la coordonnée $k$ vaut simplement $2X_k$ avec une variance en $O(1)$ indépendante de $d$.

<!--en:f477f248-->
::: {.slide title="Résumé : boîte à outils pour les gradients d'espérances"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:b61503d9-->
| Règle / estimateur | Identité mathématique | Conditions et comportement en variance |

<!--en:ed8ed366-->
| **Permutation intérieure** | $\frac{d}{d\theta}\int f(x,\theta)\,dx = \int \frac{\partial f}{\partial \theta}(x,\theta)\,dx$ | Bornes fixes ; $\partial_\theta f$ continue + majoration dominante intégrable |

<!--en:03bb6f7f-->
| **Règle de bord de Leibniz** | $\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f\,dx = \int_a^b \partial_\theta f\,dx + f(b,\theta)b' - f(a,\theta)a'$ | Indispensable dès que les bornes ou le support se déplacent avec $\theta$ |

<!--en:165e5227-->
| **Log-intégrale-exp** | $\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx = \mathbb{E}_{\tilde{p}_\theta}[X]$ ($\tilde{p}_\theta \propto e^{\theta x}p$) | Analogue continu de $\nabla\operatorname{LSE}(\mathbf{z}) = \operatorname{softmax}(\mathbf{z})$ |

<!--en:e8962950-->
| **Fonction de score (REINFORCE)** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}\bigl[(g(X)-b)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)\bigr]$ | Valide pour $g$ discontinue et $X$ discret ; variance en $\|g-b\|^2$ |

<!--en:0fd2db34-->
| **Ligne de base optimale $b^\star$** | $b^\star = \mathbb{E}[g(X)s_\theta(X)^2] / \mathbb{E}[s_\theta(X)^2]$ | Sans biais car $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ sur support fixe |

<!--en:763f7804-->
| **Trajectoriel (reparamétrisé)** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z}\sim q}\bigl[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))\bigr]$ | Exige $g$ lisse et $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ continu ; variance en $\|\nabla g\|^2$ |
