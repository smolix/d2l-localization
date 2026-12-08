<!--en:29e87049-->
# Calcul différentiel à une variable

<!--en:0e6811d7-->
Chaque modèle de la partie Fondamentaux a été entraîné par descente de gradient. À chaque itération, l'optimiseur évalue la perte et sa pente aux poids courants, déplace légèrement les poids vers le bas de la pente, puis recommence. Comme il n'inspecte jamais la perte ailleurs, chaque pas repose sur une prédiction locale : on suppose que la pente au point courant décrit fidèlement la perte à courte distance. Quelle est la précision de cette prédiction, et quelle taille de pas peut-elle supporter sans risque ?

<!--en:18aef9f4-->
Un seul poids suffit déjà à illustrer la réponse. Considérons un exemple d'entraînement, un poids scalaire $w$ et la perte logistique $\ell(w)=\log(1+e^{-w})$. En $w=0$, la perte vaut $0.693147$ et sa pente est $-\tfrac12$. Si nous déplaçons le poids en $w=0.1$, la droite passant par $w=0$ avec cette pente fournit une prédiction de perte égale à $0.693147-0.05=0.643147$. La perte réelle vaut $0.644397$, de sorte que la prédiction linéaire ne s'écarte que de $0.00125$. De façon remarquable, ce petit écart possède une structure simple : aux décimales affichées près, il est égal à $\tfrac12\cdot\tfrac14\cdot0.1^2$, où le facteur $\tfrac14$ mesure à quel point le graphe de $\ell$ s'incurve en $w=0$. La pente fournit la prédiction, et la courbure indique à quelle vitesse cette prédiction dérive lorsque le pas grandit. Nous établirons bientôt ces deux constantes, une fois les règles de dérivation en main.

<!--en:388165f1-->
Cette section construit le modèle local affine à partir de la dérivée première et l'étend, à l'aide de la dérivée seconde, à une parabole qui capture également la courbure. Trois résultats structurent l'exposé : le théorème des accroissements finis, qui relie les pentes ponctuelles aux variations sur des intervalles ; le reste de Lagrange, qui borne l'erreur de la droite comme de la parabole ; et le lemme de descente, qui transforme une borne sur la courbure en une taille de pas garantie sûre pour la descente de gradient. Nous rencontrons également la méthode de Newton ainsi que le point anguleux de $\mathrm{ReLU}$, où aucune tangente n'existe alors que la rétropropagation doit tout de même renvoyer un nombre. Ici, nous étudions toutes ces idées à une seule variable ; leur théorie d'optimisation à plusieurs variables relève du :numref:`chap_mdl-optimization`.

<!--en:983f1702-->
Plus tôt, la :numref:`sec_calculus` a introduit la dérivée, dressé la liste des règles de dérivation et utilisé la différentiation automatique comme outil pratique. Nous rappelons ici brièvement ces règles en mettant l'accent sur les démonstrations, l'intuition géométrique et les bornes d'erreur. Si les règles de dérivation vous sont déjà familières, vous pouvez passer directement à la :numref:`sec_mdl-mvt`. Le cas d'une seule variable constitue le point de départ naturel, car toute perte à plusieurs variables le contient : maintenir fixes tous les poids de $\ell(w_1,\ldots,w_n)$ à l'exception de $w_i$ produit une tranche unidimensionnelle, et le calcul différentiel à une variable est précisément l'étude de ces tranches.

<!--en:2a77d3bc-->
Notre exemple fil rouge tout au long de cette section est la fonction *softplus*, $s(x)=\log(1+e^{x})$. Il s'agit de la tranche à une variable $\log(e^0+e^x)$ de la fonction log-somme-exp utilisée dans l'ensemble de ce chapitre, et la perte logistique ci-dessus s'écrit simplement $\ell(w)=s(-w)$.

<!--en:b08e5552-->
## La dérivée

<!--en:5e2b1fe9-->
### Le taux d'accroissement

<!--en:af2dbbe1-->
Si l'on zoome suffisamment sur le graphe d'une fonction lisse $f$ au voisinage d'un point $x$, la courbe devient indiscernable d'une droite (:numref:`fig_mdl-zoom-sequence`). La pente de cette droite est la dérivée.

<!--en:5a188680-->
![La courbe $\sin(x^x)$ au voisinage de $x_0=2$, représentée dans des fenêtres de demi-largeur $0.6$, $0.06$ et $0.006$. À mesure que la fenêtre rétrécit, la courbe (trait plein) devient indiscernable de sa tangente (trait pointillé).](../img/mdl-cal-zoom-sequence.svg)

<!--en:05e03581-->
Pour exprimer algébriquement cette pente, nous suivons la :numref:`sec_calculus` en partant de la droite *sécante* passant par $(x, f(x))$ et $(x+\epsilon, f(x+\epsilon))$. Sa pente est le *taux d'accroissement* $\bigl(f(x+\epsilon)-f(x)\bigr)/\epsilon$. Lorsque $\epsilon$ tend vers zéro, la sécante pivote vers la droite tangente (:numref:`fig_mdl-secant-to-tangent`).

<!--en:19e73bf2-->
![Le taux d'accroissement est la pente de la sécante passant par $(x, f(x))$ et $(x+\epsilon, f(x+\epsilon))$. Lorsque $\epsilon \to 0$, cette pente tend vers la pente de la tangente $f'(x)$.](../img/mdl-cal-secant-to-tangent.svg)

<!--en:35157219-->
Jusqu'à quelle valeur faut-il réduire $\epsilon$ pour que la pente de la sécante fournisse une approximation fiable de la pente de la tangente ? Malheureusement, il n'existe aucun seuil universel : tout dépend de la fonction considérée. Examinons le polynôme $f(x) = x^2 + 1701(x-4)^3$, dont la vraie pente en $x=4$ vaut $8$, et observons la lenteur avec laquelle la pente de la sécante se stabilise lorsque $\epsilon$ diminue.

<!--en:46ce501a-->
Pour $\epsilon=0.1$, la pente de la sécante vaut $25.11$, soit plus de trois fois la vraie limite, et les valeurs affichées ne se stabilisent autour de $8$ qu'une fois $\epsilon$ descendu à $0.001$. Le développement $f(4+\epsilon)-f(4)=8\epsilon+\epsilon^2+1701\epsilon^3$ en donne la raison : le taux d'accroissement vaut $8+\epsilon+1701\epsilon^2$, si bien que le terme cubique ajoute $17$ pour $\epsilon=0.1$ mais seulement $1.7\times10^{-7}$ pour $\epsilon=10^{-5}$. Ce grand coefficient retarde l'approche de la limite sans la modifier. La différentiation automatique contourne entièrement cette difficulté : elle ne choisit jamais de pas $\epsilon$, mais applique directement les règles exactes de dérivation (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:6ce719b2-->
### La dérivée et l'approximation linéaire

<!--en:93c5ea4e-->
La **dérivée** de $f$ en $x$ est la limite des pentes des sécantes,

<!--en:24672212-->
lorsque cette limite existe, auquel cas nous disons que $f$ est *dérivable* en $x$. Pour le polynôme cubique ci-dessus, $f'(4)=8$. Nous notons $f'$ ou $\frac{df}{dx}$, et $\frac{d}{dx}[\ldots]$ lorsqu'il s'agit de dériver une expression volumineuse. La limite peut également ne pas exister, comme c'est le cas pour $|x|$ en $0$ ; nous reviendrons sur de tels points anguleux à la :numref:`sec_mdl-tangent-fails`.

<!--en:314fa8f1-->
Il est instructif de réarranger cette définition. Notons $r(\epsilon)=f(x+\epsilon)-f(x)-\epsilon f'(x)$ l'erreur de la prédiction affine ; la limite de l':eqref:`eq_mdl-der_def` exprime que $r(\epsilon)/\epsilon\to0$. En notant $o(\epsilon)$ toute quantité $r(\epsilon)$ vérifiant $r(\epsilon)/\epsilon\to0$ lorsque $\epsilon\to0$, nous obtenons l'**approximation linéaire**

<!--en:37f67a74-->
En termes simples, un petit pas $\epsilon$ modifie la sortie de $\epsilon f'(x)$, à une erreur près qui s'annule plus vite que $\epsilon$. La réciproque est vraie également : si $f(x+\epsilon)=f(x)+a\epsilon+o(\epsilon)$ pour une certaine constante $a$, alors diviser par $\epsilon$ et faire tendre $\epsilon\to0$ prouve que $f$ est dérivable en $x$ et que $f'(x)=a$. Le développement de l':eqref:`eq_mdl-small_change` et la limite de l':eqref:`eq_mdl-der_def` contiennent donc exactement la même information, et nos démonstrations de la règle de la somme et de la règle de dérivation en chaîne s'appuieront sur cette équivalence.

<!--en:c510820e-->
Tracée comme fonction de $x+\epsilon$, la droite $f(x)+\epsilon f'(x)$ est la *tangente* au graphe en $x$, limite des sécantes pivotantes. C'est cette droite qui prédisait la perte logistique en $w=0.1$, et l'écart de $0.00125$ correspondait à son reste en $o(\epsilon)$. En soi, la notation $o(\epsilon)$ promet bien peu : une erreur d'ordre $o(\epsilon)$ pourrait ne décroître que très légèrement plus vite que $\epsilon$. Ici, toutefois, l'écart décroissait en $\epsilon^2$, et comme nous le verrons à la :numref:`subsec_mdl-taylor-series`, une décroissance quadratique de l'erreur est la règle pour toute fonction deux fois dérivable.

<!--en:253cc5ce-->
## Calcul des dérivées

<!--en:4ab56f4d-->
En pratique, personne ne calcule de dérivées en passant directement à la limite. Comme à la :numref:`sec_calculus`, nous combinons plutôt un court tableau de dérivées élémentaires avec des règles portant sur les sommes, les produits et les compositions. Ici, nous démontrons chacune de ces règles directement à partir de l'approximation linéaire. Parmi les entrées du tableau, nous établissons les dérivées de l'exponentielle, du logarithme et des fonctions puissances ; nous admettons celles du sinus et du cosinus, ainsi que l'existence d'une base dont l'exponentielle a une pente égale à $1$ en $0$, comme connues d'un premier cours d'analyse.

<!--en:24de15c9-->
### Tableau des dérivées usuelles

<!--en:d440fdad-->
Les formules suivantes sont valables partout où leurs membres de droite sont définis : la règle des puissances pour tout réel $n$ lorsque $x>0$ et pour tout entier $n$ partout où $x^n$ est défini, et le logarithme pour $x>0$.

<!--en:b1b3a2e8-->
* **Dérivée des constantes.** $\frac{d}{dx}c = 0$.

<!--en:fa15ae50-->
* **Dérivée des fonctions linéaires.** $\frac{d}{dx}(ax) = a$.

<!--en:e4eb0ccb-->
* **Règle des puissances.** $\frac{d}{dx}x^n = nx^{n-1}$.

<!--en:6755a5da-->
* **Dérivée de l'exponentielle.** $\frac{d}{dx}e^x = e^x$.

<!--en:c10bac87-->
* **Dérivée du logarithme.** $\frac{d}{dx}\log(x) = \frac{1}{x}$.

<!--en:0e7c9f1f-->
* **Dérivée du sinus.** $\frac{d}{dx}\sin(x) = \cos(x)$.

<!--en:f37cb09c-->
* **Dérivée du cosinus.** $\frac{d}{dx}\cos(x) = -\sin(x)$.

<!--en:fb8b2403-->
La formule de l'exponentielle repose sur une observation d'une ligne qui révèle également ce qui rend la base $e$ si particulière. Pour tout $a>0$, le taux d'accroissement de $a^x$ se factorise proprement sous la forme

<!--en:b70945e6-->
où le second facteur n'est autre que le taux d'accroissement en $0$. Ainsi, si $a^x$ est dérivable en $0$ de pente $c_a$, alors $\frac{d}{dx}a^x=c_a\,a^x$ pour tout $x$ : la pente d'une fonction exponentielle est toujours proportionnelle à sa hauteur, avec une unique constante de proportionnalité propre à chaque base. Numériquement, pour $\epsilon=10^{-6}$, nous trouvons $(2^\epsilon-1)/\epsilon=0.69315$ en base $2$ et $(10^\epsilon-1)/\epsilon=2.30259$ en base $10$. Le nombre $e$ est défini comme l'unique base dont cette constante vaut $1$, ce qui donne immédiatement $\frac{d}{dx}e^x=e^x$. Une fois connue la dérivée du logarithme, la règle de dérivation en chaîne identifiera $c_a$ pour toute autre base.

<!--en:41076900-->
### Règles de combinaison des dérivées

<!--en:cb555c1f-->
Une fonction de perte se construit à partir du tableau ci-dessus au moyen de sommes, de produits, de quotients et de compositions. Soient $g$ et $h$ dérivables en $x$ (pour la règle de dérivation en chaîne, supposons $h$ dérivable en $x$ et $g$ dérivable en $h(x)$). Alors :

<!--en:33d9b5f5-->
* **Règle de la somme.** $\frac{d}{dx}\bigl(g(x) + h(x)\bigr) = g'(x) + h'(x)$.

<!--en:891a5a0e-->
* **Règle du produit.** $\frac{d}{dx}\bigl(g(x)\, h(x)\bigr) = g(x)h'(x) + g'(x)h(x)$.

<!--en:2c86d27a-->
* **Règle du quotient.** $\frac{d}{dx}\frac{g(x)}{h(x)} = \frac{g'(x)h(x) - g(x)h'(x)}{h(x)^2}$, où $h(x)\neq 0$.

<!--en:e1d50dcb-->
* **Règle de dérivation en chaîne.** $\frac{d}{dx}g(h(x)) = g'(h(x))\, h'(x)$.

<!--en:5906e947-->
Les règles de la somme et du produit sont immédiates ; seule la règle de dérivation en chaîne exige une réelle précaution, car l'argument naïf divise par $h(x+\epsilon)-h(x)$, quantité qui peut s'annuler même lorsque $\epsilon\neq 0$. Toutes les démonstrations reposent sur un fait élémentaire : **une fonction dérivable en $x$ est continue en $x$**, car $g(x+\epsilon)-g(x)=\epsilon\cdot\frac{g(x+\epsilon)-g(x)}{\epsilon}$ tend vers $0\cdot g'(x)=0$ lorsque $\epsilon\to 0$.

<!--en:042af5eb-->
**Règle de la somme.** En additionnant les approximations linéaires de $g$ et de $h$, nous obtenons

<!--en:515deedf-->
puisque la somme de deux quantités qui s'annulent plus vite que $\epsilon$ s'annule elle aussi plus vite que $\epsilon$. Par la réciproque de l'approximation linéaire, le coefficient de $\epsilon$ est la dérivée : les variations du premier ordre s'additionnent simplement. $\blacksquare$

<!--en:88994f30-->
**Règle du produit.** Ajouter et retrancher $g(x+\epsilon)h(x)$ au numérateur décompose le taux d'accroissement du produit en deux quotients déjà connus :

<!--en:3770ad18-->
Lorsque $\epsilon\to0$, la continuité donne $g(x+\epsilon)\to g(x)$, si bien que le membre de droite converge vers $g(x)h'(x)+h(x)g'(x)$. $\blacksquare$

<!--en:8806c50a-->
**Règle de dérivation en chaîne.** Au lieu de diviser par $h(x+\epsilon)-h(x)$, nous injectons directement la variation de la fonction intérieure dans l'approximation linéaire de la fonction extérieure. Comme $g$ est dérivable en $h(x)$, le rapport d'erreur $\rho(t)=\frac{g(h(x)+t)-g(h(x))}{t}-g'(h(x))$ pour $t\neq0$, prolongé par $\rho(0)=0$, tend vers $0$ lorsque $t\to0$. Pour tout $t$, y compris $t=0$, nous pouvons donc écrire

<!--en:544fba74-->
Posons maintenant $t=h(x+\epsilon)-h(x)=\epsilon h'(x)+o(\epsilon)$. Par continuité de $h$, on a $t\to0$ lorsque $\epsilon\to0$, d'où $\rho(t)\to0$ également. En reportant cette expression de $t$, nous obtenons

<!--en:1dac4534-->
car chaque terme autre que $g'(h(x))\,\epsilon h'(x)$ comporte un facteur qui s'annule plus vite que $\epsilon$. Appliquer la réciproque de l'approximation linéaire achève la démonstration. $\blacksquare$

<!--en:2a9c5998-->
Les taux de variation se multiplient le long d'une composition. Appliquée couche par couche à un réseau de neurones, la règle de dérivation en chaîne produit un produit de pentes locales, et évaluer ce produit efficacement est précisément le rôle de la rétropropagation. La règle du quotient découle immédiatement de l'application des règles du produit et de dérivation en chaîne à $g\cdot h^{-1}$.

<!--en:7ccbafce-->
### Fonctions réciproques

<!--en:656b577f-->
La règle de dérivation en chaîne permet également de dériver une fonction qui en annule une autre. Une fonction $g$ vérifiant $g(f(x))=x$ pour tout $x$ au voisinage d'un point est une *réciproque* de $f$ en ce voisinage. Supposons qu'une telle fonction $g$ existe et soit dérivable en $f(x)$ ; d'après le théorème d'inversion locale :cite:`Rudin.1976`, que nous utilisons sans démonstration, ces deux propriétés sont assurées dès que $f'$ est continue et non nulle au voisinage de $x$. Dériver les deux membres de $g(f(x))=x$ au moyen de la règle de dérivation en chaîne donne

<!--en:65f326dc-->
Autrement dit, la pente de la fonction réciproque est l'inverse de la pente de $f$, évaluée au point correspondant. Géométriquement, le graphe de $g$ est le symétrique du graphe de $f$ par rapport à la première bissectrice, et une telle symétrie inverse le rapport de la variation verticale à la variation horizontale.

<!--en:ad47d45a-->
Puisque le logarithme est la fonction réciproque de $e^x$, cette règle fournit $\log'(y)=1/e^{\log y}=1/y$, soit la cinquième entrée de notre tableau. Notons que la condition $f'(x)\neq0$ est strictement indispensable. Pour $f(x)=x^3$, nous avons $f'(0)=0$, de sorte que la formule cesse d'être valable en $y=0$ ; de fait, sa réciproque $x^{1/3}$ n'est pas dérivable en $0$, car le taux d'accroissement $\epsilon^{1/3}/\epsilon=\epsilon^{-2/3}$ croît sans borne et le graphe y présente une tangente verticale.

<!--en:3179a34a-->
Une fois le logarithme acquis, la règle de dérivation en chaîne règle le cas des deux entrées restantes du tableau. Écrire $a^x=e^{x\log a}$ donne $\frac{d}{dx}a^x=(\log a)\,a^x$, ce qui identifie la constante $c_a=\log a$ ; de fait, $\log 2=0.69315$ et $\log 10=2.30259$ sont bien les constantes mesurées numériquement plus haut. De même, écrire $x^n=e^{n\log x}$ pour $x>0$ fournit $\frac{d}{dx}x^n=e^{n\log x}\cdot\frac{n}{x}=nx^{n-1}$ pour tout réel $n$.

<!--en:09a05b26-->
### Le softplus, la sigmoïde et le logit

<!--en:00dfccbc-->
Nous pouvons maintenant appliquer ces règles à notre fonction fil rouge, $s(x)=\log(1+e^x)$. La règle de dérivation en chaîne avec pour fonction extérieure $\log$ et pour fonction intérieure $1+e^x$ donne

<!--en:0763d7d4-->
de sorte que la dérivée de la fonction softplus est la *sigmoïde* $\sigma$. Appliquer une seconde fois la règle de dérivation en chaîne à $\sigma(x)=(1+e^{-x})^{-1}$, avec pour fonction extérieure $u^{-1}$ et pour fonction intérieure $1+e^{-x}$ de pente $-e^{-x}$, fournit

<!--en:7d261c14-->
puisque $1-\sigma(x)=e^{-x}/(1+e^{-x})$. Comme un produit $p(1-p)$ atteint son maximum en $p=\tfrac12$, la sigmoïde présente sa plus forte pente à l'origine, où $\sigma(0)=\tfrac12$ et $\sigma'(0)=\tfrac14$. La réciproque de $\sigma$ est la fonction *logit* $\mathrm{logit}(p)=\log\frac{p}{1-p}$, et la formule de dérivation d'une fonction réciproque donne immédiatement $\mathrm{logit}'(p)=1/\sigma'(\mathrm{logit}\,p)=\frac{1}{p(1-p)}$. En $p=\tfrac12$, cette dérivée vaut $4=1/\tfrac14$, soit exactement l'inverse de la pente de la sigmoïde.

<!--en:2e93abc8-->
Nous pouvons désormais vérifier les deux constantes de l'exemple introductif sur la perte logistique. Comme $\ell(w)=s(-w)$, la règle de dérivation en chaîne donne $\ell'(w)=-\sigma(-w)$, d'où $\ell'(0)=-\tfrac12$. Une seconde dérivation fournit $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)$ et donc $\ell''(0)=\tfrac14$, qui est la courbure à l'origine. Vérifions numériquement si l'écart entre $\ell(\epsilon)$ et son approximation linéaire $\ell(0)-\tfrac12\epsilon$ décroît bien comme $\epsilon^2$ avec pour constante principale $\tfrac12\ell''(0)=\tfrac18$.

<!--en:e2bbc221-->
Effectivement, l'écart est divisé par cent chaque fois que nous réduisons $\epsilon$ d'un facteur dix, et $\text{gap}/\epsilon^2$ se stabilise à $0.125=\tfrac12\ell''(0)$. L'erreur de l'approximation linéaire est donc bien du second ordre, avec une constante principale gouvernée par la courbure. Notons également que la première ligne affiche $0.1249$ plutôt que $0.1250$ : l'écart n'est pas tout à fait égal à $\epsilon^2/8$, et la :numref:`subsec_mdl-taylor-series` identifiera le terme d'ordre supérieur responsable de cette légère différence.

<!--en:71a2fedb-->
Jusqu'ici, tous nos calculs sont restés confinés au voisinage infinitésimal d'un seul point. Demander ce que la pente nous apprend sur une fonction tout au long d'un intervalle entier constitue une question d'une tout autre nature.

<!--en:72edb73a-->
## Le théorème des accroissements finis

<!--en:c50150f1-->
En optimisation, nous agissons constamment sur la foi de deux intuitions : une pente strictement positive signifie que la fonction monte, et un point où la pente s'annule est un candidat au minimum. La descente de gradient repose sur les deux. Pourtant, chacune de ces affirmations déduit le comportement de $f$ sur un intervalle à partir de sa dérivée en des points isolés, et aucune des deux n'est contenue directement dans la définition de la dérivée. Démontrons d'abord la seconde affirmation, qui est la plus simple.

<!--en:66f1e951-->
**Lemme (Fermat).** *Si $f$ atteint un maximum local ou un minimum local en un point intérieur $\xi$ d'un intervalle et est dérivable en $\xi$, alors $f'(\xi)=0$.*

<!--en:1101632f-->
**Démonstration.** En un maximum local, $f(\xi + \epsilon) - f(\xi) \le 0$ pour tout $\epsilon$ suffisamment petit, quel que soit son signe. Le taux d'accroissement est donc $\le 0$ pour $\epsilon > 0$ et $\ge 0$ pour $\epsilon < 0$. Comme $f$ est dérivable en $\xi$, les deux limites à droite et à gauche doivent être égales à $f'(\xi)$, et le seul nombre simultanément $\le 0$ et $\ge 0$ est zéro. Le cas d'un minimum local découle du même raisonnement en inversant les inégalités. $\blacksquare$

<!--en:d2e325ce-->
La première intuition requiert un outil plus profond : le théorème des accroissements finis. Toutes les bornes d'erreur du reste de cette section s'obtiennent en appliquant ce théorème à une fonction auxiliaire judicieusement choisie. Géométriquement (:numref:`fig_mdl-mvt`), il affirme que la corde reliant les extrémités du graphe au-dessus de $[a,b]$ est parallèle à la droite tangente en un certain point intérieur.

<!--en:987cf67a-->
![Sur l'intervalle allant de $a$ à $b$, la corde sécante reliant les extrémités a une pente égale au taux de variation moyen ; le théorème des accroissements finis garantit l'existence d'un point intérieur $\xi$ où la tangente possède exactement cette même pente, parallèle à la corde.](../img/mdl-cal-mvt.svg)

<!--en:960c50e5-->
Sur un exemple simple tel que $f(x)=x^2$ sur $[0,2]$, la corde a pour pente $(4-0)/2=2$, et la pente de la tangente $f'(\xi)=2\xi$ lui est égale au milieu $\xi=1$. Remarquons toutefois que le théorème exige réellement la dérivabilité en tout point intérieur. La valeur absolue $|x|$ sur $[-1,1]$ vérifie $f(-1)=f(1)$, de sorte que sa corde est horizontale, mais aucun point intérieur n'a une pente égale à $0$ : la pente vaut $-1$ à gauche, $+1$ à droite, et n'est pas définie en $0$.

<!--en:a559f814-->
**Proposition (théorème des accroissements finis).** *Si $f$ est continue sur $[a,b]$ et dérivable sur $(a,b)$, alors il existe un point $\xi \in (a,b)$ tel que*

<!--en:4bbc1d15-->
**Démonstration.** Considérons d'abord le cas plat $f(a) = f(b)$, connu sous le nom de théorème de Rolle. Nous invoquons un résultat fondamental d'analyse réelle, le **théorème des bornes atteintes** : une fonction continue sur un intervalle fermé borné y atteint à la fois un maximum et un minimum :cite:`Rudin.1976`. Si ces deux extremums sont atteints aux extrémités, alors $f$ est constante et $f' \equiv 0$ partout à l'intérieur. Sinon, au moins l'un des extremums est atteint en un point intérieur $\xi$, où $f'(\xi)=0$ d'après le lemme de Fermat.

<!--en:c2455f66-->
Dans le cas général, nous retranchons la corde afin de ramener les deux extrémités à la même hauteur. Définissons la fonction inclinée $\tilde f(x) = f(x) - \frac{f(b)-f(a)}{b-a}(x - a)$. Comme $\tilde f(a) = \tilde f(b) = f(a)$, le théorème de Rolle fournit un point intérieur $\xi$ tel que $\tilde f'(\xi) = 0$, ce qui se réarrange directement en l':eqref:`eq_mdl-mvt`. $\blacksquare$

<!--en:4ccf1fe5-->
Autrement dit, le taux de variation moyen sur un intervalle est toujours réalisé comme taux de variation instantané en un point intérieur de cet intervalle. Deux conséquences reviendront à maintes reprises dans tout ce chapitre :

<!--en:69e0c45d-->
1. *Si $f'>0$ sur un intervalle, alors $f$ y est strictement croissante.* Pour tous $x_1<x_2$ de l'intervalle, l':eqref:`eq_mdl-mvt` donne $f(x_2)-f(x_1)=f'(\xi)(x_2-x_1)>0$ pour un certain $\xi$ compris entre eux. De la même façon, $f'<0$ implique que $f$ est strictement décroissante, et $f'=0$ implique que $f$ est constante.

<!--en:9db76619-->
2. *Si $f'<0$ sur $(x_0-\delta,x_0)$ et $f'>0$ sur $(x_0,x_0+\delta)$ pour un certain $\delta>0$, et si $f$ est continue en $x_0$, alors $x_0$ est un minimum local strict.* Appliquer la première conséquence de chaque côté montre que $f$ décroît vers $x_0$ par la gauche et s'en écarte en croissant vers la droite.

<!--en:c6869431-->
En revenant à notre fonction fil rouge, nous avons $s'=\sigma>0$ partout, si bien que la fonction softplus est strictement croissante sur $\mathbb R$ tout entier.

<!--en:695cb818-->
## Descente de gradient à une variable

<!--en:6d3aae13-->
### Le pas de descente de gradient

<!--en:614f0fa7-->
L'approximation linéaire prédit la réponse de $f$ à tout petit pas $\epsilon$ : $f(x+\epsilon)\approx f(x)+\epsilon f'(x)$. Pour faire diminuer $f$, il convient de choisir $\epsilon$ de signe opposé à la pente. En posant $\epsilon=-\eta f'(x)$ pour un *taux d'apprentissage* (ou taille de pas) strictement positif $\eta>0$, le modèle linéaire prédit la variation

<!--en:077e7236-->
qui est strictement négative dès que $f'(x)\neq0$. Que la pente soit positive ou négative, avancer en sens opposé abaisse le modèle linéaire d'une quantité proportionnelle au carré de la pente (:numref:`fig_mdl-gd-step`).

<!--en:701cb6a7-->
![Un pas de descente de gradient sur une cuvette à 1 dimension. En $x$, la tangente a pour pente $f'(x)$ ; le pas $-\eta f'(x)$ se déplace en sens opposé à la pente et aboutit en $x - \eta f'(x)$, plus bas sur la courbe, avec une baisse égale à $\eta f'(x)^2$ au premier ordre.](../img/mdl-cal-gd-step.svg)

<!--en:14aca6f3-->
L'itération de cette mise à jour définit la **descente de gradient** unidimensionnelle :

<!--en:f2cd3b8b-->
Chaque itération progresse à l'opposé de la pente locale, et la suite s'immobilise en un *point stationnaire*, où $f'(x_t)=0$. Dans un réseau de neurones, chaque coordonnée de la mise à jour des poids $w_i\leftarrow w_i-\eta\,\partial\ell/\partial w_i$ prend exactement cette forme, toutes les coordonnées étant mises à jour simultanément. Sur notre perte logistique en partant de $w=0$, la pente vaut $\ell'(0)=-\tfrac12$ ; un taux de pas $\eta$ déplace donc le poids de $\epsilon=\eta/2$ et fournit une prédiction de baisse de perte égale à $\eta/4$.

<!--en:cd600299-->
Remarquons une limite flagrante du modèle linéaire : la variation prédite $-\eta f'(x)^2$ est négative pour tout $\eta > 0$, aussi gigantesque soit-il. En réalité, un pas trop grand peut dépasser le minimum et atterrir plus haut que son point de départ. La droite tangente ne peut nous avertir de ce danger, car elle ignore tout de la courbure du graphe. La cuvette la plus simple, $f(x)=x^2$, révèle déjà où la prédiction linéaire cesse d'être valable.

<!--en:623fecc3-->
### Le cas quadratique

<!--en:78333258-->
Pour $f(x)=x^2$, la pente vaut $f'(x)=2x$, si bien que la mise à jour de la descente de gradient se simplifie en

<!--en:46b38a21-->
Chaque pas multiplie l'itéré courant par le même facteur $1-2\eta$, ce qui donne l'expression explicite $x_t=(1-2\eta)^t x_0$. Les itérés convergent donc vers le minimum $x = 0$ si et seulement si $|1 - 2\eta| < 1$, c'est-à-dire $0 < \eta < 1$. À l'intérieur de cet intervalle de convergence, un petit $\eta$ descend de façon monotone vers $0$, la valeur $\eta = \tfrac12$ atteint exactement le minimum en un seul pas, et $\tfrac12 < \eta < 1$ dépasse le minimum en oscillant vers l'intérieur. Exactement à la frontière $\eta = 1$, les itérés rebondissent indéfiniment entre $+x_0$ et $-x_0$, et pour $\eta > 1$ ils divergent vers l'infini.

<!--en:86cb8db4-->
Exécutons dix itérations à partir de $x_0=1$ pour cinq tailles de pas, une par régime, afin d'observer ces trajectoires côte à côte.

<!--en:e6f7804e-->
Les valeurs affichées correspondent aux puissances explicites $(1-2\eta)^{10}$ : le pas prudent $\eta=0.05$ n'est descendu lentement qu'à $0.349$, le pas $\eta=0.9$ a oscillé en zigzag jusqu'à $0.107$, le pas $\eta=1$ se retrouve exactement en $1$, et $\eta=1.1$ a déjà divergé jusqu'à $6.19$. Notons que le seuil de stabilité $\eta=1$ est égal à $2/f''$, puisque $f''\equiv2$ pour $x^2$. Comme nous le verrons à la :numref:`subsec_mdl-descent-lemma`, cela n'a rien d'une coïncidence : toute borne $L$ sur la courbure fournit le seuil de pas sûr $2/L$ pour toute fonction lisse.

<!--en:e257ac00-->
## Courbure et séries de Taylor

<!--en:ac0ef235-->
Jusqu'où pouvons-nous faire confiance à l'approximation linéaire, et quelle taille de pas demeure sûre ? Ces deux questions dépendent de la vitesse à laquelle la pente elle-même varie.

<!--en:85cfe629-->
### La dérivée seconde

<!--en:64e5738d-->
Comme $f'$ est elle-même une fonction de $x$, nous pouvons la dériver à nouveau. Le résultat est la *dérivée seconde*, $f''=\frac{d^2f}{dx^2}=\frac{d}{dx}\bigl(\frac{df}{dx}\bigr)$, qui mesure le taux de variation de la pente. Répéter cette opération $n$ fois fournit la dérivée $n$-e,

<!--en:43706672-->
Géométriquement, $f''>0$ signifie que la pente est croissante, de sorte que le graphe s'incurve vers le haut comme une cuvette ; $f''<0$ signifie que la pente est décroissante, de sorte que le graphe s'incurve vers le bas comme un dôme. En un point stationnaire, ce signe permet de distinguer un minimum local d'un maximum local.

<!--en:f6955fbe-->
**Proposition (test de la dérivée seconde).** *Soit $f'(x_0)=0$ et supposons que $f''(x_0)$ existe. Si $f''(x_0)>0$, alors $x_0$ est un minimum local strict ; si $f''(x_0)<0$, c'est un maximum local strict.*

<!--en:181a40a8-->
**Démonstration.** Comme $f'(x_0)=0$, la définition de $f''(x_0)$ se simplifie en $f''(x_0)=\lim_{\epsilon\to0}f'(x_0+\epsilon)/\epsilon$. Si cette limite est strictement positive, alors le quotient $f'(x_0+\epsilon)/\epsilon$ est strictement positif pour tout $\epsilon\neq0$ suffisamment petit. Par suite, $f'(x_0+\epsilon)$ a le même signe que $\epsilon$ : strictement négatif juste à gauche de $x_0$ et strictement positif juste à droite. D'après la seconde conséquence du théorème des accroissements finis, $x_0$ est un minimum local strict. Le cas $f''(x_0)<0$ s'obtient de manière identique en inversant tous les signes. $\blacksquare$

<!--en:a3a17861-->
Observons où se situe le véritable travail dans cette démonstration : transformer une configuration locale de signes de $f'$ en un minimum sur tout un intervalle requiert le théorème des accroissements finis. Notons également que ce test ne certifie qu'un voisinage de $x_0$, et non le domaine tout entier. Lorsque nous passerons à plusieurs variables, les signes des valeurs propres de la matrice des dérivées secondes joueront exactement ce même rôle.

<!--en:62c75d6e-->
![Le test de la dérivée seconde. Lignes : $f''(0)>0$ (une cuvette, minimum), $f''(0)<0$ (un dôme, maximum) et $f''(0)=0$, où $x^3$, $x^4$ et $-x^4$ vérifient toutes trois $f'(0)=f''(0)=0$ mais présentent respectivement un point d'inflexion, un minimum et un maximum en $0$. Colonnes : $f''$, $f'$, $f$.](../img/mdl-cal-second-derivative-1d.svg)

<!--en:e12571e4-->
Lorsque $f''(x_0)=0$ en un point stationnaire, le test reste muet (:numref:`fig_mdl-second-derivative-test`, ligne du bas) : $x^3$, $x^4$ et $-x^4$ vérifient toutes $f'(0)=f''(0)=0$, alors que $0$ est un point d'inflexion pour la première, un minimum pour la deuxième et un maximum pour la troisième ; ce sont les dérivées d'ordre supérieur qui tranchent le cas de tels points stationnaires plats.

<!--en:be472720-->
### Le polynôme de Taylor

<!--en:dc8cff66-->
La droite tangente reproduit la valeur et la pente de $f$ en un point de base $x_0$. Pour capturer également la courbure, nous pouvons ajuster une parabole. Un polynôme du second degré général $q(x)=ax^2+bx+c$ a pour dérivées

<!--en:817a7b36-->
de sorte que sa courbure vaut la constante $2a$. Faire coïncider la courbure avec celle de $f$ en $x_0$ fixe $a=f''(x_0)/2$, et faire coïncider la valeur et la pente fixe $b$ et $c$. Pour $f(x) = \sin(x)$, où $\sin'=\cos$ et $\sin''=-\sin$, la parabole osculatrice en $x_0$ s'écrit

<!--en:9c1bdaba-->
Comme cette parabole épouse la courbure de la sinusoïde, elle demeure précise sur un intervalle nettement plus large que la droite tangente (:numref:`fig_mdl-best-parabola`, tracée en un point de base où $\sin x_0\neq0$ afin que la parabole présente une courbure non nulle).

<!--en:d2daa1d7-->
![La courbe du sinus et ses deux modèles locaux en $x_0$ : la droite tangente reproduit la valeur et la pente, tandis que la meilleure parabole reproduit aussi la courbure et reste fidèle sur un intervalle plus large.](../img/mdl-cal-best-parabola.svg)

<!--en:e8260767-->
Pour notre fonction fil rouge en $x_0=0$, les valeurs $s(0)=\log2$, $s'(0)=\tfrac12$ et $s''(0)=\tfrac14$ fournissent la meilleure parabole $\log2+\tfrac{x}{2}+\tfrac{x^2}{8}$. Son coefficient quadratique $\tfrac18$ est exactement la constante vers laquelle convergeait le rapport $\text{gap}/\epsilon^2$ pour la perte logistique $\ell(w)=s(-w)$.

<!--en:810c233e-->
La même idée s'étend à tout degré $n$. Le **polynôme de Taylor** de degré $n$ de $f$ en $x_0$ est

<!--en:461077b1-->
qui est l'unique polynôme de degré au plus $n$ dont la valeur et les $n$ premières dérivées coïncident avec celles de $f$ en $x_0$. Les factorielles apparaissent parce que dériver $(x-x_0)^i$ exactement $i$ fois en $x_0$ produit $i!$, tandis que tous les autres termes s'annulent. Avec cette notation, $P_1$ est la droite tangente et $P_2$ la meilleure parabole. Pour $e^x$ en $x_0=0$, où chaque dérivée vaut $1$, nous obtenons $P_n(x)=\sum_{i=0}^n x^i/i!$, et chaque nouveau terme permet au polynôme d'épouser la courbe exponentielle un peu plus loin de l'origine. Pour savoir jusqu'où faire confiance à $P_n$, et à quelle vitesse son erreur croît au-delà de cette zone, il nous faut une formule explicite pour le reste.

<!--en:3a895ef2-->
### Le reste de Lagrange

<!--en:d8f641d1-->
Le théorème des accroissements finis fournit une formule exacte pour l'erreur de $P_n$, exprimée à l'aide d'un unique point intérieur inconnu. C'est la pièce maîtresse de la section : tant le lemme de descente que la vitesse de convergence quadratique de la méthode de Newton découlent directement de son cas $n=1$.

<!--en:a737bd70-->
**Proposition (reste de Lagrange).** *Si $f$ est $(n+1)$ fois dérivable sur un intervalle ouvert contenant $x_0$ et $x$, avec $x\neq x_0$, alors*

<!--en:c8c93c52-->
*pour un certain $\xi$ strictement compris entre $x_0$ et $x$. Notons que le cas $n = 0$ redonne le théorème des accroissements finis, $f(x) = f(x_0) + f'(\xi)(x - x_0)$.*

<!--en:0dbffda6-->
**Démonstration.** La seule astuce réside dans le choix de la fonction auxiliaire ; toute la suite se résume à un calcul de dérivée élémentaire. Fixons $x$ et traitons le point de base $t$ comme variable : pour $t$ compris entre $x_0$ et $x$, posons

<!--en:9606649a-->
qui représente l'erreur en $x$ du polynôme de Taylor centré en $t$, diminuée d'un terme de la forme attendue pour cette erreur. Choisissons la constante $M$ de telle sorte que $G(x_0)=0$. La démonstration s'achève alors en trois étapes.

<!--en:96a69a50-->
Premièrement, $G$ s'annule aux deux extrémités. Notre choix de $M$ assure $G(x_0)=0$, tandis que $G(x)=0$ car toute puissance strictement positive de $(x-t)$ s'annule en $t=x$ et le terme $k=0$ laisse $f(x)-f(x)=0$. Le théorème de Rolle garantit donc l'existence d'un point $\xi$ strictement compris entre $x_0$ et $x$ tel que $G'(\xi)=0$.

<!--en:b09aec8f-->
Deuxièmement, dérivons $G(t)$ par rapport à $t$. D'après la règle du produit, chaque terme de la somme pour $k\geq1$ apporte

<!--en:664954c3-->
à $G'(t)$, tandis que le terme $k=0$ apporte $-f'(t)$. Les termes consécutifs s'annulent deux à deux par télescopage, ne laissant subsister que la dérivée d'ordre le plus élevé et la dérivée du terme en $M$ :

<!--en:b18a25d9-->
Troisièmement, évaluons en $t=\xi$. Comme $\xi$ est strictement compris entre $x_0$ et $x$, nous avons $(x-\xi)^n\neq0$, de sorte que $G'(\xi)=0$ impose $M=f^{(n+1)}(\xi)$. En reportant cette valeur dans $G(x_0)=0$, nous obtenons l':eqref:`eq_mdl-lagrange`. $\blacksquare$

<!--en:0c4020b7-->
Le reste a exactement l'allure du terme suivant du polynôme de Taylor, à ceci près que la dérivée $(n+1)$-e est évaluée en un point intérieur inconnu $\xi$ plutôt qu'en $x_0$. Dès que $f^{(n+1)}$ reste bornée au voisinage de $x_0$, l'erreur varie donc comme $|x-x_0|^{n+1}$ : chaque dérivée supplémentaire prise en compte élève d'une unité l'ordre d'exactitude.

<!--en:2854117f-->
Testons ce résultat sur notre fonction fil rouge. Pour la fonction softplus, $s'''=\sigma(1-\sigma)(1-2\sigma)$ s'annule en $0$ et $s''''(0)=-\tfrac18$, ce qui donne le polynôme de degré quatre

<!--en:9b5ef4e3-->
En $x=0.5$, ce polynôme vaut $0.974072$ contre la vraie valeur $s(0.5)=0.974077$, soit une erreur de seulement $5\times10^{-6}$. En réalité, l'erreur est encore plus faible que ne le suggérerait une estimation en $x^5$, car $s(x)-\tfrac{x}{2}=\log\bigl(2\cosh\tfrac{x}{2}\bigr)$ est une fonction paire : tous les termes impairs d'ordre supérieur s'annulent et le prochain terme non nul est d'ordre six. Ce terme quartique explique également pourquoi notre script précédent affichait $0.1249$ au lieu de $0.1250$ pour $\epsilon=0.1$ : nous observions en fait $\tfrac18-\tfrac{\epsilon^2}{192}=0.12495$.

<!--en:76b8aaa6-->
Nous pouvons vérifier directement par le code cette loi d'échelle en $h^{n+1}$. Si l'erreur maximale de $P_n$ sur la fenêtre $|x|\le h$ se comporte comme $h^{n+1}$, alors diviser $h$ par deux doit diviser l'erreur maximale par $2^{n+1}$ : par $4$ pour la droite tangente, par $8$ pour la parabole et par $16$ pour le polynôme cubique. Vérifions cette prédiction sur $e^x$ en $x_0=0$.

<!--en:be6252a3-->
Les rapports mesurés se situent effectivement près de $4$, $8$ et $16$, et sur le graphique log-log les trois courbes d'erreur apparaissent comme des droites de pentes $2$, $3$ et $4$, correspondant bien à $n+1$. Ces rapports dépassent légèrement les valeurs théoriques sur les fenêtres les plus larges, car le facteur $e^{\xi}$ figurant dans le reste y prend des valeurs plus élevées.

<!--en:7aaf925c-->
Le reste de Lagrange permet aussi de savoir quand la série de Taylor infinie restitue la fonction elle-même. Pour $e^x$, toutes les dérivées valent $e^x$, si bien que l':eqref:`eq_mdl-lagrange` autour de $x_0=0$ donne

<!--en:5449b527-->
Pour tout $x$ fixé, le membre de droite tend vers zéro lorsque $n\to\infty$, car la factorielle finit toujours par croître plus vite que les puissances. Par conséquent,

<!--en:bb1df70a-->
sur $\mathbb R$ tout entier. Prenons garde toutefois : posséder une infinité de dérivées ne garantit nullement qu'une fonction soit égale à sa série de Taylor. Pour $f(x) = e^{-1/x^2}$ (prolongée par $f(0) = 0$), absolument toutes les dérivées s'annulent en $0$, de sorte que sa série de Taylor à l'origine est identiquement nulle et ne coïncide avec $f$ qu'en $x=0$ (:numref:`fig_mdl-smooth-not-analytic`). Heureusement, rien dans la suite ne repose sur des séries infinies : nous travaillons exclusivement avec des polynômes de Taylor finis $P_n$, dont l'erreur est bornée directement par l':eqref:`eq_mdl-lagrange`.

<!--en:4f2faf4a-->
![La fonction lisse $f(x) = e^{-1/x^2}$ a toutes ses dérivées nulles à l'origine, si bien que sa série de Taylor y est identiquement nulle. La série converge partout mais ne coïncide avec $f$ qu'en $x = 0$ : être lisse n'implique pas être analytique.](../img/mdl-cal-smooth-not-analytic.svg)

<!--en:66f81886-->
### Le lemme de descente

<!--en:e4631a26-->
Une borne sur la courbure garantit-elle que la descente de gradient fait diminuer toute fonction lisse, tout comme elle le faisait pour $x^2$ ? Le reste de Lagrange à l'ordre $n=1$ répond par l'affirmative. De tous les résultats de cette section, c'est celui que la théorie de l'optimisation utilise le plus.

<!--en:814e3ddb-->
**Proposition (lemme de descente).** *Soit $f$ deux fois dérivable sur un intervalle ouvert $I$ contenant $x$ et $x-\eta f'(x)$, avec $|f''|\le L$ sur $I$. Alors*

<!--en:32e8fa39-->
*En particulier, $f$ décroît strictement dès que $0 < \eta < 2/L$ et $f'(x) \neq 0$, et la baisse garantie est maximale pour $\eta = 1/L$, où elle vaut $f'(x)^2/(2L)$.*

<!--en:990c587d-->
**Démonstration.** Pour tout déplacement $u$, le reste de Lagrange avec $n=1$ donne $f(x+u)=f(x)+f'(x)u+\tfrac12f''(\xi)u^2\le f(x)+f'(x)u+\tfrac L2u^2$. Poser $u=-\eta f'(x)$ transforme le membre de droite en $f(x)-\eta(1-L\eta/2)f'(x)^2$. Le facteur $1-L\eta/2$ est strictement positif dès que $\eta<2/L$, et le trinôme $\eta(1-L\eta/2)$ atteint son maximum en $\eta=1/L$. $\blacksquare$

<!--en:851c6b1b-->
Géométriquement, le lemme remplace la courbure locale inconnue $f''(\xi)$ par sa borne dans le pire cas $L$. La fonction quadratique obtenue $f(x)+f'(x)u+\tfrac L2u^2$ joue le rôle d'une parabole majorante tangente à $f$ en $x$ et restant au-dessus d'elle sur tout $I$. Le taux d'apprentissage $\eta=1/L$ saute simplement jusqu'au minimiseur exact de cette parabole majorante (:numref:`fig_mdl-descent-lemma`). Cette borne est le pilier de l'optimisation lisse :cite:`Nesterov.2018`. En réalité, elle n'exige même pas l'existence d'une dérivée seconde : elle reste valable dès que $f'$ est *$L$-lipschitzienne*, c'est-à-dire dès que les pentes en deux points quelconques diffèrent d'au plus $L$ fois leur distance, $|f'(u)-f'(v)|\le L|u-v|$. C'est cette formulation qui est employée en optimisation à plusieurs variables (:numref:`sec_mdl-gradient-based-optimization`), et l'exercice :exref:`ex_mdl-single-variable-calculus-logistic-smoothness` la démontre à une variable.

<!--en:129d3cee-->
![Pour $|f''|\le L$, $f(x) + f'(x)u + \frac{L}{2}u^2$ est un majorant quadratique en fonction du pas $u$ qui coïncide avec $f$ au point de base. Le pas de gradient avec $\eta = 1/L$ minimise cette borne et garantit une baisse d'au moins $\frac{1}{2L}f'(x)^2$. Ici $f(x) = \sin(2x)$ avec $L = 4$, et la baisse effective dépasse la garantie dans le pire cas.](../img/mdl-cal-descent-lemma.svg)

<!--en:e076e487-->
Vérifions le lemme sur deux fonctions familières. Pour $x^2$, nous avons $L=2$, de sorte que $2/L=1$ redonne exactement le seuil de stabilité obtenu sous forme fermée. Pour la perte logistique, $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)\le\tfrac14$ avec égalité en $w=0$ ; on a donc $L=\tfrac14$ et tout taux d'apprentissage $\eta<8$ fait décroître $\ell$ à coup sûr depuis n'importe quel poids initial. En partant de $w=0$ avec $\eta=1$, on arrive en $w_1=0.5$ : la borne garantit une perte d'au plus $0.693147-(1-\tfrac18)\cdot\tfrac14=0.4744$, tandis que la vraie valeur est $\ell(0.5)=0.4741$. La borne est presque serrée ici, car la courbure demeure proche de son maximum $L$ sur ce court déplacement. Avec le pas plus grand $\eta=4=1/L$, la borne promet $0.1931$ alors que la perte réelle descend jusqu'à $\ell(2)=0.1269$ : loin de l'origine, la courbure s'aplatit, si bien que la courbe descend encore plus bas que ne le prédit la parabole majorante du pire cas.

<!--en:af725eeb-->
### La méthode de Newton

<!--en:9995d277-->
Le lemme de descente construit son modèle quadratique à l'aide de la courbure globale du pire cas $L$. Si nous utilisons à la place la courbure locale effective $f''(x_t)$ à l'itéré courant, nous obtenons un pas qui minimise toute fonction quadratique en un seul bond. Le modèle local en $x_t$ est le polynôme de Taylor d'ordre deux $P_2$,

<!--en:8ed9abca-->
Dès que $f''(x_t)>0$, cette parabole est tournée vers le haut et admet un unique minimiseur. Poser $q'(x) = f'(x_t) + f''(x_t)(x - x_t) = 0$ et résoudre en $x$ fournit la mise à jour de la **méthode de Newton** :

<!--en:7326a227-->
Il s'agit d'un pas de gradient doté d'une taille de pas locale adaptative $1/f''(x_t)$, et sur toute parabole tournée vers le haut il atteint le minimiseur exact en une seule itération. La :numref:`fig_mdl-newton-step` illustre un pas sur $f(x)=x^4/4-x$, dont le minimiseur est $x^\star=1$. En $x_t=2$, nous avons $f(2)=2$, $f'(2)=7$ et $f''(2)=12$, de sorte que le minimiseur de la parabole se situe en $x_{t+1}=2-7/12=1.4167$.

<!--en:4d0e4fda-->
![Un pas de Newton sur $f(x)=x^4/4-x$ à partir de $x_t=2$. La parabole $q$ reproduit la valeur, la pente et la courbure de $f$ en $x_t$ ; son minimiseur est l'itéré suivant $x_{t+1}=x_t-f'(x_t)/f''(x_t)=2-7/12$, plus proche du minimiseur $x^\star=1$.](../img/mdl-cal-newton-step.svg)

<!--en:d72c84d8-->
Voyons à quelle vitesse la méthode de Newton converge sur $x^4/4-x$ à partir de $x_0=2$, et testons également son comportement sur une seconde fonction, $x\arctan x-\tfrac12\log(1+x^2)$, en partant de $x_0=1.4$ puis de $x_0=1.3$. Nous analyserons ce second exemple juste après avoir examiné les résultats numériques.

<!--en:118f3835-->
Sur $x^4/4-x$, l'erreur chute brutalement à travers les valeurs $1.0$, $0.42$, $0.11$, $1.1\times10^{-2}$, $1.1\times10^{-4}$ et $1.2\times10^{-8}$ : une fois proche du minimum, chaque itération élève au carré l'erreur précédente et double approximativement le nombre de chiffres exacts. À titre de comparaison, la descente de gradient sur $x^2$ réduisait l'erreur d'un facteur constant $|1-2\eta|$ par pas, ne gagnant qu'un nombre fixe de décimales à chaque itération.

<!--en:21994308-->
Le reste de Lagrange explique pourquoi l'erreur s'élève au carré. Soit $x^\star$ un point stationnaire et notons $e_t=x_t-x^\star$ l'erreur à l'étape $t$. Appliquer l':eqref:`eq_mdl-lagrange` avec $n=1$ à la fonction $f'$ autour du point de base $x_t$ et évaluer en $x^\star$ donne $0=f'(x_t)-f''(x_t)\,e_t+\tfrac12f'''(\xi_t)\,e_t^2$. En divisant par $f''(x_t)\neq0$ et en remplaçant la mise à jour de Newton de l':eqref:`eq_mdl-newton`, il reste

<!--en:40852cc7-->
pour un certain $\xi_t$ compris entre $x_t$ et $x^\star$, pourvu que $f$ soit trois fois dérivable. Pour $x^4/4-x$, le préfacteur converge vers $f'''(1)/(2f''(1))=6/(2\cdot3)=1$, et les erreurs affichées donnent effectivement $e_{t+1}/e_t^2\approx0.42$, $0.64$, $0.87$ et $0.99$. Le théorème général à plusieurs variables, qui établit la convergence quadratique depuis tout point initial suffisamment proche d'un minimiseur à courbure strictement positive, est présenté à la :numref:`sec_mdl-curvature-methods`.

<!--en:bdfb2ead-->
Cette réserve « suffisamment proche » est essentielle, même pour une fonction convexe au sens strict. Considérons la fonction convexe $f(x)=x\arctan x-\tfrac12\log(1+x^2)$, qui vérifie $f'(x)=\arctan x$ et $f''(x)=1/(1+x^2)>0$ : elle est donc strictement convexe avec un unique minimum global en $0$. En partant de $x_0=1.4$, la seconde boucle ci-dessus affiche $-1.41, 1.45, -1.55, 1.85, -2.89, 8.71$ : la méthode de Newton diverge violemment. En partant légèrement plus près, en $x_0=1.3$, elle converge régulièrement ($-1.16$, $0.86$, $-0.37$, $0.03$, …), le seuil séparant convergence et divergence se situant autour de $x_0\approx1.39$.

<!--en:bc982c8c-->
La parabole locale explique ce qui a mal tourné. Loin de l'origine, la courbure $1/(1+x^2)$ devient minuscule, de sorte que la parabole d'approximation $q$ est presque plate et place son minimiseur très loin au-delà de $x^\star$. Le remède classique consiste à réduire le pas par un facteur choisi pour garantir une baisse effective de $f$, technique appelée *amortissement* (damping). Nous développons les pas de Newton amortis, et examinons le coût de leur calcul en grande dimension, à la :numref:`subsec_mdl-why-not-newton`.

<!--en:355856d9-->
## Points de non-dérivabilité

<!--en:78ec9c2c-->
Tout réseau de neurones à activation $\mathrm{ReLU}$ regorge de points anguleux : $\mathrm{ReLU}(x)=\max(0,x)$ n'admet pas de dérivée en $0$. Pourtant, la rétropropagation y renvoie bel et bien un nombre. Quel nombre choisit-elle, et en quel sens ce nombre constitue-t-il une pente légitime ?

<!--en:65a5eb8f-->
### Dérivées à gauche et à droite

<!--en:c941889c-->
Le taux d'accroissement de l':eqref:`eq_mdl-der_def` met immédiatement la difficulté en évidence. Pour $f(x) = |x|$ en $x = 0$,

<!--en:66f0f691-->
Le quotient est constant de chaque côté de $0$, mais les deux constantes diffèrent. En s'approchant par la droite, le graphe monte avec une pente $+1$ ; en s'approchant par la gauche, il descend avec une pente $-1$. Ces limites sont les **dérivées à droite et à gauche**, $f'_+(0) = +1$ et $f'_-(0) = -1$, et une dérivée ordinaire n'existe que lorsque toutes deux coïncident. Le même calcul pour $\mathrm{ReLU}$ en $0$ donne $f'_-(0) = 0$ sur la demi-droite plate à gauche et $f'_+(0) = 1$ à droite. Aucune pente tangente n'existe en ces points anguleux, mais un moteur de différentiation automatique doit néanmoins renvoyer une valeur numérique. Vérifions ce que renvoie effectivement la différentiation automatique.

<!--en:be3cabe4-->
Pour $\mathrm{ReLU}'(0)$, le moteur de différentiation automatique renvoie $0$, la pente à gauche. Pour $\frac{d}{dx}|x|$ en $0$, il renvoie une valeur fixe choisie par convention.

<!--en:f5dcc217-->
Ici, il renvoie $0$, suivant la convention $\operatorname{sign}(0)=0$.

<!--en:58bdab3b-->
JAX renvoie $1$, la pente à droite.

<!--en:d09bfb56-->
### Sous-gradients et optimalité

<!--en:be926880-->
Bien qu'un point anguleux ne possède pas de droite tangente unique, il admet toute une famille de droites qui touchent le graphe en ce point sans jamais passer au-dessus. Pour une fonction convexe – c'est-à-dire une *fonction convexe* dont toutes les cordes se situent sur ou au-dessus de son graphe (:numref:`sec_mdl-convexity`) – ces droites d'appui jouent le rôle de la tangente. Un réel $g$ est appelé **sous-gradient** d'une fonction convexe $f$ en $x$ si

<!--en:cda96e2a-->
ce qui signifie que la droite passant par $(x, f(x))$ de pente $g$ demeure partout sur ou sous le graphe de $f$. L'ensemble de tous les sous-gradients en $x$ est le **sous-différentiel** $\partial f(x)$ :cite:`Rockafellar.1970`. En tout point où $f$ est dérivable, $\partial f(x)$ ne contient que le seul nombre $f'(x)$. En un point anguleux, il s'élargit à l'intervalle fermé délimité par les dérivées à gauche et à droite, qui correspond à l'éventail de droites d'appui représenté à la :numref:`fig_mdl-relu-corner` :

<!--en:134d1b8e-->
Chacune des valeurs renvoyées ci-dessus par le moteur de différentiation automatique appartient à l'intervalle correspondant.

<!--en:8049d886-->
![Deux points anguleux et leurs sous-différentiels : l'éventail des droites d'appui passant par l'origine pour $|x|$ (à gauche) et pour $\mathrm{ReLU}$ (à droite), dont les pentes parcourent respectivement $\partial|x|(0)$ et $\partial\,\mathrm{ReLU}(0)$. En dehors du point anguleux, il existe une tangente unique et le sous-différentiel se réduit à la dérivée ordinaire.](../img/mdl-cal-relu-corner.svg)

<!--en:24482ece-->
Notre fonction fil rouge montre intuitivement d'où provient cet intervalle. La version resserrée $\mathrm{softplus}_\beta(x)=\tfrac1\beta s(\beta x)$ converge vers $\mathrm{ReLU}(x)$ lorsque $\beta\to\infty$, et sa dérivée est la sigmoïde $\sigma(\beta x)$ (:numref:`fig_mdl-softplus-relu`). En $x=\pm0.1$, les pentes valent $0.40$ et $0.60$ lorsque $\beta=4$, et se raidissent à $0.17$ et $0.83$ lorsque $\beta=16$. Le sous-différentiel $[0,1]$ est précisément l'ensemble des pentes dont s'approchent ces approximations lisses lorsque $\beta\to\infty$ et $x\to0$ simultanément.

<!--en:340448b2-->
![Lissage du point anguleux. À gauche : $\mathrm{softplus}_\beta(x)=\frac1\beta\log(1+e^{\beta x})$ tend vers $\mathrm{ReLU}$ lorsque $\beta$ augmente. À droite : sa pente $\sigma(\beta x)$ se raidit vers un échelon passant de $0$ à $1$ ; au voisinage de $x=0$, les pentes des approximations lisses remplissent l'intervalle $[0,1]$, qui est le sous-différentiel de $\mathrm{ReLU}$ au point anguleux.](../img/mdl-cal-softplus-relu.svg)

<!--en:ad5bda0b-->
Les sous-gradients fournissent également un critère d'optimalité limpide. Poser $g=0$ dans l':eqref:`eq_mdl-subgrad` donne $f(y)\ge f(x)$ pour tout $y$, de sorte qu'un point $x$ est un minimiseur global d'une fonction convexe $f$ si et seulement si

<!--en:165cda7d-->
Les deux sens de l'équivalence découlent immédiatement de cette seule ligne. Pour $|x|$, l'appartenance $0 \in [-1,1]$ certifie l'origine comme minimum global bien qu'aucune dérivée n'y existe. Sans convexité, en revanche, $f'(x)=0$ n'est qu'une condition nécessaire (lemme de Fermat) : $x^3$ vérifie $f'(0)=0$ sans admettre le moindre minimum.

<!--en:918a5c38-->
Nous étendrons les sous-gradients à plusieurs variables à la :numref:`sec_mdl-convexity`, mais une mise en garde s'impose dès maintenant : contrairement à un véritable pas de gradient, un pas de sous-gradient ne garantit pas une descente. Exactement au minimum de $|x|$, le nombre $g = \tfrac12$ est un sous-gradient valide, alors qu'avancer en $x=-\eta/2$ fait en réalité augmenter $|x|$. Les méthodes de sous-gradient convergent donc en réduisant progressivement leurs taux d'apprentissage plutôt qu'en garantissant un progrès à chaque pas :cite:`Nesterov.2018`.

<!--en:ccdc6f82-->
### Points anguleux dans un réseau

<!--en:b48aa6cb-->
Chaque point anguleux d'un réseau de neurones provient d'une brique élémentaire convexe simple telle que $|x|$, $\mathrm{ReLU}$ ou la perte charnière (hinge loss). Au point anguleux, la différentiation automatique sélectionne un élément fixe dans le sous-différentiel de cette brique (par exemple $\mathrm{ReLU}'(0)=0$) et le propage à travers la composition environnante à l'aide de la règle de dérivation en chaîne. Malheureusement, enchaîner des sous-gradients valides de composantes individuelles peut produire un nombre qui n'est nullement un sous-gradient de la fonction composée. Le contre-exemple le plus simple est la fonction identité écrite de manière détournée :

<!--en:cc1d3d46-->
Comme $\varphi(x)=x$ partout, son unique vraie pente en $0$ vaut $1$. Pourtant, appliquer mécaniquement la règle de dérivation en chaîne donne $\varphi'(x) = \mathrm{ReLU}'(x) + \mathrm{ReLU}'(-x)$, qui vaut $1$ partout sauf en $x=0$, où la convention $\mathrm{ReLU}'(0)=0$ produit $0 + 0 = 0$. Vérifions que la différentiation automatique agit bien ainsi.

<!--en:f156c889-->
Conformément à cette prédiction, le moteur de différentiation automatique renvoie une pente égale à $0$ pour la fonction identité.

<!--en:83908fe4-->
Pour déclencher une telle erreur, il faut qu'une pré-activation tombe exactement sur $0$. En arithmétique réelle exacte, lorsque les données et les poids initiaux sont tirés selon des lois continues, cet événement est de probabilité nulle à toute étape fixée. En arithmétique à virgule flottante finie, en revanche, des zéros exacts surviennent bel et bien. :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` en ont mesuré la fréquence sur un petit réseau entièrement connecté. Nous citons les chiffres de l'erratum de 2023 des auteurs (la version révisée de l'article sur arXiv), qui corrige un bogue dans les expériences publiées et inverse certaines de leurs conclusions. La rétropropagation avec $\mathrm{ReLU}'(0)=0$ et avec $\mathrm{ReLU}'(0)=1$ a produit des gradients différents sur au moins un mini-lot pour chaque initialisation en précision 16 bits, pour un peu moins de la moitié des initialisations en précision 32 bits, et pour aucune en précision 64 bits.

<!--en:6a637d3a-->
Savoir si ces écarts affectent l'entraînement est une tout autre question, et la réponse est rassurante : pratiquement pas du tout. En arithmétique 32 bits, seuls quelques mini-lots sur un million sont touchés, et même sur ceux-ci les deux gradients ne diffèrent en valeur relative que d'environ $10^{-3}$. Dans les expériences corrigées, tout choix de $\mathrm{ReLU}'(0)$ dans $[0,1]$ conduit à une perte d'entraînement et à une exactitude en test quasiment identiques ; l'entraînement ne se dégrade que pour des choix extrêmes tels que $\mathrm{ReLU}'(0)=10^4$, et la normalisation par lots ainsi qu'Adam parviennent même à dompter ces cas-là. La convention adoptée est donc une source réelle de légères différences numériques d'une exécution à l'autre, mais sans conséquence pratique. L'exercice :exref:`ex_mdl-single-variable-calculus-chained-subgradients` examine ce comportement à petite échelle.

<!--en:bb2fdc59-->
Tout dans cette section portait sur un unique poids scalaire. Un réseau de neurones compte des millions de poids qui évoluent ensemble : déterminer quelle direction conjointe fait diminuer la perte, et ce que signifie la courbure en grande dimension, fait l'objet de la :numref:`sec_mdl-multivariable_calculus`.

<!--en:30ac03ff-->
## Résumé

<!--en:85f1e1aa-->
La dérivée $f'(x)$ est la pente de l'approximation linéaire $f(x+\epsilon)=f(x)+\epsilon f'(x)+o(\epsilon)$. Démontrées à partir de cette approximation, les règles de la somme, du produit et de dérivation en chaîne permettent de dériver toute fonction composée construite à partir d'un court tableau de fonctions élémentaires, comme $s'=\sigma$ pour la fonction softplus. Pour passer des pentes en des points isolés à des garanties sur tout un intervalle, nous nous appuyons sur le théorème des accroissements finis et sur son extension d'ordre supérieur, le reste de Lagrange, qui borne l'erreur du polynôme de Taylor de degré $n$ par un multiple de $|x-x_0|^{n+1}$ dès que $f^{(n+1)}$ est bornée.

<!--en:967cdbf6-->
Appliqué à l'ordre $n=1$, le reste de Lagrange fournit le lemme de descente : si $|f''|\le L$ sur l'intervalle du pas et $f'(x)\neq0$, tout pas de descente de gradient vérifiant $0<\eta<2/L$ abaisse strictement $f$. Remplacer la borne globale $L$ par la courbure locale $f''(x_t)$ donne le pas de Newton $-f'/f''$, qui élève l'erreur au carré au voisinage d'un minimiseur où $f''>0$, mais peut diverger loin de celui-ci, même sur une fonction convexe au sens strict. Enfin, aux points anguleux non dérivables d'une fonction convexe, le sous-différentiel $\partial f(x)$ remplace la dérivée et la condition $0\in\partial f(x)$ caractérise les minimums globaux ; le moteur de différentiation automatique sélectionne un élément par point anguleux, et bien que l'enchaînement de ces choix puisse ne pas produire un véritable sous-gradient en virgule flottante, son effet sur l'entraînement demeure négligeable.

<!--en:2294243a-->
## Exercices

<!--en:f54af9d8-->
1. **Régularité de la perte logistique.** Le lemme de descente de l':eqref:`eq_mdl-descent` exige une borne $L$ sur la courbure.
    1. Utilisez le théorème des accroissements finis de l':eqref:`eq_mdl-mvt` pour montrer que si $|f''| \le L$ sur un intervalle, alors $f'$ y est $L$-lipschitzienne. Réciproquement, montrez à partir de la définition de l':eqref:`eq_mdl-der_def` qu'une fonction deux fois dérivable $f$ dont la dérivée $f'$ est $L$-lipschitzienne vérifie $|f''| \le L$.
    1. La régression logistique à un seul poids $w$, pour des entrées $a_i \in \mathbb{R}$ et des étiquettes $y_i \in \{-1, 1\}$, minimise

       $$\ell(w) = \frac{1}{n}\sum_{i=1}^{n} \log\bigl(1 + e^{-y_i a_i w}\bigr).$$

       Exprimez $\ell''$ en fonction de $\sigma$. Déterminez la plus petite constante $L$ pour laquelle $\ell'$ est $L$-lipschitzienne sur $\mathbb{R}$ tout entier, ainsi que les taux d'apprentissage pour lesquels l':eqref:`eq_mdl-descent` garantit une diminution depuis tout point de départ.
    1. Démontrez le lemme de descente lorsque $f$ est seulement dérivable et que $f'$ est $L$-lipschitzienne sur l'intervalle du pas. Pour $u=-\eta f'(x)$, posez $\psi(t)=f(x+tu)-f(x)-tf'(x)u-\tfrac L2t^2u^2$. Montrez que $\psi(0)=0$ et $\psi'(t)=u\,\bigl(f'(x+tu)-f'(x)\bigr)-Ltu^2\le0$ pour $t\in[0,1]$, puis déduisez $\psi(1)\le0$ du théorème des accroissements finis. C'est cette forme du lemme que l'optimisation utilise pour les fonctions de plusieurs variables.
   :exlabel:`ex_mdl-single-variable-calculus-logistic-smoothness`

<!--en:3385ce11-->
1. **Extremums de l'entropie.** L'entropie binaire d'une pièce donnant pile avec probabilité $p$ est

   $$H(p) = -p\log p - (1-p)\log(1-p), \qquad 0 < p < 1.$$

    1. Déterminez le minimum de $f(x) = x\log x$ sur $x \ge 0$, où $f(0) = 0$ désigne la valeur limite. Pourquoi ce minimum ne se situe-t-il pas au bord $x = 0$ ?
    1. Montrez que $H'(p) = -\log\frac{p}{1-p}$, soit l'opposé du logit de $p$. Localisez le point stationnaire de $H$ et déterminez sa nature à l'aide du test de la dérivée seconde.
    1. Déterminez la limite de $H'(p)$ lorsque $p \to 0$. Paramétrez ensuite la pièce par son logit $z$, de sorte que $p = \sigma(z)$, et calculez $\frac{d}{dz}H(\sigma(z))$. Dans laquelle des deux paramétrisations la pente de $H$ est-elle lipschitzienne sur l'ensemble du domaine, de façon que l':eqref:`eq_mdl-descent` certifie un même pas de descente de gradient sur $-H$ depuis n'importe quel point initial ?

<!--en:213fb566-->
1. **Méthode de Newton aux minimums dégénérés.** Pour $p > 1$, la fonction convexe $f_p(x) = |x|^p/p$ admet son unique minimum en $x = 0$.
    1. Montrez que $f_p$ est dérivable partout, y compris en $0$, avec $f_p'(x) = \operatorname{sign}(x)\,|x|^{p-1}$, et calculez $f_p''(x)$ pour $x \neq 0$. Pour quelles valeurs de $p$ la dérivée seconde $f_p''(0)$ existe-t-elle, et quelle est alors sa valeur ?
    1. Montrez que la méthode de Newton de l':eqref:`eq_mdl-newton` envoie tout $x_t \neq 0$ sur $x_{t+1} = \frac{p-2}{p-1}\,x_t$. Pour quelles valeurs de $p$ cette itération converge-t-elle ? À quelle vitesse converge-t-elle lorsque $p = 4$ ?
    1. Quelle hypothèse de l'énoncé de convergence locale de la :numref:`subsec_mdl-newton` est mise en défaut pour $p = 4/3$, et laquelle l'est pour $p = 4$ ?
    1. Pour $p = 4/3$, la mise à jour amortie $x_{t+1} = x_t - \alpha f_p'(x_t)/f_p''(x_t)$ raccourcit le pas de Newton d'un facteur $\alpha > 0$. Pour quelles valeurs de $\alpha$ converge-t-elle depuis tout $x_0$, et à quelle vitesse ?

    *Adapté de MIT 18.01SC, [Session 33 problems](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/resources/mit18_01scf10_ex33prb/), « Cube Root of x ».*
   :exlabel:`ex_mdl-single-variable-calculus-newton-degenerate`

<!--en:2906fcd7-->
1. [code] **Minimiseurs en un point anguleux.** Une machine à vecteurs de support à un seul poids $x$, avec une décroissance des poids $\lambda > 0$ et entraînée sur un unique exemple dont le produit de l'étiquette par l'entrée vaut $1$, minimise

   $$F(x) = \max(0, 1 - x) + \frac{\lambda}{2}x^2.$$

    1. Calculez le sous-différentiel de la perte charnière $\max(0, 1-x)$ en tout $x$ à partir de l':eqref:`eq_mdl-subgrad`.
    1. Admettez que l'ajout d'une fonction convexe dérivable $q$ à une fonction convexe $h$ ajoute $q'$ à chaque sous-gradient, $\partial(q + h)(x) = q'(x) + \partial h(x)$. Utilisez la condition d'optimalité de l':eqref:`eq_mdl-subopt` pour déterminer le minimiseur de $F$ pour tout $\lambda > 0$. Pour quelles valeurs de $\lambda$ ce minimiseur se trouve-t-il au point anguleux ?
    1. Prenez $\lambda = 1/2$ et exécutez la méthode du sous-gradient $x_{t+1} = x_t - \eta_t g_t$ à partir de $x_0 = 0$ pendant $10^4$ itérations, où $g_t$ est la valeur renvoyée par la différentiation automatique pour $F'(x_t)$ lorsque la perte charnière est écrite $\mathrm{ReLU}(1-x)$. Comparez les pas constants $\eta_t = 0.1$ et $\eta_t = 0.01$ aux pas décroissants $\eta_t = 0.5/\sqrt{t+1}$. Comment la distance finale au minimiseur dépend-elle du programme de pas choisi ?
    1. Le point anguleux $\{x = 1\}$ est un point isolé, qu'un tirage selon une densité atteint avec une probabilité nulle. Qu'impliquent (b) et (c) quant à l'argument de la :numref:`subsec_mdl-nonsmooth-training` selon lequel l'entraînement rencontre rarement un point anguleux ?

<!--en:b3beeda4-->
1. [code] **Sous-gradients composés.** La différentiation automatique renvoie $\mathrm{ReLU}'(0) = 0$ et propage cette valeur à travers toute expression par dérivation en chaîne, comme à la :numref:`subsec_mdl-nonsmooth-training`.
    1. Soient $f_1$ et $f_2$ deux fonctions convexes, $g_1 \in \partial f_1(x)$, $g_2 \in \partial f_2(x)$ et $c_1, c_2 \ge 0$. Montrez à partir de l':eqref:`eq_mdl-subgrad` que $c_1 g_1 + c_2 g_2 \in \partial (c_1 f_1 + c_2 f_2)(x)$. Pourquoi cet argument ne couvre-t-il pas $\mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$ ?
    1. Montrez que pour tout réel $c$,

       $$k_c(x) = \mathrm{ReLU}(x) + \mathrm{ReLU}(-x) + c\,\bigl(x - \mathrm{ReLU}(x) + \mathrm{ReLU}(-x)\bigr) = |x|.$$

       Établissez la prédiction de la valeur renvoyée par la différentiation automatique pour $k_c'(0)$, et vérifiez cette prédiction pour $c = 0$, $1$ et $5$. Pour quelles valeurs de $c$ la valeur renvoyée est-elle un sous-gradient de $|x|$ en $0$ ?
    1. Exécutez la descente de gradient à l'aide de la dérivée fournie par la différentiation automatique sur $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$ pendant $10$ pas à partir de $x_0 = 0.5$, une première fois avec $\eta = 0.125$ et une seconde fois avec $\eta = 0.1$. Que se passe-t-il dans chaque exécution ? Pourquoi ces deux tailles de pas produisent-elles des comportements différents ? Qu'implique cette différence pour l'argument de probabilité nulle de la :numref:`subsec_mdl-nonsmooth-training` en arithmétique à virgule flottante ?
   :exlabel:`ex_mdl-single-variable-calculus-chained-subgradients`

<!--en:9eb40e47-->
1. **Descente quartique.** ● Le minimum de $f(x) = x^4/4$ est plat, puisque $f''(0) = 0$. La descente de gradient de l':eqref:`eq_mdl-gd-loop` appliquée à $f$ s'écrit $x_{t+1} = x_t - \eta x_t^3$.
    1. En utilisant l'exercice :exref:`ex_mdl-single-variable-calculus-logistic-smoothness`a, déterminez la plus petite constante $L$ pour laquelle $f'$ est $L$-lipschitzienne sur $[-R, R]$. Quels points initiaux $x_0$ le lemme de descente de l':eqref:`eq_mdl-descent` couvre-t-il pour un $\eta$ donné ? Pourquoi aucun $\eta$ fixé ne peut-il les couvrir tous ?
    1. Montrez que les itérés convergent vers $0$ si $\eta x_0^2 < 2$ et divergent si $\eta x_0^2 > 2$. Que se passe-t-il lorsque $\eta x_0^2 = 2$ ? Comparez ce seuil aux points initiaux couverts en (a).
    1. Montrez que $1/x_{t+1}^2 = 1/x_t^2 + 2\eta + O(x_t^2)$, et déduisez-en que $x_t^2 \approx 1/(x_0^{-2} + 2\eta t)$. Vérifiez cette prédiction pour $\eta = 0.1$ et $x_0 = 1$ aux étapes $t = 10$, $100$ et $1000$. Comment cette vitesse de convergence se compare-t-elle à celle de la descente de gradient sur $x^2$, ainsi qu'à celle de la méthode de Newton sur $x^4/4$ étudiée à l'exercice :exref:`ex_mdl-single-variable-calculus-newton-degenerate`b ?
   :exlabel:`ex_mdl-single-variable-calculus-quartic-descent`

<!--en:f8c7e56a-->
1. [code] **Différences centrées.** ● La différence finie avant $D_+f(x)=\frac{f(x+\epsilon)-f(x)}{\epsilon}$ et la différence finie centrée $D_0f(x)=\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}$ approchent toutes deux $f'(x)$.
    1. Utilisez le reste de Lagrange de l':eqref:`eq_mdl-lagrange` pour montrer que $D_+f(x)-f'(x)=\tfrac12f''(\xi)\,\epsilon$ et $D_0f(x)-f'(x)=\tfrac16f'''(\xi')\,\epsilon^2$ pour certains points $\xi$ et $\xi'$ voisins de $x$, lorsque $f$ est trois fois continûment dérivable (la continuité de $f'''$ permet de regrouper les deux points de reste en un seul). Développez $f(x\pm\epsilon)$ à l'ordre requis puis soustrayez.
    1. Pour $f(x)=x^2+1701(x-4)^3$ en $x=4$, montrez que les deux erreurs valent $\epsilon+1701\epsilon^2$ et $1701\epsilon^2$. Pour $\epsilon=0.1$, elles valent $17.11$ et $17.01$, soit presque la même chose. La différence centrée élève l'ordre de l'erreur, ce qui n'aide qu'une fois $\epsilon$ suffisamment petit. À partir de quel $\epsilon$ l'erreur centrée devient-elle cent fois plus petite que l'erreur avant ?

   En virgule flottante, les erreurs d'arrondi imposent un plancher à $\epsilon$. L'exercice de vérification de gradient de la :numref:`sec_mdl-chain-rule-graphs` met en balance cet arrondi avec l'erreur de troncature établie en (a).
   :exlabel:`ex_mdl-single-variable-calculus-central-differences`

<!--en:149f6a72-->
1. [code] **Descente de gradient au-delà de $2/L$.** ●● Sur $f(x) = x^2$, tout taux d'apprentissage $\eta > 2/L$ diverge. Sur d'autres fonctions, la descente de gradient au-delà de ce seuil peut au contraire se stabiliser sur une oscillation :cite:`Chen.Bruna.2023`, version unidimensionnelle du phénomène de bord de stabilité :cite:`Cohen.Kaur.Li.ea.2021`. Soit $x^\star$ un minimiseur local d'une fonction quatre fois continûment dérivable $f$ vérifiant $f''(x^\star) > 0$, et notez $T(x) = x - \eta f'(x)$ une itération de l':eqref:`eq_mdl-gd-loop`.
    1. Utilisez l':eqref:`eq_mdl-mvt` pour montrer que les itérés partant suffisamment près de $x^\star$ convergent vers ce point si $\eta < 2/f''(x^\star)$. Montrez que si $\eta > 2/f''(x^\star)$, tout itéré appartenant à un certain voisinage de $x^\star$, autre que $x^\star$ lui-même, est suivi d'un itéré plus éloigné de $x^\star$.
    1. Une orbite de période 2 est une paire $a \neq b$ vérifiant $T(a) = b$ et $T(b) = a$. Montrez que pour toute orbite de période 2, il existe un point $\xi$ strictement compris entre $a$ et $b$ tel que $f''(\xi) = 2/\eta$.
    1. Posez $\eta = (1 + \delta)\,2/f''(x^\star)$ avec $\delta > 0$ petit. Développez $T(T(x))$ autour de $x^\star$ à l'ordre trois, et montrez qu'une orbite de période 2 existe au voisinage de $x^\star$ et attire les itérés voisins si

       $$3 f'''(x^\star)^2 - f''(x^\star)\, f''''(x^\star) > 0.$$

       Établissez la demi-largeur $|a - b|/2$ de l'orbite à l'ordre dominant en $\delta$.
    1. Exécutez la descente de gradient sur le double puits $f(x) = \tfrac14 (x^2 - 1)^2$ à partir de $x_0 = 0.5$ pendant $5000$ pas pour chaque taux d'apprentissage $\eta \in [0.9, 1.5]$, et tracez les $100$ derniers itérés en fonction de $\eta$. Comparez la demi-largeur de l'orbite près de $\eta = 1$ au résultat de (c). Comparez la plage de valeurs de $\eta$ présentant une orbite stable de période 2 à l'intervalle $1 < \eta < \sqrt{4.5} - 1$ sur lequel :citet:`Chen.Bruna.2023` démontrent la convergence vers cette orbite depuis presque tout $0 < x_0 < 1$.
    1. Établissez à partir de (c) une prédiction du comportement de la descente de gradient avec $\eta = 2.02$ sur $\log\cosh x$ et sur $x^2/2 + x^4/4$, qui vérifient toutes deux $x^\star = 0$ et $f''(x^\star) = 1$. Confirmez vos prédictions en exécutant les deux cas à partir de $x_0 = 0.01$ sur $500$ itérations.

<!--en:ae90a31b-->
[Discussions](https://d2l.discourse.group/t/412)

<!--en:9f4b9bd3-->
[Discussions](https://d2l.discourse.group/t/1088)

<!--en:415a90a4-->
[Discussions](https://d2l.discourse.group/t/1089)

<!--en:415a90a4-2-->
[Discussions](https://d2l.discourse.group/t/1089)

<!--en:3787f670-->
Calcul différentiel à une variable<br>**approximation linéaire · règles de dérivation · théorème des accroissements finis · reste de Taylor · lemme de descente · méthode de Newton · sous-gradients**

<!--en:878a47c1-->
::: {.slide title="Prédiction locale par la pente et dérive due à la courbure"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:2fdd81d5-->
- **Exemple de référence de la perte logistique 1D :** $\ell(w) = \log(1 + e^{-w}) = s(-w)$ vérifie en $w = 0$ la valeur $\ell(0) = \log 2 \approx 0.693147$ et la pente $\ell'(0) = -\tfrac{1}{2}$.

<!--en:f5a905ad-->
- **Prédiction du premier ordre :** avancer jusqu'en $w = 0.1$ le long de la tangente fournit la prédiction $0.693147 - 0.05 = 0.643147$.

<!--en:64689552-->
- **Écart de courbure du second ordre :** la vraie perte $\ell(0.1) \approx 0.644397$ diffère de $0.001250 = \tfrac{1}{2}\ell''(0)(0.1)^2$ ($\ell''(0) = 1/4$).

<!--en:4accdc2e-->
::: {.slide title="Zoom local : les courbes lisses s'aplatissent sur leurs tangentes"}

<!--en:9914b045-->
[Intuition géométrique]{.kicker}

<!--en:db1414f0-->
- **Linéarité locale :** lorsqu'on agrandit le graphe d'une fonction lisse $f(x)$ autour d'un point de base $x_0$, la courbe s'aplatit jusqu'à devenir visuellement indiscernable d'une droite.

<!--en:5c406c92-->
- **Réduction de la fenêtre d'observation :** pour $f(x) = \sin(x^x)$ près de $x_0 = 2$, réduire d'un facteur dix la demi-largeur de $0.6$ à $0.06$ puis à $0.006$ rabat le graphe courbe (trait plein) sur sa droite tangente (pointillés).

<!--en:bd04062e-->
- **Question centrale pour l'optimisation :** la dérivée est la pente de cette droite limite, tandis que la dérivée seconde mesure la vitesse à laquelle la courbe s'en écarte lorsque la fenêtre s'élargit.

<!--en:56712c14-->
::: {.slide title="Des taux d'accroissement des sécantes aux tangentes"}

<!--en:a8bb29fe-->
[La dérivée]{.kicker}

<!--en:3f749b9b-->
- **Pente de la sécante (taux d'accroissement) :** la droite reliant $(x, f(x))$ et $(x+\epsilon, f(x+\epsilon))$ a pour pente :
  $$\frac{f(x+\epsilon) - f(x)}{\epsilon}$$

<!--en:5ae918a8-->
- **Passage à la limite :** lorsque $\epsilon \to 0$, la sécante pivote vers la tangente, et sa pente limite définit la **dérivée** $f'(x) = \frac{df}{dx}(x)$.

<!--en:06a32e4d-->
- **Existence de la limite :** on dit alors que $f$ est *dérivable* en $x$ ; si les limites à gauche et à droite des sécantes diffèrent (comme pour $|x|$ en $x = 0$), aucune tangente n'existe.

<!--en:dbc0a3e5-->
::: {.slide title="Pourquoi le choix du pas en différences finies est fragile"}

<!--en:a6dc8563-->
[Pièges numériques]{.kicker}

<!--en:61f07584-->
Jusqu'où faut-il réduire $\epsilon$ pour qu'une différence finie $(f(x+\epsilon)-f(x))/\epsilon$ estime fidèlement $f'(x)$ ? Il n'existe aucun seuil universel, car les termes d'ordre supérieur peuvent dominer pour des tailles de pas modérées :

<!--en:9e03d052-->
- **Un polynôme à forte courbure :** soit $f(x) = x^2 + 1701(x-4)^3$ en $x = 4$, où la vraie dérivée vaut $f'(4) = 2(4) = 8$.

<!--en:b598fc10-->
- **Taux d'accroissement exact :** développer $f(4+\epsilon) - f(4) = 8\epsilon + \epsilon^2 + 1701\epsilon^3$ donne la pente de la sécante $8 + \epsilon + 1701\epsilon^2$.

<!--en:79ecf355-->
- **Convergence retardée :** pour $\epsilon = 0.1$, le terme cubique ajoute $17.01$, donnant $25.11$ (plus de $3\times$ la vraie pente). La différentiation automatique évite tout choix de $\epsilon$ en propageant les règles exactes de dérivation.

<!--en:a075bd49-->
::: {.slide title="Approximation linéaire et reste en petit o"}

<!--en:d7ff38ac-->
[Modèle du premier ordre]{.kicker}

<!--en:84bed6ed-->
- **Équivalence avec l'approximation linéaire :** $f$ est dérivable en $x$ de dérivée $f'(x)$ si et seulement si $f(x + \epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$, où $\lim_{\epsilon \to 0} r(\epsilon)/\epsilon = 0$.

<!--en:dfbcc6ff-->
- **Démonstration :** diviser $r(\epsilon) = f(x+\epsilon) - f(x) - \epsilon a$ par $\epsilon$ montre que $r(\epsilon)/\epsilon \to 0 \iff (f(x+\epsilon)-f(x))/\epsilon \to a = f'(x)$.

<!--en:ca911025-->
- **Continuité :** $f(x+\epsilon) - f(x) = \epsilon f'(x) + o(\epsilon) \to 0$.

<!--en:de0f7cad-->
::: {.slide title="Dérivées élémentaires et singularité de la base e"}

<!--en:e1f0e5a2-->
[Règles de dérivation]{.kicker}

<!--en:fe3a86b1-->
- **Primitives élémentaires explicites :** la différentiation automatique décompose toute fonction de perte en constantes, puissances ($nx^{n-1}$), exponentielles ($e^x$), logarithmes ($1/x$) et fonctions trigonométriques.

<!--en:9afb68f7-->
- **Unicité de la base $e$ :** la factorisation $(a^{x+\epsilon}-a^x)/\epsilon = a^x(a^\epsilon-1)/\epsilon \to (\log a)a^x$ montre que $e$ est l'unique base de pente unité en $x = 0$.

<!--en:9f72001b-->
::: {.slide title="Démontrer localement les règles de somme, produit et composition"}

<!--en:ec9e5f24-->
[Algèbre des dérivées]{.kicker}

<!--en:38416a1c-->
- **Règle de la somme $(g+h)' = g' + h'$ :** additionner les modèles linéaires regroupe deux restes en $o(\epsilon)$ en un seul $o(\epsilon)$.

<!--en:5e9e1d6c-->
- **Règle du produit $(gh)' = gh' + g'h$ :** multiplier les modèles linéaires annule le terme croisé $\epsilon^2 g'h' = o(\epsilon)$.

<!--en:e3076e2b-->
- **Règle de dérivation en chaîne $(g \circ h)'(x) = g'(h(x))h'(x)$ :** la composition multiplie les pentes locales : $\Delta g \approx g'(h(x))\Delta h \approx \epsilon g'(h(x))h'(x)$.

<!--en:e51900fc-->
::: {.slide title="Fonctions réciproques, softplus, sigmoïde et logit"}

<!--en:1e178678-->
[Exemple fil rouge]{.kicker}

<!--en:c203bec8-->
- **Softplus $\to$ sigmoïde :** dériver $s(x) = \log(1 + e^x)$ donne $s'(x) = \frac{e^x}{1+e^x} = \frac{1}{1+e^{-x}} = \sigma(x)$.

<!--en:d0be923e-->
- **Courbure de la sigmoïde :** $\sigma'(x) = \sigma(x)(1 - \sigma(x)) \le \tfrac{1}{4}$ (maximum atteint en $x = 0$).

<!--en:2631420d-->
- **Réciproque logit ($\sigma^{-1}(p) = \log\frac{p}{1-p}$) :** d'après $g'(y) = 1/f'(g(y))$, $\mathrm{logit}'(p) = \frac{1}{p(1-p)}$ ($= 4$ en $p = 1/2$).

<!--en:9ff52901-->
::: {.slide title="Vérification numérique de la décroissance quadratique de l'erreur"}

<!--en:7484a6ca-->
[Vérification empirique]{.kicker}

<!--en:c72ef711-->
Pour la perte logistique $\ell(w) = s(-w) = \log(1+e^{-w})$, la règle de dérivation en chaîne donne $\ell'(0) = -\sigma(0) = -\tfrac{1}{2}$ et la courbure $\ell''(0) = \sigma(0)(1-\sigma(0)) = \tfrac{1}{4}$. Diviser $\epsilon$ par dix divise par cent l'écart du modèle linéaire :

<!--en:f96fca0b-->
Le rapport $\text{gap}/\epsilon^2$ converge vers $\tfrac{1}{2}\ell''(0) = \tfrac{1}{8} = 0.1250$. Le léger écart $0.1249$ observé pour $\epsilon = 0.1$ provient du terme de Taylor d'ordre quatre $-\epsilon^4/192$.

<!--en:0b82647a-->
::: {.slide title="Lemme de Fermat et théorème des accroissements finis"}

<!--en:28b4e129-->
[Des points aux intervalles]{.kicker}

<!--en:09901f36-->
Pour déduire le comportement d'une fonction sur tout un intervalle $[a, b]$ à partir de ses dérivées ponctuelles, l'analyse s'appuie sur le lemme de Fermat et le théorème des accroissements finis (TAF) :

<!--en:3997496a-->
- **Lemme de Fermat :** si $f$ atteint un extremum local en un point intérieur $\xi$ où elle est dérivable, les taux d'accroissement à gauche et à droite sont de signes opposés, ce qui impose $f'(\xi) = 0$.

<!--en:59f447b2-->
- **Théorème des accroissements finis :** si $f$ est continue sur $[a,b]$ et dérivable sur $(a,b)$, retrancher la corde sécante et appliquer le théorème de Rolle fournit un point intérieur $\xi \in (a,b)$ où la tangente est parallèle à la corde :
  $$f'(\xi) = \frac{f(b) - f(a)}{b - a}$$

<!--en:bcea6079-->
- **La dérivabilité en tout point intérieur est essentielle :** sur $[-1,1]$, $|x|$ présente une corde horizontale ($|-1|=|1|$), mais aucun point n'a une pente égale à $0$.

<!--en:698c4c59-->
::: {.slide title="Conséquences du TAF et descente de gradient 1D"}

<!--en:106df48d-->
[Optimisation du premier ordre]{.kicker}

<!--en:dfc583bd-->
- **Garanties sur un intervalle issues du TAF :** puisque $f(x_2) - f(x_1) = f'(\xi)(x_2 - x_1)$, $f' > 0$ sur un intervalle implique que $f$ est strictement croissante, $f' < 0$ implique qu'elle est strictement décroissante, et un changement de signe de $f'$ de $-$ à $+$ au passage de $x_0$ certifie un minimum local strict.

<!--en:6efd2909-->
- **Mise à jour de la descente de gradient 1D :** avancer à l'opposé de la pente d'un pas $\epsilon = -\eta f'(x_t)$ avec un taux d'apprentissage $\eta > 0$ donne :
  $$x_{t+1} = x_t - \eta\, f'(x_t)$$

<!--en:1ce7d571-->
- **Baisse au premier ordre et dépassement :** le modèle linéaire fournit la prédiction $f(x - \eta f'(x)) - f(x) \approx -\eta f'(x)^2 < 0$, mais comme une droite ignore la courbure, un taux $\eta$ trop élevé dépasse le fond de la vallée.

<!--en:a4371cea-->
::: {.slide title="Cinq régimes de taille de pas sur une cuvette quadratique"}

<!--en:1e95c4dc-->
[Seuil de stabilité]{.kicker}

<!--en:4fc2dcc6-->
Sur $f(x) = x^2$, où $f'(x) = 2x$ et la courbure vaut $f''(x) \equiv 2$, la descente de gradient suit la récurrence exacte $x_{t+1} = (1 - 2\eta)x_t = (1 - 2\eta)^{t+1}x_0$, qui converge si et seulement si $|1 - 2\eta| < 1$ ($0 < \eta < 1 = 2/f''$) :

<!--en:02cd92ed-->
- **$0 < \eta < \tfrac{1}{2}$ (descente monotone prudente) :** pour $\eta = 0.05$, les itérés descendent lentement le long d'un seul flanc de la cuvette ($x_{10} = 0.349$).

<!--en:fc0c0d59-->
- **$\eta = \tfrac{1}{2} = 1/f''$ (convergence exacte en un pas) :** atteint immédiatement $x_1 = 0$.

<!--en:83fea6e5-->
- **$\tfrac{1}{2} < \eta < 1$ (oscillation amortie) :** pour $\eta = 0.9$, les itérés sautent d'un flanc à l'autre de la vallée en s'amortissant ($x_{10} = 0.107$).

<!--en:8a4cd993-->
- **$\eta = 1 = 2/f''$ face à $\eta > 1$ :** pour $\eta = 1$, les itérés rebondissent indéfiniment entre $\pm x_0$ ; pour $\eta = 1.1$, ils explosent ($x_{10} = +6.19$).

<!--en:fb24896d-->
::: {.slide title="Courbure et test de la dérivée seconde"}

<!--en:5dac73e9-->
[Géométrie du second ordre]{.kicker}

<!--en:fddd8c7b-->
- **Dérivée seconde $f'' = \frac{d^2 f}{dx^2}$ :** mesure le taux de variation de la pente $f'$.

<!--en:6d99243a-->
- **Minimum local strict ($f'(x_0)=0, f''(x_0)>0$) :** puisque $\lim_{\epsilon \to 0} f'(x_0+\epsilon)/\epsilon > 0$, la pente $f'$ est strictement négative juste à gauche de $x_0$ et strictement positive juste à droite ; d'après le TAF, $f$ descend vers $x_0$ puis remonte (ligne du haut : cuvette).

<!--en:49723cd0-->
- **Maximum local strict ($f'(x_0)=0, f''(x_0)<0$) :** la pente $f'$ passe de $+$ à $-$ (ligne du milieu : dôme).

<!--en:ede60566-->
- **Cas plat non concluant ($f''(x_0)=0$) :** en $x_0 = 0$, les fonctions $x^3$ (inflexion), $x^4$ (minimum) et $-x^4$ (maximum) vérifient toutes $f'(0) = f''(0) = 0$ (ligne du bas).

<!--en:7f381acd-->
::: {.slide title="Modèles locaux d'ordre supérieur : polynômes de Taylor"}

<!--en:ae4c2bd3-->
[Développement de Taylor]{.kicker}

<!--en:1d818021-->
- **Coïncidence des $n$ premières dérivées en $x_0$ :** l'unique polynôme de degré $n$ ayant même valeur et mêmes $n$ premières dérivées que $f$ en $x_0$ est le **polynôme de Taylor** :
  $$P_n(x) = \sum_{i=0}^{n} \frac{f^{(i)}(x_0)}{i!}(x - x_0)^i$$

<!--en:154621db-->
- **Droite tangente ($P_1$) face à la meilleure parabole ($P_2$) :** pour $\sin x$, $P_2(x) = \sin x_0 + \cos x_0(x-x_0) - \tfrac{1}{2}\sin x_0(x-x_0)^2$ épouse la courbure sur une fenêtre bien plus large que $P_1$.

<!--en:778b4bd4-->
- **Softplus en $x_0 = 0$ :** comme $s'''(0) = 0$ et $s^{(4)}(0) = -\tfrac{1}{8}$, on obtient $P_4(x) = \log 2 + \tfrac{x}{2} + \tfrac{x^2}{8} - \tfrac{x^4}{192}$, qui approche $s(0.5)$ à $5 \times 10^{-6}$ près.

<!--en:56c1305b-->
::: {.slide title="Reste de Lagrange : erreur exacte via le théorème de Rolle"}

<!--en:58d604fe-->
[Bornes d'erreur]{.kicker}

<!--en:df3257e9-->
- **Reste de Lagrange exact :** pour une fonction $f$ dérivable $(n+1)$ fois, $f(x) = P_n(x) + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x - x_0)^{n+1}$ pour un certain $\xi$ strictement compris entre $x_0$ et $x$.

<!--en:ca3d749c-->
- **Démonstration par télescopage :** faire varier le point de base $t$ dans $G(t)$ et appliquer le théorème de Rolle ($G'(\xi) = 0$) annule les termes adjacents par la règle du produit.

<!--en:9d0498fa-->
- **Cas particuliers fondamentaux :** $n = 0$ redonne le TAF ; $n = 1$ donne $f(x_0) + f'(x_0)u + \tfrac{1}{2}f''(\xi)u^2$.

<!--en:d5f338b8-->
::: {.slide title="Vérifier l'échelle du reste de Taylor en coordonnées log-log"}

<!--en:078a4810-->
[Ordre d'exactitude]{.kicker}

<!--en:875989cc-->
Lorsque $|f^{(n+1)}|$ est bornée près de $x_0$, l'erreur dans le pire cas de $P_n$ sur $|x - x_0| \le h$ varie en $O(h^{n+1})$, si bien que diviser la fenêtre $h$ par deux divise l'erreur par $2^{n+1}$ ($4$ pour $P_1$, $8$ pour $P_2$ et $16$ pour $P_3$) :

<!--en:b33fd3b7-->
- **Test sur $e^x$ autour de $x_0 = 0$ :** ici $P_n(x) = \sum_{k=0}^n x^k/k!$ et $|e^x - P_n(x)| = \frac{e^\xi |x|^{n+1}}{(n+1)!}$.

<!--en:ba7a84bb-->
- **Rapports lors de réductions successives de moitié :** sur les fenêtres $h \in \{0.4, 0.2, 0.1, 0.05\}$, les rapports d'erreurs consécutifs s'approchent de $2^{n+1} = 4, 8, 16$.

<!--en:8067869d-->
- **Pentes en échelle log-log :** sur des axes log-log, $\log(\text{error}) \approx (n+1)\log h + c$ donne des droites de pentes $2$, $3$ et $4$.

<!--en:1e1bb12e-->
::: {.slide title="Fonctions analytiques et fonctions lisses : quand la série échoue"}

<!--en:f57e5ef5-->
[Piège d'analyticité]{.kicker}

<!--en:449271c6-->
- **Quand la série infinie converge vers $f$ :** pour $e^x$, $|R_n(x)| \le \frac{e^{|x|}|x|^{n+1}}{(n+1)!}$ $\to$ $0$ lorsque $n \to \infty$ pour tout $x \in \mathbb{R}$ car la factorielle domine toute puissance, ce qui prouve $e^x = \sum_{n=0}^\infty x^n/n!$.

<!--en:0c75fe6a-->
- **Lisse ($C^\infty$) n'implique pas analytique :** la fonction à vallée plate $f(x) = e^{-1/x^2}$ (avec $f(0) = 0$) est indéfiniment dérivable partout, alors que $f^{(n)}(0) = 0$ pour tout $n \ge 0$.

<!--en:50400f0f-->
- **Pourquoi l'optimisation utilise des polynômes finis $P_n$ :** sa série de Taylor en $0$ est identiquement égale à $0$ et ne coïncide avec $f$ qu'en $x = 0$. Toutes les démonstrations d'optimisation emploient donc des polynômes finis $P_1$ ou $P_2$ munis du reste exact de Lagrange $R_n$.

<!--en:50ab973e-->
::: {.slide title="Le lemme de descente et les tailles de pas sûres"}

<!--en:5f0f884a-->
[Garantie d'optimisation]{.kicker}

<!--en:6bddbf95-->
Appliquer le reste de Lagrange d'ordre $n = 1$ convertit une borne $L$ sur la courbure ($|f''| \le L$, ou gradient $L$-lipschitzien $|f'(u)-f'(v)| \le L|u-v|$) en une taille de pas garantie sûre pour la descente de gradient :

<!--en:5eaf58c5-->
- **Parabole majorante :** puisque $f''(\xi) \le L$, tout pas $u$ vérifie $f(x+u) \le f(x) + f'(x)u + \tfrac{L}{2}u^2$.

<!--en:b30ad441-->
- **Substitution de $u = -\eta f'(x)$ :**
  $$f\bigl(x - \eta f'(x)\bigr) \le f(x) - \eta\Bigl(1 - \frac{L\eta}{2}\Bigr)f'(x)^2$$

<!--en:e691d3e9-->
- **Plage sûre et pas optimal :** la perte diminue strictement dès que $0 < \eta < 2/L$ et $f'(x) \ne 0$. La baisse garantie est maximisée en $\eta = 1/L$ (sommet de la parabole majorante), assurant un gain d'au moins $f'(x)^2/(2L)$.

<!--en:2380a225-->
- **Vérification sur la perte logistique :** comme $\ell''(w) \le \tfrac{1}{4} = L$, tout taux d'apprentissage $\eta < 8$ est globalement sûr et $\eta = 1/L = 4$ est optimal.

<!--en:8dabf973-->
::: {.slide title="Méthode de Newton : sauter au minimum de la parabole"}

<!--en:f20fdef3-->
[Optimisation du second ordre]{.kicker}

<!--en:794223b4-->
- **Utiliser la courbure locale $f''(x_t)$ plutôt que la constante globale $L$ :** ajuster la parabole de Taylor locale $q(x) = f(x_t) + f'(x_t)(x-x_t) + \tfrac{1}{2}f''(x_t)(x-x_t)^2$.

<!--en:e9803d8e-->
- **Minimiser $q(x)$ lorsque $f''(x_t) > 0$ :** poser $q'(x) = f'(x_t) + f''(x_t)(x-x_t) = 0$ donne la **mise à jour de Newton** :
  $$x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}$$

<!--en:48fabfc6-->
- **Convergence quadratique près de $x^\star$ :** développer $0 = f'(x^\star)$ autour de $x_t$ au premier ordre avec reste de Lagrange donne la récurrence d'erreur $e_{t+1} = \frac{f'''(\xi_t)}{2f''(x_t)}e_t^2$, élevant l'erreur au carré à chaque pas.

<!--en:5ca578e5-->
::: {.slide title="Convergence quadratique de Newton et divergence à grande distance"}

<!--en:09c20191-->
[Bassin d'attraction]{.kicker}

<!--en:ad81c0e9-->
Près d'un minimiseur vérifiant $f''(x^\star) > 0$, la méthode de Newton double le nombre de décimales exactes à chaque itération, mais loin de $x^\star$, une faible courbure locale rend la parabole presque plate et projette les itérés hors du bassin d'attraction :

<!--en:eb3b5d8a-->
Sur la fonction convexe au sens strict $f(x) = x\arctan x - \tfrac{1}{2}\log(1+x^2)$, où $f'(x)=\arctan x$ et $f''(x)=1/(1+x^2)$, Newton converge depuis $x_0 = 1.3$ mais diverge fortement depuis $x_0 = 1.4$ ($|x_0| \gtrsim 1.39$) à moins que le pas ne soit **amorti**.

<!--en:5b2be2af-->
::: {.slide title="Points anguleux non dérivables et sous-différentiels"}

<!--en:5be85ade-->
[Analyse non lisse]{.kicker}

<!--en:850c7493-->
- **Pentes latérales distinctes :** en $x = 0$, $|x|$ vérifie $f'_-(0) = -1$ et $f'_+(0) = +1$, tandis que $\mathrm{ReLU}(x) = \max(0, x)$ vérifie $f'_-(0) = 0$ et $f'_+(0) = +1$.

<!--en:2ae52d58-->
- **Sous-gradients convexes :** une pente $g$ est un **sous-gradient** d'une fonction convexe $f$ en $x$ si la droite correspondante soutient le graphe par en dessous pour tout $y$ :
  $$f(y) \ge f(x) + g\,(y - x)$$

<!--en:b82f3a28-->
- **Le sous-différentiel $\partial f(x)$ :** en un point anguleux, les pentes des droites d'appui forment l'intervalle $[f'_-(x), f'_+(x)]$, d'où $\partial |x|(0) = [-1, 1]$ et $\partial\,\mathrm{ReLU}(0) = [0, 1]$.

<!--en:090f45e8-->
- **Optimalité convexe :** un point $x^\star$ est un minimum global d'une fonction convexe $f$ si et seulement si $0 \in \partial f(x^\star)$.

<!--en:a573186c-->
::: {.slide title="Lisser ReLU explique l'intervalle du sous-différentiel"}

<!--en:e8c42aee-->
[Pentes limites]{.kicker}

<!--en:ce1f4a5d-->
- **Approximation par softplus resserré :** la fonction lisse $\mathrm{softplus}_\beta(x) = \frac{1}{\beta}\log(1 + e^{\beta x})$ converge uniformément vers $\mathrm{ReLU}(x)$ lorsque $\beta \to \infty$.

<!--en:e90169fc-->
- **Les pentes remplissent $[0, 1]$ près du coude :** sa dérivée est la sigmoïde $\sigma(\beta x)$, qui passe continûment de $0$ à $1$ sur une fenêtre de largeur $O(1/\beta)$ autour de l'origine.

<!--en:f1699632-->
- **Convention des frameworks en $x = 0$ :** exactement au point anguleux $x = 0$, les frameworks renvoient par convention une valeur fixe choisie dans $\partial f(0)$ :

<!--en:d674449a-->
::: {.slide title="Anomalies des sous-gradients composés en virgule flottante"}

<!--en:e757f247-->
[Différentiation automatique aux points anguleux]{.kicker}

<!--en:5b545aba-->
Composer des conventions fixes de sous-gradients à travers un graphe de calcul peut produire un nombre qui n'est pas un sous-gradient valide de la fonction composée :

<!--en:b319c840-->
- **La fonction identité écrite avec deux coudes :** pour $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x) = x$, la vraie dérivée vaut $1$ partout, alors qu'en $x = 0$ l'application mécanique de la dérivation en chaîne avec $\mathrm{ReLU}'(0) = 0$ renvoie $0 + 0 = 0$ :

<!--en:3adad43a-->
**Pourquoi l'entraînement par descente de gradient stochastique (SGD) n'est pas affecté (Bertoin et al., 2021, corrigé dans leur erratum de 2023) :** déclencher cet écart exige qu'une pré-activation tombe exactement sur $0.0$. En arithmétique 32 bits `float32`, faire varier $\mathrm{ReLU}'(0)$ dans $[0, 1]$ ne modifie les gradients que sur quelques mini-lots par million d'un facteur relatif $\sim 10^{-3}$, produisant une exactitude identique à l'entraînement comme en test.

<!--en:4f9b1c6d-->
::: {.slide title="Vérification des acquis : calcul différentiel à une variable"}

<!--en:b6d9a92f-->
[Révision et pratique]{.kicker}

<!--en:8ea0808f-->
Résoudre ces trois questions à l'aide du reste de Taylor, du lemme de descente et de la définition du sous-différentiel :

<!--en:64d55e76-->
1. **Échelle de l'erreur de Taylor :** pour une fonction lisse à dérivée quatrième bornée, par quel facteur l'erreur maximale du polynôme de Taylor cubique $P_3(x)$ sur $|x - x_0| \le h$ diminue-t-elle lorsque $h$ est divisé par $3$ ?

<!--en:db97c316-->
2. **Taux d'apprentissage sûr :** supposons qu'une perte $\ell(w)$ vérifie $|\ell''(w)| \le L = 10$ partout. Quelles tailles de pas $\eta$ garantissent une diminution de $\ell$ d'après le lemme de descente, et quel $\eta$ maximise la baisse garantie en un pas ?

<!--en:d5a5683c-->
3. **Optimalité par sous-gradient :** pour $F(x) = |x| + \frac{1}{2}(x - 1)^2$, utiliser $\partial F(0) = \partial|x|(0) + (0 - 1)$ afin de vérifier si $x = 0$ est le minimiseur global.

<!--en:557b98b6-->
**Réponses :**

<!--en:472ef86f-->
1. D'après le reste de Lagrange, $|R_3(x)| \le \frac{\max|f^{(4)}|}{4!}h^4$ ; diviser $h$ par $3$ réduit donc la borne d'erreur d'un facteur $3^4 = 81$.

<!--en:a747b200-->
2. Tout taux d'apprentissage $0 < \eta < 2/L = 0.2$ garantit une diminution de $\ell$, et $\eta^\star = 1/L = 0.1$ maximise la baisse garantie $\ell'(w)^2 / (2L) = \ell'(w)^2 / 20$.

<!--en:8bc001c2-->
3. En $x = 0$, $\partial F(0) = [-1, 1] - 1 = [-2, 0]$. Comme $0 \in [-2, 0]$, la condition d'optimalité $0 \in \partial F(0)$ est vérifiée et $x = 0$ est l'unique minimiseur global.

<!--en:4f4afb25-->
::: {.slide title="Résumé : boîte à outils du calcul à une variable"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:9554c097-->
| Concept ou théorème | Formulation mathématique | Rôle en apprentissage profond et en optimisation |

<!--en:f7a7c904-->
| **Approximation linéaire** | $f(x+\epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$ | Modèle local de pente ; démontre les règles de somme, produit et composition |

<!--en:c5d14e95-->
| **Softplus et sigmoïde** | $s(x)=\log(1+e^x)$, $s'=\sigma$, $s''=\sigma(1-\sigma) \le \tfrac{1}{4}$ | Contrepartie lisse de $\mathrm{ReLU}$ ; courbure de la perte logistique binaire |

<!--en:4ada72eb-->
| **Théorème des accroissements finis** | $f'(\xi) = \frac{f(b)-f(a)}{b-a}$ pour un certain $\xi \in (a,b)$ | Relie les dérivées ponctuelles à la monotonie sur un intervalle |

<!--en:ee9929c2-->
| **Taylor et reste de Lagrange $R_n$** | $f(x) = \sum_{i=0}^n \frac{f^{(i)}(x_0)}{i!}(x-x_0)^i + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x-x_0)^{n+1}$ | Quantifie l'erreur de troncature en $O(h^{n+1})$ des modèles locaux de degré $n$ |

<!--en:270489d6-->
| **Lemme de descente** | $f(x-\eta f'(x)) \le f(x) - \eta(1 - \frac{L\eta}{2})f'(x)^2$ | Certifie les taux d'apprentissage sûrs $0 < \eta < 2/L$ et le pas optimal $\eta = 1/L$ |

<!--en:1157889c-->
| **Méthode de Newton** | $x_{t+1} = x_t - f'(x_t)/f''(x_t)$, $e_{t+1} \approx \frac{f'''(x^\star)}{2f''(x^\star)}e_t^2$ | Minimise la parabole locale $P_2$ ; convergence locale quadratique |

<!--en:3cde1152-->
| **Sous-différentiel** | $\partial f(x) = \{g : f(y) \ge f(x) + g(y-x)\ \forall y\}$ | Traite les coudes de $\mathrm{ReLU}$ et $\|x\|$ ; minimum global ssi $0 \in \partial f(x)$ |
