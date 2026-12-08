<!--en:81957c7e-->
# Calcul intégral

<!--en:73387004-->
Les chapitres précédents utilisaient des variables aléatoires continues sans demander comment leurs probabilités se calculent. Nous avons décrit une loi normale par sa densité (:numref:`subsec_normal_distribution_and_squared_loss`), écrit une perte en espérance comme une moyenne pondérée par cette densité, et considéré ces deux objets comme acquis. Dans cette section, nous demandons comment additionner une grandeur répartie continûment sur un intervalle.

<!--en:5dd8cefa-->
La loi normale centrée réduite, la familière courbe en cloche, montre pourquoi une sommation continue demande du soin. Une variable aléatoire $Z$ suivant la loi normale centrée réduite a pour densité $p(z)=e^{-z^2/2}/\sqrt{2\pi}$. En $z=0$, la courbe culmine à la hauteur $p(0)\approx 0.40$, mais la probabilité de tomber exactement sur zéro vaut $P(Z=0)=0$, et il en va de même pour tout point isolé. Les intervalles, en revanche, portent une probabilité non nulle : $P(-1\le Z\le 1)\approx 0.68$. Géométriquement, ce nombre est l'aire sous la courbe de $p$ entre $-1$ et $1$, et $1/\sqrt{2\pi}$ est la constante qui rend l'aire totale sous la courbe égale à $1$. D'où vient $\sqrt{2\pi}$, et comment calculons-nous $0.68$ ?

<!--en:e7ee3c58-->
Ces questions dépassent largement le cadre de la courbe en cloche. Toute probabilité et toute perte en espérance relative à une variable continue est une aire de ce type. Entraîner un modèle à travers un échantillonnage aléatoire, comme le font les autoencodeurs variationnels et les méthodes de gradient de politique, exige en outre de dériver une telle aire par rapport à un paramètre du modèle.

<!--en:c8aae28d-->
Notre stratégie est simple : découper l'aire en tranches fines, additionner leurs aires, puis faire tendre l'épaisseur des tranches vers zéro. La limite obtenue est l'intégrale. Le théorème fondamental de l'analyse remplace ensuite cette addition infinie par l'opération inverse de la dérivation, ce qui règle la plupart des intégrales en une seule ligne. Il ne suffit toutefois pas pour la courbe en cloche, dont la constante de normalisation $\sqrt{2\pi}$ impose un détour par la dimension deux. Trois résultats structurent la section : le théorème fondamental de l':eqref:`eq_mdl-ftc`, la formule de changement de variables à plusieurs variables de l':eqref:`eq_mdl-change_var_nd` et l'intégrale gaussienne de l':eqref:`eq_mdl-gaussian-integral`. Si le calcul intégral de première année vous est déjà familier, vous pouvez parcourir rapidement le début jusqu'à la :numref:`subsec_mdl-improper-integrals`. La dérivation d'une intégrale par rapport à un paramètre s'appuie sur l'ensemble de ces outils et fait l'objet d'une section dédiée dans la :numref:`sec_mdl-expectation-gradients`. Nous laissons de côté la théorie de la mesure et l'intégrale de Lebesgue, en renvoyant le lecteur intéressé à la :numref:`sec_mdl-calculus-further-reading`.

<!--en:2211b404-->
## L'intégrale définie

<!--en:af6782fc-->
### Sommes de Riemann

<!--en:967307db-->
Une densité de probabilité donne une probabilité par unité de longueur, si bien que sur un petit intervalle de largeur $\epsilon$ la probabilité vaut approximativement le produit de la densité par la largeur. Sur un intervalle plus long, nous le découpons en tranches fines, multiplions hauteur par largeur sur chaque tranche et additionnons les résultats. Rien dans cette idée n'est propre aux densités : la même recette vaut pour n'importe quelle fonction.

<!--en:0ade4caf-->
Commençons par un cas que nous pouvons traiter entièrement à la main. Prenons $f(x)=x^2$ sur $[0,1]$ et partageons l'intervalle en $N$ tranches de même largeur $\epsilon=1/N$. Sur la $i$-ème tranche $[i/N,(i+1)/N]$, nous approchons l'aire par un rectangle dont la hauteur est la valeur de $f$ à l'extrémité gauche, $(i/N)^2$. En additionnant les $N$ rectangles, nous obtenons

<!--en:93004c0d-->
où l'étape intermédiaire utilise l'identité classique $\sum_{i=0}^{N-1}i^2=(N-1)N(2N-1)/6$. Lorsque $N$ grandit, les sommes de rectangles convergent vers $\tfrac13$ avec un écart à la limite d'environ $\tfrac1{2N}$, soit une erreur du premier ordre par rapport à la largeur de tranche $\epsilon$.

<!--en:2e9ddb04-->
La fonction auxiliaire `left_sum` implémente cette **règle des rectangles à gauche** pour toute fonction $f$ : découper $[a,b]$ en tranches de largeur $\epsilon$ et évaluer $f$ à l'extrémité gauche de chaque tranche, comme l'illustre la :numref:`fig_mdl-riemann`. Nous utiliserons `left_sum` pour toutes les sommes sur grille de cette section, en commençant par une vérification rapide sur $x^2$.

<!--en:e08dedd3-->
Les sommes numériques coïncident avec la formule explicite jusqu'au dernier chiffre affiché.

<!--en:a9584cc3-->
**La définition.** Rien dans cette construction n'impose des largeurs de tranches égales ni le choix de l'extrémité gauche. Plus généralement, une *subdivision* $P:a=x_0<x_1<\cdots<x_N=b$ découpe $[a,b]$ en sous-intervalles, un *point marqué* $\xi_i\in[x_{i-1},x_i]$ choisit un point d'évaluation dans chaque tranche, et le *pas* $\|P\|=\max_i(x_i-x_{i-1})$ mesure la largeur de la tranche la plus large. Une fonction bornée $f$ est **intégrable au sens de Riemann** sur $[a,b]$ s'il existe un unique nombre $I$ vers lequel converge toute somme pointée lorsque le pas tend vers zéro, quel que soit le choix des points marqués :

<!--en:8e16c1b6-->
En bref, l'intégrale définie est la limite commune des sommes par tranches lorsque les tranches deviennent arbitrairement fines. Notre calcul à la main ci-dessus établit $\int_0^1x^2\,dx=\tfrac13$. Toute fonction continue sur $[a,b]$ est intégrable au sens de Riemann, de même que toute fonction bornée ne présentant qu'un nombre fini de discontinuités de première espèce :cite:`Rudin.1976`. Certaines fonctions bornées pathologiques, telles que l'indicatrice des nombres rationnels, n'admettent pas d'intégrale de Riemann ; l'intégrale de Lebesgue (:numref:`sec_mdl-calculus-further-reading`) étend l'intégration à ces fonctions tout en coïncidant avec l'intégrale de Riemann chaque fois que cette dernière existe.

<!--en:4ff489cd-->
Deux propriétés élémentaires découlent directement de la définition et alimenteront les démonstrations qui suivent. Premièrement, l'intégrale est **croissante** : si $f\le g$ partout sur $[a,b]$, alors toute somme pointée de $f$ est inférieure ou égale à la somme pointée correspondante de $g$, et le passage à la limite préserve l'inégalité, d'où $\int_a^b f\,dx\le\int_a^b g\,dx$. Deuxièmement, elle est **additive par rapport aux intervalles** (relation de Chasles) : pour tous $a\le b\le c$, $\int_a^c f\,dx=\int_a^b f\,dx+\int_b^c f\,dx$, car toute subdivision contenant le point $b$ se scinde proprement en une subdivision de $[a,b]$ et une subdivision de $[b,c]$.

<!--en:2bba8b76-->
**L'exemple fil rouge.** Jusqu'à l'intégrale gaussienne, nous suivrons un même exemple concret tout au long de la section :

<!--en:776f4223-->
Nous verrons pourquoi sa valeur est $\tfrac12\log5$ dès que nous aurons établi la règle d'évaluation de l':eqref:`eq_mdl-ftc-eval`. La :numref:`fig_mdl-riemann` représente les rectangles à gauche sous cette courbe pour trois largeurs de tranches.

<!--en:d4d913a1-->
![Rectangles à gauche sous $f(x)=x/(1+x^2)$ sur $[0,2]$ pour des largeurs de tranches $\epsilon=0.5$, $0.2$ et $0.05$. Chaque tranche prend la hauteur de $f$ à son extrémité gauche, et les sommes de rectangles tendent vers l'aire $\tfrac12\log 5$ lorsque $\epsilon\to0$.](../img/mdl-cal-riemann.svg)

<!--en:33d74fb0-->
À quelle vitesse les sommes à gauche convergent-elles vers $\tfrac12\log5$ ? Pour $x^2$ sur $[0,1]$, l'erreur valait $\tfrac1{2N}=\tfrac\epsilon2$. Si une convergence du premier ordre est le cas général, rendre les tranches dix fois plus fines devrait diviser l'erreur par dix. Vérifions-le en affichant l'erreur aux côtés de $0.2\,\epsilon$.

<!--en:2246bccb-->
Chaque fois que $\epsilon$ est divisé par dix, l'erreur est elle aussi divisée par dix, et chaque somme demeure inférieure à la vraie valeur. La constante $0.2$ se trouve être la moitié de $f(2)-f(0)=0.4$. Ce n'est nullement une coïncidence, et nous établirons la formule qui l'explique dès que le théorème fondamental sera en place.

<!--en:20ce65d1-->
### Aire algébrique

<!--en:42f8d280-->
Les rectangles situés sous l'axe horizontal ont une hauteur négative $f(\xi_i)<0$ et entrent dans la somme de Riemann affectés d'un signe moins. L'intégrale mesure donc une aire *algébrique* (signed area) : les régions où $f<0$ contribuent négativement, comme dans $\int_0^1(-1)\,dx=-1$. Par convention, intégrer de droite à gauche change également le signe du résultat, $\int_b^a f\,dx=-\int_a^b f\,dx$. Cette convention garantit que la relation de Chasles reste valable quel que soit l'ordre relatif de $a$, $b$ et $c$. La :numref:`fig_mdl-signed-area` illustre ces deux conventions sur une même courbe.

<!--en:dd655c43-->
![Aire algébrique. Les lobes situés au-dessus de l'axe comptent positivement et le lobe situé au-dessous compte négativement, de sorte que $\int_a^b f$ totalise les régions colorées avec leur signe ; inverser les bornes parcourt la même aire de droite à gauche et change le signe du total.](../img/mdl-cal-signed-area.svg)

<!--en:3e4441c9-->
## Le théorème fondamental

<!--en:8b88b7d2-->
### Le théorème

<!--en:2b543337-->
Additionner des tranches n'a donné $\tfrac13$ pour $x^2$ que parce que $\sum i^2$ possède par chance une forme explicite. Pour notre exemple fil rouge, la somme à gauche vaut $\sum_i\epsilon\cdot i\epsilon/(1+i^2\epsilon^2)$, et aucune identité algébrique ne la simplifie. Il nous faut un moyen d'évaluer des intégrales sans additionner la moindre tranche.

<!--en:cb3d5695-->
L'idée décisive consiste à traiter la borne supérieure comme une variable. Fixons un point de base $a$ et définissons la **fonction d'aire cumulée**

<!--en:e90860c0-->
qui enregistre l'aire algébrique accumulée depuis $a$ jusqu'à $x$. Cette seule fonction encode toutes les intégrales définies de $f$ : par additivité, l'aire sur n'importe quel intervalle $[x_1,x_2]$ est simplement la différence de deux aires cumulées,

<!--en:0cad1a8f-->
comme le montre la :numref:`fig_mdl-area-subtract`. Trouver $F$ résout donc tout le problème.

<!--en:fff7de60-->
![L'aire sous $f$ de $x_1$ à $x_2$ vue comme la différence de deux aires cumulées depuis le point de base $a$ au bord gauche du graphique : $\int_{x_1}^{x_2} f\,dx=\int_a^{x_2} f\,dx-\int_a^{x_1} f\,dx$.](../img/mdl-cal-sub-area.svg)

<!--en:28ae0544-->
Comment $F$ varie-t-elle lorsque nous décalons légèrement $x$ vers la droite ? La :numref:`fig_mdl-ftc-sliver` montre l'aire accumulée jusqu'à $x$ à côté de la fine bande de largeur $\epsilon$ ajoutée en passant à $x+\epsilon$. Cette bande est presque un rectangle de hauteur $f(x)$, si bien que $F(x+\epsilon)-F(x)\approx\epsilon f(x)$. Diviser par $\epsilon$ suggère que $F'(x)=f(x)$.

<!--en:235afbdb-->
![L'aire cumulée $F(x)$ sous $f(y)=y/(1+y^2)$ de $a=0$ à $x=1.2$ (en clair), et la bande ajoutée en passant à $x+\epsilon$ (en foncé). La bande est proche du rectangle en pointillés de hauteur $f(x)$, de sorte que $F(x+\epsilon)-F(x)\approx\epsilon f(x)$.](../img/mdl-cal-ftc-sliver.svg)

<!--en:e11e10e8-->
**Théorème (théorème fondamental de l'analyse).** *Soit $f$ intégrable au sens de Riemann sur $[a,b]$, soit $F(x)=\int_a^x f(y)\,dy$, et supposons $f$ continue en un point $x\in(a,b)$. Alors $F$ est dérivable en $x$ et*

<!--en:168c283b-->
*Autrement dit, la vitesse à laquelle l'aire s'accumule est égale à la hauteur courante de la courbe.*

<!--en:e2549c0c-->
**Démonstration.** Décalons $x$ de $\epsilon>0$ et observons l'aire ajoutée. D'après l':eqref:`eq_mdl-area-fn` et par additivité, la variation se réduit à une unique fine tranche,

<!--en:bd2f9058-->
Soient $m_\epsilon = \inf_{[x,x+\epsilon]} f$ et $M_\epsilon = \sup_{[x,x+\epsilon]} f$ les bornes constantes les plus serrées de $f$ sur cette tranche ; toutes deux sont finies car une fonction intégrable est bornée. Comme $m_\epsilon\le f\le M_\epsilon$ sur tout $[x,x+\epsilon]$, la croissance de l'intégrale encadre l'aire de la tranche entre celles de deux rectangles de largeur $\epsilon$ :

<!--en:54357a0c-->
Divisons maintenant le tout par $\epsilon$. Comme $f$ est continue en $x$, pour tout $\delta>0$, l'intervalle $[x,x+\epsilon]$ tout entier finit par se trouver dans la région où $|f(y)-f(x)|<\delta$. Tant $m_\epsilon$ que $M_\epsilon$ convergent donc vers $f(x)$ lorsque $\epsilon \to 0$, et le théorème des gendarmes impose $\lim_{\epsilon\to 0}\frac{F(x+\epsilon)-F(x)}{\epsilon}=f(x)$. Lorsque $\epsilon<0$, la tranche se situe à gauche de $x$, et les mêmes encadrements restent valables car les deux changements de signe se compensent dans le taux d'accroissement. Cette limite vaut $F'(x)$. $\blacksquare$

<!--en:c0757783-->
Remarquez que la démonstration n'a utilisé que la croissance et l'additivité, les deux propriétés lues directement sur la définition. Le théorème ramène le calcul d'une aire à la recherche d'une **primitive** (antiderivative), une fonction $G$ vérifiant $G'=f$, que nous pouvons souvent lire directement dans la table des dérivées de la :numref:`sec_mdl-derivative_table`. Toute primitive fournit l'intégrale définie grâce à la **règle d'évaluation** : *si $f$ est continue sur $[a,b]$ et si $G'=f$ sur tout $[a,b]$, alors*

<!--en:b85506ac-->
Pourquoi n'importe quelle primitive convient-elle, et pas seulement $F$ ? Parce que $F$ et $G$ ont la même dérivée $f$ sur $(a,b)$, de sorte que leur différence $G-F$ a une dérivée nulle et est nécessairement constante d'après le théorème des accroissements finis (:numref:`sec_mdl-mvt`). Cette constante additive s'élimine dans $G(b)-G(a)=F(b)-F(a)=\int_a^b f\,dx$.

<!--en:8d02e0d5-->
L'hypothèse « sur tout $[a,b]$ » est essentielle. Comme $(-1/x)'=x^{-2}$, appliquer aveuglément la règle donne $\int_{-1}^1x^{-2}\,dx=[-1/x]_{-1}^1=-2$, un résultat négatif pour un intégrande strictement positif. La règle ne s'applique pas ici parce que $G'=f$ est en défaut en $x=0$, où aucune des deux fonctions n'est définie ; en réalité, l'intégrale diverge (:numref:`subsec_mdl-improper-integrals`).

<!--en:7a88cc9f-->
Lue à rebours, chaque formule de dérivation devient une formule d'intégration : $(y^3)'=3y^2$ donne $\int_0^1y^2\,dy=\tfrac13$ sans la moindre tranche, et $(e^t)'=e^t$ donne $\int_0^xe^t\,dt=e^x-1$. Pour notre exemple fil rouge, essayons $G(x)=\tfrac12\log(1+x^2)$. Par la règle de la chaîne, $G'(x)=\tfrac12\cdot\frac{2x}{1+x^2}=\frac{x}{1+x^2}$, d'où

<!--en:dda8efd9-->
ce qui confirme la limite vers laquelle tendaient nos sommes de Riemann.

<!--en:300688aa-->
**L'erreur de la règle des rectangles à gauche.** La règle d'évaluation explique également d'où provenait la constante $0.2$ dans l'erreur de la somme à gauche. Sur la tranche commençant en $x_i$, un développement au premier ordre donne $f(x)\approx f(x_i)+f'(x_i)(x-x_i)$. En intégrant sur $[x_i,x_i+\epsilon]$, on voit que l'aire exacte de la tranche dépasse celle de son rectangle $\epsilon f(x_i)$ d'environ $\tfrac{\epsilon^2}2f'(x_i)$. En sommant ces excédents triangulaires sur toutes les tranches, nous obtenons $\tfrac\epsilon2$ multiplié par une somme à gauche de $f'$, qui approche $\tfrac\epsilon2\int_a^bf'\,dx=\tfrac\epsilon2(f(b)-f(a))$. Au premier ordre en $\epsilon$,

<!--en:31ed91a8-->
Pour $x^2$ sur $[0,1]$, cela donne $-\tfrac\epsilon2=-\tfrac1{2N}$, ce qui correspond au terme d'erreur dominant que nous avions trouvé à la main. Pour notre exemple fil rouge, $f(0)=0$ et $f(2)=0.4$ donnent $-0.2\,\epsilon$. Cette estimation relève de l'analyse numérique plutôt que de l'analyse pure, mais elle rend compte de l'erreur résiduelle dans trois autres expériences de cette section et sert de ligne de base face à laquelle l'échantillonnage aléatoire sera évalué à la :numref:`subsec_mdl-monte-carlo`.

<!--en:d1600935-->
Le théorème fondamental nous dit en réalité davantage que $\int_0^2f=G(2)-G(0)$ : la fonction d'aire cumulée $F(x)$ doit être égale à $G(x)-G(0)$ en tout point $x$. Vérifions-le en calculant $F$ sous forme de somme à gauche cumulée sur $[0,2]$ et en la comparant à $G(x)-G(0)$ en chaque point de la grille. Les deux ne coïncideront pas à la précision machine près, car la somme à gauche sur $[0,x]$ porte le biais $\tfrac\epsilon2\bigl(f(0)-f(x)\bigr)$. Ce biais est maximal là où $f$ atteint son maximum, en $x=1$ où $f(1)=\tfrac12$, si bien que l'écart maximal sur l'intervalle doit valoir $\tfrac\epsilon4$.

<!--en:771398f4-->
Pour chaque largeur de tranche, l'écart maximal vaut $\tfrac\epsilon4$, exactement comme prévu. La somme cumulée suit la primitive sur tout l'intervalle, et pas seulement à l'extrémité droite $x=2$.

<!--en:8e74dd3a-->
### Intégrales impropres

<!--en:6eadbc44-->
Les densités normale, exponentielle et bien d'autres densités de probabilité vivent sur des domaines non bornés, tandis que l':eqref:`eq_mdl-riemann` ne définit l'intégrale que sur un intervalle borné $[a,b]$. Nous prolongeons la définition de la même manière que nous l'avons construite, par passage à la limite. L'**intégrale impropre** (improper integral) sur $[a,\infty)$ est

<!--en:5dc23f38-->
soit l'aire accumulée jusqu'à $b$ à la limite des grands $b$. Si cette limite existe et est finie, l'intégrale *converge* ; sinon, elle *diverge*. Pour intégrer sur toute la droite réelle, nous découpons $\int_{-\infty}^\infty f\,dx$ en un point arbitraire commode en deux intégrales impropres unilatérales, et *toutes deux* doivent converger indépendamment. Une limite symétrique ne suffit pas : $\int_{-b}^b x\,dx=0$ pour tout $b$, alors que $\int_0^\infty x\,dx=\infty$, de sorte que $\int_{-\infty}^\infty
x\,dx$ n'existe pas.

<!--en:9cf0fe3f-->
La loi de puissance $x^{-s}$ (d'exposant $s>0$) constitue le banc d'essai classique pour déterminer si une queue décroît assez vite pour renfermer une aire finie. En appliquant la règle d'évaluation sur $[1,b]$ puis en faisant tendre $b\to\infty$, nous obtenons

<!--en:32554d86-->
(En $s=1$, l'expression prend la forme $0/0$ ; l'intégrale définie vaut $\log b$, qui est la limite de la formule lorsque $s\to 1$ et diverge lorsque $b\to\infty$.) Ainsi, $\int_1^\infty x^{-2}\,dx=1$ tandis que $\int_1^\infty x^{-1}\,dx=\infty$ : la frontière entre aire finie et aire infinie se situe exactement en $s=1$.

<!--en:e894816c-->
Les lois de puissance constituent l'exemple canonique de distributions **à queue lourde** (heavy-tailed) (:numref:`sec_mdl-random_variables`, qui examine également l'effet des queues lourdes sur les moyennes). Pour une densité dont la queue vérifie $p(x)\propto x^{-s}$, la constante de normalisation n'est finie que lorsque $s>1$, et l'espérance, testée en appliquant le même critère à $x\cdot x^{-s}=x^{1-s}$, n'est finie que lorsque $s>2$.

<!--en:f39f6695-->
Le même passage à la limite permet de traiter un intégrande qui explose en une borne : $\int_0^1 f\,dx=\lim_{a\to0^+}\int_a^1 f\,dx$. Pour la loi de puissance $x^{-s}$, la condition s'inverse :

<!--en:702f2a49-->
tandis que l'intégrale diverge pour $s\ge1$. En $s=\tfrac12$, par exemple, $x^{-1/2}$ tend vers l'infini en $0$, mais l'aire sous sa courbe ne vaut que $2$. Au voisinage de l'infini, une loi de puissance doit décroître plus vite que $1/x$ pour renfermer une aire finie ; au voisinage de zéro, elle doit croître plus lentement que $1/x$.

<!--en:b26a8fb9-->
Lorsque nous approchons numériquement une intégrale impropre, deux erreurs distinctes entrent en jeu : nous tronquons le domaine en un $b$ fini, et nous sommons des tranches de largeur finie $\epsilon$. Pour $\int_0^\infty e^{-x}\,dx = 1$, nous pouvons séparer les deux. Ci-dessous, nous affichons l'intégrale partielle exacte $\int_0^b e^{-x}\,dx = 1-e^{-b}$ (issue de la primitive $-e^{-x}$) à côté d'une somme à gauche de pas $\epsilon = 10^{-3}$.

<!--en:c1435161-->
Les intégrales partielles exactes convergent rapidement vers $1$ : l'*erreur de troncature* due à l'arrêt en $b$ vaut $e^{-b}$, déjà inférieure à la sixième décimale dès $b=20$. Les sommes à gauche, en revanche, se stabilisent autour de $1.0005$ plutôt que $1$. Ce résidu est l'*erreur de discrétisation*, à savoir le biais de notre règle à gauche $\tfrac{\epsilon}{2}\bigl(f(0)-f(b)\bigr)\to\tfrac{\epsilon}{2}=0.0005$. À l'ordre dominant, les deux erreurs s'additionnent simplement : augmenter $b$ élimine l'erreur de troncature, tandis que réduire $\epsilon$ élimine l'erreur de discrétisation.

<!--en:4c957a4a-->
### Intégration par parties

<!--en:6b0f29d6-->
Chaque règle de dérivation, relue à travers la règle d'évaluation, fournit une règle d'intégration correspondante. La règle du produit devient l'intégration par parties.

<!--en:27a6f6bf-->
Pour des fonctions continûment dérivables $u$ et $v$ sur $[a,b]$,

<!--en:ad961390-->
où $[\,h(x)\,]_a^b$ abrège $h(b)-h(a)$. La démonstration tient en une ligne : d'après la règle du produit, $uv$ est une primitive de $u'v + uv'$, si bien que l':eqref:`eq_mdl-ftc-eval` donne $\int_a^b (u'v + uv')\,dx = [\,u(x)v(x)\,]_a^b$, et soustraire $\int_a^b u'v\,dx$ des deux membres fournit l':eqref:`eq_mdl-parts`.

<!--en:7e7f1d5d-->
Cette formule transfère une dérivée d'un facteur vers l'autre au prix d'un terme de bord. Elle est avantageuse dès que le nouvel intégrande $u'v$ est plus simple que $uv'$. En choisissant $u(x)=x$ et $v'(x)=e^{-x}$ (donc $u'=1$ et $v=-e^{-x}$), en appliquant l':eqref:`eq_mdl-parts` sur $[0,b]$, puis en faisant tendre $b\to\infty$, nous obtenons

<!--en:818d9f3f-->
Le terme de bord s'annule parce que $x e^{-x}\to 0$ aux deux bornes, ce qui laisse l'intégrale impropre que nous venons de calculer. Cette intégrale est l'espérance de la loi exponentielle (:numref:`sec_mdl-distributions`).

<!--en:7d820ae9-->
Comme les espérances sont des intégrales de produits, une astuce récurrente en probabilités et en apprentissage automatique consiste à transférer une dérivée depuis un facteur difficile à manier vers un facteur maniable. La courbe en cloche illustre cette technique sous sa forme la plus limpide. Considérons le poids gaussien non normalisé $w(z)=e^{-z^2/2}$, qui vérifie $w'(z)=-z\,w(z)$. Soit $g$ continûment dérivable telle que $g(z)w(z)\to0$ lorsque $z\to\pm\infty$, et supposons que les deux intégrales ci-dessous convergent. En intégrant par parties sur $[-a,b]$ puis en faisant tendre $a\to\infty$ et $b\to\infty$ séparément, on obtient

<!--en:49d13c7a-->
Sous le poids en cloche, multiplier par $z$ produit le même effet que dériver $g$. Les deux hypothèses sont vérifiées pour tout polynôme $g$. Prendre $g(z)=z$ donne $\int z^2 w\,dz=\int w\,dz$ : la moyenne de $z^2$ sous le poids en cloche vaut $1$, quelle que soit la constante de normalisation $\int w\,dz$ (nous montrerons dans l':eqref:`eq_mdl-normal-normalizer` qu'elle vaut $\sqrt{2\pi}$). Prendre $g(z)=z^3$ donne $\int z^4 w\,dz=3\int z^2 w\,dz=3\int w\,dz$, de sorte que la moyenne de $z^4$ vaut $3$. Une fois $w$ normalisé en la densité normale centrée réduite $p=w/\sqrt{2\pi}$, cela devient $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$, appelée identité de Stein pour la loi normale centrée réduite. Transférer une dérivée d'un facteur inconnu vers un facteur connu constitue également l'étape clé du score matching (:numref:`sec_mdl-score-matching-diffusion-flow`, :cite:`Hyvarinen.2005`). Dans $\mathbb{R}^d$, la règle correspondante déplace une divergence plutôt qu'une dérivée unidimensionnelle ; la :numref:`sec_mdl-dyn-vector-calculus` introduit la divergence, le laplacien et cette identité à plusieurs variables là où ils interviennent pour la première fois.

<!--en:de0b02a1-->
### Changement de variable

<!--en:abb50eeb-->
Relire la règle de la chaîne à rebours à travers la règle d'évaluation produit la règle de changement de variable. Supposons $u$ continûment dérivable sur $[a,b]$ et $f$ continue sur un intervalle contenant $u([a,b])$, de primitive $G$. Par la règle de la chaîne, $(G\circ u)'(x)=f(u(x))\,u'(x)$, d'où

<!--en:b05fe747-->
Lue de droite à gauche, c'est la **formule de changement de variable**

<!--en:ae4e6292-->
Autrement dit, une intégrale en $y$ peut se réécrire comme une intégrale en $x$ à condition de multiplier l'intégrande par le facteur d'étirement local $du/dx$. Remarquez que $u$ n'a même pas besoin d'être monotone.

<!--en:3389df6d-->
Une unique tranche fine rend ce facteur d'étirement limpide. Découpons $[a,b]$ en tranches de largeur $\epsilon$. L'application $u$ envoie la tranche située en $x$ sur une tranche de largeur approximative $\epsilon\,u'(x)$ en $y=u(x)$, où la courbe a pour hauteur $f(y)=f(u(x))$. Son aire vaut donc $f(u(x))\,u'(x)\,\epsilon$, qui est précisément la quantité sommée par l'intégrale en $x$ (:numref:`fig_mdl-rect-transform`).

<!--en:6d9d886b-->
![Une fine tranche sous le changement de variable $y=u(x)$. À gauche, le côté $x$ (membre de droite de la formule) : une tranche de largeur $\epsilon$ en $x$ et de hauteur $f(u(x))$. À droite, le côté $y$ : son image, de largeur $\epsilon\,u'(x)$ et de même hauteur. Égaler les deux aires exige le facteur $du/dx$.](../img/mdl-cal-rect-trans.svg)

<!--en:f8f236fc-->
En pratique, le changement de variable consiste à repérer la structure $f(u(x))\,u'(x)$ au sein d'un intégrande. Dans $\int_0^1 x\,e^{-x^2}\,dx$, posons $u(x)=x^2$, de sorte que $u'(x)=2x$ : l'intégrande s'écrit $\tfrac12 e^{-u(x)}u'(x)$, et

<!--en:a7c9b2bc-->
Ici, le facteur $x$ a fourni le $u'(x)$ indispensable au changement de variable. Supprimons ce $x$ et il nous reste $\int e^{-x^2}\,dx$, qui n'admet aucune primitive élémentaire et qui est précisément l'intégrale à l'origine de la constante de normalisation $1/\sqrt{2\pi}$ de la courbe en cloche. Pour l'évaluer dans l':eqref:`eq_mdl-gaussian-integral`, nous ferons apparaître le facteur manquant en passant en deux dimensions puis en coordonnées polaires.

<!--en:ba1369f1-->
## Intégrales multiples

<!--en:8734f6e5-->
À partir d'ici, nous citons sans démonstration deux théorèmes classiques tirés de :cite:`Folland.1999` : le théorème de Fubini et la formule de changement de variables à plusieurs dimensions.

<!--en:09f7dd6b-->
### Intégrales doubles et théorème de Fubini

<!--en:ee8a7b57-->
Puisque notre chemin vers $\int e^{-x^2}\,dx$ passe par deux dimensions, étendons d'abord l'intégration des intervalles aux régions du plan. Considérons la surface en cloche bidimensionnelle $f(x,y)=e^{-x^2-y^2}$ au-dessus du carré $[-2,2]^2$, qui délimite un volume au-dessus du plan de base. Nous approchons ce volume exactement comme nous avons approché les aires : nous pavons la base de carrés $\epsilon\times\epsilon$, érigeons sur chaque carré une colonne de hauteur $f$ et sommons les volumes des colonnes (:numref:`fig_mdl-bell-surface`). Pour une fonction $f$ définie sur un rectangle $R=[a,b]\times[c,d]$, la limite de ces sommes de boîtes lorsque $\epsilon\to0$ est l'**intégrale double** (double integral) $\iint_R f(x,y)\,dx\,dy$, c'est-à-dire le volume algébrique situé sous la surface.

<!--en:499ce3ba-->
![La surface en cloche $z=e^{-x^2-y^2}$ au-dessus du carré $[-2,2]^2$. Paver la base de carrés $\epsilon\times\epsilon$ ($\epsilon=0.5$) et placer sur chacun une boîte de hauteur $f$ approche le volume sous la surface ; la colonne de boîtes mise en évidence à $x$ fixé correspond à une somme intérieure dans le théorème de Fubini.](../img/mdl-cal-bell-surface.svg)

<!--en:6d0f838b-->
Comment calculer un tel volume à l'aide de nos outils unidimensionnels ? Toute somme finie peut être totalisée dans l'ordre que nous souhaitons. En indexant les carrés de la grille par $i$ le long de $x$ et par $j$ le long de $y$, nous pouvons sommer les boîtes colonne par colonne (:numref:`fig_mdl-sum-order`) :

<!--en:3a56b328-->
La somme intérieure est l'approximation par rectangles à gauche de $\int_c^d f(a+\epsilon i,y)\,dy$, l'aire de la section transversale de la surface en $x=a+\epsilon i$ (la colonne mise en évidence dans la :numref:`fig_mdl-bell-surface`), et la somme extérieure intègre l'aire de cette tranche le long de $x$.

<!--en:e74d833f-->
![Sommation sur une grille de cellules $\epsilon\times\epsilon$ de coin $(a,c)$, indexées par $i$ selon $x$ et $j$ selon $y$. (1) Sommer chaque colonne, à $i$ fixé, sur $j$. (2) Additionner les totaux des colonnes de gauche à droite. Réordonner une somme finie ne change rien ; ce fait discret sous-tend l'intégration itérée.](../img/mdl-cal-sum-order.svg)

<!--en:30e9bdcd-->
Réordonner une somme finie sur une grille est élémentaire, mais garantir que l'égalité survive au passage à la limite $\epsilon\to0$ requiert un théorème et une hypothèse. Le **théorème de Fubini** énonce que si $f$ est **intégrable en valeur absolue** sur $R$, c'est-à-dire si $\iint_R|f(x,y)|\,dx\,dy<\infty$, alors l'intégrale double est égale à l'une ou l'autre des intégrales itérées :

<!--en:efd8535c-->
En termes géométriques, un volume peut se calculer tranche par tranche dans l'une ou l'autre direction. Lorsque $f\ge0$, la même égalité vaut sans la moindre vérification d'intégrabilité, les trois membres pouvant valoir $+\infty$ (*théorème de Tonelli*). Les densités de probabilité, les pertes quadratiques et les autres intégrandes positifs n'exigent donc aucune vérification ; pour un intégrande de signe variable, en revanche, nous devons d'abord vérifier que $\iint|f|<\infty$. Le théorème de Fubini est à l'œuvre chaque fois que nous marginalisons une variable dans une densité conjointe ou que nous permutons une espérance avec une autre intégrale.

<!--en:aaaf16c2-->
Le cas particulier le plus fréquent est celui d'un intégrande produit $f(x,y)=g(x)h(y)$. Comme $g(x)$ est constante par rapport à $y$, elle sort directement de l'intégrale intérieure, $\int_c^d g(x)h(y)\,dy=g(x)\int_c^d h(y)\,dy$, ce qui laisse

<!--en:94765d32-->
Un intégrande produit s'intègre facteur par facteur. Point crucial, la cloche bidimensionnelle se factorise ainsi, $e^{-x^2-y^2}=e^{-x^2}e^{-y^2}$, et notre calcul de l'intégrale de Gauss ci-dessous repose sur cette observation.

<!--en:662d6769-->
L'hypothèse d'intégrabilité en valeur absolue n'est pas une simple formalité. Considérons $f(x,y)=(x^2-y^2)/(x^2+y^2)^2$ sur $[0,1]^2$. Une dérivation rapide montre que $\partial_y\bigl(y/(x^2+y^2)\bigr)=f(x,y)$, de sorte que la règle d'évaluation donne $\int_0^1 f(x,y)\,dy=\frac1{1+x^2}$ pour $x>0$, puis l'intégration par rapport à $x$ fournit $\int_0^1\frac{dx}{1+x^2}=\arctan 1=\frac\pi4$. Or $f(x,y)=-f(y,x)$, si bien qu'intégrer dans l'ordre inverse donne $-\frac\pi4$. Les deux ordres sont en désaccord parce que $\iint|f|=\infty$ : près de l'origine, $|f|$ croît comme l'inverse du carré de la distance, et son volume total diverge.

<!--en:2242680f-->
Lorsque le domaine $D$ n'est pas un rectangle, $\int_D f(\mathbf x)\,d\mathbf x$ est définie par *prolongement par zéro* : on pose $f$ égale à $0$ hors de $D$ et on intègre sur n'importe quel rectangle contenant $D$.

<!--en:58d9221d-->
### Changement de variables en dimension quelconque

<!--en:5ead0ade-->
Le facteur d'étirement unidimensionnel $du/dx$ se généralise naturellement aux dimensions supérieures, et les applications linéaires montrent déjà la forme qu'il doit prendre. Une application linéaire multiplie toute aire ou tout volume par la valeur absolue de son déterminant (:numref:`sec_mdl-linear-maps`), tandis que le signe du déterminant ne fait que suivre l'orientation. Par exemple, l'application $\boldsymbol\phi(u,v)=(au,bv)$ avec $a,b>0$ a pour déterminant $ab$ et étire le disque unité (d'aire $\pi$) en l'ellipse $x^2/a^2+y^2/b^2\le1$, dont l'aire vaut par conséquent $\pi ab$.

<!--en:5cd0035a-->
Localement, une application non linéaire lisse ressemble à une application linéaire dont la matrice jacobienne fournit l'approximation linéaire ; le facteur d'échelle des volumes varie simplement d'un point à l'autre. Soit $\Omega\subseteq\mathbb{R}^n$ un ouvert et soit $\boldsymbol{\phi}:\Omega\to\mathbb{R}^n$ un **$C^1$-difféomorphisme** sur son image : $\boldsymbol{\phi}$ est continûment dérivable et injective, et sa matrice jacobienne $\mathbf J_{\boldsymbol\phi}$ (la matrice des dérivées partielles de la :numref:`sec_mdl-matrix-calculus`) vérifie $\det\mathbf J_{\boldsymbol\phi}(\mathbf{x})\neq 0$ partout sur $\Omega$. L'injectivité empêche l'application de replier l'espace sur lui-même, et la non-nullité du déterminant l'empêche d'écraser une région sur une dimension inférieure. Sous ces hypothèses, pour toute fonction $f$ intégrable en valeur absolue,

<!--en:584659ed-->
Un cube infinitésimal de volume $d\mathbf x$ en $\mathbf x$ a pour image un parallélépipède infinitésimal de volume $|\det\mathbf J_{\boldsymbol\phi}(\mathbf x)|\,d\mathbf x$ en $\mathbf y=\boldsymbol\phi(\mathbf x)$, et le déterminant jacobien corrige l'intégrande de cette distorsion locale. La :numref:`fig_mdl-cov-jacobian` place côte à côte les représentations en une et en deux dimensions.

<!--en:6c4f198b-->
![À gauche : en dimension un, le changement de variable dilate un segment de longueur $\epsilon$ d'un facteur $u'(x)$. À droite : en deux dimensions, une application linéaire $\boldsymbol\phi$ envoie le carré unité sur un parallélogramme dont l'aire vaut le facteur de volume $|\det\mathbf J_{\boldsymbol\phi}|$.](../img/mdl-cal-cov-jacobian.svg)

<!--en:df3cacee-->
Pourquoi l':eqref:`eq_mdl-change_var_nd` comporte-t-elle la valeur absolue $|\det\mathbf J_{\boldsymbol\phi}|$ plutôt que $\det\mathbf J_{\boldsymbol\phi}$ ? Parce que le membre de gauche intègre sur un ensemble non orienté, et non entre des bornes ordonnées. En dimension un, l'ordre des bornes porte le signe : si $u$ est décroissante, les bornes de l':eqref:`eq_mdl-change_var` sont parcourues à rebours tandis que $u'<0$, de sorte que les deux signes moins se compensent et que nous pouvons de façon équivalente intégrer sur l'intervalle image avec $|u'|$. Les régions de $\mathbb R^n$ n'ayant pas d'ordre naturel, seule cette forme non signée se généralise.

<!--en:040fad8b-->
Lorsque $f$ est une densité de probabilité, l':eqref:`eq_mdl-change_var_nd` indique comment une densité se transforme sous l'effet d'une application inversible lisse ; c'est ainsi qu'un flot normalisant (normalizing flow) calcule la densité de sa sortie (:numref:`sec_mdl-joint-distributions`).

<!--en:b84cc57e-->
### L'intégrale de Gauss

<!--en:5186e4a4-->
La constante de normalisation $1/\sqrt{2\pi}$ de la courbe en cloche provient de l'intégrale unidimensionnelle $\int_{-\infty}^\infty e^{-x^2}\,dx$. Ici, le théorème fondamental ne peut nous fournir d'expression explicite : une primitive existe assurément puisque $e^{-x^2}$ est continue, mais c'est une fonction fondamentalement nouvelle qui ne peut s'écrire à l'aide des fonctions élémentaires. De façon surprenante, l'intégrale sur toute la droite réelle peut tout de même être évaluée explicitement grâce à un détour par la dimension deux. Le raisonnement tient en trois étapes et constitue le calcul le plus élégant de cette section. (Une fois normalisée, la primitive est la **fonction d'erreur** $\operatorname{erf}(x)=\frac2{\sqrt\pi}\int_0^x
e^{-t^2}\,dt$, qui tend vers $1$ lorsque $x\to\infty$ d'après le résultat que nous allons établir ; les bibliothèques standard la fournissent sous le nom `math.erf`.)

<!--en:33d9b2c8-->
**I. Élever au carré et factoriser.** Sur le carré $[-b,b]^2$, la règle du produit de l':eqref:`eq_mdl-fubini-product` donne $\iint_{[-b,b]^2}e^{-x^2-y^2}\,dx\,dy=\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2$. Faire tendre $b\to\infty$ dans les deux membres fournit

<!--en:bc724c0e-->
Le carré de notre intégrale unidimensionnelle est simplement le volume sous la cloche bidimensionnelle, et cette surface est invariante par rotation autour de l'origine.

<!--en:fcdfe0e2-->
**II. Coordonnées polaires.** La symétrie de rotation invite à passer en coordonnées polaires, $\boldsymbol{\phi}(r,\theta)=(r\cos\theta, r\sin\theta)$, sur l'ouvert $\Omega=(0,\infty)\times(0,2\pi)$, où l'application est injective. Son déterminant jacobien vaut

<!--en:e5f62053-->
Géométriquement, une cellule polaire de côté radial $dr$ et de longueur d'arc $r\,d\theta$ possède une aire approximative $r\,dr\,d\theta$ (:numref:`fig_mdl-polar-cell`), traduisant le fait que les cellules plus éloignées de l'origine sont plus larges. Point crucial, ce facteur $r$ fournit précisément le facteur $x$ qui manquait par rapport à notre exemple de changement de variable $\int_0^1 x\,e^{-x^2}\,dx$.

<!--en:6f513685-->
![Une grille polaire dont une cellule est grisée : un côté radial $dr$ et un côté d'arc $r\,d\theta$, donnant une aire d'environ $r\,dr\,d\theta$. Passer en coordonnées polaires multiplie l'intégrande par $|\det\mathbf J_{\boldsymbol\phi}|=r$.](../img/mdl-cal-polar-cell.svg)

<!--en:22ad8e1d-->
**III. Intégrer.** En appliquant l':eqref:`eq_mdl-change_var_nd` et en utilisant la primitive $-\tfrac12 e^{-r^2}$ de $r e^{-r^2}$, nous obtenons

<!--en:5952535a-->
Prendre la racine carrée positive de l':eqref:`eq_mdl-gauss-square` donne

<!--en:d9296166-->
Ainsi, l'aire totale sous $e^{-x^2}$ vaut $\sqrt\pi\approx 1.7725$.

<!--en:678379d4-->
Trois précisions techniques rendent cet argument entièrement rigoureux. Premièrement, comme l'intégrande est positif, les intégrales sur des carrés croissants et sur des disques croissants convergent vers la même limite : tout disque est contenu dans un carré et tout carré dans un disque, de sorte que la forme du domaine croissant n'a aucune incidence. Deuxièmement, l'application polaire omet la demi-droite positive $\theta=0$, qui est d'aire nulle et ne contribue en rien à l'intégrale. Troisièmement, nous appliquons le changement de variables sur les rectangles bornés $(0,b)\times(0,2\pi)$, où l'intégrande est borné et continu, avant de faire tendre $b\to\infty$.

<!--en:f5bd54cd-->
La constante de normalisation de la loi normale centrée réduite découle alors d'un simple changement de variable. En posant $z=\sqrt2\,x$ dans l':eqref:`eq_mdl-change_var`, nous obtenons

<!--en:5177a623-->
Diviser la cloche $e^{-z^2/2}$ par $\sqrt{2\pi}\approx 2.5066$ ramène son aire totale à $1$ : c'est de là que vient la constante figurant dans la densité de la loi normale centrée réduite.

<!--en:f6e8e65f-->
Vérifions numériquement l'étape I : les carrés croissants $[-b,b]^2$ épuisent-ils réellement le plan en convergeant vers $\pi$ ? Le code ci-dessous calcule la somme sur grille bidimensionnelle sur $[-b,b]^2$ avec $\epsilon=0.01$, à côté du volume exact sur le carré $\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2=\pi\operatorname{erf}(b)^2$ et de la valeur limite $\pi$.

<!--en:a54b9382-->
Les sommes sur grille suivent de près $\pi\operatorname{erf}(b)^2$ et grimpent jusqu'à $\pi$ ; dès $b=3$, le volume laissé hors du carré n'est plus que d'environ $10^{-4}$. La concordance à quatre décimales ou davantage pour $\epsilon=0.01$ s'explique simplement : pour un intégrande pair sur un intervalle symétrique, le biais au premier ordre de la règle à gauche $\tfrac\epsilon2\bigl(f(-b)-f(b)\bigr)$ s'annule identiquement.

<!--en:62dbbb81-->
Nous pouvons désormais calculer également la probabilité $P(-1\le Z\le1)\approx0.68$ sous la loi normale centrée réduite. Le changement de variable $z=\sqrt2\,t$ transforme l'aire sous $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ en fonction d'erreur :

<!--en:90ddfaba-->
Les deux questions que nous avions posées au sujet de la courbe en cloche ont maintenant trouvé leur réponse, et le paradoxe apparent voulant que $p(0)\approx 0.40$ alors que $P(Z=0)=0$ disparaît : une densité mesure une probabilité par unité de longueur, et un point isolé est un intervalle de longueur nulle.

<!--en:2db71535-->
Une question soulevée en ouverture demeure ouverte. Entraîner un modèle à travers un échantillonnage aléatoire exige de savoir comment une aire de ce type varie lorsqu'un paramètre de la densité se déplace, et pour cela nous devons dériver une intégrale.

<!--en:30ac03ff-->
## Résumé

<!--en:c5d3a035-->
L'intégrale définie est la limite de sommes de fines tranches et mesure l'aire algébrique sous une courbe. Le théorème fondamental de l'analyse remplace cette limite par la recherche d'une primitive : comme la fonction d'aire cumulée vérifie $F'=f$, toute primitive $G$ donne $\int_a^b f\,dx=G(b)-G(a)$. L'intégration par parties et le changement de variable sont les règles du produit et de la chaîne lues à rebours. En plusieurs dimensions, le théorème de Fubini ramène les intégrales de volume à des intégrales unidimensionnelles itérées, et le facteur d'étirement du changement de variables devient $|\det\mathbf J_{\boldsymbol\phi}|$, la distorsion locale des volumes ; combiné aux coordonnées polaires, cela fournit $\int_{-\infty}^\infty e^{-x^2}\,dx=\sqrt\pi$ ainsi que la constante de normalisation $\sqrt{2\pi}$ de la loi normale centrée réduite.

<!--en:2294243a-->
## Exercices

<!--en:70d37b4c-->
1. **Activations vues comme aires cumulées.** Soit $H$ la fonction échelon unité, définie par $H(t)=1$ pour $t>0$ et $H(t)=0$ pour $t\le 0$. Soient $\phi(t)=e^{-t^2/2}/\sqrt{2\pi}$ la densité gaussienne centrée réduite et $\Phi(x)=\int_{-\infty}^x \phi(t)\,dt$ sa fonction de répartition.
    1. Montrez que $\int_{-\infty}^{x} H(t)\,dt=\mathrm{ReLU}(x)$. Quelle hypothèse du théorème fondamental de l':eqref:`eq_mdl-ftc` est mise en défaut en $x=0$ ? Quelles sont les dérivées à gauche et à droite de l'intégrale en ce point ?
    1. Écrivez $\Phi(x)=\Phi(0)+\int_0^x \phi(t)\,dt$ pour en déduire que $\Phi'=\phi$. Effectuez ensuite le changement de variable $t=\sqrt2\,s$ pour montrer que $\Phi(x)=\tfrac12\bigl(1+\operatorname{erf}(x/\sqrt2)\bigr)$.
    1. L'activation GELU de la :numref:`sec_mlp` vaut $x\Phi(x)$. Établissez l'expression de sa dérivée, déterminez les points où cette dérivée atteint son maximum et son minimum, et évaluez-la en ces points avec `math.erf`. Dans quel intervalle la pente de GELU se situe-t-elle, et comment cet intervalle se compare-t-il aux pentes $0$ et $1$ de ReLU ?
   :exlabel:`ex_mdl-integral-calculus-activation-areas`

<!--en:06b2d838-->
1. **Queues lourdes.** La *densité de Pareto* d'indice de queue $\alpha>0$ est $p(x)=\alpha x^{-\alpha-1}$ pour $x\ge 1$ et $p(x)=0$ sinon. La *densité de Cauchy* est $p(x)=\tfrac{1}{\pi(1+x^2)}$ sur $\mathbb R$.
    1. Montrez que la densité de Pareto est normalisée pour tout $\alpha>0$. Pour quelles valeurs de $\alpha$ les moments $\mathbb{E}[X]$ et $\mathbb{E}[X^2]$ sont-ils finis ? Calculez $\mathbb{E}[X]$ lorsqu'elle est finie.
    1. Montrez que la densité de Cauchy est normalisée, en utilisant la primitive $\arctan x$ de $\tfrac{1}{1+x^2}$.
    1. Montrez que $\int_{-b}^{b} x\,p(x)\,dx=0$ pour la densité de Cauchy et pour tout $b>0$. Pourquoi la densité de Cauchy ne possède-t-elle néanmoins pas d'espérance au sens de la définition de $\int_{-\infty}^{\infty}$ qui suit l':eqref:`eq_mdl-improper` ? À quelle vitesse $\int_0^b x\,p(x)\,dx$ croît-elle avec $b$ ?
   :exlabel:`ex_mdl-integral-calculus-heavy-tails`

<!--en:2abfc861-->
1. **Fonction Gamma par parties.** La *fonction Gamma* est $\Gamma(t)=\int_0^\infty u^{t-1}e^{-u}\,du$. Pour $t<1$, l'intégrande n'est pas borné en $u=0$, et l'intégrale au voisinage de $0$ est définie par une limite, $\int_0^1=\lim_{a\to 0^+}\int_a^1$, comme à la :numref:`subsec_mdl-improper-integrals`.
    1. Pour quelles valeurs de $t$ l'intégrale converge-t-elle en $u=0$ ? Comparez cette condition au critère relatif à $\int_0^1x^{-s}\,dx$ de la :numref:`subsec_mdl-improper-integrals`.
    1. Intégrez par parties selon l':eqref:`eq_mdl-parts` pour un $t>0$ quelconque afin de montrer que $\Gamma(t+1)=t\,\Gamma(t)$, et déduisez-en que $\Gamma(n+1)=n!$ pour tout entier $n\ge 0$. Où l'argument utilise-t-il l'hypothèse $t>0$ ? Utilisez ce résultat pour calculer la variance de la densité exponentielle $e^{-u}$ sur $u\ge 0$, dont l'espérance a été calculée à la :numref:`subsec_mdl-integration-by-parts`.
    1. Posez $u=x^2$ et utilisez l'intégrale de Gauss de l':eqref:`eq_mdl-gaussian-integral` pour évaluer $\Gamma(\tfrac12)$.
    1. La règle du produit de l':eqref:`eq_mdl-fubini-product`, appliquée $d$ fois, donne $\int_{\mathbb R^d}e^{-\|\mathbf x\|^2}\,d\mathbf x=\pi^{d/2}$. Sous forme polaire, la même intégrale s'écrit $S_{d-1}\int_0^\infty r^{d-1}e^{-r^2}\,dr$, où $S_{d-1}$ désigne l'aire de la sphère unité dans $\mathbb R^d$. Montrez que l'intégrale radiale vaut $\tfrac12\Gamma(d/2)$ et déduisez-en $S_{d-1}=2\pi^{d/2}/\Gamma(d/2)$. Intégrez $S_{d-1}r^{d-1}$ sur $r\in[0,1]$ pour montrer que la boule unité a pour volume $V_d=\pi^{d/2}/\Gamma(d/2+1)$. Évaluez $V_d$ pour $d\in\{1,2,3,5,10,20\}$ et expliquez pourquoi $V_d\to0$. Une grille des points milieux comportant trois points par axe sur le cube $[-1,1]^{10}$ compte $3^{10}$ points ; quelle fraction d'entre eux se trouve à l'intérieur de la boule unité, et qu'est-ce que cela révèle sur les grilles en grande dimension ?
   :exlabel:`ex_mdl-integral-calculus-gamma-function`

<!--en:f960e2d3-->
1. **Permuter l'ordre d'intégration.** Le théorème de Fubini de l':eqref:`eq_mdl-fubini`, combiné au prolongement par zéro pour les domaines qui ne sont pas des rectangles, permet de choisir l'ordre d'intégration.
    1. L'intégrale intérieure de $\int_0^1\bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ n'admet pas de primitive élémentaire. Esquissez le domaine triangulaire d'intégration, inversez l'ordre d'intégration et évaluez l'intégrale sous forme explicite.
    1. Soit $X\ge 0$ une variable aléatoire de densité $p$. Écrivez $x=\int_0^x dt$ à l'intérieur de $\mathbb{E}[X]=\int_0^\infty x\,p(x)\,dx$ et permutez les deux intégrales pour montrer que $\mathbb{E}[X]=\int_0^\infty P(X>t)\,dt$. Pourquoi cette permutation reste-t-elle valide même lorsque $\mathbb{E}[X]=\infty$ ? Vérifiez la formule sur la densité $\lambda e^{-\lambda x}$ pour $x\ge 0$.
   :exlabel:`ex_mdl-integral-calculus-order-of-integration`

<!--en:b46b3b27-->
1. **Constantes de normalisation et moments gaussiens.** Le cours normalise la loi normale centrée réduite et calcule ses moments à l'aide de l'identité de Stein de l':eqref:`eq_mdl-stein-1d` pour le poids en cloche. Soit $p(x)=\tfrac{1}{\sqrt{2\pi\sigma^2}}\exp\bigl(-\tfrac{(x-\mu)^2}{2\sigma^2}\bigr)$ avec $\sigma>0$.
    1. Posez $x=\mu+\sigma z$ et utilisez l':eqref:`eq_mdl-normal-normalizer` pour montrer que $p$ est normalisée. Quels sont les paramètres $\mu$ et $\sigma^2$ de la densité $\tfrac{1}{\sqrt\pi}e^{-x^2}$ ?
    1. Soit $X$ de densité $p$, et soit $g$ continûment dérivable telle que $g(x)\,p(x)\to 0$ lorsque $x\to\pm\infty$. Utilisez $p'(x)=-\tfrac{x-\mu}{\sigma^2}\,p(x)$ et une intégration par parties pour montrer que

       $$\mathbb{E}\bigl[(X-\mu)\,g(X)\bigr]=\sigma^2\,\mathbb{E}\bigl[g'(X)\bigr].$$

       Déduisez-en que $\mathbb{E}[(X-\mu)^2]=\sigma^2$ et $\mathbb{E}[(X-\mu)^4]=3\sigma^4$.
    1. Soit $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ une matrice de covariance $d\times d$ avec $\mathbf L$ inversible. Utilisez le changement de variables $\mathbf x=\mathbf L\mathbf z$ dans l':eqref:`eq_mdl-change_var_nd` ainsi que la règle du produit de l':eqref:`eq_mdl-fubini-product` pour montrer que

       $$\int_{\mathbb R^d}\exp\bigl(-\tfrac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x\bigr)\,d\mathbf x=(2\pi)^{d/2}\,(\det\boldsymbol\Sigma)^{1/2}.$$
   :exlabel:`ex_mdl-integral-calculus-gaussian-normalizers`

<!--en:f9848e28-->
[Discussions](https://d2l.discourse.group/t/414)

<!--en:ef7207b9-->
[Discussions](https://d2l.discourse.group/t/1092)

<!--en:575bcd2a-->
[Discussions](https://d2l.discourse.group/t/1093)

<!--en:575bcd2a-2-->
[Discussions](https://d2l.discourse.group/t/1093)

<!--en:27621000-->
Calcul intégral<br>**sommes de Riemann · théorème fondamental · intégrales impropres · intégration par parties et changement de variable · théorème de Fubini · déterminants jacobiens · intégrale gaussienne**

<!--en:edca331b-->
::: {.slide title="Pourquoi les probabilités continues exigent l'intégration"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:48151c5e-->
- **Le paradoxe de la loi normale centrée réduite :** pour $Z \sim \mathcal{N}(0, 1)$, la hauteur de la densité culmine à $p(0) \approx 0.40$, mais la probabilité d'un point isolé vaut $P(Z = 0) = 0$ ; seuls les intervalles portent une aire strictement positive ($P(-1 \le Z \le 1) = \int_{-1}^1 p(z)\,dz \approx 0.683$).

<!--en:75e695cd-->
- **Deux questions fondatrices :** comment évaluer des intégrales définies à l'aide de primitives, et pourquoi $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi}$ ?

<!--en:36944eab-->
::: {.slide title="Sommes de Riemann : découper l'aire en fins rectangles"}

<!--en:7bf231b4-->
[L'intégrale définie]{.kicker}

<!--en:8ff882e6-->
- **Rectangles à gauche pour $f(x) = x^2$ sur $[0, 1]$ :** découper $[0, 1]$ en $N$ tranches de largeur $\epsilon = 1/N$ donne la somme explicite exacte :
  $$\sum_{i=0}^{N-1} \frac{1}{N}\left(\frac{i}{N}\right)^2 = \frac{1}{3} - \frac{1}{2N} + \frac{1}{6N^2}$$
  qui converge vers $\tfrac{1}{3}$ avec une erreur du premier ordre $\approx \tfrac{1}{2N} = \tfrac{\epsilon}{2}$.

<!--en:caa36b8e-->
- **Intégrale de Riemann générale :** une fonction bornée $f$ est **intégrable au sens de Riemann** sur $[a, b]$ si toute somme de Riemann pointée $\sum_{i=1}^N f(\xi_i)(x_i - x_{i-1})$ converge vers la même limite $\int_a^b f(x)\,dx$ lorsque la largeur maximale des tranches $\|P\| \to 0$.

<!--en:dfb5bd3a-->
::: {.slide title="Erreur de discrétisation du premier ordre des sommes à gauche"}

<!--en:2659a6a2-->
[Vitesse de convergence]{.kicker}

<!--en:fcb33cec-->
Sur l'intégrale fil rouge $\int_0^2 \frac{x}{1 + x^2}\,dx = \tfrac{1}{2}\log 5 \approx 0.804719$, diviser par dix la largeur de tranche $\epsilon$ divise également par dix l'erreur de la somme à gauche :

<!--en:f234c9c0-->
**Pourquoi l'erreur vaut $\tfrac{\epsilon}{2}(f(a) - f(b)) = -0.2\epsilon$ :** additionner l'excès triangulaire $\tfrac{\epsilon^2}{2}f'(x_i)$ au-dessus de chaque rectangle à gauche donne $\tfrac{\epsilon}{2}\int_a^b f'(x)\,dx = \tfrac{\epsilon}{2}(f(b) - f(a))$.

<!--en:3780589b-->
::: {.slide title="Aire algébrique et croissance de l'intégrale"}

<!--en:0f14c9c2-->
[Propriétés de l'intégrale]{.kicker}

<!--en:ee3352e6-->
- **Aire algébrique au-dessus et au-dessous de l'axe :** les lobes situés sous l'axe horizontal ($f(\xi_i) < 0$) entrent dans les sommes de Riemann avec une hauteur négative et se retranchent de l'aire totale.

<!--en:e11b39e4-->
- **Bornes orientées :** intégrer de droite à gauche change le signe des largeurs de tranches, de sorte que $\int_b^a f(x)\,dx = -\int_a^b f(x)\,dx$.

<!--en:ec2341a2-->
- **Croissance :** si $f(x) \le g(x)$ partout sur $[a, b]$, toute somme pointée de $f$ est majorée par celle de $g$, d'où $\int_a^b f(x)\,dx \le \int_a^b g(x)\,dx$.

<!--en:c52ad75a-->
::: {.slide title="Relation de Chasles et fonction d'aire cumulée"}

<!--en:a70c85ab-->
[Aire accumulée]{.kicker}

<!--en:af432810-->
- **Additivité sur les sous-intervalles :** toute subdivision contenant $b \in [a, c]$ se scinde en subdivisions de $[a, b]$ et $[b, c]$, ce qui donne $\int_a^c f\,dx = \int_a^b f\,dx + \int_b^c f\,dx$.

<!--en:d359362d-->
- **La fonction d'aire cumulée $F(x)$ :** fixer un point de base $a$ et traiter la borne supérieure $x$ comme une variable :
  $$F(x) = \int_a^x f(y)\,dy$$

<!--en:64049371-->
- **Toute intégrale est un accroissement de $F$ :** par additivité, l'aire sur $[x_1, x_2]$ vaut simplement $\int_{x_1}^{x_2} f(x)\,dx = F(x_2) - F(x_1)$.

<!--en:43974c66-->
::: {.slide title="Le théorème fondamental de l'analyse"}

<!--en:9cf82324-->
[Taux d'accumulation de l'aire]{.kicker}

<!--en:c5b466c7-->
- **Théorème (partie 1) :** soit $f$ intégrable au sens de Riemann sur $[a, b]$ et posons $F(x) = \int_a^x f(y)\,dy$. En tout point intérieur $x \in (a, b)$ où $f$ est continue, $F$ est dérivable et
  $$\frac{dF}{dx}(x) = f(x)$$

<!--en:cce2750c-->
- **Démonstration par encadrement via croissance et additivité :** déplacer $x \mapsto x+\epsilon$ ($\epsilon > 0$) ajoute une fine bande $F(x+\epsilon) - F(x) = \int_x^{x+\epsilon} f(y)\,dy$. En posant $m_\epsilon = \inf_{[x, x+\epsilon]} f$ et $M_\epsilon = \sup_{[x, x+\epsilon]} f$, la croissance encadre cette bande entre deux rectangles :
  $$m_\epsilon \le \frac{F(x+\epsilon) - F(x)}{\epsilon} \le M_\epsilon$$
  Par continuité de $f$ en $x$, $m_\epsilon, M_\epsilon \to f(x)$ lorsque $\epsilon \to 0$.

<!--en:26aad0cf-->
::: {.slide title="Règle d'évaluation et pièges liés aux primitives"}

<!--en:08418c91-->
[Calculer des intégrales]{.kicker}

<!--en:a4e99498-->
- **Règle d'évaluation (partie 2) :** si $f$ est continue sur $[a, b]$ et si $G'(x) = f(x)$ pour **tout** $x \in [a, b]$, alors $\int_a^b f(x)\,dx = G(b) - G(a)$.

<!--en:da638df0-->
- **Exemple fil rouge :** $\int_0^2 \frac{x}{1+x^2}\,dx = [\tfrac{1}{2}\log(1+x^2)]_0^2 = \tfrac{1}{2}\log 5$.

<!--en:8afaec73-->
- **Piège de la primitive singulière :** écrire $\int_{-1}^1 x^{-2}\,dx = [-1/x]_{-1}^1 = -2$ est faux car $-1/x$ diverge en $x = 0 \in [-1, 1]$.

<!--en:fbd21dda-->
::: {.slide title="Vérifier la fonction d'aire cumulée sur [0, 2]"}

<!--en:2997b726-->
[Vérification numérique]{.kicker}

<!--en:8f470d3b-->
Comparer la somme à gauche cumulée $F(x) = \int_0^x \frac{y}{1+y^2}\,dy$ à $G(x) - G(0) = \tfrac{1}{2}\log(1+x^2)$ sur toute la grille $[0, 2]$ confirme que l'écart maximal se situe en $x = 1$ (où $f(1) = \tfrac{1}{2}$ atteint son pic) et vaut $\tfrac{\epsilon}{2}f(1) = \tfrac{\epsilon}{4}$ :

<!--en:df5925d0-->
::: {.slide title="Intégrales impropres et lois de puissance à queue lourde"}

<!--en:7306033f-->
[Domaines non bornés et explosions]{.kicker}

<!--en:5b390940-->
- **Seuils de convergence des lois de puissance :**
  - la queue non bornée $\int_1^\infty x^{-s}\,dx = \frac{1}{s-1}$ converge ssi $s > 1$.
  - l'explosion à la borne $\int_0^1 x^{-s}\,dx = \frac{1}{1-s}$ converge ssi $s < 1$.

<!--en:103ddd8a-->
- **Existence des moments à queue lourde ($p(x) \propto x^{-s}$) :** normalisable pour $s > 1$, espérance finie pour $s > 2$ et variance finie pour $s > 3$.

<!--en:b3cacb68-->
::: {.slide title="Erreur de troncature et erreur de discrétisation"}

<!--en:524a4b8f-->
[Écueil de quadrature numérique]{.kicker}

<!--en:554f5dda-->
Approcher une intégrale impropre $\int_0^\infty e^{-x}\,dx = 1$ sur une grille finie $[0, b]$ avec un pas $\epsilon = 10^{-3}$ introduit deux erreurs indépendantes, à savoir l'**erreur de troncature** du domaine $e^{-b}$ et l'**erreur de discrétisation** des tranches $\tfrac{\epsilon}{2} = 0.0005$ :

<!--en:ef5683e2-->
Augmenter la borne de coupure $b$ de $1$ à $20$ fait chuter l'erreur de troncature $e^{-b}$ sous $10^{-8}$, mais la somme à gauche plafonne à $1.000500$ : faire tendre $b \to \infty$ ne réduit jamais le biais de discrétisation $\tfrac{\epsilon}{2}(f(0) - 0) = 0.0005$.

<!--en:47fefa9b-->
::: {.slide title="Intégration par parties et identité de Stein"}

<!--en:56883621-->
[Inverser la règle du produit]{.kicker}

<!--en:34809084-->
- **Intégration par parties :** $\int_a^b u(x)v'(x)\,dx = [u(x)v(x)]_a^b - \int_a^b u'(x)v(x)\,dx$.

<!--en:35b43f13-->
- **Identité de Stein pour $w(z) = e^{-z^2/2}$ ($w' = -zw$) :** intégrer $g'(z)w(z)$ par parties donne $\mathbb{E}[Z\,g(Z)] = \mathbb{E}[g'(Z)]$ pour $Z \sim \mathcal{N}(0, 1)$, fournissant $\mathbb{E}[Z^2] = 1$ et $\mathbb{E}[Z^4] = 3$ sans calcul de primitives.

<!--en:404c679e-->
::: {.slide title="Changement de variable en 1D"}

<!--en:4d85c067-->
[Inverser la règle de la chaîne]{.kicker}

<!--en:93faff63-->
- **Règle de la chaîne lue à rebours :** si $G' = f$, alors $(G \circ u)'(x) = f(u(x))\,u'(x)$, de sorte que la règle d'évaluation donne la **formule de changement de variable en 1D** :
  $$\int_{u(a)}^{u(b)} f(y)\,dy = \int_a^b f(u(x))\,\frac{du}{dx}\,dx$$

<!--en:e4d8fa37-->
- **Facteur géométrique d'étirement $du/dx$ :** une tranche de largeur $\epsilon$ en $x$ a pour image en $y = u(x)$ une tranche de largeur $\Delta y \approx u'(x)\epsilon$ et de hauteur $f(u(x))$.

<!--en:d3a0c459-->
- **Exemple résolu :** dans $\int_0^1 x e^{-x^2}\,dx$, poser $y = u(x) = x^2$ ($dy = 2x\,dx$) fournit le facteur dérivé $u'(x)$ et donne $\tfrac{1}{2}\int_0^1 e^{-y}\,dy = \tfrac{1 - e^{-1}}{2} \approx 0.316$.

<!--en:727073f3-->
::: {.slide title="Intégrales doubles et volume sous une surface"}

<!--en:63c272e7-->
[Intégrales multiples]{.kicker}

<!--en:8a433bfe-->
- **Des intervalles aux rectangles $R = [a, b] \times [c, d]$ :** paver le plan de base de carrés $\epsilon \times \epsilon$ d'aire $\epsilon^2$, ériger sur chaque cellule une colonne verticale de hauteur $f(x_i, y_j)$ et passer à la limite lorsque $\epsilon \to 0$ :
  $$\iint_R f(x, y)\,dx\,dy = \lim_{\epsilon \to 0} \sum_{i, j} \epsilon^2 f(x_i, y_j)$$

<!--en:0f081fb1-->
- **Volume algébrique :** tout comme en 1D, les régions où $f(x, y) > 0$ apportent un volume positif et celles où $f(x, y) < 0$ apportent un volume négatif.

<!--en:b1b7e542-->
- **Cloche gaussienne 2D :** la surface $z = e^{-x^2 - y^2}$ sur $[-2, 2]^2$ présente une symétrie de rotation et se factorise en $e^{-x^2}e^{-y^2}$.

<!--en:08014634-->
::: {.slide title="Théorème de Fubini et factorisation des intégrales produits"}

<!--en:a29e0d06-->
[Intégration itérée]{.kicker}

<!--en:e2809f9b-->
- **Théorème de Fubini :** si $f$ est **intégrable en valeur absolue** sur $R$ ($\iint_R |f| < \infty$), ou si $f \ge 0$ partout (**théorème de Tonelli**), on peut calculer l'intégrale double par tranches dans l'un ou l'autre ordre :
  $$\iint_R f(x,y)\,dx\,dy = \int_a^b\!\left(\int_c^d f(x,y)\,dy\right)dx$$

<!--en:c53c604c-->
- **Séparation complète des intégrandes produits :** lorsque $f(x, y) = g(x)h(y)$, le facteur extérieur sort de l'intégrale intérieure, si bien que $\iint_R g(x)h(y)\,dx\,dy = \bigl(\int_a^b g\,dx\bigr)\bigl(\int_c^d h\,dy\bigr)$.

<!--en:b9a1eaee-->
- **Importance de $\iint |f| < \infty$ :** pour $f(x,y) = \frac{x^2-y^2}{(x^2+y^2)^2}$ sur $[0,1]^2$, $\iint |f| = \infty$ et les deux ordres d'intégration diffèrent ($+\frac{\pi}{4}$ contre $-\frac{\pi}{4}$).

<!--en:26d649a0-->
::: {.slide title="Changement de variables multiple et déterminant jacobien"}

<!--en:665ad500-->
[Distorsion des volumes dans R^n]{.kicker}

<!--en:a3a7cdc0-->
- **De l'étirement 1D $|u'(x)|$ au facteur de volume $n$-D $|\det \mathbf{J}_{\boldsymbol{\phi}}|$ :** soit $\boldsymbol{\phi} : \Omega \to \mathbb{R}^n$ un $C^1$-difféomorphisme (continûment dérivable, injectif, avec $\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x}) \ne 0$ partout sur l'ouvert $\Omega$).

<!--en:d4ebffcd-->
- **Théorème de changement de variables :** pour toute fonction $f$ intégrable en valeur absolue,
  $$\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\,\bigl|\det \mathbf{J}_{\boldsymbol{\phi}}\bigr|\,d\mathbf{x}$$

<!--en:b8bcabae-->
- **Sens géométrique :** localement, $\boldsymbol{\phi}$ agit comme sa matrice jacobienne $\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})$, envoyant un cube infinitésimal de volume $d\mathbf{x}$ sur un parallélépipède de volume $|\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|\,d\mathbf{x}$.

<!--en:47376c4d-->
::: {.slide title="Transformation des densités dans les flots normalisants"}

<!--en:4eaa37a6-->
[Modèles génératifs profonds]{.kicker}

<!--en:7015dbbc-->
- **Conservation de la masse de probabilité ($\mathbf{Y} = \boldsymbol{\phi}(\mathbf{X})$) :** $P(\mathbf{Y} \in \boldsymbol{\phi}(\Omega)) = P(\mathbf{X} \in \Omega)$ impose $p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x}))\,|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})| = p_{\mathbf{X}}(\mathbf{x})$.

<!--en:9f20ada0-->
- **Formule exacte de log-vraisemblance :** $\log p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x})) = \log p_{\mathbf{X}}(\mathbf{x}) - \log|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|$.

<!--en:9c46888b-->
- **Impact architectural :** les couches de flot triangulaires ou par couplage évaluent $\log|\det\mathbf{J}_{\boldsymbol{\phi}}|$ en $O(n)$ au lieu de $O(n^3)$.

<!--en:513e765a-->
::: {.slide title="Évaluer l'intégrale de Gauss en coordonnées polaires"}

<!--en:dfb5f10c-->
[La constante √(2π)]{.kicker}

<!--en:b29c4bfb-->
Comme $e^{-x^2}$ n'admet pas de primitive élémentaire, on évalue $I = \int_{-\infty}^\infty e^{-x^2}\,dx$ en l'élevant au carré sous forme d'intégrale 2D puis en passant en coordonnées polaires $\boldsymbol{\phi}(r, \theta) = (r\cos\theta, r\sin\theta)$ :

<!--en:4676b943-->
- **1. Élever au carré et factoriser (Fubini) :** $I^2 = \iint_{\mathbb{R}^2} e^{-x^2-y^2}\,dx\,dy$.

<!--en:d53f6f0f-->
- **2. Déterminant jacobien polaire :** une cellule polaire de côtés $dr$ et $r\,d\theta$ a pour facteur d'aire $|\det \mathbf{J}_{\boldsymbol{\phi}}(r, \theta)| = r(\cos^2\theta + \sin^2\theta) = r$.

<!--en:42689474-->
- **3. Intégrer grâce au facteur $r$ ainsi fourni :**
  $$I^2 = \int_0^{2\pi}\!\!\int_0^\infty r e^{-r^2}\,dr\,d\theta = 2\pi \cdot \frac{1}{2} = \pi$$
  Prendre la racine carrée donne $I = \sqrt{\pi} \approx 1.7725$.

<!--en:963c915f-->
::: {.slide title="Épuisement du plan et probabilités de la loi normale centrée réduite"}

<!--en:f989df99-->
[Vérification par le code]{.kicker}

<!--en:29733ffb-->
Poser $z = \sqrt{2}\,x$ ($dz = \sqrt{2}\,dx$) dans $\int_{-\infty}^\infty e^{-x^2}\,dx = \sqrt{\pi}$ fournit la constante de normalisation de la loi normale centrée réduite $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi} \approx 2.5066$, ainsi que $P(-1 \le Z \le 1) = \operatorname{erf}(1/\sqrt{2}) \approx 0.6827$ :

<!--en:c6ff3f56-->
Pourquoi les sommes sur grille 2D sur $[-b, b]^2$ pour $\epsilon = 0.01$ coïncident-elles avec $\pi\operatorname{erf}(b)^2$ à 6 chiffres alors que la règle à gauche est ordinairement en $O(\epsilon)$ ? Pour un intégrande pair sur un intervalle symétrique $[-b, b]$, le biais au premier ordre $\tfrac{\epsilon}{2}(f(-b) - f(b))$ s'annule identiquement.

<!--en:a165e868-->
::: {.slide title="Vérification des acquis : calcul intégral"}

<!--en:b6d9a92f-->
[Révision et pratique]{.kicker}

<!--en:f1702164-->
Vérifier la maîtrise du théorème fondamental, du changement de variables et des moments gaussiens :

<!--en:d7287dae-->
1. **GELU et ReLU sous forme d'intégrales :** soient $\phi(t) = \frac{1}{\sqrt{2\pi}}e^{-t^2/2}$ la densité de la loi normale centrée réduite et $\Phi(x) = \int_{-\infty}^x \phi(t)\,dt$ sa fonction de répartition. À l'aide du théorème fondamental et de la règle du produit, quelle est la dérivée de l'activation $\mathrm{GELU}(x) = x\Phi(x)$ de $\mathrm{GELU}$ ?

<!--en:6cc9f463-->
2. **Permutation de l'ordre d'intégration (Fubini) :** l'intégrale intérieure de $\int_0^1 \bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ n'admet pas de primitive élémentaire. Inverser l'ordre d'intégration sur le triangle $0 \le y \le x \le 1$ et l'évaluer sous forme explicite.

<!--en:bec54e73-->
3. **Constante de normalisation gaussienne multivariée :** pour une matrice de covariance $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ en dimension $d$ ($\det \mathbf{L} > 0$), utiliser $\mathbf{x} = \mathbf{L}\mathbf{z}$ afin d'évaluer $\int_{\mathbb{R}^d} \exp(-\tfrac{1}{2}\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x})\,d\mathbf{x}$.

<!--en:557b98b6-->
**Réponses :**

<!--en:8f1e644c-->
1. D'après le théorème fondamental, $\Phi'(x) = \phi(x)$, si bien que la règle du produit donne $\mathrm{GELU}'(x) = \Phi(x) + x\phi(x)$.

<!--en:6ef9a3ae-->
2. Le triangle $0 \le y \le x \le 1$ se découpe verticalement selon $0 \le x \le 1$ et $0 \le y \le x$ : $\int_0^1 \bigl(\int_0^x e^{-x^2}\,dy\bigr)\,dx = \int_0^1 x e^{-x^2}\,dx = \tfrac{1}{2}(1 - e^{-1})$, car l'intégrale intérieure en $y$ fait apparaître exactement le facteur $x$ manquant.

<!--en:292d4801-->
3. Sous $\mathbf{x} = \mathbf{L}\mathbf{z}$, $|\det \mathbf{J}| = |\det \mathbf{L}| = (\det \boldsymbol{\Sigma})^{1/2}$ et $\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x} = \|\mathbf{z}\|_2^2$, de sorte que le théorème de Fubini factorise l'intégrale en $(\det \boldsymbol{\Sigma})^{1/2}\prod_{i=1}^d \int_{-\infty}^\infty e^{-z_i^2/2}\,dz_i = (2\pi)^{d/2}(\det \boldsymbol{\Sigma})^{1/2}$.

<!--en:89076e84-->
::: {.slide title="Résumé : boîte à outils du calcul intégral"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:9e71216e-->
| Théorème / technique | Formule mathématique | Rôle en probabilités et en apprentissage profond |

<!--en:082cdf91-->
| **Intégrale définie et biais** | $\int_a^b f(x)\,dx = \lim_{\|P\|\to 0}\sum_i f(\xi_i)\Delta x_i$ | Le biais de la somme à gauche vaut $\tfrac{\epsilon}{2}(f(a)-f(b))$ et s'annule sur les cloches symétriques |

<!--en:7954d658-->
| **Théorème fondamental** | $\frac{d}{dx}\int_a^x f(y)\,dy = f(x)$ ; $\int_a^b f(x)\,dx = G(b)-G(a)$ | Remplace la sommation de tranches par le calcul d'une primitive ($G'=f$ sur $[a,b]$) |

<!--en:ba75b645-->
| **Critère des lois de puissance** | $\int_1^\infty x^{-s}dx = \frac{1}{s-1}$ ($s>1$) ; $\int_0^1 x^{-s}dx = \frac{1}{1-s}$ ($s<1$) | Détermine quand les lois à queue lourde ont une espérance ou une variance finie |

<!--en:8c9a0c3b-->
| **Intégration par parties et Stein** | $\int_a^b u v'\,dx = [uv]_a^b - \int_a^b u'v\,dx$ ; $\mathbb{E}[g'(Z)] = \mathbb{E}[Z g(Z)]$ | Transfère les dérivées hors des densités inconnues (score matching, moments) |

<!--en:5cb74a5b-->
| **Théorème de Fubini** | $\iint_R f\,dx\,dy = \int_a^b(\int_c^d f\,dy)dx$ ($\iint\|f\|<\infty$ ou $f\ge 0$) | Marginalise les densités conjointes ; factorise les intégrales de produits indépendants |

<!--en:5083570e-->
| **Changement de variables en $n$-D** | $\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_\Omega f(\boldsymbol{\phi}(\mathbf{x}))\|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})\|\,d\mathbf{x}$ | Ajuste les densités par $\log\|\det\mathbf{J}_{\boldsymbol{\phi}}\|$ dans les flots normalisants |

<!--en:b34ba343-->
| **Intégrale de Gauss** | $\int_{-\infty}^\infty e^{-x^2}dx = \sqrt{\pi}$ $\implies$ $\int_{-\infty}^\infty e^{-z^2/2}dz = \sqrt{2\pi}$ | Établie en coordonnées polaires 2D ($\|\det\mathbf{J}\| = r$) ; normalise $\mathcal{N}(0,1)$ |
